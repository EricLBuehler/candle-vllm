//! GGUF stores Qwen4's decoder metadata and PLE hash layout in the first shard.
use super::qwen4::{
    resolve_qwen4_config, resolve_qwen4_layer_types, MoeOrMlp, Qwen4AttnType, Qwen4Config,
    Qwen4DecoderLayer, Qwen4ForCausalLM, Qwen4PleConfig,
};
use crate::backend::progress::{ProgressLike, ProgressReporter};
use crate::openai::distributed::{
    kv_head_shard, shard, Comm, ReplicatedLinear, TensorParallelColumnLinear,
    TensorParallelRowLinear, VocabParallelLinear,
};
use crate::openai::models::{
    layers::{
        attention::{Attention, AttentionParts, QkvProjection},
        deltanet::{GatedDeltaNet, GdnProjection, GdnWeights},
        mlp::Mlp,
        quantized_var_builder::VarBuilder as QVarBuilder,
        qwen4::{
            ple::{PleHashLayout, PleTableDtype, PleWeights},
            Qwen4HyperConnection, Qwen4Ple, Qwen4QSAAttention,
        },
        rotary_emb::ScalingRotaryEmbedding,
    },
    linear::LinearX,
    quantized_qwen3_5::{undo_tiled_v_heads_first_dim, undo_tiled_v_heads_last_dim},
    quantized_qwen3_5_moe::{FusedMoe, GGUFQWen3_5MoE},
    resolve_qwen3_hybrid_config, Config, KvCacheDtype, MoEConfig, QwenMoEConfig, TokenID,
};
use candle_core::quantized::gguf_file::Value;
use candle_core::{DType, Result, Tensor};
use candle_nn::{var_builder::Shard, RmsNorm};
use either::Either;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::{rc::Rc, sync::Arc};

struct Metadata(HashMap<String, Value>);

impl Metadata {
    fn field(&self, key: &str) -> Result<&Value> {
        self.0
            .get(&format!("qwen4exp.{key}"))
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing GGUF qwen4exp.{key}")))
    }

    fn size(&self, key: &str) -> Result<usize> {
        let value = self.field(key)?.to_u32()? as usize;
        if value == 0 {
            candle_core::bail!("Invalid zero qwen4exp.{key}");
        }
        Ok(value)
    }

    fn integers(&self, key: &str) -> Result<Vec<i64>> {
        self.field(key)?
            .to_vec()?
            .iter()
            .map(|v| match v {
                Value::I32(x) => Ok(i64::from(*x)),
                Value::I64(x) => Ok(*x),
                _ => i64::try_from(v.to_u64()?).map_err(candle_core::Error::wrap),
            })
            .collect()
    }

    fn config(&self, layers: usize, kv_dtype: DType) -> Result<Config> {
        let recurrent = self.field("attention.recurrent_layers")?.to_vec()?;
        let ratios = self.integers("attention.compress_ratios")?;
        if layers == 0 || recurrent.len() < layers || ratios.len() < layers {
            candle_core::bail!("Incomplete Qwen4 GGUF hybrid layer metadata for {layers} layers");
        }
        let mut layer_types = Vec::with_capacity(layers);
        let mut ratio = None;
        for i in 0..layers {
            if recurrent[i].to_bool()? {
                layer_types.push("linear_attention");
            } else {
                if ratios[i] <= 0 || ratio.is_some_and(|r| r != ratios[i]) {
                    candle_core::bail!(
                        "Unsupported Qwen4 compression ratio {} at layer {i}",
                        ratios[i]
                    );
                }
                ratio = Some(ratios[i]);
                layer_types.push("full_attention");
            }
        }
        let nv = self.size("ssm.time_step_rank")?;
        let inner = self.size("ssm.inner_size")?;
        if inner % nv != 0 {
            candle_core::bail!("Invalid GDN inner size {inner} for {nv} heads");
        }
        let mut extra = serde_json::json!({
            "layer_types": layer_types,
            "linear_num_key_heads": self.size("ssm.group_count")?,
            "linear_num_value_heads": nv,
            "linear_key_head_dim": self.size("ssm.state_size")?,
            "linear_value_head_dim": inner/nv,
            "linear_conv_kernel_dim": self.size("ssm.conv_kernel")?,
            "output_gate_type":"sigmoid",
            "hc_count": self.size("hyper_connection.count")?,
            "hc_lowrank": self.size("hyper_connection.low_rank")?,
            "indexer_n_heads": self.size("attention.indexer.head_count")?,
            "indexer_kv_heads": 1,
            "indexer_head_dim": self.size("attention.indexer.key_length")?,
            "indexer_budget": self.size("attention.indexer.top_k")?,
            "indexer_compress_ratio": ratio,
        });
        if self.0.contains_key("qwen4exp.ple.layers") {
            let ids = self.integers("ple.layers")?;
            if ids.iter().any(|&i| i < 0 || i as usize >= layers) {
                candle_core::bail!("Qwen4 GGUF PLE layer index outside decoder");
            }
            let ngram = self.size("ple.ngram_size")?;
            let heads = self.size("ple.heads_per_ngram")?;
            let dim = self.size("embedding_length_per_layer_input")?;
            if ngram < 2 {
                candle_core::bail!("Invalid Qwen4 PLE ngram_size {ngram}");
            }
            // The shared Qwen4 configuration numbers PLE layers from one.
            extra["ple_layer_ids"] =
                serde_json::json!(ids.iter().map(|i| i + 1).collect::<Vec<_>>());
            extra["ngram_size"] = ngram.into();
            extra["heads_per_ngram"] = heads.into();
            extra["ple_embed_dim"] = ((ngram - 1) * heads * dim).into();
            extra["ple_conv_kernel_size"] = self.size("ple.conv_kernel")?.into();
        }
        let experts = self.size("expert_count")?;
        let top_k = self.size("expert_used_count")?;
        if top_k > experts || top_k > u16::MAX as usize {
            candle_core::bail!("Invalid Qwen4 GGUF routing top-k {top_k} for {experts} experts");
        }
        let moe = QwenMoEConfig {
            moe_intermediate_size: self.size("expert_feed_forward_length")?,
            shared_expert_intermediate_size: self
                .0
                .get("qwen4exp.expert_shared_feed_forward_length")
                .map(|value| value.to_u32().map(|n| n as usize))
                .transpose()?
                .filter(|&n| n > 0),
            num_experts: Some(experts),
            mlp_only_layers: Some(vec![]),
            decoder_sparse_step: Some(1),
            norm_topk_prob: self
                .0
                .get("qwen4exp.expert_weights_norm")
                .map(Value::to_bool)
                .transpose()?
                .unwrap_or(true),
            num_experts_per_tok: top_k,
            routed_scaling_factor: None,
            first_k_dense_replace: None,
            n_shared_experts: None,
            n_group: None,
            topk_group: None,
            scoring_func: None,
            topk_method: None,
        };
        let dim = self.size("attention.key_length")?;
        let rope_dim = self.size("rope.dimension_count")?;
        if self.size("attention.value_length")? != dim || rope_dim > dim {
            candle_core::bail!("Inconsistent Qwen4 attention dimensions");
        }
        let mut config = GGUFQWen3_5MoE::into_config(
            "Qwen4ExpForCausalLM".into(),
            self.size("embedding_length")?,
            dim,
            layers,
            self.size("attention.head_count")?,
            self.size("attention.head_count_kv")?,
            self.field("attention.layer_norm_rms_epsilon")?.to_f32()? as f64,
            self.field("rope.freq_base")?.to_f32()? as f64,
            self.size("context_length")?,
            None,
            Some(rope_dim as f32 / dim as f32),
            &moe,
            kv_dtype,
            Some(extra.to_string()),
        );
        config.vocab_size = self
            .0
            .get("tokenizer.ggml.tokens")
            .ok_or_else(|| candle_core::Error::Msg("Missing GGUF tokenizer vocabulary".into()))?
            .to_vec()?
            .len();
        let token = |key: &str| {
            self.0
                .get(key)
                .map(|v| v.to_u32().map(|id| TokenID(Either::Left(Some(id)))))
                .transpose()
        };
        config.bos_token_id = token("tokenizer.ggml.bos_token_id")?;
        config.eos_token_id = token("tokenizer.ggml.eos_token_id")?;
        config.hidden_act = Some(candle_nn::Activation::Silu);
        config.kvcache_dtype = match KvCacheDtype::get_global() {
            KvCacheDtype::Auto if kv_dtype == DType::U8 => KvCacheDtype::Fp8,
            mode => mode,
        };
        Ok(config)
    }
}

/// Converts one block at a time. Only the small projections are expanded
/// into the activation dtype. Routed experts and the output head stay quantized.
struct Loader<'a> {
    cfg: &'a Config,
    q4: &'a Qwen4Config,
    comm: Rc<Comm>,
    dtype: DType,
}

impl Loader<'_> {
    fn ple(
        &self,
        root: &QVarBuilder,
        vb: &QVarBuilder,
        ple: &Qwen4PleConfig,
        layout: PleHashLayout,
    ) -> Result<Qwen4Ple> {
        let (config, hc_count, dtype) = (self.cfg, self.q4.hc_count, self.dtype);
        use candle_core::quantized::GgmlDType;
        let PleHashLayout {
            multipliers,
            head_sizes,
            head_offsets,
            ..
        } = &layout;
        let device = vb.device();
        let hidden = config.hidden_size;
        let width = hc_count * hidden;
        let (data, kind, rows, head_dim) = root.mmap_matrix("per_layer_token_embd.weight")?;
        let table_dtype = match kind {
            GgmlDType::IQ4_NL => PleTableDtype::Iq4Nl,
            GgmlDType::BF16 => PleTableDtype::BF16,
            GgmlDType::F16 => PleTableDtype::F16,
            GgmlDType::F32 => PleTableDtype::F32,
            _ => candle_core::bail!("Unsupported Qwen4 PLE GGUF type {kind:?}"),
        };
        let heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
        if heads * head_dim != ple.ple_embed_dim
            || head_sizes.len() != heads
            || head_offsets.len() != heads
            || multipliers.len() != ple.ngram_size
            || head_sizes.iter().zip(head_offsets).any(|(&n, &off)| {
                n <= 0 || off < 0 || off.checked_add(n).is_none_or(|end| end as usize > rows)
            })
        {
            candle_core::bail!("Invalid Qwen4 GGUF PLE hash layout for table [{rows}, {head_dim}]");
        }
        let table = Qwen4Ple::mapped_table(data, table_dtype, rows, head_dim)?;
        let proj = |name, out: usize| {
            Ok::<_, candle_core::Error>(candle_nn::Linear::new(
                vb.get((out, ple.ple_embed_dim), name)?
                    .dequantize(device)?
                    .to_dtype(dtype)?,
                None,
            ))
        };
        let norm = |name| {
            (vb.get(width, name)?.dequantize(device)? - 1.)?
                .to_dtype(dtype)?
                .reshape((hc_count, hidden))
        };
        let conv = vb
            .get((width, ple.ple_conv_kernel_size), "ple_conv1d.weight")?
            .dequantize(device)?;
        let weights = PleWeights {
            key_proj: proj("ple_key.weight", width)?,
            value_proj: proj("ple_value.weight", hidden)?,
            norm_key_w: norm("ple_norm_key.weight")?,
            norm_query_w: norm("ple_norm_query.weight")?,
            norm_conv_w: norm("ple_norm_conv.weight")?,
            conv_weight: conv,
        };
        Qwen4Ple::from_parts(ple, config, hc_count, dtype, device, weights, table, layout)
    }

    fn hyper_connection(
        &self,
        vb: &QVarBuilder,
        prefix: &str,
        inject: bool,
    ) -> Result<Qwen4HyperConnection> {
        let (config, qwen4, dtype) = (self.cfg, self.q4, self.dtype);
        let (hc_count, hidden_size, rank) = (qwen4.hc_count, config.hidden_size, qwen4.hc_lowrank);
        let width = hc_count * hidden_size;
        let name = |suffix| format!("{prefix}_{suffix}.weight");
        // GGUF has already added the unit offset used by grouped RMSNorm.
        let hc_norm_weight =
            (vb.get(width, &name("norm"))?.dequantize(vb.device())? - 1.)?.to_dtype(dtype)?;
        let rows = if inject { rank + hc_count } else { rank };
        let packed = vb
            .get(
                (rows, width),
                &name(if inject { "down_inject" } else { "down" }),
            )?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        let up = vb
            .get((width, rank), &name("up"))?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        Ok(Qwen4HyperConnection::from_parts(
            hc_count,
            hidden_size,
            hc_norm_weight,
            packed,
            up,
            config.rms_norm_eps,
        ))
    }

    fn shared_expert(&self, vb: &QVarBuilder) -> Result<Mlp> {
        let (comm, dtype) = (self.comm.clone(), self.dtype);
        let col = |name| -> Result<_> {
            Ok(TensorParallelColumnLinear::new(vb.linear_shard(
                name,
                0,
                comm.rank(),
                comm.world_size(),
                dtype,
            )?))
        };
        let gate = col("ffn_gate_shexp.weight")?;
        let up = col("ffn_up_shexp.weight")?;
        let down = vb.linear_shard(
            "ffn_down_shexp.weight",
            1,
            comm.rank(),
            comm.world_size(),
            dtype,
        )?;
        Ok(Mlp::from_projections(
            gate,
            up,
            TensorParallelRowLinear::new(down, comm, dtype),
            candle_nn::Activation::Silu,
        ))
    }

    fn attention(
        &self,
        vb: &QVarBuilder,
        rotary: Arc<ScalingRotaryEmbedding>,
    ) -> Result<Qwen4QSAAttention> {
        let (cfg, qwen4, comm, dtype) = (self.cfg, self.q4, self.comm.clone(), self.dtype);
        let (rank, world) = (comm.rank(), comm.world_size());
        let (num_kv_heads, kv) = kv_head_shard(
            cfg.num_key_value_heads.unwrap_or(cfg.num_attention_heads),
            rank,
            world,
        )?;
        if cfg.num_attention_heads % world != 0 {
            candle_core::bail!("Qwen4 query heads must divide evenly across {world} ranks");
        }
        let num_heads = cfg.num_attention_heads / world;
        let head_dim = cfg
            .head_dim
            .unwrap_or(cfg.hidden_size / cfg.num_attention_heads);
        let col = |name, sd: Shard| {
            Ok::<_, candle_core::Error>(TensorParallelColumnLinear::new(vb.linear_shard(
                name,
                0,
                sd.rank,
                sd.world_size,
                dtype,
            )?))
        };
        let qkv_proj = QkvProjection::Separate {
            q_proj: col("attn_q.weight", shard(0, rank, world))?,
            k_proj: col("attn_k.weight", kv)?,
            v_proj: col("attn_v.weight", kv)?,
        };
        let o_proj = TensorParallelRowLinear::new(
            vb.linear_shard("attn_output.weight", 1, rank, world, dtype)?,
            comm,
            dtype,
        );
        let norm = |name| {
            Ok::<_, candle_core::Error>(Some(RmsNorm::new(
                vb.get(head_dim, name)?.dequantize(vb.device())?,
                cfg.rms_norm_eps,
            )))
        };
        let parts = AttentionParts {
            qkv_proj,
            o_proj,
            q_norm: norm("attn_q_norm.weight")?,
            k_norm: norm("attn_k_norm.weight")?,
            q_norm_dtype: DType::F32,
            full_dim_qk_norm: false,
            attn_output_gate: true,
            attention_heads: num_heads,
            kv_heads: num_kv_heads,
            qk_l2_norm: false,
            v_norm_eps: None,
            attention_scale: None,
            sliding_window: cfg.sliding_window,
        };
        let attention = Attention::from_parts(cfg, vb.device(), dtype, rotary, parts)?;
        let dim = qwen4.indexer_head_dim;
        let proj = |name, heads: usize| {
            vb.get((heads * dim, cfg.hidden_size), name)?
                .dequantize(vb.device())?
                .to_dtype(dtype)
        };
        let q = proj("indexer.q_proj.weight", qwen4.indexer_n_heads)?;
        let k = proj("indexer.k_proj.weight", qwen4.indexer_kv_heads)?;
        let index_qk_proj = ReplicatedLinear::from_weight_bias(Tensor::cat(&[q, k], 0)?, None)?;
        let eps = cfg.rms_norm_eps;
        let norm = |name| vb.get(dim, name)?.dequantize(vb.device())?.to_dtype(dtype);
        Ok(Qwen4QSAAttention::from_parts(
            attention,
            index_qk_proj,
            norm("indexer.q_norm.weight")?,
            norm("indexer.k_norm.weight")?,
            qwen4,
            eps as f32,
        ))
    }

    // GGUF packs [Q,K,V,Z] and [beta,alpha] by projection. Restore the
    // grouped V-head order before slicing each projection for its TP rank.
    fn gdn(&self, vb: &QVarBuilder, gdn_layer_idx: usize) -> Result<GatedDeltaNet> {
        let (config, comm, dtype) = (self.cfg, self.comm.clone(), self.dtype);
        let hybrid = resolve_qwen3_hybrid_config(config);
        let (nk, nv) = (hybrid.num_k_heads, hybrid.num_v_heads);
        let (head_k_dim, head_v_dim) = (hybrid.key_head_dim, hybrid.value_head_dim);
        let (rank, world) = (comm.rank(), comm.world_size());
        if nk == 0 || nv == 0 || nv % nk != 0 || nk % world != 0 || nv % world != 0 {
            candle_core::bail!("Invalid GDN heads K={nk}, V={nv} for TP={world}");
        }
        let (k, v) = (nk * head_k_dim, nv * head_v_dim);
        let (key_dim, value_dim) = (k / world, v / world);
        let num_v_heads = nv / world;
        let hidden = config.hidden_size;
        let local_v = |w: Tensor, dim: usize| {
            let rows = num_v_heads * dim;
            undo_tiled_v_heads_first_dim(&w, nk, nv, dim)?
                .narrow(0, rank * rows, rows)?
                .contiguous()
        };
        let local_qkv = |w: &Tensor| {
            let q = w.narrow(0, rank * key_dim, key_dim)?;
            let key = w.narrow(0, k + rank * key_dim, key_dim)?;
            let val = local_v(w.narrow(0, 2 * k, v)?, head_v_dim)?;
            Tensor::cat(&[q, key, val], 0)
        };
        let qkvz = vb
            .get((2 * k + 2 * v, hidden), "attn_qkv_gate.weight")?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        let ba = vb
            .get((2 * nv, hidden), "ssm_beta_alpha.weight")?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        let column = |w| TensorParallelColumnLinear::new(LinearX::new(w, None, &None, &None));
        let projection = GdnProjection::SplitQkvZaLegacy {
            in_proj_qkv: column(local_qkv(&qkvz)?),
            in_proj_z: column(local_v(qkvz.narrow(0, 2 * k + v, v)?, head_v_dim)?),
            in_proj_b: column(local_v(ba.narrow(0, 0, nv)?, 1)?),
            in_proj_a: column(local_v(ba.narrow(0, nv, nv)?, 1)?),
        };
        let conv = vb
            .get((2 * k + v, hybrid.conv_kernel_size), "ssm_conv1d.weight")?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        let conv_weight = local_qkv(&conv)?.unsqueeze(1)?;
        let out = vb
            .get((hidden, v), "ssm_out.weight")?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        let out = undo_tiled_v_heads_last_dim(&out, nk, nv, head_v_dim)?
            .narrow(1, rank * value_dim, value_dim)?
            .contiguous()?;
        let out_proj =
            TensorParallelRowLinear::new(LinearX::new(out, None, &None, &None), comm, dtype);
        let param = |name| local_v(vb.get(nv, name)?.dequantize(vb.device())?, 1);
        // GGUF stores -exp(A_log) directly.
        let a_log = param("ssm_a")?.neg()?.log()?;
        let dt_bias = param("ssm_dt.bias")?;
        let gdn_norm_weight = vb
            .get(head_v_dim, "ssm_norm.weight")?
            .dequantize(vb.device())?;
        GatedDeltaNet::from_weights(
            config,
            gdn_layer_idx,
            dtype,
            world,
            &hybrid,
            GdnWeights {
                projection,
                out_proj,
                conv_weight,
                conv_bias: None,
                a_log,
                dt_bias,
                gdn_norm_weight,
                gdn_norm_bias: None,
            },
            config.mtp_enabled,
        )
    }
}

impl Qwen4ForCausalLM {
    pub(crate) fn from_gguf(
        vb: &QVarBuilder,
        dtype: DType,
        kv_dtype: DType,
        comm: Rc<Comm>,
        decoder_layers: usize,
        verify_width: Option<usize>,
        reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        let device = vb.device();
        let md = Metadata(vb.first_content_metadata());
        let mut cfg = md.config(decoder_layers, kv_dtype)?;
        cfg.mtp_enabled = verify_width.is_some();
        cfg.mtp_max_verify_tokens = verify_width.unwrap_or(0);
        cfg.is_f16_mode = dtype == DType::F16;
        let q4 = resolve_qwen4_config(&cfg)?;
        let Some(MoEConfig::QwenMoE(moe)) = &cfg.moe_config else {
            candle_core::bail!("Missing Qwen4 GGUF MoE config")
        };
        let emb = vb
            .get((cfg.vocab_size, cfg.hidden_size), "token_embd.weight")?
            .dequantize(device)?
            .to_dtype(dtype)?;
        let embed_tokens = candle_nn::Embedding::new(emb, cfg.hidden_size);
        // GGUF Q/K normalization and rotation use F32 even for BF16 activations.
        let rotary = Arc::new(ScalingRotaryEmbedding::new(DType::F32, &cfg, device, true)?);
        let loader = Loader {
            cfg: &cfg,
            q4: &q4,
            comm: comm.clone(),
            dtype,
        };
        let mut layers = Vec::with_capacity(decoder_layers);
        let mut gdn_idx = 0;
        for (i, kind) in resolve_qwen4_layer_types(&cfg).iter().enumerate() {
            let prefix = format!("blk.{i}");
            let block = vb.pp(&prefix);
            let ple = if let Some(ple) = q4.ple.as_ref().filter(|p| p.layer_ids.contains(&(i + 1)))
            {
                Some(loader.ple(
                    vb,
                    &block,
                    ple,
                    PleHashLayout {
                        multipliers: md.integers("ple.layer_multipliers")?,
                        head_sizes: md.integers("ple.head_vocab_sizes")?,
                        head_offsets: md.integers("ple.head_offsets")?,
                        eos_token_id: md.field("ple.eos_token_id")?.to_u32()? as i64,
                    },
                )?)
            } else {
                None
            };
            let attn = if kind == "linear_attention" {
                let gdn = loader.gdn(&block, gdn_idx)?;
                gdn_idx += 1;
                Qwen4AttnType::LinearAttention(gdn)
            } else {
                Qwen4AttnType::QSAAttention(loader.attention(&block, rotary.clone())?)
            };
            let (shared_gate, shared_expert) = if moe.shared_expert_intermediate_size.is_some() {
                let gate = block
                    .get(cfg.hidden_size, "ffn_gate_inp_shexp.weight")?
                    .dequantize(device)?
                    .to_dtype(dtype)?
                    .unsqueeze(0)?;
                (
                    Some(LinearX::new(gate, None, &None, &None)),
                    Some(loader.shared_expert(&block)?),
                )
            } else {
                (None, None)
            };
            layers.push(Qwen4DecoderLayer {
                attn,
                ple,
                mlp: MoeOrMlp::Gguf(FusedMoe::load(vb, &prefix, moe, dtype, comm.clone())?),
                shared_gate,
                shared_expert,
                attn_hyper_connection: loader.hyper_connection(&block, "hc_attn", true)?,
                mlp_hyper_connection: loader.hyper_connection(&block, "hc_ffn", true)?,
            });
            reporter.write().set_progress(i + 1);
        }
        let mixer = loader.hyper_connection(vb, "output_hc", false)?;
        let head = VocabParallelLinear::load_from_gguf(
            vb,
            "output.weight",
            cfg.vocab_size,
            comm.clone(),
            dtype,
        )?;
        Self::from_parts(
            cfg,
            comm,
            dtype,
            device,
            embed_tokens,
            layers,
            mixer,
            rotary,
            head,
            q4.hc_count,
            gdn_idx,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoder_uses_gguf_layout_and_excludes_prediction_layers() -> Result<()> {
        let mut fields = HashMap::new();
        for (key, value) in [
            ("embedding_length", 2048),
            ("context_length", 1048576),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("rope.dimension_count", 64),
            ("ssm.time_step_rank", 32),
            ("ssm.group_count", 16),
            ("ssm.state_size", 128),
            ("ssm.inner_size", 4096),
            ("ssm.conv_kernel", 4),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("embedding_length_per_layer_input", 128),
        ] {
            fields.insert(format!("qwen4exp.{key}"), Value::U32(value));
        }
        fields.extend([
            ("qwen4exp.rope.freq_base".into(), Value::F32(1e7)),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon".into(),
                Value::F32(1e-6),
            ),
            (
                "qwen4exp.attention.recurrent_layers".into(),
                Value::Array(vec![
                    Value::Bool(true),
                    Value::Bool(false),
                    Value::Bool(false),
                ]),
            ),
            (
                "qwen4exp.attention.compress_ratios".into(),
                Value::Array(vec![Value::I32(0), Value::I32(4), Value::I32(4)]),
            ),
            (
                "qwen4exp.ple.layers".into(),
                Value::Array(vec![Value::I32(1)]),
            ),
            (
                "qwen4exp.ple.layer_multipliers".into(),
                Value::Array(vec![Value::U64(23703573157769)]),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(vec![Value::String("stop".into())]),
            ),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(0)),
        ]);
        let mut md = Metadata(fields);
        let cfg = md.config(2, DType::BF16)?;
        use crate::openai::models::KvCacheDtype;
        assert_eq!(cfg.kv_cache_num_layers(), 1);
        let q8 = KvCacheDtype::from_str_opt("Q8_0").unwrap();
        assert_eq!(q8.to_string(), "q8_0");
        assert_eq!(q8.validate_backend().is_ok(), cfg!(feature = "metal"));
        for (format, width) in [(KvCacheDtype::Auto, 256 * 2), (q8, 8 * 34)] {
            let cache = crate::get_cache_config(32, 0, 32, &cfg, DType::BF16, 1, format);
            let index_size = if cfg.higher_precision_required() {
                4
            } else {
                2
            };
            let page = 32 * 2 * width * 2 + 128 * (8 * index_size + 4);
            assert_eq!(cache.num_gpu_blocks, Some(32 * 1024 * 1024 / page));
        }
        assert_eq!(
            resolve_qwen4_layer_types(&cfg),
            ["linear_attention", "qwen_sparse_attention"]
        );
        let hybrid = resolve_qwen3_hybrid_config(&cfg);
        assert!(hybrid.gate_sigmoid);
        assert_eq!(hybrid.value_head_dim, 128);
        let ple = resolve_qwen4_config(&cfg)?.ple.unwrap();
        assert_eq!(ple.layer_ids, [2]);
        assert_eq!(ple.ple_embed_dim, 2048);
        assert_eq!(md.integers("ple.layer_multipliers")?, [23703573157769]);
        assert_eq!(cfg.partial_rotary_factor, Some(0.25));
        assert!(cfg.bos_token_id.is_none());
        assert!(matches!(
            cfg.eos_token_id,
            Some(TokenID(Either::Left(Some(0))))
        ));
        md.0.remove("qwen4exp.expert_shared_feed_forward_length");
        let Some(MoEConfig::QwenMoE(moe)) = md.config(2, DType::BF16)?.moe_config else {
            panic!("missing routed experts");
        };
        assert_eq!(moe.shared_expert_intermediate_size, None);
        md.0.insert("qwen4exp.expert_used_count".into(), Value::U32(257));
        assert!(md.config(2, DType::BF16).is_err());
        md.0.insert("qwen4exp.expert_used_count".into(), Value::U32(8));
        md.0.insert("qwen4exp.ssm.time_step_rank".into(), Value::U32(0));
        assert!(md.config(2, DType::BF16).is_err());
        Ok(())
    }
}

//! GGUF stores Qwen4's decoder metadata and PLE hash layout in the first shard.
use super::qwen4::{
    resolve_qwen4_config, resolve_qwen4_layer_types, Qwen4DecoderLayer, Qwen4ForCausalLM,
};
use crate::backend::progress::{ProgressLike, ProgressReporter};
use crate::openai::distributed::{Comm, VocabParallelLinear};
use crate::openai::models::{
    layers::{
        quantized_var_builder::VarBuilder as QVarBuilder,
        qwen4::{ple::PleHashLayout, Qwen4HyperConnection, Qwen4Ple},
        rotary_emb::ScalingRotaryEmbedding,
    },
    quantized_qwen3_5_moe::GGUFQWen3_5MoE,
    Config, KvCacheDtype, MoEConfig, QwenMoEConfig, TokenID,
};
use candle_core::quantized::gguf_file::Value;
use candle_core::{DType, Result};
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
            shared_expert_intermediate_size: Some(self.size("expert_shared_feed_forward_length")?),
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

impl Qwen4ForCausalLM {
    pub(crate) fn from_gguf(
        vb: &QVarBuilder,
        dtype: DType,
        kv_dtype: DType,
        comm: Rc<Comm>,
        decoder_layers: usize,
        reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        let device = vb.device();
        let md = Metadata(vb.first_content_metadata());
        let mut cfg = md.config(decoder_layers, kv_dtype)?;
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
        let rotary_dtype = if cfg.higher_precision_required() {
            DType::F32
        } else {
            dtype
        };
        let rotary = Arc::new(ScalingRotaryEmbedding::new(
            rotary_dtype,
            &cfg,
            device,
            true,
        )?);
        let mut layers = Vec::with_capacity(decoder_layers);
        let mut gdn_idx = 0;
        for (i, kind) in resolve_qwen4_layer_types(&cfg).iter().enumerate() {
            let prefix = format!("blk.{i}");
            let block = vb.pp(&prefix);
            let ple = if let Some(ple) = q4.ple.as_ref().filter(|p| p.layer_ids.contains(&(i + 1)))
            {
                Some(Qwen4Ple::from_gguf(
                    vb,
                    &block,
                    ple,
                    &cfg,
                    q4.hc_count,
                    dtype,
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
            layers.push(Qwen4DecoderLayer::from_gguf(
                vb,
                &block,
                &prefix,
                &cfg,
                &q4,
                moe,
                ple,
                rotary.clone(),
                comm.clone(),
                dtype,
                kind,
                gdn_idx,
            )?);
            if kind == "linear_attention" {
                gdn_idx += 1;
            }
            reporter.write().set_progress(i + 1);
        }
        let mixer = Qwen4HyperConnection::from_gguf(vb, &cfg, &q4, dtype, "output_hc", false)?;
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
    use crate::openai::models::resolve_qwen3_hybrid_config;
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
        md.0.insert("qwen4exp.expert_used_count".into(), Value::U32(257));
        assert!(md.config(2, DType::BF16).is_err());
        md.0.insert("qwen4exp.expert_used_count".into(), Value::U32(8));
        md.0.insert("qwen4exp.ssm.time_step_rank".into(), Value::U32(0));
        assert!(md.config(2, DType::BF16).is_err());
        Ok(())
    }
}

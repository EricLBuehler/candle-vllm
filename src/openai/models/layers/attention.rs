use super::quantized_var_builder::VarBuilder as QVarBuilder;
use super::rotary_emb::ScalingRotaryEmbedding;
#[cfg(feature = "nccl")]
use crate::openai::distributed::AllReduce;
use crate::openai::distributed::{
    kv_head_shard, rms_norm_sharded, rms_norm_x, shard, Comm, MergedParallelColumnLinear, Rc,
    TensorParallelColumnLinear, TensorParallelRowLinear, VarBuilder,
};
use crate::openai::models::layers::qrmsnorm::QRmsNorm;
use crate::openai::models::linear::{is_channel_scale_shape, qmatmul_forward};
use crate::openai::models::Config;
use crate::{InputMetadata, PagedAttention};
use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::var_builder::Shard;
use candle_nn::RmsNorm;

use std::sync::Arc;

enum QkvProjection {
    Separate {
        q_proj: TensorParallelColumnLinear,
        k_proj: TensorParallelColumnLinear,
        v_proj: TensorParallelColumnLinear,
    },
    Packed(MergedParallelColumnLinear),
}

pub struct Attention {
    qkv_proj: QkvProjection,
    o_proj: TensorParallelRowLinear,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_emb: Arc<ScalingRotaryEmbedding>,
    attn: PagedAttention,
    softcapping: Option<f64>,
    dtype: DType,
    attn_output_gate: bool,
    full_dim_qk_norm: bool,
    qk_l2_norm: bool,
    promote_qk_to_f32: bool,
    q_norm_dtype: DType,
    v_norm_eps: Option<f64>,
}

impl Attention {
    pub(crate) fn from_qwen4_gguf(
        vb: &QVarBuilder,
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        cfg: &Config,
        comm: Rc<Comm>,
        dtype: DType,
    ) -> Result<Self> {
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
        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm: norm("attn_q_norm.weight")?,
            k_norm: norm("attn_k_norm.weight")?,
            num_heads,
            num_kv_heads,
            head_dim,
            rotary_emb,
            attn: PagedAttention::new(
                num_heads,
                head_dim,
                1. / (head_dim as f32).sqrt(),
                Some(num_kv_heads),
                cfg.sliding_window,
                vb.device().clone(),
                None,
                cfg.kvcache_dtype.is_fp8_keys(),
            )?,
            softcapping: None,
            dtype,
            attn_output_gate: true,
            full_dim_qk_norm: false,
            qk_l2_norm: false,
            promote_qk_to_f32: cfg.higher_precision_required(),
            q_norm_dtype: DType::F32,
            v_norm_eps: None,
        })
    }

    fn normalize_sharded_2d(
        t: Tensor,
        shard: candle_nn::var_builder::Shard,
        global_dim0: usize,
        global_dim1: usize,
        name: &str,
    ) -> Result<Tensor> {
        if shard.world_size <= 1 {
            return Ok(t);
        }
        if shard.dim > 1 {
            candle_core::bail!("unexpected shard dim {} for {}", shard.dim, name);
        }
        let (d0, d1) = t.dims2()?;
        if shard.dim == 0 {
            let local = global_dim0 / shard.world_size;
            if d0 == local {
                return Ok(t);
            }
            if d0 == global_dim0 {
                return t.narrow(0, shard.rank * local, local)?.contiguous();
            }
            candle_core::bail!(
                "unexpected {} shape ({}, {}), shard dim 0 expects local {} or global {}",
                name,
                d0,
                d1,
                local,
                global_dim0
            );
        }

        let local = global_dim1 / shard.world_size;
        if d1 == local {
            return Ok(t);
        }
        if d1 == global_dim1 {
            return t.narrow(1, shard.rank * local, local)?.contiguous();
        }
        candle_core::bail!(
            "unexpected {} shape ({}, {}), shard dim 1 expects local {} or global {}",
            name,
            d0,
            d1,
            local,
            global_dim1
        );
    }

    fn normalize_sharded_1d(
        t: Tensor,
        shard: candle_nn::var_builder::Shard,
        global_dim: usize,
        name: &str,
    ) -> Result<Tensor> {
        if shard.world_size <= 1 {
            return Ok(t);
        }
        let d0 = t.dim(0)?;
        let local = global_dim / shard.world_size;
        if d0 == local {
            return Ok(t);
        }
        if d0 == global_dim {
            return t.narrow(0, shard.rank * local, local)?.contiguous();
        }
        candle_core::bail!(
            "unexpected {} shape ({}), expects local {} or global {}",
            name,
            d0,
            local,
            global_dim
        );
    }

    fn load_sharded_bias(
        vb: &VarBuilder,
        out_dim: usize,
        shard: candle_nn::var_builder::Shard,
        dtype: DType,
    ) -> Result<Option<Tensor>> {
        let bias = match vb.get_with_hints_dtype((out_dim,), "bias", shard, DType::F32) {
            Ok(bias) => bias,
            Err(_) => return Ok(None),
        };
        let bias = Self::normalize_sharded_1d(bias, shard, out_dim, "bias")?;
        if bias.dtype() != dtype {
            Ok(Some(bias.to_dtype(dtype)?))
        } else {
            Ok(Some(bias))
        }
    }

    fn try_load_sharded_fp8_weight_scale(
        vb: &VarBuilder,
        out_dim: usize,
        in_dim: usize,
        shard: candle_nn::var_builder::Shard,
        block_size: &[usize],
    ) -> Result<Option<(Tensor, Tensor, Vec<usize>)>> {
        if !vb.contains_tensor("weight_scale")
            && !vb.contains_tensor("weight_scale_inv")
            && !vb.contains_tensor("scale")
        {
            return Ok(None);
        }

        let by = block_size[0];
        let bx = block_size[1];
        let scale_dim0 = out_dim.div_ceil(by);
        let scale_dim1 = in_dim.div_ceil(bx);

        let weight = match vb
            .get_with_hints_dtype((out_dim, in_dim), "weight", shard, DType::F8E4M3)
            .or_else(|_| vb.get_with_hints_dtype((out_dim, in_dim), "weight", shard, DType::U8))
        {
            Ok(weight) => weight,
            Err(_) => return Ok(None),
        };
        let weight = Self::normalize_sharded_2d(weight, shard, out_dim, in_dim, "weight")?;

        let channel_shard = if shard.dim == 0 {
            shard
        } else {
            Shard::default()
        };
        let channel_scale = ["weight_scale", "weight_scale_inv", "scale"]
            .into_iter()
            .find_map(|name| {
                let scale = vb
                    .get_with_hints_dtype((out_dim, 1), name, channel_shard, DType::F32)
                    .ok()?;
                is_channel_scale_shape(scale.dims(), out_dim, channel_shard).then_some(scale)
            });
        let (weight_scale, effective_block_size, scale_shard, global_dims) =
            if let Some(scale) = channel_scale {
                (scale, vec![1, weight.dim(1)?], channel_shard, (out_dim, 1))
            } else {
                let weight_scale = match vb.get_with_hints_dtype(
                    (scale_dim0, scale_dim1),
                    "weight_scale",
                    shard,
                    DType::F32,
                ) {
                    Ok(scale) => scale,
                    Err(_) => match vb.get_with_hints_dtype(
                        (scale_dim0, scale_dim1),
                        "weight_scale_inv",
                        shard,
                        DType::F32,
                    ) {
                        Ok(scale) => scale,
                        Err(_) => match vb.get_with_hints_dtype(
                            (scale_dim0, scale_dim1),
                            "scale",
                            shard,
                            DType::F32,
                        ) {
                            Ok(scale) => scale,
                            Err(_) => return Ok(None),
                        },
                    },
                };
                (
                    weight_scale,
                    block_size.to_vec(),
                    shard,
                    (scale_dim0, scale_dim1),
                )
            };
        let weight_scale = Self::normalize_sharded_2d(
            weight_scale,
            scale_shard,
            global_dims.0,
            global_dims.1,
            "weight_scale",
        )?;

        Ok(Some((weight, weight_scale, effective_block_size)))
    }

    fn try_load_packed_qkv(
        vb: &VarBuilder,
        hidden_sz: usize,
        q_out_dim: usize,
        kv_out_dim: usize,
        attention_bias: bool,
        comm: Rc<Comm>,
        kv_shard: Shard,
        dtype: DType,
        quant_cfg: &Option<crate::openai::models::QuantConfig>,
        quant: &Option<String>,
        k_eq_v: bool,
    ) -> Result<Option<QkvProjection>> {
        if quant.is_some() {
            return Ok(None);
        }

        let q_shard = shard(0, comm.rank(), comm.world_size());
        let q_vb = vb.pp("q_proj");
        let k_vb = vb.pp("k_proj");
        let v_vb = if k_eq_v {
            vb.pp("k_proj")
        } else {
            vb.pp("v_proj")
        };

        let is_fp8_quant = quant_cfg
            .as_ref()
            .map(|cfg| cfg.quant_method == "fp8")
            .unwrap_or(false);
        if let Some(cfg) = quant_cfg {
            if cfg.quant_method != "fp8" {
                return Ok(None);
            }
        }

        if is_fp8_quant {
            let Some(block_size) = quant_cfg
                .as_ref()
                .and_then(|cfg| cfg.weight_block_size.clone())
            else {
                candle_core::bail!("LnFp8: weight_block_size must be configured for packed qkv");
            };
            if block_size.len() != 2 {
                candle_core::bail!("LnFp8: weight_block_size must have 2 elements");
            }

            let Some((q_weight, q_scale, q_block_size)) = Self::try_load_sharded_fp8_weight_scale(
                &q_vb,
                q_out_dim,
                hidden_sz,
                q_shard,
                &block_size,
            )?
            else {
                return Ok(None);
            };
            let Some((k_weight, k_scale, k_block_size)) = Self::try_load_sharded_fp8_weight_scale(
                &k_vb,
                kv_out_dim,
                hidden_sz,
                kv_shard,
                &block_size,
            )?
            else {
                return Ok(None);
            };
            let Some((v_weight, v_scale, v_block_size)) = Self::try_load_sharded_fp8_weight_scale(
                &v_vb,
                kv_out_dim,
                hidden_sz,
                kv_shard,
                &block_size,
            )?
            else {
                return Ok(None);
            };
            if q_block_size != k_block_size || q_block_size != v_block_size {
                return Ok(None);
            }

            let local_q = q_weight.dim(0)?;
            let local_k = k_weight.dim(0)?;
            let local_v = v_weight.dim(0)?;
            let by = q_block_size[0];
            let q_global_start = q_shard.rank * local_q;
            let k_global_start = q_out_dim + kv_shard.rank * local_k;
            let v_global_start = q_out_dim + kv_out_dim + kv_shard.rank * local_v;
            if q_global_start % by != 0 || k_global_start % by != 0 || v_global_start % by != 0 {
                return Ok(None);
            }

            let packed_weight = Tensor::cat(&[&q_weight, &k_weight, &v_weight], 0)?;
            let packed_scale = Tensor::cat(&[&q_scale, &k_scale, &v_scale], 0)?;
            let packed_bias = if attention_bias {
                let q_bias = Self::load_sharded_bias(&q_vb, q_out_dim, q_shard, dtype)?;
                let k_bias = Self::load_sharded_bias(&k_vb, kv_out_dim, kv_shard, dtype)?;
                let v_bias = Self::load_sharded_bias(&v_vb, kv_out_dim, kv_shard, dtype)?;
                match (q_bias, k_bias, v_bias) {
                    (Some(qb), Some(kb), Some(vb)) => Some(Tensor::cat(&[&qb, &kb, &vb], 0)?),
                    (None, None, None) => None,
                    _ => return Ok(None),
                }
            } else {
                None
            };

            #[cfg(feature = "cuda")]
            let sm_version = attention_rs::cuda_utils::sm_version(vb.device().as_cuda_device()?)
                .unwrap_or(0) as usize;

            #[cfg(not(feature = "cuda"))]
            let sm_version = 0;

            let merged = MergedParallelColumnLinear::from_packed_local_fp8(
                packed_weight,
                packed_scale,
                packed_bias,
                q_block_size,
                sm_version,
                vec![local_q, local_k, local_v],
            );
            return Ok(Some(QkvProjection::Packed(merged)));
        }

        if quant_cfg.is_some() {
            return Ok(None);
        }

        let q_weight =
            q_vb.get_with_hints_dtype((q_out_dim, hidden_sz), "weight", q_shard, dtype)?;
        let k_weight =
            k_vb.get_with_hints_dtype((kv_out_dim, hidden_sz), "weight", kv_shard, dtype)?;
        let v_weight =
            v_vb.get_with_hints_dtype((kv_out_dim, hidden_sz), "weight", kv_shard, dtype)?;
        let q_weight =
            Self::normalize_sharded_2d(q_weight, q_shard, q_out_dim, hidden_sz, "q weight")?;
        let k_weight =
            Self::normalize_sharded_2d(k_weight, kv_shard, kv_out_dim, hidden_sz, "k weight")?;
        let v_weight =
            Self::normalize_sharded_2d(v_weight, kv_shard, kv_out_dim, hidden_sz, "v weight")?;

        let local_q = q_weight.dim(0)?;
        let local_k = k_weight.dim(0)?;
        let local_v = v_weight.dim(0)?;
        let packed_weight = Tensor::cat(&[&q_weight, &k_weight, &v_weight], 0)?;

        let packed_bias = if attention_bias {
            let q_bias = Self::load_sharded_bias(&q_vb, q_out_dim, q_shard, dtype)?;
            let k_bias = Self::load_sharded_bias(&k_vb, kv_out_dim, kv_shard, dtype)?;
            let v_bias = Self::load_sharded_bias(&v_vb, kv_out_dim, kv_shard, dtype)?;
            match (q_bias, k_bias, v_bias) {
                (Some(qb), Some(kb), Some(vb)) => Some(Tensor::cat(&[&qb, &kb, &vb], 0)?),
                (None, None, None) => None,
                _ => return Ok(None),
            }
        } else {
            None
        };

        let merged = MergedParallelColumnLinear::from_packed_local(
            packed_weight,
            packed_bias,
            vec![local_q, local_k, local_v],
        );
        Ok(Some(QkvProjection::Packed(merged)))
    }

    pub fn new(
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        cfg: &Config,
        vb: VarBuilder,
        comm: Rc<Comm>,
        sliding_window: Option<usize>,
    ) -> Result<Self> {
        Self::new_with_option(
            rotary_emb,
            cfg,
            vb.clone(),
            comm,
            sliding_window,
            false,
            false,
            None,
        )
    }

    pub fn new_with_option(
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        cfg: &Config,
        vb: VarBuilder,
        comm: Rc<Comm>,
        sliding_window: Option<usize>,
        k_eq_v: bool,
        qk_l2_norm: bool,
        attention_scale: Option<f32>,
    ) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_key_value_heads.unwrap();
        let head_dim = cfg.head_dim.unwrap_or(hidden_sz / num_heads);
        let arch = cfg
            .architectures
            .as_ref()
            .and_then(|a| a.first())
            .cloned()
            .unwrap_or_default();
        let is_gemma = matches!(
            arch.as_str(),
            "Gemma3ForConditionalGeneration" | "Gemma3ForCausalLM"
        );
        let is_qwen35_or_next = matches!(
            arch.as_str(),
            "Qwen3_5ForCausalLM"
                | "Qwen3_5ForConditionalGeneration"
                | "Qwen3_5MoeForCausalLM"
                | "Qwen3_5MoeForConditionalGeneration"
                | "Qwen3NextForCausalLM"
                | "Qwen3NextForConditionalGeneration"
                | "Qwen4ExpForCausalLM"
                | "Qwen4ExpForConditionalGeneration"
                | "Qwen4ForCausalLM"
                | "Qwen4ForConditionalGeneration"
                | "Qwen4MoeForCausalLM"
                | "Qwen4MoeForConditionalGeneration"
        );
        // MLX NVFP4 checkpoints contain the already-materialized norm weights;
        // applying the Gemma/Qwen +1 convention a second time is incorrect.
        let is_mlx_nvfp4 = cfg
            .quantization_config
            .as_ref()
            .is_some_and(|q| q.is_mlx_nvfp4);
        let qk_norm_add_one = is_gemma || (is_qwen35_or_next && !is_mlx_nvfp4);
        let attention_bias = if is_qwen35_or_next {
            cfg.use_qkv_bias.or(cfg.attention_bias).unwrap_or(false)
        } else {
            cfg.attention_bias.unwrap_or(false)
        };
        let attn_output_gate = is_qwen35_or_next;
        let q_out_dim = num_heads * head_dim * if attn_output_gate { 2 } else { 1 };
        let world_size = comm.world_size();
        let (kv_heads, kv_shard) = kv_head_shard(num_kv_heads, comm.rank(), world_size)?;
        let qkv_proj = if let Some(packed) = Self::try_load_packed_qkv(
            &vb,
            hidden_sz,
            q_out_dim,
            num_kv_heads * head_dim,
            attention_bias,
            comm.clone(),
            kv_shard,
            vb.dtype(),
            &cfg.quantization_config,
            &cfg.isq_quant,
            k_eq_v,
        )? {
            packed
        } else {
            let q_proj = TensorParallelColumnLinear::load_with_hints(
                hidden_sz,
                q_out_dim,
                attention_bias,
                vb.pp("q_proj"),
                comm.clone(),
                &cfg.isq_quant,
                &cfg.quantization_config,
            )?;
            let k_proj = TensorParallelColumnLinear::load_with_shard(
                hidden_sz,
                num_kv_heads * head_dim,
                attention_bias,
                vb.pp("k_proj"),
                kv_shard,
                &cfg.isq_quant,
                &cfg.quantization_config,
            )?;
            let high_precision_quant = cfg.isq_quant.as_deref().map(|quant| {
                crate::openai::models::layers::isq_high_precision_quant(quant).to_string()
            });
            let v_proj_quant = if cfg.quantization_config.is_some() {
                &cfg.isq_quant
            } else if cfg.isq_quant.is_some()
                && !matches!(
                    cfg.isq_quant.as_ref().unwrap().as_str(),
                    "gptq" | "awq" | "marlin"
                )
            {
                &high_precision_quant
            } else {
                &cfg.isq_quant
            };
            let v_proj = TensorParallelColumnLinear::load_with_shard(
                hidden_sz,
                num_kv_heads * head_dim,
                attention_bias,
                vb.pp(if k_eq_v { "k_proj" } else { "v_proj" }),
                kv_shard,
                v_proj_quant,
                &cfg.quantization_config,
            )?;
            QkvProjection::Separate {
                q_proj,
                k_proj,
                v_proj,
            }
        };

        let o_proj = TensorParallelRowLinear::load_with_hints(
            num_heads * head_dim,
            hidden_sz,
            false,
            vb.pp("o_proj"),
            comm.clone(),
            &cfg.isq_quant,
            &cfg.quantization_config,
        )?;

        // Match xInfer's NormX policy: quantized/F16 checkpoints evaluate
        // q/k normalization in F32, while ordinary BF16 checkpoints keep the
        // model dtype. The surrounding q/k path converts back after the norm.
        let q_norm_dtype =
            if cfg.quantization_config.is_some() || cfg.isq_quant.is_some() || cfg.is_f16_mode {
                DType::F32
            } else {
                vb.dtype()
            };
        let q_norm_perhead = rms_norm_x(
            head_dim,
            cfg.rms_norm_eps,
            vb.pp("q_norm"),
            q_norm_dtype,
            qk_norm_add_one,
        );
        let k_norm_perhead = rms_norm_x(
            head_dim,
            cfg.rms_norm_eps,
            vb.pp("k_norm"),
            q_norm_dtype,
            qk_norm_add_one,
        );

        let (q_norm, k_norm, full_dim_qk_norm) = if q_norm_perhead.is_ok() && k_norm_perhead.is_ok()
        {
            (
                Some(q_norm_perhead.unwrap()),
                Some(k_norm_perhead.unwrap()),
                false,
            )
        } else {
            let q_shard = shard(0, comm.rank(), comm.world_size());
            let q_full = rms_norm_sharded(
                num_heads * head_dim,
                cfg.rms_norm_eps,
                vb.pp("q_norm"),
                q_norm_dtype,
                qk_norm_add_one,
                q_shard,
            );
            let k_full = rms_norm_sharded(
                num_kv_heads * head_dim,
                cfg.rms_norm_eps,
                vb.pp("k_norm"),
                q_norm_dtype,
                qk_norm_add_one,
                kv_shard,
            );
            if q_full.is_ok() && k_full.is_ok() {
                (Some(q_full.unwrap()), Some(k_full.unwrap()), true)
            } else {
                (None, None, false)
            }
        };

        let is_gemma4 = arch == "Gemma4ForConditionalGeneration" || arch == "Gemma4ForCausalLM";
        let v_norm_eps = if is_gemma4 {
            Some(cfg.rms_norm_eps)
        } else {
            None
        };
        assert!(cfg.num_attention_heads >= comm.world_size());
        assert!(cfg.num_attention_heads % comm.world_size() == 0);

        let attention_heads = cfg.num_attention_heads / comm.world_size();
        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: attention_heads,
            num_kv_heads: kv_heads,
            head_dim,
            rotary_emb,
            attn: PagedAttention::new(
                attention_heads,
                head_dim,
                attention_scale.unwrap_or(1. / ((head_dim as f32).sqrt())),
                Some(kv_heads),
                sliding_window,
                vb.device().clone(),
                None,
                cfg.kvcache_dtype.is_fp8_keys(),
            )?,
            softcapping: cfg.attn_logit_softcapping,
            dtype: vb.dtype(),
            attn_output_gate,
            full_dim_qk_norm,
            qk_l2_norm,
            promote_qk_to_f32: cfg.higher_precision_required() || qk_l2_norm,
            q_norm_dtype,
            v_norm_eps,
        })
    }

    /// Prepare q/k for RoPE using the same precision contract as xInfer.
    fn prepare_qk_for_rope(
        &self,
        q: Tensor,
        k: Tensor,
        seq_len: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (q, k) = if self.promote_qk_to_f32 && q.dtype() != DType::F32 {
            (q.to_dtype(DType::F32)?, k.to_dtype(DType::F32)?)
        } else {
            (q, k)
        };

        let (q, k) = if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            let input_q_dtype = q.dtype();
            let input_k_dtype = k.dtype();
            let q = if input_q_dtype != self.q_norm_dtype {
                q.to_dtype(self.q_norm_dtype)?
            } else {
                q
            };
            let k = if input_k_dtype != self.q_norm_dtype {
                k.to_dtype(self.q_norm_dtype)?
            } else {
                k
            };
            let (q, k) = if self.full_dim_qk_norm {
                let q_2d = q.reshape((seq_len, self.num_heads * self.head_dim))?;
                let k_2d = k.reshape((seq_len, self.num_kv_heads * self.head_dim))?;
                (
                    q_norm
                        .forward(&q_2d)?
                        .reshape((seq_len, self.num_heads, self.head_dim))?,
                    k_norm
                        .forward(&k_2d)?
                        .reshape((seq_len, self.num_kv_heads, self.head_dim))?,
                )
            } else {
                let q_flat = q.flatten(0, 1)?;
                let k_flat = k.flatten(0, 1)?;
                (
                    q_norm
                        .forward(&q_flat)?
                        .reshape((seq_len, self.num_heads, self.head_dim))?,
                    k_norm.forward(&k_flat)?.reshape((
                        seq_len,
                        self.num_kv_heads,
                        self.head_dim,
                    ))?,
                )
            };
            let q = if q.dtype() != input_q_dtype {
                q.to_dtype(input_q_dtype)?
            } else {
                q
            };
            let k = if k.dtype() != input_k_dtype {
                k.to_dtype(input_k_dtype)?
            } else {
                k
            };
            (q, k)
        } else {
            (q, k)
        };

        Ok((q, k))
    }

    pub fn forward_ext(
        &self,
        xs: &Tensor,
        rotary_emb: Option<&ScalingRotaryEmbedding>,
        attention_mask: Option<&Vec<Tensor>>,
        input_positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        q_scale: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_inner(
            xs,
            rotary_emb,
            attention_mask,
            input_positions,
            cache,
            input_metadata,
            q_scale,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        xs: &Tensor,
        rotary_emb: Option<&ScalingRotaryEmbedding>,
        attention_mask: Option<&Vec<Tensor>>,
        input_positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        q_scale: Option<&Tensor>,
        qsa: Option<(&Tensor, usize)>,
    ) -> Result<Tensor> {
        let (seq_len, _) = xs.dims2()?;

        let (query_states, key_states, value_states) = match &self.qkv_proj {
            QkvProjection::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => (
                q_proj.forward(xs)?,
                k_proj.forward(xs)?,
                v_proj.forward(xs)?,
            ),
            QkvProjection::Packed(qkv_proj) => {
                let qkv = qkv_proj.forward(xs)?;
                if qkv.len() != 3 {
                    candle_core::bail!(
                        "Expected 3 outputs from packed qkv projection, got {}",
                        qkv.len()
                    );
                }
                (qkv[0].clone(), qkv[1].clone(), qkv[2].clone())
            }
        };

        let local_q_dim = self.num_heads * self.head_dim;
        let (query_states, q_gate) = if self.attn_output_gate {
            let q_dim = query_states.dim(1)?;
            if q_dim != local_q_dim * 2 {
                candle_core::bail!(
                    "q_proj output dim mismatch for gated attention, expected {}, got {}",
                    local_q_dim * 2,
                    q_dim
                );
            }
            let q_gate = query_states.reshape((seq_len, self.num_heads, self.head_dim * 2))?;
            let q = q_gate.narrow(2, 0, self.head_dim)?;
            let gate = q_gate.narrow(2, self.head_dim, self.head_dim)?;
            (
                q.reshape((seq_len, local_q_dim))?,
                Some(gate.reshape((seq_len, local_q_dim))?),
            )
        } else {
            (query_states, None)
        };

        let q = query_states.reshape((seq_len, self.num_heads, self.head_dim))?;
        let k = key_states.reshape((seq_len, self.num_kv_heads, self.head_dim))?;
        let v = value_states.reshape((seq_len, self.num_kv_heads, self.head_dim))?;

        let (q, k) = self.prepare_qk_for_rope(q, k, seq_len)?;

        let (mut q, mut k) = if let Some(rotary_emb) = rotary_emb {
            rotary_emb.apply_rotary_emb(&q, &k, input_positions)?
        } else {
            (q, k)
        };
        if self.qk_l2_norm {
            let q_rms = (q.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-5)?.sqrt()?;
            let k_rms = (k.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-5)?.sqrt()?;
            q = q.broadcast_div(&q_rms)?;
            k = k.broadcast_div(&k_rms)?;
        }
        if let Some(scale) = q_scale {
            let scale = scale.reshape((seq_len, 1, 1))?;
            q = q.broadcast_mul(&scale.to_dtype(q.dtype())?)?;
        }
        let (q, k) = (q.to_dtype(self.dtype)?, k.to_dtype(self.dtype)?);
        let v = if v.dtype() != self.dtype {
            v.to_dtype(self.dtype)?
        } else {
            v
        };

        let v = if let Some(eps) = self.v_norm_eps {
            let orig_dtype = v.dtype();
            let v_f32 = v.to_dtype(DType::F32)?;
            let mean_sq = v_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
            let rms = (mean_sq + eps)?.sqrt()?;
            v_f32.broadcast_div(&rms)?.to_dtype(orig_dtype)?
        } else {
            v
        };

        let y = if let Some((selected_groups, compress_ratio)) = qsa {
            let (key_cache, value_cache) = cache.ok_or_else(|| {
                candle_core::Error::Msg("Qwen4 QSA requires paged K/V cache tensors".into())
            })?;
            self.attn.forward_qsa_sparse(
                &q,
                &k,
                &v,
                key_cache,
                value_cache,
                selected_groups,
                input_positions,
                input_metadata,
                compress_ratio,
                self.num_kv_heads,
                self.head_dim,
                self.softcapping,
            )?
        } else {
            self.attn.forward(
                &q,
                &k,
                &v,
                attention_mask,
                cache.map(|(k_, _)| k_.clone()),
                cache.map(|(_, v_)| v_.clone()),
                input_metadata,
                self.softcapping,
            )?
        }
        .reshape((seq_len, ()))?;

        let y = if let Some(gate) = q_gate {
            let gate = if gate.dtype() != y.dtype() {
                gate.to_dtype(y.dtype())?
            } else {
                gate
            };
            y.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?
        } else {
            y
        };

        let y = self.o_proj.forward(&y.to_dtype(xs.dtype())?)?;
        Ok(y)
    }

    /// Qwen4 QSA uses the normal model projections and normalization, then
    /// asks attention-rs to visit only the compressed cache groups selected by
    /// the QSA indexer. K/V updates still use the shared paged cache.
    pub fn forward_qsa_sparse(
        &self,
        xs: &Tensor,
        input_positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        selected_groups: &Tensor,
        compress_ratio: usize,
    ) -> Result<Tensor> {
        self.forward_inner(
            xs,
            Some(self.rotary_emb.as_ref()),
            None,
            input_positions,
            cache,
            input_metadata,
            None,
            Some((selected_groups, compress_ratio)),
        )
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Vec<Tensor>>,
        input_positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        self.forward_ext(
            xs,
            Some(self.rotary_emb.as_ref()),
            attention_mask,
            input_positions,
            cache,
            input_metadata,
            None,
        )
    }

    /// Single-token attention without KV cache or paged attention.
    ///
    /// Qwen3.5 MTP drafting uses this for the lightweight MTP head. For a
    /// single query/key/value row, the attention weights are a 1x1 softmax, so
    /// the attention output is the value projection after any GQA expansion.
    pub fn forward_single_token_no_cache(
        &self,
        xs: &Tensor,
        rotary_emb: &ScalingRotaryEmbedding,
        input_positions: &Tensor,
    ) -> Result<Tensor> {
        let (seq_len, _) = xs.dims2()?;
        if seq_len != 1 {
            candle_core::bail!(
                "forward_single_token_no_cache expects one token, got {}",
                seq_len
            );
        }

        let (query_states, key_states, value_states) = match &self.qkv_proj {
            QkvProjection::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => (
                q_proj.forward(xs)?,
                k_proj.forward(xs)?,
                v_proj.forward(xs)?,
            ),
            QkvProjection::Packed(qkv_proj) => {
                let qkv = qkv_proj.forward(xs)?;
                if qkv.len() != 3 {
                    candle_core::bail!(
                        "Expected 3 outputs from packed qkv projection, got {}",
                        qkv.len()
                    );
                }
                (qkv[0].clone(), qkv[1].clone(), qkv[2].clone())
            }
        };

        let local_q_dim = self.num_heads * self.head_dim;
        let (query_states, q_gate) = if self.attn_output_gate {
            let q_dim = query_states.dim(1)?;
            if q_dim != local_q_dim * 2 {
                candle_core::bail!(
                    "q_proj output dim mismatch for gated attention, expected {}, got {}",
                    local_q_dim * 2,
                    q_dim
                );
            }
            let q_gate = query_states.reshape((seq_len, self.num_heads, self.head_dim * 2))?;
            let q = q_gate.narrow(2, 0, self.head_dim)?;
            let gate = q_gate.narrow(2, self.head_dim, self.head_dim)?;
            (
                q.reshape((seq_len, local_q_dim))?,
                Some(gate.reshape((seq_len, local_q_dim))?),
            )
        } else {
            (query_states, None)
        };

        let q = query_states.reshape((seq_len, self.num_heads, self.head_dim))?;
        let k = key_states.reshape((seq_len, self.num_kv_heads, self.head_dim))?;
        let v = value_states.reshape((seq_len, self.num_kv_heads, self.head_dim))?;

        let (q, k) = self.prepare_qk_for_rope(q, k, seq_len)?;

        let rope_dtype = rotary_emb.0.cos.dtype();
        let q = if q.dtype() != rope_dtype {
            q.to_dtype(rope_dtype)?
        } else {
            q
        };
        let k = if k.dtype() != rope_dtype {
            k.to_dtype(rope_dtype)?
        } else {
            k
        };
        let (mut q, mut k) = rotary_emb.apply_rotary_emb(&q, &k, input_positions)?;
        if self.qk_l2_norm {
            let q_rms = (q.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-5)?.sqrt()?;
            let k_rms = (k.sqr()?.mean_keepdim(candle_core::D::Minus1)? + 1e-5)?.sqrt()?;
            q = q.broadcast_div(&q_rms)?;
            k = k.broadcast_div(&k_rms)?;
        }
        drop(q);
        drop(k);

        let mut v = if v.dtype() != self.dtype {
            v.to_dtype(self.dtype)?
        } else {
            v
        };
        if let Some(eps) = self.v_norm_eps {
            let orig_dtype = v.dtype();
            let v_f32 = v.to_dtype(DType::F32)?;
            let mean_sq = v_f32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
            let rms = (mean_sq + eps)?.sqrt()?;
            v = v_f32.broadcast_div(&rms)?.to_dtype(orig_dtype)?;
        }

        let groups = self.num_heads / self.num_kv_heads;
        let y = if groups > 1 {
            v.unsqueeze(2)?
                .expand((seq_len, self.num_kv_heads, groups, self.head_dim))?
                .reshape((seq_len, self.num_heads * self.head_dim))?
        } else {
            v.reshape((seq_len, self.num_heads * self.head_dim))?
        };
        let y = if let Some(gate) = q_gate {
            let gate = if gate.dtype() != y.dtype() {
                gate.to_dtype(y.dtype())?
            } else {
                gate
            };
            y.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?
        } else {
            y
        };

        self.o_proj.forward(&y.to_dtype(xs.dtype())?)
    }
}

pub struct QuantizedAttention {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_wqkv: Option<QMatMul>,
    qkv_splits: Option<[usize; 3]>,
    attention_bqkv: Option<Tensor>,
    attention_bq: Option<Tensor>,
    attention_bk: Option<Tensor>,
    attention_bv: Option<Tensor>,
    attention_wo: QMatMul,
    q_norm: Option<QRmsNorm>,
    k_norm: Option<QRmsNorm>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    attn_output_gate: bool,
    attn: PagedAttention,
    rotary_emb: Arc<ScalingRotaryEmbedding>,
    dtype: DType,
    #[cfg(feature = "nccl")]
    all_reduce: Option<AllReduce>,
}

impl QuantizedAttention {
    pub fn new(
        config: &Config,
        vb: &QVarBuilder,
        prefix: &str,
        device: &Device,
        dtype: DType,
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        sliding_window: Option<usize>,
        rank: usize,
        world_size: usize,
        #[allow(unused_variables)] comm: Rc<Comm>,
    ) -> Result<Self> {
        let prefix_vb = vb.pp(prefix);
        let n_kv_head_global = config
            .num_key_value_heads
            .unwrap_or(config.num_attention_heads);
        let (_, kv_shard) = kv_head_shard(n_kv_head_global, rank, world_size)?;
        let attention_wq = prefix_vb.get_sharded_no_shape("attn_q.weight", 0, rank, world_size)?;
        let attention_wk = prefix_vb.get_sharded_no_shape(
            "attn_k.weight",
            0,
            kv_shard.rank,
            kv_shard.world_size,
        )?;
        let attention_wv = prefix_vb.get_sharded_no_shape(
            "attn_v.weight",
            0,
            kv_shard.rank,
            kv_shard.world_size,
        )?;

        let attention_bq = prefix_vb.get_no_shape("attn_q.bias");
        let attention_bk = prefix_vb.get_no_shape("attn_k.bias");
        let attention_bv = prefix_vb.get_no_shape("attn_v.bias");

        let attention_bq = if let Ok(bq) = attention_bq {
            let b = bq.dequantize(device)?.to_dtype(DType::F32)?;
            if world_size > 1 {
                let chunk = b.dim(0)? / world_size;
                Some(b.narrow(0, rank * chunk, chunk)?.contiguous()?)
            } else {
                Some(b)
            }
        } else {
            None
        };

        let attention_bk = if let Ok(bk) = attention_bk {
            let b = bk.dequantize(device)?.to_dtype(DType::F32)?;
            if kv_shard.world_size > 1 {
                let chunk = b.dim(0)? / kv_shard.world_size;
                Some(b.narrow(0, kv_shard.rank * chunk, chunk)?.contiguous()?)
            } else {
                Some(b)
            }
        } else {
            None
        };

        let attention_bv = if let Ok(bv) = attention_bv {
            let b = bv.dequantize(device)?.to_dtype(DType::F32)?;
            if kv_shard.world_size > 1 {
                let chunk = b.dim(0)? / kv_shard.world_size;
                Some(b.narrow(0, kv_shard.rank * chunk, chunk)?.contiguous()?)
            } else {
                Some(b)
            }
        } else {
            None
        };

        let attention_wo =
            prefix_vb.get_sharded_no_shape("attn_output.weight", 1, rank, world_size)?;

        let (q_norm, k_norm) = {
            let q_norm = prefix_vb.get_no_shape("attn_q_norm.weight");
            let k_norm = prefix_vb.get_no_shape("attn_k_norm.weight");
            match (q_norm, k_norm) {
                (Ok(q_norm), Ok(k_norm)) => {
                    let q_norm = QRmsNorm::from_arc_qtensor(q_norm, config.rms_norm_eps)?;
                    let k_norm = QRmsNorm::from_arc_qtensor(k_norm, config.rms_norm_eps)?;
                    (Some(q_norm), Some(k_norm))
                }
                _ => (None, None),
            }
        };

        let head_dim = config
            .head_dim
            .unwrap_or(config.hidden_size / config.num_attention_heads);
        let n_head = config.num_attention_heads / world_size;
        let (n_kv_head, _) = kv_head_shard(n_kv_head_global, rank, world_size)?;
        let expected_q_dim = n_head * head_dim;
        let q_out_dim = attention_wq.shape().dims()[0];
        let attn_output_gate = q_out_dim == expected_q_dim * 2;

        // GGUF Q/K/V tensors share the same input width and quantization
        // format. Concatenate their quantized rows directly so decoding can
        // use one quantized matvec without dequantizing and requantizing.
        let packed_qkv = if attention_wq.dtype() == attention_wk.dtype()
            && attention_wq.dtype() == attention_wv.dtype()
            && attention_wq.shape().dims().len() == 2
            && attention_wk.shape().dims().len() == 2
            && attention_wv.shape().dims().len() == 2
            && attention_wq.shape().dims()[1] == attention_wk.shape().dims()[1]
            && attention_wq.shape().dims()[1] == attention_wv.shape().dims()[1]
        {
            candle_core::quantized::QTensor::cat_rows(&[
                attention_wq.as_ref(),
                attention_wk.as_ref(),
                attention_wv.as_ref(),
            ])
            .ok()
        } else {
            None
        };
        let qkv_splits = packed_qkv.as_ref().map(|_| {
            [
                attention_wq.shape().dims()[0],
                attention_wk.shape().dims()[0],
                attention_wv.shape().dims()[0],
            ]
        });
        let packed_qkv = packed_qkv.and_then(|weight| QMatMul::from_qtensor(weight).ok());
        let attention_bqkv = match (&attention_bq, &attention_bk, &attention_bv) {
            (Some(q), Some(k), Some(v)) => Tensor::cat(&[q, k, v], 0).ok(),
            (None, None, None) => None,
            _ => None,
        };

        Ok(QuantizedAttention {
            attention_wq: QMatMul::from_arc(attention_wq)?,
            attention_wk: QMatMul::from_arc(attention_wk)?,
            attention_wv: QMatMul::from_arc(attention_wv)?,
            attention_wqkv: packed_qkv,
            qkv_splits: qkv_splits.filter(|_| {
                attention_bqkv.is_some()
                    || (attention_bq.is_none() && attention_bk.is_none() && attention_bv.is_none())
            }),
            attention_bqkv,
            attention_bq,
            attention_bk,
            attention_bv,
            attention_wo: QMatMul::from_arc(attention_wo)?,
            q_norm,
            k_norm,
            n_head,
            n_kv_head,
            head_dim,
            attn_output_gate,
            attn: PagedAttention::new(
                n_head,
                head_dim,
                1. / ((head_dim as f32).sqrt()),
                Some(n_kv_head),
                sliding_window,
                device.clone(),
                None,
                config.kvcache_dtype.is_fp8_keys(),
            )?,
            rotary_emb: rotary_emb.clone(),
            dtype,
            #[cfg(feature = "nccl")]
            all_reduce: if world_size > 1 {
                Some(AllReduce::new(comm))
            } else {
                None
            },
        })
    }

    #[allow(unused_mut)]
    pub fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Vec<Tensor>>,
        input_positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        let (seq_len, _) = x.dims2()?;

        let (q_raw, k, v) = if let (Some(qkv), Some([q_size, k_size, v_size])) =
            (&self.attention_wqkv, self.qkv_splits)
        {
            let mut fused = qmatmul_forward(qkv, x)?;
            if let Some(bias) = &self.attention_bqkv {
                fused = fused.broadcast_add(bias)?;
            }
            let q = fused.narrow(1, 0, q_size)?.contiguous()?;
            let k = fused.narrow(1, q_size, k_size)?.contiguous()?;
            let v = fused.narrow(1, q_size + k_size, v_size)?.contiguous()?;
            (q, k, v)
        } else {
            let q_raw = qmatmul_forward(&self.attention_wq, x)?;
            let k = qmatmul_forward(&self.attention_wk, x)?;
            let v = qmatmul_forward(&self.attention_wv, x)?;
            let q_raw = if let Some(bq) = &self.attention_bq {
                q_raw.broadcast_add(bq)?
            } else {
                q_raw
            };
            let k = if let Some(bk) = &self.attention_bk {
                k.broadcast_add(bk)?
            } else {
                k
            };
            let v = if let Some(bv) = &self.attention_bv {
                v.broadcast_add(bv)?
            } else {
                v
            };
            (q_raw, k, v)
        };

        let local_q_dim = self.n_head * self.head_dim;
        let (q_linear, gate) = if self.attn_output_gate {
            let q_gate = q_raw.reshape((seq_len, self.n_head, self.head_dim * 2))?;
            let q = q_gate.narrow(2, 0, self.head_dim)?;
            let gate = q_gate.narrow(2, self.head_dim, self.head_dim)?;
            (
                q.reshape((seq_len, local_q_dim))?,
                Some(gate.reshape((seq_len, local_q_dim))?),
            )
        } else {
            (q_raw, None)
        };

        let q = q_linear.reshape((seq_len, self.n_head, self.head_dim))?;
        let k = k.reshape((seq_len, self.n_kv_head, self.head_dim))?;
        let v = v.reshape((seq_len, self.n_kv_head, self.head_dim))?;

        let (q, k) = if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            // Per‑head RMSNorm in qwen3
            let q_flat = q.flatten(0, 1)?;
            let k_flat = k.flatten(0, 1)?;

            // q_norm and k_norm weights stored in f32 format in qwen3 gguf
            let q_flat = q_norm.forward(&q_flat)?;
            let k_flat = k_norm.forward(&k_flat)?;

            let q = q_flat.reshape((seq_len, self.n_head, self.head_dim))?;
            let k = k_flat.reshape((seq_len, self.n_kv_head, self.head_dim))?;

            (q, k)
        } else {
            (q, k)
        };

        let (q, k) = self.rotary_emb.apply_rotary_emb(&q, &k, input_positions)?;
        let (q, k, v) = (
            q.to_dtype(self.dtype)?,
            k.to_dtype(self.dtype)?,
            v.to_dtype(self.dtype)?,
        );

        let y = self
            .attn
            .forward(
                &q,
                &k,
                &v,
                mask,
                cache.map(|(k_, _)| k_.clone()),
                cache.map(|(_, v_)| v_.clone()),
                input_metadata,
                None,
            )?
            .reshape((seq_len, ()))?;

        let y = if let Some(gate) = gate {
            let gate = gate.to_dtype(y.dtype())?;
            y.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?
        } else {
            y
        };

        let mut y = qmatmul_forward(&self.attention_wo, &y.to_dtype(DType::F32)?)?;
        #[cfg(feature = "nccl")]
        if let Some(all_reduce) = &self.all_reduce {
            y = all_reduce.apply(&y.to_dtype(self.dtype)?)?;
            y = y.to_dtype(DType::F32)?;
        }
        Ok(y)
    }

    pub fn forward_single_token_no_cache(
        &self,
        x: &Tensor,
        input_positions: &Tensor,
    ) -> Result<Tensor> {
        let (seq_len, _) = x.dims2()?;
        if seq_len != 1 {
            candle_core::bail!(
                "quantized forward_single_token_no_cache expects one token, got {}",
                seq_len
            );
        }

        let q_raw = qmatmul_forward(&self.attention_wq, x)?;
        let k = qmatmul_forward(&self.attention_wk, x)?;
        let v = qmatmul_forward(&self.attention_wv, x)?;

        let q_raw = if let Some(bq) = &self.attention_bq {
            q_raw.broadcast_add(&bq.to_dtype(q_raw.dtype())?)?
        } else {
            q_raw
        };
        let k = if let Some(bk) = &self.attention_bk {
            k.broadcast_add(&bk.to_dtype(k.dtype())?)?
        } else {
            k
        };
        let v = if let Some(bv) = &self.attention_bv {
            v.broadcast_add(&bv.to_dtype(v.dtype())?)?
        } else {
            v
        };

        let local_q_dim = self.n_head * self.head_dim;
        let (q_linear, gate) = if self.attn_output_gate {
            let q_dim = q_raw.dim(1)?;
            if q_dim != local_q_dim * 2 {
                candle_core::bail!(
                    "quantized q_proj output dim mismatch for gated attention, expected {}, got {}",
                    local_q_dim * 2,
                    q_dim
                );
            }
            let q_gate = q_raw.reshape((seq_len, self.n_head, self.head_dim * 2))?;
            let q = q_gate.narrow(2, 0, self.head_dim)?;
            let gate = q_gate.narrow(2, self.head_dim, self.head_dim)?;
            (
                q.reshape((seq_len, local_q_dim))?,
                Some(gate.reshape((seq_len, local_q_dim))?),
            )
        } else {
            (q_raw, None)
        };

        let q = q_linear.reshape((seq_len, self.n_head, self.head_dim))?;
        let k = k.reshape((seq_len, self.n_kv_head, self.head_dim))?;
        let v = v.reshape((seq_len, self.n_kv_head, self.head_dim))?;

        let (q, k) = if let (Some(q_norm), Some(k_norm)) = (&self.q_norm, &self.k_norm) {
            let q_flat = q.flatten(0, 1)?;
            let k_flat = k.flatten(0, 1)?;
            (
                q_norm
                    .forward(&q_flat)?
                    .reshape((seq_len, self.n_head, self.head_dim))?,
                k_norm
                    .forward(&k_flat)?
                    .reshape((seq_len, self.n_kv_head, self.head_dim))?,
            )
        } else {
            (q, k)
        };

        let rope_dtype = self.rotary_emb.0.cos.dtype();
        let q = if q.dtype() != rope_dtype {
            q.to_dtype(rope_dtype)?
        } else {
            q
        };
        let k = if k.dtype() != rope_dtype {
            k.to_dtype(rope_dtype)?
        } else {
            k
        };
        let (q, k) = self.rotary_emb.apply_rotary_emb(&q, &k, input_positions)?;
        drop(q);
        drop(k);

        let v = if v.dtype() != self.dtype {
            v.to_dtype(self.dtype)?
        } else {
            v
        };
        let groups = self.n_head / self.n_kv_head;
        let y = if groups > 1 {
            v.unsqueeze(2)?
                .expand((seq_len, self.n_kv_head, groups, self.head_dim))?
                .reshape((seq_len, self.n_head * self.head_dim))?
        } else {
            v.reshape((seq_len, self.n_head * self.head_dim))?
        };
        let y = if let Some(gate) = gate {
            let gate = if gate.dtype() != y.dtype() {
                gate.to_dtype(y.dtype())?
            } else {
                gate
            };
            y.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?
        } else {
            y
        };

        let mut y = qmatmul_forward(&self.attention_wo, &y.to_dtype(DType::F32)?)?;
        #[cfg(feature = "nccl")]
        if let Some(all_reduce) = &self.all_reduce {
            y = all_reduce.apply(&y.to_dtype(self.dtype)?)?;
            y = y.to_dtype(DType::F32)?;
        }
        Ok(y)
    }
}

use crate::openai::distributed::{Comm, ReplicatedLinear, VarBuilder};
use crate::openai::models::layers::mlp::Mlp;
use crate::openai::models::layers::others::{rms_norm, NormX};
use crate::openai::models::Config;
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::Module;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Mutex;

/// DFlash2 keeps a bounded projected hidden-state context for each request.
pub const DFLASH_CONTEXT_WINDOW: usize = 512;

#[derive(Debug, Clone, serde::Deserialize)]
pub struct DFlashConfig {
    #[serde(default)]
    pub block_size: Option<usize>,
    pub mask_token_id: Option<u32>,
    pub target_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub conv_group_size: Option<usize>,
    #[serde(default)]
    pub conv_kernel_size: Option<usize>,
    #[serde(default)]
    pub selector_rank: Option<usize>,
    #[serde(default)]
    pub selector_top_k: Option<usize>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct DFlashModelConfig {
    #[serde(default)]
    pub architectures: Option<Vec<String>>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub head_dim: Option<usize>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: Option<f64>,
    pub attention_bias: Option<bool>,
    #[serde(default)]
    pub block_size: Option<usize>,
    pub num_target_layers: Option<usize>,
    #[serde(default)]
    pub dflash_config: Option<DFlashConfig>,
    pub hidden_act: Option<String>,
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub is_causal: Option<bool>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
}

impl DFlashModelConfig {
    pub fn is_dflash2(&self) -> bool {
        self.architectures
            .as_ref()
            .and_then(|architectures| architectures.first())
            .is_some_and(|architecture| architecture.contains("DFlash2"))
            || self
                .dflash_config
                .as_ref()
                .is_some_and(|config| config.selector_top_k.is_some())
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn block_size(&self) -> usize {
        self.block_size
            .or_else(|| self.dflash_config.as_ref().and_then(|c| c.block_size))
            .unwrap_or(1)
    }

    pub fn rope_theta(&self) -> f64 {
        self.rope_theta
            .or_else(|| {
                self.rope_parameters
                    .as_ref()
                    .and_then(|parameters| parameters.get("rope_theta"))
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(10000.0)
    }

    pub fn target_layer_ids(&self) -> Vec<usize> {
        self.dflash_config
            .as_ref()
            .and_then(|c| c.target_layer_ids.clone())
            .unwrap_or_else(|| {
                self.num_target_layers
                    .map(|count| build_target_layer_ids(count, self.num_hidden_layers))
                    .unwrap_or_default()
            })
    }

    pub(crate) fn validate_target(
        &self,
        layers: usize,
        hidden_size: usize,
        vocab_size: Option<usize>,
        requested: Option<usize>,
    ) -> Result<usize> {
        let ids = self.target_layer_ids();
        if ids.is_empty()
            || ids.iter().any(|&i| i >= layers)
            || ids.windows(2).any(|w| w[0] >= w[1])
        {
            candle_core::bail!(
                "DFlash2 needs increasing target layer IDs in 0..{layers}, got {ids:?}"
            );
        }
        if self.hidden_size != hidden_size
            || vocab_size.is_some_and(|v| v != self.vocab_size)
            || self
                .mask_token_id()
                .is_some_and(|id| id as usize >= self.vocab_size)
        {
            candle_core::bail!("DFlash2 hidden size, vocabulary or mask token incompatible with target (hidden={hidden_size}, vocab={vocab_size:?})");
        }
        let block = self.block_size();
        let proposals = requested.unwrap_or_else(|| block.saturating_sub(1));
        if proposals == 0 || proposals >= block || block >= self.max_position_embeddings {
            candle_core::bail!("Invalid DFlash2 proposal count {proposals} for block size {block} (includes anchor)");
        }
        Ok(proposals)
    }

    pub fn mask_token_id(&self) -> Option<u32> {
        self.dflash_config.as_ref().and_then(|c| c.mask_token_id)
    }

    fn validate(&self) -> Result<()> {
        if !self.is_dflash2() {
            candle_core::bail!("DFlash2 config metadata is missing");
        }
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_target_layers == Some(0)
            || self.intermediate_size == 0
            || self.vocab_size == 0
            || self.max_position_embeddings == 0
        {
            candle_core::bail!("DFlash2 config contains a zero-sized model dimension");
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.num_attention_heads % self.num_key_value_heads != 0
        {
            candle_core::bail!(
                "DFlash2 attention heads must be non-zero and num_attention_heads must be divisible by num_key_value_heads"
            );
        }
        if self.head_dim() == 0 {
            candle_core::bail!("DFlash2 head_dim must be non-zero");
        }
        let dflash_config = self
            .dflash_config
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("DFlash2 config is missing dflash_config"))?;
        if self.block_size() == 0
            || dflash_config.conv_group_size.unwrap_or(0) == 0
            || dflash_config.conv_kernel_size.unwrap_or(0) == 0
            || dflash_config.selector_rank.unwrap_or(0) == 0
            || dflash_config.selector_top_k.unwrap_or(0) == 0
        {
            candle_core::bail!(
                "DFlash2 config contains a zero-valued kernel or selector parameter"
            );
        }
        if self.hidden_size % dflash_config.conv_group_size.unwrap() != 0 {
            candle_core::bail!(
                "DFlash2 convolution group size {} must divide hidden size {}",
                dflash_config.conv_group_size.unwrap(),
                self.hidden_size
            );
        }
        if dflash_config.selector_top_k.unwrap() > self.vocab_size {
            candle_core::bail!(
                "DFlash2 selector_top_k {} exceeds vocab_size {}",
                dflash_config.selector_top_k.unwrap(),
                self.vocab_size
            );
        }
        if let Some(mask_token_id) = dflash_config.mask_token_id {
            if mask_token_id as usize >= self.vocab_size {
                candle_core::bail!(
                    "DFlash2 mask_token_id {} is outside vocab_size {}",
                    mask_token_id,
                    self.vocab_size
                );
            }
        }
        let target_layer_ids = self.target_layer_ids();
        if target_layer_ids.is_empty()
            || target_layer_ids
                .iter()
                .any(|&layer_id| self.num_target_layers.is_some_and(|n| layer_id >= n))
        {
            candle_core::bail!(
                "DFlash2 target_layer_ids must be non-empty and smaller than num_target_layers"
            );
        }
        Ok(())
    }

    pub fn to_config(&self) -> Config {
        Config {
            architectures: None,
            head_dim: self.head_dim,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: Some(self.num_key_value_heads),
            max_position_embeddings: Some(self.max_position_embeddings),
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            max_seq_len: self.max_position_embeddings,
            intermediate_size: self.intermediate_size,
            rms_norm_eps: self.rms_norm_eps,
            vocab_size: self.vocab_size,
            rope_theta: self.rope_theta(),
            rope_local_base_freq: None,
            attention_bias: self.attention_bias,
            use_qkv_bias: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            tie_word_embeddings: false,
            bos_token_id: None,
            eos_token_id: None,
            sliding_window: self.sliding_window,
            sliding_window_pattern: None,
            original_max_position_embeddings: None,
            partial_rotary_factor: None,
            qk_layernorm: false,
            custom_stop_tokens: None,
            hidden_act: Some(candle_nn::Activation::Silu),
            hidden_activation: None,
            rope_scaling: None,
            moe_config: None,
            quantization_config: None,
            isq_quant: None,
            kvcache_dtype: crate::openai::models::KvCacheDtype::Auto,
            extra_config_json: None,
            is_f16_mode: false,
            mtp_enabled: false,
            mtp_max_verify_tokens: 0,
        }
    }
}

fn build_target_layer_ids(num_target_layers: usize, num_draft_layers: usize) -> Vec<usize> {
    if num_draft_layers == 0 || num_target_layers == 0 {
        return Vec::new();
    }
    if num_draft_layers == 1 {
        return vec![num_target_layers / 2];
    }
    let start = 1usize;
    let end = num_target_layers.saturating_sub(3).max(start);
    let span = end.saturating_sub(start);
    (0..num_draft_layers)
        .map(|i| start + (i * span) / (num_draft_layers - 1))
        .collect()
}

fn rotate_half(xs: &Tensor) -> Result<Tensor> {
    let last_dim = xs.dim(D::Minus1)?;
    let half = last_dim / 2;
    let x1 = xs.narrow(D::Minus1, 0, half)?;
    let x2 = xs.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn apply_rotary_pos_emb(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let cos = cos.unsqueeze(1)?;
    let sin = sin.unsqueeze(1)?;

    let q_len = q.dim(2)?;
    let cos_len = cos.dim(2)?;

    let cos_q = if cos_len > q_len {
        cos.narrow(2, cos_len - q_len, q_len)?
    } else {
        cos.clone()
    };
    let sin_q = if cos_len > q_len {
        sin.narrow(2, cos_len - q_len, q_len)?
    } else {
        sin.clone()
    };

    let q_embed = (q.broadcast_mul(&cos_q)? + rotate_half(q)?.broadcast_mul(&sin_q)?)?;
    let k_embed = (k.broadcast_mul(&cos)? + rotate_half(k)?.broadcast_mul(&sin)?)?;

    Ok((q_embed, k_embed))
}

/// Optional sliding-window bias for draft queries over [ctx | noise].
/// Causal drafts (including Qwen4) also mask future proposal positions.
pub(crate) fn build_dflash_attn_bias(
    ctx_len: usize,
    q_len: usize,
    sliding_window: Option<usize>,
    is_causal: bool,
    dtype: DType,
    device: &Device,
) -> Result<Option<Tensor>> {
    let kv_len = ctx_len + q_len;
    let window = sliding_window.unwrap_or(usize::MAX);
    // Full attention when the whole sequence fits in the window and we are non-causal.
    if !is_causal && kv_len <= window {
        return Ok(None);
    }
    let mut bias = vec![0f32; q_len * kv_len];
    for i in 0..q_len {
        let abs_q = ctx_len + i;
        let oldest = abs_q.saturating_add(1).saturating_sub(window);
        let newest = if is_causal {
            abs_q
        } else {
            (abs_q + window.saturating_sub(1)).min(kv_len.saturating_sub(1))
        };
        let row = i * kv_len;
        for j in 0..kv_len {
            if j < oldest || j > newest || (is_causal && j > abs_q) {
                bias[row + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Some(
        Tensor::from_vec(bias, (1, 1, q_len, kv_len), device)?.to_dtype(dtype)?,
    ))
}

pub struct DFlashGroupedConv {
    base_kernel: Tensor,
    kernel_projection: ReplicatedLinear,
    block_size: usize,
    taps: usize,
    num_groups: usize,
}

impl DFlashGroupedConv {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        group_size: usize,
        taps: usize,
        block_size: usize,
        _dtype: DType,
    ) -> Result<Self> {
        if group_size == 0 || hidden_size % group_size != 0 {
            candle_core::bail!(
                "DFlash2 convolution group size {} must divide hidden size {}",
                group_size,
                hidden_size
            );
        }
        let base_kernel = vb.get((2, taps, hidden_size), "base_kernel")?;
        let num_groups = hidden_size / group_size;
        let kernel_projection = ReplicatedLinear::load_no_bias(
            hidden_size,
            2 * taps * num_groups,
            vb.pp("kernel_projection"),
            &None,
            &None,
        )?;
        Ok(Self {
            base_kernel,
            kernel_projection,
            block_size,
            taps,
            num_groups,
        })
    }

    fn convolve(&self, hidden_states: &Tensor, delta: &Tensor, side: usize) -> Result<Tensor> {
        attention_rs::topk::dflash_grouped_conv(
            hidden_states,
            delta,
            &self.base_kernel,
            self.block_size,
            side,
        )
    }

    fn coefficients(&self, hidden_states: &Tensor) -> Result<(Tensor, Tensor)> {
        let coefficients = self.kernel_projection.forward(hidden_states)?.reshape((
            hidden_states.dim(0)?,
            2,
            self.taps,
            self.num_groups,
        ))?;
        Ok((
            coefficients.narrow(1, 0, 1)?.squeeze(1)?,
            coefficients.narrow(1, 1, 1)?.squeeze(1)?,
        ))
    }

    pub fn prepare(&self, hidden_states: &Tensor) -> Result<(Tensor, Tensor)> {
        let (first, second) = self.coefficients(hidden_states)?;
        Ok((self.convolve(hidden_states, &first, 0)?, second))
    }

    pub fn finish(&self, hidden_states: &Tensor, coefficients: &Tensor) -> Result<Tensor> {
        self.convolve(hidden_states, coefficients, 1)
    }
}

pub struct DFlashCandidateSelector {
    predecessor_codebook: Tensor,
    successor_codebook: Tensor,
    hidden_projection: ReplicatedLinear,
    top_k: usize,
    shard_offsets: Option<Tensor>,
}

impl DFlashCandidateSelector {
    pub fn new(
        vb: VarBuilder,
        hidden_size: usize,
        vocab_size: usize,
        rank: usize,
        top_k: usize,
        _dtype: DType,
    ) -> Result<Self> {
        let predecessor_codebook = vb.get((vocab_size, rank), "predecessor_codebook")?;
        let successor_codebook = vb.get((vocab_size, rank), "successor_codebook")?;
        let hidden_projection = ReplicatedLinear::load_no_bias(
            hidden_size,
            rank,
            vb.pp("hidden_projection"),
            &None,
            &None,
        )?;
        // The CUDA selector consumes FP32. Convert once instead of recasting both
        // vocabulary-sized codebooks every round.
        #[cfg(feature = "cuda")]
        let (predecessor_codebook, successor_codebook) = (
            predecessor_codebook.to_dtype(DType::F32)?,
            successor_codebook.to_dtype(DType::F32)?,
        );
        // The underlying top-k kernel uses one block per row. Split large
        // vocabularies across SMs and merge the exact local winners.
        let shard_offsets = if vb.device().is_cuda()
            && vocab_size >= 65536
            && vocab_size % 128 == 0
            && top_k <= vocab_size / 128
        {
            let stride = vocab_size / 128;
            Some(Tensor::from_vec(
                (0..128).map(|i| (i * stride) as u32).collect(),
                (1, 128, 1),
                &vb.device(),
            )?)
        } else {
            None
        };
        Ok(Self {
            shard_offsets,
            predecessor_codebook,
            successor_codebook,
            hidden_projection,
            top_k,
        })
    }

    pub fn select(
        &self,
        hidden_states: &Tensor,
        logits: &Tensor,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        let anchor = Tensor::new(&[anchor_token], hidden_states.device())?;
        self.select_device(hidden_states, logits, &anchor, false)?
            .to_vec1::<u32>()
    }

    fn select_device(
        &self,
        hidden_states: &Tensor,
        logits: &Tensor,
        anchor: &Tensor,
        confidence: bool,
    ) -> Result<Tensor> {
        let logits = logits.contiguous()?.to_dtype(DType::F32)?;
        let (rows, vocab) = logits.dims2()?;
        let (unary_logits, candidate_ids) = if let Some(offsets) = &self.shard_offsets {
            let shards = offsets.dim(1)?;
            let k = self.top_k;
            let (values, local) = attention_rs::topk::topk_select(
                &logits.reshape((rows * shards, vocab / shards))?,
                k,
            )?;
            let ids = local
                .reshape((rows, shards, k))?
                .broadcast_add(offsets)?
                .reshape((rows, shards * k))?;
            let (values, indices) =
                attention_rs::topk::topk_select(&values.reshape((rows, shards * k))?, k)?;
            (values, ids.gather(&indices, 1)?)
        } else {
            attention_rs::topk::topk_select(&logits, self.top_k)?
        };
        let hidden = self
            .hidden_projection
            .forward(hidden_states)?
            .to_dtype(DType::F32)?;
        let selected = attention_rs::topk::dflash_select_candidates(
            &hidden,
            &unary_logits,
            &candidate_ids,
            &self.predecessor_codebook,
            &self.successor_codebook,
            anchor,
        )?;
        if !confidence {
            return Ok(selected);
        }

        // Reconstruct the selector's conditional distribution on its small
        // lattice. The predecessor is the previous selected token (or anchor).
        let prev = Tensor::cat(&[anchor, &selected], 0)?.narrow(0, 0, rows)?;
        let pred = self.predecessor_codebook.index_select(&prev, 0)?;
        let succ = self
            .successor_codebook
            .index_select(&candidate_ids.flatten_all()?, 0)?
            .reshape((rows, self.top_k, ()))?;
        let edges = succ
            .broadcast_mul(&(&hidden * pred)?.unsqueeze(1)?)?
            .sum(D::Minus1)?;
        let probs = candle_nn::ops::softmax_last_dim(&(&unary_logits + edges)?)?;
        // Return both in one device-to-host copy. Quantization only affects
        // the width heuristic, never which tokens the target accepts.
        let confidence = (probs.max(D::Minus1)? * 65535.)?.to_dtype(DType::U32)?;
        Tensor::cat(&[selected, confidence], 0)
    }
}

// Only committed target rows enter this cache. Store keys before RoPE
// because positions restart at zero when the sliding window advances.
#[derive(Default)]
pub(crate) struct DraftKvCache {
    layers: Vec<(Tensor, Tensor)>,
    pub(crate) pending: usize,
}

impl DraftKvCache {
    // The current window ends with pending newly committed target rows.
    // Keep the overlapping suffix of the previous window, even when full.
    fn retain_prefix(&mut self, len: usize) -> Result<()> {
        let keep = len.saturating_sub(std::mem::take(&mut self.pending));
        if keep == 0 {
            self.layers.clear();
        } else {
            for (k, v) in &mut self.layers {
                let start = k.dim(0)?.checked_sub(keep).ok_or_else(|| {
                    candle_core::Error::msg("inconsistent DFlash2 context length")
                })?;
                *k = k.narrow(0, start, keep)?;
                *v = v.narrow(0, start, keep)?;
            }
        }
        Ok(())
    }
}

#[test]
fn draft_cache_keeps_only_overlapping_committed_rows() -> Result<()> {
    let x = Tensor::arange(0u32, 8, &Device::Cpu)?;
    let mut cache = DraftKvCache {
        layers: vec![(x.clone(), x)],
        pending: 3,
    };
    cache.retain_prefix(8)?;
    for t in [&cache.layers[0].0, &cache.layers[0].1] {
        assert_eq!(t.to_vec1::<u32>()?, vec![3, 4, 5, 6, 7]);
    }
    assert_eq!(cache.pending, 0);
    cache.pending = 10;
    cache.retain_prefix(8)?;
    assert!(cache.layers.is_empty());
    Ok(())
}

pub struct DFlashAttention {
    q_proj: ReplicatedLinear,
    k_proj: ReplicatedLinear,
    v_proj: ReplicatedLinear,
    o_proj: ReplicatedLinear,
    q_norm: NormX,
    k_norm: NormX,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scaling: f64,
}

impl DFlashAttention {
    pub fn new(vb: VarBuilder, config: &DFlashModelConfig, _dtype: DType) -> Result<Self> {
        let head_dim = config.head_dim();
        let num_heads = config.num_attention_heads;
        let num_kv_heads = config.num_key_value_heads;

        let q_proj = ReplicatedLinear::load_no_bias(
            config.hidden_size,
            num_heads * head_dim,
            vb.pp("q_proj"),
            &None,
            &None,
        )?;
        let k_proj = ReplicatedLinear::load_no_bias(
            config.hidden_size,
            num_kv_heads * head_dim,
            vb.pp("k_proj"),
            &None,
            &None,
        )?;
        let v_proj = ReplicatedLinear::load_no_bias(
            config.hidden_size,
            num_kv_heads * head_dim,
            vb.pp("v_proj"),
            &None,
            &None,
        )?;
        let o_proj = ReplicatedLinear::load_no_bias(
            num_heads * head_dim,
            config.hidden_size,
            vb.pp("o_proj"),
            &None,
            &None,
        )?;

        let q_norm = rms_norm(
            head_dim,
            config.rms_norm_eps,
            vb.pp("q_norm"),
            DType::F32,
            false,
        )?;
        let k_norm = rms_norm(
            head_dim,
            config.rms_norm_eps,
            vb.pp("k_norm"),
            DType::F32,
            false,
        )?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads,
            num_kv_heads,
            head_dim,
            scaling: (head_dim as f64).powf(-0.5),
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        target_hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_cached(hidden_states, target_hidden, cos, sin, bias, None)
    }

    fn forward_cached(
        &self,
        hidden_states: &Tensor,
        target_hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        bias: Option<&Tensor>,
        cache: Option<&mut (Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let q_len = hidden_states.dim(0)?;
        let ctx_len = target_hidden.dim(0)?;
        let num_kv_groups = self.num_heads / self.num_kv_heads;

        let q = self.q_proj.forward(hidden_states)?;
        let q = q.reshape((1, q_len, self.num_heads, self.head_dim))?;
        let q = self.q_norm.forward(&q)?;
        let q = q.transpose(1, 2)?;

        let (k, v) = if let Some((prev_k, prev_v)) = cache {
            let prefix = prev_k.dim(0)?;
            // Project the uncached tail with the noise rows in one small GEMM.
            let x = if prefix == ctx_len {
                hidden_states.clone()
            } else {
                let new_rows = target_hidden.narrow(0, prefix, ctx_len - prefix)?;
                Tensor::cat(&[&new_rows, hidden_states], 0)?
            };
            let k = Tensor::cat(&[&*prev_k, &self.k_proj.forward(&x)?], 0)?;
            let v = Tensor::cat(&[&*prev_v, &self.v_proj.forward(&x)?], 0)?;
            *prev_k = k.narrow(0, 0, ctx_len)?;
            *prev_v = v.narrow(0, 0, ctx_len)?;
            (k, v)
        } else {
            let k_ctx = self.k_proj.forward(target_hidden)?;
            let k_noise = self.k_proj.forward(hidden_states)?;
            let v_ctx = self.v_proj.forward(target_hidden)?;
            let v_noise = self.v_proj.forward(hidden_states)?;
            (
                Tensor::cat(&[&k_ctx, &k_noise], 0)?,
                Tensor::cat(&[&v_ctx, &v_noise], 0)?,
            )
        };
        let kv_len = ctx_len + q_len;
        let k = k.reshape((1, kv_len, self.num_kv_heads, self.head_dim))?;
        let k = self.k_norm.forward(&k)?;
        let k = k.transpose(1, 2)?;
        let v = v
            .reshape((1, kv_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let (q, k) = apply_rotary_pos_emb(&q, &k, cos, sin)?;

        // GQA: fold query groups into the row dimension, keeping K/V compact.
        let grouped = (1, self.num_kv_heads, num_kv_groups * q_len, self.head_dim);
        let q = q.contiguous()?.reshape(grouped)?;
        let mut scores =
            (q.matmul(&k.t()?)? * self.scaling)?.reshape((1, self.num_heads, q_len, kv_len))?;
        if let Some(mask) = bias {
            scores = scores.broadcast_add(mask)?;
        }
        let weights = candle_nn::ops::softmax_last_dim(&scores)?.reshape((
            1,
            self.num_kv_heads,
            num_kv_groups * q_len,
            kv_len,
        ))?;
        let attn_output = weights
            .matmul(&v.contiguous()?)?
            .reshape((1, self.num_heads, q_len, self.head_dim))?
            .transpose(1, 2)?
            .reshape((q_len, ()))?;
        self.o_proj.forward(&attn_output)
    }
}

pub struct DFlashDecoderLayer {
    self_attn: DFlashAttention,
    mlp: Mlp,
    input_layernorm: NormX,
    post_attention_layernorm: NormX,
    attention_conv: DFlashGroupedConv,
    mlp_conv: DFlashGroupedConv,
}

impl DFlashDecoderLayer {
    pub fn new(
        vb: VarBuilder,
        comm: Rc<Comm>,
        config: &DFlashModelConfig,
        dtype: DType,
    ) -> Result<Self> {
        let self_attn = DFlashAttention::new(vb.pp("self_attn"), config, dtype)?;
        let mlp = Mlp::new(&config.to_config(), vb.pp("mlp"), comm)?;
        let input_layernorm = rms_norm(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("input_layernorm"),
            DType::F32,
            false,
        )?;
        let post_attention_layernorm = rms_norm(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
            DType::F32,
            false,
        )?;
        let (attention_conv, mlp_conv) = {
            let dflash_config = config.dflash_config.as_ref().ok_or_else(|| {
                candle_core::Error::Msg("DFlash2 config is missing dflash_config".into())
            })?;
            let group_size = dflash_config.conv_group_size.ok_or_else(|| {
                candle_core::Error::Msg("DFlash2 config is missing conv_group_size".into())
            })?;
            let taps = dflash_config.conv_kernel_size.ok_or_else(|| {
                candle_core::Error::Msg("DFlash2 config is missing conv_kernel_size".into())
            })?;
            let block_size = config.block_size();
            (
                DFlashGroupedConv::new(
                    vb.pp("attention_conv"),
                    config.hidden_size,
                    group_size,
                    taps,
                    block_size,
                    dtype,
                )?,
                DFlashGroupedConv::new(
                    vb.pp("mlp_conv"),
                    config.hidden_size,
                    group_size,
                    taps,
                    block_size,
                    dtype,
                )?,
            )
        };

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
            attention_conv,
            mlp_conv,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        target_hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        bias: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_cached(hidden_states, target_hidden, cos, sin, bias, None)
    }

    fn forward_cached(
        &self,
        hidden_states: &Tensor,
        target_hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        bias: Option<&Tensor>,
        cache: Option<&mut (Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let residual = hidden_states;
        let hidden_states = self.input_layernorm.forward(hidden_states)?;
        let (hidden_states, attention_coefficients) =
            self.attention_conv.prepare(&hidden_states)?;
        let attn_output =
            self.self_attn
                .forward_cached(&hidden_states, target_hidden, cos, sin, bias, cache)?;
        let attn_output = self
            .attention_conv
            .finish(&attn_output, &attention_coefficients)?;
        let hidden_states = (attn_output + residual)?;
        let residual = &hidden_states;
        let hidden_states = self.post_attention_layernorm.forward(&hidden_states)?;
        #[cfg(feature = "metal-graph")]
        if hidden_states.dtype() == DType::BF16 {
            if let Some(mut graph) = self.mlp.captured_mlp(&hidden_states) {
                let conv = &self.mlp_conv;
                let (first, second) = conv.coefficients(&hidden_states)?;
                return residual
                    + graph.replay_convolution(
                        &hidden_states,
                        &first,
                        &second,
                        &conv.base_kernel,
                        conv.block_size,
                    )?;
            }
        }
        let (hidden_states, mlp_coefficients) = self.mlp_conv.prepare(&hidden_states)?;
        let mlp_output = self.mlp.forward(&hidden_states)?;
        let mlp_output = self.mlp_conv.finish(&mlp_output, &mlp_coefficients)?;
        residual + mlp_output
    }
}

pub struct DFlashRotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl DFlashRotaryEmbedding {
    pub fn new(config: &DFlashModelConfig, dtype: DType, device: &Device) -> Result<Self> {
        let head_dim = config.head_dim();
        let rope_theta = config.rope_theta();
        let inv_freq: Vec<f32> = (0..head_dim)
            .step_by(2)
            .map(|i| 1f32 / rope_theta.powf(i as f64 / head_dim as f64) as f32)
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq =
            Tensor::from_vec(inv_freq, (1, inv_freq_len), device)?.to_dtype(DType::F32)?;
        let t = Tensor::arange(0u32, config.max_position_embeddings as u32, device)?
            .to_dtype(DType::F32)?
            .reshape((config.max_position_embeddings, 1))?;
        let freqs = t.matmul(&inv_freq)?;
        let cos_half = freqs.cos()?.to_dtype(dtype)?;
        let sin_half = freqs.sin()?.to_dtype(dtype)?;
        Ok(Self {
            cos: Tensor::cat(&[&cos_half, &cos_half], D::Minus1)?,
            sin: Tensor::cat(&[&sin_half, &sin_half], D::Minus1)?,
        })
    }

    pub fn get_cos_sin(&self, positions: &Tensor) -> Result<(Tensor, Tensor)> {
        let cos = self.cos.index_select(positions, 0)?;
        let sin = self.sin.index_select(positions, 0)?;
        Ok((cos.unsqueeze(0)?, sin.unsqueeze(0)?))
    }
}

pub struct DFlashDraftModel {
    fc: ReplicatedLinear,
    hidden_norm: NormX,
    layers: Vec<DFlashDecoderLayer>,
    norm: NormX,
    rotary_emb: DFlashRotaryEmbedding,
    pub config: DFlashModelConfig,
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token_id: Option<u32>,
    device: Device,
    dtype: DType,
    candidate_selector: DFlashCandidateSelector,
}

impl DFlashDraftModel {
    pub fn new(
        vb: VarBuilder,
        comm: Rc<Comm>,
        config: &DFlashModelConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if !config.is_dflash2() {
            candle_core::bail!(
                "DFlashDraftModel requires a DFlash2 checkpoint (selector_top_k / DFlash2 architecture)"
            );
        }
        let target_layer_ids = config.target_layer_ids();
        let fc_in_dim = target_layer_ids.len() * config.hidden_size;

        let fc = ReplicatedLinear::load_no_bias(
            fc_in_dim,
            config.hidden_size,
            vb.pp("fc"),
            &None,
            &None,
        )?;

        let hidden_norm = rms_norm(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("hidden_norm"),
            DType::F32,
            false,
        )?;

        let mut layers = Vec::new();
        for i in 0..config.num_hidden_layers {
            let layer = DFlashDecoderLayer::new(
                vb.pp(&format!("layers.{}", i)),
                comm.clone(),
                config,
                dtype,
            )?;
            layers.push(layer);
        }

        let norm = rms_norm(
            config.hidden_size,
            config.rms_norm_eps,
            vb.pp("norm"),
            DType::F32,
            false,
        )?;

        let rotary_emb = DFlashRotaryEmbedding::new(config, dtype, device)?;
        let dflash_config = config.dflash_config.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("DFlash2 config is missing dflash_config".into())
        })?;
        let candidate_selector = DFlashCandidateSelector::new(
            vb.pp("candidate_selector"),
            config.hidden_size,
            config.vocab_size,
            dflash_config.selector_rank.ok_or_else(|| {
                candle_core::Error::Msg("DFlash2 config is missing selector_rank".into())
            })?,
            dflash_config.selector_top_k.ok_or_else(|| {
                candle_core::Error::Msg("DFlash2 config is missing selector_top_k".into())
            })?,
            dtype,
        )?;

        Ok(Self {
            fc,
            hidden_norm,
            layers,
            norm,
            rotary_emb,
            target_layer_ids,
            block_size: config.block_size(),
            mask_token_id: config.mask_token_id(),
            config: config.clone(),
            device: device.clone(),
            dtype,
            candidate_selector,
        })
    }

    pub fn concat_target_hiddens(&self, all_hidden_states: &[Tensor]) -> Result<Tensor> {
        // The collector returns the embedding followed by just the requested taps.
        if all_hidden_states.len() != self.target_layer_ids.len() + 1 {
            candle_core::bail!(
                "DFlash2 expected embedding plus {} target layers, got {} tensors",
                self.target_layer_ids.len(),
                all_hidden_states.len()
            );
        }
        Tensor::cat(&all_hidden_states[1..], D::Minus1)?.to_dtype(self.dtype)
    }

    pub fn extract_and_project_hidden(&self, all_hidden_states: &[Tensor]) -> Result<Tensor> {
        let concatenated = self.concat_target_hiddens(all_hidden_states)?;
        let projected = self.fc.forward(&concatenated)?;
        self.hidden_norm.forward(&projected)
    }

    /// Project per-layer verify buffers (no embedding prefix) into draft context rows.
    pub fn project_layer_hiddens(&self, layer_hiddens: &[Tensor]) -> Result<Tensor> {
        if layer_hiddens.len() != self.target_layer_ids.len() {
            candle_core::bail!(
                "DFlash expected {} layer hiddens, got {}",
                self.target_layer_ids.len(),
                layer_hiddens.len()
            );
        }
        let concatenated = Tensor::cat(layer_hiddens, D::Minus1)?.to_dtype(self.dtype)?;
        let projected = self.fc.forward(&concatenated)?;
        self.hidden_norm.forward(&projected)
    }

    pub fn forward(
        &self,
        target_hidden: &Tensor,
        noise_embedding: &Tensor,
        positions: &Tensor,
    ) -> Result<Tensor> {
        self.forward_cached(target_hidden, noise_embedding, positions, None)
    }

    pub(crate) fn forward_cached(
        &self,
        target_hidden: &Tensor,
        noise_embedding: &Tensor,
        positions: &Tensor,
        mut cache: Option<&mut DraftKvCache>,
    ) -> Result<Tensor> {
        let len = target_hidden.dim(0)?;
        if let Some(kv) = cache.as_deref_mut() {
            kv.retain_prefix(len)?;
            if kv.layers.is_empty() {
                for layer in &self.layers {
                    let attn = &layer.self_attn;
                    kv.layers.push((
                        attn.k_proj.forward(target_hidden)?,
                        attn.v_proj.forward(target_hidden)?,
                    ));
                }
            }
        }
        let bias = build_dflash_attn_bias(
            len,
            noise_embedding.dim(0)?,
            self.config.sliding_window,
            self.config.is_causal.unwrap_or(false),
            self.dtype,
            &self.device,
        )?;
        self.forward_masked(
            target_hidden,
            noise_embedding,
            positions,
            bias.as_ref(),
            cache,
        )
    }

    pub(crate) fn forward_masked(
        &self,
        target_hidden: &Tensor,
        noise_embedding: &Tensor,
        positions: &Tensor,
        bias: Option<&Tensor>,
        mut cache: Option<&mut DraftKvCache>,
    ) -> Result<Tensor> {
        let positions_flat = positions.flatten_all()?;
        let (cos, sin) = self.rotary_emb.get_cos_sin(&positions_flat)?;

        let mut hidden_states = noise_embedding.clone();

        for (idx, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_deref_mut().map(|kv| &mut kv.layers[idx]);
            hidden_states = layer.forward_cached(
                &hidden_states,
                target_hidden,
                &cos,
                &sin,
                bias,
                layer_cache,
            )?;
        }

        self.norm.forward(&hidden_states)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn is_dflash2(&self) -> bool {
        true
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn select_device(
        &self,
        hidden: &Tensor,
        logits: &Tensor,
        anchor: &Tensor,
    ) -> Result<Tensor> {
        self.candidate_selector
            .select_device(hidden, logits, anchor, true)
    }

    pub fn select_candidates(
        &self,
        hidden_states: &Tensor,
        logits: &Tensor,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        self.candidate_selector
            .select(hidden_states, logits, anchor_token)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

/// External DFlash2 drafter and its per-sequence projected target context.
#[derive(Default)]
struct SequenceStats {
    steps: usize,
    proposed: usize,
    accepted: usize,
    draft_us: u128,
    verify_us: u128,
    speed: DraftSpeed,
}

/// Compare completed tokens at the same context length. A probe is an actual
/// decode step, so it must advance the target and update draft taps normally.
#[derive(Default)]
struct DraftSpeed {
    steps: usize,
    tokens: usize,
    elapsed_us: u128,
    probe_left: usize,
    disabled: bool,
}

impl DraftSpeed {
    fn verified(&mut self, emitted: usize, elapsed_us: u128) {
        self.steps += 1;
        self.tokens += emitted;
        self.elapsed_us += elapsed_us;
        if self.steps == 4 {
            // Avoid probes on a high-acceptance run. At lower acceptance the
            // cost of verification relative to ordinary decode varies by model.
            if self.tokens < 4 * self.steps {
                self.probe_left = 2;
            } else {
                *self = Self::default();
            }
        }
    }

    fn decoded(&mut self, elapsed_us: u128) {
        self.probe_left -= 1;
        if self.probe_left == 0 {
            // Discard the first probe, which can include pipeline compilation.
            let slower = self.elapsed_us > elapsed_us * self.tokens as u128;
            *self = Self {
                disabled: slower,
                ..Default::default()
            };
        }
    }
}

#[test]
fn metal_speed_uses_emitted_tokens_and_warmed_decode() {
    for (emitted, verify_us, disable) in [(2, 110, true), (3, 85, false), (1, 90, true)] {
        let mut speed = DraftSpeed::default();
        for _ in 0..4 {
            speed.verified(emitted, verify_us);
        }
        assert_eq!(speed.probe_left, 2);
        speed.decoded(10000);
        speed.decoded(35);
        assert_eq!(speed.disabled, disable);
        assert_eq!(speed.probe_left, 0);
    }
    let mut speed = DraftSpeed::default();
    for _ in 0..12 {
        speed.verified(5, 100);
    }
    assert_eq!(speed.probe_left, 0);
}

pub struct DFlashDrafter {
    stats: Mutex<HashMap<usize, SequenceStats>>,
    draft_kv: Mutex<HashMap<usize, DraftKvCache>>,
    pub(crate) profile: bool,
    pub(crate) trace: bool,
    adaptive: bool,
    pub draft_model: DFlashDraftModel,
    pub target_layer_ids: Vec<usize>,
    pub num_speculative_tokens: usize,
    pub mask_token_id: u32,
    context_window: usize,
    device: Device,
    dtype: DType,
    cached_target_hidden: Mutex<HashMap<usize, Tensor>>,
    #[cfg(all(feature = "cuda", feature = "graph"))]
    graph: Mutex<Option<DraftGraph>>,
}

impl DFlashDrafter {
    pub fn new(
        draft_config: &DFlashModelConfig,
        draft_weight_files: &[PathBuf],
        comm: Rc<Comm>,
        dtype: DType,
        device: &Device,
        num_speculative_tokens: Option<usize>,
    ) -> Result<Self> {
        draft_config.validate()?;
        let target_layer_ids = draft_config.target_layer_ids();
        let num_speculative_tokens =
            num_speculative_tokens.unwrap_or_else(|| draft_config.block_size().saturating_sub(1));
        if num_speculative_tokens == 0 {
            candle_core::bail!("DFlash2 requires at least one speculative token");
        }
        let required_positions = num_speculative_tokens
            .checked_add(1)
            .ok_or_else(|| candle_core::Error::msg("DFlash2 speculative token count overflows"))?;
        let max_context = draft_config
            .max_position_embeddings
            .checked_sub(required_positions)
            .ok_or_else(|| {
                candle_core::Error::msg(
                    "DFlash2 max_position_embeddings is too small for the speculative block",
                )
            })?;
        if max_context == 0 {
            candle_core::bail!(
                "DFlash2 max_position_embeddings must leave room for target context and the speculative block"
            );
        }
        if draft_weight_files.is_empty() {
            candle_core::bail!("DFlash2 draft model has no safetensors weight files");
        }

        let draft_vb = unsafe {
            candle_nn::var_builder::ShardedSafeTensors::var_builder(
                draft_weight_files,
                dtype,
                device,
            )?
        };
        let context_window = draft_config
            .sliding_window
            .filter(|&w| w > 0 && draft_config.is_causal == Some(true))
            .unwrap_or(DFLASH_CONTEXT_WINDOW)
            .min(max_context);
        let mut config = draft_config.clone();
        config.max_position_embeddings = context_window + required_positions;
        let draft_model = DFlashDraftModel::new(draft_vb, comm, &config, dtype, device)?;
        let mask_token_id = config.mask_token_id().unwrap_or(0);
        tracing::info!(
            "DFlash2 drafter initialized: {} draft layers, {} speculative tokens, target layers {:?}, context window {}",
            draft_config.num_hidden_layers,
            num_speculative_tokens,
            target_layer_ids,
            context_window,
        );

        let profiling = std::env::var("CANDLE_VLLM_DFLASH_PROFILE").unwrap_or_default();
        Ok(Self {
            stats: Mutex::new(HashMap::new()),
            draft_kv: Mutex::new(HashMap::new()),
            profile: matches!(profiling.as_str(), "1" | "trace"),
            trace: profiling == "trace",
            adaptive: device.is_metal()
                && std::env::var("CANDLE_VLLM_DFLASH_ADAPTIVE").as_deref() != Ok("0"),
            draft_model,
            target_layer_ids,
            num_speculative_tokens,
            mask_token_id,
            context_window,
            device: device.clone(),
            dtype,
            cached_target_hidden: Mutex::new(HashMap::new()),
            #[cfg(all(feature = "cuda", feature = "graph"))]
            graph: Mutex::new(None),
        })
    }

    pub fn extract_and_concat_hidden(&self, all_hidden_states: &[Tensor]) -> Result<Tensor> {
        self.draft_model
            .extract_and_project_hidden(all_hidden_states)
    }

    pub fn project_layer_hiddens(&self, layer_hiddens: &[Tensor]) -> Result<Tensor> {
        self.draft_model.project_layer_hiddens(layer_hiddens)
    }

    /// Run the DFlash2 draft block and select tokens via the top-k candidate lattice.
    pub fn draft_tokens(
        &self,
        target_hidden: &Tensor,
        embed_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        lm_head_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_for_seq(None, target_hidden, embed_fn, lm_head_fn, anchor_token)
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn capture_qwen4(&self, target: &super::qwen4::Qwen4ForCausalLM) -> Result<()> {
        if self.draft_model.config.is_causal == Some(true) {
            *self.graph.lock().unwrap() = Some(DraftGraph::capture(self, target)?);
            tracing::info!("Captured Qwen4 DFlash2 draft graph");
        }
        Ok(())
    }
    pub(crate) fn draft_tokens_for_seq(
        &self,
        seq_id: Option<usize>,
        target_hidden: &Tensor,
        embed_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        lm_head_fn: &dyn Fn(&Tensor) -> Result<Tensor>,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        #[cfg(all(feature = "cuda", feature = "graph"))]
        if let Some(graph) = self.graph.lock().unwrap().as_ref() {
            let mut output = graph.replay(target_hidden, anchor_token, self.mask_token_id)?;
            output.truncate(verify_window(&output[self.num_speculative_tokens..]));
            return Ok(output);
        }
        let n = self.num_speculative_tokens;
        let mut block_ids = vec![self.mask_token_id; n + 1];
        block_ids[0] = anchor_token;

        let block_tensor = Tensor::from_vec(
            block_ids.iter().map(|&x| x as i64).collect::<Vec<_>>(),
            (n + 1,),
            &self.device,
        )?;

        let noise_embedding = embed_fn(&block_tensor)?.to_dtype(self.dtype)?;

        let target_hidden_2d = if target_hidden.rank() == 3 {
            let (_, ctx, h) = target_hidden.dims3()?;
            target_hidden.reshape((ctx, h))?
        } else {
            target_hidden.clone()
        };
        let target_hidden_typed = target_hidden_2d.to_dtype(self.dtype)?;

        let ctx_len = target_hidden_typed.dim(0)?;
        let noise_2d = if noise_embedding.rank() == 3 {
            let (_, s, h) = noise_embedding.dims3()?;
            noise_embedding.reshape((s, h))?
        } else {
            noise_embedding
        };

        let total_len = ctx_len + n + 1;
        let positions: Vec<i64> = (0..total_len as i64).collect();
        let positions_tensor = Tensor::from_vec(positions, (total_len,), &self.device)?;

        let draft_hidden = if let Some(seq_id) = seq_id.filter(|_| self.device.is_metal()) {
            let mut cached = self.draft_kv.lock().unwrap();
            let kv = cached.entry(seq_id).or_default();
            self.draft_model.forward_cached(
                &target_hidden_typed,
                &noise_2d,
                &positions_tensor,
                Some(kv),
            )?
        } else {
            self.draft_model
                .forward(&target_hidden_typed, &noise_2d, &positions_tensor)?
        };
        let total_out = draft_hidden.dim(0)?;
        let draft_hidden = draft_hidden
            .narrow(0, total_out - n, n)?
            .force_contiguous()?;
        let draft_logits = lm_head_fn(&draft_hidden)?;
        self.draft_model
            .select_candidates(&draft_hidden, &draft_logits, anchor_token)
    }

    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    pub fn clear_cached_hidden(&self) {
        self.cached_target_hidden.lock().unwrap().clear();
        self.stats.lock().unwrap().clear();
        self.draft_kv.lock().unwrap().clear();
    }

    pub fn clear_seq_hidden(&self, seq_id: usize) {
        self.cached_target_hidden.lock().unwrap().remove(&seq_id);
        self.draft_kv.lock().unwrap().remove(&seq_id);
        if let Some(s) = self.stats.lock().unwrap().remove(&seq_id) {
            let timing = if self.profile && s.verify_us > 0 {
                format!(
                    " draft={:.2}ms/step verify={:.2}ms/step",
                    s.draft_us as f64 / s.steps as f64 / 1000.,
                    s.verify_us as f64 / s.steps as f64 / 1000.
                )
            } else {
                String::new()
            };
            tracing::info!(
                "[Seq {}] DFlash2 Stats: acceptance_rate={:.1}% accepted={}/{} steps={}{}{}",
                seq_id,
                100. * s.accepted as f64 / s.proposed.max(1) as f64,
                s.accepted,
                s.proposed,
                s.steps,
                timing,
                if s.speed.disabled {
                    " fallback=ordinary"
                } else {
                    ""
                }
            );
        }
    }

    pub(crate) fn probe(&self, id: usize) -> bool {
        self.adaptive
            && self
                .stats
                .lock()
                .unwrap()
                .get(&id)
                .is_some_and(|s| s.speed.probe_left > 0)
    }
    pub(crate) fn record_probe(&self, id: usize, elapsed: u128) {
        if let Some(s) = self.stats.lock().unwrap().get_mut(&id) {
            s.speed.decoded(elapsed);
        }
    }
    pub(crate) fn record_step(
        &self,
        seq_id: usize,
        result: &super::qwen3_5_mtp::MtpVerifyResult,
        emitted: usize,
        draft_us: u128,
        verify_us: u128,
        step_us: Option<u128>,
    ) {
        let mut stats = self.stats.lock().unwrap();
        let s = stats.entry(seq_id).or_default();
        s.steps += 1;
        s.accepted += result.num_accepted;
        s.proposed += result.num_proposed;
        s.draft_us += draft_us;
        s.verify_us += verify_us;
        if self.adaptive {
            if let Some(elapsed) = step_us {
                s.speed.verified(emitted, elapsed);
            }
        }
    }

    pub(crate) fn context_window(&self) -> usize {
        self.context_window
    }

    pub(crate) fn disabled(&self, seq: usize) -> bool {
        self.adaptive
            && self
                .stats
                .lock()
                .unwrap()
                .get(&seq)
                .is_some_and(|s| s.speed.disabled)
    }

    pub fn build_draft_context(&self, seq_id: usize) -> Result<Option<Tensor>> {
        let cached = self.cached_target_hidden.lock().unwrap();
        Ok(cached.get(&seq_id).cloned())
    }

    pub fn append_context(&self, seq_id: usize, projected: &Tensor) -> Result<()> {
        let rows = projected.dim(0)?;
        if rows == 0 {
            return Ok(());
        }
        let mut cached = self.cached_target_hidden.lock().unwrap();
        let updated = match cached.get(&seq_id).cloned() {
            Some(prev) => Tensor::cat(&[prev, projected.clone()], 0)?,
            None => projected.clone(),
        };
        let total = updated.dim(0)?;
        let keep = std::cmp::min(total, self.context_window);
        cached.insert(seq_id, updated.narrow(0, total - keep, keep)?);
        if let Some(kv) = self.draft_kv.lock().unwrap().get_mut(&seq_id) {
            kv.pending += rows;
        }
        Ok(())
    }

    pub fn append_verified_context(
        &self,
        seq_id: usize,
        verify_hidden: &Tensor,
        accepted_count: usize,
    ) -> Result<()> {
        let vdim = verify_hidden.dim(0)?;
        // The verified anchor is committed even when all proposals are rejected.
        if vdim == 0 {
            return Ok(());
        }
        let keep = std::cmp::min(accepted_count + 1, vdim);
        self.append_context(seq_id, &verify_hidden.narrow(0, 0, keep)?)
    }

    pub fn store_decode_hidden(&self, hidden: &Tensor, seq_id: usize) -> Result<()> {
        self.append_context(seq_id, hidden)
    }
}

// Use a few graph sizes to limit warmup time and graph memory. The
// configured maximum is always captured, even when smaller than a bucket.
#[cfg(any(test, all(feature = "cuda", feature = "graph")))]
pub(crate) const SHORT_WINDOWS: [usize; 2] = [2, 4];

#[cfg(any(test, all(feature = "cuda", feature = "graph")))]
fn verify_window(confidence: &[u32]) -> usize {
    // As in Strata, stop when the estimated joint probability of reaching
    // another proposal drops below 0.35. Round up to a captured width.
    let mut chain = 1.;
    let likely = confidence
        .iter()
        .take_while(|&&p| {
            chain *= p as f64 / 65535.;
            chain >= 0.35
        })
        .count();
    SHORT_WINDOWS
        .into_iter()
        .find(|&n| n >= likely && n < confidence.len())
        .unwrap_or(confidence.len())
}

#[test]
fn dflash_verify_window_uses_only_captured_widths() {
    assert_eq!(verify_window(&[65535; 7]), 7);
    assert_eq!(verify_window(&[20000; 7]), 2);
    assert_eq!(
        verify_window(&[65535, 65535, 65535, 10, 65535, 65535, 65535]),
        4
    );
    assert_eq!(verify_window(&[0]), 1);
    assert_eq!(verify_window(&[65535; 3]), 3);
}

// Qwen4 draft blocks use relative RoPE positions. Left-padding the bounded
// window lets all context lengths share a single graph. The runtime mask
// excludes padding in addition to the checkpoint's causal sliding window.
#[cfg(all(feature = "cuda", feature = "graph"))]
struct DraftGraph {
    graph: crate::backend::graph::CudaGraph,
    context: Tensor,
    tokens: Tensor,
    padding: Tensor,
    output: Tensor,
    _positions: Tensor,
    _bias: Tensor,
}

#[cfg(all(feature = "cuda", feature = "graph"))]
impl DraftGraph {
    fn capture(
        drafter: &DFlashDrafter,
        target: &crate::openai::models::qwen4::Qwen4ForCausalLM,
    ) -> Result<Self> {
        use crate::backend::graph::CudaGraph;
        use candle_core::cuda_backend::cudarc::driver::sys::{
            CUgraphInstantiate_flags, CUstreamCaptureMode,
        };
        let device = &drafter.device;
        let draft = &drafter.draft_model;
        let width = drafter.num_speculative_tokens + 1;
        let capacity = drafter.context_window;
        let total = width + capacity;
        let tokens = Tensor::zeros(width, DType::U32, device)?;
        let positions = Tensor::arange(0i64, total as i64, device)?;
        let context = Tensor::zeros((capacity, draft.config.hidden_size), drafter.dtype, device)?;
        let padding = Tensor::zeros(total, DType::F32, device)?;
        let bias = crate::openai::models::dflash::build_dflash_attn_bias(
            capacity,
            width,
            draft.config.sliding_window,
            true,
            drafter.dtype,
            device,
        )?
        .unwrap();
        let output = Tensor::zeros(2 * (width - 1), DType::U32, device)?;
        let run = || -> Result<()> {
            let mask = bias.broadcast_add(&padding.to_dtype(drafter.dtype)?)?;
            let noise = target.embed_forward(&tokens)?.to_dtype(drafter.dtype)?;
            let hidden = draft
                .forward_masked(&context, &noise, &positions, Some(&mask), None)?
                .narrow(0, 1, width - 1)?
                .force_contiguous()?;
            let logits = target.forward_lm_head(&hidden)?;
            let selected = draft.select_device(&hidden, &logits, &tokens.narrow(0, 0, 1)?)?;
            output.copy_(&selected, 0)
        };
        let _guard = candle_core::cuda_backend::cuda_param_cache_scope(true);
        let _mode = super::linear::set_linear_is_prefill(false);
        run()?;
        device.synchronize()?;
        CudaGraph::begin_capture(
            *device.as_cuda_device()?.cu_stream(),
            CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
        )?;
        let result = run();
        let graph = CudaGraph::end_capture(
            *device.as_cuda_device()?.cu_stream(),
            CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        )?;
        result?;
        graph.launch()?;
        device.synchronize()?;
        Ok(Self {
            graph,
            context,
            tokens,
            padding,
            output,
            _positions: positions,
            _bias: bias,
        })
    }

    fn replay(&self, context: &Tensor, anchor: u32, mask: u32) -> Result<Vec<u32>> {
        let (capacity, hidden) = self.context.dims2()?;
        let rows = context.dim(0)?;
        let start = capacity
            .checked_sub(rows)
            .ok_or_else(|| candle_core::Error::Msg("DFlash2 context overflow".into()))?;
        let mut tokens = vec![mask; self.tokens.dim(0)?];
        tokens[0] = anchor;
        let mut padding = vec![0f32; self.padding.dim(0)?];
        padding[..start].fill(f32::NEG_INFINITY);
        let device = context.device();
        self.tokens
            .copy_(&Tensor::new(tokens.as_slice(), device)?, 0)?;
        self.padding
            .copy_(&Tensor::new(padding.as_slice(), device)?, 0)?;
        let input = context.to_dtype(self.context.dtype())?;
        let input = if input.layout().start_offset() == 0 {
            input
        } else {
            input.force_contiguous()?
        };
        self.context
            .narrow(0, 0, rows)?
            .copy_(&input, start * hidden)?;
        self.graph.launch()?;
        self.output.to_vec1()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_layer_ids_handle_small_models() {
        assert!(build_target_layer_ids(0, 2).is_empty());
        assert!(build_target_layer_ids(4, 0).is_empty());
        assert_eq!(build_target_layer_ids(10, 1), vec![5]);
        assert!(build_target_layer_ids(2, 4).iter().all(|&id| id < 2));
    }

    #[test]
    fn dflash_config_validates_required_metadata() {
        let config: DFlashModelConfig = serde_json::from_str(
            r#"
            {
              "architectures": ["DFlash2ForCausalLM"],
              "hidden_size": 8,
              "num_hidden_layers": 2,
              "num_attention_heads": 2,
              "num_key_value_heads": 1,
              "intermediate_size": 16,
              "rms_norm_eps": 0.000001,
              "vocab_size": 32,
              "max_position_embeddings": 64,
              "num_target_layers": 8,
              "dflash_config": {
                "block_size": 5,
                "mask_token_id": 3,
                "target_layer_ids": [1, 4],
                "conv_group_size": 2,
                "conv_kernel_size": 3,
                "selector_rank": 4,
                "selector_top_k": 8
              }
            }
            "#,
        )
        .unwrap();
        assert!(config.is_dflash2());
        assert_eq!(config.target_layer_ids(), vec![1, 4]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn dflash_attention_bias_respects_window() -> Result<()> {
        let device = Device::Cpu;
        assert!(build_dflash_attn_bias(1, 1, Some(4), false, DType::F32, &device)?.is_none());
        let bias = build_dflash_attn_bias(2, 2, Some(2), false, DType::F32, &device)?
            .expect("windowed attention should have a bias");
        assert_eq!(bias.dims4()?, (1, 1, 2, 4));
        let values = bias.flatten_all()?.to_vec1::<f32>()?;
        assert!(values[0].is_infinite());
        assert_eq!(values[1], 0.0);
        assert!(values[5].is_infinite());
        assert_eq!(values[6], 0.0);
        Ok(())
    }
}

#[cfg(test)]
mod qwen4_tests {
    use super::*;

    fn qwen4_draft() -> DFlashModelConfig {
        serde_json::from_str(
            r#"{
          "architectures":["DFlash2DraftModel"], "num_target_layers":null,
          "num_hidden_layers":5, "hidden_size":2048, "intermediate_size":6144,
          "num_attention_heads":16, "num_key_value_heads":2, "rms_norm_eps":1e-6,
          "vocab_size":248320, "max_position_embeddings":1048576,
          "sliding_window":2048, "is_causal":true, "block_size":8,
          "dflash_config":{"target_layer_ids":[19,23,27,31,35],
                           "num_target_layers":null, "mask_token_id":248077,
                           "selector_rank":256, "selector_top_k":16}
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn qwen4_explicit_taps_and_default_width() -> Result<()> {
        let draft = qwen4_draft();
        assert!(draft.is_dflash2());
        assert_eq!(draft.target_layer_ids(), [19, 23, 27, 31, 35]);
        assert_eq!(draft.target_layer_ids().len() * draft.hidden_size, 10240);
        assert_eq!(draft.mask_token_id(), Some(248077));
        assert_eq!(draft.validate_target(40, 2048, Some(248320), None)?, 7);
        assert_eq!(draft.validate_target(40, 2048, None, Some(3))?, 3);
        Ok(())
    }

    #[test]
    fn rejects_incompatible_target_and_invalid_taps() {
        let mut draft = qwen4_draft();
        assert!(draft.validate_target(35, 2048, None, None).is_err());
        assert!(draft.validate_target(40, 8192, None, None).is_err());
        assert!(draft.validate_target(40, 2048, Some(100), None).is_err());
        assert!(draft.validate_target(40, 2048, None, Some(8)).is_err());
        for ids in [None, Some(vec![]), Some(vec![19, 19]), Some(vec![23, 19])] {
            draft.dflash_config.as_mut().unwrap().target_layer_ids = ids;
            assert!(draft.validate_target(40, 2048, None, None).is_err());
        }
        draft.dflash_config.as_mut().unwrap().target_layer_ids = None;
        draft.num_target_layers = Some(40);
        assert_eq!(draft.target_layer_ids(), [1, 10, 19, 28, 37]);
    }

    #[test]
    fn qwen4_graph_left_padding_preserves_the_causal_window() -> Result<()> {
        let bias = |context| -> Result<Tensor> {
            Ok(
                build_dflash_attn_bias(context, 4, Some(8), true, DType::F32, &Device::Cpu)?
                    .unwrap(),
            )
        };
        for rows in 1..=8 {
            let mut padding = vec![0f32; 12];
            padding[..8 - rows].fill(f32::NEG_INFINITY);
            let mask = bias(8)?.broadcast_add(&Tensor::new(padding.as_slice(), &Device::Cpu)?)?;
            assert_eq!(
                mask.narrow(3, 8 - rows, rows + 4)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                bias(rows)?.flatten_all()?.to_vec1::<f32>()?
            );
            if rows < 8 {
                assert!(mask
                    .narrow(3, 0, 8 - rows)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|&v| v == f32::NEG_INFINITY));
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_causal_window_masks_future_drafts() -> Result<()> {
        let mask = build_dflash_attn_bias(3, 3, Some(4), true, DType::F32, &Device::Cpu)?
            .unwrap()
            .reshape((3, 6))?
            .to_vec2::<f32>()?;
        let neg = f32::NEG_INFINITY;
        assert_eq!(
            mask,
            [
                vec![0., 0., 0., 0., neg, neg],
                vec![neg, 0., 0., 0., 0., neg],
                vec![neg, neg, 0., 0., 0., 0.],
            ]
        );
        Ok(())
    }
}

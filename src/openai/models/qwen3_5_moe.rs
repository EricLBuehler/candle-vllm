use super::{
    attention::Attention,
    layers::deltanet::GatedDeltaNet,
    resolve_qwen3_hybrid_config,
    rotary_emb::ScalingRotaryEmbedding,
    utils::{resolve_input_seqlens, resolve_mamba_seq_slots, resolve_text_backbone},
    Config, InputMetadata, MoEConfig,
};
use crate::backend::progress::{ProgressLike, ProgressReporter};
use crate::openai::distributed::{
    embedding, Comm, TensorParallelColumnLinear, TensorParallelRowLinear, VarBuilder,
    VocabParallelLinear,
};
use crate::openai::models::layers::deepstack::ApplyDeepStack;
use crate::openai::models::layers::moe::{
    FusedMoe, FusedMoeFp8, FusedMoeISQ, FusedMoeMxfp4, FusedMoeNvfp4, FusedMoeWNA16,
};
use crate::openai::models::layers::others::{rms_norm, NormX};
use crate::openai::models::linear::LinearX as Linear;
use crate::openai::models::mask::get_attention_causal_mask;
use crate::openai::models::QwenMoEConfig;
use crate::InputMetadataExt;
use attention_rs::mamba_cache::MambaCache;
use candle::{DType, Device, Module, Result, Tensor};
use candle_core as candle;
use parking_lot::{RwLock, RwLockWriteGuard};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

impl Qwen3_5MoE {
    pub fn load_config(filename: &PathBuf, isq: Option<String>) -> Result<Config> {
        let mut config = Config::load_config(filename.clone())?;
        config.head_dim = Some(
            config
                .head_dim
                .unwrap_or(config.hidden_size / config.num_attention_heads),
        );
        config.num_key_value_heads = Some(
            config
                .num_key_value_heads
                .unwrap_or(config.num_attention_heads),
        );
        config.max_seq_len = config.effective_max_seq_len();
        config.attention_bias = Some(
            config
                .use_qkv_bias
                .or(config.attention_bias)
                .unwrap_or(false),
        );

        config.isq_quant = if config.quantization_config.is_some() {
            None
        } else {
            isq
        };

        if config.moe_config.is_none() {
            let f = std::fs::read(filename).map_err(candle::Error::wrap)?;
            let mut from_root: Option<QwenMoEConfig> =
                serde_json::from_slice::<QwenMoEConfig>(&f).ok();
            if from_root.is_none() {
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&f) {
                    if let Some(text_config) = v.get("text_config") {
                        from_root =
                            serde_json::from_value::<QwenMoEConfig>(text_config.clone()).ok();
                    }
                }
            }
            if let Some(moe_cfg) = from_root {
                config.moe_config = Some(MoEConfig::QwenMoE(moe_cfg));
            }
        }

        // Upstream behavior: if norm_topk_prob is omitted in Qwen3.5/Qwen3-Next
        // configs, default it to true for stable routing behavior.
        let arch = config
            .architectures
            .as_ref()
            .and_then(|a| a.first())
            .map(|s| s.as_str())
            .unwrap_or("");
        if matches!(
            arch,
            "Qwen3_5MoeForCausalLM"
                | "Qwen3_5MoeForConditionalGeneration"
                | "Qwen3NextForCausalLM"
                | "Qwen3NextForConditionalGeneration"
        ) {
            if let Some(MoEConfig::QwenMoE(moe_cfg)) = config.moe_config.as_mut() {
                if let Some(raw) = config.extra_config_json.as_ref() {
                    if let Ok(root) = serde_json::from_str::<serde_json::Value>(raw) {
                        let cfg_root = root.get("text_config").unwrap_or(&root);
                        if cfg_root.get("norm_topk_prob").is_none() {
                            moe_cfg.norm_topk_prob = true;
                        }
                    }
                }
            }
        }

        Ok(config)
    }
}

struct Mlp {
    gate_proj: TensorParallelColumnLinear,
    up_proj: TensorParallelColumnLinear,
    down_proj: TensorParallelRowLinear,
    act_fn: candle_nn::Activation,
}

impl Mlp {
    fn new(cfg: &Config, intermediate_size: usize, vb: VarBuilder, comm: Rc<Comm>) -> Result<Self> {
        let hidden_sz = cfg.hidden_size;

        let gate_proj = TensorParallelColumnLinear::load_with_hints(
            hidden_sz,
            intermediate_size,
            false,
            vb.pp("gate_proj"),
            comm.clone(),
            &cfg.isq_quant,
            &cfg.quantization_config,
        )?;
        let up_proj = TensorParallelColumnLinear::load_with_hints(
            hidden_sz,
            intermediate_size,
            false,
            vb.pp("up_proj"),
            comm.clone(),
            &cfg.isq_quant,
            &cfg.quantization_config,
        )?;
        let down_proj = TensorParallelRowLinear::load_with_hints(
            intermediate_size,
            hidden_sz,
            false,
            vb.pp("down_proj"),
            comm,
            &cfg.isq_quant,
            &cfg.quantization_config,
        )?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
            act_fn: cfg.hidden_act.unwrap(),
        })
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let lhs = self.act_fn.forward(&self.gate_proj.forward(xs)?)?;
        let rhs = self.up_proj.forward(xs)?;
        self.down_proj.forward(&(&lhs * &rhs)?)
    }
}

enum MoeOrMlp {
    FusedMoe(FusedMoe),
    FusedMoeISQ(FusedMoeISQ),
    FusedMoeFp8(FusedMoeFp8),
    FusedMoeMxfp4(FusedMoeMxfp4),
    FusedMoeNvfp4(FusedMoeNvfp4),
    FusedMoeWNA16(FusedMoeWNA16),
}

impl MoeOrMlp {
    fn forward(&self, xs: &Tensor, is_prefill: bool) -> Result<Tensor> {
        match self {
            Self::FusedMoe(m) => m.forward(xs, is_prefill),
            Self::FusedMoeISQ(m) => m.forward(xs, is_prefill),
            Self::FusedMoeFp8(m) => m.forward(xs, is_prefill),
            Self::FusedMoeMxfp4(m) => m.forward(xs, is_prefill),
            Self::FusedMoeNvfp4(m) => m.forward(xs, is_prefill),
            Self::FusedMoeWNA16(m) => m.forward(xs, is_prefill),
        }
    }
}

enum AttnType {
    FullAttention(Attention),
    LinearAttention(GatedDeltaNet),
}

struct DecoderLayer {
    attn: AttnType,
    mlp: MoeOrMlp,
    shared_gate: Option<Linear>,
    shared_expert: Option<Mlp>,
    input_layernorm: NormX,
    post_attention_layernorm: NormX,
}

impl DecoderLayer {
    fn new(
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        cfg: &Config,
        vb: VarBuilder,
        comm: Rc<Comm>,
        dtype: DType,
        _layer_idx: usize,
        layer_type: &str,
        gdn_layer_idx: usize,
        mtp_enabled: bool,
    ) -> Result<Self> {
        let use_norm_offset = cfg
            .quantization_config
            .as_ref()
            .map_or(true, |q| !q.is_mlx_nvfp4);
        let attn = if layer_type == "full_attention" {
            AttnType::FullAttention(Attention::new(
                rotary_emb,
                cfg,
                vb.pp("self_attn"),
                comm.clone(),
                cfg.sliding_window,
            )?)
        } else {
            AttnType::LinearAttention(GatedDeltaNet::new(
                vb.pp("linear_attn"),
                comm.clone(),
                cfg,
                gdn_layer_idx,
                mtp_enabled,
            )?)
        };

        let moe_cfg = if let Some(MoEConfig::QwenMoE(moe_cfg)) = &cfg.moe_config {
            moe_cfg.clone()
        } else {
            candle::bail!("Expected QwenMoEConfig")
        };

        let mlp = if let Some(ref quant_cfg) = cfg.quantization_config {
            if quant_cfg.quant_method == "fp8" {
                MoeOrMlp::FusedMoeFp8(FusedMoeFp8::new(
                    cfg,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                    quant_cfg,
                )?)
            } else if quant_cfg.quant_method == "mxfp4" {
                MoeOrMlp::FusedMoeMxfp4(FusedMoeMxfp4::new(
                    cfg,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                )?)
            } else if quant_cfg.quant_method == "nvfp4" {
                MoeOrMlp::FusedMoeNvfp4(FusedMoeNvfp4::new(
                    cfg,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                )?)
            } else if quant_cfg.is_compressed_tensors {
                MoeOrMlp::FusedMoeWNA16(FusedMoeWNA16::new(
                    cfg,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                    quant_cfg,
                )?)
            } else {
                MoeOrMlp::FusedMoe(FusedMoe::new(
                    cfg,
                    vb.pp("mlp").clone(),
                    comm.clone(),
                    dtype,
                )?)
            }
        } else if cfg.isq_quant.is_some() {
            MoeOrMlp::FusedMoeISQ(FusedMoeISQ::new(
                cfg,
                vb.pp("mlp").clone(),
                comm.clone(),
                dtype,
            )?)
        } else {
            MoeOrMlp::FusedMoe(FusedMoe::new(
                cfg,
                vb.pp("mlp").clone(),
                comm.clone(),
                dtype,
            )?)
        };

        let input_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("input_layernorm"),
            DType::F32,
            use_norm_offset,
        )?;
        let post_attention_layernorm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
            DType::F32,
            use_norm_offset,
        )?;

        let (shared_gate, shared_expert) =
            if let Some(intermediate_size) = moe_cfg.shared_expert_intermediate_size {
                if intermediate_size > 0 {
                    let gate_dtype = if cfg.isq_quant.is_some() {
                        DType::F32
                    } else {
                        dtype
                    };
                    let ws = vb.pp("mlp.shared_expert_gate").get_with_hints_dtype(
                        (1, cfg.hidden_size),
                        "weight",
                        Default::default(),
                        gate_dtype,
                    )?;

                    let shared_gate = Linear::new(ws, None, &None, &None);
                    let shared_expert = Mlp::new(
                        cfg,
                        intermediate_size,
                        vb.pp("mlp.shared_expert").clone(),
                        comm,
                    )?;
                    (Some(shared_gate), Some(shared_expert))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

        Ok(Self {
            attn,
            mlp,
            shared_gate,
            shared_expert,
            input_layernorm,
            post_attention_layernorm,
        })
    }

    fn is_full_attention(&self) -> bool {
        matches!(self.attn, AttnType::FullAttention(_))
    }

    fn forward(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Vec<Tensor>>,
        input_positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        mamba_cache: &mut MambaCache,
        seq_slots: &Tensor,
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = match &self.attn {
            AttnType::FullAttention(attn) => {
                attn.forward(&xs, attention_mask, input_positions, cache, input_metadata)?
            }
            AttnType::LinearAttention(gdn) => {
                gdn.forward(&xs, mamba_cache, input_metadata, seq_slots)?
            }
        };

        let (xs, residual_sum) = self.post_attention_layernorm.forward_add(&xs, residual)?;
        let residual = &residual_sum;

        let shared_output = match (&self.shared_gate, &self.shared_expert) {
            (Some(shared_gate), Some(shared_expert)) => {
                let gate = candle_nn::ops::sigmoid(&shared_gate.forward(&xs)?)?;
                let shared_output = shared_expert.forward(&xs)?;
                Some(gate.broadcast_mul(&shared_output)?)
            }
            _ => None,
        };

        let mlp_output = self.mlp.forward(&xs, input_metadata.moe_is_prefill())?;

        if let Some(shared_output) = shared_output {
            residual + (mlp_output + shared_output)?
        } else {
            residual + mlp_output
        }
    }

    fn mtp_rollback_mamba(
        &self,
        mamba_cache: &mut MambaCache,
        seq_slots: &Tensor,
        keep_tokens: usize,
    ) -> Result<bool> {
        match &self.attn {
            AttnType::LinearAttention(gdn) => {
                gdn.rollback_mtp_verify(mamba_cache, seq_slots, keep_tokens)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

pub struct Qwen3_5MoE {
    embed_tokens: candle_nn::Embedding,
    layers: Vec<DecoderLayer>,
    norm: NormX,
    lm_head: VocabParallelLinear,
    mamba_cache: RwLock<MambaCache>,
    device: Device,
    dtype: DType,
    cfg: Config,
    vocab_size: usize,
    mtp_hidden_buffer: std::sync::Mutex<Option<Tensor>>,
    pub dflash_verify_hidden_buffers: std::sync::Mutex<Option<Vec<Tensor>>>,
    pub dflash_target_layer_ids: std::sync::Mutex<Vec<usize>>,
}

impl Qwen3_5MoE {
    pub fn new(
        vb: VarBuilder,
        cfg: &Config,
        dtype: DType,
        device: &Device,
        comm: Rc<Comm>,
        progress_reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        Self::new_with_mtp(vb, cfg, dtype, device, comm, progress_reporter, false)
    }

    pub fn new_with_mtp(
        vb: VarBuilder,
        cfg: &Config,
        dtype: DType,
        device: &Device,
        comm: Rc<Comm>,
        progress_reporter: Arc<RwLock<ProgressReporter>>,
        mtp_enabled: bool,
    ) -> Result<Self> {
        Self::new_with_prefix_and_mtp(
            vb,
            cfg,
            dtype,
            device,
            comm,
            progress_reporter,
            None,
            mtp_enabled,
        )
    }

    pub fn new_with_prefix(
        vb: VarBuilder,
        cfg: &Config,
        dtype: DType,
        device: &Device,
        comm: Rc<Comm>,
        progress_reporter: Arc<RwLock<ProgressReporter>>,
        prefix: Option<String>,
    ) -> Result<Self> {
        Self::new_with_prefix_and_mtp(
            vb,
            cfg,
            dtype,
            device,
            comm,
            progress_reporter,
            prefix,
            false,
        )
    }

    pub fn new_with_prefix_and_mtp(
        vb: VarBuilder,
        cfg: &Config,
        dtype: DType,
        device: &Device,
        comm: Rc<Comm>,
        progress_reporter: Arc<RwLock<ProgressReporter>>,
        prefix: Option<String>,
        mtp_enabled: bool,
    ) -> Result<Self> {
        let text_backbone = resolve_text_backbone(&vb, cfg.tie_word_embeddings);
        let vb_m = if let Some(prefix) = prefix {
            vb.pp(prefix.trim_end_matches('.'))
        } else if text_backbone.use_root_builder {
            vb.clone()
        } else {
            vb.pp(text_backbone.prefix)
        };
        let tie_word_embeddings = text_backbone.tie_word_embeddings;
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?;
        let rotary_dtype = if cfg.higher_precision_required() {
            DType::F32
        } else {
            dtype
        };
        let rotary_emb = Arc::new(ScalingRotaryEmbedding::new(
            rotary_dtype,
            cfg,
            device,
            true,
        )?);

        let hybrid = resolve_qwen3_hybrid_config(cfg);
        let layer_types = &hybrid.layer_types;

        let mut gdn_layer_idx = 0usize;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_l = vb_m.pp("layers");
        let reporter = progress_reporter.clone();

        for layer_idx in 0..cfg.num_hidden_layers {
            let layer_type = layer_types
                .get(layer_idx)
                .map(String::as_str)
                .unwrap_or("full_attention");
            let cur_gdn_idx = if layer_type == "linear_attention" {
                let idx = gdn_layer_idx;
                gdn_layer_idx += 1;
                idx
            } else {
                0
            };

            let layer = DecoderLayer::new(
                rotary_emb.clone(),
                cfg,
                vb_l.pp(layer_idx),
                comm.clone(),
                dtype,
                layer_idx,
                layer_type,
                cur_gdn_idx,
                mtp_enabled,
            )?;
            layers.push(layer);
            reporter.write().set_progress(layer_idx + 1);
        }

        let norm = rms_norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb_m.pp("norm"),
            DType::F32,
            cfg.quantization_config
                .as_ref()
                .map_or(true, |q| !q.is_mlx_nvfp4),
        )?;
        let is_mlx_nvfp4_tied = tie_word_embeddings
            && cfg
                .quantization_config
                .as_ref()
                .is_some_and(|q| q.is_mlx_nvfp4);
        let lm_head = if is_mlx_nvfp4_tied {
            VocabParallelLinear::from_weight_bias(
                embed_tokens.embeddings().clone(),
                None,
                comm.clone(),
                cfg.vocab_size,
                dtype,
            )?
        } else {
            VocabParallelLinear::load_no_bias(
                cfg.hidden_size,
                cfg.vocab_size,
                if tie_word_embeddings {
                    vb_m.pp("embed_tokens")
                } else if vb_m.contains_tensor("lm_head.weight") {
                    vb_m.pp("lm_head")
                } else {
                    vb.pp("lm_head")
                },
                comm.clone(),
                &None,
                &cfg.quantization_config,
                dtype,
            )?
        };

        let world_size = comm.world_size();
        if hybrid.num_v_heads % world_size != 0 || hybrid.num_k_heads % world_size != 0 {
            candle::bail!(
                "linear attention heads must be divisible by world_size (num_v_heads={}, num_k_heads={}, world_size={})",
                hybrid.num_v_heads,
                hybrid.num_k_heads,
                world_size
            );
        }

        let num_v_heads = hybrid.num_v_heads / world_size;
        let num_k_heads = hybrid.num_k_heads / world_size;
        let d_conv = num_k_heads * hybrid.key_head_dim * 2 + num_v_heads * hybrid.value_head_dim;

        let mamba_cache = if gdn_layer_idx > 0 {
            MambaCache::new(
                gdn_layer_idx,
                1,
                d_conv,
                hybrid.conv_kernel_size,
                num_v_heads,
                hybrid.key_head_dim,
                hybrid.value_head_dim,
                DType::F32,
                DType::F32,
                device,
            )?
        } else {
            MambaCache::new(0, 1, 1, 2, 1, 1, 1, DType::F32, DType::F32, device)?
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            mamba_cache: RwLock::new(mamba_cache),
            device: device.clone(),
            dtype,
            cfg: cfg.clone(),
            vocab_size: cfg.vocab_size,
            mtp_hidden_buffer: std::sync::Mutex::new(None),
            dflash_verify_hidden_buffers: std::sync::Mutex::new(None),
            dflash_target_layer_ids: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub fn embed_forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let xs = self.embed_tokens.forward(input_ids)?;
        if self.cfg.isq_quant.is_some() && xs.dtype() != DType::F32 {
            xs.to_dtype(DType::F32)
        } else {
            Ok(xs)
        }
    }

    pub fn embed_weight(&self) -> &Tensor {
        self.embed_tokens.embeddings()
    }

    pub fn take_last_hidden_for_mtp(&self) -> Option<Tensor> {
        let guard = self.mtp_hidden_buffer.lock().ok()?;
        let buf = guard.as_ref()?;
        buf.get(0).ok()
    }

    pub fn preallocate_mtp_hidden_buffer(&self, max_batch_size: usize) -> Result<()> {
        let buf = Tensor::zeros(
            (max_batch_size, self.cfg.hidden_size),
            self.dtype,
            &self.device,
        )?;
        if let Ok(mut guard) = self.mtp_hidden_buffer.lock() {
            *guard = Some(buf);
        }
        Ok(())
    }

    pub fn preallocate_dflash_verify_buffers(
        &self,
        target_layer_ids: &[usize],
        max_verify_len: usize,
    ) -> Result<()> {
        let mut buffers = Vec::with_capacity(target_layer_ids.len());
        for _ in target_layer_ids {
            buffers.push(Tensor::zeros(
                (max_verify_len, self.cfg.hidden_size),
                self.dtype,
                &self.device,
            )?);
        }
        if let Ok(mut guard) = self.dflash_verify_hidden_buffers.lock() {
            *guard = Some(buffers);
        }
        if let Ok(mut guard) = self.dflash_target_layer_ids.lock() {
            *guard = target_layer_ids.to_vec();
        }
        Ok(())
    }

    pub fn take_dflash_verify_hiddens(&self, num_tokens: usize) -> Option<Vec<Tensor>> {
        let ids = self.dflash_target_layer_ids.lock().ok()?;
        let buffers = self.dflash_verify_hidden_buffers.lock().ok()?;
        let buffers = buffers.as_ref()?;
        if num_tokens == 0 || buffers.len() != ids.len() {
            return None;
        }
        let mut output = Vec::with_capacity(buffers.len());
        for buffer in buffers.iter() {
            if num_tokens > buffer.dim(0).ok()? {
                return None;
            }
            output.push(buffer.narrow(0, 0, num_tokens).ok()?.contiguous().ok()?);
        }
        Some(output)
    }

    pub fn forward_lm_head(&self, hidden: &Tensor) -> Result<Tensor> {
        self.lm_head
            .forward(&hidden.to_dtype(self.dtype)?)?
            .to_dtype(DType::F32)
    }

    pub fn forward_collecting_layers(
        &self,
        input_ids: &Tensor,
        input_positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        target_layer_ids: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let mut collected_layers = None;
        let logits = self.forward_inner(
            input_ids,
            input_positions,
            kv_caches,
            input_metadata,
            false,
            &None,
            &None,
            false,
            Some(target_layer_ids),
            &mut collected_layers,
        )?;
        Ok((logits, collected_layers.unwrap_or_default()))
    }

    pub fn forward_with_hidden(
        &self,
        input_ids: &Tensor,
        input_positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<(Tensor, Tensor)> {
        let hidden = self.forward_inner(
            input_ids,
            input_positions,
            kv_caches,
            input_metadata,
            false,
            &None,
            &None,
            true,
            None,
            &mut None,
        )?;
        let logits = self.forward_lm_head(&hidden)?;
        Ok((logits, hidden))
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        input_positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        self.forward_inner(
            input_ids,
            input_positions,
            kv_caches,
            input_metadata,
            false,
            &None,
            &None,
            false,
            None,
            &mut None,
        )
    }

    pub fn forward_embedding(
        &self,
        input_ids: &Tensor,
        input_positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        self.forward_inner(
            input_ids,
            input_positions,
            kv_caches,
            input_metadata,
            false,
            &None,
            &None,
            true,
            None,
            &mut None,
        )
    }

    fn forward_inner(
        &self,
        input_ids: &Tensor,
        input_positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embedded_inputs: bool,
        visual_pos_masks: &Option<Tensor>,
        deepstack_visual_embeds: &Option<Vec<Tensor>>,
        return_hidden: bool,
        collect_layer_ids: Option<&[usize]>,
        collected_layers: &mut Option<Vec<Tensor>>,
    ) -> Result<Tensor> {
        let seqlens = resolve_input_seqlens(input_metadata)?;

        let attention_mask = get_attention_causal_mask(
            &self.device,
            self.dtype,
            input_positions,
            &seqlens,
            self.cfg.sliding_window,
            input_metadata.is_prefill,
        );

        let mut xs = if embedded_inputs {
            input_ids.to_owned()
        } else {
            self.embed_forward(input_ids)?
        };
        if collect_layer_ids.is_some() {
            *collected_layers = Some(Vec::new());
        }

        let mut mamba_cache = self.mamba_cache.write();
        let seq_slots = resolve_mamba_seq_slots(
            "Qwen3.5 MoE",
            &self.device,
            input_metadata,
            xs.dim(0)?,
            &mut mamba_cache,
        )?;

        let mut kv_cache_idx = 0usize;
        for (idx, layer) in self.layers.iter().enumerate() {
            let cache = if layer.is_full_attention() {
                if let Some(kv_caches) = kv_caches {
                    let c = &kv_caches[kv_cache_idx];
                    kv_cache_idx += 1;
                    Some((&c.0, &c.1))
                } else {
                    None
                }
            } else {
                None
            };

            xs = layer.forward(
                &xs,
                attention_mask.as_ref(),
                input_positions,
                cache,
                input_metadata,
                &mut mamba_cache,
                &seq_slots,
            )?;
            if let Some(layer_ids) = collect_layer_ids {
                if layer_ids.contains(&idx) {
                    if let Some(layers) = collected_layers.as_mut() {
                        layers.push(xs.clone());
                    }
                }
            }
            if input_metadata.is_mtp_verify {
                if let (Ok(ids), Ok(buffers)) = (
                    self.dflash_target_layer_ids.lock(),
                    self.dflash_verify_hidden_buffers.lock(),
                ) {
                    if let Some(buffers) = buffers.as_ref() {
                        for (buffer_idx, &layer_id) in ids.iter().enumerate() {
                            if layer_id == idx {
                                if let Some(buffer) = buffers.get(buffer_idx) {
                                    let rows = xs.dim(0)?;
                                    if rows <= buffer.dim(0)? {
                                        buffer
                                            .narrow(0, 0, rows)?
                                            .copy_(&xs.to_dtype(buffer.dtype())?, 0)?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let (Some(pos_mask), Some(deepstacks)) = (visual_pos_masks, deepstack_visual_embeds)
            {
                if idx < deepstacks.len() {
                    xs = xs.apply_deep_stack(pos_mask, &deepstacks[idx])?;
                }
            }
        }

        if collect_layer_ids.is_some() {
            let logits_xs = if !seqlens.is_empty() {
                let indices: Vec<_> = seqlens.iter().map(|x| x - 1).collect();
                xs.index_select(
                    &Tensor::from_vec(indices, (seqlens.len(),), xs.device())?,
                    0,
                )?
            } else {
                xs
            };
            let logits_xs = self.norm.forward(&logits_xs)?;
            let logits = self.lm_head.forward(&logits_xs.to_dtype(self.dtype)?)?;
            return logits.to_dtype(DType::F32);
        }

        if !seqlens.is_empty() && !return_hidden {
            let indices: Vec<_> = seqlens.iter().map(|x| x - 1 as u32).collect();
            let batch = indices.len();
            xs = xs.index_select(&Tensor::from_vec(indices, (batch,), xs.device())?, 0)?;
        }

        let xs = self.norm.forward(&xs)?;

        if return_hidden {
            return xs.to_dtype(DType::F32);
        }
        if let Ok(guard) = self.mtp_hidden_buffer.lock() {
            if let Some(buf) = guard.as_ref() {
                if xs.elem_count() <= buf.elem_count() {
                    let _ = buf.copy_(&xs, 0);
                }
            }
        }
        self.lm_head
            .forward(&xs.to_dtype(self.dtype)?)?
            .to_dtype(DType::F32)
    }

    pub fn forward_with_deepstack(
        &self,
        input_ids: &Tensor,
        input_positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embedded_inputs: bool,
        visual_pos_masks: &Option<Tensor>,
        deepstack_visual_embeds: &Option<Vec<Tensor>>,
    ) -> Result<Tensor> {
        self.forward_inner(
            input_ids,
            input_positions,
            kv_caches,
            input_metadata,
            embedded_inputs,
            visual_pos_masks,
            deepstack_visual_embeds,
            false,
            None,
            &mut None,
        )
    }

    pub fn release_sequence_state(&self, sequence_id: usize) {
        self.mamba_cache.write().free_slot(sequence_id);
    }

    pub fn ensure_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        self.mamba_cache
            .write()
            .ensure_slots_for_sequences(sequence_ids)
    }

    pub fn get_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        self.mamba_cache
            .write()
            .get_slots_for_sequences(sequence_ids)
    }

    pub fn has_mamba_slot_for_sequence(&self, sequence_id: usize) -> bool {
        self.mamba_cache.read().get_slot(sequence_id).is_some()
    }

    pub fn lock_mamba_cache_for_graph(&self) -> RwLockWriteGuard<'_, MambaCache> {
        self.mamba_cache.write()
    }

    pub fn preallocate_mamba_cache(&self, max_num_seqs: usize) -> Result<()> {
        self.mamba_cache.write().reserve_capacity(max_num_seqs)
    }

    pub fn mtp_rollback_mamba(&self, seq_id: usize, keep_tokens: usize) -> Result<bool> {
        let slots = self.get_mamba_slots_for_sequences(&[seq_id])?;
        if slots.is_empty() {
            return Ok(false);
        }
        let seq_slots = Tensor::from_vec(
            slots
                .into_iter()
                .map(|slot| slot as i64)
                .collect::<Vec<_>>(),
            (1,),
            &self.device,
        )?;
        let mut restored = false;
        let mut mamba_cache = self.mamba_cache.write();
        for layer in &self.layers {
            restored |= layer.mtp_rollback_mamba(&mut mamba_cache, &seq_slots, keep_tokens)?;
        }
        Ok(restored)
    }

    pub fn set_mamba_prefix_cache_capacity(&self, capacity: usize) {
        self.mamba_cache.write().set_prefix_cache_capacity(capacity);
    }

    pub fn capture_mamba_prefix_state(
        &self,
        seq_id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        self.mamba_cache
            .write()
            .capture_prefix_state(seq_id, hash, preserve)
    }

    pub fn has_mamba_prefix_state(&self, hash: u64) -> bool {
        self.mamba_cache.write().has_prefix_state(hash)
    }

    pub fn restore_mamba_prefix_state(&self, seq_id: usize, hash: u64) -> Result<bool> {
        self.mamba_cache.write().restore_prefix_state(seq_id, hash)
    }

    pub fn reset_mamba_cache(&self) -> Result<()> {
        self.mamba_cache.write().reset_all()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn get_vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn get_config(&self) -> &Config {
        &self.cfg
    }
}

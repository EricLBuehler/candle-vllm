// src/models/qwen4.rs
// Qwen4 text decoder with hyper-connections, QSA attention, and GatedDeltaNet layers
use crate::backend::progress::ProgressLike;
use crate::backend::progress::ProgressReporter;
use crate::openai::distributed::embedding;
use crate::openai::distributed::{Comm, VocabParallelLinear};
use crate::openai::models::layers::deltanet::GatedDeltaNet;
use crate::openai::models::layers::mask::get_attention_causal_mask;
use crate::openai::models::layers::mlp::Mlp;
use crate::openai::models::layers::moe::{
    FusedMoe, FusedMoeFp8, FusedMoeISQ, FusedMoeMxfp4, FusedMoeNvfp4, FusedMoeWNA16,
};
use crate::openai::models::layers::qwen4::{
    ple::PlePrefixState, Qwen4HyperConnection, Qwen4QSAAttention,
};
use crate::openai::models::layers::rotary_emb::ScalingRotaryEmbedding;
use crate::openai::models::layers::{logit_rows, VarBuilderX};
use crate::openai::models::linear::LinearX as Linear;
use crate::openai::models::Config;
use crate::openai::models::{resolve_qwen3_hybrid_config, MoEConfig, QwenMoEConfig};
use crate::InputMetadataExt;
use attention_rs::mamba_cache::MambaCache;
use attention_rs::InputMetadata;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::Module;
use parking_lot::{RwLock, RwLockWriteGuard};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub ple: Option<Qwen4PleConfig>,
}

#[derive(Debug, Clone)]
pub struct Qwen4PleConfig {
    pub layer_ids: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct Qwen4RawConfig {
    hc_count: Option<usize>,
    hc_lowrank: Option<usize>,
    indexer_n_heads: Option<usize>,
    indexer_kv_heads: Option<usize>,
    indexer_head_dim: Option<usize>,
    indexer_budget: Option<usize>,
    indexer_compress_ratio: Option<usize>,
    ple_layer_ids: Option<Vec<usize>>,
    ngram_size: Option<usize>,
    heads_per_ngram: Option<usize>,
    ngram_vocab_size_base: Option<usize>,
    make_ngram_vocab_size_divisible_by: Option<usize>,
    split_ngram_parts: Option<usize>,
    ple_embed_dim: Option<usize>,
    ple_conv_kernel_size: Option<usize>,
    seed: Option<u64>,
    #[serde(alias = "layer_types")]
    layers_block_type: Option<Vec<String>>,
}

pub fn is_qwen4_arch_name(arch: &str) -> bool {
    matches!(
        arch,
        "Qwen4ExpForConditionalGeneration"
            | "Qwen4ExpForCausalLM"
            | "Qwen4ForCausalLM"
            | "Qwen4ForConditionalGeneration"
            | "Qwen4MoeForCausalLM"
            | "Qwen4MoeForConditionalGeneration"
            | "qwen4_exp"
    )
}

fn qwen4_raw(config: &Config) -> Qwen4RawConfig {
    config
        .extra_config_json
        .as_ref()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
        .and_then(|v| serde_json::from_value(v.get("text_config").cloned().unwrap_or(v)).ok())
        .unwrap_or_default()
}

pub fn resolve_qwen4_config(config: &Config) -> Result<Qwen4Config> {
    let raw = qwen4_raw(config);
    let ple = raw
        .ple_layer_ids
        .filter(|ids| !ids.is_empty())
        .map(|layer_ids| Qwen4PleConfig {
            layer_ids,
            ngram_size: raw.ngram_size.unwrap_or(3),
            heads_per_ngram: raw.heads_per_ngram.unwrap_or(8),
            ngram_vocab_size_base: raw.ngram_vocab_size_base.unwrap_or(20_000_000),
            make_vocab_size_divisible_by: raw.make_ngram_vocab_size_divisible_by.unwrap_or(128),
            split_ngram_parts: raw.split_ngram_parts.unwrap_or(128),
            ple_embed_dim: raw.ple_embed_dim.unwrap_or(2560),
            ple_conv_kernel_size: raw.ple_conv_kernel_size.unwrap_or(4),
            seed: raw.seed.unwrap_or(1234),
        });
    Ok(Qwen4Config {
        hc_count: raw.hc_count.unwrap_or(4),
        hc_lowrank: raw.hc_lowrank.unwrap_or(320),
        indexer_n_heads: raw.indexer_n_heads.unwrap_or(4),
        indexer_kv_heads: raw.indexer_kv_heads.unwrap_or(1),
        indexer_head_dim: raw.indexer_head_dim.unwrap_or(128),
        indexer_budget: raw.indexer_budget.unwrap_or(2048),
        indexer_compress_ratio: raw.indexer_compress_ratio.unwrap_or(4),
        ple,
    })
}

pub fn resolve_qwen4_layer_types(config: &Config) -> Vec<String> {
    let mut types = qwen4_raw(config)
        .layers_block_type
        .unwrap_or_else(|| vec!["qwen_sparse_attention".into(); config.num_hidden_layers]);
    for layer_type in &mut types {
        if layer_type == "full_attention" || layer_type == "attention" {
            *layer_type = "qwen_sparse_attention".into();
        }
    }
    if types.len() != config.num_hidden_layers {
        tracing::warn!(
            "Qwen4 layer_types length {} does not match num_hidden_layers {}; using sparse attention for every layer",
            types.len(), config.num_hidden_layers
        );
        vec!["qwen_sparse_attention".into(); config.num_hidden_layers]
    } else {
        types
    }
}

// =============================================================================
// MoE dispatch (reused from qwen3_5_moe pattern)
// =============================================================================

pub(super) enum MoeOrMlp {
    Dense(Mlp),
    Gguf(super::quantized_qwen3_5_moe::FusedMoe),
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
            Self::Dense(m) => m.forward(xs),
            Self::Gguf(m) => m.forward(xs, is_prefill),
            Self::FusedMoe(m) => m.forward(xs, is_prefill),
            Self::FusedMoeISQ(m) => m.forward(xs, is_prefill),
            Self::FusedMoeFp8(m) => m.forward(xs, is_prefill),
            Self::FusedMoeMxfp4(m) => m.forward(xs, is_prefill),
            Self::FusedMoeNvfp4(m) => m.forward(xs, is_prefill),
            Self::FusedMoeWNA16(m) => m.forward(xs, is_prefill),
        }
    }
}

// =============================================================================
// Attention type: QSA sparse attention or GatedDeltaNet
// =============================================================================

pub(super) enum Qwen4AttnType {
    QSAAttention(Qwen4QSAAttention),
    LinearAttention(GatedDeltaNet),
}

// =============================================================================
// Decoder layer: hyper-connection + hybrid attention + MoE
// =============================================================================

pub struct Qwen4DecoderLayer {
    pub(super) attn: Qwen4AttnType,
    pub(super) mlp: MoeOrMlp,
    pub(super) shared_gate: Option<Linear>,
    pub(super) shared_expert: Option<Mlp>,
    pub(super) attn_hyper_connection: Qwen4HyperConnection,
    pub(super) mlp_hyper_connection: Qwen4HyperConnection,
    pub(super) ple: Option<crate::openai::models::layers::qwen4::Qwen4Ple>,
}

impl Qwen4DecoderLayer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vb: VarBuilderX,
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        comm: Rc<Comm>,
        config: &Config,
        qwen4: &Qwen4Config,
        layer_type: &str,
        layer_idx: usize,
        gdn_layer_idx: usize,
        dtype: DType,
        weight_files: &[PathBuf],
        module_prefix: &str,
    ) -> Result<Self> {
        let hc_count = qwen4.hc_count;
        let hidden_size = config.hidden_size;
        let attn_hyper_connection = Qwen4HyperConnection::new(
            vb.clone(),
            comm.clone(),
            hc_count,
            hidden_size,
            qwen4.hc_lowrank,
            config.rms_norm_eps,
            dtype,
            true,
            "attn_hyper_connection",
        )?;
        let mlp_hyper_connection = Qwen4HyperConnection::new(
            vb.clone(),
            comm.clone(),
            hc_count,
            hidden_size,
            qwen4.hc_lowrank,
            config.rms_norm_eps,
            dtype,
            true,
            "mlp_hyper_connection",
        )?;

        let attn = if layer_type == "qwen_sparse_attention" {
            Qwen4AttnType::QSAAttention(Qwen4QSAAttention::new(
                rotary_emb,
                vb.pp("self_attn"),
                comm.clone(),
                config,
                qwen4,
                dtype,
            )?)
        } else {
            Qwen4AttnType::LinearAttention(GatedDeltaNet::new(
                vb.pp("linear_attn"),
                comm.clone(),
                config,
                gdn_layer_idx,
                config.mtp_enabled,
            )?)
        };

        let moe_cfg = match config.moe_config.as_ref() {
            Some(MoEConfig::QwenMoE(moe)) if moe.num_experts.unwrap_or(0) > 0 => Some(moe.clone()),
            _ => None,
        };
        let mlp = if moe_cfg.is_none() {
            MoeOrMlp::Dense(Mlp::new(config, vb.pp("mlp"), comm.clone())?)
        } else if let Some(q) = config.quantization_config.as_ref() {
            if q.quant_method == "fp8" {
                MoeOrMlp::FusedMoeFp8(FusedMoeFp8::new(
                    config,
                    vb.pp("mlp"),
                    comm.clone(),
                    dtype,
                    q,
                )?)
            } else if q.quant_method == "mxfp4" {
                MoeOrMlp::FusedMoeMxfp4(FusedMoeMxfp4::new(
                    config,
                    vb.pp("mlp"),
                    comm.clone(),
                    dtype,
                )?)
            } else if q.quant_method == "nvfp4" {
                MoeOrMlp::FusedMoeNvfp4(FusedMoeNvfp4::new(
                    config,
                    vb.pp("mlp"),
                    comm.clone(),
                    dtype,
                )?)
            } else if q.is_compressed_tensors || q.quant_method == "gptq" {
                MoeOrMlp::FusedMoeWNA16(FusedMoeWNA16::new(
                    config,
                    vb.pp("mlp"),
                    comm.clone(),
                    dtype,
                    q,
                )?)
            } else {
                MoeOrMlp::FusedMoe(FusedMoe::new(config, vb.pp("mlp"), comm.clone(), dtype)?)
            }
        } else if config.isq_quant.is_some() {
            MoeOrMlp::FusedMoeISQ(FusedMoeISQ::new(config, vb.pp("mlp"), comm.clone(), dtype)?)
        } else {
            MoeOrMlp::FusedMoe(FusedMoe::new(config, vb.pp("mlp"), comm.clone(), dtype)?)
        };

        let (shared_gate, shared_expert) = if let Some(intermediate_size) = moe_cfg
            .as_ref()
            .and_then(|m| m.shared_expert_intermediate_size)
            .filter(|v| *v > 0)
        {
            let gate_dtype = if config.isq_quant.is_some() {
                DType::F32
            } else {
                dtype
            };
            let weight = vb.pp("mlp.shared_expert_gate").get_with_hints_dtype(
                (1, hidden_size),
                "weight",
                Default::default(),
                gate_dtype,
            )?;
            let gate = Linear::new(weight, None, &None, &config.quantization_config);
            let mut shared_config = config.clone();
            shared_config.intermediate_size = intermediate_size;
            let shared = Mlp::new(&shared_config, vb.pp("mlp.shared_expert"), comm.clone())?;
            (Some(gate), Some(shared))
        } else {
            (None, None)
        };

        let ple = qwen4.ple.as_ref().and_then(|cfg| {
            let mut ids = cfg.layer_ids.clone();
            ids.sort_unstable();
            ids.dedup();
            ids.iter()
                .position(|id| *id == layer_idx + 1)
                .map(|dense_id| (cfg, dense_id))
        });
        let ple = match ple {
            Some((cfg, dense_id)) => Some(crate::openai::models::layers::qwen4::Qwen4Ple::new(
                vb.clone(),
                config,
                cfg,
                dense_id,
                hc_count,
                dtype,
                weight_files,
                module_prefix,
            )?),
            None => None,
        };
        Ok(Self {
            attn,
            mlp,
            shared_gate,
            shared_expert,
            attn_hyper_connection,
            mlp_hyper_connection,
            ple,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        xs: &Tensor,
        attention_mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        input_ids: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        mamba_cache: &mut MambaCache,
        seq_slots: &Tensor,
        rotary_emb: &Arc<ScalingRotaryEmbedding>,
        use_prepared_ple: bool,
        capture_attn_input: Option<&mut Vec<Tensor>>,
    ) -> Result<Tensor> {
        let use_prepared_ple = use_prepared_ple
            || input_metadata
                .flashinfer_metadata
                .as_ref()
                .is_some_and(|metadata| metadata.use_cuda_graph);
        // PLE adds its n-gram delta directly to the multi-stream HC state
        // before the attention hyper-connection read (reference ordering).
        let ple_xs;
        let xs = if let Some(ple) = &self.ple {
            let ple_delta = if use_prepared_ple {
                ple.forward_prepared(xs, seq_slots, input_metadata.is_mtp_verify)?
            } else {
                ple.forward(xs, input_ids, positions, input_metadata, seq_slots)?
            };
            ple_xs = (xs + ple_delta)?;
            &ple_xs
        } else {
            xs
        };
        let (attn_input, attn_hc_state) = self.attn_hyper_connection.read(xs)?;
        if let Some(taps) = capture_attn_input {
            taps.push(attn_input.clone());
        }
        let attn_output = match &self.attn {
            Qwen4AttnType::QSAAttention(qsa) => qsa.forward(
                &attn_input,
                rotary_emb,
                attention_mask,
                positions,
                cache,
                input_metadata,
                seq_slots,
            )?,
            Qwen4AttnType::LinearAttention(gdn) => {
                gdn.forward(&attn_input, mamba_cache, input_metadata, seq_slots)?
            }
        };
        let xs = self
            .attn_hyper_connection
            .write(&attn_output, &attn_hc_state)?;

        let (mlp_input, mlp_hc_state) = self.mlp_hyper_connection.read(&xs)?;

        let shared_output = match (&self.shared_gate, &self.shared_expert) {
            (Some(gate), Some(expert)) => Some(expert.forward_gated(&mlp_input, gate)?),
            _ => None,
        };

        let mlp_output = self
            .mlp
            .forward(&mlp_input, input_metadata.moe_is_prefill())?;
        let block_out = if let Some(shared_output) = shared_output {
            (mlp_output + shared_output)?
        } else {
            mlp_output
        };

        self.mlp_hyper_connection.write(&block_out, &mlp_hc_state)
    }

    pub fn is_qsa_attention(&self) -> bool {
        matches!(&self.attn, Qwen4AttnType::QSAAttention(_))
    }

    fn prepare_ple_graph_input(
        &self,
        input_ids: &[u32],
        positions: &[i64],
        slots: &[usize],
    ) -> Result<()> {
        if let Some(ple) = &self.ple {
            ple.prepare_graph_input(input_ids, positions, slots)?;
        }
        Ok(())
    }

    fn reset_ple_state(&self) -> Result<()> {
        if let Some(ple) = &self.ple {
            ple.reset_state()?;
        }
        Ok(())
    }

    fn release_ple_slot(&self, slot: usize) -> Result<()> {
        if let Some(ple) = &self.ple {
            ple.release_slot(slot)?;
        }
        Ok(())
    }
}

// =============================================================================
// Qwen4 Causal LM
// =============================================================================

pub struct Qwen4ForCausalLM {
    embed_tokens: candle_nn::Embedding,
    layers: Vec<Qwen4DecoderLayer>,
    hyper_connection_mixer: Qwen4HyperConnection,
    rotary_emb: Arc<ScalingRotaryEmbedding>,
    lm_head: VocabParallelLinear,
    mamba_cache: RwLock<MambaCache>,
    // Shares the GDN prefix lifetime, including device eviction and CPU spill.
    ple_prefixes: RwLock<HashMap<u64, Vec<PlePrefixState>>>,
    verify_taps: RwLock<Vec<(usize, Tensor)>>,
    device: Device,
    config: Config,
    dtype: DType,
    vocab_size: usize,
    hc_count: usize,
    hc_hidden_size: usize,
    /// Pre-allocated hidden state buffer for MTP speculative decoding (graph-safe).
    pub mtp_hidden_buffer: std::sync::Mutex<Option<Tensor>>,
}

impl Qwen4ForCausalLM {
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
        if let Some(raw) = config.extra_config_json.as_deref() {
            let root: serde_json::Value =
                serde_json::from_str(raw).map_err(candle_core::Error::wrap)?;
            let text = root.get("text_config").unwrap_or(&root);
            let moe_value = text
                .get("moe_cfg")
                .or_else(|| text.get("moe_config"))
                .unwrap_or(text);
            if config.moe_config.is_none() {
                if let Ok(moe) = serde_json::from_value::<QwenMoEConfig>(moe_value.clone()) {
                    if moe.num_experts.unwrap_or(0) > 0 {
                        config.moe_config = Some(MoEConfig::QwenMoE(moe));
                    }
                } else if config
                    .architectures
                    .as_ref()
                    .is_some_and(|a| a.iter().any(|arch| arch.starts_with("Qwen4Moe")))
                {
                    candle_core::bail!("Qwen4 MoE config is missing required expert fields");
                }
            }
            // Qwen4 normalizes over the selected experts by default. The shared
            // QwenMoEConfig defaults to false for older architectures.
            if let Some(MoEConfig::QwenMoE(moe)) = &mut config.moe_config {
                moe.norm_topk_prob = moe_value
                    .get("norm_topk_prob")
                    .or_else(|| text.get("norm_topk_prob"))
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(true);
            }
        }
        Ok(config)
    }

    fn expand_hc_hidden(&self, xs: &Tensor) -> Result<Tensor> {
        let (seq_len, hidden) = xs.dims2()?;
        if hidden != self.config.hidden_size {
            candle_core::bail!(
                "Qwen4 expected hidden_size {}, got {}",
                self.config.hidden_size,
                hidden
            );
        }
        let xs = xs.reshape((seq_len, 1, hidden))?;
        xs.broadcast_as((seq_len, self.hc_count, hidden))?
            .flatten(1, 2)
    }

    fn collapse_hc_hidden(&self, xs: &Tensor) -> Result<Tensor> {
        let (collapsed, _) = self.hyper_connection_mixer.read(xs)?;
        Ok(collapsed)
    }

    fn resolve_seq_slots(
        &self,
        input_metadata: &InputMetadata,
        token_count: usize,
    ) -> Result<Tensor> {
        if let Some(slot_mapping) = &input_metadata.mamba_slot_mapping {
            if slot_mapping.dtype() != DType::I64 {
                candle_core::bail!(
                    "Qwen4 expects mamba_slot_mapping dtype I64, got {:?}",
                    slot_mapping.dtype()
                )
            }
            let slot_count = slot_mapping.dim(0)?;
            if slot_count == 0 {
                candle_core::bail!("Qwen4 received empty mamba_slot_mapping")
            }
            if !input_metadata.is_prefill && slot_count != token_count {
                candle_core::bail!(
                    "Qwen4 decode mamba_slot_mapping length mismatch: slots={} tokens={}",
                    slot_count,
                    token_count
                )
            }
            return Ok(slot_mapping.clone());
        }

        let sequence_ids = input_metadata
            .sequence_ids
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Qwen4 requires sequence_ids".into()))?;
        if sequence_ids.is_empty() {
            candle_core::bail!("Qwen4 received empty sequence_ids");
        }

        let slots = if input_metadata.is_prefill {
            self.ensure_mamba_slots_for_sequences(sequence_ids)?
        } else {
            self.get_mamba_slots_for_sequences(sequence_ids)?
        };
        if slots.is_empty() {
            candle_core::bail!("Qwen4 resolved empty mamba slots from sequence_ids");
        }
        if !input_metadata.is_prefill && slots.len() != token_count {
            candle_core::bail!(
                "Qwen4 decode mamba slot count mismatch: slots={} tokens={}",
                slots.len(),
                token_count
            );
        }

        let slots_i64 = slots.into_iter().map(|s| s as i64).collect::<Vec<_>>();
        let len = slots_i64.len();
        Tensor::from_vec(slots_i64, (len,), &self.device)
    }

    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        dtype: DType,
        is_gpt_neox: bool,
        device: &Device,
        progress_reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        Self::new_with_prefix_and_weights(
            vb,
            comm,
            config,
            dtype,
            is_gpt_neox,
            device,
            progress_reporter,
            None,
            &[],
        )
    }

    pub fn new_with_prefix(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        dtype: DType,
        is_gpt_neox: bool,
        device: &Device,
        progress_reporter: Arc<RwLock<ProgressReporter>>,
        prefix: Option<String>,
    ) -> Result<Self> {
        Self::new_with_prefix_and_weights(
            vb,
            comm,
            config,
            dtype,
            is_gpt_neox,
            device,
            progress_reporter,
            prefix,
            &[],
        )
    }

    pub fn new_with_prefix_and_weights(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        dtype: DType,
        is_gpt_neox: bool,
        device: &Device,
        progress_reporter: Arc<RwLock<ProgressReporter>>,
        prefix: Option<String>,
        weight_files: &[PathBuf],
    ) -> Result<Self> {
        let resolved =
            crate::openai::models::utils::resolve_text_backbone(vb, config.tie_word_embeddings);
        let model_prefix = prefix.unwrap_or_else(|| resolved.prefix.to_string());
        let vb_m = if model_prefix.is_empty() {
            vb.clone()
        } else {
            vb.pp(model_prefix.trim_end_matches('.'))
        };
        let mut model_config = config.clone();
        if model_config
            .architectures
            .as_ref()
            .is_none_or(|a| !a.iter().any(|x| is_qwen4_arch_name(x)))
        {
            model_config.architectures = Some(vec!["Qwen4ExpForCausalLM".to_string()]);
        }
        let qwen4 = resolve_qwen4_config(&model_config)?;
        let hc_count = qwen4.hc_count;

        let embed_tokens = embedding(
            model_config.vocab_size,
            model_config.hidden_size,
            vb_m.pp("embed_tokens"),
        )?;
        let rotary_dtype = if model_config.higher_precision_required() {
            DType::F32
        } else {
            dtype
        };
        let rotary_emb = Arc::new(ScalingRotaryEmbedding::new(
            rotary_dtype,
            &model_config,
            device,
            is_gpt_neox,
        )?);
        let layer_types = resolve_qwen4_layer_types(&model_config);
        if layer_types.len() != model_config.num_hidden_layers {
            candle_core::bail!(
                "Qwen4 layer_types count {} does not match num_hidden_layers {}",
                layer_types.len(),
                model_config.num_hidden_layers
            );
        }
        let mut layers = Vec::with_capacity(model_config.num_hidden_layers);
        let mut gdn_layer_idx = 0usize;
        for (i, layer_type) in layer_types.iter().enumerate() {
            let current_gdn_idx = if layer_type == "linear_attention" {
                let idx = gdn_layer_idx;
                gdn_layer_idx += 1;
                idx
            } else {
                0
            };
            layers.push(Qwen4DecoderLayer::new(
                vb_m.pp("layers").pp(i),
                rotary_emb.clone(),
                comm.clone(),
                &model_config,
                &qwen4,
                layer_type,
                i,
                current_gdn_idx,
                dtype,
                weight_files,
                &format!("{}.layers.{}", model_prefix.trim_end_matches('.'), i),
            )?);
            progress_reporter.write().set_progress(i + 1);
        }
        let hyper_connection_mixer = Qwen4HyperConnection::new(
            vb.clone(),
            comm.clone(),
            hc_count,
            model_config.hidden_size,
            qwen4.hc_lowrank,
            model_config.rms_norm_eps,
            dtype,
            false,
            &format!(
                "{}.hyper_connection_mixer",
                model_prefix.trim_end_matches('.')
            ),
        )?;
        let tie_word_embeddings = resolved.tie_word_embeddings;
        let lm_head = if tie_word_embeddings {
            VocabParallelLinear::from_weight_bias(
                embed_tokens.embeddings().clone(),
                None,
                comm.clone(),
                model_config.vocab_size,
                dtype,
            )?
        } else {
            // Multimodal Qwen4 checkpoints place the text backbone under
            // `model.language_model`, but keep `lm_head.weight` at the root.
            // Prefer a head next to the text backbone when present, then fall
            // back to the checkpoint root.
            let lm_head_vb = if vb_m.contains_tensor("lm_head.weight") {
                vb_m.pp("lm_head")
            } else {
                vb.pp("lm_head")
            };
            VocabParallelLinear::load_no_bias(
                model_config.hidden_size,
                model_config.vocab_size,
                lm_head_vb,
                comm.clone(),
                &model_config.isq_quant,
                &model_config.quantization_config,
                dtype,
            )?
        };

        Self::from_parts(
            model_config,
            comm,
            dtype,
            device,
            embed_tokens,
            layers,
            hyper_connection_mixer,
            rotary_emb,
            lm_head,
            hc_count,
            gdn_layer_idx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_parts(
        model_config: Config,
        comm: Rc<Comm>,
        dtype: DType,
        device: &Device,
        embed_tokens: candle_nn::Embedding,
        layers: Vec<Qwen4DecoderLayer>,
        hyper_connection_mixer: Qwen4HyperConnection,
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        lm_head: VocabParallelLinear,
        hc_count: usize,
        num_gdn_layers: usize,
    ) -> Result<Self> {
        let hc_hidden_size = hc_count * model_config.hidden_size;
        let vocab_size = model_config.vocab_size;
        let hybrid = resolve_qwen3_hybrid_config(&model_config);
        let world_size = comm.world_size();
        let num_v_heads = hybrid.num_v_heads;
        let num_k_heads = hybrid.num_k_heads;
        if num_v_heads % world_size != 0 || num_k_heads % world_size != 0 {
            candle_core::bail!(
                "linear attention heads must be divisible by tensor parallel world_size (num_v_heads={}, num_k_heads={}, world_size={})",
                num_v_heads,
                num_k_heads,
                world_size
            );
        }
        let num_v_heads = num_v_heads / world_size;
        let num_k_heads = num_k_heads / world_size;
        let key_head_dim = hybrid.key_head_dim;
        let value_head_dim = hybrid.value_head_dim;
        let conv_kernel_size = hybrid.conv_kernel_size;
        let d_conv = num_k_heads * key_head_dim * 2 + num_v_heads * value_head_dim;
        let max_batch_size = 1;

        let mamba_cache = if num_gdn_layers > 0 {
            MambaCache::new(
                num_gdn_layers,
                max_batch_size,
                d_conv,
                conv_kernel_size,
                num_v_heads,
                key_head_dim,
                value_head_dim,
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
            hyper_connection_mixer,
            rotary_emb,
            lm_head,
            mamba_cache: RwLock::new(mamba_cache),
            ple_prefixes: RwLock::new(HashMap::new()),
            verify_taps: RwLock::new(Vec::new()),
            device: device.clone(),
            config: model_config,
            dtype,
            vocab_size,
            hc_count,
            hc_hidden_size,
            mtp_hidden_buffer: std::sync::Mutex::new(None),
        })
    }

    pub fn embed_forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.embed_tokens.forward(xs)?;
        if self.config.isq_quant.is_some() && xs.dtype() != DType::F32 {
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
            (max_batch_size, self.hc_hidden_size),
            self.dtype,
            &self.device,
        )?;
        if let Ok(mut guard) = self.mtp_hidden_buffer.lock() {
            *guard = Some(buf);
        }
        Ok(())
    }

    pub fn forward_with_hidden(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
    ) -> Result<(Tensor, Tensor)> {
        let mut none_layers = None;
        let hidden = self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            true,
            None,
            &mut none_layers,
            false,
        )?;
        let logits = if self.config.isq_quant.is_some() {
            self.lm_head.forward(&hidden)?
        } else {
            self.lm_head
                .forward(&hidden.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)?
        };
        Ok((logits, hidden))
    }

    pub fn forward_lm_head(&self, hidden: &Tensor) -> Result<Tensor> {
        if self.config.isq_quant.is_some() {
            self.lm_head.forward(hidden)
        } else {
            self.lm_head
                .forward(&hidden.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)
        }
    }

    fn forward_inner(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        visual_pos_masks: &Option<Tensor>,
        deepstack_visual_embeds: &Option<Vec<Tensor>>,
        return_hidden: bool,
        collect_layer_ids: Option<&[usize]>,
        collected_layers: &mut Option<Vec<Tensor>>,
        use_prepared_ple: bool,
    ) -> Result<Tensor> {
        let seqlens = input_metadata.seqlens.clone().unwrap_or_default();
        let attention_mask = get_attention_causal_mask(
            &self.device,
            self.dtype,
            positions,
            &seqlens,
            self.config.sliding_window,
            input_metadata.is_prefill && !input_metadata.is_mtp_verify,
        );

        let embed = if embeded_inputs {
            input_ids.to_owned()
        } else {
            self.embed_forward(input_ids)?
        };
        let mut xs = self.expand_hc_hidden(&embed)?;

        if collect_layer_ids.is_some() {
            *collected_layers = Some(Vec::new());
        }

        let mut kv_cache_idx = 0usize;
        let seq_slots = self.resolve_seq_slots(input_metadata, xs.dim(0)?)?;
        let mut mamba_cache = self.mamba_cache.write();

        for (i, layer) in self.layers.iter().enumerate() {
            let cache = if layer.is_qsa_attention() {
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

            // Layer N's DFlash tap is the mixed attention input of layer N+1.
            // The raw residual carries hc_count streams, not a single hidden vector.
            let capture = collected_layers
                .as_mut()
                .filter(|_| i > 0 && collect_layer_ids.is_some_and(|ids| ids.contains(&(i - 1))));
            xs = layer.forward(
                &xs,
                attention_mask.as_ref(),
                positions,
                input_ids,
                cache,
                input_metadata,
                &mut mamba_cache,
                &seq_slots,
                &self.rotary_emb,
                use_prepared_ple,
                capture,
            )?;

            if let (Some(pos_mask), Some(deepstacks)) = (visual_pos_masks, deepstack_visual_embeds)
            {
                use crate::openai::models::layers::deepstack::ApplyDeepStack;
                if i < deepstacks.len() {
                    xs = xs.apply_deep_stack(pos_mask, &deepstacks[i])?;
                }
            }
        }

        if let Some(ids) = collect_layer_ids {
            // The last layer has no successor, so use the final mixer for its tap.
            let logits_xs = if ids.last().is_some_and(|&id| id + 1 == self.layers.len()) {
                let mixed = self.collapse_hc_hidden(&xs)?;
                if let Some(taps) = collected_layers {
                    taps.push(mixed.clone());
                }
                logit_rows(&mixed, &seqlens, input_metadata.is_mtp_verify)?
            } else {
                self.collapse_hc_hidden(&logit_rows(&xs, &seqlens, input_metadata.is_mtp_verify)?)?
            };
            return self.forward_lm_head(&logits_xs);
        }

        if !return_hidden {
            xs = logit_rows(&xs, &seqlens, input_metadata.is_mtp_verify)?;
        }

        if return_hidden {
            return self.collapse_hc_hidden(&xs)?.to_dtype(DType::F32);
        }

        if let Ok(guard) = self.mtp_hidden_buffer.lock() {
            if let Some(buf) = guard.as_ref() {
                if xs.elem_count() <= buf.elem_count() {
                    let _ = buf.copy_(&xs, 0);
                }
            }
        }

        let xs = self.collapse_hc_hidden(&xs)?;
        if self.config.isq_quant.is_some() {
            self.lm_head.forward(&xs)
        } else {
            self.lm_head
                .forward(&xs.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)
        }
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            false,
            &None,
            &None,
            false,
            None,
            &mut none_layers,
            false,
        )
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn allocate_verify_taps(&self, ids: &[usize], width: usize) -> Result<()> {
        let mut taps = self.verify_taps.write();
        for &id in ids {
            taps.push((
                id,
                Tensor::zeros((width, self.config.hidden_size), self.dtype, &self.device)?,
            ));
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn verify_hiddens(&self, width: usize) -> Result<Vec<Tensor>> {
        self.verify_taps
            .read()
            .iter()
            .map(|(_, t)| t.narrow(0, 0, width))
            .collect()
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn prepare_verify_graph(
        &self,
        seq: usize,
        tokens: &[u32],
        start: usize,
    ) -> Result<()> {
        let slot = self.get_mamba_slots_for_sequences(&[seq])?[0];
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.prepare_verify_graph(tokens, start, slot)?;
            }
            if let Qwen4AttnType::QSAAttention(qsa) = &layer.attn {
                qsa.prepare_verify_graph(start)?;
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn commit_graph_ple(&self, seq: usize, keep: usize) -> Result<()> {
        let slot = self.get_mamba_slots_for_sequences(&[seq])?[0];
        for ple in self.layers.iter().filter_map(|l| l.ple.as_ref()) {
            ple.rollback_verify(slot, keep)?;
        }
        Ok(())
    }

    /// CUDA graph decode entry point. PLE's host lookup has been prepared into
    /// stable device buffers before the graph is replayed.
    pub fn forward_graph(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
    ) -> Result<Tensor> {
        if input_metadata.is_mtp_verify {
            let taps = self.verify_taps.read();
            let ids = taps.iter().map(|(id, _)| *id).collect::<Vec<_>>();
            let mut collected = None;
            let logits = self.forward_inner(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                embeded_inputs,
                &None,
                &None,
                false,
                Some(&ids),
                &mut collected,
                true,
            )?;
            let rows = collected.unwrap_or_default();
            if rows.len() != taps.len() {
                candle_core::bail!("Missing Qwen4 DFlash2 graph taps");
            }
            for ((_, dst), src) in taps.iter().zip(&rows) {
                dst.narrow(0, 0, src.dim(0)?)?
                    .copy_(&src.to_dtype(dst.dtype())?, 0)?;
            }
            return Ok(logits);
        }
        if input_metadata.is_prefill {
            candle_core::bail!("Qwen4 graph entry point is only valid for decode");
        }
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            false,
            None,
            &mut none_layers,
            true,
        )
    }

    pub fn forward_embedding(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            false,
            &None,
            &None,
            true,
            None,
            &mut none_layers,
            false,
        )
    }

    pub fn forward_collecting_layers(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        target_layer_ids: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let mut collected_layers = None;
        let logits = self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            &None,
            &None,
            false,
            Some(target_layer_ids),
            &mut collected_layers,
            false,
        )?;
        Ok((logits, collected_layers.unwrap_or_default()))
    }

    pub fn forward_with_deepstack(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        embeded_inputs: bool,
        visual_pos_masks: &Option<Tensor>,
        deepstack_visual_embeds: &Option<Vec<Tensor>>,
    ) -> Result<Tensor> {
        let mut none_layers = None;
        self.forward_inner(
            input_ids,
            positions,
            kv_caches,
            input_metadata,
            embeded_inputs,
            visual_pos_masks,
            deepstack_visual_embeds,
            false,
            None,
            &mut none_layers,
            false,
        )
    }

    pub fn lm_head_forward(&self, hidden: &Tensor) -> Result<Tensor> {
        if self.config.isq_quant.is_some() {
            self.lm_head.forward(hidden)
        } else {
            self.lm_head
                .forward(&hidden.to_dtype(self.dtype)?)?
                .to_dtype(DType::F32)
        }
    }

    pub fn get_vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn get_config(&self) -> &Config {
        &self.config
    }

    pub fn has_mamba_slot_for_sequence(&self, sequence_id: usize) -> bool {
        self.mamba_cache.read().get_slot(sequence_id).is_some()
    }

    pub fn release_sequence_state(&self, sequence_id: usize) {
        let slot = self
            .mamba_cache
            .read()
            .get_slots_for_sequences(&[sequence_id])
            .ok()
            .and_then(|slots| slots.first().copied());
        if let Some(slot) = slot {
            for layer in &self.layers {
                if let Err(error) = layer.release_ple_slot(slot) {
                    tracing::error!(
                        "Failed to release Qwen4 PLE state for sequence {sequence_id}, slot {slot}: {error}"
                    );
                }
            }
        }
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

    pub fn prepare_graph_ple_inputs(
        &self,
        input_ids: &[u32],
        positions: &[i64],
        sequence_ids: &[usize],
    ) -> Result<()> {
        if !self.layers.iter().any(|layer| layer.ple.is_some()) {
            return Ok(());
        }
        if input_ids.len() != positions.len() || input_ids.len() != sequence_ids.len() {
            candle_core::bail!("Qwen4 graph PLE input lengths do not match");
        }
        let slots = self.get_mamba_slots_for_sequences(sequence_ids)?;
        for layer in &self.layers {
            layer.prepare_ple_graph_input(input_ids, positions, &slots)?;
        }
        Ok(())
    }

    pub fn reset_ple_state(&self) -> Result<()> {
        for layer in &self.layers {
            layer.reset_ple_state()?;
        }
        Ok(())
    }

    pub fn lock_mamba_cache_for_graph(&self) -> RwLockWriteGuard<'_, MambaCache> {
        self.mamba_cache.write()
    }

    pub fn preallocate_mamba_cache(&self, max_num_seqs: usize) -> Result<()> {
        self.mamba_cache.write().reserve_capacity(max_num_seqs)?;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.preallocate_state(max_num_seqs)?;
            }
        }
        Ok(())
    }

    pub fn set_mamba_prefix_cache_capacity(&self, capacity: usize) {
        let mut cache = self.mamba_cache.write();
        cache.set_prefix_cache_capacity(capacity);
        self.ple_prefixes
            .write()
            .retain(|hash, _| cache.has_prefix_state(*hash));
    }

    pub fn capture_mamba_prefix_state(
        &self,
        seq_id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        let mut cache = self.mamba_cache.write();
        let Some(slot) = cache.get_slot(seq_id) else {
            return Ok(false);
        };
        let snapshots = self
            .layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .map(|ple| ple.capture_prefix(slot))
            .collect::<Result<Vec<_>>>()?;
        if !cache.capture_prefix_state(seq_id, hash, preserve)? {
            return Ok(false);
        }
        let mut prefixes = self.ple_prefixes.write();
        prefixes.retain(|hash, _| cache.has_prefix_state(*hash));
        prefixes.insert(hash, snapshots);
        Ok(true)
    }

    pub fn has_mamba_prefix_state(&self, hash: u64) -> bool {
        self.mamba_cache.read().has_prefix_state(hash)
            && self.ple_prefixes.read().contains_key(&hash)
    }

    pub fn remove_mamba_prefix_state(&self, hash: u64) -> bool {
        let mut cache = self.mamba_cache.write();
        let existed = cache.has_prefix_state(hash);
        cache.remove_prefix_state(hash);
        self.ple_prefixes.write().remove(&hash);
        existed
    }

    pub fn restore_mamba_prefix_state(&self, seq_id: usize, hash: u64) -> Result<bool> {
        let mut cache = self.mamba_cache.write();
        let prefixes = self.ple_prefixes.read();
        let (Some(slot), Some(snapshots)) = (cache.get_slot(seq_id), prefixes.get(&hash)) else {
            return Ok(false);
        };
        if !cache.restore_prefix_state(seq_id, hash)? {
            return Ok(false);
        }
        for (ple, state) in self
            .layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .zip(snapshots)
        {
            ple.restore_prefix(slot, state)?;
        }
        Ok(true)
    }

    pub fn mtp_rollback_mamba(&self, seq_id: usize, keep_tokens: usize) -> Result<bool> {
        self.mtp_rollback_mamba_at(seq_id, keep_tokens, 0)
    }

    pub fn mtp_rollback_mamba_at(
        &self,
        seq_id: usize,
        keep_tokens: usize,
        snapshot_offset: usize,
    ) -> Result<bool> {
        let mut mamba_cache = self.mamba_cache.write();

        let slot = mamba_cache.get_slots_for_sequences(&[seq_id])?[0];
        let seq_slots = Tensor::new(&[slot as i64], &self.device)?;
        for layer in &self.layers {
            if let Some(ple) = &layer.ple {
                ple.rollback_verify(slot, keep_tokens)?;
            }
            match &layer.attn {
                Qwen4AttnType::LinearAttention(gdn) => gdn.rollback_mtp_verify_at(
                    &mut mamba_cache,
                    &seq_slots,
                    keep_tokens,
                    snapshot_offset,
                )?,
                Qwen4AttnType::QSAAttention(qsa) => {
                    qsa.rollback_verify(slot, keep_tokens, snapshot_offset)?
                }
            }
        }
        Ok(true)
    }

    pub fn reset_mamba_cache(&self) -> Result<()> {
        self.mamba_cache.write().reset_all()?;
        self.ple_prefixes.write().clear();
        self.reset_ple_state()
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

#[test]
fn dflash_verify_preserves_all_rows_for_acceptance_and_continuation() -> Result<()> {
    use super::qwen3_5_mtp::verify_draft_greedy;
    let logits = Tensor::new(&[[0f32, 1.], [1., 0.], [0., 1.], [1., 0.]], &Device::Cpu)?;
    let prefill = logit_rows(&logits, &[2, 4], false)?;
    assert_eq!(prefill.to_vec2::<f32>()?, [vec![1., 0.], vec![1., 0.]]);
    let verify = logit_rows(&logits, &[4], true)?;
    for (tokens, accepted, next) in [([0, 0, 1], 0, 1), ([1, 1, 1], 1, 0), ([1, 0, 1], 3, 0)] {
        let result = verify_draft_greedy(&verify, &tokens)?;
        assert_eq!(result.num_accepted, accepted);
        assert_eq!(result.continuation_token, next);
    }
    assert_eq!(logit_rows(&logits, &[2, 2], true)?.dims(), &[4, 2]);
    Ok(())
}

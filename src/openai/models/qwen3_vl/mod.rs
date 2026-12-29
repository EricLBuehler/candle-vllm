use parking_lot::{RwLock, RwLockWriteGuard};
use std::rc::Rc;
use std::sync::Arc;

pub mod config;
pub mod input;
pub mod vision;

use crate::backend::progress::ProgressReporter;
use crate::openai::distributed::{Comm, VarBuilder};
use crate::openai::models::{
    quantized_qwen3_5::GGUFQWen3_5, quantized_qwen3_5_moe::GGUFQWen3_5MoE, qwen::Qwen,
    qwen3_5::Qwen3_5, qwen3_5_moe::Qwen3_5MoE, qwen3_moe::Qwen3MoE, Config,
};
use crate::openai::multimodal::ImageData;
use crate::openai::utils::{
    build_multimodal_extra_config, build_vision_config_from_gguf, gguf_vision_tensors_to_vb,
    load_gguf_vision_tensors, tokenizer_token_id,
};
use crate::InputMetadata;
use attention_rs::mamba_cache::MambaCache;
use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Result, Tensor, D};
use config::Qwen3VLConfig;
use vision::Qwen3VLVisionModel;

pub enum Qwen3TextModel {
    Dense(Qwen),
    MoE(Qwen3MoE),
    Dense35(Qwen3_5),
    MoE35(Qwen3_5MoE),
    Dense35GGUF(GGUFQWen3_5),
    MoE35GGUF(GGUFQWen3_5MoE),
}

pub struct Qwen3VLForConditionalGeneration {
    text_model: Qwen3TextModel,
    vision_model: Qwen3VLVisionModel,
    image_token_id: u32,
    cfg: Config,
}

impl Qwen3VLForConditionalGeneration {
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
        assert!(
            cfg.extra_config_json.is_some(),
            "Invalid multimodal config file"
        );
        let mut mm_cfg: Qwen3VLConfig =
            serde_json::from_str(cfg.extra_config_json.as_ref().unwrap())
                .map_err(candle_core::Error::wrap)?;
        mm_cfg.text_config = cfg.clone();
        if let Some(mut qcfg) = mm_cfg.quantization_config.clone() {
            qcfg.normalize_compressed_tensors()?;
            mm_cfg.text_config.quantization_config = Some(qcfg);
        }

        // Qwen3.5 multimodal exports use the newer `vision_tower` /
        // `language_model.model` roots, while older Qwen-VL checkpoints use
        // `model.visual` / `model.language_model`.
        let vision_prefix = if vb.contains_tensor("vision_tower.patch_embed.proj.weight") {
            "vision_tower"
        } else {
            "model.visual"
        };
        let text_prefix = if vb.contains_tensor("language_model.model.embed_tokens.weight")
            || vb.contains_tensor("language_model.model.embed_tokens.scales")
        {
            "language_model.model"
        } else {
            "model.language_model"
        };
        let vision_model =
            Qwen3VLVisionModel::new(&mm_cfg.vision_config, &vb.pp(vision_prefix), dtype, device)?;

        let arch = mm_cfg
            .architectures
            .clone()
            .unwrap_or(vec!["Qwen3VLForConditionalGeneration".to_string()]);
        let arch = arch[0].as_str();
        let next_is_moe = matches!(
            cfg.moe_config.as_ref(),
            Some(crate::openai::models::MoEConfig::QwenMoE(moe_cfg))
                if moe_cfg.num_experts.unwrap_or(0) > 0
        );

        let text_model = match arch {
            "Qwen3VLMoeForConditionalGeneration" => Qwen3TextModel::MoE(Qwen3MoE::new_with_prefix(
                vb.clone(),
                cfg,
                dtype,
                device,
                comm.clone(),
                progress_reporter.clone(),
                Some(text_prefix.to_string()),
            )?),
            "Qwen3_5MoeForConditionalGeneration" => {
                Qwen3TextModel::MoE35(Qwen3_5MoE::new_with_prefix_and_mtp(
                    vb.clone(),
                    cfg,
                    dtype,
                    device,
                    comm.clone(),
                    progress_reporter.clone(),
                    Some(text_prefix.to_string()),
                    mtp_enabled,
                )?)
            }
            "Qwen3_5ForConditionalGeneration" => {
                Qwen3TextModel::Dense35(Qwen3_5::new_with_prefix_and_mtp(
                    vb.clone(),
                    cfg,
                    dtype,
                    device,
                    comm.clone(),
                    progress_reporter.clone(),
                    Some(text_prefix.to_string()),
                    mtp_enabled,
                )?)
            }
            "Qwen3NextForConditionalGeneration" if next_is_moe => {
                Qwen3TextModel::MoE35(Qwen3_5MoE::new_with_prefix_and_mtp(
                    vb.clone(),
                    cfg,
                    dtype,
                    device,
                    comm.clone(),
                    progress_reporter.clone(),
                    Some(text_prefix.to_string()),
                    mtp_enabled,
                )?)
            }
            "Qwen3NextForConditionalGeneration" => {
                Qwen3TextModel::Dense35(Qwen3_5::new_with_prefix_and_mtp(
                    vb.clone(),
                    cfg,
                    dtype,
                    device,
                    comm.clone(),
                    progress_reporter.clone(),
                    Some(text_prefix.to_string()),
                    mtp_enabled,
                )?)
            }
            _ => Qwen3TextModel::Dense(Qwen::new_with_prefix(
                vb,
                cfg,
                dtype,
                device,
                comm,
                progress_reporter,
                Some(text_prefix.to_string()),
            )?),
        };

        Ok(Self {
            text_model,
            vision_model,
            image_token_id: mm_cfg.image_token_id,
            cfg: cfg.clone(),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        let (mut input_embeds, dtype) = match &self.text_model {
            Qwen3TextModel::Dense(m) => (m.embed_forward(input_ids)?, m.dtype()),
            Qwen3TextModel::MoE(m) => (m.embed_forward(input_ids)?, m.dtype()),
            Qwen3TextModel::Dense35(m) => (m.embed_forward(input_ids)?, m.dtype()),
            Qwen3TextModel::MoE35(m) => (m.embed_forward(input_ids)?, m.dtype()),
            Qwen3TextModel::Dense35GGUF(m) => (m.embed_forward(input_ids)?, m.dtype()),
            Qwen3TextModel::MoE35GGUF(m) => (m.embed_forward(input_ids)?, m.dtype()),
        };
        let device = input_embeds.device().clone();
        let mut visual_pos_masks: Option<Tensor> = None;
        let mut deepstack_visual_embeds: Option<Vec<Tensor>> = None;

        if let Some(images) = images {
            let mut pixel_values = images.to_tensor_f32(&device)?.to_dtype(dtype)?;
            let mut patches = Vec::new();
            for (h, w) in &images.patches {
                patches.extend(vec![1, *h as u32, *w as u32]);
            }
            let mut image_grid_thw = Tensor::from_vec(patches, (images.patches.len(), 3), &device)?;
            let num_images = pixel_values.dim(0)?;
            if images.image_idx > 0 && (images.image_idx as usize) < num_images {
                pixel_values = pixel_values.narrow(
                    0,
                    images.image_idx as usize,
                    num_images - images.image_idx as usize,
                )?;
                image_grid_thw = image_grid_thw.narrow(
                    0,
                    images.image_idx as usize,
                    num_images - images.image_idx as usize,
                )?;
            }

            if pixel_values.rank() == 3 {
                let dims = pixel_values.dims();
                pixel_values = pixel_values.reshape((dims[0] * dims[1], dims[2]))?;
            }

            let (image_embeds, deepstack_image_embeds) =
                self.vision_model.forward(&pixel_values, &image_grid_thw)?;
            let image_embeds = image_embeds
                .to_device(&device)?
                .to_dtype(input_embeds.dtype())?;
            let deepstack_image_embeds = deepstack_image_embeds
                .into_iter()
                .map(|t| t.to_device(&device)?.to_dtype(input_embeds.dtype()))
                .collect::<Result<Vec<_>>>()?;

            let image_mask = input_ids.eq(self.image_token_id)?;
            visual_pos_masks = Some(image_mask.to_dtype(DType::U8)?);
            let image_mask = image_mask
                .unsqueeze(D::Minus1)?
                .broadcast_as(input_embeds.shape().clone())?
                .to_dtype(DType::U32)?;

            use attention_rs::ops::NonZeroOp;
            let indices = image_mask.flatten_all()?.nonzero()?.squeeze(1)?;
            if indices.dim(0)? > 0 {
                let hidden = input_embeds.dim(D::Minus1)?;
                let indices_len = indices.dim(0)?;
                let tokens_in_chunk = indices_len / hidden;
                let total_tokens = image_embeds.dim(0)?;
                let start = images.image_token_offset.min(total_tokens);
                let end = start + tokens_in_chunk;
                if end > total_tokens {
                    candle_core::bail!(
                        "image token slice out of range: start {}, len {}, total {}",
                        start,
                        tokens_in_chunk,
                        total_tokens
                    );
                }

                let image_embeds = if start > 0 || end < total_tokens {
                    image_embeds.narrow(0, start, tokens_in_chunk)?
                } else {
                    image_embeds
                };
                let deepstack_image_embeds = deepstack_image_embeds
                    .into_iter()
                    .map(|t| {
                        if start > 0 || end < total_tokens {
                            t.narrow(0, start, tokens_in_chunk)
                        } else {
                            Ok(t)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;

                let mut x_flat = input_embeds.flatten_all()?;
                let image_flat = image_embeds.flatten_all()?;
                x_flat = x_flat.scatter_add(
                    &indices,
                    &(image_flat - x_flat.gather(&indices, 0)?)?,
                    0,
                )?;
                input_embeds = x_flat.reshape(input_embeds.shape())?;
                deepstack_visual_embeds = Some(deepstack_image_embeds);
            }
        }

        match &self.text_model {
            Qwen3TextModel::Dense(m) => m.forward_with_deepstack(
                &input_embeds,
                positions,
                kv_caches,
                input_metadata,
                true,
                &visual_pos_masks,
                &deepstack_visual_embeds,
            ),
            Qwen3TextModel::MoE(m) => m.forward_with_deepstack(
                &input_embeds,
                positions,
                kv_caches,
                input_metadata,
                true,
                &visual_pos_masks,
                &deepstack_visual_embeds,
            ),
            Qwen3TextModel::Dense35(m) => m.forward_with_deepstack(
                &input_embeds,
                positions,
                kv_caches,
                input_metadata,
                true,
                &visual_pos_masks,
                &deepstack_visual_embeds,
            ),
            Qwen3TextModel::MoE35(m) => m.forward_with_deepstack(
                &input_embeds,
                positions,
                kv_caches,
                input_metadata,
                true,
                &visual_pos_masks,
                &deepstack_visual_embeds,
            ),
            Qwen3TextModel::Dense35GGUF(m) => m.forward_with_deepstack(
                &input_embeds,
                positions,
                kv_caches,
                input_metadata,
                true,
                &visual_pos_masks,
                &deepstack_visual_embeds,
            ),
            Qwen3TextModel::MoE35GGUF(m) => m.forward_with_deepstack(
                &input_embeds,
                positions,
                kv_caches,
                input_metadata,
                true,
                &visual_pos_masks,
                &deepstack_visual_embeds,
            ),
        }
    }

    pub fn uses_hybrid_mamba_text_model(&self) -> bool {
        matches!(
            self.text_model,
            Qwen3TextModel::Dense35(_)
                | Qwen3TextModel::MoE35(_)
                | Qwen3TextModel::Dense35GGUF(_)
                | Qwen3TextModel::MoE35GGUF(_)
        )
    }

    pub fn release_sequence_state(&self, sequence_id: usize) {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.release_sequence_state(sequence_id),
            Qwen3TextModel::MoE35(m) => m.release_sequence_state(sequence_id),
            Qwen3TextModel::Dense35GGUF(m) => m.release_sequence_state(sequence_id),
            Qwen3TextModel::MoE35GGUF(m) => m.release_sequence_state(sequence_id),
            _ => {}
        }
    }

    pub fn ensure_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.ensure_mamba_slots_for_sequences(sequence_ids),
            Qwen3TextModel::MoE35(m) => m.ensure_mamba_slots_for_sequences(sequence_ids),
            Qwen3TextModel::Dense35GGUF(m) => m.ensure_mamba_slots_for_sequences(sequence_ids),
            Qwen3TextModel::MoE35GGUF(m) => m.ensure_mamba_slots_for_sequences(sequence_ids),
            _ => Ok(vec![]),
        }
    }

    pub fn get_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.get_mamba_slots_for_sequences(sequence_ids),
            Qwen3TextModel::MoE35(m) => m.get_mamba_slots_for_sequences(sequence_ids),
            Qwen3TextModel::Dense35GGUF(m) => m.get_mamba_slots_for_sequences(sequence_ids),
            Qwen3TextModel::MoE35GGUF(m) => m.get_mamba_slots_for_sequences(sequence_ids),
            _ => Ok(vec![]),
        }
    }

    pub fn has_mamba_slot_for_sequence(&self, sequence_id: usize) -> bool {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.has_mamba_slot_for_sequence(sequence_id),
            Qwen3TextModel::MoE35(m) => m.has_mamba_slot_for_sequence(sequence_id),
            Qwen3TextModel::Dense35GGUF(m) => m.has_mamba_slot_for_sequence(sequence_id),
            Qwen3TextModel::MoE35GGUF(m) => m.has_mamba_slot_for_sequence(sequence_id),
            _ => false,
        }
    }

    pub fn lock_mamba_cache_for_graph(&self) -> Option<RwLockWriteGuard<'_, MambaCache>> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => Some(m.lock_mamba_cache_for_graph()),
            Qwen3TextModel::MoE35(m) => Some(m.lock_mamba_cache_for_graph()),
            Qwen3TextModel::Dense35GGUF(m) => Some(m.lock_mamba_cache_for_graph()),
            Qwen3TextModel::MoE35GGUF(m) => Some(m.lock_mamba_cache_for_graph()),
            _ => None,
        }
    }

    pub fn preallocate_mamba_cache(&self, max_num_seqs: usize) -> Result<()> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.preallocate_mamba_cache(max_num_seqs),
            Qwen3TextModel::MoE35(m) => m.preallocate_mamba_cache(max_num_seqs),
            Qwen3TextModel::Dense35GGUF(m) => m.preallocate_mamba_cache(max_num_seqs),
            Qwen3TextModel::MoE35GGUF(m) => m.preallocate_mamba_cache(max_num_seqs),
            _ => Ok(()),
        }
    }

    pub fn preallocate_mtp_hidden_buffer(&self, max_batch_size: usize) -> Result<()> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.preallocate_mtp_hidden_buffer(max_batch_size),
            Qwen3TextModel::MoE35(m) => m.preallocate_mtp_hidden_buffer(max_batch_size),
            Qwen3TextModel::Dense35GGUF(m) => m.preallocate_mtp_hidden_buffer(max_batch_size),
            Qwen3TextModel::MoE35GGUF(m) => m.preallocate_mtp_hidden_buffer(max_batch_size),
            _ => Ok(()),
        }
    }

    pub fn take_last_hidden_for_mtp(&self) -> Option<Tensor> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.take_last_hidden_for_mtp(),
            Qwen3TextModel::MoE35(m) => m.take_last_hidden_for_mtp(),
            Qwen3TextModel::Dense35GGUF(m) => m.take_last_hidden_for_mtp(),
            Qwen3TextModel::MoE35GGUF(m) => m.take_last_hidden_for_mtp(),
            _ => None,
        }
    }

    pub fn forward_with_hidden(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<(Tensor, Tensor)> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => {
                m.forward_with_hidden(input_ids, positions, kv_caches, input_metadata)
            }
            Qwen3TextModel::MoE35(m) => {
                m.forward_with_hidden(input_ids, positions, kv_caches, input_metadata)
            }
            _ => candle_core::bail!("Qwen3VL MTP requires Qwen3.5 text backbone"),
        }
    }

    pub fn embed_forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        match &self.text_model {
            Qwen3TextModel::Dense35(model) => model.embed_forward(input_ids),
            Qwen3TextModel::MoE35(model) => model.embed_forward(input_ids),
            _ => candle_core::bail!("Qwen3VL DFlash2 requires a Qwen3.5 text backbone"),
        }
    }

    pub fn forward_collecting_layers(
        &self,
        input_ids: &Tensor,
        positions: &Tensor,
        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        target_layer_ids: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>)> {
        match &self.text_model {
            Qwen3TextModel::Dense35(model) => model.forward_collecting_layers(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                target_layer_ids,
            ),
            Qwen3TextModel::MoE35(model) => model.forward_collecting_layers(
                input_ids,
                positions,
                kv_caches,
                input_metadata,
                target_layer_ids,
            ),
            _ => candle_core::bail!("DFlash2 layer collection requires a Qwen3.5 text backbone"),
        }
    }

    pub fn preallocate_dflash_verify_buffers(
        &self,
        target_layer_ids: &[usize],
        max_verify_len: usize,
    ) -> Result<()> {
        match &self.text_model {
            Qwen3TextModel::Dense35(model) => {
                model.preallocate_dflash_verify_buffers(target_layer_ids, max_verify_len)
            }
            Qwen3TextModel::MoE35(model) => {
                model.preallocate_dflash_verify_buffers(target_layer_ids, max_verify_len)
            }
            _ => Ok(()),
        }
    }

    pub fn take_dflash_verify_hiddens(&self, num_tokens: usize) -> Option<Vec<Tensor>> {
        match &self.text_model {
            Qwen3TextModel::Dense35(model) => model.take_dflash_verify_hiddens(num_tokens),
            Qwen3TextModel::MoE35(model) => model.take_dflash_verify_hiddens(num_tokens),
            _ => None,
        }
    }

    pub fn embed_weight(&self) -> Result<Tensor> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => Ok(m.embed_weight().clone()),
            Qwen3TextModel::MoE35(m) => Ok(m.embed_weight().clone()),
            Qwen3TextModel::Dense35GGUF(m) => Ok(m.embed_weight().clone()),
            Qwen3TextModel::MoE35GGUF(m) => Ok(m.embed_weight().clone()),
            _ => candle_core::bail!("Qwen3VL MTP requires Qwen3.5 text embeddings"),
        }
    }

    pub fn forward_lm_head(&self, hidden: &Tensor) -> Result<Tensor> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.forward_lm_head(hidden),
            Qwen3TextModel::MoE35(m) => m.forward_lm_head(hidden),
            Qwen3TextModel::Dense35GGUF(m) => m.forward_lm_head(hidden),
            Qwen3TextModel::MoE35GGUF(m) => m.forward_lm_head(hidden),
            _ => candle_core::bail!("Qwen3VL MTP requires Qwen3.5 lm_head"),
        }
    }

    pub fn mtp_rollback_mamba(&self, seq_id: usize, keep_tokens: usize) -> Result<bool> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.mtp_rollback_mamba(seq_id, keep_tokens),
            Qwen3TextModel::MoE35(m) => m.mtp_rollback_mamba(seq_id, keep_tokens),
            Qwen3TextModel::Dense35GGUF(m) => m.mtp_rollback_mamba(seq_id, keep_tokens),
            Qwen3TextModel::MoE35GGUF(m) => m.mtp_rollback_mamba(seq_id, keep_tokens),
            _ => Ok(false),
        }
    }

    pub fn set_mamba_prefix_cache_capacity(&self, capacity: usize) {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.set_mamba_prefix_cache_capacity(capacity),
            Qwen3TextModel::MoE35(m) => m.set_mamba_prefix_cache_capacity(capacity),
            Qwen3TextModel::Dense35GGUF(m) => m.set_mamba_prefix_cache_capacity(capacity),
            Qwen3TextModel::MoE35GGUF(m) => m.set_mamba_prefix_cache_capacity(capacity),
            _ => {}
        }
    }

    pub fn capture_mamba_prefix_state(
        &self,
        seq_id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.capture_mamba_prefix_state(seq_id, hash, preserve),
            Qwen3TextModel::MoE35(m) => m.capture_mamba_prefix_state(seq_id, hash, preserve),
            Qwen3TextModel::Dense35GGUF(m) => m.capture_mamba_prefix_state(seq_id, hash, preserve),
            Qwen3TextModel::MoE35GGUF(m) => m.capture_mamba_prefix_state(seq_id, hash, preserve),
            _ => Ok(true),
        }
    }

    pub fn has_mamba_prefix_state(&self, hash: u64) -> bool {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.has_mamba_prefix_state(hash),
            Qwen3TextModel::MoE35(m) => m.has_mamba_prefix_state(hash),
            Qwen3TextModel::Dense35GGUF(m) => m.has_mamba_prefix_state(hash),
            Qwen3TextModel::MoE35GGUF(m) => m.has_mamba_prefix_state(hash),
            _ => true,
        }
    }

    pub fn restore_mamba_prefix_state(&self, seq_id: usize, hash: u64) -> Result<bool> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.restore_mamba_prefix_state(seq_id, hash),
            Qwen3TextModel::MoE35(m) => m.restore_mamba_prefix_state(seq_id, hash),
            Qwen3TextModel::Dense35GGUF(m) => m.restore_mamba_prefix_state(seq_id, hash),
            Qwen3TextModel::MoE35GGUF(m) => m.restore_mamba_prefix_state(seq_id, hash),
            _ => Ok(true),
        }
    }

    pub fn reset_mamba_cache(&self) -> Result<()> {
        match &self.text_model {
            Qwen3TextModel::Dense35(m) => m.reset_mamba_cache(),
            Qwen3TextModel::MoE35(m) => m.reset_mamba_cache(),
            Qwen3TextModel::Dense35GGUF(m) => m.reset_mamba_cache(),
            Qwen3TextModel::MoE35GGUF(m) => m.reset_mamba_cache(),
            _ => Ok(()),
        }
    }

    pub fn get_config(&self) -> &Config {
        &self.cfg
    }

    /// Load a multimodal Qwen3.5 model from GGUF: text backbone (already loaded)
    /// plus vision tower from the auxiliary mmproj GGUF file.
    /// Returns `(model, updated_config)` where the config has architecture and
    /// extra_config_json set for multimodal image processing.
    pub fn from_gguf(
        text_model: Qwen3TextModel,
        cfg: &Config,
        aux_gguf_path: &std::path::Path,
        tokenizer: &tokenizers::Tokenizer,
        dtype: DType,
        device: &Device,
    ) -> Result<(Self, Config)> {
        let mut aux_file = std::fs::File::open(aux_gguf_path).map_err(candle_core::Error::wrap)?;
        let aux_ct = gguf_file::Content::read(&mut aux_file)
            .map_err(|e| e.with_path(aux_gguf_path))
            .map_err(candle_core::Error::wrap)?;

        let vision_cfg = build_vision_config_from_gguf(&aux_ct)?;
        let image_token_id = tokenizer_token_id(tokenizer, "<|image_pad|>")?;

        tracing::info!(
            "Loading GGUF vision tower: depth={}, hidden_size={}, heads={}, patch_size={}, deepstack={}",
            vision_cfg.depth,
            vision_cfg.hidden_size,
            vision_cfg.num_heads,
            vision_cfg.patch_size,
            vision_cfg.deepstack_visual_indexes.len(),
        );

        let tensors = load_gguf_vision_tensors(&aux_ct, &mut aux_file, device)?;
        let vb = gguf_vision_tensors_to_vb(tensors, dtype, device)?;

        let vision_model = Qwen3VLVisionModel::new(&vision_cfg, &vb.pp("v"), dtype, device)?;

        let mut updated_cfg = cfg.clone();
        let vl_arch = determine_vl_architecture(&text_model);
        updated_cfg.architectures = Some(vec![vl_arch.to_string()]);
        updated_cfg.extra_config_json = Some(build_multimodal_extra_config(
            cfg,
            &vision_cfg,
            image_token_id,
        )?);

        Ok((
            Self {
                text_model,
                vision_model,
                image_token_id,
                cfg: updated_cfg.clone(),
            },
            updated_cfg,
        ))
    }
}

fn determine_vl_architecture(text_model: &Qwen3TextModel) -> &'static str {
    match text_model {
        Qwen3TextModel::Dense35GGUF(_) => "Qwen3_5ForConditionalGeneration",
        Qwen3TextModel::MoE35GGUF(_) => "Qwen3_5MoeForConditionalGeneration",
        _ => "Qwen3VLForConditionalGeneration",
    }
}

use crate::openai::distributed::{Comm, ReplicatedLinear};
use crate::openai::models::layers::attention::Attention;
use crate::openai::models::layers::others::{rms_norm, NormX};
use crate::openai::models::layers::rotary_emb::ScalingRotaryEmbedding;
use crate::openai::models::layers::VarBuilderX;
use crate::openai::models::qwen4::Qwen4Config;
use crate::openai::models::Config;
use attention_rs::InputMetadata;
use candle_core::{DType, Result, Tensor};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

/// Qwen4 QSA indexer plus exact selected-token attention on the shared paged
/// K/V cache. Compressed index keys use the same page IDs as K/V, so complete
/// prefix pages remain reusable across requests.
pub struct Qwen4QSAAttention {
    attention: Attention,
    index_qk_proj: ReplicatedLinear,
    q_norm: NormX,
    k_norm: NormX,
    indexer_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    compress_ratio: usize,
    indexer_eps: f32,
    compressed_cache: Mutex<Option<Tensor>>,
    pending_accum: Mutex<Option<Tensor>>,
}

impl Qwen4QSAAttention {
    pub fn new(
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        vb: VarBuilderX,
        comm: Rc<Comm>,
        config: &Config,
        qwen4: &Qwen4Config,
        dtype: DType,
    ) -> Result<Self> {
        if qwen4.indexer_compress_ratio == 0 {
            candle_core::bail!("Qwen4 QSA indexer_compress_ratio must be nonzero");
        }
        if qwen4.indexer_n_heads == 0 || qwen4.indexer_kv_heads == 0 || qwen4.indexer_head_dim == 0
        {
            candle_core::bail!("Qwen4 QSA indexer dimensions must be nonzero");
        }

        let attention = Attention::new(
            rotary_emb,
            config,
            vb.clone(),
            comm.clone(),
            config.sliding_window,
        )?;

        let indexer_width = (qwen4.indexer_n_heads + qwen4.indexer_kv_heads)
            .checked_mul(qwen4.indexer_head_dim)
            .ok_or_else(|| candle_core::Error::Msg("Qwen4 QSA indexer width overflow".into()))?;
        let index_qk_proj = ReplicatedLinear::load_no_bias(
            config.hidden_size,
            indexer_width,
            vb.pp("indexer.index_qk_proj"),
            &config.isq_quant,
            &config.quantization_config,
        )?;
        let indexer_eps = config.rms_norm_eps as f32;
        let q_norm = rms_norm(
            qwen4.indexer_head_dim,
            indexer_eps as f64,
            vb.pp("indexer.q_layernorm"),
            dtype,
            true,
        )?;
        let k_norm = rms_norm(
            qwen4.indexer_head_dim,
            indexer_eps as f64,
            vb.pp("indexer.k_layernorm"),
            dtype,
            true,
        )?;

        Ok(Self::from_parts(
            attention,
            index_qk_proj,
            q_norm,
            k_norm,
            qwen4,
            indexer_eps,
        ))
    }

    pub(crate) fn from_gguf(
        vb: &super::super::quantized_var_builder::VarBuilder,
        rotary_emb: Arc<ScalingRotaryEmbedding>,
        config: &Config,
        comm: Rc<Comm>,
        qwen4: &Qwen4Config,
        dtype: DType,
    ) -> Result<Self> {
        let attention = Attention::from_qwen4_gguf(vb, rotary_emb, config, comm, dtype)?;
        let dim = qwen4.indexer_head_dim;
        let proj = |name, heads: usize| {
            vb.get((heads * dim, config.hidden_size), name)?
                .dequantize(vb.device())?
                .to_dtype(dtype)
        };
        let q = proj("indexer.q_proj.weight", qwen4.indexer_n_heads)?;
        let k = proj("indexer.k_proj.weight", qwen4.indexer_kv_heads)?;
        let index_qk_proj = ReplicatedLinear::from_weight_bias(Tensor::cat(&[q, k], 0)?, None)?;
        let eps = config.rms_norm_eps;
        let norm = |name| {
            let w = vb
                .get(dim, name)?
                .dequantize(vb.device())?
                .to_dtype(dtype)?;
            Ok::<_, candle_core::Error>(NormX::Rms(
                candle_nn::RmsNorm::new(w.clone(), eps),
                dtype,
                Some(w),
                eps as f32,
            ))
        };
        Ok(Self::from_parts(
            attention,
            index_qk_proj,
            norm("indexer.q_norm.weight")?,
            norm("indexer.k_norm.weight")?,
            qwen4,
            eps as f32,
        ))
    }

    fn from_parts(
        attention: Attention,
        index_qk_proj: ReplicatedLinear,
        q_norm: NormX,
        k_norm: NormX,
        qwen4: &Qwen4Config,
        indexer_eps: f32,
    ) -> Self {
        Self {
            attention,
            index_qk_proj,
            q_norm,
            k_norm,
            indexer_heads: qwen4.indexer_n_heads,
            indexer_kv_heads: qwen4.indexer_kv_heads,
            indexer_head_dim: qwen4.indexer_head_dim,
            indexer_budget: qwen4.indexer_budget,
            compress_ratio: qwen4.indexer_compress_ratio,
            indexer_eps,
            compressed_cache: Mutex::new(None),
            pending_accum: Mutex::new(None),
        }
    }

    fn side_cache(&self, key_cache: &Tensor, indexer_dtype: DType) -> Result<Tensor> {
        if key_cache.dims().len() != 4 {
            candle_core::bail!(
                "Qwen4 QSA requires flash KV cache rank 4, got {:?}",
                key_cache.shape()
            );
        }
        let num_blocks = key_cache.dim(0)?;
        let page_size = key_cache.dim(1)?;
        if page_size % self.compress_ratio != 0 {
            candle_core::bail!(
                "Qwen4 QSA compression ratio {} must divide KV page size {}",
                self.compress_ratio,
                page_size
            );
        }
        let mut cache = self.compressed_cache.lock().map_err(|_| {
            candle_core::Error::Msg("Qwen4 QSA compressed-cache lock was poisoned".into())
        })?;
        if cache.is_none() {
            *cache = Some(Tensor::zeros(
                (
                    num_blocks,
                    page_size / self.compress_ratio,
                    self.indexer_head_dim,
                ),
                indexer_dtype,
                key_cache.device(),
            )?);
        }
        let side = cache.as_ref().unwrap();
        if side.dim(0)? != num_blocks
            || side.dim(1)? != page_size / self.compress_ratio
            || side.dtype() != indexer_dtype
        {
            candle_core::bail!("Qwen4 QSA compressed cache no longer matches KV cache pages");
        }
        Ok(side.clone())
    }

    fn pending_accumulator(&self, key_cache: &Tensor) -> Result<Tensor> {
        let max_slots = key_cache.dim(0)?;
        let mut accum = self.pending_accum.lock().map_err(|_| {
            candle_core::Error::Msg("Qwen4 QSA pending-accumulator lock was poisoned".into())
        })?;
        if accum.is_none() {
            *accum = Some(Tensor::zeros(
                (max_slots, self.indexer_head_dim),
                DType::F32,
                key_cache.device(),
            )?);
        }
        let accum = accum.as_ref().unwrap();
        if accum.dim(0)? != max_slots || accum.dim(1)? != self.indexer_head_dim {
            candle_core::bail!("Qwen4 QSA pending accumulator no longer matches KV cache pages");
        }
        Ok(accum.clone())
    }

    fn prepare_decode_groups(
        &self,
        xs: &Tensor,
        positions: &Tensor,
        input_metadata: &InputMetadata,
        seq_slots: &Tensor,
        rotary_emb: &Arc<ScalingRotaryEmbedding>,
        key_cache: &Tensor,
    ) -> Result<Tensor> {
        let (token_count, _) = xs.dims2()?;
        if positions.dim(0)? != token_count || seq_slots.dim(0)? != token_count {
            candle_core::bail!("Qwen4 QSA decode input rows do not match metadata");
        }
        let block_tables = input_metadata.block_tables.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("Qwen4 QSA decode requires device page tables".into())
        })?;
        let width = (self.indexer_heads + self.indexer_kv_heads) * self.indexer_head_dim;
        let qk = self.index_qk_proj.forward(xs)?;
        if qk.dim(1)? != width {
            candle_core::bail!("Qwen4 QSA index projection has unexpected width");
        }
        let q_width = self.indexer_heads * self.indexer_head_dim;
        let q_raw = qk.narrow(1, 0, q_width)?;
        let raw_keys = qk.narrow(1, q_width, self.indexer_kv_heads * self.indexer_head_dim)?;
        let q_normed = self
            .q_norm
            .forward(&q_raw.reshape((token_count * self.indexer_heads, self.indexer_head_dim))?)?
            .reshape((token_count, self.indexer_heads, self.indexer_head_dim))?;
        let q_dummy = Tensor::zeros(
            (token_count, 1, self.indexer_head_dim),
            q_normed.dtype(),
            xs.device(),
        )?;
        let (q_normed, _) = rotary_emb.apply_rotary_emb(&q_normed, &q_dummy, positions)?;

        let raw_keys = raw_keys
            .reshape((token_count, self.indexer_kv_heads, self.indexer_head_dim))?
            .mean(1)?;
        let side_cache = self.side_cache(key_cache, raw_keys.dtype())?;
        let pending_accum = self.pending_accumulator(key_cache)?;
        let (pooled, group_positions) = attention_rs::qwen4::qsa_update_decode_pending(
            &raw_keys,
            positions,
            seq_slots,
            &pending_accum,
            self.compress_ratio,
        )?;
        let normalized = self.k_norm.forward(&pooled)?;
        let k = normalized.reshape((token_count, 1, self.indexer_head_dim))?;
        let k_dummy = Tensor::zeros(
            (token_count, 1, self.indexer_head_dim),
            normalized.dtype(),
            normalized.device(),
        )?;
        let (_, k_rotated) = rotary_emb.apply_rotary_emb(&k_dummy, &k, &group_positions)?;
        let compressed = k_rotated.reshape((token_count, self.indexer_head_dim))?;
        attention_rs::qwen4::qsa_store_groups_paged(
            &compressed,
            &side_cache,
            positions,
            block_tables,
            self.compress_ratio,
        )?;

        let requested_topk = self.indexer_budget / self.compress_ratio;
        let mut selected_by_sequence = Vec::with_capacity(token_count);
        for row in 0..token_count {
            selected_by_sequence.push(attention_rs::qwen4::qsa_select_decode_paged(
                &q_normed.narrow(0, row, 1)?,
                &side_cache,
                block_tables,
                &positions.narrow(0, row, 1)?,
                row,
                self.compress_ratio,
                requested_topk,
            )?);
        }
        // The selector returns the same fixed budget width for every row, so
        // this also has a stable shape for captured decode graphs.
        if selected_by_sequence.len() == 1 {
            Ok(selected_by_sequence.pop().unwrap())
        } else {
            Tensor::cat(&selected_by_sequence.iter().collect::<Vec<_>>(), 0)
        }
    }

    fn select_sequence_groups(
        &self,
        q: &Tensor,
        positions: &Tensor,
        visible_end: usize,
        seq_index: usize,
        block_size: usize,
        block_tables_host: &[Vec<u32>],
        cache: &Tensor,
    ) -> Result<Tensor> {
        let (seq_len, n_heads, head_dim) = q.dims3()?;
        if seq_len != positions.dim(0)? || n_heads != self.indexer_heads {
            candle_core::bail!("Qwen4 QSA selector query shape mismatch");
        }
        let seqs = block_tables_host.get(seq_index).ok_or_else(|| {
            candle_core::Error::Msg(format!(
                "Qwen4 QSA missing block table for sequence index {seq_index}"
            ))
        })?;
        let page_groups = block_size / self.compress_ratio;
        let topk_limit = self.indexer_budget / self.compress_ratio;
        let topk = topk_limit.min(visible_end);
        if topk == 0 {
            return Tensor::zeros((seq_len, 1), DType::U32, cache.device());
        }
        // If the full visible prefix fits in the selection budget, QSA is
        // dense over that prefix. Emit its group IDs directly instead of
        // gathering compressed keys, scoring them, masking, and running
        // top-k. The sparse-attention kernel already filters future groups
        // separately for each prefill row.
        if topk == visible_end {
            return Tensor::arange(0u32, visible_end as u32, cache.device())?
                .reshape((1, visible_end))?
                .broadcast_as((seq_len, visible_end));
        }

        let mut sources = Vec::with_capacity(visible_end);
        for group in 0..visible_end {
            let token_position = group * self.compress_ratio;
            let page_index = token_position / block_size;
            let page = *seqs.get(page_index).ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "Qwen4 QSA block table has no page {page_index} for visible group {group}"
                ))
            })? as usize;
            let within_page = (token_position % block_size) / self.compress_ratio;
            sources.push((page * page_groups + within_page) as u32);
        }
        let group_keys = if visible_end == 0 {
            Tensor::zeros((1, head_dim), cache.dtype(), cache.device())?
        } else {
            let sources = Tensor::from_vec(sources, (visible_end,), cache.device())?;
            attention_rs::qwen4::qsa_gather_groups(cache, &sources, head_dim)?
        };
        let group_count = group_keys.dim(0)?;
        let q = q
            .to_dtype(DType::F32)?
            .reshape((seq_len * n_heads, head_dim))?;
        let group_keys = group_keys.to_dtype(DType::F32)?;
        let mut scores = q
            .matmul(&group_keys.transpose(0, 1)?)?
            .relu()?
            .reshape((seq_len, n_heads, group_count))?
            .sum(1)?;
        scores = (scores / (head_dim as f64).sqrt())?;

        attention_rs::qwen4::qsa_mask_scores_positions(&scores, positions, self.compress_ratio)?;
        let topk = topk.min(group_count);
        attention_rs::qwen4::qsa_select_topk(&scores, topk)
    }

    fn prepare_selected_groups(
        &self,
        xs: &Tensor,
        positions: &Tensor,
        input_metadata: &InputMetadata,
        seq_slots: &Tensor,
        rotary_emb: &Arc<ScalingRotaryEmbedding>,
        key_cache: &Tensor,
    ) -> Result<Tensor> {
        if !input_metadata.is_prefill {
            return self.prepare_decode_groups(
                xs,
                positions,
                input_metadata,
                seq_slots,
                rotary_emb,
                key_cache,
            );
        }
        let (token_count, _) = xs.dims2()?;
        let device = xs.device();
        if positions.dim(0)? != token_count || positions.dtype() != DType::I64 {
            candle_core::bail!("Qwen4 QSA prefill positions do not match query rows");
        }
        let sequence_ids = input_metadata
            .sequence_ids
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Qwen4 QSA requires sequence IDs".into()))?;
        if seq_slots.dtype() != DType::I64 || seq_slots.dim(0)? != sequence_ids.len() {
            candle_core::bail!("Qwen4 QSA prefill slots do not match request count");
        }
        let cu_seqlens_q = input_metadata.cu_seqlens_q.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("Qwen4 QSA prefill requires device query offsets".into())
        })?;
        let block_tables_host = input_metadata
            .block_tables_host
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Qwen4 QSA requires host page tables".into()))?;
        let q_lens = input_metadata.seqlens.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("Qwen4 QSA prefill requires query lengths".into())
        })?;
        let query_lens = if q_lens.last().copied() == Some(token_count as u32) {
            let mut previous_end = 0usize;
            let mut lengths = Vec::with_capacity(q_lens.len());
            for &end in q_lens {
                let end = end as usize;
                if end < previous_end {
                    candle_core::bail!("Qwen4 QSA query offsets are not monotonic");
                }
                lengths.push(end - previous_end);
                previous_end = end;
            }
            lengths
        } else {
            q_lens.iter().map(|&len| len as usize).collect()
        };
        let query_token_count = query_lens.iter().sum::<usize>();
        if query_lens.len() != sequence_ids.len()
            || seq_slots.dim(0)? != sequence_ids.len()
            || block_tables_host.len() != sequence_ids.len()
            || query_token_count != token_count
        {
            candle_core::bail!(
                "Qwen4 QSA sequence metadata does not match input token rows: sequences={}, query_lens={:?} (sum={query_token_count}), slots={}, page_tables={}, token_rows={token_count}",
                sequence_ids.len(),
                query_lens,
                seq_slots.dim(0)?,
                block_tables_host.len(),
            );
        }

        let width = (self.indexer_heads + self.indexer_kv_heads) * self.indexer_head_dim;
        let qk = self.index_qk_proj.forward(xs)?;
        if qk.dim(1)? != width {
            candle_core::bail!("Qwen4 QSA index projection has unexpected width");
        }
        let q_width = self.indexer_heads * self.indexer_head_dim;
        let q_raw = qk.narrow(1, 0, q_width)?;
        let raw_keys = qk.narrow(1, q_width, self.indexer_kv_heads * self.indexer_head_dim)?;
        let q_normed = self
            .q_norm
            .forward(&q_raw.reshape((token_count * self.indexer_heads, self.indexer_head_dim))?)?
            .reshape((token_count, self.indexer_heads, self.indexer_head_dim))?;
        let q_dummy = Tensor::zeros(
            (token_count, 1, self.indexer_head_dim),
            q_normed.dtype(),
            device,
        )?;
        let (q_normed, _) = rotary_emb.apply_rotary_emb(&q_normed, &q_dummy, positions)?;
        let raw_keys = raw_keys
            .reshape((token_count, self.indexer_kv_heads, self.indexer_head_dim))?
            .mean(1)?;

        let side_cache = self.side_cache(key_cache, raw_keys.dtype())?;
        let page_size = key_cache.dim(1)?;
        let block_size = page_size;
        let pending_accum = self.pending_accumulator(key_cache)?;
        let (pooled, group_positions) = attention_rs::qwen4::qsa_update_prefill_pending(
            &raw_keys,
            positions,
            cu_seqlens_q,
            seq_slots,
            &pending_accum,
            self.compress_ratio,
        )?;
        let normalized = self.k_norm.forward(&pooled)?;
        let k = normalized.reshape((token_count, 1, self.indexer_head_dim))?;
        let k_dummy = Tensor::zeros(
            (token_count, 1, self.indexer_head_dim),
            normalized.dtype(),
            normalized.device(),
        )?;
        let (_, k_rotated) = rotary_emb.apply_rotary_emb(&k_dummy, &k, &group_positions)?;
        let compressed = k_rotated.reshape((token_count, self.indexer_head_dim))?;
        let block_tables = input_metadata.block_tables.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("Qwen4 QSA requires device page tables".into())
        })?;
        attention_rs::qwen4::qsa_store_groups_prefill_paged(
            &compressed,
            &side_cache,
            positions,
            cu_seqlens_q,
            block_tables,
            self.compress_ratio,
        )?;

        let context_lens = input_metadata.context_lens_host.as_ref().ok_or_else(|| {
            candle_core::Error::Msg("Qwen4 QSA prefill requires context lengths".into())
        })?;
        let mut selected_by_sequence = Vec::with_capacity(sequence_ids.len());
        let mut offset = 0usize;
        for (seq_index, &query_len) in query_lens.iter().enumerate() {
            if query_len == 0 {
                candle_core::bail!("Qwen4 QSA received a zero-length query sequence");
            }
            let end = offset + query_len;
            let q_seq = q_normed.narrow(0, offset, query_len)?;
            let query_positions = positions.narrow(0, offset, query_len)?;
            let visible_end = context_lens[seq_index] as usize / self.compress_ratio;
            selected_by_sequence.push(self.select_sequence_groups(
                &q_seq,
                &query_positions,
                visible_end,
                seq_index,
                block_size,
                block_tables_host,
                &side_cache,
            )?);
            offset = end;
        }
        // The sparse-attention kernel takes one top-k width for the whole
        // batch. A short-context request can select every visible group while
        // another request selects the configured budget, so their tensors can
        // have different widths. Pad the short rows to a common width. The
        // kernel limits each row to min(topk, visible_groups), and the short
        // request's first `visible_groups` entries already contain all of its
        // selected IDs; padded values are therefore never read.
        let max_selected = selected_by_sequence
            .iter()
            .map(|selected| selected.dim(1))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(1);
        let selected_by_sequence = selected_by_sequence
            .into_iter()
            .map(|selected| {
                let width = selected.dim(1)?;
                if width == max_selected {
                    Ok(selected)
                } else {
                    let padding = Tensor::zeros(
                        (selected.dim(0)?, max_selected - width),
                        DType::U32,
                        device,
                    )?;
                    Tensor::cat(&[&selected, &padding], 1)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&selected_by_sequence.iter().collect::<Vec<_>>(), 0)
    }

    pub fn forward(
        &self,
        xs: &Tensor,
        rotary_emb: &Arc<ScalingRotaryEmbedding>,
        _attention_mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        input_metadata: &InputMetadata,
        seq_slots: &Tensor,
    ) -> Result<Tensor> {
        let (key_cache, value_cache) = cache.ok_or_else(|| {
            candle_core::Error::Msg("Qwen4 QSA requires paged K/V cache tensors".into())
        })?;
        let selected_groups = self.prepare_selected_groups(
            xs,
            positions,
            input_metadata,
            seq_slots,
            rotary_emb,
            key_cache,
        )?;
        self.attention.forward_qsa_sparse(
            xs,
            positions,
            Some((key_cache, value_cache)),
            input_metadata,
            &selected_groups,
            self.compress_ratio,
        )
    }

    pub fn indexer_eps(&self) -> f32 {
        self.indexer_eps
    }
}

use crate::openai::distributed::{Comm, ReplicatedLinear};
use crate::openai::models::layers::attention::Attention;
use crate::openai::models::layers::rotary_emb::ScalingRotaryEmbedding;
use crate::openai::models::layers::VarBuilderX;
use crate::openai::models::qwen4::Qwen4Config;
use crate::openai::models::Config;
use attention_rs::InputMetadata;
use candle_core::{DType, Result, Tensor};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

// Completed groups live in position-addressed pages. Only the running sum
// for the incomplete group must be rewound when verification rejects a suffix.
#[derive(Clone)]
struct QsaVerifyHistory {
    offset: usize,
    start_pos: usize,
    before: Tensor,
    keys: Tensor,
}

impl QsaVerifyHistory {
    fn retained_sum(&self, keep: usize, ratio: usize) -> Result<Tensor> {
        if keep > self.keys.dim(0)? {
            candle_core::bail!("Qwen4 QSA verify prefix out of bounds");
        }
        let remainder = (self.start_pos + keep) % ratio;
        let mut sum = if remainder > keep {
            self.before.clone()
        } else {
            self.before.zeros_like()?
        };
        // Match the indexer's FP32 accumulation order, including a partial
        // group carried across the boundary from the previous decode step.
        for row in keep.saturating_sub(remainder)..keep {
            sum = (sum + self.keys.narrow(0, row, 1)?)?;
        }
        Ok(sum)
    }
}

/// Qwen4 QSA indexer plus exact selected-token attention on the shared paged
/// K/V cache. Compressed index keys use the same page IDs as K/V, so complete
/// prefix pages remain reusable across requests.
pub struct Qwen4QSAAttention {
    attention: Attention,
    index_qk_proj: ReplicatedLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    indexer_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_budget: usize,
    compress_ratio: usize,
    indexer_eps: f32,
    compressed_cache: Mutex<Option<Tensor>>,
    pending_accum: Mutex<Option<Tensor>>,
    verify: Mutex<Vec<QsaVerifyHistory>>,
    graph_verify: Mutex<Option<QsaVerifyHistory>>,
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
        let norm = |name: &str| {
            vb.pp(name)
                .get(qwen4.indexer_head_dim, "weight")?
                .to_dtype(dtype)?
                + 1.0
        };
        let q_norm = norm("indexer.q_layernorm")?;
        let k_norm = norm("indexer.k_layernorm")?;

        Ok(Self::from_parts(
            attention,
            index_qk_proj,
            q_norm,
            k_norm,
            qwen4,
            indexer_eps,
        ))
    }

    pub(in crate::openai::models) fn from_parts(
        attention: Attention,
        index_qk_proj: ReplicatedLinear,
        q_norm: Tensor,
        k_norm: Tensor,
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
            verify: Mutex::new(Vec::new()),
            graph_verify: Mutex::new(None),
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

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn prepare_verify_graph(&self, start_pos: usize) -> Result<()> {
        let mut snapshot = self
            .graph_verify
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| candle_core::Error::Msg("Missing QSA graph history".into()))?;
        snapshot.start_pos = start_pos;
        let mut verify = self.verify.lock().unwrap();
        verify.clear();
        verify.push(snapshot);
        Ok(())
    }

    pub(crate) fn rollback_verify(&self, slot: usize, keep: usize, offset: usize) -> Result<()> {
        let verify = self
            .verify
            .lock()
            .map_err(|_| candle_core::Error::Msg("QSA verify lock poisoned".into()))?;
        let history = verify
            .iter()
            .find(|h| h.offset == offset)
            .ok_or_else(|| candle_core::Error::Msg("Missing Qwen4 QSA verify history".into()))?;
        let sum = history.retained_sum(keep, self.compress_ratio)?;
        let pending = self
            .pending_accum
            .lock()
            .map_err(|_| candle_core::Error::Msg("QSA accumulator lock poisoned".into()))?;
        let pending = pending
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Missing QSA accumulator".into()))?;
        pending
            .narrow(0, 0, 1)?
            .copy_(&sum, slot * self.indexer_head_dim)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_index_qk(
        &self,
        xs: &Tensor,
        positions: &Tensor,
        cu_seqlens_q: Option<&Tensor>,
        seq_slots: &Tensor,
        rotary_emb: &ScalingRotaryEmbedding,
        key_cache: &Tensor,
        verify: Option<&InputMetadata>,
    ) -> Result<(Tensor, Tensor)> {
        let rope = &rotary_emb.0;
        let packed = self.index_qk_proj.forward(xs)?;
        let pending = self.pending_accumulator(key_cache)?;
        if let Some(meta) = verify {
            let before = pending.index_select(seq_slots, 0)?;
            let dim = self.indexer_head_dim;
            let keys = packed
                .narrow(1, self.indexer_heads * dim, self.indexer_kv_heads * dim)?
                .contiguous()?
                .to_dtype(DType::F32)?;
            let keys = if self.indexer_kv_heads == 1 {
                keys
            } else {
                keys.reshape((xs.dim(0)?, self.indexer_kv_heads, dim))?
                    .mean(1)?
            };
            if meta.block_tables_host.is_none() {
                // Retain the device snapshots across CUDA graph launches.
                let mut graph = self.graph_verify.lock().unwrap();
                if graph.is_none() {
                    *graph = Some(QsaVerifyHistory {
                        offset: 0,
                        start_pos: 0,
                        before: before.zeros_like()?,
                        keys: keys.zeros_like()?,
                    });
                }
                let snapshot = graph.as_ref().unwrap();
                snapshot.before.copy_(&before, 0)?;
                snapshot.keys.narrow(0, 0, keys.dim(0)?)?.copy_(&keys, 0)?;
            } else {
                let lengths = meta.seqlens.as_deref().unwrap_or_default();
                let ends = meta.context_lens_host.as_deref().unwrap_or_default();
                if lengths.len() != seq_slots.dim(0)? || ends.len() != lengths.len() {
                    candle_core::bail!("Missing QSA verification lengths");
                }
                let mut history = self
                    .verify
                    .lock()
                    .map_err(|_| candle_core::Error::Msg("QSA verify lock poisoned".into()))?;
                history.clear();
                let mut offset = 0;
                for (i, (&len, &end)) in lengths.iter().zip(ends).enumerate() {
                    let start_pos = end.checked_sub(len).ok_or_else(|| {
                        candle_core::Error::Msg("Invalid QSA verify length".into())
                    })?;
                    history.push(QsaVerifyHistory {
                        offset,
                        start_pos: start_pos as usize,
                        before: before.narrow(0, i, 1)?,
                        keys: keys.narrow(0, offset, len as usize)?,
                    });
                    offset += len as usize;
                }
            }
        }
        attention_rs::qwen4::qsa_prepare_packed(
            &packed,
            &self.q_norm,
            &self.k_norm,
            &rope.cos,
            &rope.sin,
            positions,
            cu_seqlens_q,
            seq_slots,
            &pending,
            self.indexer_heads,
            self.indexer_kv_heads,
            self.compress_ratio,
            self.indexer_eps,
            !rope.is_gpt_neox,
        )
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
        let (q_normed, compressed) =
            self.prepare_index_qk(xs, positions, None, seq_slots, rotary_emb, key_cache, None)?;
        let side_cache = self.side_cache(key_cache, compressed.dtype())?;
        attention_rs::qwen4::qsa_store_groups_paged(
            &compressed,
            &side_cache,
            positions,
            block_tables,
            self.compress_ratio,
        )?;

        // Score all sequences in one launch and keep a fixed selection width
        // for graph replay. Each row uses its own device position and page table.
        attention_rs::qwen4::qsa_select_decode_paged(
            &q_normed,
            &side_cache,
            block_tables,
            positions,
            0,
            self.compress_ratio,
            self.indexer_budget / self.compress_ratio,
        )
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
    ) -> Result<Option<Tensor>> {
        #[cfg(feature = "metal")]
        if xs.device().is_metal() {
            let cu =
                if input_metadata.is_prefill {
                    Some(input_metadata.cu_seqlens_q.as_ref().ok_or_else(|| {
                        candle_core::Error::Msg("QSA missing packed offsets".into())
                    })?)
                } else {
                    None
                };
            let table = input_metadata
                .block_tables
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("QSA missing page table".into()))?;
            let max_context = input_metadata.max_context_len;
            let (q, groups) = self.prepare_index_qk(
                xs,
                positions,
                cu,
                seq_slots,
                rotary_emb,
                key_cache,
                input_metadata.is_mtp_verify.then_some(input_metadata),
            )?;
            let side = self.side_cache(key_cache, groups.dtype())?;
            return attention_rs::qwen4::qsa_paged_groups_metal(
                &q,
                &groups,
                &side,
                positions,
                cu,
                table,
                self.compress_ratio,
                self.indexer_budget,
                max_context,
            );
        }
        if !input_metadata.is_prefill {
            return self
                .prepare_decode_groups(
                    xs,
                    positions,
                    input_metadata,
                    seq_slots,
                    rotary_emb,
                    key_cache,
                )
                .map(Some);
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

        let (q_normed, compressed) = self.prepare_index_qk(
            xs,
            positions,
            Some(cu_seqlens_q),
            seq_slots,
            rotary_emb,
            key_cache,
            input_metadata.is_mtp_verify.then_some(input_metadata),
        )?;
        let side_cache = self.side_cache(key_cache, compressed.dtype())?;
        let block_size = key_cache.dim(1)?;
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
        if context_lens.len() != sequence_ids.len() || query_lens.contains(&0) {
            candle_core::bail!("Qwen4 QSA invalid prefill context or query lengths");
        }
        // All completed groups plus the incomplete tail are exactly the
        // causal prefix. Keep the index cache current for later sparse chunks.
        // Graph replay uses device positions, so this branch is prefill-only.
        #[cfg(feature = "flashinfer")]
        if input_metadata.flashinfer_metadata.is_some()
            && !input_metadata.is_mtp_verify
            && key_cache.dtype() == xs.dtype()
            && matches!(xs.dtype(), DType::BF16 | DType::F16)
            && fits_qsa_budget(context_lens, self.compress_ratio, self.indexer_budget)
        {
            return Ok(None);
        }
        let mut selected_by_sequence = Vec::with_capacity(sequence_ids.len());
        let mut offset = 0usize;
        for (seq_index, &query_len) in query_lens.iter().enumerate() {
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
        Tensor::cat(&selected_by_sequence.iter().collect::<Vec<_>>(), 0).map(Some)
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
        let (key_cache, _) = cache.ok_or_else(|| {
            candle_core::Error::Msg("Qwen4 QSA requires paged K/V cache tensors".into())
        })?;
        if input_metadata.is_mtp_verify && seq_slots.dim(0)? == 1 && xs.device().is_cuda() {
            let token_count = xs.dim(0)?;
            // A captured block has one sequence and a dynamic device start position.
            // Reuse the paged selector with the same page table for each query row.
            let offsets = input_metadata
                .cu_seqlens_q
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Missing verify offsets".into()))?;
            let tables = input_metadata
                .block_tables
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Missing verify pages".into()))?;
            let (q, groups) = self.prepare_index_qk(
                xs,
                positions,
                Some(offsets),
                seq_slots,
                rotary_emb,
                key_cache,
                Some(input_metadata),
            )?;
            let side = self.side_cache(key_cache, groups.dtype())?;
            attention_rs::qwen4::qsa_store_groups_prefill_paged(
                &groups,
                &side,
                positions,
                offsets,
                tables,
                self.compress_ratio,
            )?;
            let tables = tables
                .broadcast_as((token_count, tables.dim(1)?))?
                .contiguous()?;
            let selected = attention_rs::qwen4::qsa_select_decode_paged(
                &q,
                &side,
                &tables,
                positions,
                0,
                self.compress_ratio,
                self.indexer_budget / self.compress_ratio,
            )?;
            // The sparse prefill kernel serializes up to 2048 KV reads per
            // query. Use split-KV decode for the small verify batch. Physical
            // writes still use the packed slots, and every query has its own
            // causal end and independently selected groups.
            let decode = InputMetadata {
                is_prefill: false,
                is_mla: false,
                sequence_ids: None,
                mamba_slot_mapping: None,
                slot_mapping: input_metadata.slot_mapping.clone(),
                block_tables: Some(tables),
                block_tables_host: None,
                context_lens_host: None,
                context_lens: Some((positions.to_dtype(DType::F32)? + 1.)?.to_dtype(DType::U32)?),
                cu_seqlens_q: None,
                cu_seqlens_k: None,
                max_seqlen_q: 1,
                max_seqlen_k: input_metadata.max_seqlen_k,
                max_context_len: input_metadata.max_context_len,
                seqlens: None,
                flashinfer_metadata: None,
                is_mtp_verify: true,
            };
            return self.attention.forward_qsa_sparse(
                xs,
                positions,
                cache,
                &decode,
                &selected,
                self.compress_ratio,
            );
        }
        let selected = self.prepare_selected_groups(
            xs,
            positions,
            input_metadata,
            seq_slots,
            rotary_emb,
            key_cache,
        )?;
        match selected {
            Some(groups) => self.attention.forward_qsa_sparse(
                xs,
                positions,
                cache,
                input_metadata,
                &groups,
                self.compress_ratio,
            ),
            None => self
                .attention
                .forward(xs, None, positions, cache, input_metadata),
        }
    }

    pub fn indexer_eps(&self) -> f32 {
        self.indexer_eps
    }
}

#[cfg(any(feature = "flashinfer", test))]
fn fits_qsa_budget(context_lens: &[u32], ratio: usize, budget: usize) -> bool {
    context_lens
        .iter()
        .all(|&n| n as usize / ratio <= budget / ratio)
}

#[test]
fn qsa_dense_prefill_requires_every_completed_group_to_fit() {
    assert!(fits_qsa_budget(&[1, 2048, 2051], 4, 2048));
    assert!(!fits_qsa_budget(&[2048, 2052], 4, 2048));
}

#[test]
fn dflash_qsa_rollback_matches_incremental_group_sums() -> Result<()> {
    let device = &candle_core::Device::Cpu;
    let keys = Tensor::from_vec((1..=8).map(|n| n as f32).collect(), (8, 1), device)?;
    for start_pos in 8..12 {
        let history = QsaVerifyHistory {
            offset: 8,
            start_pos,
            before: Tensor::new(&[[30f32]], device)?,
            keys: keys.clone(),
        };
        let mut expected = if start_pos % 4 == 0 { 0. } else { 30. };
        for keep in 1..=8 {
            expected += keep as f32;
            if (start_pos + keep) % 4 == 0 {
                expected = 0.;
            }
            let actual = history
                .retained_sum(keep, 4)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(actual, [expected], "start={start_pos} keep={keep}");
        }
        assert!(history.retained_sum(9, 4).is_err());
    }
    Ok(())
}

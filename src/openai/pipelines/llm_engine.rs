use super::DefaultPipeline;
#[path = "inputs.rs"]
mod inputs;
#[cfg(feature = "nccl")]
#[path = "multiprocess.rs"]
mod multiprocess;
#[path = "streaming.rs"]
mod streaming;
#[path = "threaded.rs"]
mod threaded;

#[cfg(feature = "cuda")]
const HYBRID_MAMBA_MIN_ACTIVE_SLOTS: usize = 8;
#[cfg(not(feature = "cuda"))]
const HYBRID_MAMBA_MIN_ACTIVE_SLOTS: usize = 4;

#[cfg(feature = "nccl")]
use crate::openai::communicator::{DaemonManager, MessageType};
use crate::openai::models::linear::set_linear_is_prefill;
use crate::openai::pipelines::TokenOrFinishReason;
use crate::openai::streaming::ChatResponse;
use crate::openai::TaskData;
use crate::scheduler::Scheduler;
use crate::tools::helpers::{
    build_invalid_tool_call_feedback, build_tool_schema_map, filter_tool_calls, log_tool_calls,
    retain_tool_calls_forced_name,
};
use crate::tools::stream_parser::{
    extract_reasoning_content, strip_reasoning_markers, BufferedFinalizeResult, ParserState,
    StreamResult, StreamToolParser,
};
#[cfg(feature = "flashinfer")]
use crate::FlashInferKvParams;
use crate::{
    openai::{
        conversation::default_conversation::DefaultConversation,
        models::Config,
        multimodal::compute_image_slice,
        multimodal::ImageData,
        multimodal::ImageProcessConfig,
        responses::{
            ChatChoice, ChatChoiceData, ChatCompletionChunk, ChatCompletionUsageResponse, Choice,
            ChoiceData, CompletionTokensDetails, EmbeddingData, EmbeddingOutput, EmbeddingResponse,
            EmbeddingUsage, PromptTokensDetails, WrapperLogprobs,
        },
        sampling_params::Logprobs,
        sampling_params::SamplingParams,
        utils::get_created_time_secs,
    },
    scheduler::{
        cache_engine::{CacheConfig, CacheEngine},
        sequence::{_Sequence, Sequence, SequenceGroup},
        SchedulerConfig, SchedulerOutput,
    },
    InputMetadata,
};
use candle_core::{Result, Tensor};
use either::Either;
use parking_lot::RwLock;
#[cfg(feature = "nccl")]
use rayon::iter::IntoParallelRefIterator;
#[cfg(feature = "nccl")]
use rayon::iter::ParallelIterator;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    iter::zip,
    sync::Arc,
};
use tokio::sync::mpsc::Sender;
use tokio::sync::Notify;
#[allow(unused_imports)]
use tracing::{debug, info, warn};
#[allow(dead_code)]
pub struct PreparedInputs {
    tokens: Tensor,
    positions: Tensor,
    metadata: InputMetadata,
}

pub struct StreamEmission {
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<crate::tools::ToolCall>>,
}

pub struct BatchExecution {
    logits: Tensor,
    is_prompt: bool,
    is_embedding: bool,
    model_name: String,
    mtp_results: Option<Vec<TokenOrFinishReason>>,
}

const _PAD_SLOT_ID: i64 = -1;
const PREFILL_CHUNK_SIZE: usize = 8192;

#[allow(unused)]
pub struct LLMEngine {
    pub pipelines: HashMap<usize, (Box<DefaultPipeline>, CacheEngine)>,
    pub scheduler: Scheduler,
    seq_id: usize,
    cache_config: CacheConfig,
    pub config: Config,
    group_id: usize,
    pub notify: Arc<Notify>,
    pub sync_notifies: HashMap<String, Option<Arc<Notify>>>,
    pub senders: HashMap<String, Option<Arc<Sender<ChatResponse>>>>,
    pub completion_records: HashMap<String, (Vec<ChatChoice>, ChatCompletionUsageResponse)>,
    sequence_groups: RwLock<VecDeque<Arc<SequenceGroup>>>,
    speculative_slots_reserved: bool,
    multi_process: bool,
    num_shards: usize,
    waiting_tasks: Vec<TaskData>,
    #[cfg(feature = "nccl")]
    pub daemon_manager: RwLock<Option<DaemonManager>>,
    prefill_chunk_size: Option<usize>,
    pub exit_flag: Arc<AtomicBool>,
    last_decoding_throughput_log_ms: usize,
    prompt_replay_candidates: Vec<Vec<u32>>,
    model_name: String,
    tokenizer: tokenizers::Tokenizer,
    conversation: DefaultConversation,
    image_config: Option<ImageProcessConfig>,
    multiprocess_mtp_hidden: Option<Tensor>,
    multiprocess_dflash_hiddens: Option<Vec<Tensor>>,
}

impl Drop for LLMEngine {
    fn drop(&mut self) {
        // Wake the idle worker so it can observe that its weak handle expired.
        self.notify.notify_one();
    }
}

impl LLMEngine {
    /// Mark prompt sequences whose Mamba state is still resident in the active
    /// model cache.  Chunked-prefill continuations keep their slot while they
    /// move through the waiting queue, so they do not need a prefix-cache hash
    /// or a snapshot restore.  This is especially important for DFlash, which
    /// disables KV prefix reuse because its projected draft context is built
    /// from every prompt chunk.
    fn mark_resident_mamba_prefix_states(
        &mut self,
        groups: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
    ) {
        if groups.is_empty()
            || !self
                .scheduler
                .block_engine
                .requires_mamba_prefix_snapshots()
        {
            return;
        }

        let resident_ids = {
            let (pipeline, _) = self
                .get_pipeline(rank)
                .expect("pipeline must exist while checking Mamba state");
            groups
                .iter()
                .flat_map(Self::ordered_group_sequences)
                .filter_map(|seq| {
                    let seq_id = seq.deref().get_id();
                    pipeline
                        .has_mamba_slot_for_sequence(seq_id)
                        .then_some(seq_id)
                })
                .collect::<Vec<_>>()
        };

        for seq_id in resident_ids {
            self.scheduler.mark_mamba_restored(seq_id);
        }
    }

    #[cfg(feature = "nccl")]
    pub(crate) fn planned_prompt_cache_statuses(
        &mut self,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
    ) -> Result<Vec<(usize, usize, bool)>> {
        if scheduled.is_empty() || !Self::primary_sequence(&scheduled[0]).deref().is_prompt() {
            return Ok(Vec::new());
        }

        let requires_mamba = self
            .scheduler
            .block_engine
            .requires_mamba_prefix_snapshots();
        self.mark_resident_mamba_prefix_states(scheduled, rank);
        let restore_plans = self.scheduler.prepare_prompt_mamba_restores(scheduled);
        let restore_by_seq = restore_plans
            .into_iter()
            .map(|plan| (plan.seq_id, plan))
            .collect::<HashMap<_, _>>();
        let (pipeline, _) = self.get_pipeline(rank).unwrap();
        let mut statuses = Vec::new();
        for group in scheduled {
            for seq in Self::ordered_group_sequences(group) {
                let seq_id = seq.deref().get_id();
                let cached_tokens = seq.deref().get_num_cached_tokens();
                let supported_cached_tokens = if cached_tokens == 0 {
                    0
                } else if !requires_mamba {
                    cached_tokens
                } else if pipeline.has_mamba_slot_for_sequence(seq_id) {
                    cached_tokens
                } else if let Some(plan) = restore_by_seq.get(&seq_id) {
                    if pipeline.has_mamba_prefix_state(plan.hash)?
                        && self.broadcast_mamba_prefix_has(plan.hash)
                    {
                        cached_tokens
                    } else {
                        let mut supported = 0;
                        for (candidate_tokens, hash) in self
                            .scheduler
                            .block_engine
                            .prefix_hash_chain_for_sequence(&seq, cached_tokens)
                            .into_iter()
                            .rev()
                        {
                            if pipeline.has_mamba_prefix_state(hash)?
                                && self.broadcast_mamba_prefix_has(hash)
                            {
                                supported = candidate_tokens;
                                break;
                            }
                        }
                        supported
                    }
                } else {
                    0
                };
                let available = cached_tokens == 0 || supported_cached_tokens > 0;
                statuses.push((seq_id, supported_cached_tokens, available));
            }
        }
        Ok(statuses)
    }

    #[cfg(feature = "nccl")]
    pub(crate) fn apply_prompt_mamba_targets(
        &mut self,
        groups: &VecDeque<Arc<SequenceGroup>>,
        target_cached_tokens: &[(usize, usize)],
    ) -> Result<()> {
        if target_cached_tokens.is_empty() {
            return Ok(());
        }

        let target_by_seq = target_cached_tokens
            .iter()
            .copied()
            .collect::<HashMap<_, _>>();

        for group in groups {
            for seq in Self::ordered_group_sequences(group) {
                let seq_id = seq.deref().get_id();
                let current_cached_tokens = seq.deref().get_num_cached_tokens();
                let Some(target_cached_tokens) = target_by_seq.get(&seq_id).copied() else {
                    continue;
                };
                if target_cached_tokens >= current_cached_tokens {
                    continue;
                }

                let reason = if target_cached_tokens == 0 {
                    "missing synchronized mamba snapshot"
                } else {
                    "using the largest cross-rank mamba snapshot prefix"
                };
                self.scheduler.reconcile_sequence_cached_prefix(
                    &seq,
                    seq_id,
                    current_cached_tokens,
                    target_cached_tokens,
                    reason,
                );
            }
        }

        Ok(())
    }

    fn effective_mamba_prefix_capacity(
        prefix_cache_enabled: bool,
        mamba_slot_capacity: usize,
    ) -> usize {
        if !prefix_cache_enabled || mamba_slot_capacity == 0 {
            return 0;
        }
        // Keep a substantially larger snapshot pool than active slots so
        // prompt/chunk-prefill boundaries survive decode-time snapshot churn
        // when prefix cache is hot. Tool-calling workloads with many short-lived
        // multi-turn sequences need extra headroom (4x instead of 2x).
        mamba_slot_capacity.saturating_mul(4)
    }

    fn ordered_group_sequences(group: &Arc<SequenceGroup>) -> Vec<Arc<Sequence>> {
        let mut seqs = group
            .get_seqs()
            .iter()
            .map(|(seq_id, seq)| (*seq_id, Arc::clone(seq)))
            .collect::<Vec<_>>();
        seqs.sort_unstable_by_key(|(seq_id, _)| *seq_id);
        seqs.into_iter().map(|(_, seq)| seq).collect()
    }

    fn primary_sequence(group: &Arc<SequenceGroup>) -> Arc<Sequence> {
        group
            .get_seqs()
            .iter()
            .min_by_key(|(id, _)| *id)
            .map(|(_, seq)| Arc::clone(seq))
            .expect("sequence group must contain at least one sequence")
    }

    fn disconnected_stream_sequence_ids(scheduled: &VecDeque<Arc<SequenceGroup>>) -> Vec<usize> {
        scheduled
            .iter()
            .filter_map(|group| {
                let sender = group.sender.as_ref()?;
                if sender.is_closed() {
                    Some(Self::primary_sequence(group).deref().get_id())
                } else {
                    None
                }
            })
            .collect()
    }

    fn abort_sequences_and_prune_scheduled(
        &mut self,
        scheduled: &mut VecDeque<Arc<SequenceGroup>>,
        seq_ids: &[usize],
    ) -> Vec<u32> {
        if seq_ids.is_empty() {
            return (0..scheduled.len()).map(|idx| idx as u32).collect();
        }

        let aborted_seq_ids = self.scheduler.abort_sequences(seq_ids);
        if aborted_seq_ids.is_empty() {
            return (0..scheduled.len()).map(|idx| idx as u32).collect();
        }
        self.release_sequence_states(&aborted_seq_ids);

        let aborted_set = aborted_seq_ids.iter().copied().collect::<HashSet<_>>();
        let mut kept_indices = Vec::with_capacity(scheduled.len());
        let mut kept_groups = VecDeque::with_capacity(scheduled.len());
        for (idx, group) in scheduled.iter().enumerate() {
            let seq_id = Self::primary_sequence(group).deref().get_id();
            if aborted_set.contains(&seq_id) {
                warn!(
                    "Aborting disconnected streaming request {} during prompt prefill (seq {})",
                    group.request_id, seq_id
                );
                continue;
            }
            kept_indices.push(idx as u32);
            kept_groups.push_back(Arc::clone(group));
        }
        *scheduled = kept_groups;
        kept_indices
    }

    fn select_logits_rows(logits: &Tensor, row_indices: &[u32]) -> Result<Tensor> {
        let batch_size = row_indices.len();
        logits.index_select(
            &Tensor::from_vec(row_indices.to_vec(), (batch_size,), logits.device())?,
            0,
        )
    }

    fn capture_mamba_prefix_states_for_prefill_progress(
        &mut self,
        groups: &VecDeque<Arc<SequenceGroup>>,
        chunk_size: usize,
        rank: usize,
    ) -> Result<()> {
        let captures = self
            .scheduler
            .collect_prefill_mamba_captures(groups, chunk_size);
        if captures.is_empty() {
            return Ok(());
        }

        let mut captured = Vec::new();
        {
            let pipeline = self.get_mut_pipeline(rank).unwrap().0.as_mut();
            for capture in captures {
                match pipeline.capture_mamba_prefix_state(capture.seq_id, capture.hash, true) {
                    Ok(true) => {
                        captured.push(capture);
                    }
                    Ok(false) => {}
                    Err(e) => {
                        tracing::warn!(
                            "Failed to capture prefill mamba prefix state for seq {} hash {}: {}",
                            capture.seq_id,
                            capture.hash,
                            e
                        );
                    }
                }
            }
        }
        captured.retain(|c| self.broadcast_mamba_prefix_capture(c.seq_id, c.hash, true));
        self.scheduler.record_mamba_prefix_captures(captured);
        Ok(())
    }

    fn capture_mamba_prefix_states_for_decode_progress(
        &mut self,
        groups: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
    ) -> Result<()> {
        let captures = self.scheduler.collect_decode_mamba_captures(groups);
        if captures.is_empty() {
            return Ok(());
        }

        let mut captured = Vec::new();
        {
            let pipeline = self.get_mut_pipeline(rank).unwrap().0.as_mut();
            for capture in captures {
                match pipeline.capture_mamba_prefix_state(capture.seq_id, capture.hash, false) {
                    Ok(true) => {
                        captured.push(capture);
                    }
                    Ok(false) => {}
                    Err(e) => {
                        tracing::warn!(
                            "Failed to capture decode mamba prefix state for seq {} hash {}: {}",
                            capture.seq_id,
                            capture.hash,
                            e
                        );
                    }
                }
            }
        }
        captured.retain(|c| self.broadcast_mamba_prefix_capture(c.seq_id, c.hash, false));
        self.scheduler.record_mamba_prefix_captures(captured);
        Ok(())
    }

    fn restore_mamba_prefix_states_for_prompt(
        &mut self,
        groups: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
    ) -> Result<()> {
        self.mark_resident_mamba_prefix_states(groups, rank);
        let restore_plans = self.scheduler.prepare_prompt_mamba_restores(groups);
        if restore_plans.is_empty() {
            return Ok(());
        }

        {
            let (pipeline, _) = self.get_pipeline(rank).unwrap();
            let restore_candidates = restore_plans
                .iter()
                .map(|plan| plan.seq_id)
                .collect::<Vec<_>>();
            pipeline.ensure_mamba_slots_for_sequences(&restore_candidates)?;
        }

        for restore in restore_plans {
            let has_snapshot = {
                let (pipeline, _) = self.get_pipeline(rank).unwrap();
                pipeline.has_mamba_prefix_state(restore.hash)?
            };
            if !has_snapshot || !self.broadcast_mamba_prefix_has(restore.hash) {
                self.scheduler.handle_missing_mamba_snapshot(&restore);
                continue;
            }

            let restored = {
                let (pipeline, _) = self.get_pipeline(rank).unwrap();
                pipeline.restore_mamba_prefix_state(restore.seq_id, restore.hash)?
            };
            if restored {
                let daemon_restored =
                    self.broadcast_mamba_prefix_restore(restore.seq_id, restore.hash);
                if daemon_restored {
                    self.scheduler.mark_mamba_restored(restore.seq_id);
                    tracing::info!(
                        "Restored mamba prefix state on all ranks for seq {}",
                        restore.seq_id,
                    );
                } else {
                    tracing::warn!(
                        "Mamba prefix restore failed on daemon ranks for seq {}",
                        restore.seq_id,
                    );
                    self.scheduler.handle_failed_mamba_restore(&restore);
                }
            } else {
                self.scheduler.handle_failed_mamba_restore(&restore);
            }
        }

        Ok(())
    }

    fn free_finished_sequence_groups_and_sync_mamba(&mut self, rank: usize) {
        let sync = self
            .scheduler
            .free_finished_sequence_groups_and_collect_mamba();

        let mut captured = Vec::new();
        {
            let pipeline = self.get_mut_pipeline(rank).unwrap().0.as_mut();
            for capture in sync.captures {
                match pipeline.capture_mamba_prefix_state(capture.seq_id, capture.hash, true) {
                    Ok(true) => {
                        captured.push(capture);
                    }
                    Ok(false) => {}
                    Err(e) => {
                        tracing::warn!(
                            "Failed to capture mamba prefix state for seq {} hash {}: {}",
                            capture.seq_id,
                            capture.hash,
                            e
                        );
                    }
                }
            }
        }
        captured.retain(|c| self.broadcast_mamba_prefix_capture(c.seq_id, c.hash, true));
        self.scheduler.record_mamba_prefix_captures(captured);
        {
            let pipeline = self.get_mut_pipeline(rank).unwrap().0.as_mut();
            for seq_id in sync.released_ids {
                pipeline.release_sequence_state(seq_id);
            }
        }
    }

    fn release_sequence_states(&self, seq_ids: &[usize]) {
        if seq_ids.is_empty() {
            return;
        }

        for (pipeline, _) in self.pipelines.values() {
            for &seq_id in seq_ids {
                pipeline.release_sequence_state(seq_id);
            }
        }

        #[cfg(feature = "nccl")]
        {
            if self.multi_process {
                let mut dm = self.daemon_manager.write();
                if let Some(dm) = dm.as_mut() {
                    let _ = dm.send_message(&MessageType::FinishSequences(seq_ids.to_vec()));
                }
            }
        }
    }

    fn validate_scheduled_prompt_mamba_prefix_states(
        &mut self,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
    ) -> Result<usize> {
        if scheduled.is_empty() || !Self::primary_sequence(&scheduled[0]).deref().is_prompt() {
            return Ok(0);
        }

        self.mark_resident_mamba_prefix_states(scheduled, rank);
        let restore_plans = self.scheduler.prepare_prompt_mamba_restores(scheduled);
        if restore_plans.is_empty() {
            return Ok(0);
        }

        let mut downgraded = 0usize;
        for restore in restore_plans {
            let has_snapshot = {
                let (pipeline, _) = self.get_pipeline(rank).unwrap();
                if pipeline.has_mamba_slot_for_sequence(restore.seq_id) {
                    true
                } else {
                    pipeline.has_mamba_prefix_state(restore.hash)?
                }
            };
            if !has_snapshot {
                self.scheduler.handle_missing_mamba_snapshot(&restore);
                downgraded += 1;
            }
        }

        Ok(downgraded)
    }

    fn may_log_decoding_throughput(
        &mut self,
        groups: &VecDeque<Arc<SequenceGroup>>,
        prompt_finish_times: &HashMap<usize, SystemTime>,
        _rank: usize,
    ) {
        #[cfg(feature = "nccl")]
        let do_log = DaemonManager::is_master_rank();
        #[cfg(not(feature = "nccl"))]
        let do_log = true;
        if !do_log || groups.is_empty() {
            return;
        }

        let cur_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("Time went backwards")
            .as_millis() as usize;
        if cur_time.saturating_sub(self.last_decoding_throughput_log_ms) < 5000 {
            return;
        }
        self.last_decoding_throughput_log_ms = cur_time;

        let now = SystemTime::now();
        let mut active_seq_ids = Vec::new();
        let mut total_decoded_tokens = 0usize;
        let mut total_decoding_time_ms = 0usize;

        for group in groups {
            if group.is_finished() {
                continue;
            }
            let Some(prompt_finish_time) = prompt_finish_times.get(group.get_id()) else {
                continue;
            };
            let seq = Self::primary_sequence(group);
            let decoded_tokens = seq
                .deref()
                .get_len()
                .saturating_sub(seq.deref().get_prompt_len());
            if decoded_tokens == 0 {
                continue;
            }
            let decoding_time_ms = now
                .duration_since(*prompt_finish_time)
                .unwrap_or_default()
                .as_millis() as usize;
            if decoding_time_ms == 0 {
                continue;
            }
            total_decoded_tokens += decoded_tokens;
            total_decoding_time_ms += decoding_time_ms;
            active_seq_ids.push(seq.deref().get_id());
        }

        if active_seq_ids.is_empty() || total_decoding_time_ms < 1000 {
            return;
        }

        let avg_tps = total_decoded_tokens as f64 * 1000.0 / total_decoding_time_ms as f64;
        let total_tps = avg_tps * active_seq_ids.len() as f64;
        info!(
            "Decoding: {} active request(s) [Seq: {:?}], avg. {:.2} tokens/s per request (total: {:.2} tokens/s)",
            active_seq_ids.len(),
            active_seq_ids,
            avg_tps,
            total_tps,
        );
        self.scheduler.print_free_blocks();
    }

    async fn generate_parallel(
        engine: &Arc<RwLock<LLMEngine>>,
        ranks: Vec<usize>,
        multi_process: bool,
    ) -> Vec<HashMap<String, (Vec<ChatChoice>, ChatCompletionUsageResponse)>> {
        #[cfg(feature = "nccl")]
        let iterator = ranks.par_iter();
        #[cfg(not(feature = "nccl"))]
        let iterator = ranks.iter();

        let tasks: Vec<_> = iterator
            .map(|rank| {
                let engine_clone = engine.clone();
                match Self::generate_once(engine_clone, *rank, multi_process) {
                    Ok(result) => result,
                    Err(err) => {
                        warn!("Generation step failed on rank {}: {:?}", rank, err);
                        if *rank == 0 {
                            engine.write().fail_current_scheduled_groups(&err);
                        }
                        HashMap::new()
                    }
                }
            })
            .collect();
        tasks
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    fn graph_capture_all_pipelines(&mut self) -> Result<()> {
        let mut ranks = self.pipelines.keys().copied().collect::<Vec<_>>();
        ranks.sort_unstable();
        for rank in ranks {
            let (pipeline, cache_engine) = self.get_mut_pipeline(rank).ok_or_else(|| {
                candle_core::Error::msg(format!("missing pipeline for rank {rank}"))
            })?;
            let device = pipeline.device();
            let _ = device.as_cuda_device().unwrap().bind_to_thread();
            pipeline.warmup_capture(Some(&cache_engine.get_kv_cache()))?;
        }
        self.scheduler.reset_mamba_state();
        Ok(())
    }

    // Use the same metadata, hidden-state projection and verification as a
    // request. No sampling, scheduler events or request statistics are produced.
    #[cfg(feature = "metal")]
    fn warmup_metal(&self) -> Result<()> {
        use super::pipeline::LLMModel;
        let (pipeline, cache) = self.get_pipeline(0).unwrap();
        if !pipeline.has_dflash()
            && !matches!(
                pipeline.model,
                LLMModel::Llama(_) | LLMModel::Qwen3_5(_) | LLMModel::Qwen4(_)
            )
        {
            return Ok(());
        }
        let _inference = candle_core::InferenceMode::enter();
        let width = pipeline
            .dflash_drafter
            .as_ref()
            .map_or(1, |d| d.num_speculative_tokens + 1);
        let size = self.cache_config.block_size;
        let capacity = self.cache_config.num_gpu_blocks.unwrap_or_default() * size;
        if capacity <= width {
            return Ok(());
        }
        let prompt = (capacity - width).min(32);
        let table = (0..(prompt + width).div_ceil(size) as u32).collect::<Vec<_>>();
        let device = pipeline.device();
        let seq_id = 0;
        pipeline.ensure_mamba_slots_for_sequences(&[seq_id])?;
        let run = || -> Result<()> {
            let prefill_slots = Self::compute_mtp_slot_mappings(&table, 0, prompt, size)?;
            let mut metadata =
                self.build_mtp_metadata(0, device, seq_id, 0, &table, prefill_slots, prompt)?;
            metadata.is_mtp_verify = false;
            metadata.seqlens = Some(vec![prompt as u32]);
            let tokens = Tensor::zeros(prompt, candle_core::DType::U32, device)?;
            let positions = Tensor::arange(0i64, prompt as i64, device)?;
            if let Some(draft) = &pipeline.dflash_drafter {
                let (_, taps) = pipeline.forward_collecting_layers(
                    tokens,
                    &positions,
                    Some(&cache.get_kv_cache()),
                    &metadata,
                    draft.target_layer_ids(),
                )?;
                let context = draft.project_layer_hiddens(&taps)?;
                #[cfg(feature = "metal-graph")]
                let _capture = crate::openai::models::layers::metal_graph::CaptureScope::enter();
                let mut ids = vec![0];
                ids.extend(pipeline.dflash_draft_tokens(seq_id, &context, 0)?);
                self.verify_dflash_block(0, seq_id, prompt, &ids, &table)?;
            } else {
                pipeline.forward(
                    tokens,
                    &positions,
                    Some(&cache.get_kv_cache()),
                    &metadata,
                    None,
                )?;
                let slots = Self::compute_mtp_slot_mappings(&table, prompt, 1, size)?;
                let mut decode =
                    self.build_mtp_metadata(0, device, seq_id, prompt, &table, slots, 1)?;
                decode.is_prefill = false;
                decode.is_mtp_verify = false;
                decode.cu_seqlens_q = None;
                decode.cu_seqlens_k = None;
                decode.max_seqlen_q = 0;
                decode.max_seqlen_k = 0;
                #[cfg(feature = "metal-graph")]
                let _capture = crate::openai::models::layers::metal_graph::CaptureScope::enter();
                pipeline.forward(
                    Tensor::new(&[0u32], device)?,
                    &Tensor::new(&[prompt as i64], device)?,
                    Some(&cache.get_kv_cache()),
                    &decode,
                    None,
                )?;
            }
            device.synchronize()?;
            #[cfg(feature = "metal-graph")]
            info!(
                "Captured Metal SwiGLU graphs: {}",
                crate::openai::models::layers::metal_graph::CaptureScope::captured()
            );
            Ok(())
        };
        let result = run();
        pipeline.release_sequence_state(seq_id);
        result
    }

    #[allow(unused)]
    pub fn new(
        mut pipelines: HashMap<usize, (Box<DefaultPipeline>, CacheEngine)>,
        scheduler_config: SchedulerConfig,
        cache_config: &CacheConfig,
        config: &Config,
        notify: Arc<Notify>,
        holding_time: usize,
        num_shards: usize,
        multi_process: bool,
        #[cfg(feature = "nccl")] daemon_manager: Option<DaemonManager>,
        prefill_chunk_size: Option<usize>,
        disable_cuda_graph: bool,
    ) -> Result<Arc<RwLock<Self>>> {
        for (pipeline, _) in pipelines.values() {
            match &pipeline.model {
                super::pipeline::LLMModel::DeepSeekV4(model) => {
                    model.allocate_pages(cache_config.num_gpu_blocks.unwrap_or(0))?
                }
                #[cfg(all(feature = "cuda", feature = "graph"))]
                super::pipeline::LLMModel::HyV4Flash(model) if disable_cuda_graph => {
                    model.disable_graph()
                }
                _ => {}
            }
        }
        let devices: Vec<_> = pipelines
            .values()
            .map(|(pipeline, _)| pipeline.device())
            .collect();
        let model_dtype = pipelines
            .values()
            .next()
            .map(|(pipeline, _)| pipeline.dtype)
            .unwrap_or(cache_config.dtype);
        let hybrid_mamba_estimate =
            crate::estimate_hybrid_mamba_cache(config, model_dtype, num_shards);
        let require_mamba_prefix_snapshots = hybrid_mamba_estimate.is_some();
        let active_slot_target = scheduler_config.mamba_cache_capacity.unwrap_or_else(|| {
            scheduler_config
                .max_num_parallel_reqs
                .max(HYBRID_MAMBA_MIN_ACTIVE_SLOTS)
        });
        let mut mamba_slot_capacity = active_slot_target;
        let mut mamba_prefix_capacity = Self::effective_mamba_prefix_capacity(
            scheduler_config.prefix_cache.enabled,
            mamba_slot_capacity,
        );

        if let Some(estimate) = hybrid_mamba_estimate {
            let effective_prefill_chunk_size = prefill_chunk_size.unwrap_or(PREFILL_CHUNK_SIZE);
            let stride_blocks = crate::mamba_snapshot_block_stride_blocks(
                effective_prefill_chunk_size
                    .div_ceil(cache_config.block_size)
                    .max(1),
            );
            info!(
                "Hybrid mamba snapshot capture stride: {} block(s) ({} tokens), configured by {}",
                stride_blocks,
                stride_blocks.saturating_mul(cache_config.block_size),
                crate::MAMBA_SNAPSHOT_BLOCK_STRIDE_ENV,
            );
            let reports = crate::query_device_memory_for_devices(&devices)?;
            let min_free_bytes = reports
                .iter()
                .map(|report| report.free_bytes)
                .min()
                .unwrap_or(0);
            for (rank, report) in reports.iter().enumerate() {
                info!(
                    "Rank {} GPU memory after KV cache allocation: total {:.2} GB, free {:.2} GB, used {:.2} GB",
                    rank,
                    report.total_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                    report.free_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                    report.used_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                );
            }

            if cache_config.mamba_cache_budget_bytes > 0 {
                let planned_total_slots =
                    cache_config.mamba_cache_budget_bytes / estimate.slot_bytes;
                if planned_total_slots > 0 {
                    mamba_slot_capacity = if scheduler_config.prefix_cache.enabled {
                        active_slot_target.min(planned_total_slots).max(1)
                    } else {
                        planned_total_slots
                    };
                    let prefix_budget_slots =
                        planned_total_slots.saturating_sub(mamba_slot_capacity);
                    mamba_prefix_capacity = if scheduler_config.prefix_cache.enabled {
                        prefix_budget_slots
                    } else {
                        0
                    };
                    if mamba_prefix_capacity == 0 && scheduler_config.prefix_cache.enabled {
                        warn!(
                            "Hybrid mamba prefix-state cache disabled because the planned mamba budget leaves no snapshot slots after active slots."
                        );
                    }
                } else {
                    warn!(
                        "Hybrid mamba planned budget is smaller than one slot; falling back to 1 active slot."
                    );
                    mamba_slot_capacity = 1;
                    mamba_prefix_capacity = Self::effective_mamba_prefix_capacity(
                        scheduler_config.prefix_cache.enabled,
                        mamba_slot_capacity,
                    );
                }

                let active_bytes = mamba_slot_capacity.saturating_mul(estimate.slot_bytes);
                let prefix_budget_bytes = cache_config
                    .mamba_cache_budget_bytes
                    .saturating_sub(active_bytes);
                let actual_prefix_bytes = mamba_prefix_capacity.saturating_mul(estimate.slot_bytes);

                info!(
                    "Hybrid mamba cache sizing: {} active slot(s), {} prefix snapshot slot(s), {:.2} MB/slot, {} GDN layer(s), planned mamba budget {:.2} GB, min free GPU memory after KV {:.2} GB",
                    mamba_slot_capacity,
                    mamba_prefix_capacity,
                    estimate.slot_bytes as f64 / 1024.0 / 1024.0,
                    estimate.num_gdn_layers,
                    cache_config.mamba_cache_budget_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                    min_free_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                );
                info!(
                    "Hybrid mamba memory split: active {:.2} GB, prefix snapshots {:.2} GB",
                    active_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                    actual_prefix_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                );
                info!(
                    "Hybrid mamba planned prefix snapshot budget: {:.2} GB",
                    prefix_budget_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
                );
            } else {
                warn!(
                    "Hybrid mamba budget was not reserved in the combined cache budget; using fallback active slot capacity {} and auto prefix-state capacity {}.",
                    mamba_slot_capacity,
                    mamba_prefix_capacity
                );
            }
        }

        for (pipeline, _) in pipelines.values_mut() {
            pipeline.preallocate_mamba_cache(mamba_slot_capacity)?;
            if pipeline.has_mtp() {
                pipeline
                    .preallocate_mtp_hidden_buffer(scheduler_config.max_num_parallel_reqs.max(8))?;
            }
            if pipeline.has_dflash() {
                let drafter = pipeline
                    .dflash_drafter
                    .as_ref()
                    .expect("has_dflash requires a loaded drafter");
                pipeline.preallocate_dflash_verify_buffers(
                    drafter.target_layer_ids(),
                    drafter.num_speculative_tokens + 1,
                )?;
            }
            pipeline.set_mamba_prefix_cache_capacity(mamba_prefix_capacity);
            #[cfg(all(feature = "cuda", feature = "graph"))]
            {
                // The scheduler cannot execute more than max_num_seqs, even
                // when cache planning reserves additional parallel capacity.
                // Capturing graphs for that unused capacity wastes substantial
                // GPU memory on hybrid models and can OOM during startup.
                let graph_batch_capacity = scheduler_config
                    .max_num_seqs
                    .min(mamba_slot_capacity)
                    .max(1);
                pipeline.clamp_graph_capture_batches(graph_batch_capacity);
                pipeline.clamp_mamba_graph_capture_batches(mamba_slot_capacity);
            }
        }

        let mut scheduler_config = scheduler_config;
        if require_mamba_prefix_snapshots && mamba_slot_capacity > 0 {
            scheduler_config.mamba_cache_capacity = Some(mamba_slot_capacity);
        }

        let num_threads: usize = pipelines.len();
        let (model_name, tokenizer, conversation, image_config) = {
            let (pipeline, _) = pipelines
                .values()
                .next()
                .expect("LLMEngine requires at least one pipeline");
            (
                pipeline.name().to_string(),
                pipeline.tokenizer.clone(),
                pipeline.conversation.clone(),
                pipeline.image_config.clone(),
            )
        };
        let engine = Arc::new(RwLock::new(Self {
            pipelines,
            scheduler: Scheduler::new(
                scheduler_config,
                cache_config,
                require_mamba_prefix_snapshots,
                prefill_chunk_size.unwrap_or(PREFILL_CHUNK_SIZE),
            ),
            seq_id: 0,
            cache_config: cache_config.clone(),
            config: config.clone(),
            group_id: 0,
            notify: notify.clone(),
            completion_records: HashMap::new(),
            sequence_groups: RwLock::new(VecDeque::new()),
            speculative_slots_reserved: false,
            multi_process,
            num_shards,
            waiting_tasks: Vec::new(),
            #[cfg(feature = "nccl")]
            daemon_manager: RwLock::new(daemon_manager),
            sync_notifies: HashMap::new(),
            senders: HashMap::new(),
            prefill_chunk_size,
            exit_flag: Arc::new(AtomicBool::new(false)),
            last_decoding_throughput_log_ms: 0,
            prompt_replay_candidates: Vec::new(),
            model_name,
            tokenizer,
            conversation,
            image_config,
            multiprocess_mtp_hidden: None,
            multiprocess_dflash_hiddens: None,
        }));
        {
            let mut e = engine.write();
            e.init_prompt_replay_candidates();
        }
        let engine_clone = engine.clone();

        let mut ranks = Vec::<usize>::new();
        for rank in 0..num_threads {
            ranks.push(rank);
        }

        #[cfg(feature = "nccl")]
        let is_master_rank = DaemonManager::is_master_rank();
        #[cfg(not(feature = "nccl"))]
        let _is_master_rank = true;
        #[cfg(any(feature = "metal", all(feature = "cuda", feature = "graph")))]
        let (graph_capture_tx, graph_capture_rx) = std::sync::mpsc::sync_channel(1);

        let _ = tokio::task::spawn_blocking(move || {
            tokio::runtime::Handle::current().block_on(async move {
                #[cfg(all(feature = "cuda", feature = "graph"))]
                {
                    if disable_cuda_graph {
                        tracing::warn!("CUDA graph capture disabled by --disable-cuda-graph");
                        let _ = graph_capture_tx.send(Ok(()));
                    } else {
                        let graph_capture_result = {
                            let mut e = engine.write();
                            e.graph_capture_all_pipelines()
                        };
                        let _ = graph_capture_tx.send(
                            graph_capture_result
                                .as_ref()
                                .map(|_| ())
                                .map_err(|e| format!("{e:?}")),
                        );
                        if graph_capture_result.is_err() {
                            return;
                        }
                    }
                }
                #[cfg(feature="metal")]
                {
                    let result=engine.read().warmup_metal();
                    let _=graph_capture_tx.send(result.as_ref().map(|_|()).map_err(|e|format!("{e:?}")));
                    if result.is_err(){return;}
                }
                #[cfg(feature = "nccl")]
                if multi_process && !is_master_rank {
                    Self::run_daemon_loop(engine);
                    return;
                }

                let weak = Arc::downgrade(&engine);
                drop(engine);
                loop {
                    notify.notified().await;
                    let Some(engine) = weak.upgrade() else { return };
                    if engine.read().exit_flag.load(Ordering::Relaxed) {
                        #[cfg(feature = "nccl")]
                        if multi_process {
                            engine.read().broadcast_shutdown();
                        }
                        break;
                    }
                    if holding_time > 0 {
                        tokio::time::sleep(tokio::time::Duration::from_millis(holding_time as u64)).await;
                    }

                    if !multi_process {
                        Self::sync_threaded_waiting_tasks_before_cycle(&engine);
                    }

                    let results = Self::generate_parallel(&engine, ranks.clone(), multi_process).await;

                    if results.is_empty() {
                        continue;
                    }
                    let result = &results[0];
                    if result.is_empty() {
                        continue;
                    }

                    //chat completion statistics
                    let cached_tokens_total = result
                        .values()
                        .filter_map(|(_, usage)| usage.prompt_tokens_details.as_ref())
                        .map(|details| details.cached_tokens)
                        .sum();
                    let reasoning_tokens_total = result
                        .values()
                        .filter_map(|(_, usage)| usage.completion_tokens_details.as_ref())
                        .map(|details| details.reasoning_tokens)
                        .sum();
                    let overall_usage = ChatCompletionUsageResponse {
                        request_id: "".to_string(),
                        created: 0,
                        completion_tokens: result.values()
                            .map(|(_, usage)| usage.completion_tokens)
                            .sum(),
                        prompt_tokens: result.values().map(|(_, usage)| usage.prompt_tokens).sum(),
                        total_tokens: result.values().map(|(_, usage)| usage.total_tokens).sum(),
                        prompt_time_costs: result
                            .values()
                            .map(|(_, usage)| usage.prompt_time_costs)
                            .max()
                            .unwrap_or(0),
                        completion_time_costs: result
                            .values()
                            .map(|(_, usage)| usage.completion_time_costs)
                            .max()
                            .unwrap_or(0),
                        prompt_tokens_details: (cached_tokens_total > 0)
                            .then_some(PromptTokensDetails {
                                cached_tokens: cached_tokens_total,
                            }),
                        completion_tokens_details: (reasoning_tokens_total > 0).then_some(
                            CompletionTokensDetails {
                                reasoning_tokens: reasoning_tokens_total,
                            },
                        ),
                    };

                    let prompt_tps : f32 = result.values().map(|(_, usage)| {
                        //time costs in milliseconds
                        usage.prompt_tokens as f32  * 1000f32 / f32::max(usage.prompt_time_costs as f32, 1f32)
                    }).sum::<f32>() / result.len() as f32;

                    let decode_tps : f32 = result.values().map(|(_, usage)| {
                        //time costs in milliseconds
                        usage.completion_tokens as f32  * 1000f32 / f32::max(usage.completion_time_costs as f32, 1f32)
                    }).sum::<f32>() / result.len() as f32;

                    println!(
                        "\r\n [{} requests] Prefilling: {} prompt tokens processed (avg tps {:.02} tokens/s, throughput {:.02} tokens/s)",
                        result.len(),
                        overall_usage.prompt_tokens,
                        prompt_tps,
                        prompt_tps * result.len() as f32,
                    );
                    println!(
                        "\r\n [{} requests] Decoding: {} tokens processed (avg tps {:.02} tokens/s, throughput {:.02} tokens/s)",
                        result.len(),
                        overall_usage.completion_tokens,
                        decode_tps,
                        decode_tps * result.len() as f32,
                    );
                }

            });
        });

        #[cfg(any(feature = "metal", all(feature = "cuda", feature = "graph")))]
        match graph_capture_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => candle_core::bail!("Model warmup failed: {err}"),
            Err(err) => candle_core::bail!(
                "Failed to receive model warmup result from engine worker thread: {}",
                err
            ),
        }

        Ok(engine_clone)
    }

    fn move_waiting_tasks_to_scheduler(&mut self) {
        for task in std::mem::take(&mut self.waiting_tasks) {
            let sender = self
                .senders
                .remove(&task.request_id)
                .flatten()
                .map(|sender| (*sender).clone());
            if sender.as_ref().is_some_and(|s| s.is_closed()) {
                warn!(
                    "Dropping disconnected streaming request {} before scheduling",
                    task.request_id
                );
                continue;
            }
            let mut seq_group = self.create_sequence_group(
                task.seq_id,
                task.group_id,
                &task.prompt,
                task.images,
                &task.request_id,
                task.created,
                &task.sampling_params,
                task.use_logprobs,
                task.is_embedding,
                task.encoding_format,
                task.embedding_type,
                task.tools,
                task.tool_choice,
                sender,
                task.include_usage,
            );
            if task.prefilled_reasoning_end.is_some() {
                seq_group.active_reasoning_end = task.prefilled_reasoning_end;
            }
            if let Some(replay_ids) = self.match_prompt_replay_candidate(&task.prompt) {
                seq_group.prompt_replay_token_ids = Some(replay_ids);
            }
            tracing::debug!("Main process: add_sequence to group {}", task.group_id);
            self.scheduler.add_sequence(seq_group);
        }
    }

    pub fn get_pipeline(&self, rank: usize) -> Option<&(Box<DefaultPipeline>, CacheEngine)> {
        self.pipelines.get(&rank)
    }

    pub fn get_mut_pipeline(
        &mut self,
        rank: usize,
    ) -> Option<&mut (Box<DefaultPipeline>, CacheEngine)> {
        self.pipelines.get_mut(&rank)
    }

    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    pub fn conversation(&self) -> DefaultConversation {
        self.conversation.clone()
    }

    pub fn image_config(&self) -> Option<ImageProcessConfig> {
        self.image_config.clone()
    }

    /// Build prompt-replay candidates from the chat template.  Each candidate
    /// is a token-ID suffix (e.g. the IDs for `<think>\n`) that the template
    /// appends after the assistant header when `add_generation_prompt` is true.
    ///
    /// At request time, if the encoded prompt ends with one of these suffixes
    /// the matching IDs are stored on the `SequenceGroup` and replayed through
    /// the streaming tool parser before the first real decoded token, so the
    /// parser naturally enters reasoning mode.
    pub fn build_prompt_replay_candidates(
        tokenizer: &tokenizers::Tokenizer,
        conversation: &crate::openai::conversation::default_conversation::DefaultConversation,
        tools: &Vec<crate::tools::Tool>,
    ) -> Vec<Vec<u32>> {
        let mut replay_conversation = conversation.clone();
        replay_conversation.clear_message();
        replay_conversation.append_template_message(crate::openai::conversation::Message {
            role: "user".to_string(),
            content: "__CANDLE_VLLM_REPLAY_PROBE__".to_string(),
            num_images: 0,
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
        });

        let mut candidates = Vec::new();

        for enable_thinking in [true, false] {
            let rendered = match replay_conversation.apply_chat_template(
                true,
                enable_thinking,
                tools,
            ) {
                Ok(r) => r,
                Err(err) => {
                    tracing::debug!(
                        "Prompt replay candidate skipped: apply_chat_template(add_generation_prompt=true, enable_thinking={}) failed: {:?}",
                        enable_thinking,
                        err
                    );
                    continue;
                }
            };
            let Some(replay_suffix) = replay_conversation.generation_prompt_replay_suffix(
                enable_thinking,
                tools,
                &rendered,
            ) else {
                tracing::debug!(
                    "Prompt replay candidate skipped: no replay suffix extracted for enable_thinking={}",
                    enable_thinking
                );
                continue;
            };
            let encoding = match tokenizer.encode(replay_suffix.as_str(), true) {
                Ok(enc) => enc,
                Err(err) => {
                    tracing::warn!(
                        "Prompt replay candidate skipped: tokenizer.encode failed for suffix {:?}: {:?}",
                        replay_suffix,
                        err
                    );
                    continue;
                }
            };
            let ids = encoding.get_ids().to_vec();
            if let Some(replay_ids) = Self::trim_prompt_replay_prefix(&ids, tokenizer) {
                tracing::info!(
                    "Missing suffix detected {:?} -> {:?}",
                    replay_suffix,
                    replay_ids
                );
                candidates.push(replay_ids);
            } else {
                tracing::warn!(
                    "Prompt replay suffix extracted but no reasoning-start token was recognized in {:?} -> {:?}. Replay detection disabled for this suffix.",
                    replay_suffix,
                    ids
                );
            }
        }

        candidates.sort_by_key(|ids| std::cmp::Reverse(ids.len()));
        candidates.dedup();
        candidates
    }

    fn trim_prompt_replay_prefix(
        replay_ids: &[u32],
        tokenizer: &tokenizers::Tokenizer,
    ) -> Option<Vec<u32>> {
        let mut reasoning_start_ids = std::collections::HashSet::new();
        for &(start, _) in crate::tools::stream_parser::reasoning_markers() {
            for add_special_tokens in [true, false] {
                if let Ok(encoding) = tokenizer.encode(start, add_special_tokens) {
                    let ids = encoding.get_ids();
                    if ids.len() == 1 {
                        reasoning_start_ids.insert(ids[0]);
                    }
                }
            }
            if let Some(id) = tokenizer.get_vocab(true).get(start).copied() {
                reasoning_start_ids.insert(id);
            }
        }

        tracing::debug!(
            "Prompt replay trim candidates: replay_ids={:?}, reasoning_start_ids={:?}",
            replay_ids,
            reasoning_start_ids
        );

        let start_idx = replay_ids
            .iter()
            .position(|token_id| reasoning_start_ids.contains(token_id))?;
        Some(replay_ids[start_idx..].to_vec())
    }

    /// Check if the prompt token IDs end with one of the replay candidates.
    pub fn match_prompt_replay_candidate(&self, prompt_token_ids: &[u32]) -> Option<Vec<u32>> {
        self.prompt_replay_candidates
            .iter()
            .find(|candidate| prompt_token_ids.ends_with(candidate.as_slice()))
            .cloned()
    }

    /// Initialize prompt replay candidates from the primary pipeline's
    /// tokenizer and conversation template.  Called once after engine creation.
    pub fn init_prompt_replay_candidates(&mut self) {
        let Some((pipeline, _)) = self.get_pipeline(0) else {
            return;
        };
        let tokenizer = pipeline.tokenizer().clone();
        let conversation = pipeline.conversation.clone();
        let candidates =
            Self::build_prompt_replay_candidates(&tokenizer, &conversation, &Vec::new());
        if !candidates.is_empty() {
            tracing::info!(
                "Initialized {} prompt replay candidate(s)",
                candidates.len()
            );
        } else {
            tracing::warn!(
                "Initialized 0 prompt replay candidates; missing-suffix replay is disabled for the current tokenizer/chat template"
            );
        }
        self.prompt_replay_candidates = candidates;
    }

    #[cfg(feature = "flashinfer")]
    fn flashinfer_kv_params_for_rank(&self, rank: usize) -> Result<Option<FlashInferKvParams>> {
        if !self.config.uses_flashinfer(self.num_shards)
            || attention_rs::get_turboquant_mode().is_some()
        {
            return Ok(None);
        }
        let (_, cache_engine) = self
            .get_pipeline(rank)
            .ok_or_else(|| candle_core::Error::msg(format!("missing pipeline for rank {rank}")))?;
        let kv_cache = cache_engine.get_kv_cache();
        if kv_cache.is_empty() {
            return Ok(None);
        }

        let (k_cache, _) = &kv_cache[0];
        let (_, page_size, num_kv_heads, head_dim) = k_cache.dims4()?;
        let is_mla = self.config.is_mla();
        Ok(Some(FlashInferKvParams {
            sliding_window: self.config.sliding_window,
            kv_dtype: k_cache.dtype(),
            out_dtype: self
                .get_pipeline(rank)
                .map(|(pipeline, _)| pipeline.dtype)
                .unwrap_or(k_cache.dtype()),
            page_size,
            num_kv_heads,
            head_dim,
            num_qo_heads: if is_mla {
                self.config.num_attention_heads
            } else {
                self.config.num_attention_heads / self.num_shards
            },
        }))
    }

    #[cfg(feature = "flashinfer")]
    fn ensure_flashinfer_decode_plan(
        &self,
        rank: usize,
        device: &candle_core::Device,
        input_batch: usize,
        metadata: &mut InputMetadata,
    ) -> Result<()> {
        let Some(fm) = metadata.flashinfer_metadata.as_mut() else {
            return Ok(());
        };
        let Some(params) = self.flashinfer_kv_params_for_rank(rank)? else {
            return Ok(());
        };
        if metadata.is_mla {
            if fm.mla_decode_plan_info.is_some() {
                return Ok(());
            }
            fm.mla_decode_plan_info = Some(attention_rs::mla::mla_decode_plan(
                device,
                params.kv_dtype,
                &fm.indptr_host,
                input_batch,
                params.num_qo_heads,
                params.page_size,
                fm.use_cuda_graph,
            )?);
        } else {
            if fm.decode_plan_info.is_some() {
                return Ok(());
            }
            fm.decode_plan_info = Some(attention_rs::flashinfer::decode_plan(
                device,
                params.kv_dtype,
                params.out_dtype,
                &fm.indptr_host,
                fm.last_len_host.as_deref(),
                fm.kv_len_arr_host.as_deref(),
                input_batch,
                params.num_qo_heads,
                params.num_kv_heads,
                params.head_dim,
                params.page_size,
                fm.use_cuda_graph,
            )?);
        }
        Ok(())
    }

    /// Layer-collecting DFlash anchor forwards are eager model calls. They
    /// cannot consume the decode CUDA-graph metadata produced for the normal
    /// path, so give them a regular FlashInfer decode plan explicitly.
    #[cfg(feature = "flashinfer")]
    fn ensure_dflash_anchor_decode_plan(
        &self,
        rank: usize,
        device: &candle_core::Device,
        input_batch: usize,
        metadata: &mut InputMetadata,
    ) -> Result<()> {
        if let Some(fm) = metadata.flashinfer_metadata.as_mut() {
            fm.use_cuda_graph = false;
            fm.decode_plan_info = None;
            fm.mla_decode_plan_info = None;
        }
        self.ensure_flashinfer_decode_plan(rank, device, input_batch, metadata)
    }

    pub fn generate_once(
        engine: Arc<RwLock<Self>>,
        rank: usize,
        multi_process: bool,
    ) -> Result<HashMap<String, (Vec<ChatChoice>, ChatCompletionUsageResponse)>> {
        if multi_process {
            #[cfg(feature = "nccl")]
            {
                return Self::generate_once_multiprocess(engine, rank);
            }
        }
        Self::generate_once_threaded(engine, rank)
    }
}

impl LLMEngine {
    fn execute_scheduler_ops(
        &mut self,
        scheduler_output: &SchedulerOutput,
        rank: usize,
    ) -> Result<()> {
        let result = {
            let cache_engine = Box::new(&mut self.get_mut_pipeline(rank).unwrap().1);
            (|| -> Result<()> {
                if !scheduler_output.blocks_to_swap_in.is_empty() {
                    cache_engine.swap_in(scheduler_output.blocks_to_swap_in.clone())?;
                }
                if !scheduler_output.blocks_to_swap_out.is_empty() {
                    cache_engine.swap_out(scheduler_output.blocks_to_swap_out.clone())?;
                }
                if !scheduler_output.blocks_to_copy.is_empty() {
                    cache_engine.copy(scheduler_output.blocks_to_copy.clone())?;
                }
                Ok(())
            })()
        };

        match result {
            Ok(()) => {
                for group_id in &scheduler_output.swap_in_groups {
                    self.scheduler.block_engine.finalize_swap_in(*group_id);
                }
                for group_id in &scheduler_output.swap_out_groups {
                    self.scheduler.block_engine.finalize_swap_out(*group_id);
                }
                Ok(())
            }
            Err(err) => {
                for group_id in &scheduler_output.swap_in_groups {
                    self.scheduler.block_engine.rollback_swap_in(*group_id);
                }
                for group_id in &scheduler_output.swap_out_groups {
                    self.scheduler.block_engine.rollback_swap_out(*group_id);
                }
                self.scheduler
                    .rollback_swap_in_groups(&scheduler_output.swap_in_groups);
                self.scheduler
                    .rollback_swap_out_groups(&scheduler_output.swap_out_groups);
                Err(err)
            }
        }
    }

    #[allow(unused)]
    fn bind_rank_to_thread(&self, rank: usize) {
        #[cfg(feature = "cuda")]
        {
            debug!("Start processing...");
            let (pipeline, _) = self.get_pipeline(rank).unwrap();
            let device = pipeline.device();
            let _ = device.as_cuda_device().unwrap().bind_to_thread();
        }
    }

    fn has_unfinished_sequences(&self) -> bool {
        self.scheduler.has_unfinished_sequences()
    }

    fn count_text_tokens(pipeline: &DefaultPipeline, text: &str) -> usize {
        if text.is_empty() {
            return 0;
        }
        pipeline
            .tokenizer()
            .encode(text, false)
            .map(|encoding| encoding.get_ids().len())
            .unwrap_or(0)
    }

    fn reasoning_token_count_for_sequence(
        &self,
        pipeline: &DefaultPipeline,
        group: &SequenceGroup,
        seq: &Arc<Sequence>,
    ) -> usize {
        let outputs = seq.deref().get_output_tokens();
        if outputs.is_empty() {
            return 0;
        }

        let raw_output = outputs.iter().map(|x| x.bytes.as_str()).collect::<String>();
        if let Some((reasoning, _)) = extract_reasoning_content(&raw_output) {
            return Self::count_text_tokens(pipeline, &reasoning);
        }

        let should_parse_tools = group.sampling_params.mcp_mode.is_some();
        if !(crate::stream_as_reasoning_content() && should_parse_tools) {
            return 0;
        }

        let mut parser = StreamToolParser::new_with_config(
            &pipeline.tool_model_type,
            pipeline.tool_parser_model_id.clone(),
            pipeline.tool_config.clone(),
            group.tools.clone(),
            pipeline.enforce_parser.clone(),
        );
        if group.active_reasoning_end.is_some() {
            parser.set_initial_reasoning_end_marker(group.active_reasoning_end.clone());
        }
        parser.set_detect_tools_in_reasoning(true);

        let mut reasoning_text = String::new();
        for output in outputs {
            let was_in_reasoning = parser.in_reasoning();
            match futures::executor::block_on(parser.process_token(output.token, &output.bytes)) {
                StreamResult::Content(text) | StreamResult::FlushBuffer(text) => {
                    if was_in_reasoning {
                        reasoning_text.push_str(&strip_reasoning_markers(&text));
                    }
                }
                StreamResult::Buffering | StreamResult::ToolCalls(_) => {}
            }
        }

        Self::count_text_tokens(pipeline, &reasoning_text)
    }

    #[cfg(feature = "nccl")]
    fn broadcast_mamba_prefix_capture(&self, seq_id: usize, hash: u64, preserve: bool) -> bool {
        if !self.multi_process {
            return true;
        }
        let mut dm = self.daemon_manager.write();
        let dm = match dm.as_mut() {
            Some(d) => d,
            None => return true,
        };
        if dm
            .send_message(&MessageType::MambaPrefixCapture {
                seq_id,
                hash,
                preserve,
            })
            .is_err()
        {
            return false;
        }
        match dm.receive_from_daemons() {
            Ok(responses) => responses
                .iter()
                .all(|r| matches!(r, MessageType::MambaPrefixCaptureResponse(true))),
            Err(_) => false,
        }
    }

    #[cfg(not(feature = "nccl"))]
    fn broadcast_mamba_prefix_capture(&self, _seq_id: usize, _hash: u64, _preserve: bool) -> bool {
        true
    }

    #[cfg(feature = "nccl")]
    fn broadcast_mamba_prefix_has(&self, hash: u64) -> bool {
        if !self.multi_process {
            return true;
        }
        let mut dm = self.daemon_manager.write();
        let dm = match dm.as_mut() {
            Some(d) => d,
            None => return true,
        };
        if dm.send_message(&MessageType::MambaPrefixHas(hash)).is_err() {
            return false;
        }
        match dm.receive_from_daemons() {
            Ok(responses) => responses
                .iter()
                .all(|r| matches!(r, MessageType::MambaPrefixHasResponse(true))),
            Err(_) => false,
        }
    }

    #[cfg(not(feature = "nccl"))]
    fn broadcast_mamba_prefix_has(&self, _hash: u64) -> bool {
        true
    }

    #[cfg(feature = "nccl")]
    fn broadcast_mamba_prefix_restore(&self, seq_id: usize, hash: u64) -> bool {
        if !self.multi_process {
            return true;
        }
        let mut dm = self.daemon_manager.write();
        let dm = match dm.as_mut() {
            Some(d) => d,
            None => return true,
        };
        if dm
            .send_message(&MessageType::MambaPrefixRestore { seq_id, hash })
            .is_err()
        {
            return false;
        }
        match dm.receive_from_daemons() {
            Ok(responses) => responses
                .iter()
                .all(|r| matches!(r, MessageType::MambaPrefixRestoreResponse(true))),
            Err(_) => false,
        }
    }

    #[cfg(not(feature = "nccl"))]
    fn broadcast_mamba_prefix_restore(&self, _seq_id: usize, _hash: u64) -> bool {
        true
    }

    fn validate_mamba_prefix_hashes_before_schedule(&mut self, rank: usize) {
        if !self
            .scheduler
            .block_engine
            .requires_mamba_prefix_snapshots()
        {
            return;
        }
        if !self.scheduler.has_waiting_sequences() {
            return;
        }
        let hashes: Vec<u64> = self
            .scheduler
            .block_engine
            .valid_mamba_prefix_hashes()
            .iter()
            .copied()
            .collect();
        if hashes.is_empty() {
            return;
        }
        let mut stale = Vec::new();
        if let Some((ref pipeline, _)) = self.get_pipeline(rank) {
            for hash in &hashes {
                match pipeline.has_mamba_prefix_state(*hash) {
                    Ok(false) => stale.push(*hash),
                    Err(_) => stale.push(*hash),
                    Ok(true) => {
                        if !self.broadcast_mamba_prefix_has(*hash) {
                            stale.push(*hash);
                        }
                    }
                }
            }
        }
        if !stale.is_empty() {
            self.scheduler
                .block_engine
                .invalidate_mamba_prefix_hashes(&stale);
        }
    }

    fn schedule_current_batch(&mut self, rank: usize) -> Result<()> {
        self.validate_mamba_prefix_hashes_before_schedule(rank);
        let scheduler_outputs = self.scheduler.schedule();
        let pending_runner_releases = self.scheduler.take_pending_runner_releases();
        self.release_sequence_states(&pending_runner_releases);
        if !scheduler_outputs.ignored_seq_groups.is_empty() {
            for group in scheduler_outputs.ignored_seq_groups.iter() {
                self.finish_request_with_error(group);
                if let Some(sender) = &group.sender {
                    let _ = sender.try_send(ChatResponse::ModelError(
                        candle_core::Error::msg("Ignored sequence group: allocation impossible")
                            .to_string(),
                    ));
                }
            }
        }
        let is_multiprocess = self.multi_process;
        if !is_multiprocess {
            let downgraded = self.validate_scheduled_prompt_mamba_prefix_states(
                &scheduler_outputs.scheduled,
                rank,
            )?;
            if downgraded > 0 {
                warn!(
                    "Prefill fallback: {} sequence(s) downgraded to full prefill due to missing mamba snapshots.",
                    downgraded
                );
            }
        }
        self.execute_scheduler_ops(&scheduler_outputs, rank)?;
        self.speculative_slots_reserved = false;
        if let Some((pipeline, _)) = self.get_pipeline(rank) {
            if (pipeline.has_mtp() || pipeline.has_dflash())
                && scheduler_outputs.scheduled.len() == 1
            {
                let group = scheduler_outputs.scheduled.front().unwrap();
                let seq = Self::primary_sequence(group);
                if !seq.deref().is_prompt() {
                    let extra_tokens = if pipeline.has_dflash() {
                        pipeline
                            .dflash_drafter
                            .as_ref()
                            .expect("has_dflash requires a loaded drafter")
                            .num_speculative_tokens
                            + 1
                    } else {
                        pipeline.mtp_num_speculative + 1
                    };
                    self.speculative_slots_reserved = self
                        .scheduler
                        .block_engine
                        .reserve_additional_token_slots_for_seq(&seq, extra_tokens);
                }
            }
        }
        let mut groups = self.sequence_groups.write();
        *groups = match Arc::try_unwrap(scheduler_outputs.scheduled) {
            Ok(deq) => deq,
            Err(arc_deq) => (*arc_deq).clone(),
        };
        Ok(())
    }

    fn current_scheduled_groups(&self) -> VecDeque<Arc<SequenceGroup>> {
        self.sequence_groups.read().clone()
    }

    fn clear_current_scheduled_groups(&self) {
        self.sequence_groups.write().clear();
    }

    fn finish_request_with_error(&mut self, group: &SequenceGroup) {
        if let Some((pipeline, _)) = self.get_pipeline(0) {
            pipeline.stream_decoders.write().remove(&group.group_id);
        }
        // No completion record signals failure to synchronous callers.
        if let Some(Some(notify)) = self.sync_notifies.remove(&group.request_id) {
            notify.notify_one();
        }
    }

    fn fail_current_scheduled_groups(&mut self, err: &candle_core::Error) {
        let scheduled = self.sequence_groups.read().clone();
        if scheduled.is_empty() {
            return;
        }

        let message = format!("Generation failed: {err:?}");
        let seq_ids = scheduled
            .iter()
            .map(|group| Self::primary_sequence(group).deref().get_id())
            .collect::<Vec<_>>();

        for group in &scheduled {
            self.finish_request_with_error(group);
            if let Some(sender) = &group.sender {
                let _ = sender.try_send(ChatResponse::ModelError(message.clone()));
                let _ = sender.try_send(ChatResponse::Done);
            }
        }

        let aborted = self.scheduler.abort_sequences(&seq_ids);
        self.release_sequence_states(&aborted);
        warn!(
            "Aborted {} scheduled sequence(s) after generation failure: {:?}",
            aborted.len(),
            aborted
        );
        self.sequence_groups.write().clear();
    }

    fn compute_mtp_slot_mappings(
        block_table: &[u32],
        seq_len: usize,
        num_tokens: usize,
        block_size: usize,
    ) -> Result<Vec<i64>> {
        let mut slots = Vec::with_capacity(num_tokens);
        for i in 0..num_tokens {
            let pos = seq_len + i;
            let block_idx = pos / block_size;
            let block_offset = pos % block_size;
            let Some(&physical_block) = block_table.get(block_idx) else {
                candle_core::bail!(
                    "MTP verify missing KV block: block_idx {} >= block_table.len() {}",
                    block_idx,
                    block_table.len()
                );
            };
            slots.push(physical_block as i64 * block_size as i64 + block_offset as i64);
        }
        Ok(slots)
    }

    fn build_mtp_metadata(
        &self,
        rank: usize,
        device: &candle_core::Device,
        seq_id: usize,
        seq_len: usize,
        block_table: &[u32],
        slot_mappings: Vec<i64>,
        q_len: usize,
    ) -> Result<InputMetadata> {
        let total_kv_len = (seq_len + q_len) as u32;
        let mamba_slot_mapping = self.prepare_mamba_slot_mapping(&[seq_id], false, rank, device)?;

        #[cfg(feature = "flashinfer")]
        let flashinfer_metadata = if let Some(params) = self.flashinfer_kv_params_for_rank(rank)? {
            let num_pages = (total_kv_len as usize).div_ceil(params.page_size);
            if num_pages > block_table.len() {
                candle_core::bail!(
                    "MTP verify needs {} KV pages for {} tokens, but only {} pages are allocated",
                    num_pages,
                    total_kv_len,
                    block_table.len()
                );
            }
            let indptr_host = vec![0u32, num_pages as u32];
            let indices_vec = block_table[..num_pages].to_vec();
            let last_page_tokens = if total_kv_len == 0 {
                0
            } else {
                (total_kv_len as usize - 1) % params.page_size + 1
            };
            let last_len_host = vec![last_page_tokens as u32];
            let kv_len_arr_host = vec![total_kv_len];
            let q_cu_seqlens_host = vec![0u32, q_len as u32];
            #[cfg(all(feature = "cuda", feature = "graph"))]
            let use_cuda_graph = self
                .get_pipeline(rank)
                .map(|(pipeline, _)| pipeline.is_mtp_graph_captured(q_len))
                .unwrap_or(false);
            #[cfg(not(all(feature = "cuda", feature = "graph")))]
            let use_cuda_graph = false;
            let prefill_plan_info = if use_cuda_graph {
                None
            } else {
                Some(attention_rs::flashinfer::prefill_plan(
                    device,
                    &q_cu_seqlens_host,
                    &indptr_host,
                    &kv_len_arr_host,
                    q_len as u32,
                    1,
                    params.num_qo_heads,
                    params.num_kv_heads,
                    params.head_dim,
                    params.page_size,
                    params.out_dtype,
                    params.prefill_window(&kv_len_arr_host),
                    Some(params.kv_dtype),
                    false,
                )?)
            };

            Some(attention_rs::FlashInferMetadata {
                indptr: Tensor::from_vec(indptr_host.clone(), (2,), device)?,
                indptr_host,
                indices: Tensor::from_vec(indices_vec, (num_pages,), device)?,
                last_len: Tensor::from_vec(last_len_host.clone(), (1,), device)?,
                last_len_host: Some(last_len_host),
                kv_len_arr_host: Some(kv_len_arr_host),
                total_num_rows: Some(q_len as u32),
                batch_indices: Some(Tensor::zeros((q_len,), candle_core::DType::U32, device)?),
                positions: Some(Tensor::from_vec(
                    (seq_len as u32..total_kv_len).collect::<Vec<_>>(),
                    (q_len,),
                    device,
                )?),
                use_cuda_graph,
                decode_plan_info: None,
                prefill_plan_info,
                mla_decode_plan_info: None,
                mla_prefill_plan_info: None,
            })
        } else {
            None
        };
        #[cfg(not(feature = "flashinfer"))]
        let flashinfer_metadata = None;

        Ok(InputMetadata {
            is_prefill: true,
            is_mla: self.config.is_mla(),
            sequence_ids: Some(vec![seq_id]),
            mamba_slot_mapping,
            slot_mapping: Tensor::from_vec(slot_mappings, (q_len,), device)?,
            block_tables: Some(Tensor::from_vec(
                block_table.to_vec(),
                (1, block_table.len()),
                device,
            )?),
            block_tables_host: Some(vec![block_table.to_vec()]),
            context_lens_host: Some(vec![total_kv_len]),
            context_lens: Some(Tensor::from_vec(vec![total_kv_len], (1,), device)?),
            cu_seqlens_q: Some(Tensor::from_vec(vec![0u32, q_len as u32], (2,), device)?),
            cu_seqlens_k: Some(Tensor::from_vec(vec![0u32, total_kv_len], (2,), device)?),
            max_seqlen_q: q_len,
            max_seqlen_k: seq_len + q_len,
            max_context_len: seq_len + q_len,
            seqlens: None,
            flashinfer_metadata,
            is_mtp_verify: true,
        })
    }

    fn append_dflash_context(
        pipeline: &DefaultPipeline,
        metadata: &InputMetadata,
        layer_hiddens: &[Tensor],
    ) -> Result<()> {
        let drafter = pipeline
            .dflash_drafter
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("missing DFlash2 drafter"))?;
        let sequence_ids = metadata.sequence_ids.as_ref().ok_or_else(|| {
            candle_core::Error::msg("DFlash2 prompt metadata has no sequence ids")
        })?;
        if !metadata.is_prefill {
            let projected = drafter.project_layer_hiddens(layer_hiddens)?;
            for (i, &id) in sequence_ids.iter().enumerate() {
                drafter.append_context(id, &projected.narrow(0, i, 1)?)?;
            }
            return Ok(());
        }
        let seqlens = metadata.seqlens.as_ref().ok_or_else(|| {
            candle_core::Error::msg("DFlash2 prompt metadata has no sequence lengths")
        })?;
        if sequence_ids.len() != seqlens.len() {
            candle_core::bail!(
                "DFlash2 prompt metadata has {} sequence ids but {} sequence lengths",
                sequence_ids.len(),
                seqlens.len()
            );
        }
        // Candle-vllm packs prompt rows and stores cumulative query ends.
        // Keep only the suffix the draft can attend to, including chunked prefill.
        let rows = layer_hiddens
            .first()
            .ok_or_else(|| candle_core::Error::msg("Missing DFlash2 prompt taps"))?
            .dim(0)?;
        let spans = dflash_prompt_spans(seqlens, rows, drafter.context_window())?;
        for (&seq_id, (start, len)) in sequence_ids.iter().zip(spans) {
            let taps = layer_hiddens
                .iter()
                .map(|h| h.narrow(0, start, len))
                .collect::<Result<Vec<_>>>()?;
            drafter.append_context(seq_id, &drafter.project_layer_hiddens(&taps)?)?;
        }
        Ok(())
    }

    fn verify_dflash_block(
        &self,
        rank: usize,
        id: usize,
        start: usize,
        ids: &[u32],
        table: &[u32],
    ) -> Result<(Tensor, Tensor)> {
        let (pipeline, cache) = self.get_pipeline(rank).ok_or_else(|| {
            candle_core::Error::msg(format!("Missing DFlash2 pipeline for rank {rank}"))
        })?;
        let device = pipeline.device();
        let width = ids.len();
        let slots =
            Self::compute_mtp_slot_mappings(table, start, width, self.cache_config.block_size)?;
        let positions = Tensor::arange(start as i64, (start + width) as i64, device)?;
        let mut metadata = self.build_mtp_metadata(rank, device, id, start, table, slots, width)?;
        metadata.seqlens = Some(vec![width as u32]);
        pipeline.verify_existing_anchor(
            id,
            start,
            ids,
            &positions,
            &metadata,
            Some(&cache.get_kv_cache()),
        )
    }

    // Prefill (or the preceding verify) has already sampled the last token.
    // Its KV row has not been written yet. Verify it and the proposals in one pass.
    fn try_dflash_block(
        &self,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
    ) -> Result<Option<BatchExecution>> {
        if !self.speculative_slots_reserved || scheduled.len() != 1 || scheduled[0].is_embedding {
            return Ok(None);
        }
        let group = &scheduled[0];
        let p = &group.sampling_params;
        // History-dependent penalties need the committed history at each position.
        if p.mcp_mode.is_some() || p.frequency_penalty != 0. || p.presence_penalty != 0. {
            return Ok(None);
        }
        let (pipeline, _) = self.get_pipeline(rank).ok_or_else(|| {
            candle_core::Error::msg(format!("Missing DFlash2 pipeline for rank {rank}"))
        })?;
        if !pipeline.uses_existing_anchor() {
            return Ok(None);
        }
        let draft = pipeline.dflash_drafter.as_ref().unwrap();
        let seq = Self::primary_sequence(group);
        let (id, start, anchor, generated) = {
            let seq = seq.deref();
            if seq.is_prompt() {
                return Ok(None);
            }
            (
                seq.get_id(),
                seq.get_len()
                    .checked_sub(1)
                    .ok_or_else(|| candle_core::Error::msg("Missing DFlash2 anchor token"))?,
                seq.get_last_token_id(),
                seq.get_len().saturating_sub(seq.get_prompt_len()),
            )
        };
        if draft.disabled(id) || draft.probe(id) {
            return Ok(None);
        }
        let Some(context) = draft.build_draft_context(id)? else {
            return Ok(None);
        };
        let table = self
            .scheduler
            .block_engine
            .block_tables
            .get(&id)
            .ok_or_else(|| candle_core::Error::msg("Missing DFlash2 block table"))?
            .iter()
            .map(|b| b.deref_mut().block_id as u32)
            .collect::<Vec<_>>();
        let device = pipeline.device();
        let timer = std::time::Instant::now();
        let _mode = set_linear_is_prefill(false);
        #[cfg(feature = "nccl")]
        if self.multi_process && self.num_shards > 1 {
            self.send_dflash(MessageType::RunDFlashDraft { seq_id: id, anchor })?;
        }
        let proposals = pipeline.dflash_draft_tokens(id, &context, anchor)?;
        if proposals.is_empty() {
            candle_core::bail!("DFlash2 produced no proposals");
        }
        let draft_us = timer.elapsed().as_micros();
        let mut ids = vec![anchor];
        ids.extend_from_slice(&proposals);
        #[cfg(feature = "nccl")]
        if self.multi_process && self.num_shards > 1 {
            self.send_dflash(MessageType::VerifyDFlashBlock {
                seq_id: id,
                start,
                ids: ids.clone(),
                table: table.clone(),
            })?;
        }
        let (logits, projected) = self.verify_dflash_block(rank, id, start, &ids, &table)?;
        if draft.profile {
            device.synchronize()?;
        }
        let verify_us = timer.elapsed().as_micros() - draft_us;
        let result = pipeline.sample_verified_block(&logits, group, &proposals)?;
        #[cfg(feature = "nccl")]
        if self.multi_process && self.num_shards > 1 {
            self.send_dflash(MessageType::CommitDFlashBlock {
                seq_id: id,
                accepted: result.num_accepted,
            })?;
        }
        pipeline.commit_dflash_block(id, &projected, result.num_accepted)?;
        let mut output = result.accepted_tokens.clone();
        output.push(result.continuation_token);
        output.truncate(p.max_tokens.saturating_sub(generated));
        let results = pipeline.tokens_to_results(&output, scheduled)?;
        let elapsed = timer.elapsed().as_micros();
        if draft.trace {
            info!(
                "DFlash2 seq={id} proposed={} accepted={} draft={draft_us}us verify={verify_us}us step={elapsed}us",
                proposals.len(), result.num_accepted
            );
        }
        draft.record_step(
            id,
            &result,
            results.len(),
            draft_us,
            verify_us,
            Some(elapsed),
        );
        crate::openai::models::qwen3_5_mtp::record_dflash_step(
            proposals.len(),
            result.num_accepted,
            results.len(),
        );
        Ok(Some(BatchExecution {
            logits,
            is_prompt: false,
            is_embedding: false,
            model_name: pipeline.name().to_string(),
            mtp_results: Some(results),
        }))
    }

    fn execute_scheduled_batch(
        engine: &Arc<RwLock<Self>>,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
    ) -> Result<BatchExecution> {
        if let Some(batch) = engine.read().try_dflash_block(scheduled, rank)? {
            return Ok(batch);
        }
        let (
            pipeline_entry,
            tokens,
            positions,
            metadata,
            images,
            is_embedding,
            model_name,
            spec_context,
            use_dflash,
        ) = {
            let mut guard = engine.write();
            let is_embedding = scheduled[0].is_embedding;
            let is_prompt_request = Self::primary_sequence(&scheduled[0]).deref().is_prompt();

            if is_prompt_request {
                guard.restore_mamba_prefix_states_for_prompt(scheduled, rank)?;
            }

            let (pipeline, _) = guard.get_pipeline(rank).unwrap();
            let device = pipeline.device();
            let model_name = pipeline.name().to_string();
            let use_dflash = guard.speculative_slots_reserved
                && pipeline.has_dflash()
                && !pipeline.uses_existing_anchor()
                && !is_prompt_request
                && !is_embedding
                && scheduled.len() == 1
                && scheduled[0].sampling_params.mcp_mode.is_none();
            let use_mtp = guard.speculative_slots_reserved
                && !use_dflash
                && pipeline.has_mtp()
                && !is_prompt_request
                && !is_embedding
                && scheduled.len() == 1
                && scheduled[0].sampling_params.mcp_mode.is_none();
            #[cfg_attr(not(feature = "flashinfer"), allow(unused_mut))]
            let mut prepared = if is_prompt_request {
                guard.prepare_prompt(scheduled, device, rank)
            } else {
                guard.prepare_decode(scheduled, device, rank)
            }?;
            #[cfg(feature = "flashinfer")]
            if !prepared.metadata.is_prefill {
                if use_dflash {
                    guard.ensure_dflash_anchor_decode_plan(
                        rank,
                        device,
                        prepared.tokens.dim(0)?,
                        &mut prepared.metadata,
                    )?;
                } else {
                    let use_cuda_graph = prepared
                        .metadata
                        .flashinfer_metadata
                        .as_ref()
                        .map(|fm| fm.use_cuda_graph)
                        .unwrap_or(false);
                    if !use_cuda_graph {
                        guard.ensure_flashinfer_decode_plan(
                            rank,
                            device,
                            prepared.tokens.dim(0)?,
                            &mut prepared.metadata,
                        )?;
                    }
                }
            }
            let PreparedInputs {
                tokens,
                positions,
                metadata,
            } = prepared;

            let spec_context = if use_mtp || use_dflash {
                let seq = Self::primary_sequence(&scheduled[0]);
                let seq_id = seq.deref().get_id();
                let seq_len = seq.deref().get_len();
                let block_table = guard
                    .scheduler
                    .block_engine
                    .block_tables
                    .get(&seq_id)
                    .ok_or_else(|| candle_core::Error::msg("missing MTP block table"))?
                    .iter()
                    .map(|block| block.deref_mut().block_id as u32)
                    .collect::<Vec<_>>();
                let verify_len = if use_dflash {
                    pipeline
                        .dflash_drafter
                        .as_ref()
                        .expect("has_dflash requires a loaded drafter")
                        .num_speculative_tokens
                        + 1
                } else {
                    pipeline.mtp_num_speculative + 1
                };
                let slot_mappings = Self::compute_mtp_slot_mappings(
                    &block_table,
                    seq_len,
                    verify_len,
                    guard.cache_config.block_size,
                )?;
                let verify_positions = Tensor::from_vec(
                    (0..verify_len)
                        .map(|i| (seq_len + i) as i64)
                        .collect::<Vec<_>>(),
                    (verify_len,),
                    device,
                )?;
                let verify_metadata = guard.build_mtp_metadata(
                    rank,
                    device,
                    seq_id,
                    seq_len,
                    &block_table,
                    slot_mappings,
                    verify_len,
                )?;
                Some((seq_id, seq_len, verify_positions, verify_metadata))
            } else {
                None
            };

            let images: Option<ImageData> = if is_prompt_request {
                let seq = Self::primary_sequence(&scheduled[0]);
                let seq_guard = seq.deref();
                let seq_images = seq_guard.get_images();
                if let Some(images) = seq_images {
                    let seq_token_ids = seq_guard.get_token_ids();
                    let seq_num_cached_tokens = seq_guard.get_num_cached_tokens();
                    drop(seq_guard);
                    if scheduled.len() > 1 {
                        candle_core::bail!(
                            "multimodal prefill does not support batching multiple sequence groups"
                        );
                    }
                    if images.image_idx == -1 {
                        None
                    } else {
                        compute_image_slice(&seq_token_ids, seq_num_cached_tokens, &images).map(
                            |(image_idx, token_offset)| {
                                let mut images = images.clone();
                                images.image_idx = image_idx;
                                images.image_token_offset = token_offset;
                                images
                            },
                        )
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let pipeline_entry = guard.pipelines.remove(&rank).ok_or_else(|| {
                candle_core::Error::msg(format!("missing pipeline for rank {rank}"))
            })?;
            (
                pipeline_entry,
                tokens,
                positions,
                metadata,
                images,
                is_embedding,
                model_name,
                spec_context,
                use_dflash,
            )
        };

        let mut pipeline_entry = pipeline_entry;
        let (pipeline, cache_engine) = (pipeline_entry.0.as_mut(), &pipeline_entry.1);
        let mut mtp_results = None;
        let run_result: Result<Tensor> = (|| {
            if use_dflash {
                let (seq_id, seq_len, verify_positions, verify_metadata) = spec_context
                    .ok_or_else(|| candle_core::Error::msg("missing DFlash2 verify context"))?;
                let drafter = pipeline
                    .dflash_drafter
                    .as_ref()
                    .ok_or_else(|| candle_core::Error::msg("missing DFlash2 drafter"))?
                    .clone();
                let logits = pipeline.forward_collecting_layers(
                    tokens,
                    &positions,
                    Some(&cache_engine.get_kv_cache()),
                    &metadata,
                    drafter.target_layer_ids(),
                )?;
                let (anchor_logits, anchor_hidden_states) = logits;
                let anchor_result = pipeline.sample(&anchor_logits, scheduled)?;
                match anchor_result.first() {
                    Some(Either::Left(anchor_logprobs)) => {
                        let anchor_token = anchor_logprobs.token;
                        let projected_step_hidden =
                            drafter.project_layer_hiddens(&anchor_hidden_states)?;
                        let cached_context = drafter.build_draft_context(seq_id)?;
                        if cached_context
                            .as_ref()
                            .map_or(true, |context| context.dim(0).unwrap_or(0) < seq_len)
                        {
                            drafter.append_context(seq_id, &projected_step_hidden)?;
                        }
                        let target_hidden =
                            drafter.build_draft_context(seq_id)?.ok_or_else(|| {
                                candle_core::Error::msg("DFlash2 context cache is empty")
                            })?;

                        let draft_tokens =
                            pipeline.dflash_draft_tokens(seq_id, &target_hidden, anchor_token)?;
                        if draft_tokens.is_empty() {
                            mtp_results = Some(anchor_result);
                            return Ok(Tensor::zeros(
                                (1, 1),
                                candle_core::DType::F32,
                                pipeline.device(),
                            )?);
                        }

                        let mut verify_tokens = vec![anchor_token];
                        verify_tokens.extend_from_slice(&draft_tokens);
                        let verify_input = Tensor::from_vec(
                            verify_tokens,
                            (draft_tokens.len() + 1,),
                            pipeline.device(),
                        )?;
                        let _prefill_guard = set_linear_is_prefill(true);
                        let (all_logits, verify_layer_hiddens) = pipeline.forward_dflash_verify(
                            verify_input,
                            &verify_positions,
                            Some(&cache_engine.get_kv_cache()),
                            &verify_metadata,
                            drafter.target_layer_ids(),
                        )?;
                        let projected_verify_hidden =
                            drafter.project_layer_hiddens(&verify_layer_hiddens)?;
                        let verify_result =
                            crate::openai::models::qwen3_5_mtp::verify_draft_greedy(
                                &all_logits,
                                &draft_tokens,
                            )?;
                        drafter.record_step(
                            seq_id,
                            &verify_result,
                            verify_result.num_accepted + 2,
                            0,
                            0,
                            None,
                        );
                        crate::openai::models::qwen3_5_mtp::dflash_stats_update(
                            verify_result.num_proposed,
                            verify_result.num_accepted,
                        );
                        let dflash_steps = crate::openai::models::qwen3_5_mtp::DFLASH_TOTAL_STEPS
                            .load(std::sync::atomic::Ordering::Relaxed);
                        if dflash_steps > 0
                            && dflash_steps
                                % crate::openai::models::qwen3_5_mtp::MTP_STATS_LOG_INTERVAL_STEPS
                                == 0
                        {
                            info!(
                                "DFlash step={} {}",
                                dflash_steps,
                                crate::openai::models::qwen3_5_mtp::dflash_stats_summary()
                            );
                        }
                        let commit_len = 1 + verify_result.num_accepted;
                        if verify_result.num_accepted < verify_result.num_proposed
                            && !pipeline.mtp_rollback_mamba(seq_id, commit_len)?
                        {
                            candle_core::bail!(
                                "DFlash2 failed to roll back mamba state for sequence {}",
                                seq_id
                            );
                        }
                        drafter.append_verified_context(
                            seq_id,
                            &projected_verify_hidden,
                            verify_result.num_accepted,
                        )?;

                        let mut results = anchor_result;
                        let mut extra_tokens = verify_result.accepted_tokens.clone();
                        extra_tokens.push(verify_result.continuation_token);
                        let seq = Self::primary_sequence(scheduled.front().unwrap());
                        let generated_before_anchor = seq
                            .deref()
                            .get_len()
                            .saturating_sub(seq.deref().get_prompt_len());
                        let remaining_after_anchor = scheduled
                            .front()
                            .unwrap()
                            .sampling_params
                            .max_tokens
                            .saturating_sub(generated_before_anchor + 1);
                        extra_tokens.truncate(remaining_after_anchor);
                        if !extra_tokens.is_empty() {
                            let mut extra_results =
                                pipeline.tokens_to_results(&extra_tokens, scheduled)?;
                            results.append(&mut extra_results);
                        }
                        mtp_results = Some(results);
                        Ok(all_logits)
                    }
                    _ => {
                        mtp_results = Some(anchor_result);
                        Ok(Tensor::zeros(
                            (1, 1),
                            candle_core::DType::F32,
                            pipeline.device(),
                        )?)
                    }
                }
            } else if let Some((seq_id, seq_len, verify_positions, verify_metadata)) = spec_context
            {
                let logits = pipeline.forward(
                    tokens,
                    &positions,
                    Some(&cache_engine.get_kv_cache()),
                    &metadata,
                    None,
                )?;
                let anchor_result = pipeline.sample(&logits, scheduled)?;
                match anchor_result.first() {
                    Some(Either::Left(anchor_logprobs)) => {
                        let anchor_token = anchor_logprobs.token;
                        let seq_hidden = pipeline.take_last_hidden_for_mtp().ok_or_else(|| {
                            candle_core::Error::msg(
                                "MTP anchor decode did not populate hidden-state buffer",
                            )
                        })?;
                        let mtp_head = pipeline.mtp_head.as_ref().unwrap().clone();
                        let embed_weight = pipeline.mtp_embed_weight()?;
                        let anchor_token_tensor =
                            Tensor::from_vec(vec![anchor_token], (1,), pipeline.device())?;
                        let (draft_tokens, _) = mtp_head.draft_tokens_gpu(
                            &seq_hidden,
                            &anchor_token_tensor,
                            pipeline.mtp_num_speculative,
                            &embed_weight,
                            |hidden| pipeline.mtp_forward_lm_head(hidden),
                            seq_len.saturating_sub(1),
                        )?;
                        if draft_tokens.is_empty() {
                            mtp_results = Some(anchor_result);
                            Ok(Tensor::zeros(
                                (1, 1),
                                candle_core::DType::F32,
                                pipeline.device(),
                            )?)
                        } else {
                            let mut verify_tokens = vec![anchor_token];
                            verify_tokens.extend_from_slice(&draft_tokens);
                            let verify_input = Tensor::from_vec(
                                verify_tokens,
                                (draft_tokens.len() + 1,),
                                pipeline.device(),
                            )?;
                            #[cfg(all(feature = "cuda", feature = "graph"))]
                            let use_mtp_graph =
                                pipeline.capturer.is_mtp_captured(draft_tokens.len() + 1);
                            #[cfg(not(all(feature = "cuda", feature = "graph")))]
                            let use_mtp_graph = false;
                            let all_logits = if use_mtp_graph {
                                #[cfg(all(feature = "cuda", feature = "graph"))]
                                {
                                    pipeline.replay_mtp_graph(
                                        &verify_input,
                                        &verify_positions,
                                        &verify_metadata,
                                    )
                                }
                                #[cfg(not(all(feature = "cuda", feature = "graph")))]
                                {
                                    unreachable!()
                                }
                            } else {
                                pipeline.forward(
                                    verify_input,
                                    &verify_positions,
                                    Some(&cache_engine.get_kv_cache()),
                                    &verify_metadata,
                                    None,
                                )
                            }?;
                            let verify_result =
                                crate::openai::models::qwen3_5_mtp::verify_draft_greedy(
                                    &all_logits,
                                    &draft_tokens,
                                )?;
                            if verify_result.num_accepted < verify_result.num_proposed {
                                let commit_len = 1 + verify_result.num_accepted;
                                let restored = pipeline.mtp_rollback_mamba(seq_id, commit_len)?;
                                if !restored {
                                    candle_core::bail!(
                                    "MTP failed to roll back mamba state for seq {} to {} verified token(s)",
                                    seq_id,
                                    commit_len
                                );
                                }
                            }

                            let mut results = anchor_result;
                            let mut extra_tokens = verify_result.accepted_tokens.clone();
                            extra_tokens.push(verify_result.continuation_token);

                            let seq = Self::primary_sequence(scheduled.front().unwrap());
                            let generated_before_anchor = seq
                                .deref()
                                .get_len()
                                .saturating_sub(seq.deref().get_prompt_len());
                            let remaining_after_anchor = scheduled
                                .front()
                                .unwrap()
                                .sampling_params
                                .max_tokens
                                .saturating_sub(generated_before_anchor + 1);
                            extra_tokens.truncate(remaining_after_anchor);

                            if !extra_tokens.is_empty() {
                                let mut extra_results =
                                    pipeline.tokens_to_results(&extra_tokens, scheduled)?;
                                results.append(&mut extra_results);
                            }
                            crate::openai::models::qwen3_5_mtp::mtp_stats_update(
                                verify_result.num_proposed,
                                verify_result.num_accepted,
                            );
                            let mtp_steps = crate::openai::models::qwen3_5_mtp::MTP_TOTAL_STEPS
                                .load(std::sync::atomic::Ordering::Relaxed);
                            if crate::openai::models::qwen3_5_mtp::mtp_stats_should_log(mtp_steps) {
                                info!(
                                    "MTP step={} proposed={} accepted={} committed_extra={} {}",
                                    mtp_steps,
                                    verify_result.num_proposed,
                                    verify_result.num_accepted,
                                    extra_tokens.len(),
                                    crate::openai::models::qwen3_5_mtp::mtp_stats_summary()
                                );
                            }
                            mtp_results = Some(results);
                            Ok(all_logits)
                        }
                    }
                    _ => {
                        mtp_results = Some(anchor_result);
                        Ok(Tensor::zeros(
                            (1, 1),
                            candle_core::DType::F32,
                            pipeline.device(),
                        )?)
                    }
                }
            } else if pipeline.has_dflash()
                && !is_embedding
                && (metadata.is_prefill
                    || pipeline.uses_existing_anchor()
                        && !metadata.sequence_ids.as_ref().is_some_and(|ids| {
                            ids.iter()
                                .all(|&id| pipeline.dflash_drafter.as_ref().unwrap().disabled(id))
                        }))
            {
                let started = std::time::Instant::now();
                if images.is_some() {
                    candle_core::bail!(
                        "DFlash2 prompt context collection does not support multimodal image batches"
                    );
                }
                let drafter = pipeline
                    .dflash_drafter
                    .as_ref()
                    .ok_or_else(|| candle_core::Error::msg("missing DFlash2 drafter"))?
                    .clone();
                let (logits, layer_hiddens) = pipeline.forward_collecting_layers(
                    tokens,
                    &positions,
                    Some(&cache_engine.get_kv_cache()),
                    &metadata,
                    drafter.target_layer_ids(),
                )?;
                Self::append_dflash_context(pipeline, &metadata, &layer_hiddens)?;
                if !metadata.is_prefill {
                    for &id in metadata.sequence_ids.as_deref().unwrap_or_default() {
                        if drafter.probe(id) {
                            pipeline.device().synchronize()?;
                            drafter.record_probe(id, started.elapsed().as_micros());
                        }
                    }
                }
                Ok(logits)
            } else if is_embedding {
                pipeline.forward_embedding(
                    tokens,
                    &positions,
                    Some(&cache_engine.get_kv_cache()),
                    &metadata,
                )
            } else {
                pipeline.forward(
                    tokens,
                    &positions,
                    Some(&cache_engine.get_kv_cache()),
                    &metadata,
                    images.as_ref(),
                )
            }
        })();
        let mut guard = engine.write();
        if guard.pipelines.insert(rank, pipeline_entry).is_some() {
            candle_core::bail!("pipeline for rank {rank} was replaced while detached");
        }
        let logits = run_result?;

        Ok(BatchExecution {
            logits,
            is_prompt: metadata.is_prefill,
            is_embedding,
            model_name,
            mtp_results,
        })
    }

    fn process_embedding_batch(
        &mut self,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        batch: &BatchExecution,
        rank: usize,
    ) -> Result<bool> {
        if !batch.is_embedding {
            return Ok(false);
        }
        if !batch.is_prompt {
            return Ok(true);
        }

        let mut start_idx = 0;
        for group in scheduled {
            let seq = Self::primary_sequence(group);
            let prompt_len = seq.deref().get_prompt_len();
            let end_idx = start_idx + prompt_len;
            let seq_embedding = batch.logits.narrow(0, start_idx, prompt_len)?;

            let pooled_embedding = match group.embedding_type {
                crate::openai::requests::EmbeddingType::Last => {
                    seq_embedding.narrow(0, prompt_len - 1, 1)?.squeeze(0)?
                }
                crate::openai::requests::EmbeddingType::Mean => seq_embedding.mean(0)?,
            };
            info!("Resulting embedding shape: {:?}", pooled_embedding.shape());

            let vec_embedding = pooled_embedding
                .to_dtype(candle_core::DType::F32)?
                .to_vec1::<f32>()?;

            let output = match group.encoding_format {
                crate::openai::requests::EncodingFormat::Float => {
                    EmbeddingOutput::Vector(vec_embedding)
                }
                crate::openai::requests::EncodingFormat::Base64 => {
                    use base64::{engine::general_purpose::STANDARD, Engine as _};
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            vec_embedding.as_ptr() as *const u8,
                            vec_embedding.len() * 4,
                        )
                    };
                    EmbeddingOutput::Base64(STANDARD.encode(bytes))
                }
            };

            if let Some(sender) = &group.sender {
                let response = EmbeddingResponse {
                    object: "list",
                    data: vec![EmbeddingData {
                        object: "embedding",
                        embedding: output,
                        index: 0,
                    }],
                    model: batch.model_name.clone(),
                    usage: EmbeddingUsage {
                        prompt_tokens: prompt_len,
                        total_tokens: prompt_len,
                    },
                };
                let _ = sender.try_send(ChatResponse::Embedding(response));
            } else {
                tracing::error!("No sender for embedding group!");
            }
            seq.deref_mut().set_finish_reason("stop".to_string());
            start_idx = end_idx;
        }

        self.free_finished_sequence_groups_and_sync_mamba(rank);
        Ok(true)
    }

    fn process_prefill_progress(
        &mut self,
        scheduled: &mut VecDeque<Arc<SequenceGroup>>,
        batch: &mut BatchExecution,
        rank: usize,
    ) -> Result<bool> {
        if !batch.is_prompt {
            return Ok(false);
        }

        let prefill_chunk_size = self.prefill_chunk_size.unwrap_or(PREFILL_CHUNK_SIZE);
        if prefill_chunk_size == 0 {
            return Ok(false);
        }

        self.capture_mamba_prefix_states_for_prefill_progress(scheduled, prefill_chunk_size, rank)?;
        let (finished_indices, finished_groups) = self
            .scheduler
            .filter_prefill_finished(scheduled, prefill_chunk_size);

        if finished_indices.is_empty() {
            return Ok(true);
        }

        if finished_indices.len() == scheduled.len() {
            return Ok(false);
        }
        *scheduled = finished_groups;
        let batch_size = finished_indices.len();
        batch.logits = batch.logits.index_select(
            &Tensor::from_vec(finished_indices, (batch_size,), batch.logits.device())?,
            0,
        )?;
        Ok(false)
    }

    fn apply_sample_results(
        &mut self,
        rank: usize,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        results: Vec<TokenOrFinishReason>,
        prompt_finish_times: &mut HashMap<usize, SystemTime>,
    ) -> Result<()> {
        if results.len() != scheduled.len() {
            candle_core::bail!(
                "Sample result and scheduled group length mismatch on rank {}: {} vs {}",
                rank,
                results.len(),
                scheduled.len()
            );
        }

        for (result_, group) in zip(results, scheduled) {
            let seq = Self::primary_sequence(group);
            let finish_reason = match result_ {
                Either::Left(logprobs) => {
                    if seq.deref().is_prompt() {
                        self.scheduler.print_free_blocks();
                        let prompt_finish_time = SystemTime::now();
                        prompt_finish_times.insert(*group.get_id(), prompt_finish_time);

                        #[cfg(feature = "nccl")]
                        let do_log = DaemonManager::is_master_rank();
                        #[cfg(not(feature = "nccl"))]
                        let do_log = true;
                        if do_log {
                            let prompt_time_costs = prompt_finish_time
                                .duration_since(group.created_time)
                                .unwrap()
                                .as_millis();
                            if prompt_time_costs > 0 {
                                warn!(
                                    "Prefilling {} tokens finished in {} seconds ({} tokens/s) ({})",
                                    seq.deref().get_prompt_len(),
                                    prompt_time_costs / 1000,
                                    seq.deref().get_prompt_len() * 1000 / prompt_time_costs as usize,
                                    group.request_id,
                                );
                            }
                        }
                    }
                    if let Some(sender) = &group.sender {
                        let emission =
                            self.collect_stream_emission_for_token(rank, group, &seq, &logprobs);
                        if emission.tool_calls.is_some()
                            || emission.content.is_some()
                            || emission.reasoning_content.is_some()
                        {
                            self.send_stream_emission(rank, sender, group, &seq, emission, None);
                        }
                    }
                    let mut seq = seq.deref_mut();
                    seq.add_token(logprobs);
                    if seq.get_len() - seq.get_prompt_len() < group.sampling_params.max_tokens {
                        continue;
                    }
                    "length".to_owned()
                }
                Either::Right(finish_reason) => {
                    seq.deref_mut().mark_computed();
                    self.apply_pending_finish_logprobs(rank, group, &seq);
                    finish_reason
                }
            };
            if let Some(sender) = &group.sender {
                let emission = self.collect_stream_emission_on_finish(rank, group, &seq);
                // When emission contains tool_calls, send_stream_emission
                // handles the two-chunk protocol (tool delta + finish) and
                // ignores this finish_reason.  For the non-tool branch the
                // sampler's finish_reason is forwarded as-is ("stop",
                // "length", etc.).
                self.send_stream_emission(
                    rank,
                    sender,
                    group,
                    &seq,
                    emission,
                    Some(finish_reason.clone()),
                );
            }
            if let Some((pipeline, _)) = self.get_pipeline(rank) {
                pipeline.stream_decoders.write().remove(&group.group_id);
            }
            seq.deref_mut().set_finish_reason(finish_reason);
        }
        Ok(())
    }

    fn finalize_post_sampling(
        &mut self,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        rank: usize,
        prompt_finish_times: &HashMap<usize, SystemTime>,
        is_prompt: bool,
    ) -> Result<()> {
        self.capture_mamba_prefix_states_for_decode_progress(scheduled, rank)?;
        self.free_finished_sequence_groups_and_sync_mamba(rank);
        if !is_prompt {
            self.may_log_decoding_throughput(scheduled, prompt_finish_times, rank);
        }
        Ok(())
    }

    fn collect_finished_responses(
        &mut self,
        scheduled: &VecDeque<Arc<SequenceGroup>>,
        responses: &mut HashMap<String, (Vec<ChatChoice>, ChatCompletionUsageResponse)>,
        prompt_finish_times: &HashMap<usize, SystemTime>,
        allow_sync_response: bool,
    ) -> Vec<usize> {
        let mut aborted_sequences = Vec::new();
        for group in scheduled.iter() {
            if group.is_finished() && !responses.contains_key(&group.request_id) {
                let end_time = SystemTime::now();
                let prompt_finish_time = prompt_finish_times
                    .get(group.get_id())
                    .cloned()
                    .unwrap_or_else(|| {
                        warn!(
                            "Missing prompt_finish_time for finished request {} (group id {}), using created_time fallback",
                            group.request_id,
                            group.get_id()
                        );
                        group.created_time
                    });
                let completion_time_costs = end_time
                    .duration_since(prompt_finish_time)
                    .unwrap()
                    .as_millis();
                let seq = Self::primary_sequence(group);
                let decoded_tokens = seq.deref().get_len() - seq.deref().get_prompt_len();
                #[cfg(feature = "nccl")]
                let do_log = DaemonManager::is_master_rank();
                #[cfg(not(feature = "nccl"))]
                let do_log = true;
                if do_log {
                    warn!(
                        "Decoding {} tokens finished in {} seconds ({})",
                        decoded_tokens,
                        completion_time_costs / 1000,
                        group.request_id,
                    );
                }

                let mut seqs = group.get_seqs().values().collect::<Vec<_>>();
                seqs.sort_by(|seq_a, seq_b| {
                    let logprob_cmp = seq_b
                        .deref_mut()
                        .get_cumulative_logprob()
                        .partial_cmp(&seq_a.deref_mut().get_cumulative_logprob())
                        .unwrap_or(std::cmp::Ordering::Equal);
                    if logprob_cmp == std::cmp::Ordering::Equal {
                        seq_a.deref().get_id().cmp(&seq_b.deref().get_id())
                    } else {
                        logprob_cmp
                    }
                });
                let top_n = seqs.get(0..group.sampling_params.n).unwrap();

                let mut choices = Vec::new();
                let do_sync_response = allow_sync_response && group.sender.is_none();
                let pipeline = self.get_pipeline(0usize).unwrap().0.as_ref();

                if do_sync_response {
                    for (index, seq) in top_n.iter().enumerate() {
                        let outputs = seq.deref_mut().get_output_tokens();
                        let should_parse_tools = group.sampling_params.mcp_mode.is_some();
                        let mut finish_reason = seq.deref_mut().get_finish_reason().clone();

                        let raw_output = outputs
                            .iter()
                            .map(|output| output.bytes.as_str())
                            .collect::<String>();

                        let (content, tool_calls) = if should_parse_tools {
                            let parser = StreamToolParser::new_with_config(
                                &pipeline.tool_model_type,
                                pipeline.tool_parser_model_id.clone(),
                                pipeline.tool_config.clone(),
                                group.tools.clone(),
                                pipeline.enforce_parser.clone(),
                            );
                            let mut parsed_calls = futures::executor::block_on(
                                parser.parse_complete_with_fallback(&raw_output),
                            );
                            if parsed_calls.is_empty() {
                                let stripped = crate::tools::stream_parser::strip_reasoning_blocks(
                                    &raw_output,
                                );
                                if stripped != raw_output && !stripped.trim().is_empty() {
                                    parsed_calls = futures::executor::block_on(
                                        parser.parse_complete_with_fallback(&stripped),
                                    );
                                    if !parsed_calls.is_empty() {
                                        warn!(
                                                "Recovered {} tool call(s) from reasoning-stripped fallback parse",
                                                parsed_calls.len()
                                            );
                                    }
                                }
                            }

                            let forced_name = match &group.tool_choice {
                                crate::openai::ToolChoiceKind::Function(name) => {
                                    Some(name.as_str())
                                }
                                _ => None,
                            };
                            let dropped =
                                retain_tool_calls_forced_name(&mut parsed_calls, forced_name);
                            if dropped > 0 {
                                warn!(
                                    "Dropped {} tool call(s) that did not match forced tool_choice",
                                    dropped
                                );
                            }
                            let schemas = build_tool_schema_map(&group.tools);
                            let (valid_calls, invalid_calls) =
                                filter_tool_calls(&parsed_calls, &schemas);
                            if !invalid_calls.is_empty() {
                                warn!("Found {} invalid tool call(s)", invalid_calls.len());
                                log_tool_calls("Invalid", &invalid_calls);
                            }
                            let invalid_feedback = build_invalid_tool_call_feedback(
                                &invalid_calls,
                                &schemas,
                                forced_name,
                            );

                            if valid_calls.is_empty() {
                                if matches!(
                                    group.tool_choice,
                                    crate::openai::ToolChoiceKind::Required
                                        | crate::openai::ToolChoiceKind::Function(_)
                                ) {
                                    warn!("Tool choice required but no tool calls were produced");
                                }
                                let fallback_text = invalid_feedback.unwrap_or_else(|| {
                                    if parser.contains_tool_markup(&raw_output) {
                                        parser.sanitize_tool_markup_for_display(&raw_output)
                                    } else {
                                        raw_output.clone()
                                    }
                                });
                                (Some(fallback_text), None)
                            } else {
                                finish_reason = "tool_calls".to_string();
                                log_tool_calls("Valid", &valid_calls);
                                (None, Some(valid_calls))
                            }
                        } else if matches!(
                            pipeline.tool_model_type,
                            crate::tools::stream_parser::ToolModelType::MuseGlimmer
                        ) {
                            (Some(raw_output), None)
                        } else {
                            let data = outputs
                                .iter()
                                .map(|x| x.token.try_into().unwrap())
                                .collect::<Vec<_>>();
                            let data = if group.sampling_params.skip_special_tokens {
                                crate::openai::conversation::default_conversation::decode_chat_output(
                                    pipeline.tokenizer(),
                                    &data,
                                )
                            } else {
                                pipeline.tokenizer().decode(&data, false)
                            }
                            .unwrap();
                            (Some(data), None)
                        };

                        if tool_calls.is_none() && finish_reason == "tool_calls" {
                            finish_reason = "stop".to_string();
                        }

                        let has_tool_calls = tool_calls.is_some();

                        let (content, reasoning_content) = if crate::stream_as_reasoning_content() {
                            match content {
                                Some(text) => match extract_reasoning_content(&text) {
                                    Some((reasoning, remaining)) => {
                                        let content = if remaining.is_empty() {
                                            None
                                        } else {
                                            Some(remaining)
                                        };
                                        (content, Some(reasoning))
                                    }
                                    None => (Some(text), None),
                                },
                                None => (None, None),
                            }
                        } else {
                            (content, None)
                        };

                        choices.push(ChatChoice {
                            message: ChatChoiceData {
                                role: "assistant".to_string(),
                                content,
                                reasoning_content,
                                tool_calls,
                            },
                            finish_reason: Some(if has_tool_calls {
                                "tool_calls".to_string()
                            } else {
                                finish_reason
                            }),
                            index,
                            logprobs: if group.use_logprobs {
                                Some(WrapperLogprobs { content: outputs })
                            } else {
                                None
                            },
                        });
                    }
                }

                let completion_tokens = top_n
                    .iter()
                    .map(|seq| seq.deref().get_len() - seq.deref().get_prompt_len())
                    .sum();
                let prompt_tokens = top_n.first().unwrap().deref().get_prompt_len();
                let prompt_time_costs = prompt_finish_time
                    .duration_since(group.created_time)
                    .unwrap()
                    .as_millis();
                let cached_tokens = top_n
                    .first()
                    .and_then(|seq| self.get_num_cached_tokens_for_seq(seq.deref().get_id()))
                    .unwrap_or_else(|| top_n.first().unwrap().deref().prefix_hit_tokens());
                let reasoning_tokens = top_n
                    .iter()
                    .map(|seq| self.reasoning_token_count_for_sequence(pipeline, group, seq))
                    .sum::<usize>();

                let usage = ChatCompletionUsageResponse {
                    request_id: group.request_id.clone(),
                    created: group.arrival_time,
                    completion_tokens,
                    prompt_tokens,
                    total_tokens: completion_tokens + prompt_tokens,
                    prompt_time_costs: prompt_time_costs as usize,
                    completion_time_costs: completion_time_costs as usize,
                    prompt_tokens_details: (cached_tokens > 0)
                        .then_some(PromptTokensDetails { cached_tokens }),
                    completion_tokens_details: (reasoning_tokens > 0)
                        .then_some(CompletionTokensDetails { reasoning_tokens }),
                };

                responses.insert(group.request_id.clone(), (choices, usage.clone()));

                if do_sync_response {
                    if let Some((choices, usage)) = responses.get(&group.request_id).cloned() {
                        self.completion_records
                            .insert(group.request_id.clone(), (choices, usage));
                    }
                    if let Some(Some(notify)) = self.sync_notifies.remove(&group.request_id) {
                        notify.notify_one();
                    }
                }

                if let Some(sender) = &group.sender {
                    if seq.deref().get_finish_reason() != "abort" {
                        debug!(
                            "Sending completion message to client! (sequence id {})",
                            seq.deref().get_id()
                        );
                        self.scheduler.print_free_blocks();
                        if group.include_usage {
                            if let Some((pipeline, _)) = self.get_pipeline(0usize) {
                                let usage_chunk = self.get_stream_response(
                                    group.request_id.clone(),
                                    usage.created,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    Some(usage),
                                    pipeline,
                                );
                                let _ = sender.try_send(ChatResponse::Chunk(usage_chunk));
                            }
                        }
                        let _ = sender.try_send(ChatResponse::Done);
                    } else {
                        aborted_sequences.push(seq.deref().get_id());
                    }
                }
            }
        }
        aborted_sequences
    }

    fn reset_decoder_for_rank(&mut self, rank: usize) {
        if rank == 0 {
            let default_pipeline = self.get_mut_pipeline(rank).unwrap().0.as_mut();
            default_pipeline.reset_decoder();
        }
    }

    pub fn create_sequence_group(
        &mut self,
        seq_id: usize,
        group_id: usize,
        prompt: &Vec<u32>,
        images: Option<ImageData>,
        request_id: &str,
        created: SystemTime,
        sampling_params: &SamplingParams,
        use_logprobs: bool,
        is_embedding: bool,
        encoding_format: crate::openai::requests::EncodingFormat,
        embedding_type: crate::openai::requests::EmbeddingType,
        tools: Vec<crate::tools::Tool>,
        tool_choice: crate::openai::ToolChoiceKind,
        sender: Option<Sender<ChatResponse>>,
        include_usage: bool,
    ) -> SequenceGroup {
        let seq = Arc::new(Sequence(std::sync::RwLock::new(_Sequence::new(
            prompt,
            seq_id,
            self.cache_config.block_size,
            images,
        ))));
        SequenceGroup::new(
            &[seq],
            get_created_time_secs(),
            group_id,
            request_id.to_owned(),
            created,
            sampling_params.clone(),
            use_logprobs,
            is_embedding,
            encoding_format,
            embedding_type,
            tools,
            tool_choice,
            sender,
            include_usage,
        )
    }

    pub fn add_request(
        &mut self,
        prompt: Vec<u32>,
        request_id: String,
        created: SystemTime,
        sampling_params: SamplingParams,
        use_logprobs: bool,
        is_embedding: bool,
        encoding_format: crate::openai::requests::EncodingFormat,
        embedding_type: crate::openai::requests::EmbeddingType,
        tools: Vec<crate::tools::Tool>,
        tool_choice: crate::openai::ToolChoiceKind,
        images: Option<ImageData>,
        sender: Option<Arc<Sender<ChatResponse>>>,
        sync_notify: Option<Arc<Notify>>,
        include_usage: bool,
        prefilled_reasoning_end: Option<String>,
    ) {
        let prompt_len = prompt.len();
        if let Some(sync) = sync_notify {
            self.sync_notifies.insert(request_id.clone(), Some(sync));
        }

        if let Some(sender) = sender {
            self.senders.insert(request_id.clone(), Some(sender));
        }

        #[cfg(feature = "nccl")]
        let do_log = DaemonManager::is_master_rank();
        #[cfg(not(feature = "nccl"))]
        let do_log = true;
        if do_log {
            warn!(
                "New Request with length {} tokens ({}).",
                prompt_len,
                request_id.clone(),
            );
        }

        let task = TaskData {
            seq_id: self.seq_id,
            group_id: self.group_id,
            prompt,
            request_id,
            created,
            sampling_params,
            use_logprobs,
            is_embedding,
            encoding_format,
            embedding_type,
            tools,
            tool_choice,
            images,
            include_usage,
            prefilled_reasoning_end,
        };
        self.waiting_tasks.push(task);
        self.seq_id += 1;
        self.group_id += 1;
    }

    pub fn get_available_kv_tokens(&self) -> usize {
        self.scheduler.get_available_kv_tokens()
    }

    pub fn ensure_available_kv_tokens(&mut self, required_tokens: usize) -> (usize, usize) {
        self.scheduler.ensure_available_kv_tokens(required_tokens)
    }

    pub fn query_prefix_cache_match_tokens(&mut self, tokens: &[u32]) -> usize {
        self.scheduler.query_prefix_cache_match_tokens(tokens)
    }

    pub fn get_num_cached_tokens_for_seq(&self, seq_id: usize) -> Option<usize> {
        self.scheduler.get_num_cached_tokens_for_seq(seq_id)
    }
}

fn dflash_prompt_spans(ends: &[u32], rows: usize, window: usize) -> Result<Vec<(usize, usize)>> {
    let mut offset = 0;
    let mut spans = Vec::with_capacity(ends.len());
    for &end in ends {
        let end = end as usize;
        if end <= offset || end > rows {
            candle_core::bail!("Invalid DFlash2 prompt range {offset}..{end} for {rows} rows");
        }
        let keep = (end - offset).min(window);
        spans.push((end - keep, keep));
        offset = end;
    }
    if offset != rows {
        candle_core::bail!("DFlash2 prompt has {rows} rows but metadata ends at {offset}");
    }
    Ok(spans)
}

#[test]
fn dflash_prompt_windows_do_not_overlap_sequences() -> Result<()> {
    assert_eq!(
        dflash_prompt_spans(&[26, 52, 75], 75, 24)?,
        vec![(2, 24), (28, 24), (52, 23)]
    );
    assert!(dflash_prompt_spans(&[26, 25], 25, 24).is_err());
    assert!(dflash_prompt_spans(&[26, 52], 75, 24).is_err());
    Ok(())
}

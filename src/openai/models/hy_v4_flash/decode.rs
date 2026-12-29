//! Single-sequence replay. The scheduler still owns page allocation and sampling.
//! Only the latest contiguous decode run can reuse host-side n-gram history.
use super::*;
use crate::backend::graph::CudaGraph;
use attention::{block_size, encode, read_history, DecodeInputs, Rotary, META};
use candle_core::cuda_backend::cudarc::driver::sys::{
    CUgraphInstantiate_flags, CUstreamCaptureMode,
};

type Cache = (Tensor, Tensor);

#[derive(Default)]
pub(super) struct Decoder {
    history: History,
    captured: Option<Captured>,
    disabled: bool,
}

#[derive(Default)]
struct History {
    next: Option<(usize, usize, u32)>,
    ids: Vec<u32>,
    pos: Vec<[u32; 3]>,
}

impl History {
    fn advance(
        &mut self,
        id: usize,
        token: u32,
        slots: &[u32],
        count: usize,
        cache: &Cache,
    ) -> Result<()> {
        let past = slots.len() - 1;
        if self.next.take() != Some((id, past, slots[past - 1])) {
            self.ids.clear();
            self.pos.clear();
            read_history(
                cache,
                &slots[past - count..past],
                &mut self.ids,
                &mut self.pos,
            )?;
        } else {
            self.ids.remove(0);
            self.pos.remove(0);
        }
        let next = self.pos[count - 1].into_iter().max().unwrap() + 1;
        self.ids.push(token);
        self.pos.push([next; 3]);
        Ok(())
    }
}

struct Captured {
    graph: CudaGraph,
    pages: Vec<Cache>,
    capacity: usize,
    ints: Tensor,
    floats: Tensor,
    // Captured kernels hold a raw pointer to these static group offsets.
    _offsets: Tensor,
    logits: Tensor,
}

impl Captured {
    fn same_cache(&self, caches: &[Cache]) -> bool {
        self.pages.len() == caches.len()
            && self
                .pages
                .iter()
                .zip(caches)
                .all(|((k, v), (a, b))| k.id() == a.id() && v.id() == b.id())
    }
}

impl Decoder {
    pub(super) fn reset(&mut self) {
        self.history.next = None;
    }
}

// Pack all changing values into two uploads. Invalid slots are masked by
// paged MLA. Gathered index keys need valid addresses even in the masked tail.
struct Frame {
    ints: Vec<u32>,
    floats: Vec<f32>,
    phases: Vec<(String, std::ops::Range<usize>)>,
    memories: Vec<(usize, std::ops::Range<usize>)>,
}

impl Frame {
    fn bind(
        &self,
        t: &Text,
        media: [u32; 2],
        count: usize,
        capacity: usize,
        ints: &Tensor,
        floats: &Tensor,
        offsets: &Tensor,
    ) -> Result<(Tensor, Step)> {
        let g = t.compressed_indexer_compress_ratio;
        let window = capacity.min(t.sliding_window);
        let base = capacity + window;
        let token = ints.narrow(0, base + g, 1)?;
        let mut ropes = HashMap::new();
        for (name, range) in &self.phases {
            let phase = floats
                .narrow(0, range.start, range.len())?
                .reshape((count + 1, ()))?;
            ropes.insert(name.clone(), Rotary::from_phase(&phase)?);
        }
        let mut embeddings = HashMap::new();
        for (layer, range) in &self.memories {
            embeddings.insert(*layer, floats.narrow(0, range.start, range.len())?);
        }
        let step = Step {
            ids: Vec::new(),
            media,
            n: 1,
            past: capacity - 1,
            slots: Vec::new(),
            slot_ids: Some(ints.narrow(0, 0, capacity)?),
            meta: floats.narrow(0, 0, META)?.reshape((1, META))?,
            ropes,
            history: count,
            replay: Some(DecodeInputs {
                window: ints.narrow(0, capacity, window)?,
                destination: ints.narrow(0, base + g - 1, 1)?,
                tail: ints.narrow(0, base, g - 1)?,
                own: ints.narrow(0, base + g + 1, 1)?,
                complete: ints.narrow(0, base + g + 2, 1)?,
                prior: if capacity > t.index_topk {
                    Some(ints.narrow(0, base + g + 3, (capacity - 1) / g)?)
                } else {
                    None
                },
                offsets: offsets.clone(),
                embeddings,
                mask: floats.narrow(0, META, 1)?.reshape((1, 1, 1))?,
            }),
        };
        Ok((token, step))
    }

    fn pack_slots(
        mut slots: Vec<u32>,
        capacity: usize,
        sliding_window: usize,
        budget: usize,
        g: usize,
        id: u32,
    ) -> Vec<u32> {
        let len = slots.len();
        slots.resize(capacity, u32::MAX);
        let mut ints = slots;
        let window = capacity.min(sliding_window);
        ints.extend_from_within(len.saturating_sub(window)..len);
        ints.resize(capacity + window, u32::MAX);
        ints.extend_from_within(len - g..len);
        ints.extend([id, ((len - 1) / g) as u32, (len % g == 0) as u32]);
        if capacity > budget {
            let start = ints.len();
            for idx in (g - 1..len - 1).step_by(g) {
                ints.push(ints[idx]);
            }
            ints.resize(start + (capacity - 1) / g, ints[g - 1]);
        }

        ints
    }

    fn prepare(
        model: &HyV4FlashForConditionalGeneration,
        history: &History,
        slots: Vec<u32>,
        capacity: usize,
    ) -> Result<Self> {
        let t = &model.t;
        let g = t.compressed_indexer_compress_ratio;
        let id = *history.ids.last().unwrap();
        let pos = *history.pos.last().unwrap();
        let ints = Self::pack_slots(slots, capacity, t.sliding_window, t.index_topk, g, id);
        let mut floats = encode(id).to_vec();
        for axis in pos {
            floats.extend(encode(axis));
        }
        floats.push((id != t.engram_pad_id && !model.media.contains(&id)) as u8 as f32);
        let mut phases = Vec::new();
        for (name, r) in &t.rope_parameters {
            let start = floats.len();
            floats.extend(Rotary::phases(&history.pos, r));
            phases.push((name.clone(), start..floats.len()));
        }
        let mut memories = Vec::new();
        for mem in model.layers.iter().filter_map(|l| l.engram.as_ref()) {
            let start = floats.len();
            let (layer, data) = mem.lookup(&history.ids, 1)?;
            floats.extend(data);
            memories.push((layer, start..floats.len()));
        }
        Ok(Self {
            ints,
            floats,
            phases,
            memories,
        })
    }
}

impl HyV4FlashForConditionalGeneration {
    pub(crate) fn disable_graph(&self) {
        if let Some(state) = &self.decoder {
            state.lock().disabled = true;
        }
    }
    pub(crate) fn decode_one(
        &self,
        id: usize,
        len: usize,
        token: u32,
        pages: &[u32],
        caches: &[Cache],
    ) -> Result<Option<Tensor>> {
        let Some(decoder) = &self.decoder else {
            return Ok(None);
        };
        let mut state = decoder.lock();
        let t = &self.t;
        let g = t.compressed_indexer_compress_ratio;
        let count = (t.engram_max_ngram_size - 1).max(g - 1);
        if state.disabled || len <= count || len > 1 << 24 || caches.len() != self.layers.len() {
            return Ok(None);
        }
        let cache = &caches[0];
        let size = block_size(cache)?;
        let blocks = cache.0.dim(0)?;
        if size == 0 || pages.len() != len.div_ceil(size) {
            candle_core::bail!("Hy4 decode page count mismatch")
        }
        if blocks * size > i32::MAX as usize {
            candle_core::bail!("Invalid Hy4 decode cache")
        }
        // The sparse selector must only run after the real top-k threshold.
        // Within either regime, reuse the graph up to the next power of two.
        let capacity = if len <= t.index_topk {
            len.next_power_of_two().min(t.index_topk)
        } else {
            len.next_power_of_two()
        };
        let mut slots =
            Vec::with_capacity(capacity + capacity.min(t.sliding_window) + capacity / g + g + 3);
        for &block in pages {
            if block as usize >= blocks {
                candle_core::bail!("Invalid Hy4 block index")
            }
            let first = block * size as u32;
            slots.extend(first..first + (len - slots.len()).min(size) as u32);
        }
        let last = slots[len - 1];
        if state
            .captured
            .as_ref()
            .is_some_and(|c| !c.same_cache(caches))
        {
            state.reset();
            state.captured = None;
        }
        state.history.advance(id, token, &slots, count, cache)?;
        let frame = Frame::prepare(self, &state.history, slots, capacity)?;
        let dev = self.embedding.device();
        let ints = Tensor::from_slice(&frame.ints, frame.ints.len(), dev)?;
        let floats = Tensor::from_slice(&frame.floats, frame.floats.len(), dev)?;
        let logits = if let Some(c) = state.captured.as_ref().filter(|c| c.capacity == capacity) {
            c.ints.slice_set(&ints, 0, 0)?;
            c.floats.slice_set(&floats, 0, 0)?;
            c.graph.launch()?;
            c.logits.clone()
        } else {
            state.captured = None;
            // Replays must never reference temporary host layout descriptors.
            let _params = candle_core::cuda_backend::cuda_param_cache_scope(true);
            let _workspace = attention_rs::set_graph_workspace_domain(
                attention_rs::GraphWorkspaceDomain::DecodeGraph,
            );
            let offsets = Tensor::arange(0f32, g as f32, dev)?;
            let forward = || -> Result<Tensor> {
                let (token, step) =
                    frame.bind(t, self.media, count, capacity, &ints, &floats, &offsets)?;
                let x = self.embedding.index_select(&token, 0)?;
                let y = self.transform(&x, &step, Some(caches), false, false)?;
                self.project(&y, false)
            };
            // Warm up lazy kernels outside capture. Replaying the same slot
            // is safe because compression only reads strictly earlier slots.
            let logits = match forward() {
                Ok(y) => y,
                Err(e) => {
                    state.disabled = true;
                    tracing::info!("Hy4 decode graph unavailable: {e}");
                    return Ok(None);
                }
            };
            dev.synchronize()?;
            let stream = *dev.as_cuda_device()?.cu_stream();
            let capture = || -> Result<CudaGraph> {
                CudaGraph::begin_capture(
                    stream,
                    CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                )?;
                let result = forward().and_then(|y| logits.slice_set(&y, 0, 0));
                let graph = CudaGraph::end_capture(
                    stream,
                    CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
                );
                result?;
                graph
            };
            match capture() {
                Ok(graph) => {
                    state.captured = Some(Captured {
                        graph,
                        pages: caches.to_vec(),
                        capacity,
                        ints,
                        floats,
                        _offsets: offsets,
                        logits: logits.clone(),
                    })
                }
                Err(e) => {
                    state.disabled = true;
                    tracing::info!("Hy4 decode graph capture failed: {e}");
                }
            }
            logits
        };
        state.history.next = Some((id, len, last));
        Ok(Some(logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_slots_follow_page_order_and_exclude_the_current_group() {
        let slots = [40, 41, 42, 43, 4, 5, 6, 7, 28, 29, 30, 31, 8, 9, 10, 11];
        for len in 4..=16 {
            let cap = if len <= 8 { 8 } else { 16 };
            let packed = Frame::pack_slots(slots[..len].to_vec(), cap, 6, 8, 4, 17);
            assert_eq!(&packed[..len], &slots[..len]);
            assert!(packed[len..cap].iter().all(|&v| v == u32::MAX));
            let base = cap + 6;
            let valid = len.min(6);
            assert_eq!(&packed[cap..cap + valid], &slots[len - valid..len]);
            assert!(packed[cap + valid..base].iter().all(|&v| v == u32::MAX));
            assert_eq!(&packed[base..base + 4], &slots[len - 4..len]);
            let own = (len - 1) / 4;
            assert_eq!(
                &packed[base + 4..base + 7],
                &[17, own as u32, (len % 4 == 0) as u32]
            );
            let prior = &packed[base + 7..];
            if len <= 8 {
                assert!(prior.is_empty());
            } else {
                assert_eq!(&prior[..own], &[43, 7, 31][..own]);
                assert!(prior[own..].iter().all(|&v| v == 43));
            }
        }
    }
}

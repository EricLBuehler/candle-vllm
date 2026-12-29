use super::*;

pub(super) const META: usize = 12;
type Cache = (Tensor, Tensor);

fn gather_rows(rows: &Tensor, indices: &Tensor) -> Result<Tensor> {
    if rows.device().is_cuda() {
        // The CUDA gather uses wide offsets even for multi-gigabyte pages.
        attention_rs::qwen4::qsa_gather_groups(&rows.contiguous()?, indices, rows.dim(1)?)
    } else {
        rows.index_select(indices, 0)
    }
}

enum Latents<'a> {
    Contiguous(Tensor),
    Paged(&'a Cache, &'a Tensor),
    // Padded slot tables require the fused kernel's invalid-row mask.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    Padded(&'a Cache, &'a Tensor),
}
impl Latents<'_> {
    fn gather(&self, ids: &Tensor, width: usize) -> Result<Tensor> {
        match self {
            Self::Contiguous(x) => gather_rows(x, ids),
            Self::Padded(..) => candle_core::bail!("Padded pages require fused attention"),
            Self::Paged(cache, slots) => {
                let ids = slots.index_select(ids, 0)?;
                let (a, b) = halves(cache)?;
                Tensor::cat(&[gather_rows(&a, &ids)?, gather_rows(&b, &ids)?], 1)?
                    .narrow(1, 0, width)?
                    .contiguous()
            }
        }
    }
}

pub(super) fn block_size((k, v): &Cache) -> Result<usize> {
    if k.rank() == 5 {
        v.dim(3)
    } else {
        k.dim(1)
    }
}
fn halves(cache: &Cache) -> Result<Cache> {
    let rows = cache.0.dim(0)? * block_size(cache)?;
    Ok((cache.0.reshape((rows, ()))?, cache.1.reshape((rows, ()))?))
}

// Three base-256 digits round trip through either BF16 or FP16.
pub(super) fn encode(x: u32) -> [f32; 3] {
    [
        x as u8 as f32,
        (x >> 8) as u8 as f32,
        (x >> 16) as u8 as f32,
    ]
}
fn decode(x: &[f32]) -> u32 {
    x[0] as u32 + 256 * x[1] as u32 + 65536 * x[2] as u32
}

pub(super) struct Rotary {
    cos: Tensor,
    sin: Tensor,
}
impl Rotary {
    pub(super) fn phases(pos: &[[u32; 3]], r: &Rope) -> Vec<f32> {
        let d = r.mrope_section.iter().sum::<usize>();
        let mut phase = Vec::with_capacity(pos.len() * d);
        for p in pos {
            for j in 0..d {
                let axis = if j / 3 < r.mrope_section[j % 3] {
                    j % 3
                } else {
                    0
                };
                phase.push(p[axis] as f32 * (r.rope_theta.powf(-(j as f64) / d as f64) as f32));
            }
        }
        phase
    }
    fn new(pos: &[[u32; 3]], r: &Rope, dev: &Device) -> Result<Self> {
        let phase = Self::phases(pos, r);
        let len = phase.len();
        Self::from_phase(&Tensor::from_vec(phase, len, dev)?.reshape((pos.len(), ()))?)
    }
    pub(super) fn from_phase(phase: &Tensor) -> Result<Self> {
        Ok(Self {
            cos: phase.cos()?,
            sin: phase.sin()?,
        })
    }
    // [tokens, heads, channels], with interleaved pairs at the end.
    fn apply(&self, x: &Tensor, start: usize, stride: usize) -> Result<Tensor> {
        let (n, _, d) = x.dims3()?;
        let width = self.cos.dim(1)? * 2;
        let select = |a: &Tensor| {
            if stride == 1 || n == 1 {
                a.narrow(0, start, n)
            } else {
                let idx = Tensor::from_vec(
                    (0..n).map(|j| (start + j * stride) as u32).collect(),
                    n,
                    x.device(),
                )?;
                a.index_select(&idx, 0)
            }
        };
        let tail = x
            .narrow(2, d - width, width)?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(0)?
            .to_dtype(DType::F32)?;
        let rotated =
            candle_nn::rotary_emb::rope_i(&tail, &select(&self.cos)?, &select(&self.sin)?)?
                .squeeze(0)?
                .transpose(0, 1)?
                .to_dtype(x.dtype())?;
        if width == d {
            return rotated.contiguous();
        }
        Tensor::cat(&[&x.narrow(2, 0, d - width)?, &rotated], 2)
    }
}

pub(super) fn read_history(
    c: &Cache,
    slots: &[u32],
    ids: &mut Vec<u32>,
    positions: &mut Vec<[u32; 3]>,
) -> Result<()> {
    let (_, v) = halves(c)?;
    let idx = Tensor::from_slice(slots, slots.len(), v.device())?;
    let data = gather_rows(&v, &idx)?
        .narrow(1, v.dim(1)? - META, META)?
        .to_dtype(DType::F32)?
        .to_vec2::<f32>()?;
    for row in data {
        ids.push(decode(&row));
        positions.push([decode(&row[3..]), decode(&row[6..]), decode(&row[9..])]);
    }
    Ok(())
}

// Device views updated before each single-token replay. The last slot in
// each complete compression group holds the key used for sparse selection.
pub(super) struct DecodeInputs {
    pub destination: Tensor,
    pub tail: Tensor,
    pub complete: Tensor,
    pub prior: Option<Tensor>,
    pub own: Tensor,
    pub offsets: Tensor,
    pub window: Tensor,
    pub embeddings: HashMap<usize, Tensor>,
    pub mask: Tensor,
}

pub(super) struct Step {
    pub replay: Option<DecodeInputs>,
    pub ids: Vec<u32>,
    pub media: [u32; 2],
    pub n: usize,
    pub(super) past: usize,
    pub(super) slots: Vec<u32>,
    pub(super) slot_ids: Option<Tensor>,
    pub(super) meta: Tensor,
    pub(super) ropes: HashMap<String, Rotary>,
    pub(super) history: usize,
}
impl Step {
    pub fn new(
        tokens: &[u32],
        past: usize,
        table: Option<&[u32]>,
        cache: Option<&Cache>,
        t: &Text,
        media: [u32; 2],
        widths: &mut impl Iterator<Item = usize>,
        dev: &Device,
    ) -> Result<Self> {
        let n = tokens.len();
        let mut slots = Vec::with_capacity(past + n);
        let history =
            past.min((t.engram_max_ngram_size - 1).max(t.compressed_indexer_compress_ratio - 1));
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        if let Some(c) = cache {
            let size = block_size(c)?;
            if size == 0 || c.1.elem_count() / (c.1.dim(0)?.max(1) * size) < META {
                candle_core::bail!("Invalid Hy4 metadata page shape")
            }
            let table =
                table.ok_or_else(|| candle_core::Error::Msg("Missing Hy4 block table".into()))?;
            if table.len() * size < past + n {
                candle_core::bail!("Short Hy4 cache table")
            }
            for j in 0..past + n {
                let block = table[j / size] as usize;
                if block >= c.0.dim(0)? {
                    candle_core::bail!("Invalid Hy4 block index")
                }
                slots.push((block * size + j % size) as u32);
            }
            if history != 0 {
                read_history(c, &slots[past - history..past], &mut ids, &mut positions)?;
            }
        } else if past != 0 {
            candle_core::bail!("Missing Hy4 prefix cache")
        }
        let mut meta = Vec::with_capacity(n * META);
        for &id in tokens {
            let prev = positions.last().copied().unwrap_or([0; 3]);
            let next = if positions.is_empty() {
                0
            } else {
                prev[0].max(prev[1]).max(prev[2]) + 1
            };
            let mut pos = [next; 3];
            if id == media[0] {
                if let (Some(width), true) = (widths.next(), ids.last() == Some(&id)) {
                    pos = prev;
                    if (prev[2] - prev[0] + 1) as usize == width {
                        pos[1] += 1;
                        pos[2] = pos[0]
                    } else {
                        pos[2] += 1
                    }
                }
            }
            positions.push(pos);
            ids.push(id);
            meta.extend(encode(id));
            for axis in pos {
                meta.extend(encode(axis));
            }
        }
        let mut ropes = HashMap::new();
        for (kind, r) in &t.rope_parameters {
            ropes.insert(kind.clone(), Rotary::new(&positions, r, dev)?);
        }
        // A sparse decode only needs the selected slots, irrespective of prefix length.
        let slot_ids = if past >= t.index_topk && past > n.saturating_mul(t.index_topk) {
            Some(Tensor::from_slice(&slots, slots.len(), dev)?)
        } else {
            None
        };
        Ok(Self {
            replay: None,
            ids,
            media,
            n,
            past,
            slots,
            slot_ids,
            meta: Tensor::from_vec(meta, (n, META), dev)?,
            ropes,
            history,
        })
    }

    fn read(
        &self,
        c: &Cache,
        range: std::ops::Range<usize>,
        stride: usize,
        offset: usize,
        width: usize,
    ) -> Result<Tensor> {
        let (k, v) = halves(c)?;
        let slots: Vec<_> = self.slots[range].iter().step_by(stride).copied().collect();
        let idx = Tensor::from_slice(&slots, slots.len(), k.device())?;
        let split = k.dim(1)?;
        if offset >= split {
            return gather_rows(&v, &idx)?
                .narrow(1, offset - split, width)?
                .contiguous();
        }
        Tensor::cat(&[gather_rows(&k, &idx)?, gather_rows(&v, &idx)?], 1)?
            .narrow(1, offset, width)?
            .contiguous()
    }
    fn write(&self, c: &Cache, rows: &Tensor, first: bool) -> Result<()> {
        let (k, v) = halves(c)?;
        let split = k.dim(1)?;
        let used = rows.dim(1)? + if first { META } else { 0 };
        let pad = (2 * split)
            .checked_sub(used)
            .ok_or_else(|| candle_core::Error::Msg("Hy4 cache row too small".into()))?;
        let mut rows = rows.pad_with_zeros(1, 0, pad)?;
        if first {
            rows = Tensor::cat(&[&rows, &self.meta.to_dtype(rows.dtype())?], 1)?;
        }
        if let Some(plan) = &self.replay {
            for (part, dst) in [&k, &v].iter().enumerate() {
                attention_rs::qwen4::qsa_store_groups(
                    &rows.narrow(1, part * split, split)?,
                    dst,
                    &plan.destination,
                )?;
            }
            return Ok(());
        }
        let mut j = 0;
        while j < self.n {
            let slot = self.slots[self.past + j] as usize;
            let mut len = 1;
            while j + len < self.n && self.slots[self.past + j + len] as usize == slot + len {
                len += 1;
            }
            for (part, dst) in [&k, &v].iter().enumerate() {
                dst.slice_set(
                    &rows
                        .narrow(0, j, len)?
                        .narrow(1, part * split, split)?
                        .contiguous()?,
                    0,
                    slot,
                )?;
            }
            j += len;
        }
        Ok(())
    }
}

struct Indexer {
    q: Linear,
    k: Linear,
    norm: RmsNorm,
    gate: Linear,
    value: Linear,
    ape: Tensor,
    pooled: RmsNorm,
    heads: Linear,
    h: usize,
    d: usize,
    group: usize,
    budget: usize,
}
impl Indexer {
    fn load(v: VarBuilderX, c: &Config, t: &Text, dt: DType) -> Result<Self> {
        let (d, h, group) = (
            t.index_head_dim,
            t.index_n_heads,
            t.compressed_indexer_compress_ratio,
        );
        Ok(Self {
            q: linear(&v, "query_projection", t.q_lora_rank, h * d, dt, false)?,
            k: linear(&v, "token_key_projection", c.hidden_size, d, dt, false)?,
            norm: norm(&v, "token_key_norm", d, c.rms_norm_eps, dt)?,
            gate: linear(&v, "key_gate_projection", d, d, DType::F32, false)?,
            value: linear(&v, "key_value_projection", d, d, DType::F32, false)?,
            ape: weight(&v, "intra_group_ape", (group, d), DType::F32)?,
            pooled: norm(&v, "key_norm", d, c.rms_norm_eps, DType::F32)?,
            heads: linear(&v, "head_weight_projection", c.hidden_size, h, dt, false)?,
            h,
            d,
            group,
            budget: t.index_topk,
        })
    }
    fn pool(&self, all: &Tensor, count: usize, rope: &Rotary, start: usize) -> Result<Tensor> {
        let (g, d) = (self.group, self.d);
        let full = all.narrow(0, 0, count * g)?.to_dtype(DType::F32)?;
        let values = self.value.forward(&full)?.reshape((count, g, d))?;
        let gates = self
            .gate
            .forward(&full)?
            .reshape((count, g, d))?
            .broadcast_add(&self.ape)?;
        let pooled = (candle_nn::ops::softmax(&gates, 1)? * values)?.sum(1)?;
        rope.apply(
            &self
                .pooled
                .forward(&pooled)?
                .to_dtype(all.dtype())?
                .unsqueeze(1)?,
            start,
            g,
        )
    }
    // The last slot in each complete group holds its pooled key. Partial
    // groups keep the raw keys so a later chunk can finish the same pool.
    fn keys(
        &self,
        x: &Tensor,
        s: &Step,
        cache: Option<&Cache>,
        offset: usize,
        rope: &Rotary,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let raw = self.norm.forward(&self.k.forward(x)?)?;
        let (g, d) = (self.group, self.d);
        let tail = s.past % g;
        let total = s.past + s.n;
        let count = (tail + s.n) / g;
        let mut complete = Vec::new();
        let prefix = || {
            cache.ok_or_else(|| candle_core::Error::Msg("Missing compressed index prefix".into()))
        };
        if let Some(plan) = &s.replay {
            let (k, v) = halves(prefix()?)?;
            let col = offset
                .checked_sub(k.dim(1)?)
                .ok_or_else(|| candle_core::Error::Msg("Index keys cross a cache plane".into()))?;
            let read = |idx: &Tensor| gather_rows(&v, idx)?.narrow(1, col, d);
            let all = Tensor::cat(&[&read(&plan.tail)?, &raw], 0)?;
            let pooled = self.pool(&all, 1, rope, s.history + 1 - g)?.squeeze(1)?;
            let key = plan
                .complete
                .to_dtype(DType::U8)?
                .broadcast_as(raw.shape())?
                .where_cond(&pooled, &raw)?;
            let groups = plan
                .prior
                .as_ref()
                .map(|ids| read(ids)?.contiguous())
                .transpose()?;
            return Ok((key, groups));
        }
        if total > self.budget && s.past >= g {
            complete.push(s.read(prefix()?, g - 1..s.past, g, offset, d)?);
        }
        let new_keys = if count == 0 {
            raw
        } else {
            let all = if tail == 0 {
                raw
            } else {
                Tensor::cat(
                    &[s.read(prefix()?, s.past - tail..s.past, 1, offset, d)?, raw],
                    0,
                )?
            };
            let k = self.pool(&all, count, rope, s.history - tail)?;
            complete.push(k.squeeze(1)?);
            let prefix = all
                .narrow(0, 0, count * g)?
                .reshape((count, g, d))?
                .narrow(1, 0, g - 1)?;
            let rows = Tensor::cat(&[prefix, k], 1)?.reshape((count * g, d))?;
            let rem = (s.n + tail) % g;
            let rows = if rem > 0 {
                Tensor::cat(&[rows, all.narrow(0, count * g, rem)?], 0)?
            } else {
                rows
            };
            rows.narrow(0, tail, s.n)?
        };
        let groups = if total > self.budget {
            let keys = Tensor::cat(&complete, 0)?;
            Some(if s.n == 1 {
                keys
            } else {
                keys.to_dtype(DType::F32)?
            })
        } else {
            None
        };
        Ok((new_keys, groups))
    }
    fn select(
        &self,
        q: &Tensor,
        weights: &Tensor,
        keys: &Tensor,
        start: usize,
        replay: Option<&DecodeInputs>,
    ) -> Result<Tensor> {
        let n = q.dim(0)?;
        let g = self.group;
        let groups = (start + n - 1) / g;
        let keys = keys.narrow(0, 0, groups)?;
        let scale = ((self.h * self.d) as f64).sqrt();
        // Reduce each group's dot products independently, so padding the
        // table for replay cannot change the reduction order of visible keys.
        let scores = if n == 1
            && q.device().is_cuda()
            && q.dtype() == DType::BF16
            && keys.dtype() == DType::BF16
            && weights.dtype() == DType::BF16
        {
            attention_rs::deepseek_v4::indexer_scores_decode(
                &q.contiguous()?,
                &keys.contiguous()?,
                &weights.contiguous()?,
                self.h,
                self.d,
                groups,
                scale.recip() as f32,
            )?
            .unsqueeze(0)?
        } else {
            let q = q.reshape((n * self.h, self.d))?.to_dtype(DType::F32)?;
            let scores = q
                .matmul(&keys.to_dtype(DType::F32)?.t()?)?
                .relu()?
                .reshape((n, self.h, groups))?;
            let weights = (weights.to_dtype(DType::F32)? / scale)?;
            weights.unsqueeze(1)?.matmul(&scores)?.squeeze(1)?
        };
        let dev = q.device();
        let (own, masked, offsets) = if let Some(plan) = replay {
            attention_rs::qwen4::qsa_mask_scores(&scores, &plan.own)?;
            (plan.own.reshape((1, 1))?, scores, plan.offsets.clone())
        } else {
            let own = Tensor::from_vec(
                (start..start + n).map(|p| (p / g) as u32).collect(),
                (n, 1),
                dev,
            )?;
            let valid = Tensor::arange(0u32, groups as u32, dev)?
                .unsqueeze(0)?
                .broadcast_lt(&own)?;
            let masked = valid.where_cond(
                &scores,
                &Tensor::full(f32::NEG_INFINITY, scores.shape(), dev)?,
            )?;
            (own, masked, Tensor::arange(0f32, g as f32, dev)?)
        };
        let prior = select_prior(&masked, self.budget / g - 1)?;
        let group_ids = Tensor::cat(&[prior, own], 1)?;
        let starts = (group_ids.to_dtype(DType::F32)? * g as f64)?.unsqueeze(2)?;
        starts
            .broadcast_add(&offsets)?
            .flatten_from(1)?
            .to_dtype(DType::U32)
    }
}

pub(super) struct Attention {
    qa: Linear,
    qn: RmsNorm,
    qb: Linear,
    kv: Linear,
    kn: RmsNorm,
    wk: Tensor,
    wv: Tensor,
    gate: Linear,
    out: Linear,
    sink: Tensor,
    index: Option<Indexer>,
    reduce: Option<AllReduce>,
    kind: String,
    h: usize,
    r: usize,
    rope: usize,
    nope: usize,
    window: usize,
    first: bool,
}
impl Attention {
    pub fn load(
        v: VarBuilderX,
        c: &Config,
        t: &Text,
        i: usize,
        comm: Rc<Comm>,
        dt: DType,
    ) -> Result<Self> {
        let kind = t.layer_types[i].clone();
        let sliding = kind == "sliding_attention";
        let heads = if sliding {
            t.swa_num_attention_heads
        } else {
            c.num_attention_heads
        };
        let (rank, world) = (comm.rank(), comm.world_size());
        if heads % world != 0 {
            candle_core::bail!("Hy4 attention heads must divide across ranks")
        }
        let h = heads / world;
        let (d, a, r, nope, rope, val) = (
            c.hidden_size,
            t.q_lora_rank,
            t.kv_lora_rank,
            t.qk_nope_head_dim,
            t.qk_rope_head_dim,
            t.v_head_dim,
        );
        let col = |name: &str, input, output| -> Result<Linear> {
            Ok(Linear::new(
                v.get_with_hints_dtype((heads * output, input), name, shard(0, rank, world), dt)?,
                None,
            ))
        };
        let kvb = v
            .get_with_hints_dtype(
                (heads * (nope + val), r),
                "kv_b_proj.weight",
                shard(0, rank, world),
                dt,
            )?
            .reshape((h, nope + val, r))?;
        Ok(Self {
            qa: linear(&v, "q_a_proj", d, a, dt, false)?,
            qn: norm(&v, "q_a_layernorm", a, c.rms_norm_eps, dt)?,
            qb: col("q_b_proj.weight", a, nope + rope)?,
            kv: linear(&v, "kv_a_proj_with_mqa", d, r + rope, dt, false)?,
            kn: norm(&v, "kv_a_layernorm", r, c.rms_norm_eps, dt)?,
            wk: kvb.narrow(1, 0, nope)?.contiguous()?,
            wv: kvb.narrow(1, nope, val)?.contiguous()?.t()?,
            gate: col("linear_gate.weight", d, val)?,
            out: Linear::new(
                v.get_with_hints_dtype(
                    (d, heads * val),
                    "o_proj.weight",
                    shard(1, rank, world),
                    dt,
                )?,
                None,
            ),
            sink: v.get_with_hints_dtype(
                heads,
                "learnable_sink_param",
                shard(0, rank, world),
                DType::F32,
            )?,
            index: if sliding {
                None
            } else {
                Some(Indexer::load(v.pp("compressed_indexer"), c, t, dt)?)
            },
            reduce: (world > 1).then(|| AllReduce::new(comm)),
            h,
            r,
            rope,
            nope,
            kind,
            window: t.sliding_window,
            first: i == 0,
        })
    }
    pub fn forward(&self, x: &Tensor, s: &Step, cache: Option<&Cache>) -> Result<Tensor> {
        let rope = &s.ropes[&self.kind];
        let qa = self.qn.forward(&self.qa.forward(x)?)?;
        let q = self
            .qb
            .forward(&qa)?
            .reshape((s.n, self.h, self.nope + self.rope))?;
        let kv = self.kv.forward(x)?;
        let latent = self.kn.forward(&kv.narrow(1, 0, self.r)?.contiguous()?)?;
        let kr = rope
            .apply(
                &kv.narrow(1, self.r, self.rope)?.unsqueeze(1)?,
                s.history,
                1,
            )?
            .squeeze(1)?;
        let current = Tensor::cat(&[latent, kr], 1)?;
        let width = self.r + self.rope;
        let (rows, selection) = if let Some(idx) = &self.index {
            let (key, groups) = idx.keys(x, s, cache, width, rope)?;
            let selection = if let Some(groups) = groups {
                let iq = rope.apply(
                    &idx.q.forward(&qa)?.reshape((s.n, idx.h, idx.d))?,
                    s.history,
                    1,
                )?;
                let weights = idx.heads.forward(x)?;
                Some((idx, iq, weights, groups))
            } else {
                None
            };
            (Tensor::cat(&[&current, &key], 1)?, selection)
        } else {
            (current.clone(), None)
        };
        if let Some(c) = cache {
            s.write(c, &rows, self.first)?;
        }
        let base = if self.index.is_none() {
            s.past.saturating_sub(self.window - 1)
        } else {
            0
        };
        let keys = match (cache, &s.replay, &self.index, &s.slot_ids) {
            (Some(c), Some(plan), None, _) => Latents::Padded(c, &plan.window),
            (Some(c), Some(_), Some(_), Some(slots)) => Latents::Padded(c, slots),
            (Some(c), None, Some(_), Some(slots)) => Latents::Paged(c, slots),
            (Some(c), _, _, _) if s.past > base => Latents::Contiguous(Tensor::cat(
                &[s.read(c, base..s.past, 1, 0, width)?, current],
                0,
            )?),
            _ => Latents::Contiguous(current),
        };
        // Absorb W_K into queries, and apply W_V only after the weighted latent sum.
        let qn = q
            .narrow(2, 0, self.nope)?
            .transpose(0, 1)?
            .contiguous()?
            .matmul(&self.wk)?;
        let qr = rope
            .apply(&q.narrow(2, self.nope, self.rope)?, s.history, 1)?
            .transpose(0, 1)?;
        let q = Tensor::cat(&[qn, qr], 2)?;
        // Bound attention and FP32 index score workspaces independently of
        // context length. Each DSA query may gather a different set of rows.
        const MAX_INDEX_SCORES: usize = 16 * 1024 * 1024;
        let mut parts = Vec::new();
        let mut off = 0;
        while off < s.n {
            let pos = s.past + off;
            let mut len = (s.n - off).min(1024);
            let selected = if let Some((idx, iq, w, groups)) = &selection {
                if pos >= idx.budget {
                    len = len.min((MAX_INDEX_SCORES / (groups.dim(0)? * idx.h)).max(1));
                    Some(idx.select(
                        &iq.narrow(0, off, len)?,
                        &w.narrow(0, off, len)?,
                        groups,
                        pos,
                        s.replay.as_ref(),
                    )?)
                } else {
                    len = len.min(idx.budget - pos);
                    None
                }
            } else {
                None
            };
            let window = self.index.is_none().then_some(self.window);
            parts.push(attend(
                &q.narrow(1, off, len)?.contiguous()?,
                &keys,
                &self.sink,
                self.r,
                (self.nope + self.rope) as f64,
                pos - base,
                window,
                selected.as_ref(),
            )?);
            off += len;
        }
        let y = Tensor::cat(&parts, 1)?
            .matmul(&self.wv)?
            .transpose(0, 1)?
            .contiguous()?
            .flatten_from(1)?;
        let out = self.out.forward(&(y * sigmoid(&self.gate.forward(x)?)?)?)?;
        match &self.reduce {
            Some(r) => r.apply(&out),
            None => Ok(out),
        }
    }
}

// Q is [heads, queries, latent + rotary]. Gather only selected key rows
// for DSA, or use a shared contiguous interval for a causal window.
fn attend(
    q: &Tensor,
    keys: &Latents,
    sink: &Tensor,
    r: usize,
    scale_dim: f64,
    start: usize,
    window: Option<usize>,
    selected: Option<&Tensor>,
) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if q.device().is_cuda() {
        let run = |k: &Tensor, planes: Option<(&Tensor, &Tensor)>| {
            attention_rs::mla::latent_attention(
                q,
                k,
                planes,
                sink,
                r,
                scale_dim.sqrt().recip() as f32,
                start,
                window,
                selected,
            )
        };
        let out = match keys {
            Latents::Contiguous(k) => run(k, None)?,
            Latents::Paged(cache, slots) | Latents::Padded(cache, slots) => {
                let (k, v) = halves(cache)?;
                run(&k, Some((&v, slots)))?
            }
        };
        if let Some(out) = out {
            return Ok(out);
        }
    }
    if matches!(keys, Latents::Padded(..)) {
        candle_core::bail!("Padded attention needs the fused latent kernel")
    }
    // The portable path materializes gathered rows and probabilities. Bound
    // its temporary storage independently of the fused kernel's query tile.
    let n = q.dim(1)?;
    let chunk = if selected.is_some() { 32 } else { 128 };
    let mut parts = Vec::new();
    for off in (0..n).step_by(chunk) {
        let len = chunk.min(n - off);
        let ids = selected.map(|v| v.narrow(0, off, len)).transpose()?;
        parts.push(attend_unfused(
            &q.narrow(1, off, len)?.contiguous()?,
            keys,
            sink,
            r,
            scale_dim,
            start + off,
            window,
            ids.as_ref(),
        )?);
    }
    Tensor::cat(&parts, 1)
}

fn attend_unfused(
    q: &Tensor,
    keys: &Latents,
    sink: &Tensor,
    r: usize,
    scale_dim: f64,
    start: usize,
    window: Option<usize>,
    selected: Option<&Tensor>,
) -> Result<Tensor> {
    let (h, n, d) = q.dims3()?;
    let dev = q.device();
    let pos = Tensor::arange(start as u32, (start + n) as u32, dev)?.unsqueeze(1)?;
    let (scores, values, mask) = if let Some(ids) = selected {
        let k = ids.dim(1)?;
        let valid = ids.broadcast_le(&pos)?;
        let safe = valid.where_cond(ids, &ids.zeros_like()?)?;
        let ids = safe.flatten_all()?;
        let rows = keys.gather(&ids, d)?.reshape((n, k, d))?;
        let scores = q.transpose(0, 1)?.contiguous()?.matmul(&rows.t()?)?;
        (scores, rows, valid.unsqueeze(1)?)
    } else {
        let left = window.map_or(0, |w| (start + 1).saturating_sub(w));
        let Latents::Contiguous(keys) = keys else {
            candle_core::bail!("Missing sparse selection for paged latent attention")
        };
        let rows = keys.narrow(0, left, start + n - left)?;
        let cols = Tensor::arange(left as u32, (start + n) as u32, dev)?.unsqueeze(0)?;
        let mut valid = cols.broadcast_le(&pos)?;
        if let Some(w) = window {
            let end =
                Tensor::arange((left + w) as u32, (start + n + w) as u32, dev)?.unsqueeze(0)?;
            valid = (valid * end.broadcast_gt(&pos)?)?;
        }
        let scores = q
            .reshape((h * n, d))?
            .matmul(&rows.t()?)?
            .reshape((h, n, ()))?;
        (
            scores,
            rows.narrow(1, 0, r)?.contiguous()?,
            valid.unsqueeze(0)?,
        )
    };
    let scores = (scores.to_dtype(DType::F32)? / scale_dim.sqrt())?;
    let mask = mask.broadcast_as(scores.shape())?;
    let logits = mask.where_cond(
        &scores,
        &Tensor::full(f32::NEG_INFINITY, scores.shape(), dev)?,
    )?;
    let sinks = if selected.is_some() {
        sink.reshape((1, h, 1))?.broadcast_as((n, h, 1))?
    } else {
        sink.reshape((h, 1, 1))?.broadcast_as((h, n, 1))?
    };
    let p = candle_nn::ops::softmax_last_dim(
        &Tensor::cat(&[&logits, &sinks.contiguous()?], 2)?.contiguous()?,
    )?
    .narrow(2, 0, logits.dim(2)?)?
    .contiguous()?
    .to_dtype(q.dtype())?;
    if selected.is_some() {
        p.matmul(&values)?
            .narrow(2, 0, r)?
            .transpose(0, 1)?
            .contiguous()
    } else {
        p.reshape((h * n, ()))?.matmul(&values)?.reshape((h, n, r))
    }
}

// A ReLU indexer can assign identical zero scores to many groups. Prefer
// lower group IDs on ties, independent of how the scheduler chunks a prompt.
fn select_prior(scores: &Tensor, k: usize) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if scores.device().is_cuda() {
        return attention_rs::qwen4::qsa_select_topk(scores, k);
    }
    let (n, d) = scores.dims2()?;
    let mut ids = Vec::with_capacity(n * k);
    for row in scores.to_vec2::<f32>()? {
        let mut order = (0..d).collect::<Vec<_>>();
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
        ids.extend(order[..k].iter().map(|&j| j as u32));
    }
    Tensor::from_vec(ids, (n, k), scores.device())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    fn fused_latent_matches_unfused_across_tiles_and_pages() -> Result<()> {
        let dev = &Device::new_cuda(0)?;
        if attention_rs::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
            return Ok(());
        }
        let (h, d, r) = (16, 576, 512);
        let sink = Tensor::arange(0f32, h as f32, dev)?.affine(0.5, -3.)?;
        for dtype in [DType::BF16, DType::F16] {
            let random = |shape: Vec<usize>| Tensor::randn(0f32, 0.6, shape, dev)?.to_dtype(dtype);
            let rows = random(vec![352, d])?;
            let flat = Latents::Contiguous(rows.clone());
            // Reverse the physical page order, and put unused index keys
            // after the rotary suffix. The latent crosses the plane boundary.
            let slots = Tensor::from_vec(
                (0..352u32).map(|i| (10 - i / 32) * 32 + i % 32).collect(),
                352,
                dev,
            )?;
            let cache = rows
                .index_select(&slots, 0)?
                .pad_with_zeros(1, 0, 128)?
                .reshape((11, 32, 1, 704))?;
            let pages = (
                cache.narrow(3, 0, 352)?.contiguous()?,
                cache.narrow(3, 352, 352)?.contiguous()?,
            );
            let paged = Latents::Paged(&pages, &slots);
            // Padded replay tables must mask both the physical tail and
            // future members of a partially filled compression group.
            let padded_slots = Tensor::cat(&[&slots, &Tensor::full(u32::MAX, 160, dev)?], 0)?;
            let padded = Latents::Padded(&pages, &padded_slots);
            let query = random(vec![h, 1, d])?;
            let selected = Tensor::new(&[[0u32, 31, 173, 350, 351, 352, 353]], dev)?;
            for ids in [None, Some(&selected)] {
                let expected = attend(&query, &flat, &sink, r, 256., 351, None, ids)?;
                let actual = attend(&query, &padded, &sink, r, 256., 511, None, ids)?;
                let diff = (expected.to_dtype(DType::F32)? - actual.to_dtype(DType::F32)?)?;
                assert!(diff.abs()?.max_all()?.to_scalar::<f32>()? < 0.016);
            }
            for &(n, start) in &[(1, 351), (257, 95), (25, 0)] {
                let q = random(vec![h, n, d])?;
                // Include future IDs and one entirely masked tile.
                let ids = Tensor::from_vec(
                    (0..n)
                        .flat_map(|i| {
                            (0..97).map(move |j| {
                                if j < 32 {
                                    u32::MAX
                                } else {
                                    ((i + 13 * j) % 352) as u32
                                }
                            })
                        })
                        .collect(),
                    (n, 97),
                    dev,
                )?;
                for (keys, selected, window) in [
                    (&paged, Some(&ids), None),
                    (&flat, None, Some(51)),
                    (&flat, None, None),
                ] {
                    let reference =
                        attend_unfused(&q, &flat, &sink, r, 256., start, window, selected)?
                            .to_dtype(DType::F32)?;
                    let actual = attend(&q, keys, &sink, r, 256., start, window, selected)?
                        .to_dtype(DType::F32)?;
                    let diff = (&reference - &actual)?.abs()?;
                    let max = diff.max_all()?.to_scalar::<f32>()?;
                    let mean = diff.mean_all()?.to_scalar::<f32>()?;
                    assert!(
                        max < 0.016 && mean < 0.001,
                        "{dtype:?} {n} {window:?} max={max} mean={mean}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn sliding_and_sparse_attention_include_zero_value_sink() -> Result<()> {
        let dev = &Device::Cpu;
        // Scores are zero, including the learned sink, so each visible row and
        // the zero-valued sink get equal weight.
        let q = Tensor::zeros((1, 2, 2), DType::F32, dev)?;
        let sink = Tensor::zeros(1, DType::F32, dev)?;
        let rows = Latents::Contiguous(Tensor::new(
            &[[3f32, 0.], [6., 0.], [9., 0.], [12., 0.]],
            dev,
        )?);
        let y = attend(&q, &rows, &sink, 1, 2., 2, Some(2), None)?;
        assert_eq!(y.flatten_all()?.to_vec1::<f32>()?, [5., 7.]);
        // The final ID in query 0 is in its own group but in the future.
        let selected = Tensor::new(&[[0u32, 2, 3], [0, 2, 3]], dev)?;
        let z = attend(&q, &rows, &sink, 1, 2., 2, None, Some(&selected))?;
        assert_eq!(z.flatten_all()?.to_vec1::<f32>()?, [4., 6.]);
        Ok(())
    }

    #[test]
    fn sparse_decode_gathers_only_selected_physical_slots() -> Result<()> {
        let dev = &Device::Cpu;
        let a = Tensor::new(&[[2f32], [6.], [4.], [8.]], dev)?;
        let b = Tensor::new(&[[5f32], [3.], [1.], [7.]], dev)?;
        let pages = (a.reshape((2, 2, 1, 1))?, b.reshape((2, 2, 1, 1))?);
        let slots = Tensor::new(&[2u32, 3, 0, 1], dev)?;
        let paged = Latents::Paged(&pages, &slots);
        let ids = Tensor::new(&[0u32, 2, 3], dev)?;
        let rows = paged.gather(&ids, 2)?;
        assert_eq!(rows.to_vec2::<f32>()?, [[4., 1.], [2., 5.], [6., 3.]]);
        Ok(())
    }

    #[test]
    fn group_cutoff_is_independent_of_future_groups() -> Result<()> {
        for n in [4, 7, 16] {
            let mut scores = vec![0f32, 0., 1., 0.];
            scores.resize(n, f32::NEG_INFINITY);
            let scores = Tensor::from_vec(scores, (1, n), &Device::Cpu)?;
            assert_eq!(
                select_prior(&scores, 3)?.flatten_all()?.to_vec1::<u32>()?,
                [2, 0, 1]
            );
        }
        Ok(())
    }

    #[test]
    fn cache_keeps_ngram_and_image_coordinates_across_pages() -> Result<()> {
        let dev = &Device::Cpu;
        let t:Text=serde_json::from_value(serde_json::json!({
            "hc_mult":4,"hc_eps":1e-6,"hc_magnitude":2,
            "q_lora_rank":8,"kv_lora_rank":4,"qk_nope_head_dim":2,"qk_rope_head_dim":2,
            "v_head_dim":4,"swa_num_attention_heads":2,"sliding_window":4,
            "index_n_heads":2,"index_head_dim":4,"index_topk":8,"compressed_indexer_compress_ratio":4,
            "layer_types":["deepseek_sparse_attention"],"mlp_layer_types":["dense"],
            "rope_parameters":{"deepseek_sparse_attention":{"rope_theta":10000,"mrope_section":[1,0,0]}},
            "routed_expert_hidden_size":8,"swiglu_limit":10,
            "engram_layer_ids":[],"engram_layer_head_vocab_sizes":{},
            "engram_n_embed_per_ngram":8,"engram_n_head_per_ngram":2,
            "engram_max_ngram_size":3,"engram_pad_id":0,"engram_seed":0
        })).unwrap();
        let cache = (
            Tensor::zeros((3, 2, 1, 16), DType::F32, dev)?,
            Tensor::zeros((3, 2, 1, 16), DType::F32, dev)?,
        );
        let blocks = vec![2, 0, 1];
        let step = |ids: &[u32], past| {
            Step::new(
                ids,
                past,
                Some(&blocks),
                Some(&cache),
                &t,
                [120120, 120124],
                &mut std::iter::repeat(3),
                dev,
            )
        };
        let start = step(&[120000, 120120, 120120, 120120], 0)?;
        let rows = Tensor::arange(0f32, 40., dev)?.reshape((4, 10))?;
        start.write(&cache, &rows, true)?;
        let next = step(&[120120], 4)?;
        assert_eq!(next.ids, [120120; 4]);
        let metadata = next.meta.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(
            [
                decode(&metadata[3..]),
                decode(&metadata[6..]),
                decode(&metadata[9..])
            ],
            [1, 2, 1]
        );
        let restored = next.read(&cache, 0..4, 1, 0, 10)?;
        assert_eq!(restored.to_vec2::<f32>()?, rows.to_vec2::<f32>()?);
        assert_eq!(decode(&encode(1048575)), 1048575);
        Ok(())
    }
}

use super::*;
use candle_core::safetensors::MmapedSafetensors;
use half::bf16;
use rayon::prelude::*;

// Checkpoint hashes use NumPy SeedSequence (four 32-bit pool words) and
// PCG64, followed by bounded int64 draws. The seed is a layer number offset.
fn multipliers(seed: u64, vocab: u64, count: usize) -> Vec<u64> {
    fn hash(x: u32, c: &mut u32, m: u32) -> u32 {
        let y = x ^ *c;
        *c = c.wrapping_mul(m);
        let y = y.wrapping_mul(*c);
        y ^ (y >> 16)
    }
    let mut c = 0x43b0d7e5;
    let mut pool = [seed as u32, (seed >> 32) as u32, 0, 0].map(|x| hash(x, &mut c, 0x931e8875));
    for i in 0..4 {
        for j in 0..4 {
            if i != j {
                let y = hash(pool[i], &mut c, 0x931e8875);
                let z = 0xca01f9ddu32
                    .wrapping_mul(pool[j])
                    .wrapping_sub(0x4973f715u32.wrapping_mul(y));
                pool[j] = z ^ (z >> 16);
            }
        }
    }
    let mut c = 0x8b51f9dd;
    let words: [u32; 8] = std::array::from_fn(|i| hash(pool[i % 4], &mut c, 0x58f38ded));
    let wide = |i: usize| {
        words[i] as u128
            | ((words[i + 1] as u128) << 32)
            | ((words[i + 2] as u128) << 64)
            | ((words[i + 3] as u128) << 96)
    };
    let inc = (wide(4).rotate_left(64) << 1) | 1;
    let advance = |s: u128| {
        s.wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(inc)
    };
    let mut state = advance(inc.wrapping_add(wide(0).rotate_left(64)));
    let bound = (i64::MAX as u64 / vocab / 2).max(1);
    let threshold = bound.wrapping_neg() % bound;
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        state = advance(state);
        let bits = ((state >> 64) as u64 ^ state as u64).rotate_right((state >> 122) as u32);
        let product = (bits as u128) * (bound as u128);
        if product as u64 >= threshold {
            values.push(2 * ((product >> 64) as u64) + 1);
        }
    }
    values
}

// Quantization-aware training rounds each looked-up vector to finite E4M3.
// Do this on the selected rows only, including on devices without FP8.
fn round_trip(row: &mut [f32]) {
    let bf = |x| bf16::from_f32(x).to_f32();
    let max = row.iter().fold(1e-12f32, |m, x| m.max(x.abs()));
    let scale = bf(max / 448.);
    for x in row {
        let z = bf(*x / scale).clamp(-448., 448.);
        let exponent = (((z.abs().to_bits() >> 23) as i32) - 127).max(-6);
        let step = f32::from_bits(((exponent + 124) as u32) << 23);
        *x = bf((z / step).round_ties_even() * step * scale);
    }
}

struct Branch {
    key: Linear,
    kn: RmsNorm,
    qn: RmsNorm,
    scale: Tensor,
}
pub(super) struct Engram {
    layer: usize,
    epsilon: Tensor,
    file: Arc<MmapedSafetensors>,
    name: String,
    lookup: Vec<u32>,
    mult: Vec<u64>,
    pad: u32,
    sizes: Vec<Vec<usize>>,
    norm: Tensor,
    value: Linear,
    gamma: RmsNorm,
    branches: Vec<Branch>,
}
impl Engram {
    pub fn load(
        file: Arc<MmapedSafetensors>,
        v: VarBuilderX,
        layer: usize,
        c: &Config,
        t: &Text,
        dt: DType,
    ) -> Result<Self> {
        let sizes = t
            .engram_layer_head_vocab_sizes
            .get(&layer.to_string())
            .ok_or_else(|| candle_core::Error::Msg("Missing Engram head vocabularies".into()))?
            .clone();
        let h = t.engram_n_head_per_ngram;
        let d = t.engram_n_embed_per_ngram / h;
        if sizes.len() + 1 != t.engram_max_ngram_size
            || sizes.iter().any(|a| a.len() != h || a.contains(&0))
            || d == 0
            || d * h != t.engram_n_embed_per_ngram
        {
            candle_core::bail!("Invalid Engram dimensions")
        }
        let name = format!("{}.multi_head_embedding.embedding.weight", v.prefix());
        let table = file.get(&name)?;
        if table.shape() != [sizes.iter().flatten().sum::<usize>(), d]
            || table.dtype() != DType::BF16.into()
        {
            candle_core::bail!("Expected BF16 Engram table {name}")
        }
        let map = file.get(&format!("{}.lookup_table", v.prefix()))?;
        if map.shape().len() != 1
            || map.data().len() != 4 * map.shape()[0]
            || map.shape()[0] <= t.engram_pad_id as usize
        {
            candle_core::bail!("Invalid Engram vocabulary map")
        }
        let lookup: Vec<_> = map
            .data()
            .chunks_exact(4)
            .map(|a| u32::from_le_bytes(a.try_into().unwrap()))
            .collect();
        let vocab = *lookup.iter().max().unwrap() as u64 + 1;
        if vocab > lookup.len() as u64 {
            candle_core::bail!("Invalid compressed vocabulary index")
        }
        let mult = multipliers(
            t.engram_seed + 10007 * layer as u64,
            vocab,
            t.engram_max_ngram_size,
        );
        let heads = sizes.len() * h;
        let norms = (0..heads)
            .map(|i| {
                weight(
                    &v,
                    &format!("lookup_per_head_norms.{i}.weight"),
                    d,
                    DType::F32,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let dim = c.hidden_size;
        let eps = f32::EPSILON as f64;
        let mut branches = Vec::new();
        for i in 0..t.hc_mult {
            branches.push(Branch {
                key: linear(&v, &format!("key_projs.{i}"), heads * d, dim, dt, true)?,
                kn: norm(&v, &format!("norm_key.{i}"), dim, eps, dt)?,
                qn: norm(&v, &format!("norm_query.{i}"), dim, eps, dt)?,
                scale: weight(&v, &format!("unified_per_hc_scales.{i}"), dim, dt)?,
            });
        }
        Ok(Self {
            layer,
            epsilon: Tensor::new(1e-6f32, norms[0].device())?,
            file,
            name,
            lookup,
            mult,
            pad: t.engram_pad_id,
            sizes,
            norm: Tensor::stack(&norms, 0)?,
            branches,
            value: linear(&v, "value_proj", heads * d, dim, dt, true)?,
            gamma: RmsNorm::new(weight(&v, "unified_pre_gamma", dim, dt)?, eps),
        })
    }
    pub(super) fn lookup(&self, ids: &[u32], n: usize) -> Result<(usize, Vec<f32>)> {
        let table = self.file.get(&self.name)?;
        let (heads, d) = self.norm.dims2()?;
        let mut data = vec![0f32; n * heads * d];
        let pad = self.lookup[self.pad as usize];
        let compressed = |i: usize| self.lookup.get(ids[i] as usize).copied().unwrap_or(pad) as u64;
        // Each token reads its own n-gram history. Decode stays on the
        // calling thread, while prefill can convert independent rows in parallel.
        let lookup = |(token, dst): (usize, &mut [f32])| {
            let i = ids.len() - n + token;
            let mut mixed = compressed(i) * self.mult[0];
            let mut offset = 0;
            for (j, sizes) in self.sizes.iter().enumerate() {
                let prev = i.checked_sub(j + 1).map_or(pad as u64, compressed);
                mixed ^= prev * self.mult[j + 1];
                for (col, &size) in sizes.iter().enumerate() {
                    let row = offset + (mixed % size as u64) as usize;
                    let bytes = &table.data()[row * d * 2..(row + 1) * d * 2];
                    let start = (j * sizes.len() + col) * d;
                    let vector = &mut dst[start..start + d];
                    for (out, b) in vector.iter_mut().zip(bytes.chunks_exact(2)) {
                        *out = bf16::from_le_bytes([b[0], b[1]]).to_f32();
                    }
                    round_trip(vector);
                    offset += size;
                }
            }
        };
        if n == 1 {
            lookup((0, &mut data));
        } else {
            data.par_chunks_mut(heads * d)
                .with_min_len(32)
                .enumerate()
                .for_each(lookup);
        }
        Ok((self.layer, data))
    }
    fn embeddings(&self, s: &Step, x: &Tensor) -> Result<Tensor> {
        let (heads, d) = self.norm.dims2()?;
        let z = if let Some(inputs) = &s.replay {
            inputs.embeddings[&self.layer].reshape((1, heads, d))?
        } else {
            Tensor::from_vec(self.lookup(&s.ids, s.n)?.1, (s.n, heads, d), x.device())?
        };
        let rms = (z.sqr()?.mean_keepdim(2)? + f32::EPSILON as f64)?.sqrt()?;
        z.broadcast_div(&rms)?
            .broadcast_mul(&self.norm)?
            .flatten_from(1)?
            .to_dtype(x.dtype())
    }
    pub fn forward(&self, x: &Tensor, s: &Step) -> Result<Tensor> {
        let z = self.embeddings(s, x)?;
        let signal = self.gamma.forward(&self.value.forward(&z)?)?;
        let mut out = Vec::new();
        for (i, b) in self.branches.iter().enumerate() {
            let k = b.kn.forward(&b.key.forward(&z)?)?;
            let q =
                b.qn.forward(&x.narrow(1, i, 1)?.squeeze(1)?.contiguous()?)?;
            let dot = ((k * q)?.to_dtype(DType::F32)?.sum_keepdim(1)? / (x.dim(2)? as f64).sqrt())?;
            let gate =
                sigmoid(&(dot.abs()?.broadcast_maximum(&self.epsilon)?.sqrt()? * dot.sign()?)?)?
                    .to_dtype(x.dtype())?;
            out.push((signal.broadcast_mul(&gate)? + signal.broadcast_mul(&b.scale)?)?);
        }
        let mask = if let Some(inputs) = &s.replay {
            inputs.mask.clone()
        } else {
            let mask: Vec<f32> = s.ids[s.ids.len() - s.n..]
                .iter()
                .map(|&id| {
                    if id == self.pad || s.media.contains(&id) {
                        0.
                    } else {
                        1.
                    }
                })
                .collect();
            Tensor::from_vec(mask, (s.n, 1, 1), x.device())?
        }
        .to_dtype(x.dtype())?;
        x + Tensor::stack(&out, 1)?.broadcast_mul(&mask)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn e4m3_codes_round_to_even_including_subnormals() {
        let mut row = [448., 1.0625, 1.1875, -1.1875, 1. / 1024., 3. / 1024.];
        round_trip(&mut row);
        assert_eq!(row, [448., 1., 1.25, -1.25, 0., 1. / 256.]);
    }

    #[test]
    fn numpy_seed_sequence_and_bounded_draws() {
        assert_eq!(
            multipliers(20014, 120818, 3),
            [62749575316035, 30426722171175, 18574837598557]
        );
        assert_eq!(
            multipliers(320224, 120818, 3),
            [22330137526737, 12836963598171, 17229190754683]
        );
    }
}

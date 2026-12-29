use crate::candle::D;
use crate::candle::{DType, Error, Result, Tensor};
use crate::openai::sampling_params::SamplingParams;
#[cfg(feature = "cuda")]
use attention_rs::sort::ArgSortOp; //Use our custom sort kernel, fix kernel crash on A100
use rand::{distr::Distribution, SeedableRng};
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::Mutex;
#[derive(Clone, PartialEq, Debug)]
pub enum Sampling {
    ArgMax,
    All {
        temperature: f32,
    },
    TopK {
        k: usize,
        temperature: f32,
    },
    TopP {
        p: f32,
        minp: f32,
        temperature: f32,
    },
    TopKThenTopP {
        k: usize,
        p: f32,
        minp: f32,
        temperature: f32,
    },
}

pub struct LogitsProcessor {
    rng: Arc<Mutex<rand::rngs::StdRng>>,
    pub sampling: Sampling,
    #[cfg(feature = "cuda")]
    fast_sampler: Arc<std::sync::Mutex<attention_rs::sampler::Sampler>>,
}

impl LogitsProcessor {
    pub fn from_sampling(seed: u64, sampling: Sampling) -> Self {
        let rng = rand::rngs::StdRng::seed_from_u64(seed);
        Self {
            rng: Arc::new(Mutex::new(rng)),
            sampling,
            #[cfg(feature = "cuda")]
            fast_sampler: Arc::new(std::sync::Mutex::new(attention_rs::sampler::Sampler::new())),
        }
    }

    pub fn new(
        seed: u64,
        temperature: Option<f32>,
        top_k: Option<isize>,
        top_p: Option<f32>,
        min_p: Option<f32>,
    ) -> Self {
        let strategy = LogitsProcessor::get_strategy(temperature, top_k, top_p, min_p);
        Self::from_sampling(seed, strategy)
    }

    pub fn get_strategy(
        temperature: Option<f32>,
        top_k: Option<isize>,
        top_p: Option<f32>,
        min_p: Option<f32>,
    ) -> Sampling {
        let temperature = temperature.and_then(|v| if v < 1e-7 { None } else { Some(v) });
        let top_k: Option<usize> = top_k.filter(|&k| k > 0).map(|k| k as usize);

        let temperature: Option<f32> = temperature.filter(|&t| t > 0.0);

        let top_p = top_p.or_else(|| min_p.filter(|&p| p > 0.).map(|_| 1.));
        match (temperature, top_k, top_p) {
            (None, _, _) => Sampling::ArgMax,
            (Some(temperature), None, None) => Sampling::All { temperature },
            (Some(temperature), Some(k), None) => Sampling::TopK { k, temperature },
            (Some(temperature), None, Some(p)) => Sampling::TopP {
                p,
                minp: min_p.unwrap_or(0.),
                temperature,
            },
            (Some(temperature), Some(k), Some(p)) => Sampling::TopKThenTopP {
                k,
                p,
                minp: min_p.unwrap_or(0.),
                temperature,
            },
        }
    }

    fn sample_argmax(&self, logits: &Tensor) -> Result<Vec<u32>> {
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda() {
            return attention_rs::sampler::greedy_argmax(logits);
        }
        let next_tokens = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
        Ok(next_tokens)
    }

    fn sample_multinomial(&self, prs: &Vec<f32>) -> Result<u32> {
        let distr = rand::distr::weighted::WeightedIndex::new(prs).map_err(Error::wrap)?;
        let mut rng = self.rng.lock().unwrap();
        let next_token = distr.sample(&mut *rng) as u32;
        Ok(next_token)
    }

    // Preserve token order for the final RNG draw. Most rows reach the
    // nucleus threshold in a small prefix. Sort the rest only if needed.
    fn retain_nucleus(prs: &mut [f32], p: f32) {
        if !(p > 0. && p < 1.) {
            return;
        }
        let mut order: Vec<_> = (0..prs.len()).collect();
        let compare = |&a: &usize, &b: &usize| prs[b].total_cmp(&prs[a]).then(a.cmp(&b));
        let prefix = 256.min(order.len());
        if prefix < order.len() {
            order.select_nth_unstable_by(prefix, compare);
        }
        order[..prefix].sort_unstable_by(compare);
        let mut sum = 0.;
        let mut keep = 0;
        while keep < order.len() && sum < p {
            if keep == prefix {
                order[prefix..].sort_unstable_by(compare);
            }
            sum += prs[order[keep]];
            keep += 1;
        }
        for &i in &order[keep..] {
            prs[i] = 0.;
        }
    }

    fn topk(scaled: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "metal")]
        if scaled.device().is_metal() && k <= 64 && scaled.dim(1)? > 4096 {
            return attention_rs::topk::vocab_topk(scaled, k);
        }
        #[cfg(feature = "cuda")]
        let sorted = if scaled.device().is_cuda() {
            scaled.arg_sort(false)?
        } else {
            scaled.arg_sort_last_dim(false)?
        };
        #[cfg(not(feature = "cuda"))]
        let sorted = scaled.arg_sort_last_dim(false)?;
        let ids = sorted.narrow(1, 0, k)?.contiguous()?;
        Ok((scaled.gather(&ids, 1)?, ids))
    }

    pub fn sample(
        &self,
        logits: &Tensor,
        sampling_params: &Option<SamplingParams>,
    ) -> Result<Vec<u32>> {
        let sampling = sampling_params.as_ref().map_or_else(
            || self.sampling.to_owned(),
            |param| {
                LogitsProcessor::get_strategy(
                    param.temperature,
                    param.top_k,
                    param.top_p,
                    param.min_p,
                )
            },
        );

        self.sample_batch(logits, &vec![sampling; logits.dim(0)?])
    }

    fn filter_min_p(probs: &mut [f32], strategy: &Sampling) {
        let minp = match *strategy {
            Sampling::TopP { minp, .. } | Sampling::TopKThenTopP { minp, .. } if minp > 0. => minp,
            _ => return,
        };
        let threshold = minp.min(1.) * probs.iter().copied().fold(0., f32::max);
        for p in probs {
            if *p < threshold {
                *p = 0.;
            }
        }
    }

    pub(crate) fn sample_batch(
        &self,
        logits: &Tensor,
        strategies: &[Sampling],
    ) -> Result<Vec<u32>> {
        let (batch, vocab) = logits.dims2()?;
        if batch == 0 || batch != strategies.len() || vocab == 0 {
            candle_core::bail!("expected a nonempty sampling strategy per logits row");
        }
        if strategies.iter().all(|s| s == &strategies[0]) {
            if strategies[0] == Sampling::ArgMax {
                return self.sample_argmax(&logits.to_dtype(DType::F32)?);
            }
            #[cfg(feature = "cuda")]
            if logits.device().is_cuda() {
                let fast = match strategies[0] {
                    Sampling::TopKThenTopP {
                        k,
                        p,
                        temperature,
                        minp: 0.,
                    } => Some((k, p, temperature)),
                    Sampling::TopK { k, temperature } => Some((k, 1., temperature)),
                    Sampling::TopP {
                        p,
                        temperature,
                        minp: 0.,
                    } => Some((256, p, temperature)),
                    _ => None,
                };
                if let Some((k, p, t)) =
                    fast.filter(|&(k, _, _)| (1..=256).contains(&k) && k <= vocab)
                {
                    use rand::RngCore;
                    let seed = self.rng.lock().unwrap().next_u64();
                    return self
                        .fast_sampler
                        .lock()
                        .unwrap()
                        .sample_cuda(logits, k, p, t, seed);
                }
            }
        }
        let dev = logits.device();
        let mut inv_temp = Vec::with_capacity(batch);
        let mut widths = Vec::with_capacity(batch);
        let mut top_p = Vec::with_capacity(batch);
        let mut limited = Vec::new();
        let mut full = Vec::new();
        for (row, strategy) in strategies.iter().enumerate() {
            let (temperature, k, p) = match *strategy {
                Sampling::ArgMax => (1., Some(1), None),
                Sampling::TopK { k, temperature } => (temperature, Some(k), None),
                Sampling::TopKThenTopP {
                    k, temperature, p, ..
                } => (temperature, Some(k), Some(p)),
                Sampling::All { temperature } => (temperature, None, None),
                Sampling::TopP { temperature, p, .. } => (temperature, None, Some(p)),
            };
            if k == Some(0) {
                candle_core::bail!("sampling top-k must be positive");
            }
            inv_temp.push((1.0 / f64::from(temperature)) as f32);
            widths.push(k.unwrap_or(vocab).min(vocab));
            top_p.push(p);
            if k.is_some() {
                limited.push(row as u32);
            } else {
                full.push(row as u32);
            }
        }
        let scaled = logits
            .to_dtype(DType::F32)?
            .broadcast_mul(&Tensor::from_vec(inv_temp, (batch, 1), dev)?)?;
        let select_rows = |rows: &[u32]| {
            if rows.len() == batch {
                Ok(scaled.clone())
            } else {
                scaled.index_select(&Tensor::from_slice(rows, rows.len(), dev)?, 0)
            }
        };
        let candidates = if let Some(k) = limited.iter().map(|&i| widths[i as usize]).max() {
            let (mut scores, indices) = Self::topk(&select_rows(&limited)?, k)?;
            if limited.iter().any(|&i| widths[i as usize] != k) {
                // Mask before softmax, so top-p sees the normalized top-k distribution.
                let mask: Vec<_> = limited
                    .iter()
                    .flat_map(|&row| {
                        let width = widths[row as usize];
                        (0..k).map(move |col| u8::from(col < width))
                    })
                    .collect();
                scores = Tensor::from_vec(mask, (limited.len(), k), dev)?.where_cond(
                    &scores,
                    &Tensor::full(f32::NEG_INFINITY, scores.shape(), dev)?,
                )?;
            }
            Some((indices, candle_nn::ops::softmax_last_dim(&scores)?))
        } else {
            None
        };
        let mut tokens = vec![0; batch];
        let mut probabilities = vec![Vec::new(); batch];
        let mut token_ids = vec![Vec::new(); batch];
        if !full.is_empty() {
            let mut prs =
                candle_nn::ops::softmax_last_dim(&select_rows(&full)?)?.to_vec2::<f32>()?;
            prs.par_iter_mut().enumerate().for_each(|(i, row)| {
                if let Some(p) = top_p[full[i] as usize] {
                    Self::retain_nucleus(row, p);
                    Self::filter_min_p(row, &strategies[full[i] as usize]);
                }
            });
            for (&row, row_probs) in full.iter().zip(prs) {
                probabilities[row as usize] = row_probs;
            }
        }
        if let Some((ids, probs)) = candidates {
            for ((&row, ids), mut probs) in limited
                .iter()
                .zip(ids.to_vec2::<u32>()?)
                .zip(probs.to_vec2::<f32>()?)
            {
                let i = row as usize;
                probs.truncate(widths[i]);
                Self::filter_top_p(&mut probs, top_p[i]);
                Self::filter_min_p(&mut probs, &strategies[i]);
                probabilities[i] = probs;
                token_ids[i] = ids;
            }
        }
        for i in 0..batch {
            tokens[i] = if strategies[i] == Sampling::ArgMax {
                token_ids[i][0]
            } else {
                let index = self.sample_multinomial(&probabilities[i])?;
                if token_ids[i].is_empty() {
                    index
                } else {
                    token_ids[i][index as usize]
                }
            };
        }
        Ok(tokens)
    }

    fn filter_top_p(probabilities: &mut [f32], top_p: Option<f32>) {
        if let Some(p) = top_p.filter(|&p| p > 0. && p < 1.) {
            let mut cumulative = 0.;
            for probability in probabilities {
                if cumulative >= p {
                    *probability = 0.;
                } else {
                    cumulative += *probability;
                }
            }
        }
    }

    pub fn apply_batch_repeat_penalty(
        &self,
        logits: &Tensor,
        frequency_penalties: Vec<f32>,
        presence_penalties: Vec<f32>,
        context: Vec<Vec<u32>>,
    ) -> Result<Tensor> {
        let (batch, vocab) = logits.dims2()?;
        if context.len() != batch
            || frequency_penalties.len() != batch
            || presence_penalties.len() != batch
        {
            candle_core::bail!("penalty parameters and history must match the logits batch");
        }
        let logits = logits.to_dtype(DType::F32)?;
        // Count only generated tokens. Send sparse updates to the device
        // instead of copying every vocabulary row to the host and back.
        let mut indices = Vec::new();
        let mut frequency = Vec::new();
        let mut presence = Vec::new();
        for (row, mut history) in context.into_iter().enumerate() {
            let freq = frequency_penalties[row];
            let pres = presence_penalties[row];
            if freq == 0.0 && pres == 0.0 {
                continue;
            }
            history.sort_unstable();
            for group in history.chunk_by(|a, b| a == b) {
                let token = group[0] as usize;
                if token < vocab {
                    indices.push(u32::try_from(row * vocab + token).map_err(Error::wrap)?);
                    frequency.push(-(group.len() as f32 * freq));
                    presence.push(-pres);
                }
            }
        }
        if indices.is_empty() {
            return Ok(logits);
        }
        let n = indices.len();
        let dev = logits.device();
        let ids = Tensor::from_vec(indices, n, dev)?;
        let mut adjusted = logits.flatten_all()?;
        // Keep the original two F32 subtraction steps, including rounding.
        for delta in [frequency, presence] {
            if delta.iter().any(|&x| x != 0.0) {
                adjusted = adjusted.scatter_add(&ids, &Tensor::from_vec(delta, n, dev)?, 0)?;
            }
        }
        adjusted.reshape((batch, vocab))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check_penalties(dev: &Device) -> Result<()> {
        let sampler = LogitsProcessor::from_sampling(42, Sampling::ArgMax);
        let logits = Tensor::ones((3, 5), DType::F32, dev)?;
        let result = sampler.apply_batch_repeat_penalty(
            &logits,
            vec![1., -0.5, 0.],
            vec![0., 1., 0.],
            vec![vec![3], vec![0, 2, 0, 8], vec![1]],
        )?;
        assert_eq!(
            result.to_vec2::<f32>()?,
            [[1., 1., 1., 0., 1.], [1., 1., 0.5, 1., 1.], [1.; 5]]
        );
        assert_eq!(logits.to_vec2::<f32>()?, [[1.; 5]; 3]);
        Ok(())
    }

    #[test]
    fn sparse_penalties_handle_singletons_duplicates_and_mixed_rows() -> Result<()> {
        check_penalties(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_penalties() -> Result<()> {
        check_penalties(&Device::new_cuda(0)?)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_penalties() -> Result<()> {
        check_penalties(&Device::new_metal(0)?)
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_topk_matches_full_sort_including_ties_and_tail() -> Result<()> {
        let dev = Device::new_metal(0)?;
        for (vocab, k) in [
            (4096, 1),
            (4097, 32),
            (16384, 128),
            (151936, 20),
            (32001, 64),
        ] {
            let values = (0..3 * vocab)
                .map(|i| match i / vocab {
                    0 => (i * 12347 % 100003) as f32,
                    1 => (i % 17) as f32,
                    _ if i % vocab == vocab - 1 => 1.,
                    _ => f32::NEG_INFINITY,
                })
                .collect();
            let logits = Tensor::from_vec(values, (3, vocab), &dev)?;
            let expected = logits
                .arg_sort_last_dim(false)?
                .narrow(1, 0, k)?
                .contiguous()?;
            let (scores, indices) = LogitsProcessor::topk(&logits, k)?;
            assert_eq!(
                indices.to_vec2::<u32>()?,
                expected.to_vec2::<u32>()?,
                "vocab={vocab}"
            );
            assert_eq!(
                scores.to_vec2::<f32>()?,
                logits.gather(&expected, 1)?.to_vec2::<f32>()?
            );
        }
        Ok(())
    }
    #[test]
    fn partial_nucleus_matches_full_stable_sort() {
        for len in [10, 256, 257, 32_001] {
            let mut prs: Vec<_> = (0..len).map(|i| (i % 17) as f32).collect();
            let total: f32 = prs.iter().sum();
            prs.iter_mut().for_each(|p| *p /= total);
            for p in [0.001, 0.25, 0.95, 0.9999] {
                let mut order: Vec<_> = (0..len).collect();
                order.sort_by(|&a, &b| prs[b].total_cmp(&prs[a]));
                let mut expected = prs.clone();
                let mut sum = 0.;
                for i in order {
                    if sum >= p {
                        expected[i] = 0.;
                    } else {
                        sum += prs[i];
                    }
                }
                let mut actual = prs.clone();
                LogitsProcessor::retain_nucleus(&mut actual, p);
                assert_eq!(actual, expected);
            }
        }
    }

    fn strategies() -> Vec<Sampling> {
        vec![
            Sampling::TopKThenTopP {
                minp: 0.1,
                k: 20,
                p: 0.95,
                temperature: 0.7,
            },
            Sampling::ArgMax,
            Sampling::TopK {
                k: 32,
                temperature: 0.3,
            },
            Sampling::TopKThenTopP {
                minp: 0.1,
                k: 12,
                p: 0.6,
                temperature: 1.2,
            },
        ]
    }

    #[test]
    fn mixed_sampling_matches_individual_rows_with_seeded_draws() -> Result<()> {
        let dev = Device::Cpu;
        let mut strategies = strategies();
        strategies.push(Sampling::TopP {
            minp: 0.05,
            p: 0.75,
            temperature: 0.8,
        });
        strategies.push(Sampling::All { temperature: 1.1 });
        let batch = strategies.len();
        let mut state = 42u32;
        let serial = LogitsProcessor::from_sampling(13, Sampling::ArgMax);
        let mixed = LogitsProcessor::from_sampling(13, Sampling::ArgMax);
        for _ in 0..10 {
            let data = (0..batch * 8193)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state as i32) as f32 / 1.0e8
                })
                .collect();
            let logits = Tensor::from_vec(data, (batch, 8193), &dev)?;
            let mut expected = Vec::new();
            for (row, s) in strategies.iter().enumerate() {
                expected.extend(
                    serial.sample_batch(&logits.narrow(0, row, 1)?, std::slice::from_ref(s))?,
                );
            }
            assert_eq!(mixed.sample_batch(&logits, &strategies)?, expected);
        }
        Ok(())
    }
}

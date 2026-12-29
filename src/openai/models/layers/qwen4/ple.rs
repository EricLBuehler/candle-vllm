//! Qwen4-Exp PLE ("Engram" N-gram Embedding) layer.
//!
//! Port of the vLLM reference (`vllm/models/qwen4_exp/nvidia/ple_layer.py`,
//! `ops/ple.py`). A hashed n-gram lookup table (host-resident, memory-mapped
//! or copied into RAM from the checkpoint shards) is injected into the hyper-connection stream
//! at the decoder layers listed in `ple_layer_ids` (1-based):
//!
//! ```text
//!   id[h]    = offset[h] + euclid_rem(xor_i(token[t-i] * mult[i]), size[h])
//!   emb      = dequant(table[ids]).flatten()                 # [T, ple_dim]
//!   key      = emb @ key_proj.T                              # [T, hc*hidden]
//!   value    = emb @ value_proj.T                            # [T, hidden]
//!   d        = dot(rmsnorm_g(key), rmsnorm_g(xs)) / sqrt(hidden)  (per group)
//!   g        = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
//!   gated    = g * value                       (value shared across groups)
//!   conv_in  = rmsnorm_g(gated) * (1 + norm_conv_w)
//!   delta    = gated + silu(depthwise_causal_conv(conv_in, k, dilation=ngram))
//!   xs      += delta
//! ```
//!
//! The table is a pure row gather (never matmul), so it stays on host memory.
//! By default, the FP8 table is read into owned host buffers at startup. Set
//! `XINFER_QWEN4_PLE_STORAGE=mmap` to keep it memory-mapped from the safetensors
//! shards instead. Eager prefill gathers rows during the forward pass. For decode
//! graphs, row gathers are prepared on the host before replay and copied into
//! a stable device input; projections, gating, and the dilated convolution
//! then run inside the graph.

use attention_rs::InputMetadata;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Linear, Module};
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::openai::distributed::shard;
use crate::openai::models::layers::VarBuilderX;
use crate::openai::models::qwen4::Qwen4PleConfig;

const QWEN4_PLE_GRAPH_MAX_BATCH: usize = 32;

// =============================================================================
// Hashing (port of vLLM Qwen4ExpNGramEmbedding)
// =============================================================================

const SPLITMIX_GAMMA: u64 = 0x9E3779B97F4A7C15;
const SPLITMIX_M1: u64 = 0xBF58476D1CE4E5B9;
const SPLITMIX_M2: u64 = 0x94D049BB133111EB;
const PLE_LAYER_PRIME: u64 = 10007;

fn splitmix64(value: u64) -> u64 {
    let mut v = value.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

fn mulmod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

fn powmod(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mulmod(acc, base, m);
        }
        base = mulmod(base, base, m);
        exp >>= 1;
    }
    acc
}

fn is_prime_64(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if v % p == 0 {
            return v == p;
        }
    }
    let mut d = v - 1;
    let mut s = 0u64;
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    'bases: for a in [2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        if a % v == 0 {
            continue;
        }
        let mut x = powmod(a, d, v);
        if x == 1 || x == v - 1 {
            continue;
        }
        for _ in 0..s.saturating_sub(1) {
            x = mulmod(x, x, v);
            if x == v - 1 {
                continue 'bases;
            }
        }
        return false;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        let mut c = p + 1;
        if c <= 2 {
            p = 2;
            continue;
        }
        if c % 2 == 0 {
            c += 1;
        }
        while !is_prime_64(c) {
            c += 2;
        }
        p = c;
    }
    p
}

/// Deterministic per-layer hash multipliers (odd int64 values).
fn make_layer_multipliers(
    ngram_size: usize,
    unigram_vocab_size: u64,
    seed: u64,
    ple_dense_layer_id: usize,
) -> Vec<i64> {
    let max_multiplier = (i64::MAX as u64) / unigram_vocab_size.max(1);
    let half_bound = (max_multiplier / 2).max(1);
    let base_seed = seed.wrapping_add(PLE_LAYER_PRIME.wrapping_mul(ple_dense_layer_id as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            (2 * (splitmix64(value) % half_bound) + 1) as i64
        })
        .collect()
}

/// Per-head prime vocabulary sizes and cumulative global offsets.
fn make_vocab_layout(
    ngram_vocab_size_base: u64,
    ngram_heads: usize,
    ple_dense_layer_id: usize,
) -> (Vec<i64>, Vec<i64>) {
    let mut sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut offset = 0u64;
    for local_head in 0..ngram_heads {
        let global_head = ple_dense_layer_id * ngram_heads + local_head;
        let size = nth_prime_after(ngram_vocab_size_base.saturating_sub(1), global_head + 1);
        sizes.push(size as i64);
        offsets.push(offset as i64);
        offset += size;
    }
    (sizes, offsets)
}

// =============================================================================
// Host-resident mmap n-gram table
// =============================================================================

#[derive(Clone, Copy, PartialEq, Debug)]
pub(in crate::openai::models) enum PleTableDtype {
    Iq4Nl,
    F8E4M3,
    BF16,
    F16,
    F32,
}

impl PleTableDtype {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "F8_E4M3" => Some(Self::F8E4M3),
            "BF16" => Some(Self::BF16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            _ => None,
        }
    }

    fn row_bytes(self, width: usize) -> usize {
        match self {
            Self::Iq4Nl => width / 32 * 18,
            Self::F8E4M3 => width,
            Self::BF16 | Self::F16 => width * 2,
            Self::F32 => width * 4,
        }
    }
}

fn build_fp8_e4m3_lut() -> [f32; 256] {
    let mut lut = [0f32; 256];
    for (i, e) in lut.iter_mut().enumerate() {
        let sign = if i & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = ((i >> 3) & 0xF) as i32;
        let mant = (i & 0x7) as f32;
        *e = if exp == 0 {
            sign * (mant / 8.0) * 2f32.powi(-6)
        } else if exp == 15 && (i & 0x7) == 7 {
            f32::NAN // E4M3FN: no inf, S.1111.111 = NaN
        } else {
            sign * (1.0 + mant / 8.0) * 2f32.powi(exp - 7)
        };
    }
    lut
}

struct PleShard {
    data: PleShardData,
    data_offset: usize, // byte offset in the backing buffer
    rows: usize,
}

enum PleShardData {
    Mmap(Arc<Mmap>),
    Ram(Arc<Vec<u8>>),
}

impl PleShardData {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(mmap) => mmap,
            Self::Ram(bytes) => bytes.as_slice(),
        }
    }
}

pub(in crate::openai::models) struct PleTable {
    shards: Vec<Option<PleShard>>,
    shard_rows: usize,
    head_dim: usize,
    dtype: PleTableDtype,
    scale: f32,
    fp8_lut: [f32; 256],
    ram_bytes: usize,
}

fn read_file_range(file: &mut std::fs::File, offset: usize, len: usize) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(offset as u64))
        .map_err(candle_core::Error::wrap)?;
    let mut bytes = vec![0u8; len];
    file.read_exact(&mut bytes)
        .map_err(candle_core::Error::wrap)?;
    Ok(bytes)
}

impl PleTable {
    /// Scan the model's safetensors files for `ngram_embedding.shard_*` tensors
    /// (and the optional global `weight_scale`), using mmap or owned RAM buffers.
    fn scan(
        weight_files: &[PathBuf],
        tensor_prefix: &str,
        split_ngram_parts: usize,
        head_dim: usize,
        ram_backed: bool,
    ) -> Result<Self> {
        let shard_key_prefix = format!("{tensor_prefix}.shard_");
        let scale_key = format!("{tensor_prefix}.weight_scale");
        let mut shards: Vec<Option<PleShard>> = (0..split_ngram_parts).map(|_| None).collect();
        let mut scale: Option<f32> = None;
        let mut table_dtype: Option<PleTableDtype> = None;
        let mut shard_rows = 0usize;
        let mut ram_bytes = 0usize;

        for path in weight_files {
            let mut file = std::fs::File::open(path)
                .map_err(|e| candle_core::Error::wrap(format!("open {path:?}: {e}")))?;
            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)
                .map_err(candle_core::Error::wrap)?;
            let header_len = u64::from_le_bytes(len_buf) as usize;
            let mut header = vec![0u8; header_len];
            file.read_exact(&mut header)
                .map_err(candle_core::Error::wrap)?;
            let json: serde_json::Value =
                serde_json::from_slice(&header).map_err(candle_core::Error::wrap)?;
            let Some(obj) = json.as_object() else {
                continue;
            };
            if !obj
                .keys()
                .any(|k| k.starts_with(&shard_key_prefix) || k == &scale_key)
            {
                continue;
            }
            let mmap = if ram_backed {
                None
            } else {
                Some(Arc::new(
                    unsafe { Mmap::map(&file) }.map_err(candle_core::Error::wrap)?,
                ))
            };
            let data_base = 8 + header_len;
            for (key, meta) in obj {
                let offsets = meta["data_offsets"].as_array();
                let dtype_str = meta["dtype"].as_str().unwrap_or("");
                if key == &scale_key {
                    if let Some(offs) = offsets {
                        let begin = data_base + offs[0].as_u64().unwrap_or(0) as usize;
                        let scale_len = match dtype_str {
                            "F32" => 4,
                            "BF16" => 2,
                            other => {
                                candle_core::bail!("Unsupported PLE weight_scale dtype {other}")
                            }
                        };
                        let scale_bytes = read_file_range(&mut file, begin, scale_len)?;
                        scale = Some(match dtype_str {
                            "F32" => f32::from_le_bytes(
                                scale_bytes[..4]
                                    .try_into()
                                    .map_err(candle_core::Error::wrap)?,
                            ),
                            "BF16" => half::bf16::from_le_bytes(
                                scale_bytes[..2]
                                    .try_into()
                                    .map_err(candle_core::Error::wrap)?,
                            )
                            .to_f32(),
                            _ => unreachable!(),
                        });
                    }
                    continue;
                }
                let Some(rest) = key.strip_prefix(&shard_key_prefix) else {
                    continue;
                };
                let Some(idx_str) = rest.strip_suffix(".weight") else {
                    continue;
                };
                let Ok(shard_idx) = idx_str.parse::<usize>() else {
                    continue;
                };
                if shard_idx >= split_ngram_parts {
                    candle_core::bail!(
                        "PLE embedding shard index {shard_idx} exceeds split_ngram_parts={split_ngram_parts}"
                    );
                }
                let shape = meta["shape"]
                    .as_array()
                    .map(|s| {
                        s.iter()
                            .map(|v| v.as_u64().unwrap_or(0) as usize)
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                if shape.len() != 2 || shape[1] != head_dim {
                    candle_core::bail!(
                        "PLE shard {shard_idx} has unexpected shape {shape:?}, expected [_, {head_dim}]"
                    );
                }
                let dt = PleTableDtype::from_str(dtype_str).ok_or_else(|| {
                    candle_core::Error::wrap(format!("Unsupported PLE table dtype {dtype_str}"))
                })?;
                if let Some(existing) = table_dtype {
                    if existing != dt {
                        candle_core::bail!("PLE shards have mixed dtypes");
                    }
                } else {
                    table_dtype = Some(dt);
                }
                if shard_rows == 0 {
                    shard_rows = shape[0];
                } else if shape[0] != shard_rows && shard_idx != split_ngram_parts - 1 {
                    candle_core::bail!("PLE shards have inconsistent row counts");
                }
                let Some(offsets) = offsets else {
                    candle_core::bail!("PLE shard {shard_idx} is missing data_offsets");
                };
                let start = offsets
                    .first()
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| candle_core::Error::wrap("Invalid PLE shard start offset"))?
                    as usize;
                let end = offsets
                    .get(1)
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| candle_core::Error::wrap("Invalid PLE shard end offset"))?
                    as usize;
                let begin = data_base + start;
                let expected_bytes = shape[0] * dt.row_bytes(head_dim);
                if end.saturating_sub(start) != expected_bytes {
                    candle_core::bail!(
                        "PLE shard {shard_idx} has {} data bytes, expected {expected_bytes}",
                        end.saturating_sub(start)
                    );
                }
                let (data, data_offset) = if let Some(mmap) = &mmap {
                    (PleShardData::Mmap(mmap.clone()), begin)
                } else {
                    let bytes = read_file_range(&mut file, begin, expected_bytes)?;
                    ram_bytes += bytes.len();
                    (PleShardData::Ram(Arc::new(bytes)), 0)
                };
                shards[shard_idx] = Some(PleShard {
                    data,
                    data_offset,
                    rows: shape[0],
                });
            }
        }

        let dtype = table_dtype.ok_or_else(|| {
            candle_core::Error::wrap(format!(
                "No PLE ngram_embedding shards found (prefix {tensor_prefix})"
            ))
        })?;
        let found = shards.iter().filter(|s| s.is_some()).count();
        if found != split_ngram_parts {
            candle_core::bail!(
                "PLE table incomplete: found {found}/{split_ngram_parts} shards (checkpoint download may be incomplete)"
            );
        }
        if dtype == PleTableDtype::F8E4M3 && scale.is_none() {
            candle_core::bail!("FP8 PLE table is missing its global ngram_embedding.weight_scale");
        }
        Ok(Self {
            shards,
            shard_rows,
            head_dim,
            dtype,
            scale: scale.unwrap_or(1.0),
            fp8_lut: build_fp8_e4m3_lut(),
            ram_bytes,
        })
    }

    #[inline]
    fn read_row(&self, row_id: usize, dst: &mut [f32]) -> Result<()> {
        let shard_idx = row_id / self.shard_rows;
        let row = row_id % self.shard_rows;
        let shard = self
            .shards
            .get(shard_idx)
            .and_then(|s| s.as_ref())
            .ok_or_else(|| {
                candle_core::Error::wrap(format!("PLE row {row_id} maps to missing shard"))
            })?;
        if row >= shard.rows {
            candle_core::bail!("PLE row {row_id} out of range for shard {shard_idx}");
        }
        let n = self.head_dim;
        let start = shard.data_offset + row * self.dtype.row_bytes(n);
        let bytes = shard.data.as_slice();
        match self.dtype {
            PleTableDtype::Iq4Nl => {
                // Each IQ4_NL block has an f16 scale followed by 16 bytes
                // containing the low and high halves of a 32-element row block.
                const LEVELS: [i8; 16] = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                let data = bytes
                    .get(start..start + self.dtype.row_bytes(n))
                    .ok_or_else(|| candle_core::Error::Msg("Truncated IQ4_NL PLE row".into()))?;
                for (block, values) in data.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                    let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                    for (i, &q) in block[2..].iter().enumerate() {
                        values[i] = d * LEVELS[(q & 15) as usize] as f32;
                        values[i + 16] = d * LEVELS[(q >> 4) as usize] as f32;
                    }
                }
            }
            PleTableDtype::F8E4M3 => {
                let row_bytes = bytes.get(start..start + n).ok_or_else(|| {
                    candle_core::Error::wrap(format!(
                        "PLE row {row_id} is outside its backing data"
                    ))
                })?;
                for (d, &b) in dst.iter_mut().zip(row_bytes.iter()) {
                    *d = self.fp8_lut[b as usize] * self.scale;
                }
            }
            PleTableDtype::BF16 => {
                for (i, d) in dst.iter_mut().enumerate() {
                    let o = start + i * 2;
                    let row_bytes = bytes.get(o..o + 2).ok_or_else(|| {
                        candle_core::Error::wrap(format!(
                            "PLE row {row_id} is outside its backing data"
                        ))
                    })?;
                    *d = half::bf16::from_le_bytes([row_bytes[0], row_bytes[1]]).to_f32();
                }
            }
            PleTableDtype::F16 => {
                for (i, d) in dst.iter_mut().enumerate() {
                    let o = start + i * 2;
                    let row_bytes = bytes.get(o..o + 2).ok_or_else(|| {
                        candle_core::Error::wrap(format!(
                            "PLE row {row_id} is outside its backing data"
                        ))
                    })?;
                    *d = half::f16::from_le_bytes([row_bytes[0], row_bytes[1]]).to_f32();
                }
            }
            PleTableDtype::F32 => {
                for (i, d) in dst.iter_mut().enumerate() {
                    let o = start + i * 4;
                    let row_bytes = bytes.get(o..o + 4).ok_or_else(|| {
                        candle_core::Error::wrap(format!(
                            "PLE row {row_id} is outside its backing data"
                        ))
                    })?;
                    *d = f32::from_le_bytes([
                        row_bytes[0],
                        row_bytes[1],
                        row_bytes[2],
                        row_bytes[3],
                    ]);
                }
            }
        }
        Ok(())
    }

    /// Gather rows → flat f32 vec of `row_ids.len() * head_dim`.
    fn gather(&self, row_ids: &[i64]) -> Result<Vec<f32>> {
        let mut out = vec![0f32; row_ids.len() * self.head_dim];
        if row_ids.len() >= 8 && (self.ram_bytes == 0 || row_ids.len() >= 256) {
            // PLE decode batches contain only a small number of independent,
            // randomly addressed rows. Parallelize once there is enough work
            // to overlap cold host-page misses (notably for mmap-backed model
            // tables on network or slower storage).
            let err = std::sync::Mutex::new(None);
            out.par_chunks_mut(self.head_dim)
                .zip(row_ids.par_iter())
                .for_each(|(dst, &id)| {
                    if err.lock().unwrap().is_some() {
                        return;
                    }
                    if let Err(e) = self.read_row(id as usize, dst) {
                        *err.lock().unwrap() = Some(e);
                    }
                });
            if let Some(e) = err.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            for (dst, &id) in out.chunks_mut(self.head_dim).zip(row_ids.iter()) {
                self.read_row(id as usize, dst)?;
            }
        }
        Ok(out)
    }
}

// =============================================================================
// PLE layer
// =============================================================================

// Each retained prefix is a sliding window into the old state + verify rows.
struct PleVerifyHistory {
    tokens: Vec<i64>,
    conv: Option<Tensor>,
}

struct PleState {
    verify: HashMap<usize, PleVerifyHistory>,
    graph_conv: Option<Tensor>,
    conv_state: Tensor, // [capacity, state_len, C]
    ctx: Vec<Vec<i64>>, // last ngram_size-1 tokens per slot
    ctx_valid: Vec<bool>,
    capacity: usize,
}

pub(crate) struct PlePrefixState {
    conv_state: Tensor,
    ctx: Vec<i64>,
}

impl PleState {
    fn rollback_verify(&mut self, slot: usize, keep: usize) -> Result<()> {
        let history = self.verify.remove(&slot).ok_or_else(|| {
            candle_core::Error::Msg(format!("Missing Qwen4 PLE verify history for slot {slot}"))
        })?;
        let conv = history.conv.ok_or_else(|| {
            candle_core::Error::Msg("Missing Qwen4 PLE verify convolution".into())
        })?;
        let ctx_len = self.ctx[slot].len();
        let state_len = self.conv_state.dim(1)?;
        if keep > history.tokens.len().saturating_sub(ctx_len) {
            candle_core::bail!("Qwen4 PLE verify prefix out of bounds");
        }
        self.restore(
            slot,
            &PlePrefixState {
                ctx: history.tokens[keep..keep + ctx_len].to_vec(),
                conv_state: conv
                    .narrow(0, keep, state_len)?
                    .force_contiguous()?
                    .unsqueeze(0)?,
            },
        )
    }

    fn snapshot(&self, slot: usize) -> Result<PlePrefixState> {
        if !self.ctx_valid.get(slot).copied().unwrap_or(false) {
            candle_core::bail!("Missing Qwen4 PLE history for slot {slot}");
        }
        Ok(PlePrefixState {
            // A view would alias the next decode update or slot reuse.
            conv_state: self.conv_state.narrow(0, slot, 1)?.force_contiguous()?,
            ctx: self.ctx[slot].clone(),
        })
    }

    fn restore(&mut self, slot: usize, snapshot: &PlePrefixState) -> Result<()> {
        let stride = snapshot.conv_state.elem_count();
        // copy_ uses the destination layout for the source, so pass a
        // single-slot view at offset zero and specify the write offset separately.
        self.conv_state
            .narrow(0, 0, 1)?
            .copy_(&snapshot.conv_state, slot * stride)?;
        self.ctx[slot].clone_from(&snapshot.ctx);
        self.ctx_valid[slot] = true;
        Ok(())
    }
}

pub(crate) struct PleHashLayout {
    pub multipliers: Vec<i64>,
    pub head_sizes: Vec<i64>,
    pub head_offsets: Vec<i64>,
    pub eos_token_id: i64,
}

pub(in crate::openai::models) struct PleWeights {
    pub key_proj: Linear,
    pub value_proj: Linear,
    pub norm_key_w: Tensor,
    pub norm_query_w: Tensor,
    pub norm_conv_w: Tensor,
    pub conv_weight: Tensor,
}

pub struct Qwen4Ple {
    key_proj: Linear,
    value_proj: Linear,
    norm_key_w: Tensor,
    norm_query_w: Tensor,
    norm_conv_w: Tensor,
    conv_weight: Tensor, // [C, K] f32
    table: PleTable,
    /// Stable device input updated on the host before each captured decode.
    graph_embedding: Tensor,
    // Keep the scalar on device so graph replay never reads a temporary host buffer.
    gate_floor: Tensor,
    multipliers: Vec<i64>,
    head_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_heads: usize,
    embed_dim: usize,
    eos_token_id: i64,
    hc_count: usize,
    hidden_size: usize,
    rms_norm_eps: f64,
    dilation: usize,
    state_len: usize,
    state: Mutex<PleState>,
    device: Device,
    dtype: DType,
}

impl Qwen4Ple {
    fn ram_backed() -> Result<bool> {
        let ple_storage = std::env::var("XINFER_QWEN4_PLE_STORAGE")
            .unwrap_or_else(|_| "ram".to_string())
            .to_ascii_lowercase();
        match ple_storage.as_str() {
            "mmap" => Ok(false),
            "ram" => Ok(true),
            other => candle_core::bail!(
                "Unsupported XINFER_QWEN4_PLE_STORAGE={other}; expected `mmap` or `ram`"
            ),
        }
    }

    /// `vb` is the decoder-layer VarBuilder (PLE weights live under `ple.*`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vb: VarBuilderX,
        config: &crate::openai::models::Config,
        ple: &Qwen4PleConfig,
        ple_dense_layer_id: usize,
        hc_count: usize,
        dtype: DType,
        weight_files: &[PathBuf],
        module_prefix: &str,
    ) -> Result<Self> {
        let device = vb.device();
        let hidden_size = config.hidden_size;
        let hc_hidden = hc_count * hidden_size;
        let ngram_heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
        if ngram_heads == 0 || ple.ple_embed_dim % ngram_heads != 0 {
            candle_core::bail!(
                "ple_embed_dim ({}) must be divisible by ngram_heads ({ngram_heads})",
                ple.ple_embed_dim
            );
        }
        let head_dim = ple.ple_embed_dim / ngram_heads;

        let key_w = vb.get_with_hints_dtype(
            (hc_hidden, ple.ple_embed_dim),
            "ple.key_proj.weight",
            shard(0, 0, 1),
            dtype,
        )?;
        let value_w = vb.get_with_hints_dtype(
            (hidden_size, ple.ple_embed_dim),
            "ple.value_proj.weight",
            shard(0, 0, 1),
            dtype,
        )?;
        let key_proj = Linear::new(key_w, None);
        let value_proj = Linear::new(value_w, None);

        let norm_key_w = vb
            .get_with_hints_dtype((hc_hidden,), "ple.norm_key.weight", shard(0, 0, 1), dtype)?
            .reshape((hc_count, hidden_size))?;
        let norm_query_w = vb
            .get_with_hints_dtype((hc_hidden,), "ple.norm_query.weight", shard(0, 0, 1), dtype)?
            .reshape((hc_count, hidden_size))?;
        let norm_conv_w = vb
            .get_with_hints_dtype((hc_hidden,), "ple.norm_conv.weight", shard(0, 0, 1), dtype)?
            .reshape((hc_count, hidden_size))?;
        let conv_weight = vb
            .get_with_hints_dtype(
                (hc_hidden, 1, ple.ple_conv_kernel_size),
                "ple.conv1d.weight",
                shard(0, 0, 1),
                dtype,
            )?
            .reshape((hc_hidden, ple.ple_conv_kernel_size))?
            .to_dtype(DType::F32)?;
        // Hash parameters: prefer the checkpoint's persistent buffers (exact),
        // fall back to the deterministic construction, cross-check when both
        // are available.
        let computed_multipliers = make_layer_multipliers(
            ple.ngram_size,
            config.vocab_size as u64,
            ple.seed,
            ple_dense_layer_id,
        );
        let (computed_sizes, computed_offsets) = make_vocab_layout(
            ple.ngram_vocab_size_base as u64,
            ngram_heads,
            ple_dense_layer_id,
        );
        let load_i64 = |name: &str, len: usize| -> Option<Vec<i64>> {
            if !vb.contains_tensor(name) {
                return None;
            }
            vb.get_with_hints_dtype((len,), name, shard(0, 0, 1), DType::I64)
                .and_then(|t| t.to_vec1::<i64>())
                .ok()
        };
        let multipliers =
            load_i64("ple.ple_embedding.layer_multipliers", ple.ngram_size).inspect(|v| {
                if *v != computed_multipliers {
                    tracing::error!(
                        "PLE layer_multipliers mismatch between checkpoint and computed layout"
                    );
                }
            });
        let head_sizes = load_i64("ple.ple_embedding.ngram_heads_vocab_sizes", ngram_heads)
            .inspect(|v| {
                if *v != computed_sizes {
                    tracing::error!(
                        "PLE ngram_heads_vocab_sizes mismatch between checkpoint and computed layout"
                    );
                }
            });
        let head_offsets =
            load_i64("ple.ple_embedding.ngram_heads_offsets", ngram_heads).inspect(|v| {
                if *v != computed_offsets {
                    tracing::error!(
                        "PLE ngram_heads_offsets mismatch between checkpoint and computed layout"
                    );
                }
            });
        let multipliers = multipliers.unwrap_or(computed_multipliers);
        let head_sizes = head_sizes.unwrap_or(computed_sizes);
        let head_offsets = head_offsets.unwrap_or(computed_offsets);

        let ram_backed = Self::ram_backed()?;
        if ram_backed {
            tracing::info!(
                "Loading Qwen4 PLE table into CPU RAM from safetensors; this checkpoint's FP8 table is about 20.5 GB"
            );
        }
        let table_load_start = std::time::Instant::now();
        let table = PleTable::scan(
            weight_files,
            &format!("{}.ple.ple_embedding.ngram_embedding", module_prefix),
            ple.split_ngram_parts,
            head_dim,
            ram_backed,
        )?;
        if ram_backed {
            tracing::info!(
                "Qwen4 PLE table resident in CPU RAM: {:.2} GiB loaded in {:.1}s",
                table.ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                table_load_start.elapsed().as_secs_f64()
            );
        }

        let eos_token_id = config
            .eos_token_id
            .as_ref()
            .map(|e| match e {
                crate::openai::models::TokenID(either::Either::Left(v)) => {
                    v.unwrap_or_default() as i64
                }
                crate::openai::models::TokenID(either::Either::Right(v)) => {
                    v.as_ref().and_then(|v| v.first()).copied().unwrap_or(0) as i64
                }
            })
            .unwrap_or(0);

        Self::from_parts(
            ple,
            config,
            hc_count,
            dtype,
            device,
            PleWeights {
                key_proj,
                value_proj,
                norm_key_w,
                norm_query_w,
                norm_conv_w,
                conv_weight,
            },
            table,
            PleHashLayout {
                multipliers,
                head_sizes,
                head_offsets,
                eos_token_id,
            },
        )
    }

    pub(in crate::openai::models) fn mapped_table(
        data: Mmap,
        table_dtype: PleTableDtype,
        rows: usize,
        head_dim: usize,
    ) -> Result<PleTable> {
        let (data, ram_bytes) = if Self::ram_backed()? {
            let start = std::time::Instant::now();
            let len = data.len();
            tracing::info!(
                "Preloading {:.2} GiB of {table_dtype:?} Qwen4 PLE weights into CPU RAM",
                len as f64 / (1u64 << 30) as f64
            );
            let bytes = data.to_vec();
            tracing::info!(
                "Qwen4 PLE table loaded in {:.1}s",
                start.elapsed().as_secs_f64()
            );
            (PleShardData::Ram(Arc::new(bytes)), len)
        } else {
            // Hash lookups are scattered. Avoid reading large, unrelated ranges
            // for every page fault, particularly on network filesystems.
            #[cfg(unix)]
            if let Err(err) = data.advise(memmap2::Advice::Random) {
                tracing::debug!("Could not set random access on PLE table: {err}");
            }
            (PleShardData::Mmap(Arc::new(data)), 0)
        };
        Ok(PleTable {
            shards: vec![Some(PleShard {
                data,
                data_offset: 0,
                rows,
            })],
            shard_rows: rows,
            head_dim,
            dtype: table_dtype,
            scale: 1.,
            fp8_lut: [0.; 256],
            ram_bytes,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::openai::models) fn from_parts(
        ple: &Qwen4PleConfig,
        config: &crate::openai::models::Config,
        hc_count: usize,
        dtype: DType,
        device: &Device,
        weights: PleWeights,
        table: PleTable,
        layout: PleHashLayout,
    ) -> Result<Self> {
        let PleHashLayout {
            multipliers,
            head_sizes,
            head_offsets,
            eos_token_id,
        } = layout;
        let PleWeights {
            key_proj,
            value_proj,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_weight,
        } = weights;
        let hidden_size = config.hidden_size;
        let hc_hidden = hc_count * hidden_size;
        let ngram_heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
        let dilation = ple.ngram_size;
        let state_len = (ple.ple_conv_kernel_size - 1) * dilation;
        let graph_embedding = Tensor::zeros(
            (QWEN4_PLE_GRAPH_MAX_BATCH, ple.ple_embed_dim),
            dtype,
            &device,
        )?;

        Ok(Self {
            key_proj,
            value_proj,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_weight,
            table,
            graph_embedding,
            gate_floor: Tensor::new(1e-6f32, &device)?,
            multipliers,
            head_sizes,
            head_offsets,
            ngram_size: ple.ngram_size,
            heads_per_ngram: ple.heads_per_ngram,
            ngram_heads,
            embed_dim: ple.ple_embed_dim,
            eos_token_id,
            hc_count,
            hidden_size,
            rms_norm_eps: config.rms_norm_eps,
            dilation,
            state_len,
            state: Mutex::new(PleState {
                verify: HashMap::new(),
                graph_conv: None,
                conv_state: Tensor::zeros(
                    (QWEN4_PLE_GRAPH_MAX_BATCH, state_len, hc_hidden),
                    dtype,
                    &device,
                )?,
                ctx: vec![vec![eos_token_id; ple.ngram_size - 1]; QWEN4_PLE_GRAPH_MAX_BATCH],
                ctx_valid: vec![false; QWEN4_PLE_GRAPH_MAX_BATCH],
                capacity: QWEN4_PLE_GRAPH_MAX_BATCH,
            }),
            device: device.clone(),
            dtype,
        })
    }

    /// N-gram row ids for one request chunk, updating nothing.
    fn hash_chunk(&self, chunk: &[i64], ctx: &[i64], row_ids: &mut Vec<i64>) {
        let ngram = self.ngram_size;
        let hpn = self.heads_per_ngram;
        let eos = self.eos_token_id;
        let mut toks = vec![0i64; ngram];
        for (j, &tok) in chunk.iter().enumerate() {
            toks[0] = tok;
            let mut crossed = false;
            for shift in 1..ngram {
                let mut cand = if j >= shift {
                    chunk[j - shift]
                } else {
                    // ctx = [tok(start-(n-1)), ..., tok(start-1)], oldest first
                    let idx = ctx.len() as isize + j as isize - shift as isize;
                    ctx[idx as usize]
                };
                if crossed {
                    cand = eos;
                }
                if cand == eos {
                    crossed = true;
                }
                toks[shift] = cand;
            }
            for h in 0..self.ngram_heads {
                let order = h / hpn + 2;
                let mut mixed = toks[0].wrapping_mul(self.multipliers[0]);
                for (i, t) in toks.iter().enumerate().take(order).skip(1) {
                    mixed ^= t.wrapping_mul(self.multipliers[i]);
                }
                row_ids.push(mixed.rem_euclid(self.head_sizes[h]) + self.head_offsets[h]);
            }
        }
    }

    /// Hash the current token chunk and gather PLE rows on the CPU. This is
    /// called by eager prefill/decode and by the graph replay setup before the
    /// captured CUDA work is launched.
    fn prepare_embedding_rows(
        &self,
        ids: &[i64],
        positions: &[i64],
        slots: &[usize],
        req_lens: &[usize],
        verify: bool,
    ) -> Result<Vec<f32>> {
        let num_tokens = ids.len();
        if positions.len() != num_tokens
            || req_lens.len() != slots.len()
            || req_lens.iter().sum::<usize>() != num_tokens
        {
            candle_core::bail!(
                "Qwen4 PLE host input layout mismatch: ids={}, positions={}, requests={}, slots={}",
                num_tokens,
                positions.len(),
                req_lens.len(),
                slots.len()
            );
        }

        let mut st = self
            .state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?;
        let max_slot = slots.iter().copied().max().unwrap_or(0);
        self.ensure_capacity(&mut st, max_slot + 1)?;

        st.verify.clear();
        let mut row_ids = Vec::with_capacity(num_tokens * self.ngram_heads);
        let mut offset = 0usize;
        for (r, &len) in req_lens.iter().enumerate() {
            let slot = slots[r];
            let chunk = &ids[offset..offset + len];
            let fresh = len > 0 && positions[offset] == 0;
            let ctx = if fresh || !st.ctx_valid[slot] {
                vec![self.eos_token_id; self.ngram_size - 1]
            } else {
                st.ctx[slot].clone()
            };
            self.hash_chunk(chunk, &ctx, &mut row_ids);

            if len > 0 {
                let mut hist = ctx;
                hist.extend_from_slice(chunk);
                let keep = self.ngram_size - 1;
                st.ctx[slot] = hist[hist.len() - keep..].to_vec();
                st.ctx_valid[slot] = true;
                if verify {
                    st.verify.insert(
                        slot,
                        PleVerifyHistory {
                            tokens: hist,
                            conv: None,
                        },
                    );
                }
                if fresh {
                    let c = self.hc_count * self.hidden_size;
                    let zeros = Tensor::zeros((1, self.state_len, c), self.dtype, &self.device)?;
                    st.conv_state
                        .narrow(0, 0, 1)?
                        .copy_(&zeros, slot * self.state_len * c)?;
                }
            }
            offset += len;
        }
        self.table.gather(&row_ids)
    }

    /// Prepare the host lookup before replaying the decode graph. The graph
    /// reads the stable `graph_embedding` device buffer; no CPU tensor reads,
    /// mmap accesses, or dynamic allocations occur inside graph capture.
    pub fn prepare_graph_input(
        &self,
        input_ids: &[u32],
        positions: &[i64],
        slots: &[usize],
    ) -> Result<()> {
        if input_ids.is_empty() {
            return Ok(());
        }
        if input_ids.len() > QWEN4_PLE_GRAPH_MAX_BATCH
            || input_ids.len() != positions.len()
            || input_ids.len() != slots.len()
        {
            candle_core::bail!(
                "Qwen4 PLE graph batch mismatch: ids={}, positions={}, slots={}, max={}",
                input_ids.len(),
                positions.len(),
                slots.len(),
                QWEN4_PLE_GRAPH_MAX_BATCH
            );
        }
        let ids = input_ids.iter().map(|&id| id as i64).collect::<Vec<_>>();
        let req_lens = vec![1; input_ids.len()];
        let embedding = self.prepare_embedding_rows(&ids, positions, slots, &req_lens, false)?;
        let host = Tensor::from_vec(embedding, (input_ids.len(), self.embed_dim), &Device::Cpu)?;
        let device = host.to_device(&self.device)?.to_dtype(self.dtype)?;
        self.graph_embedding
            .narrow(0, 0, input_ids.len())?
            .copy_(&device, 0)?;
        Ok(())
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub(crate) fn prepare_verify_graph(
        &self,
        tokens: &[u32],
        start: usize,
        slot: usize,
    ) -> Result<()> {
        let ids = tokens.iter().map(|&id| i64::from(id)).collect::<Vec<_>>();
        let pos = (start as i64..(start + ids.len()) as i64).collect::<Vec<_>>();
        let rows = self.prepare_embedding_rows(&ids, &pos, &[slot], &[ids.len()], true)?;
        let emb = Tensor::from_vec(rows, (ids.len(), self.embed_dim), &Device::Cpu)?
            .to_device(&self.device)?
            .to_dtype(self.dtype)?;
        self.graph_embedding
            .narrow(0, 0, ids.len())?
            .copy_(&emb, 0)?;
        let mut st = self.state.lock().unwrap();
        let conv = st
            .graph_conv
            .clone()
            .ok_or_else(|| candle_core::Error::Msg("Missing PLE graph convolution".into()))?;
        st.verify
            .get_mut(&slot)
            .ok_or_else(|| candle_core::Error::Msg("Missing PLE graph history".into()))?
            .conv = Some(conv);
        Ok(())
    }

    fn ensure_capacity(&self, st: &mut PleState, needed: usize) -> Result<()> {
        if needed <= st.capacity {
            return Ok(());
        }
        let new_cap = needed.max(32).max(st.capacity * 2);
        let c = self.hc_count * self.hidden_size;
        let new_state = Tensor::zeros((new_cap, self.state_len, c), self.dtype, &self.device)?;
        if st.capacity > 0 {
            new_state
                .narrow(0, 0, st.capacity)?
                .copy_(&st.conv_state, 0)?;
        }
        st.conv_state = new_state;
        st.ctx
            .resize(new_cap, vec![self.eos_token_id; self.ngram_size - 1]);
        st.ctx_valid.resize(new_cap, false);
        st.capacity = new_cap;
        Ok(())
    }

    pub fn preallocate_state(&self, capacity: usize) -> Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?;
        self.ensure_capacity(&mut st, capacity)
    }

    /// Grouped RMSNorm with (1 + weight) scale, rounding to model dtype at the
    /// boundary (matches the reference kernel).
    fn grouped_norm(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let xf = x.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let normed = xf.broadcast_div(&(var + self.rms_norm_eps)?.sqrt()?)?;
        normed
            .broadcast_mul(&(w.to_dtype(DType::F32)? + 1.0)?)?
            .to_dtype(self.dtype)
    }

    fn gate(&self, key: &Tensor, value: &Tensor, hidden: &Tensor) -> Result<(Tensor, Tensor)> {
        let t = hidden.dim(0)?;
        let hc = self.hc_count;
        let h = self.hidden_size;
        let key = key.reshape((t, hc, h))?;
        let query = hidden.reshape((t, hc, h))?;

        let k_n = self.grouped_norm(&key, &self.norm_key_w)?;
        let q_n = self.grouped_norm(&query, &self.norm_query_w)?;
        // Reference rounding: products and the dot are rounded to model dtype.
        let products =
            (k_n.to_dtype(DType::F32)? * q_n.to_dtype(DType::F32)?)?.to_dtype(self.dtype)?;
        let dot = products
            .to_dtype(DType::F32)?
            .sum_keepdim(candle_core::D::Minus1)?
            .to_dtype(self.dtype)?; // [t, hc, 1]
        let d = (dot.to_dtype(DType::F32)? / (h as f64).sqrt())?.to_dtype(self.dtype)?;
        let df = d.to_dtype(DType::F32)?;
        let zeros = df.zeros_like()?;
        let sign = (df.gt(&zeros)?.to_dtype(DType::F32)? - df.lt(&zeros)?.to_dtype(DType::F32)?)?;
        let magnitude = df
            .abs()?
            .broadcast_maximum(&self.gate_floor)?
            .sqrt()?
            .to_dtype(self.dtype)?;
        let g = candle_nn::ops::sigmoid(&(sign * magnitude.to_dtype(DType::F32)?)?)?
            .to_dtype(self.dtype)?; // [t, hc, 1]

        let v = value.reshape((t, 1, h))?.to_dtype(DType::F32)?;
        let gated = g
            .to_dtype(DType::F32)?
            .broadcast_mul(&v)?
            .to_dtype(self.dtype)?; // [t, hc, h]

        let gf = gated.to_dtype(DType::F32)?;
        let var = gf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let normed = gf
            .broadcast_div(&(var + self.rms_norm_eps)?.sqrt()?)?
            .broadcast_mul(&(self.norm_conv_w.to_dtype(DType::F32)? + 1.0)?)?;
        let conv_input = normed.to_dtype(self.dtype)?.reshape((t, hc * h))?;
        Ok((gated.reshape((t, hc * h))?, conv_input))
    }

    /// Causal depthwise short conv (kernel K, dilation = ngram_size) with a
    /// per-slot persistent state of the last `state_len` inputs. Adds nothing;
    /// returns the conv output (SiLU-activated) to be added to `gated`.
    fn short_conv(
        &self,
        conv_input: &Tensor,
        req_lens: &[usize],
        slots: &[usize],
        graph_slots: Option<&Tensor>,
    ) -> Result<Tensor> {
        let c = self.hc_count * self.hidden_size;
        let k = self.conv_weight.dim(1)?;
        let dil = self.dilation;
        let state_len = self.state_len;
        let mut st = self
            .state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?;

        let mut outs = Vec::with_capacity(req_lens.len());
        let mut offset = 0usize;
        for (r, &len) in req_lens.iter().enumerate() {
            let slot = slots[r];
            let x = conv_input.narrow(0, offset, len)?; // [L, C]
            let state = match graph_slots {
                Some(mapping) => st.conv_state.index_select(mapping, 0)?,
                None => st.conv_state.narrow(0, slot, 1)?,
            }
            .squeeze(0)?; // [state_len, C]
            let xfull = Tensor::cat(&[&state, &x], 0)?; // [state_len + L, C]
            if graph_slots.is_some() {
                // Allocated by graph warmup. Commit the selected window after replay,
                // once the host knows how many proposals matched.
                if st.graph_conv.is_none() {
                    st.graph_conv = Some(xfull.zeros_like()?);
                }
                st.graph_conv
                    .as_ref()
                    .unwrap()
                    .narrow(0, 0, xfull.dim(0)?)?
                    .copy_(&xfull, 0)?;
            } else if let Some(history) = st.verify.get_mut(&slot) {
                history.conv = Some(xfull.clone());
            }
            let xfull = xfull.to_dtype(DType::F32)?;
            let mut acc: Option<Tensor> = None;
            for kk in 0..k {
                let tap = xfull.narrow(0, kk * dil, len)?; // [L, C]
                let w = self.conv_weight.narrow(1, kk, 1)?.reshape((c,))?; // [C]
                let term = tap.broadcast_mul(&w)?;
                acc = Some(match acc {
                    None => term,
                    Some(a) => (a + term)?,
                });
            }
            let acc = acc.expect("PLE conv kernel size must be >= 1");
            // Reference rounds the accumulator to model dtype before SiLU.
            let conv = acc.to_dtype(self.dtype)?.to_dtype(DType::F32)?;
            let y = (conv.clone() * candle_nn::ops::sigmoid(&conv)?)?.to_dtype(self.dtype)?;
            outs.push(y);
            if graph_slots.is_some() {
                continue;
            }
            // Write back the last state_len inputs as the new state.
            let new_state = xfull.narrow(0, len, state_len)?.to_dtype(self.dtype)?;
            // copy_ reads the destination layout from the source. Restrict
            // the copy to one slot and materialize any offset in the input.
            st.conv_state.narrow(0, 0, 1)?.copy_(
                &new_state.force_contiguous()?.unsqueeze(0)?,
                slot * state_len * c,
            )?;
            offset += len;
        }
        Tensor::cat(&outs, 0)
    }

    fn short_conv_decode(&self, conv_input: &Tensor, slots: &Tensor) -> Result<Tensor> {
        let mut st = self
            .state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?;
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            return attention_rs::qwen4::ple_conv_update_slots(
                conv_input,
                &self.conv_weight,
                &mut st.conv_state,
                slots,
                self.dilation,
            );
        }
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            let _ = (conv_input, slots, &mut st);
            candle_core::bail!("Qwen4 PLE decode convolution requires CUDA or Metal")
        }
    }

    fn forward_from_embedding(
        &self,
        xs: &Tensor,
        emb: &Tensor,
        prefill_layout: Option<(&[usize], &[usize])>,
        seq_slots: &Tensor,
    ) -> Result<Tensor> {
        let key = self.key_proj.forward(emb)?;
        let value = self.value_proj.forward(emb)?;
        let (gated, conv_input) = self.gate(&key, &value, xs)?;
        let conv_out = match prefill_layout {
            Some((req_lens, host_slots)) => {
                self.short_conv(&conv_input, req_lens, host_slots, None)?
            }
            None => {
                // Eager and CUDA-graph decode share the same slot-indexed CUDA
                // kernel so their PLE state updates follow identical semantics.
                self.short_conv_decode(&conv_input, seq_slots)?
            }
        };
        gated + conv_out
    }

    pub(crate) fn rollback_verify(&self, slot: usize, keep: usize) -> Result<()> {
        self.state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?
            .rollback_verify(slot, keep)
    }

    pub(crate) fn capture_prefix(&self, slot: usize) -> Result<PlePrefixState> {
        self.state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?
            .snapshot(slot)
    }

    pub(crate) fn restore_prefix(&self, slot: usize, snapshot: &PlePrefixState) -> Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?;
        self.ensure_capacity(&mut st, slot + 1)?;
        st.restore(slot, snapshot)
    }

    pub fn reset_state(&self) -> Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?;
        if st.conv_state.device().is_cuda() {
            st.conv_state.zero_()?;
        } else {
            st.conv_state = st.conv_state.zeros_like()?;
        }
        for ctx in &mut st.ctx {
            ctx.fill(self.eos_token_id);
        }
        st.ctx_valid.fill(false);
        st.verify.clear();
        Ok(())
    }

    /// Clear persistent state when the runner releases a sequence's Mamba slot.
    pub fn release_slot(&self, slot: usize) -> Result<()> {
        let mut st = self
            .state
            .lock()
            .map_err(|e| candle_core::Error::wrap(format!("PLE state lock poisoned: {e}")))?;
        if slot >= st.capacity {
            candle_core::bail!(
                "Qwen4 PLE slot {slot} exceeds state capacity {}",
                st.capacity
            );
        }
        let channels = st.conv_state.dim(2)?;
        let zero_state = Tensor::zeros(
            (1, self.state_len, channels),
            st.conv_state.dtype(),
            st.conv_state.device(),
        )?;
        st.conv_state
            .narrow(0, 0, 1)?
            .copy_(&zero_state, slot * self.state_len * channels)?;
        st.ctx[slot].fill(self.eos_token_id);
        st.ctx_valid[slot] = false;
        st.verify.remove(&slot);
        Ok(())
    }

    /// Returns the PLE delta to add to the hyper-connection stream `xs`.
    pub fn forward(
        &self,
        xs: &Tensor,
        input_ids: &Tensor,
        positions: &Tensor,
        input_metadata: &InputMetadata,
        seq_slots: &Tensor,
    ) -> Result<Tensor> {
        let num_tokens = xs.dim(0)?;
        if num_tokens == 0 {
            return Tensor::zeros_like(xs);
        }

        let ids: Vec<i64> = match input_ids.dtype() {
            DType::I64 => input_ids.to_vec1::<i64>()?,
            DType::U32 => input_ids
                .to_vec1::<u32>()?
                .iter()
                .map(|&v| v as i64)
                .collect(),
            DType::U8 => input_ids
                .to_vec1::<u8>()?
                .iter()
                .map(|&v| v as i64)
                .collect(),
            dt => candle_core::bail!(
                "Qwen4 PLE expects raw token ids (got {dt:?}); embedded multimodal inputs are not supported with PLE"
            ),
        };
        let slots: Vec<usize> = seq_slots
            .to_vec1::<i64>()?
            .iter()
            .map(|&s| s as usize)
            .collect();
        let pos: Vec<i64> = match positions.dtype() {
            DType::I64 => positions.to_vec1::<i64>()?,
            DType::U32 => positions
                .to_vec1::<u32>()?
                .iter()
                .map(|&v| v as i64)
                .collect(),
            dt => candle_core::bail!("Qwen4 PLE unexpected positions dtype {dt:?}"),
        };

        // Per-request token counts in this (flattened) forward pass.
        let req_lens: Vec<usize> = if input_metadata.is_mtp_verify {
            // Packed verification carries individual lengths, unlike ordinary prefill.
            input_metadata
                .seqlens
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|&n| n as usize)
                .collect()
        } else if input_metadata.is_prefill {
            // Prefill `seqlens` holds cumulative end offsets per request.
            let cum = input_metadata.seqlens.clone().unwrap_or_default();
            let mut lens = Vec::with_capacity(cum.len());
            let mut prev = 0u32;
            for c in &cum {
                lens.push((*c - prev) as usize);
                prev = *c;
            }
            lens
        } else {
            vec![1usize; slots.len()]
        };
        if req_lens.len() != slots.len() || req_lens.iter().sum::<usize>() != num_tokens {
            candle_core::bail!(
                "Qwen4 PLE batch layout mismatch: req_lens={req_lens:?} slots={} tokens={num_tokens}",
                slots.len()
            );
        }

        let emb = self.prepare_embedding_rows(
            &ids,
            &pos,
            &slots,
            &req_lens,
            input_metadata.is_mtp_verify,
        )?;

        let emb = Tensor::from_vec(emb, (num_tokens, self.embed_dim), &Device::Cpu)?
            .to_device(&self.device)?
            .to_dtype(self.dtype)?;
        self.forward_from_embedding(
            xs,
            &emb,
            input_metadata
                .is_prefill
                .then_some((req_lens.as_slice(), slots.as_slice())),
            seq_slots,
        )
    }

    /// Decode path for a host-prepared PLE embedding. CUDA graph setup fills
    /// this stable device buffer before replay; both graph and eager decode
    /// use the same slot-indexed CUDA convolution in `forward_from_embedding`.
    pub fn forward_prepared(
        &self,
        xs: &Tensor,
        seq_slots: &Tensor,
        verify: bool,
    ) -> Result<Tensor> {
        let num_tokens = xs.dim(0)?;
        if num_tokens == 0 {
            return Tensor::zeros_like(xs);
        }
        if num_tokens > QWEN4_PLE_GRAPH_MAX_BATCH {
            candle_core::bail!(
                "Qwen4 PLE graph input batch {} exceeds {}",
                num_tokens,
                QWEN4_PLE_GRAPH_MAX_BATCH
            );
        }
        let emb = self.graph_embedding.narrow(0, 0, num_tokens)?;
        if verify {
            let (gated, conv_input) = self.gate(
                &self.key_proj.forward(&emb)?,
                &self.value_proj.forward(&emb)?,
                xs,
            )?;
            return gated + self.short_conv(&conv_input, &[num_tokens], &[0], Some(seq_slots))?;
        }
        self.forward_from_embedding(xs, &emb, None, seq_slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_ple_rollback_keeps_only_committed_history_per_slot() -> Result<()> {
        let mut state = PleState {
            verify: HashMap::new(),
            graph_conv: None,
            conv_state: Tensor::zeros((2, 3, 1), DType::F32, &Device::Cpu)?,
            ctx: vec![vec![12, 13], vec![22, 23]],
            ctx_valid: vec![true, true],
            capacity: 2,
        };
        for (slot, start) in [(0, 10i64), (1, 20)] {
            state.verify.insert(
                slot,
                PleVerifyHistory {
                    tokens: (start - 2..start + 4).collect(),
                    conv: Some(Tensor::from_vec(
                        (start - 3..start + 4).map(|n| n as f32).collect(),
                        (7, 1),
                        &Device::Cpu,
                    )?),
                },
            );
        }
        // The second request accepts two proposals. The first keeps only the anchor.
        state.rollback_verify(1, 3)?;
        state.rollback_verify(0, 1)?;
        assert_eq!(state.ctx, [vec![9, 10], vec![21, 22]]);
        assert_eq!(
            state.conv_state.flatten_all()?.to_vec1::<f32>()?,
            [8., 9., 10., 20., 21., 22.]
        );
        assert!(state.rollback_verify(1, 3).is_err());
        Ok(())
    }

    #[test]
    fn prefix_restores_token_and_convolution_history_after_slot_reuse() -> Result<()> {
        let mut state = PleState {
            verify: HashMap::new(),
            graph_conv: None,
            conv_state: Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (3, 2, 1), &Device::Cpu)?,
            ctx: vec![vec![0, 0], vec![7, 8], vec![9, 10]],
            ctx_valid: vec![false, true, true],
            capacity: 3,
        };
        assert!(state.snapshot(0).is_err());
        let saved = state.snapshot(1)?;
        let other = state.snapshot(2)?;
        state.restore(1, &other)?;
        state.restore(0, &saved)?;
        assert_eq!(state.ctx, [vec![7, 8], vec![9, 10], vec![9, 10]]);
        assert!(state.ctx_valid[0]);
        assert_eq!(
            state.conv_state.flatten_all()?.to_vec1::<f32>()?,
            [3., 4., 5., 6., 5., 6.]
        );
        Ok(())
    }

    #[test]
    fn iq4_nl_gather_respects_row_stride_and_nibble_order() -> Result<()> {
        let mut bytes = vec![0; 36];
        bytes[18..20].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        bytes[20] = 0xf0;
        bytes[35] = 0x78;
        let table = PleTable {
            shards: vec![Some(PleShard {
                data: PleShardData::Ram(Arc::new(bytes)),
                data_offset: 0,
                rows: 2,
            })],
            shard_rows: 2,
            head_dim: 32,
            dtype: PleTableDtype::Iq4Nl,
            scale: 1.,
            fp8_lut: [0.; 256],
            ram_bytes: 36,
        };
        let rows = table.gather(&[1, 0])?;
        assert_eq!(
            [rows[0], rows[15], rows[16], rows[31]],
            [-63.5, 0.5, 56.5, -5.]
        );
        assert!(rows[32..].iter().all(|&x| x == 0.));
        assert!(table.gather(&[2]).is_err());
        Ok(())
    }
}

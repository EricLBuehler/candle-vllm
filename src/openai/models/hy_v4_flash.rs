//! Tencent Hy4.1 Flash target decoder for native safetensors checkpoints.
mod attention;
#[cfg(all(feature = "cuda", feature = "graph"))]
mod decode;
mod engram;
pub(crate) mod vision;

use crate::backend::progress::{ProgressLike, ProgressReporter};
use crate::openai::{
    distributed::{shard, AllReduce, Comm},
    models::{
        layers::{
            moe::{qwen_moe_cfg, FusedMoe},
            VarBuilderX,
        },
        Config, MoEConfig, QwenMoEConfig,
    },
    multimodal::ImageData,
};
use attention::{Attention, Step};
use attention_rs::InputMetadata;
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{ops::sigmoid, Linear, RmsNorm};
use parking_lot::RwLock;
use serde::Deserialize;
use std::path::PathBuf;
use std::{collections::HashMap, rc::Rc, sync::Arc};

#[derive(Deserialize)]
struct Rope {
    rope_theta: f64,
    mrope_section: [usize; 3],
}

#[derive(Deserialize)]
struct Text {
    hc_mult: usize,
    hc_eps: f64,
    hc_magnitude: f64,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    swa_num_attention_heads: usize,
    sliding_window: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    compressed_indexer_compress_ratio: usize,
    layer_types: Vec<String>,
    mlp_layer_types: Vec<String>,
    rope_parameters: HashMap<String, Rope>,
    routed_expert_hidden_size: usize,
    swiglu_limit: f64,
    engram_layer_ids: Vec<usize>,
    engram_layer_head_vocab_sizes: HashMap<String, Vec<Vec<usize>>>,
    engram_n_embed_per_ngram: usize,
    engram_n_head_per_ngram: usize,
    engram_max_ngram_size: usize,
    engram_pad_id: u32,
    engram_seed: u64,
}

fn config(cfg: &Config) -> Result<(Text, serde_json::Value)> {
    let root: serde_json::Value =
        serde_json::from_str(cfg.extra_config_json.as_deref().unwrap_or(""))
            .map_err(candle_core::Error::wrap)?;
    let t: Text = serde_json::from_value(root.get("text_config").unwrap_or(&root).clone())
        .map_err(candle_core::Error::wrap)?;
    if cfg.num_hidden_layers == 0
        || t.layer_types.len() != cfg.num_hidden_layers
        || t.mlp_layer_types.len() != cfg.num_hidden_layers
        || t.hc_mult == 0
        || t.sliding_window == 0
        || t.compressed_indexer_compress_ratio == 0
        || t.index_topk < t.compressed_indexer_compress_ratio * 2
        || t.index_topk % t.compressed_indexer_compress_ratio != 0
        || t.index_n_heads == 0
        || t.qk_rope_head_dim == 0
        || t.index_head_dim < t.qk_rope_head_dim
        || t.engram_max_ngram_size < 2
        || t.qk_rope_head_dim % 2 != 0
        || t.engram_n_head_per_ngram == 0
        || t.layer_types.iter().any(|k| {
            !matches!(
                k.as_str(),
                "sliding_attention" | "deepseek_sparse_attention"
            ) || t
                .rope_parameters
                .get(k)
                .is_none_or(|r| r.mrope_section.iter().sum::<usize>() * 2 != t.qk_rope_head_dim)
        })
    {
        candle_core::bail!("Invalid Hy4 Flash layer schedule or dimensions")
    }
    Ok((t, root))
}

// A slot stores one shared MLA latent, one rotary key and (on DSA layers)
// an index key. The first layer also carries the token and three position axes.
pub(crate) fn cache_layout(cfg: &Config) -> Option<Vec<(usize, usize)>> {
    if !cfg.is_hy_v4_flash() {
        return None;
    }
    let (t, _) = config(cfg).ok()?;
    Some(
        t.layer_types
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let index = if kind == "sliding_attention" {
                    0
                } else {
                    t.index_head_dim
                };
                let width = t.kv_lora_rank
                    + t.qk_rope_head_dim
                    + index
                    + if i == 0 { attention::META } else { 0 };
                (1, width.div_ceil(32) * 16)
            })
            .collect(),
    )
}

fn weight(
    v: &VarBuilderX,
    key: &str,
    shape: impl Into<candle_core::Shape>,
    dt: DType,
) -> Result<Tensor> {
    v.get_with_hints_dtype(shape, key, Default::default(), dt)
}
fn linear(
    v: &VarBuilderX,
    name: &str,
    i: usize,
    o: usize,
    dt: DType,
    bias: bool,
) -> Result<Linear> {
    let v = v.pp(name);
    Ok(Linear::new(
        weight(&v, "weight", (o, i), dt)?,
        bias.then(|| weight(&v, "bias", o, dt)).transpose()?,
    ))
}
fn norm(v: &VarBuilderX, name: &str, d: usize, eps: f64, dt: DType) -> Result<RmsNorm> {
    Ok(RmsNorm::new(weight(&v.pp(name), "weight", d, dt)?, eps))
}

struct Hyper {
    mix: Tensor,
    base: Tensor,
    scale: Tensor,
    eps: f64,
    floor: f64,
    magnitude: f64,
}
impl Hyper {
    fn load(v: VarBuilderX, c: &Config, t: &Text, head: bool) -> Result<Self> {
        let n = if head { 1 } else { 2 };
        let p = if head { "hc_head" } else { "hc" };
        let get = |s: &str, shape: Vec<usize>| weight(&v, &format!("{p}_{s}"), shape, DType::F32);
        Ok(Self {
            mix: get("fn", vec![n * t.hc_mult, t.hc_mult * c.hidden_size])?,
            base: get("base", vec![n * t.hc_mult])?,
            scale: get("scale", vec![n])?,
            eps: c.rms_norm_eps,
            floor: t.hc_eps,
            magnitude: t.hc_magnitude,
        })
    }
    fn collapse(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let (n, m, dim) = x.dims3()?;
        let bf16_cuda = x.device().is_cuda() && x.dtype() == DType::BF16 && x.is_contiguous();
        #[cfg(feature = "cuda")]
        if n == 1 && bf16_cuda {
            return attention_rs::ihc::decode(
                x,
                &self.mix,
                &self.scale,
                &self.base,
                self.eps as f32,
                self.floor as f32,
                self.magnitude as f32,
            );
        }
        let mixes = if bf16_cuda {
            attention_rs::deepseek_v4::hc_mixes(
                x,
                &self.mix,
                m,
                dim,
                self.mix.dim(0)?,
                self.eps as f32,
            )?
        } else {
            let flat = x.flatten_from(1)?.to_dtype(DType::F32)?;
            let inv = (flat.sqr()?.mean_keepdim(1)? + self.eps)?.sqrt()?.recip()?;
            flat.matmul(&self.mix.t()?)?.broadcast_mul(&inv)?
        };
        let logits = mixes
            .reshape((n, (), m))?
            .broadcast_mul(&self.scale.unsqueeze(1)?)?
            .flatten_from(1)?
            .broadcast_add(&self.base)?;
        let g = sigmoid(&logits)?;
        let pre = (g.narrow(1, 0, m)? + self.floor)?.unsqueeze(2)?;
        let y = if bf16_cuda {
            attention_rs::deepseek_v4::hc_pre_output(x, &pre.contiguous()?, m, dim)?
        } else {
            x.to_dtype(DType::F32)?
                .broadcast_mul(&pre)?
                .sum(1)?
                .to_dtype(x.dtype())?
        };
        Ok((y, g))
    }
    fn merge(&self, x: &Tensor, g: &Tensor, y: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if x.dim(0)? == 1 && x.device().is_cuda() && x.dtype() == DType::BF16 && x.is_contiguous() {
            return attention_rs::ihc::merge(x, g, &y.contiguous()?);
        }
        let m = x.dim(1)?;
        let post = ((g.narrow(1, m, m)? * self.magnitude)? + self.floor)?.unsqueeze(2)?;
        (x.to_dtype(DType::F32)? + post.broadcast_mul(&y.to_dtype(DType::F32)?.unsqueeze(1)?)?)?
            .to_dtype(x.dtype())
    }
}

struct Dense {
    gate: Linear,
    up: Linear,
    down: Linear,
}
impl Dense {
    fn load(v: VarBuilderX, d: usize, w: usize, dt: DType) -> Result<Self> {
        Ok(Self {
            gate: linear(&v, "gate_proj", d, w, dt, false)?,
            up: linear(&v, "up_proj", d, w, dt, false)?,
            down: linear(&v, "down_proj", w, d, dt, false)?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.down
            .forward(&(self.gate.forward(x)?.silu()? * self.up.forward(x)?)?)
    }
}
struct Routed {
    down: Linear,
    experts: FusedMoe,
    up: Linear,
}
struct Layer {
    engram: Option<engram::Engram>,
    a: Hyper,
    f: Hyper,
    pre_a: RmsNorm,
    post_a: RmsNorm,
    pre_f: RmsNorm,
    post_f: RmsNorm,
    attention: Attention,
    dense: Dense,
    routed: Option<Routed>,
}
impl Layer {
    fn load(
        v: VarBuilderX,
        i: usize,
        c: &Config,
        t: &Text,
        comm: Rc<Comm>,
        dt: DType,
        engram: Option<engram::Engram>,
    ) -> Result<Self> {
        let d = c.hidden_size;
        let mlp = v.pp("mlp");
        let (dense, routed, post) = match t.mlp_layer_types[i].as_str() {
            "dense" => (
                Dense::load(mlp.clone(), d, c.intermediate_size, dt)?,
                None,
                "post_fc2_norm",
            ),
            "sparse" => {
                let moe = qwen_moe_cfg(c)?;
                if moe.moe_intermediate_size % comm.world_size() != 0 || moe.num_experts.is_none() {
                    candle_core::bail!("Invalid expert configuration for tensor parallelism")
                }
                let width = t.routed_expert_hidden_size;
                let routed = Routed {
                    down: linear(&mlp, "routed_expert_down_proj", d, width, dt, false)?,
                    up: linear(&mlp, "routed_expert_up_proj", width, d, dt, false)?,
                    experts: FusedMoe::new_latent(
                        c,
                        mlp.clone(),
                        comm.clone(),
                        dt,
                        width,
                        t.swiglu_limit,
                    )?,
                };
                (
                    Dense::load(
                        mlp.pp("shared_experts"),
                        d,
                        moe.moe_intermediate_size * moe.n_shared_experts.unwrap_or(1),
                        dt,
                    )?,
                    Some(routed),
                    "combine_output_norm",
                )
            }
            other => candle_core::bail!("Unsupported Hy4 FFN {other}"),
        };
        let attn = v.pp("self_attn");
        Ok(Self {
            engram,
            a: Hyper::load(v.pp("hc_attn_layer.hc_pre"), c, t, false)?,
            f: Hyper::load(v.pp("hc_mlp_layer.hc_pre"), c, t, false)?,
            pre_a: norm(&v, "input_layernorm", d, c.rms_norm_eps, dt)?,
            post_a: norm(&attn, "post_proj_norm", d, c.rms_norm_eps, dt)?,
            pre_f: norm(&v, "post_attention_layernorm", d, c.rms_norm_eps, dt)?,
            post_f: norm(&mlp, post, d, c.rms_norm_eps, dt)?,
            attention: Attention::load(attn, c, t, i, comm, dt)?,
            dense,
            routed,
        })
    }
    fn forward(
        &self,
        mut x: Tensor,
        step: &Step,
        cache: Option<&(Tensor, Tensor)>,
        prefill: bool,
    ) -> Result<Tensor> {
        if let Some(mem) = &self.engram {
            x = mem.forward(&x, step)?;
        }
        let (z, g) = self.a.collapse(&x)?;
        let out = self
            .attention
            .forward(&self.pre_a.forward(&z)?, step, cache)?;
        let x = self.a.merge(&x, &g, &self.post_a.forward(&out)?)?;
        let (z, g) = self.f.collapse(&x)?;
        let z = self.pre_f.forward(&z)?;
        let mut y = self.dense.forward(&z)?;
        if let Some(m) = &self.routed {
            let latent = m.down.forward(&z)?;
            y = (y + m
                .up
                .forward(&m.experts.forward_latent(&z, &latent, prefill)?)?)?;
        }
        self.f.merge(&x, &g, &self.post_f.forward(&y)?)
    }
}

pub struct HyV4FlashForConditionalGeneration {
    #[cfg(all(feature = "cuda", feature = "graph"))]
    decoder: Option<parking_lot::Mutex<decode::Decoder>>,
    pub(crate) config: Config,
    embedding: Tensor,
    layers: Vec<Layer>,
    head: Hyper,
    norm: RmsNorm,
    output: Linear,
    t: Text,
    vision: Option<vision::Vision>,
    media: [u32; 2],
}
impl HyV4FlashForConditionalGeneration {
    pub fn load_config(path: &PathBuf, isq: Option<String>) -> Result<Config> {
        let raw = std::fs::read_to_string(path)?;
        let root: serde_json::Value =
            serde_json::from_str(&raw).map_err(candle_core::Error::wrap)?;
        let mut text = root.get("text_config").unwrap_or(&root).clone();
        // The two independent mRoPE schedules are consumed by the Hy4 layers.
        if let Some(obj) = text.as_object_mut() {
            obj.remove("rope_parameters");
        }
        let moe: QwenMoEConfig =
            serde_json::from_value(text.clone()).map_err(candle_core::Error::wrap)?;
        let mut cfg: Config = serde_json::from_value(text).map_err(candle_core::Error::wrap)?;
        cfg.architectures = Some(vec![Config::get_model_arch(path)?]);
        cfg.moe_config = Some(MoEConfig::QwenMoE(moe));
        cfg.extra_config_json = Some(raw);
        cfg.max_seq_len = cfg.effective_max_seq_len();
        cfg.isq_quant = isq;
        config(&cfg)?;
        Ok(cfg)
    }
    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        cfg: &Config,
        dtype: DType,
        paths: &[PathBuf],
        reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        let (t, root) = config(cfg)?;
        if cfg.quantization_config.is_some() || cfg.isq_quant.is_some() {
            candle_core::bail!(
                "Hy4 Flash expects native BF16 safetensors without in-situ quantization"
            )
        }
        let media = ["image_token_id", "video_token_id"]
            .map(|k| root[k].as_u64().unwrap_or(u32::MAX as u64) as u32);
        let v = vb.pp("model");
        let vocab = cfg.vocab_size;
        let embedding = weight(&v, "embed_tokens.weight", (vocab, cfg.hidden_size), dtype)?;
        let mut layers = Vec::new();
        // SAFETY: As in VarBuilderX, the checkpoint files stay immutable for the
        // model lifetime. All memory layers share the same read-only mappings.
        let tables =
            Arc::new(unsafe { candle_core::safetensors::MmapedSafetensors::multi(paths)? });
        for i in 0..cfg.num_hidden_layers {
            let layer = v.pp(&format!("layers.{i}"));
            // Engram seeds and vocabulary tables use one-based layer IDs.
            let mem = if t.engram_layer_ids.contains(&(i + 1)) {
                Some(engram::Engram::load(
                    tables.clone(),
                    layer.pp("engram_layer"),
                    i + 1,
                    cfg,
                    &t,
                    dtype,
                )?)
            } else {
                None
            };
            layers.push(Layer::load(layer, i, cfg, &t, comm.clone(), dtype, mem)?);
            reporter.write().set_progress(i + 1);
        }
        // The checkpoint normally stores the head in BF16. Keep that storage
        // only when the projection can still return full-precision logits.
        let output_dtype = if cfg!(feature = "cuda")
            && embedding.device().is_cuda()
            && dtype == DType::BF16
            && cfg.hidden_size % 8 == 0
            && tables.get("lm_head.weight")?.dtype() == DType::BF16.into()
        {
            DType::BF16
        } else {
            DType::F32
        };
        Ok(Self {
            #[cfg(all(feature = "cuda", feature = "graph"))]
            decoder: (comm.world_size() == 1
                && dtype == DType::BF16
                && t.compressed_indexer_compress_ratio > 1
                && embedding.device().is_cuda()
                && attention_rs::cuda_utils::sm_version(embedding.device().as_cuda_device()?)
                    .unwrap_or(0)
                    >= 80)
                .then(Default::default),
            config: cfg.clone(),
            embedding,
            layers,
            head: Hyper::load(v.pp("hc_head"), cfg, &t, true)?,
            norm: norm(&v, "norm", cfg.hidden_size, cfg.rms_norm_eps, dtype)?,
            output: linear(vb, "lm_head", cfg.hidden_size, vocab, output_dtype, false)?,
            vision: vision::Vision::load(vb, &root, dtype)?,
            media,
            t,
        })
    }
    fn run(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
        embed: bool,
    ) -> Result<Tensor> {
        #[cfg(all(feature = "cuda", feature = "graph"))]
        if let Some(state) = &self.decoder {
            if !meta.is_prefill && !embed && images.is_none() && ids.elem_count() == 1 {
                if let (Some(caches), Some([id]), Some([len]), Some([pages])) = (
                    caches,
                    meta.sequence_ids.as_deref(),
                    meta.context_lens_host.as_deref(),
                    meta.block_tables_host.as_deref(),
                ) {
                    let token = ids.flatten_all()?.to_vec1::<u32>()?[0];
                    if let Some(logits) =
                        self.decode_one(*id, *len as usize, token, pages, caches)?
                    {
                        return Ok(logits);
                    }
                }
            }
            state.lock().reset();
        }
        if caches.is_some_and(|c| c.len() != self.layers.len()) {
            candle_core::bail!("Hy4 cache layer count mismatch")
        }
        let tokens = ids.to_dtype(DType::U32)?.to_vec1::<u32>()?;
        let mut x = self.embedding.index_select(ids, 0)?;
        let mut widths = Vec::new();
        if let Some(images) = images {
            (x, widths) = self
                .vision
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Missing vision tower".into()))?
                .insert(x, &tokens, images, self.media)?;
        }
        let starts = positions.to_dtype(DType::I64)?.to_vec1::<i64>()?;
        let ends = meta
            .seqlens
            .clone()
            .unwrap_or_else(|| (1..=tokens.len() as u32).collect());
        if tokens.is_empty()
            || starts.len() != tokens.len()
            || ends.last().copied() != Some(tokens.len() as u32)
            || ends.first() == Some(&0)
            || ends.windows(2).any(|w| w[0] >= w[1])
            || starts.iter().any(|&p| p < 0 || p >= 1 << 24)
        {
            candle_core::bail!("Invalid Hy4 packed sequence offsets")
        }
        let mut begin = 0;
        let mut outputs = Vec::with_capacity(ends.len());
        let mut widths = widths.into_iter();
        for (b, &end) in ends.iter().enumerate() {
            let n = end as usize - begin;
            let step = Step::new(
                &tokens[begin..end as usize],
                starts[begin] as usize,
                meta.block_tables_host
                    .as_ref()
                    .and_then(|v| v.get(b))
                    .map(Vec::as_slice),
                caches.map(|c| &c[0]),
                &self.t,
                self.media,
                &mut widths,
                x.device(),
            )?;
            outputs.push(self.transform(
                &x.narrow(0, begin, n)?,
                &step,
                caches.map(Vec::as_slice),
                meta.is_prefill,
                embed,
            )?);
            begin = end as usize;
        }
        self.project(&Tensor::cat(&outputs, 0)?, embed)
    }
    fn transform(
        &self,
        x: &Tensor,
        step: &Step,
        caches: Option<&[(Tensor, Tensor)]>,
        prefill: bool,
        embed: bool,
    ) -> Result<Tensor> {
        let mut streams = x.unsqueeze(1)?.repeat((1, self.t.hc_mult, 1))?;
        for (i, layer) in self.layers.iter().enumerate() {
            streams = layer.forward(streams, step, caches.map(|c| &c[i]), prefill)?;
        }
        if !embed {
            streams = streams.narrow(0, step.n - 1, 1)?;
        }
        Ok(self.head.collapse(&streams)?.0)
    }
    fn project(&self, outputs: &Tensor, embed: bool) -> Result<Tensor> {
        let y = self.norm.forward(outputs)?;
        if embed {
            Ok(y)
        } else {
            #[cfg(feature = "cuda")]
            if self.output.weight().dtype() == DType::BF16 {
                return attention_rs::ops::bf16_matvec_f32(&y.contiguous()?, self.output.weight());
            }
            self.output.forward(&y.to_dtype(DType::F32)?)
        }
    }
    pub fn forward(
        &self,
        ids: &Tensor,
        pos: &Tensor,
        cache: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, pos, cache, meta, images, false)
    }
    pub fn forward_embedding(
        &self,
        ids: &Tensor,
        pos: &Tensor,
        cache: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, pos, cache, meta, images, true)
    }
    pub fn get_vocab_size(&self) -> usize {
        self.embedding.dims()[0]
    }
}

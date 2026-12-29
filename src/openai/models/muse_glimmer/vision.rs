use super::Weights;
use crate::openai::{
    models::Config,
    multimodal::{
        ImageData, ImageProcessConfig, MultiModalModelType as ModelType, IMAGE_PLACEHOLDER,
    },
};
use candle_core::{quantized::gguf_file::Content, DType, Device, Module, Result, Tensor};
use candle_nn::{LayerNorm, Linear};
use image::{imageops::FilterType, DynamicImage};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct VisionOptions {
    image_token_id: u32,
    projector_hidden_size: usize,
    vision_config: VisionConfig,
}

#[derive(Deserialize)]
struct VisionConfig {
    hidden_size: usize,
    intermediate_size: usize,
    layer_norm_eps: f64,
    layer_types: Vec<String>,
    merge_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    patch_size: usize,
    patch_temporal: usize,
    pos_emb_height: usize,
    pos_emb_width: usize,
    rope_parameters: RopeOptions,
}

#[derive(Deserialize)]
struct RopeOptions {
    rope_theta: f32,
}

impl VisionOptions {
    fn parse(cfg: &Config) -> Result<Option<Self>> {
        let root: serde_json::Value =
            serde_json::from_str(cfg.extra_config_json.as_deref().unwrap_or("{}"))
                .map_err(candle_core::Error::wrap)?;
        if root.get("vision_config").is_none_or(|v| v.is_null()) {
            return Ok(None);
        }
        let options: Self = serde_json::from_value(root).map_err(candle_core::Error::wrap)?;
        let v = &options.vision_config;
        if v.patch_size == 0
            || v.merge_size == 0
            || v.patch_temporal == 0
            || v.pos_emb_height == 0
            || v.pos_emb_width != v.pos_emb_height
            || v.num_attention_heads == 0
            || v.hidden_size == 0
            || v.hidden_size % (4 * v.num_attention_heads) != 0
            || v.layer_types.len() != v.num_hidden_layers
        {
            candle_core::bail!("Invalid Muse Glimmer vision geometry");
        }
        Ok(Some(options))
    }
}

pub(crate) fn mmproj_config(
    cfg: &Config,
    aux: &Content,
    image_token_id: Option<u32>,
) -> Result<String> {
    let md = |name: &str| {
        aux.metadata
            .get(&format!("clip.vision.{name}"))
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing clip.vision.{name}")))
    };
    let dim = |name| md(name)?.to_u32().map(|x| x as usize);
    if !md("projector_type")?
        .to_string()?
        .starts_with("muse-glimmer")
        || dim("projection_dim")? != cfg.hidden_size
    {
        candle_core::bail!("Incompatible Muse Glimmer projector");
    }
    let rows = |name: &str| {
        aux.tensor_infos
            .get(name)
            .and_then(|t| t.shape.dims().first().copied())
            .ok_or_else(|| candle_core::Error::Msg(format!("Missing {name} in projector")))
    };
    let side = rows("v.position_embd.weight")?.isqrt();
    let count = dim("block_count")?;
    // The v1.5 projector format omits the per-layer window schedule.
    let types: Vec<_> = (1..=count)
        .map(|i| {
            if i % 4 == 0 || i == count {
                "full_attention"
            } else {
                "window_attention"
            }
        })
        .collect();
    let mut root: serde_json::Value =
        serde_json::from_str(cfg.extra_config_json.as_deref().unwrap_or("{}"))
            .map_err(candle_core::Error::wrap)?;
    root["image_token_id"] =
        json!(image_token_id
            .ok_or_else(|| candle_core::Error::Msg("Missing <|patch|> token".into()))?);
    root["projector_hidden_size"] = json!(rows("mm.0.weight")?);
    root["vision_config"] = json!({
        "hidden_size": dim("embedding_length")?, "intermediate_size": dim("feed_forward_length")?,
        "num_attention_heads": dim("attention.head_count")?, "num_hidden_layers": count,
        "layer_types": types, "layer_norm_eps": md("attention.layer_norm_epsilon")?.to_f32()?,
        "patch_size": dim("patch_size")?, "merge_size": dim("spatial_merge_size")?,
        "patch_temporal": 2, "pos_emb_height": side, "pos_emb_width": side,
        "rope_parameters": {"rope_theta": 10000.0}
    });
    Ok(root.to_string())
}

pub(crate) fn image_config(cfg: &Config) -> Result<Option<ImageProcessConfig>> {
    let Some(options) = VisionOptions::parse(cfg)? else {
        return Ok(None);
    };
    let v = options.vision_config;
    let mut image = ImageProcessConfig::default(
        Some("<|image_start|>".into()),
        "<|patch|>".into(),
        None,
        "<|image_end|>".into(),
        v.merge_size,
        Some(v.patch_temporal),
        v.patch_size,
        v.patch_size * v.merge_size * v.pos_emb_height,
        false,
    );
    image.model_type = ModelType::MuseGlimmer;
    image.image_token_id = Some(options.image_token_id);
    Ok(Some(image))
}

fn resize_grid(h: usize, w: usize, stride: usize, limit: usize) -> (usize, usize) {
    let ratio = h as f64 / w as f64;
    let rows = (h as f64 / stride as f64).min((limit as f64 * ratio).sqrt());
    let cols = rows / ratio;
    let mut best = (1, 1);
    let mut error = f64::INFINITY;
    for y in [rows.floor(), rows.ceil()] {
        for x in [cols.floor(), cols.ceil()] {
            let y = (y as usize).clamp(1, limit);
            let x = (x as usize).clamp(1, limit);
            let diff = (y as f64 / x as f64 - ratio).abs();
            if y * x <= limit && diff < error {
                best = (y, x);
                error = diff;
            }
        }
    }
    best
}

pub(crate) fn process_images(
    cfg: &ImageProcessConfig,
    prompt: &mut String,
    images: &[DynamicImage],
) -> Result<(Tensor, Vec<(usize, usize)>)> {
    if prompt.matches(IMAGE_PLACEHOLDER).count() != images.len() {
        candle_core::bail!("Image placeholder count mismatch");
    }
    let p = cfg.patch_size;
    let stride = p * cfg.spatial_merge_size;
    let mut pixels = Vec::new();
    let mut sizes = Vec::new();
    for image in images {
        let (rows, cols) = resize_grid(
            image.height() as usize,
            image.width() as usize,
            stride,
            4096,
        );
        let (h, w) = (rows * stride, cols * stride);
        let rgb = image
            .resize_exact(w as u32, h as u32, FilterType::Lanczos3)
            .to_rgb8();
        for py in (0..h).step_by(p) {
            for px in (0..w).step_by(p) {
                for c in 0..3 {
                    for y in py..py + p {
                        for x in px..px + p {
                            pixels.push(rgb.get_pixel(x as u32, y as u32)[c] as f32 / 127.5 - 1.);
                        }
                    }
                }
            }
        }
        sizes.push((h, w));
        let markers = format!(
            "<|image_start|>{}<|image_end|>",
            "<|patch|>".repeat(rows * cols)
        );
        *prompt = prompt.replacen(IMAGE_PLACEHOLDER, &markers, 1);
    }
    let width = 3 * p * p;
    let n = pixels.len() / width;
    Ok((Tensor::from_vec(pixels, (n, width), &Device::Cpu)?, sizes))
}

struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    up: Linear,
    down: Linear,
    local: bool,
}

pub(super) struct Vision {
    cfg: VisionConfig,
    token: u32,
    patch: Linear,
    position: Tensor,
    pre: LayerNorm,
    blocks: Vec<Block>,
    post: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    projection: Linear,
}

impl Vision {
    pub(super) fn load(vb: &Weights, cfg: &Config, dtype: DType) -> Result<Option<Self>> {
        let Some(opts) = VisionOptions::parse(cfg)? else {
            return Ok(None);
        };
        let gguf = matches!(vb, Weights::Gguf(_));
        let root = if gguf { vb.clone() } else { vb.pp("model") };
        let c = opts.vision_config;
        let name = |hf: &'static str, gg: &'static str| if gguf { gg } else { hf };
        let tower = root.pp(name("vision_tower", "v"));
        let d = c.hidden_size;
        let p = c.patch_size;
        // Stills duplicate the frame in every temporal slab. Sum those filters once.
        let filters = if gguf {
            let a = tower.get((d, 3, p, p), "patch_embd.weight")?;
            let b = tower.get((d, 3, p, p), "patch_embd.weight.1")?;
            (a + b)?.reshape((d, 3 * p * p))?
        } else {
            tower
                .get(
                    (d, c.patch_temporal * 3 * p * p),
                    "patch_embedder.patch_embedding.weight",
                )?
                .reshape((d, c.patch_temporal, 3 * p * p))?
                .to_dtype(DType::F32)?
                .sum(1)?
        };
        let patch = Linear::new(filters.to_dtype(dtype)?, None);
        let position = tower
            .get(
                (c.pos_emb_height * c.pos_emb_width, d),
                name(
                    "patch_embedder.position_embedding_table.weight",
                    "position_embd.weight",
                ),
            )?
            .to_dtype(DType::F32)?;
        let norm = |vb: Weights| -> Result<_> {
            Ok(LayerNorm::new(
                vb.get(d, "weight")?.to_dtype(dtype)?,
                vb.get(d, "bias")?.to_dtype(dtype)?,
                c.layer_norm_eps,
            ))
        };
        let pre = norm(tower.pp(name("ln_pre", "pre_ln")))?;
        let post = norm(tower.pp(name("ln_post", "post_ln")))?;
        let mut blocks = Vec::with_capacity(c.num_hidden_layers);
        for (i, kind) in c.layer_types.iter().enumerate() {
            let layers = tower.pp(name("layers", "blk"));
            let b = layers.pp(&i.to_string());
            let linear = |key: &str, input, output, qk: bool| -> Result<Linear> {
                let vb = b.pp(key);
                let convert = |t: Tensor| -> Result<Tensor> {
                    let t = t.to_dtype(dtype)?;
                    if !gguf || !qk {
                        return Ok(t);
                    }
                    // Restore split-half RoPE layout for both the weights and bias.
                    let heads = c.num_attention_heads;
                    t.reshape((heads, d / heads / 2, 2, ()))?
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape(t.shape())
                };
                Ok(Linear::new(
                    convert(vb.get((output, input), "weight")?)?,
                    Some(convert(vb.get(output, "bias")?)?),
                ))
            };
            blocks.push(Block {
                norm1: norm(b.pp(name("norm1", "ln1")))?,
                norm2: norm(b.pp(name("norm2", "ln2")))?,
                q: linear(name("attn.q_proj", "attn_q"), d, d, true)?,
                k: linear(name("attn.k_proj", "attn_k"), d, d, true)?,
                v: linear(name("attn.v_proj", "attn_v"), d, d, false)?,
                out: linear(name("attn.proj", "attn_out"), d, d, false)?,
                up: linear(name("mlp.fc1", "ffn_up"), d, c.intermediate_size, false)?,
                down: linear(name("mlp.fc2", "ffn_down"), c.intermediate_size, d, false)?,
                local: match kind.as_str() {
                    "window_attention" => true,
                    "full_attention" => false,
                    _ => candle_core::bail!("Unknown vision layer type {kind}"),
                },
            });
        }
        let proj = |key: &str, input: usize, output: usize| -> Result<_> {
            Ok(Linear::new(
                root.pp(key)
                    .get((output, input), "weight")?
                    .to_dtype(dtype)?,
                None,
            ))
        };
        let a = opts.projector_hidden_size;
        let fc1 = proj(
            name("vision_adapter.fc1", "mm.0"),
            d * c.merge_size * c.merge_size,
            a,
        )?;
        let fc2 = proj(name("vision_adapter.fc2", "mm.1"), a, a)?;
        let projection = proj(name("vision_projection", "mm.2"), a, cfg.hidden_size)?;
        Ok(Some(Self {
            cfg: c,
            token: opts.image_token_id,
            patch,
            position,
            pre,
            blocks,
            post,
            fc1,
            fc2,
            projection,
        }))
    }

    fn encode(&self, pixels: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let c = &self.cfg;
        let dev = pixels.device();
        let dtype = self.patch.weight().dtype();
        let n = h * w;
        let d = c.hidden_size;
        let heads = c.num_attention_heads;
        let dim = d / heads;
        let grid = Grid::new(
            h,
            w,
            c.pos_emb_height,
            dim,
            c.rope_parameters.rope_theta,
            dev,
        )?;
        let pos = self
            .position
            .index_select(&grid.indices, 0)?
            .reshape((n, 4, d))?
            .broadcast_mul(&grid.weights)?
            .sum(1)?;
        let patch = self.patch.forward(&pixels.to_dtype(dtype)?)?;
        let mut xs = self
            .pre
            .forward(&(patch + pos.to_dtype(dtype)?)?)?
            .index_select(&grid.order, 0)?;
        for layer in &self.blocks {
            let input = layer.norm1.forward(&xs)?;
            let project = |proj: &Linear| proj.forward(&input)?.reshape((n, heads, dim));
            let q = grid.rotate(&project(&layer.q)?)?;
            let k = grid.rotate(&project(&layer.k)?)?;
            let v = project(&layer.v)?;
            let full = [n];
            let lengths = if layer.local {
                grid.lengths.as_slice()
            } else {
                &full
            };
            let attn = attention(&q, &k, &v, lengths)?;
            xs = (xs + layer.out.forward(&attn)?)?;
            let up = layer.up.forward(&layer.norm2.forward(&xs)?)?.gelu_erf()?;
            xs = (xs + layer.down.forward(&up)?)?;
        }
        let xs = self.post.forward(&xs.index_select(&grid.inverse, 0)?)?;
        let m = c.merge_size;
        let shuffled = xs
            .reshape((h / m, m, w / m, m, d))?
            .permute((0, 2, 4, 1, 3))?
            .contiguous()?
            .reshape((n / (m * m), d * m * m))?;
        let x = self.fc1.forward(&shuffled)?.gelu_erf()?;
        self.projection.forward(&self.fc2.forward(&x)?.gelu_erf()?)
    }

    pub(super) fn insert(&self, xs: Tensor, ids: &Tensor, images: &ImageData) -> Result<Tensor> {
        let ids = ids.flatten_all()?.to_vec1::<u32>()?;
        let count = ids.iter().filter(|&&id| id == self.token).count();
        if count == 0 {
            return Ok(xs);
        }
        let p = self.cfg.patch_size;
        let pixels = images.to_tensor_f32(xs.device())?;
        let mut start = 0;
        let mut remaining = count;
        let mut offset = images.image_token_offset;
        let mut parts = Vec::new();
        for (i, &(height, width)) in images.patches.iter().enumerate() {
            let (h, w) = (height / p, width / p);
            if i >= images.image_idx.max(0) as usize {
                let features = self.encode(&pixels.narrow(0, start, h * w)?, h, w)?;
                let take = remaining.min(features.dim(0)?.saturating_sub(offset));
                parts.push(features.narrow(0, offset, take)?.to_dtype(xs.dtype())?);
                remaining -= take;
                offset = 0;
                if remaining == 0 {
                    break;
                }
            }
            start += h * w;
        }
        if remaining != 0 {
            candle_core::bail!("Missing Muse Glimmer image features for {remaining} patch tokens");
        }
        let vision = Tensor::cat(&parts, 0)?;
        // Preserve the ordering of interleaved text and images across prefill chunks.
        let (mut i, mut used) = (0, 0);
        let mut chunks = Vec::new();
        while i < ids.len() {
            let image = ids[i] == self.token;
            let start = i;
            while i < ids.len() && (ids[i] == self.token) == image {
                i += 1;
            }
            let len = i - start;
            if image {
                chunks.push(vision.narrow(0, used, len)?);
                used += len;
            } else {
                chunks.push(xs.narrow(0, start, len)?);
            }
        }
        Tensor::cat(&chunks, 0)
    }
}

struct Grid {
    indices: Tensor,
    weights: Tensor,
    order: Tensor,
    inverse: Tensor,
    lengths: Vec<usize>,
    cos: Tensor,
    sin: Tensor,
}

impl Grid {
    fn new(h: usize, w: usize, side: usize, dim: usize, theta: f32, dev: &Device) -> Result<Self> {
        let n = h * w;
        let mut order = Vec::with_capacity(n);
        let mut inverse = vec![0u32; n];
        let mut lengths = Vec::new();
        let mut angles = Vec::with_capacity(n * dim / 2);
        let freq: Vec<_> = (0..dim / 4)
            .map(|j| theta.powf(-((4 * j) as f32) / dim as f32))
            .collect();
        for top in (0..h).step_by(side) {
            for left in (0..w).step_by(side) {
                let start = order.len();
                for y in top..h.min(top + side) {
                    for x in left..w.min(left + side) {
                        inverse[y * w + x] = order.len() as u32;
                        order.push((y * w + x) as u32);
                        for pos in [x + 1, y + 1] {
                            angles.extend(freq.iter().map(|f| f * pos as f32));
                        }
                    }
                }
                lengths.push(order.len() - start);
            }
        }
        let angles = Tensor::from_vec(angles, (n, 1, dim / 2), dev)?;
        let angles = Tensor::cat(&[&angles, &angles], 2)?;
        // The learned table uses a width-first grid with half-pixel centers
        // and zero padding. The rotary coordinates above are one-based.
        let taps = |i: usize, size: usize| {
            let x = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
            let a = x.floor() as isize;
            [a, a + 1].map(|j| {
                if j < 0 || j >= side as isize {
                    (0, 0.)
                } else {
                    (j as u32, 1. - (x - j as f32).abs())
                }
            })
        };
        let mut indices = Vec::with_capacity(4 * n);
        let mut weights = Vec::with_capacity(4 * n);
        for i in 0..n {
            for (row, r) in taps(i / h, w) {
                for (col, c) in taps(i % h, h) {
                    indices.push(row * side as u32 + col);
                    weights.push(r * c);
                }
            }
        }
        Ok(Self {
            indices: Tensor::from_vec(indices, n * 4, dev)?,
            weights: Tensor::from_vec(weights, (n, 4, 1), dev)?,
            order: Tensor::from_vec(order, n, dev)?,
            inverse: Tensor::from_vec(inverse, n, dev)?,
            lengths,
            cos: angles.cos()?,
            sin: angles.sin()?,
        })
    }
    fn rotate(&self, x: &Tensor) -> Result<Tensor> {
        let half = x.dim(2)? / 2;
        let f = x.to_dtype(DType::F32)?;
        let rotated = Tensor::cat(&[f.narrow(2, half, half)?.neg()?, f.narrow(2, 0, half)?], 2)?;
        (f.broadcast_mul(&self.cos)? + rotated.broadcast_mul(&self.sin)?)?.to_dtype(x.dtype())
    }
}

// Bound the score buffer on high-resolution images while keeping all keys visible.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor, lengths: &[usize]) -> Result<Tensor> {
    let (n, heads, d) = q.dims3()?;
    let scale = 1. / (d as f64).sqrt();
    let mut start = 0;
    let mut out = Vec::new();
    for &len in lengths {
        let slice = |x: &Tensor| x.narrow(0, start, len)?.transpose(0, 1)?.contiguous();
        let k = slice(k)?.t()?;
        let v = slice(v)?;
        for offset in (0..len).step_by(256) {
            let q = q
                .narrow(0, start + offset, 256.min(len - offset))?
                .transpose(0, 1)?
                .contiguous()?;
            let scores = (q.matmul(&k)?.to_dtype(DType::F32)? * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
            out.push(probs.matmul(&v)?.transpose(0, 1)?.contiguous()?);
        }
        start += len;
    }
    Tensor::cat(&out, 0)?.reshape((n, heads * d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_grid_preserves_raster_order_and_window_edges() -> Result<()> {
        let grid = Grid::new(4, 6, 4, 8, 10000., &Device::Cpu)?;
        assert_eq!(grid.lengths, [16, 8]);
        let back = grid
            .order
            .index_select(&grid.inverse, 0)?
            .to_vec1::<u32>()?;
        assert_eq!(back, (0..24).collect::<Vec<_>>());
        let sums = grid.weights.sum(1)?.flatten_all()?.to_vec1::<f32>()?;
        assert!((sums[0] - 5. / 6.).abs() < 1e-5);
        assert!((sums[4] - 1.).abs() < 1e-5);
        let cos = grid.cos.flatten_all()?.to_vec1::<f32>()?;
        assert!((cos[0] - 1f32.cos()).abs() < 1e-6);
        assert!((cos[8] - 2f32.cos()).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn each_image_expands_to_its_own_merged_patch_count() -> Result<()> {
        let cfg = ImageProcessConfig::default(
            None,
            "<|patch|>".into(),
            None,
            String::new(),
            2,
            Some(2),
            14,
            896,
            false,
        );
        let mut prompt = format!("{IMAGE_PLACEHOLDER} text {IMAGE_PLACEHOLDER}");
        let (patches, sizes) = process_images(
            &cfg,
            &mut prompt,
            &[
                DynamicImage::new_rgb8(84, 56),
                DynamicImage::new_rgb8(28, 28),
            ],
        )?;
        assert_eq!(sizes, [(56, 84), (28, 28)]);
        assert_eq!(patches.dims(), [28, 588]);
        let counts: Vec<_> = prompt
            .split(" text ")
            .map(|s| s.matches("<|patch|>").count())
            .collect();
        assert_eq!(counts, [6, 1]);
        let (h, w) = resize_grid(4000, 6000, 28, 4096);
        assert!(h * w <= 4096 && h > 0 && w > 0);
        Ok(())
    }
}

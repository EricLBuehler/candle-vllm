use super::*;
use crate::openai::multimodal::{
    ImageProcessConfig, MultiModalModelType as ModelType, IMAGE_PLACEHOLDER,
};
use candle_nn::LayerNorm;
use image::{imageops::FilterType, DynamicImage};

const START: &str = "<｜hy_image▁start:opensource｜>";
const PAD: &str = "<｜hy_image▁pad:opensource｜>";
const END: &str = "<｜hy_image▁end:opensource｜>";
#[derive(Deserialize)]
struct Options {
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    max_image_size: usize,
    out_hidden_size: usize,
    rms_norm_eps: f64,
    layer_norm_eps: Option<f64>,
}
fn options(root: &serde_json::Value) -> Result<Options> {
    let o: Options =
        serde_json::from_value(root["vision_config"].clone()).map_err(candle_core::Error::wrap)?;
    if o.patch_size == 0
        || o.spatial_merge_size == 0
        || o.num_attention_heads == 0
        || o.hidden_size % o.num_attention_heads != 0
        || o.max_image_size < o.patch_size
    {
        candle_core::bail!("Invalid Hy4 vision dimensions")
    }
    Ok(o)
}
pub(crate) fn image_config(cfg: &Config) -> Result<Option<ImageProcessConfig>> {
    let (_, root) = config(cfg)?;
    if root["vision_config"].is_null() {
        return Ok(None);
    }
    let o = options(&root)?;
    let mut c = ImageProcessConfig::default(
        Some(START.into()),
        PAD.into(),
        None,
        END.into(),
        o.spatial_merge_size,
        Some(1),
        o.patch_size,
        o.max_image_size,
        false,
    );
    c.model_type = ModelType::HyV4Flash;
    c.image_token_id = root["image_token_id"].as_u64().map(|v| v as u32);
    Ok(Some(c))
}

fn grid(h: usize, w: usize, stride: usize) -> Result<(usize, usize)> {
    if h.min(w) == 0 || h.max(w) > 200 * h.min(w) {
        candle_core::bail!("Unsupported image aspect ratio")
    }
    let (a, b) = (h as f64 / stride as f64, w as f64 / stride as f64);
    let (mut r, mut c) = (a.round_ties_even(), b.round_ties_even());
    let pixels = r * c * (stride * stride) as f64;
    if pixels > 4194304. {
        let scale = (4194304. / (h * w) as f64).sqrt();
        (r, c) = ((a * scale).floor(), (b * scale).floor());
    } else if pixels < 4096. {
        let scale = (4096. / (h * w) as f64).sqrt();
        (r, c) = ((a * scale).ceil(), (b * scale).ceil());
    }
    Ok((r.max(1.) as usize, c.max(1.) as usize))
}
pub(crate) fn process_images(
    cfg: &ImageProcessConfig,
    prompt: &mut String,
    images: &[DynamicImage],
) -> Result<(Tensor, Vec<(usize, usize)>)> {
    if prompt.matches(IMAGE_PLACEHOLDER).count() != images.len() {
        candle_core::bail!("Image placeholder count mismatch")
    }
    let p = cfg.patch_size;
    let stride = p * cfg.spatial_merge_size;
    let mut data = Vec::new();
    let mut sizes = Vec::new();
    for image in images {
        let (rows, cols) = grid(image.height() as usize, image.width() as usize, stride)?;
        let (h, w) = (rows * stride, cols * stride);
        let rgb = image
            .resize_exact(w as u32, h as u32, FilterType::CatmullRom)
            .to_rgb8();
        for y in (0..h).step_by(p) {
            for x in (0..w).step_by(p) {
                for channel in 0..3 {
                    for j in y..y + p {
                        for k in x..x + p {
                            data.push(
                                rgb.get_pixel(k as u32, j as u32)[channel] as f32 / 127.5 - 1.,
                            );
                        }
                    }
                }
            }
        }
        sizes.push((h, w));
        let marks = format!("{START}{}{END}", PAD.repeat(rows * (cols + 1)));
        *prompt = prompt.replacen(IMAGE_PLACEHOLDER, &marks, 1);
    }
    let width = 3 * p * p;
    let n = data.len() / width;
    Ok((Tensor::from_vec(data, (n, width), &Device::Cpu)?, sizes))
}

struct Block {
    a: LayerNorm,
    b: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    fc: Linear,
    down: Linear,
}
impl Block {
    fn load(v: VarBuilderX, c: &Options, dt: DType) -> Result<Self> {
        let d = c.hidden_size;
        let ln = |s: &str| -> Result<_> {
            Ok(LayerNorm::new(
                weight(&v.pp(s), "weight", d, dt)?,
                weight(&v.pp(s), "bias", d, dt)?,
                c.layer_norm_eps.unwrap_or(c.rms_norm_eps),
            ))
        };
        let proj = |s: &str| linear(&v.pp("self_attn"), s, d, d, dt, true);
        Ok(Self {
            a: ln("input_layernorm")?,
            b: ln("post_attention_layernorm")?,
            q: proj("q_proj")?,
            k: proj("k_proj")?,
            v: proj("v_proj")?,
            o: proj("o_proj")?,
            fc: linear(&v, "mlp.dense_h_to_4h", d, c.intermediate_size, dt, true)?,
            down: linear(&v, "mlp.dense_4h_to_h", c.intermediate_size, d, dt, true)?,
        })
    }
    fn forward(&self, x: &Tensor, heads: usize) -> Result<Tensor> {
        let (n, d) = x.dims2()?;
        let z = self.a.forward(x)?;
        let proj = |l: &Linear| {
            l.forward(&z)?
                .reshape((n, heads, d / heads))?
                .transpose(0, 1)?
                .contiguous()
        };
        let (q, k, v) = (proj(&self.q)?, proj(&self.k)?.t()?, proj(&self.v)?);
        let mut chunks = Vec::new();
        for start in (0..n).step_by(128) {
            let logits = q
                .narrow(1, start, (n - start).min(128))?
                .contiguous()?
                .matmul(&k)?
                .to_dtype(DType::F32)?;
            let prob = candle_nn::ops::softmax_last_dim(&(logits / ((d / heads) as f64).sqrt())?)?;
            chunks.push(prob.to_dtype(x.dtype())?.matmul(&v)?);
        }
        let sum = Tensor::cat(&chunks, 1)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, d))?;
        let y = (x + self.o.forward(&sum)?)?;
        let f = self.fc.forward(&self.b.forward(&y)?)?.gelu_erf()?;
        y + self.down.forward(&f)?
    }
}
pub(super) struct Vision {
    cfg: Options,
    patch: Linear,
    pos: Tensor,
    blocks: Vec<Block>,
    norm: RmsNorm,
    merge: Linear,
    output: Linear,
    newline: Tensor,
}
impl Vision {
    pub fn load(v: &VarBuilderX, root: &serde_json::Value, dt: DType) -> Result<Option<Self>> {
        if root["vision_config"].is_null()
            || !v.contains_tensor("vit.embeddings.patch_embedding.weight")
        {
            return Ok(None);
        }
        let c = options(root)?;
        let (d, p, m, out) = (
            c.hidden_size,
            c.patch_size,
            c.spatial_merge_size,
            c.out_hidden_size,
        );
        let v = v.pp("vit");
        // A non-overlapping strided convolution is a projection over CHW patches.
        let conv = |name: &str, input, output, kernel| -> Result<_> {
            let v = v.pp(name);
            let w = weight(&v, "weight", (output, input, kernel, kernel), dt)?.flatten_from(1)?;
            Ok(Linear::new(w, Some(weight(&v, "bias", output, dt)?)))
        };
        let blocks = (0..c.num_hidden_layers)
            .map(|i| Block::load(v.pp(&format!("layers.{i}")), &c, dt))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            patch: conv("embeddings.patch_embedding", 3, d, p)?,
            pos: weight(
                &v,
                "embeddings.position_embedding.weight",
                ((c.max_image_size / p).pow(2) + 1, d),
                DType::F32,
            )?,
            norm: norm(&v, "perceive.norm", d, c.rms_norm_eps, dt)?,
            merge: conv("perceive.proj.0", d, d * m * m, m)?,
            output: conv("perceive.proj.2", d * m * m, out, 1)?,
            newline: weight(&v, "perceive.image_newline", out, dt)?,
            blocks,
            cfg: c,
        }))
    }
    fn positions(&self, h: usize, w: usize) -> Result<Tensor> {
        let edge = self.cfg.max_image_size / self.cfg.patch_size;
        let coord = |i: usize, n: usize| {
            ((i as f32 + 0.5) * edge as f32 / (n as f32 + 0.1) - 0.5).clamp(0., (edge - 1) as f32)
        };
        let mut ids = Vec::new();
        let mut weights = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let (a, b) = (coord(y, h), coord(x, w));
                for (j, wy) in [(a as usize, 1. - a.fract()), (a.ceil() as usize, a.fract())] {
                    for (k, wx) in [(b as usize, 1. - b.fract()), (b.ceil() as usize, b.fract())] {
                        ids.push((1 + j * edge + k) as u32);
                        weights.push(wy * wx);
                    }
                }
            }
        }
        let dev = self.pos.device();
        let ids = Tensor::from_vec(ids, h * w * 4, dev)?;
        let weights = Tensor::from_vec(weights, (h * w, 4, 1), dev)?;
        self.pos
            .index_select(&ids, 0)?
            .reshape((h * w, 4, ()))?
            .broadcast_mul(&weights)?
            .sum(1)
    }
    fn encode(&self, pixels: &Tensor, h: usize, w: usize) -> Result<Tensor> {
        let c = &self.cfg;
        let dt = self.newline.dtype();
        let mut x =
            (self.patch.forward(&pixels.to_dtype(dt)?)? + self.positions(h, w)?.to_dtype(dt)?)?;
        for b in &self.blocks {
            x = b.forward(&x, c.num_attention_heads)?;
        }
        let m = c.spatial_merge_size;
        let (rows, cols) = (h / m, w / m);
        let grouped = self
            .norm
            .forward(&x)?
            .reshape((rows, m, cols, m, c.hidden_size))?
            .permute((0, 2, 4, 1, 3))?
            .contiguous()?
            .reshape((rows * cols, ()))?;
        let y = self
            .output
            .forward(&self.merge.forward(&grouped)?.gelu_erf()?)?
            .reshape((rows, cols, c.out_hidden_size))?;
        let newline = self.newline.broadcast_as((rows, 1, c.out_hidden_size))?;
        Tensor::cat(&[y, newline], 1)?.flatten(0, 1)
    }
    pub fn insert(
        &self,
        x: Tensor,
        ids: &[u32],
        images: &ImageData,
        media: [u32; 2],
    ) -> Result<(Tensor, Vec<usize>)> {
        let pixels = images.to_tensor_f32(x.device())?;
        let p = self.cfg.patch_size;
        let mut offset = images.image_token_offset;
        let mut cursor = 0;
        let mut features = Vec::new();
        let mut widths = Vec::new();
        let mut remaining = ids.iter().filter(|&&id| id == media[0]).count();
        if remaining == 0 {
            return Ok((x, vec![]));
        }
        for (i, &(h, w)) in images.patches.iter().enumerate() {
            let (a, b) = (h / p, w / p);
            if i >= images.image_idx.max(0) as usize {
                let f = self.encode(&pixels.narrow(0, cursor, a * b)?, a, b)?;
                let take = remaining.min(f.dim(0)?.saturating_sub(offset));
                features.push(f.narrow(0, offset, take)?);
                widths.extend(std::iter::repeat_n(
                    b / self.cfg.spatial_merge_size + 1,
                    take,
                ));
                remaining -= take;
                offset = 0;
                if remaining == 0 {
                    break;
                }
            }
            cursor += a * b;
        }
        if remaining != 0 {
            candle_core::bail!("Hy4 image token count mismatch")
        }
        let f = Tensor::cat(&features, 0)?;
        let mut parts = Vec::new();
        let (mut start, mut used) = (0, 0);
        while start < ids.len() {
            let image = ids[start] == media[0];
            let len = ids[start..]
                .iter()
                .take_while(|&&id| (id == media[0]) == image)
                .count();
            parts.push(if image {
                let slice = f.narrow(0, used, len)?;
                used += len;
                slice
            } else {
                x.narrow(0, start, len)?
            });
            start += len;
        }
        Ok((Tensor::cat(&parts, 0)?, widths))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_rows_include_projected_newline() -> Result<()> {
        let mut cfg = ImageProcessConfig::default(
            Some(START.into()),
            PAD.into(),
            None,
            END.into(),
            2,
            Some(1),
            16,
            2048,
            false,
        );
        cfg.model_type = ModelType::HyV4Flash;
        let mut prompt = IMAGE_PLACEHOLDER.to_string();
        let (pixels, sizes) = process_images(&cfg, &mut prompt, &[DynamicImage::new_rgb8(96, 64)])?;
        assert_eq!(pixels.dims(), [24, 768]);
        assert_eq!(prompt.matches(PAD).count(), 8);
        assert_eq!(
            crate::openai::multimodal::compute_tokens_per_image(&cfg, &sizes),
            [8]
        );
        Ok(())
    }
}

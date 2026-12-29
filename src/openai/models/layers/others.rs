use crate::openai::distributed::VarBuilder;
use candle_core::{IndexOp, Result, Tensor};
use candle_nn::{Embedding, LayerNorm, Module, RmsNorm};

pub enum NormX {
    Rms(RmsNorm, candle_core::DType, Option<Tensor>, f32),
    Layer(LayerNorm, candle_core::DType),
}

impl NormX {
    #[cfg(feature = "metal-graph")]
    pub(super) fn rms_parameters(&self) -> Option<(&Tensor, f32)> {
        match self {
            Self::Rms(_, _, Some(w), eps) => Some((w, *eps)),
            _ => None,
        }
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let norm_dtype = match self {
            Self::Rms(_, dt, _, _) | Self::Layer(_, dt) => *dt,
        };
        let in_dtype = xs.dtype();
        if let Self::Rms(_, _, Some(weight), eps) = self {
            if let Some(out) = Self::try_fused_rms(xs, weight, *eps)? {
                return Ok(out);
            }
        }
        if in_dtype != norm_dtype {
            let xs = xs.to_dtype(norm_dtype)?;
            let out = match self {
                Self::Rms(norm, _, _, _) => norm.forward(&xs)?,
                Self::Layer(norm, _) => norm.forward(&xs)?,
            };
            out.to_dtype(in_dtype)
        } else {
            let out = match self {
                Self::Rms(norm, _, _, _) => norm.forward(xs)?,
                Self::Layer(norm, _) => norm.forward(xs)?,
            };
            Ok(out)
        }
    }

    /// Fused residual add + RMSNorm, returning both the normalized output and
    /// the dtype-rounded residual sum used by the next residual connection.
    pub fn forward_add(&self, x: &Tensor, residual: &Tensor) -> Result<(Tensor, Tensor)> {
        if let Self::Rms(_, _, Some(weight), eps) = self {
            #[cfg(feature = "metal")]
            if let Some((out, Some(sum))) = Self::mixed_metal_norm(x, Some(residual), weight, *eps)?
            {
                return Ok((out, sum));
            }
            if x.device().is_cuda() && residual.dims() == x.dims() {
                let dims = x.dims().to_vec();
                let dim = *dims.last().unwrap_or(&0);
                if dim > 0 && x.elem_count() % dim == 0 && weight.dim(0)? == dim {
                    let rows = x.elem_count() / dim;
                    let x = if x.is_contiguous() {
                        x.clone()
                    } else {
                        x.contiguous()?
                    };
                    let residual = if residual.is_contiguous() {
                        residual.clone()
                    } else {
                        residual.contiguous()?
                    };
                    let (normed, sum) = attention_rs::norm::add_rms_norm(
                        &x.reshape((rows, dim))?,
                        &residual.reshape((rows, dim))?,
                        weight,
                        *eps,
                    )?;
                    return Ok((normed.reshape(dims.clone())?, sum.reshape(dims)?));
                }
            }
        }
        let sum = (x + residual)?;
        let normalized = self.forward(&sum)?;
        Ok((normalized, sum))
    }

    #[cfg(feature = "metal")]
    fn mixed_metal_norm(
        x: &Tensor,
        residual: Option<&Tensor>,
        weight: &Tensor,
        eps: f32,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if !x.device().is_metal()
            || !matches!(
                x.dtype(),
                candle_core::DType::F16 | candle_core::DType::BF16
            )
            || !x.is_contiguous()
            || !weight.is_contiguous()
            || x.elem_count() == 0
            || x.elem_count() > i32::MAX as usize
            || residual.is_some_and(|r| r.dtype() != x.dtype() || r.dims() != x.dims())
        {
            return Ok(None);
        }
        let dim = x.dim(candle_core::D::Minus1)?;
        let shape = (x.elem_count() / dim, dim);
        let residual = residual.map(|r| r.reshape(shape)).transpose()?;
        let (out, sum) = attention_rs::norm::rms_norm_mixed_metal(
            &x.reshape(shape)?,
            residual.as_ref(),
            weight,
            eps,
        )?;
        Ok(Some((
            out.reshape(x.shape())?,
            sum.map(|s| s.reshape(x.shape())).transpose()?,
        )))
    }

    fn try_fused_rms(xs: &Tensor, weight: &Tensor, eps: f32) -> Result<Option<Tensor>> {
        #[cfg(feature = "metal")]
        if xs.device().is_metal() {
            return Ok(Self::mixed_metal_norm(xs, None, weight, eps)?.map(|(out, _)| out));
        }
        if !xs.device().is_cuda() {
            return Ok(None);
        }
        let dims = xs.dims().to_vec();
        let Some(&dim) = dims.last() else {
            return Ok(None);
        };
        if dim == 0 || xs.elem_count() % dim != 0 || weight.dim(0)? != dim {
            return Ok(None);
        }
        let rows = xs.elem_count() / dim;
        let xs = if xs.is_contiguous() {
            xs.clone()
        } else {
            xs.contiguous()?
        };
        let out = attention_rs::norm::rms_norm(&xs.reshape((rows, dim))?, weight, eps)?;
        Ok(Some(out.reshape(dims)?))
    }
}

pub fn rms_norm(
    size: usize,
    eps: f64,
    vb: VarBuilder,
    dtype: candle_core::DType,
    is_gemma: bool,
) -> Result<NormX> {
    let weight = vb.get(size, "weight")?;
    let weight = if weight.dtype() != dtype {
        weight.to_dtype(dtype)?
    } else {
        weight
    };
    let weight = if is_gemma { (weight + 1.0)? } else { weight };
    let dt = weight.dtype();
    let fused_weight = (dt == candle_core::DType::F32).then(|| weight.clone());
    Ok(NormX::Rms(
        RmsNorm::new(weight, eps),
        dt,
        fused_weight,
        eps as f32,
    ))
}

pub fn layer_norm(
    size: usize,
    eps: f64,
    affine: bool,
    vb: VarBuilder,
    _dtype: candle_core::DType,
) -> Result<NormX> {
    let weight = vb.get(size, "weight")?;
    let dt = weight.dtype();
    if affine {
        let bias = vb.get(size, "bias")?;
        Ok(NormX::Layer(LayerNorm::new(weight, bias, eps), dt))
    } else {
        Ok(NormX::Layer(LayerNorm::new_no_bias(weight, eps), dt))
    }
}

pub fn embedding(
    vocab_size: Option<usize>,
    hidden_size: usize,
    vb: VarBuilder,
    _dtype: candle_core::DType,
) -> Result<(Embedding, usize)> {
    let vocab_size = vocab_size.expect("embedding requires an explicit vocab size");
    let embeddings = vb.get((vocab_size, hidden_size), "weight")?;
    Ok((Embedding::new(embeddings, hidden_size), vocab_size))
}

pub fn conv2d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    cfg: candle_nn::Conv2dConfig,
    vb: VarBuilder,
    bias: bool,
) -> Result<candle_nn::Conv2d> {
    let ws = vb.get(
        (
            out_channels,
            in_channels / cfg.groups,
            kernel_size,
            kernel_size,
        ),
        "weight",
    )?;
    let bs = if bias {
        Some(vb.get(out_channels, "bias")?)
    } else {
        None
    };

    Ok(candle_nn::Conv2d::new(ws, bs, cfg))
}

pub struct AvgPool2d {
    kernel_size: usize,
    stride: usize,
}

impl AvgPool2d {
    pub fn new(kernel_size: usize, stride: usize) -> Self {
        Self {
            kernel_size,
            stride,
        }
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.avg_pool2d_with_stride(self.kernel_size, self.stride)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv3dConfig {
    pub padding: usize,
    pub stride: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Default for Conv3dConfig {
    fn default() -> Self {
        Self {
            padding: 0,
            stride: 1,
            dilation: 1,
            groups: 1,
        }
    }
}

pub struct Conv3dNoBias {
    conv2d_1: candle_nn::Conv2d,
    conv2d_2: candle_nn::Conv2d,
}

impl Conv3dNoBias {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_sizes: [usize; 3],
        cfg: Conv3dConfig,
        vb: VarBuilder,
    ) -> Result<Self> {
        use candle_nn::Conv2dConfig;

        let ws = match vb.get(
            (
                out_channels,
                in_channels / cfg.groups,
                kernel_sizes[0],
                kernel_sizes[1],
                kernel_sizes[2],
            ),
            "weight",
        ) {
            Ok(ws) => ws,
            Err(_) => {
                // Qwen3.5 exports this kernel as [out, temporal, h, w, in],
                // whereas candle's Conv3d path consumes [out, in, temporal, h, w].
                vb.get(
                    (
                        out_channels,
                        kernel_sizes[0],
                        kernel_sizes[1],
                        kernel_sizes[2],
                        in_channels / cfg.groups,
                    ),
                    "weight",
                )?
                .permute((0, 4, 1, 2, 3))?
            }
        };

        let w1 = ws.i((.., .., 0, .., ..))?;
        let w2 = ws.i((.., .., 1, .., ..))?;

        let cfg = Conv2dConfig {
            padding: cfg.padding,
            stride: cfg.stride,
            dilation: cfg.dilation,
            groups: cfg.groups,
        };

        Ok(Self {
            conv2d_1: candle_nn::Conv2d::new(w1.contiguous()?, None, cfg),
            conv2d_2: candle_nn::Conv2d::new(w2.contiguous()?, None, cfg),
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let x1 = xs.i((.., .., 0, .., ..))?;
        let x2 = xs.i((.., .., 1, .., ..))?;
        let y1 = self.conv2d_1.forward(&x1)?;
        let y2 = self.conv2d_2.forward(&x2)?;
        y1.broadcast_add(&y2)
    }
}

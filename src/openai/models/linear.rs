//! Linear layer
//!
//! This layer applies a linear transformation to the incoming data, `y = x@w.t() + b`.
//! The bias is optional. The `forward` method can be used to apply the layer, it supports input
//! with a batch dimension (so of shape `(b_sz, in_c)`) or without (of shape `(in_c,)`), the
//! output has shape `(b_sz, out_c)` and `(out_c,)` respectively.
//!
//! ```rust
//! use candle_core::{Tensor, Device::Cpu};
//! use candle_nn::{Linear, Module};
//! # fn main() -> candle_core::Result<()> {
//!
//! let w = Tensor::new(&[[1f32, 2.], [3., 4.], [5., 6.]], &Cpu)?;
//! let layer = Linear::new(w, None); // Use no bias.
//! let xs = Tensor::new(&[[10f32, 100.]], &Cpu)?;
//! let ys = layer.forward(&xs)?;
//! assert_eq!(ys.to_vec2::<f32>()?, &[[210.0, 430.0, 650.0]]);
//! # Ok(()) }
//! ```
use super::QuantConfig;
use crate::backend::gptq::{gptq_matmul, marlin_weight_repack};
use crate::candle::{
    quantized::{gguf_file, QMatMul, QTensor},
    DType, Device, Result, Tensor,
};
use crate::openai::distributed::shard;
#[cfg(feature = "cuda")]
use attention_rs::gguf_linear::gguf_iq_matmul;
#[cfg(feature = "cuda")]
use attention_rs::gguf_linear::gguf_matmul;
#[cfg(feature = "cuda")]
use attention_rs::gguf_linear::is_iq_gguf_dtype;
#[cfg(feature = "cuda")]
use attention_rs::gguf_linear::is_native_gguf_dtype;
use candle_core::quantized;
use candle_core::Module;
pub use candle_nn::var_builder::Shard;
pub use candle_nn::var_builder::ShardedVarBuilder as VarBuilder;

use std::cell::Cell;
use std::sync::Arc;
use tracing::warn;

thread_local! {
    static LINEAR_IS_PREFILL: Cell<bool> = const { Cell::new(false) };
}

pub struct LinearPrefillGuard {
    prev: bool,
}

impl Drop for LinearPrefillGuard {
    fn drop(&mut self) {
        LINEAR_IS_PREFILL.with(|flag| flag.set(self.prev));
    }
}

pub fn set_linear_is_prefill(is_prefill: bool) -> LinearPrefillGuard {
    let prev = LINEAR_IS_PREFILL.with(|flag| {
        let prev = flag.get();
        flag.set(is_prefill);
        prev
    });
    LinearPrefillGuard { prev }
}

pub fn linear_is_prefill() -> bool {
    LINEAR_IS_PREFILL.with(|flag| flag.get())
}

#[cfg(feature = "cuda")]
fn gguf_fp8_prefill() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        matches!(
            std::env::var("CANDLE_VLLM_GGUF_FP8_PREFILL").as_deref(),
            Ok("1" | "true")
        )
    });
    *ENABLED
}

/// Forward a GGUF projection, using the native IQ GEMM path when available.
///
/// Several quantized model implementations store their GGUF projections as
/// raw `QMatMul`s instead of `QLinear`s. Keep those call sites on the same
/// native IQ path used by `QLinear`, which is important for CUDA graph
/// capture because the fallback dequantizes the IQ tensor on every forward.
pub fn qmatmul_forward(linear: &QMatMul, x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "metal-kernels")]
    if let QMatMul::QTensor(weight) = linear {
        if x.device().is_metal() {
            if let Some(out) = attention_rs::metal_mm8::try_gguf_projection(x, weight)? {
                return Ok(out);
            }
        }
    }
    #[cfg(feature = "cuda")]
    if let QMatMul::QTensor(weight) = linear {
        let logical_rows = x.elem_count() / x.dim(candle_core::D::Minus1)?;
        if x.device().is_cuda()
            && logical_rows > 32
            && linear_is_prefill()
            && attention_rs::gguf_linear::has_gguf_prefill(weight.dtype())
        {
            let x = x.to_dtype(DType::F32)?;
            if gguf_fp8_prefill() {
                if let Some(out) = attention_rs::gguf_linear::try_gguf_fp8_prefill(&x, weight)? {
                    return Ok(out);
                }
            }
            return attention_rs::gguf_linear::gguf_prefill(&x, weight);
        }
        if is_native_gguf_dtype(weight.dtype()) && logical_rows <= 32 {
            let x = if x.dtype() == DType::F32 {
                x.clone()
            } else {
                x.to_dtype(DType::F32)?
            };
            return gguf_matmul(&x, weight);
        }
        if is_iq_gguf_dtype(weight.dtype()) {
            let x = if x.dtype() == DType::F32 {
                x.clone()
            } else {
                x.to_dtype(DType::F32)?
            };
            return gguf_iq_matmul(&x, weight);
        }
    }
    linear.forward(x)
}

#[derive(Clone, Debug)]
pub struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
    scales: Option<Tensor>,
    qzeros: Option<Tensor>,
    g_idx: Option<Tensor>,
    workspace: Option<Tensor>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self {
            weight,
            bias,
            scales: None,
            qzeros: None,
            g_idx: None,
            workspace: None,
        }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub fn scales(&self) -> Option<&Tensor> {
        self.scales.as_ref()
    }

    pub fn qzeros(&self) -> Option<&Tensor> {
        self.qzeros.as_ref()
    }

    pub fn g_idx(&self) -> Option<&Tensor> {
        self.g_idx.as_ref()
    }

    pub fn workspace(&self) -> Option<&Tensor> {
        self.workspace.as_ref()
    }

    #[cfg(feature = "cuda")]
    pub fn reload(&mut self) -> Result<()> {
        self.weight = self.weight.reload()?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn offload(&mut self) -> Result<()> {
        self.weight = self.weight.offload()?;
        Ok(())
    }
}

//Revised to improve performance for batched matmul
//Remember use this linear layer throughout all of the models
impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal-kernels")]
        if self.bias.is_none() && x.device().is_metal() && x.dtype() == DType::BF16 {
            if let Some(out) = attention_rs::metal_mm8::try_bf16_mm8(x, &self.weight)? {
                return Ok(out);
            }
        }
        let w = match *x.dims() {
            [b1, seq_len, _, _] => {
                if seq_len > 1 {
                    self.weight.broadcast_left((b1, seq_len))?.t()?
                } else {
                    self.weight.t()?
                }
            }
            [bsize, seq_len, _] => {
                if seq_len > 1 {
                    self.weight.broadcast_left(bsize)?.t()?
                } else {
                    self.weight.t()?
                }
            }
            _ => self.weight.t()?,
        };
        let x = match *x.dims() {
            [bsize, seq_len, dim1, dim2] => {
                if seq_len > 1 {
                    x.matmul(&w)?
                } else {
                    let wdim = w.dims()[w.dims().len() - 1];
                    x.reshape((bsize * seq_len, dim1, dim2))?
                        .matmul(&w)?
                        .reshape((bsize, seq_len, dim1, wdim))?
                }
            }
            [bsize, seq_len, dim] => {
                if seq_len > 1 {
                    x.matmul(&w)?
                } else {
                    let wdim = w.dims()[w.dims().len() - 1];
                    x.reshape((bsize * seq_len, dim))?
                        .matmul(&w)?
                        .reshape((bsize, seq_len, wdim))?
                }
            }
            _ => x.matmul(&w)?,
        };

        match &self.bias {
            None => Ok(x),
            Some(bias) => x.broadcast_add(bias),
        }
    }
}

pub fn linear_no_bias(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    shard: Shard,
) -> Result<Linear> {
    let weight = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
    Ok(Linear::new(weight, None))
}

pub fn linear(in_dim: usize, out_dim: usize, vb: VarBuilder, shard: Shard) -> Result<Linear> {
    let ws = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
    let bs = vb.get((out_dim,), "bias")?;
    Ok(Linear::new(ws, Some(bs)))
}

pub fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: VarBuilder,
    shard: Shard,
) -> Result<Linear> {
    if bias {
        linear(in_dim, out_dim, vb, shard)
    } else {
        linear_no_bias(in_dim, out_dim, vb, shard)
    }
}

pub fn qlinear(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    shards: Shard,
    quant_config: &Option<QuantConfig>,
    bias: bool,
    dtype: DType,
) -> Result<Linear> {
    match quant_config {
        Some(cfg) => {
            let marlin_compatible = if (cfg.quant_method != "gptq" && cfg.quant_method != "awq")
                || (cfg.bits != 4 && cfg.bits != 8)
            {
                false
            } else {
                true
            };
            let marlin_format = cfg.checkpoint_format.is_some()
                && cfg.checkpoint_format.as_ref().unwrap() == "marlin";

            let ws = vb.get_with_hints_dtype(
                if cfg.quant_method == "gptq" {
                    //quantized gptq (k/pack_factor, n) format
                    (
                        in_dim / (32 / cfg.bits) / if marlin_format { 2 } else { 1 },
                        out_dim * if marlin_format { 2 } else { 1 },
                    )
                } else {
                    //quantized awq (k, n/pack_factor) format
                    (
                        in_dim * if marlin_format { 2 } else { 1 },
                        out_dim / (32 / cfg.bits) / if marlin_format { 2 } else { 1 },
                    )
                },
                if marlin_format { "B" } else { "qweight" },
                shards,
                DType::U32,
            )?;

            let scale_and_zero_size = in_dim / (cfg.group_size as usize);
            let scales = vb
                .get_with_hints_dtype(
                    (scale_and_zero_size, out_dim),
                    if marlin_format { "s" } else { "scales" },
                    shards,
                    DType::F16,
                )?
                .to_dtype(dtype)?;

            let in_dim_partition = if shards.dim == 0 {
                in_dim / shards.world_size
            } else {
                in_dim
            };

            let out_dim_partition = if shards.dim == 1 {
                out_dim / shards.world_size
            } else {
                out_dim
            };

            let bs = if bias {
                let bs = vb
                    .get_with_hints_dtype(
                        (out_dim,),
                        "bias",
                        shard(0, shards.rank, shards.world_size),
                        DType::F16,
                    )?
                    .to_dtype(dtype)?;
                Some(bs)
            } else {
                None
            };

            if marlin_format {
                let workspace = Tensor::zeros(out_dim_partition, DType::U32, vb.device())?;
                //marlin weight file
                Ok(Linear {
                    weight: ws,
                    bias: bs,
                    scales: Some(scales),
                    qzeros: None,
                    g_idx: None,
                    workspace: Some(workspace),
                })
            } else {
                let qzeros = vb.get_with_hints_dtype(
                    (scale_and_zero_size, out_dim / (32 / cfg.bits)),
                    "qzeros",
                    shards,
                    DType::U32,
                )?;
                let g_idx = if cfg.quant_method == "gptq" {
                    let mut g_idx = vb.get_with_hints_dtype(
                        (in_dim,),
                        "g_idx",
                        Default::default(),
                        DType::U32,
                    )?;
                    g_idx = if shards.world_size > 1 {
                        let dim_size = g_idx.dims()[0];
                        let start = shards.rank * (dim_size / shards.world_size);
                        g_idx
                            .narrow(0, start, dim_size / shards.world_size)?
                            .contiguous()?
                    } else {
                        g_idx
                    };
                    Some(g_idx)
                } else {
                    None
                };

                if (cfg.sym.is_some() && !cfg.sym.unwrap())
                    || cfg.bits != 4
                    || !matches!(cfg.group_size, 64 | 128 | -1)
                    || (cfg.desc_act.is_some()
                        && cfg.desc_act.unwrap()
                        && cfg.quant_method == "gptq")
                {
                    //only model with 4-bit and desc_act==false can be repacked to marlin format
                    if cfg.quant_method == "marlin" {
                        warn!("The current GPTQ model does no compatible with marlin format because one of the following conditions: !cfg.sym || cfg.bits != 4 || (cfg.group_size != 128 && cfg.group_size != -1) || (cfg.desc_act == true)");
                    }
                    //conventional gptq format
                    Ok(Linear {
                        weight: ws,
                        bias: bs,
                        scales: Some(scales),
                        qzeros: Some(qzeros),
                        g_idx,
                        workspace: None,
                    })
                } else {
                    //repack gptq format to marlin
                    fn get_scale_perms() -> (Vec<u32>, Vec<u32>) {
                        let mut scale_perm: Vec<u32> = Vec::new();
                        for i in 0..8 {
                            scale_perm.extend((0..8).map(|j| i + 8 * j));
                        }
                        let mut scale_perm_single: Vec<u32> = Vec::new();
                        for i in 0..4 {
                            scale_perm_single
                                .extend([0, 1, 8, 9, 16, 17, 24, 25].iter().map(|&j| 2 * i + j));
                        }
                        (scale_perm, scale_perm_single)
                    }

                    fn marlin_permute_scales(
                        s: &Tensor,
                        size_k: usize,
                        size_n: usize,
                        group_size: i32,
                        _num_bits: u32,
                    ) -> Result<Tensor> {
                        let (scale_perm, scale_perm_single) = get_scale_perms();
                        let s = if (group_size as usize) < size_k && group_size != -1 {
                            let s = s.reshape(((), scale_perm.len()))?;
                            let scale_perm_tensor =
                                Tensor::from_slice(&scale_perm, scale_perm.len(), s.device())?;
                            s.index_select(&scale_perm_tensor, 1)?
                        } else {
                            let s = s.reshape(((), scale_perm_single.len()))?;
                            let scale_perm_single_tensor = Tensor::from_slice(
                                &scale_perm_single,
                                scale_perm_single.len(),
                                s.device(),
                            )?;
                            s.index_select(&scale_perm_single_tensor, 1)?
                        };

                        let s = s.reshape(((), size_n))?.contiguous()?;
                        Ok(s)
                    }

                    let ws = if marlin_compatible {
                        marlin_weight_repack(&ws, cfg.bits as i32, cfg.quant_method != "gptq")?
                    } else {
                        ws
                    }; //repack to marlin format

                    let scales = if marlin_compatible {
                        marlin_permute_scales(
                            &scales,
                            in_dim_partition,
                            out_dim_partition,
                            cfg.group_size,
                            cfg.bits as u32,
                        )?
                    } else {
                        scales
                    };

                    let workspace = Tensor::zeros(out_dim_partition, DType::U32, vb.device())?;
                    Ok(Linear {
                        weight: ws,
                        bias: bs,
                        scales: Some(scales),
                        qzeros: Some(qzeros),
                        g_idx,
                        workspace: Some(workspace),
                    })
                }
            }
        }
        None => linear_b(in_dim, out_dim, bias, vb, shards),
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct QLinear {
    inner: QMatMul,
    bias: Option<Tensor>,
    scales: Option<Tensor>,
    qzeros: Option<Tensor>,
    g_idx: Option<Tensor>,
    workspace: Option<Tensor>,
    group_size: i32,
    bits: i32,
    dtype: DType,
    is_awq: bool,
    transposed_weight: bool,
}

impl QLinear {
    #[cfg(feature = "metal-graph")]
    pub(crate) fn graph_weight(&self) -> Option<&QTensor> {
        match &self.inner {
            QMatMul::QTensor(w) if self.bias.is_none() && !self.transposed_weight => Some(w),
            _ => None,
        }
    }
    fn ggml_dtype_from_str(quant: &str) -> quantized::GgmlDType {
        use quantized::GgmlDType;
        match quant.to_lowercase().as_str() {
            "q40" | "q4_0" => GgmlDType::Q4_0,
            "q4" | "q41" | "q4_1" => GgmlDType::Q4_1,
            "q50" | "q5_0" => GgmlDType::Q5_0,
            "q5" | "q51" | "q5_1" => GgmlDType::Q5_1,
            "q8" | "q80" | "q8_0" => GgmlDType::Q8_0,
            "q2k" | "q2_k" => GgmlDType::Q2K,
            "q3k" | "q3_k" => GgmlDType::Q3K,
            "q4k" | "q4_k" => GgmlDType::Q4K,
            "q5k" | "q5_k" => GgmlDType::Q5K,
            "q6k" | "q6_k" => GgmlDType::Q6K,
            _ => {
                tracing::warn!("ISQ: unknown quant type '{}', defaulting to Q4K", quant);
                GgmlDType::Q4K
            }
        }
    }

    fn compatible_ggml_dtype(
        weight: &Tensor,
        ggml_dtype: quantized::GgmlDType,
    ) -> Result<Option<quantized::GgmlDType>> {
        use quantized::GgmlDType;
        let last_dim = weight.dim(candle_core::D::Minus1)?;
        if last_dim % ggml_dtype.block_size() == 0 {
            Ok(Some(ggml_dtype))
        } else if last_dim % GgmlDType::Q8_0.block_size() == 0 {
            tracing::warn!(
                "ISQ: weight {:?} incompatible with {:?} (block_size {}), \
                falling back to Q8_0 (block_size {})",
                weight.shape(),
                ggml_dtype,
                ggml_dtype.block_size(),
                GgmlDType::Q8_0.block_size()
            );
            Ok(Some(GgmlDType::Q8_0))
        } else {
            tracing::warn!(
                "ISQ: weight {:?} incompatible with any GGUF dtype, keeping unquantized",
                weight.shape()
            );
            Ok(None)
        }
    }

    pub fn native_quantize_supported(
        last_dim: usize,
        quant: &str,
        device: &Device,
    ) -> Result<bool> {
        use quantized::GgmlDType;
        let ggml_dtype = Self::ggml_dtype_from_str(quant);
        let actual_ggml_dtype = if last_dim % ggml_dtype.block_size() == 0 {
            Some(ggml_dtype)
        } else if last_dim % GgmlDType::Q8_0.block_size() == 0 {
            Some(GgmlDType::Q8_0)
        } else {
            None
        };
        Ok(actual_ggml_dtype
            .map(|dtype| QTensor::supports_native_quantize(device, dtype))
            .unwrap_or(false))
    }

    pub fn new<R: std::io::Read + std::io::Seek>(
        ct: &gguf_file::Content,
        r: &mut R,
        name: &str,
        device: &Device,
    ) -> Result<Self> {
        let w = ct.tensor(r, &format!("{name}.weight"), device)?;
        let b = ct.tensor(r, &format!("{name}.bias"), device)?;
        let inner = QMatMul::from_qtensor(w)?;
        let bias = b.dequantize(device)?;
        Ok(Self {
            inner,
            bias: Some(bias),
            scales: None,
            qzeros: None,
            g_idx: None,
            workspace: None,
            group_size: 0,
            bits: 0,
            dtype: DType::F32,
            is_awq: false,
            transposed_weight: false,
        })
    }

    pub fn from_linear(linear: Linear, group_size: i32, bits: i32, is_awq: bool) -> Self {
        Self {
            inner: QMatMul::Tensor(linear.weight().clone()),
            bias: linear.bias().cloned(),
            scales: linear.scales().cloned(),
            qzeros: linear.qzeros().cloned(),
            g_idx: linear.g_idx().cloned(),
            workspace: linear.workspace().cloned(),
            group_size,
            bits,
            dtype: linear.weight().dtype(),
            is_awq,
            transposed_weight: false,
        }
    }

    pub fn from_parts(w: Tensor, b: Option<Tensor>) -> Self {
        let dtype = w.dtype();
        Self {
            inner: QMatMul::Tensor(w),
            bias: b,
            scales: None,
            qzeros: None,
            g_idx: None,
            workspace: None,
            group_size: 0,
            bits: 0,
            dtype,
            is_awq: false,
            transposed_weight: false,
        }
    }

    pub fn from_qparts(w: QTensor, b: Option<Tensor>) -> Self {
        if let Some(ref b) = b {
            assert_eq!(b.dtype(), DType::F32);
        }
        Self {
            inner: QMatMul::QTensor(Arc::new(w)),
            bias: b,
            scales: None,
            qzeros: None,
            g_idx: None,
            workspace: None,
            group_size: 0,
            bits: 0,
            dtype: DType::F32,
            is_awq: false,
            transposed_weight: false,
        }
    }

    pub fn from_qparts_x(w: QTensor, b: Option<Tensor>, dtype: DType, transposed: bool) -> Self {
        let bx = match b {
            Some(b_) => {
                if b_.dtype() != DType::F32 {
                    Some(b_.to_dtype(DType::F32).unwrap())
                } else {
                    Some(b_)
                }
            }
            _ => None,
        };

        Self {
            inner: QMatMul::QTensor(Arc::new(w)),
            bias: bx,
            scales: None,
            qzeros: None,
            g_idx: None,
            workspace: None,
            group_size: 0,
            bits: 0,
            dtype,
            is_awq: false,
            transposed_weight: transposed,
        }
    }

    pub fn from_arc_qtensor(w: Arc<QTensor>, dtype: DType) -> Self {
        Self {
            inner: QMatMul::QTensor(w),
            bias: None,
            scales: None,
            qzeros: None,
            g_idx: None,
            workspace: None,
            group_size: 0,
            bits: 0,
            dtype,
            is_awq: false,
            transposed_weight: false,
        }
    }

    pub fn from_linear_x(
        linear: Linear,
        quant: String,
        quant_config: &Option<QuantConfig>,
    ) -> Self {
        match quant_config {
            Some(cfg) => {
                assert!(
                    cfg.quant_method == "gptq"
                        || cfg.quant_method == "awq"
                        || cfg.quant_method == "marlin"
                        || quant == "marlin"
                );
                QLinear::from_linear(
                    linear,
                    cfg.group_size,
                    cfg.bits as i32,
                    cfg.quant_method == "awq",
                )
            }
            None => {
                let ggml_dtype = Self::ggml_dtype_from_str(quant.as_str());
                let weight = linear.weight().clone();
                let qbias = linear.bias().cloned();
                let dtype = weight.dtype();
                let Some(actual_ggml_dtype) =
                    Self::compatible_ggml_dtype(&weight, ggml_dtype).unwrap()
                else {
                    let inner = QMatMul::Tensor(weight);
                    return QLinear {
                        inner,
                        bias: qbias,
                        scales: None,
                        qzeros: None,
                        g_idx: None,
                        workspace: None,
                        group_size: 0,
                        bits: 0,
                        dtype,
                        is_awq: false,
                        transposed_weight: false,
                    };
                };
                let qtensor = QTensor::quantize_owned(weight, actual_ggml_dtype).unwrap();
                QLinear::from_qparts_x(qtensor, qbias, dtype, false)
            }
        }
    }

    pub fn from_linear_x_on_device(
        linear: Linear,
        quant: String,
        quant_config: &Option<QuantConfig>,
        device: &Device,
    ) -> Self {
        if quant_config.is_some() {
            return Self::from_linear_x(linear, quant, quant_config);
        }
        let ggml_dtype = Self::ggml_dtype_from_str(quant.as_str());
        let weight = linear.weight();
        let qbias = linear
            .bias()
            .map(|b| b.to_device(device).unwrap().to_dtype(DType::F32).unwrap());
        let dtype = weight.dtype();
        let Some(actual_ggml_dtype) = Self::compatible_ggml_dtype(weight, ggml_dtype).unwrap()
        else {
            let inner = QMatMul::Tensor(weight.to_device(device).unwrap());
            return QLinear {
                inner,
                bias: qbias,
                scales: None,
                qzeros: None,
                g_idx: None,
                workspace: None,
                group_size: 0,
                bits: 0,
                dtype,
                is_awq: false,
                transposed_weight: false,
            };
        };
        let qtensor = QTensor::quantize_on_device(weight, actual_ggml_dtype, device).unwrap();
        QLinear::from_qparts_x(qtensor, qbias, dtype, false)
    }

    pub fn from_old_and_qmatmul(inner: QMatMul, old: &Self) -> Self {
        Self {
            inner,
            bias: old.bias.clone(),
            scales: None,
            qzeros: None,
            g_idx: None,
            workspace: None,
            group_size: 0,
            bits: 0,
            dtype: old.dtype,
            is_awq: false,
            transposed_weight: false,
        }
    }

    pub fn inner(&mut self) -> &mut QMatMul {
        &mut self.inner
    }

    pub fn inner_ref(&self) -> &QMatMul {
        &self.inner
    }

    pub fn is_quant(&self) -> bool {
        matches!(self.inner, QMatMul::QTensor(_))
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Materialize a quantized weight for the vocabulary-padding path.
    pub fn dequantize(&self) -> Result<Tensor> {
        self.inner.dequantize_f16()
    }

    pub fn bias_mut(&mut self) -> Option<&mut Tensor> {
        self.bias.as_mut()
    }

    #[cfg(feature = "cuda")]
    pub fn offload(&mut self) -> Result<()> {
        let w = match &self.inner {
            QMatMul::Tensor(qw) => qw.offload()?,
            _ => {
                unreachable!()
            }
        };
        self.inner = QMatMul::Tensor(w);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn reload(&mut self) -> Result<()> {
        let w = match &self.inner {
            QMatMul::Tensor(qw) => qw.reload()?,
            _ => {
                unreachable!()
            }
        };
        self.inner = QMatMul::Tensor(w);
        Ok(())
    }
}

impl QLinear {
    fn forward_inner(&self, x: &Tensor) -> Result<Tensor> {
        qmatmul_forward(&self.inner, x)
    }

    pub fn forward_no_dequant(&self, x: &Tensor) -> Result<Tensor> {
        let xs = match *x.dims() {
            [bsize, seq_len, dim1, dim2] => {
                if seq_len > 1 {
                    x.to_dtype(DType::F32)?
                } else {
                    x.reshape((bsize, dim1, dim2))?.to_dtype(DType::F32)?
                }
            }
            [bsize, seq_len, dim] => {
                if seq_len > 1 {
                    x.to_dtype(DType::F32)?
                } else {
                    x.reshape((bsize, dim))?.to_dtype(DType::F32)?
                }
            }
            _ => x.to_dtype(DType::F32)?,
        };
        let xs = match *x.dims() {
            [bsize, seq_len, dim1, _] => {
                if seq_len > 1 {
                    self.forward_inner(&xs)?
                } else {
                    self.forward_inner(&xs)?
                        .reshape((bsize, seq_len, dim1, ()))?
                }
            }
            [bsize, seq_len, _] => {
                if seq_len > 1 {
                    self.forward_inner(&xs)?
                } else {
                    self.forward_inner(&xs)?.reshape((bsize, seq_len, ()))?
                }
            }
            _ => self.forward_inner(&xs)?,
        };

        if let Some(bias) = &self.bias {
            xs.broadcast_add(bias)
        } else {
            Ok(xs)
        }
    }

    pub fn forward_via_dequant(&self, x: &Tensor) -> Result<Tensor> {
        let in_dtype = x.dtype();
        let w = self.inner.dequantize_f16()?.to_dtype(in_dtype)?;
        let x = match *x.dims() {
            [bsize, seq_len, dim1, dim2] => {
                if seq_len > 1 {
                    let w = w.broadcast_left((bsize, seq_len))?;
                    x.matmul(&w)?
                } else {
                    let wdim = w.dims()[w.dims().len() - 1];
                    x.reshape((bsize * seq_len, dim1, dim2))?
                        .matmul(&w)?
                        .reshape((bsize, seq_len, dim1, wdim))?
                }
            }
            [bsize, seq_len, dim] => {
                if seq_len > 1 {
                    let w = w.broadcast_left(bsize)?;
                    x.matmul(&w)?
                } else {
                    let wdim = w.dims()[w.dims().len() - 1];
                    x.reshape((bsize * seq_len, dim))?
                        .matmul(&w)?
                        .reshape((bsize, seq_len, wdim))?
                }
            }
            _ => x.matmul(&w)?,
        };
        // let x = x.to_dtype(DType::F16)?;
        if let Some(bias) = &self.bias {
            x.broadcast_add(bias)
        } else {
            Ok(x)
        }
    }
}

impl Module for QLinear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match (
            &self.inner,
            &self.scales,
            &self.qzeros,
            &self.g_idx,
            &self.workspace,
        ) {
            (QMatMul::Tensor(qw), Some(scale), qzeros, g_idx, workspace) => {
                //gptq (only f16/bf16 inputs for marlin format)
                let x = match *x.dims() {
                    [bsize, seq_len, dim1, dim2] => {
                        let x = x.reshape((bsize * seq_len, dim1, dim2))?;
                        let o = gptq_matmul(
                            &x,
                            qw,
                            scale,
                            qzeros,
                            g_idx,
                            workspace,
                            self.bits,
                            self.group_size,
                            self.is_awq,
                        )?;
                        o.reshape((bsize, seq_len, dim1, ()))?
                    }
                    [_, _, _] => gptq_matmul(
                        x,
                        qw,
                        scale,
                        qzeros,
                        g_idx,
                        workspace,
                        self.bits,
                        self.group_size,
                        self.is_awq,
                    )?,
                    [seq_len, dim] => {
                        let x = x.reshape((1, seq_len, dim))?;
                        let o = gptq_matmul(
                            &x,
                            qw,
                            scale,
                            qzeros,
                            g_idx,
                            workspace,
                            self.bits,
                            self.group_size,
                            self.is_awq,
                        )?;
                        o.reshape((seq_len, ()))?
                    }
                    _ => panic!("Invalid input format!"),
                };

                if let Some(bias) = &self.bias {
                    x.broadcast_add(bias)
                } else {
                    Ok(x)
                }
            }
            _ => {
                if self.transposed_weight {
                    self.forward_via_dequant(x)
                } else {
                    self.forward_no_dequant(x)
                }
            }
        }
    }
}

/// FP8 Linear layer with block-wise scales
#[derive(Debug, Clone)]
pub struct LnFp8 {
    pub weight: Tensor,
    pub weight_scale: Tensor,
    pub weight_scale_cutlass: Option<Tensor>,
    /// Static ModelOpt FP8 activation scale (usually amax / 448).
    pub input_scale: Option<f32>,
    pub bias: Option<Tensor>,
    pub weight_block_size: Vec<usize>,
    pub sm_version: usize,
}

fn load_fp8_weight(vb: &VarBuilder, shape: (usize, usize), shard: Shard) -> Result<Tensor> {
    // Native FP8 checkpoints expose E4M3 weights. Keep the U8 fallback for
    // older exports that preserve the same bytes as an unsigned tensor.
    vb.get_with_hints_dtype(shape, "weight", shard, DType::F8E4M3)
        .or_else(|_| vb.get_with_hints_dtype(shape, "weight", shard, DType::U8))
}

/// Check the shape returned by a sharded scale load before treating it as a
/// channel-wise scale. `ShardedSafeTensors` derives the returned shape from
/// the checkpoint tensor, not from the requested shape, so a block scale such
/// as `[48, 40]` can be returned by a probe for `[6144, 1]` on two ranks.
pub(crate) fn is_channel_scale_shape(shape: &[usize], out_dim: usize, shard: Shard) -> bool {
    if shape.len() != 2 || shape[1] != 1 {
        return false;
    }
    let local_out = if shard.world_size > 1 && shard.dim == 0 {
        out_dim.checked_div(shard.world_size).unwrap_or(0)
    } else {
        out_dim
    };
    shape[0] == local_out || shape[0] == out_dim
}

pub(crate) fn load_fp8_input_scale(vb: &VarBuilder) -> Result<Option<f32>> {
    if !vb.contains_tensor("input_scale") {
        return Ok(None);
    }

    // ModelOpt stores this as a replicated scalar. Never shard it: scalar
    // tensors have no dimension for the VarBuilder backend to index.
    let no_shard = Shard::default();
    let t = vb
        .get_with_hints_dtype((), "input_scale", no_shard, DType::F32)
        .or_else(|_| vb.get_with_hints_dtype((1,), "input_scale", no_shard, DType::F32))?;
    let scale = t
        .flatten_all()?
        .to_vec1::<f32>()?
        .first()
        .copied()
        .ok_or_else(|| {
            candle_core::Error::Msg("LnFp8: input_scale must contain one scalar".into())
        })?;
    if !scale.is_finite() || scale <= 0.0 {
        candle_core::bail!("LnFp8: input_scale must be finite and positive, got {scale}");
    }
    Ok(Some(scale))
}

impl LnFp8 {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilder,
        shard: Shard,
        quant_cfg: &QuantConfig,
    ) -> Result<Self> {
        let block_size = quant_cfg.fp8_block_size(in_dim)?;

        let weight = load_fp8_weight(&vb, (out_dim, in_dim), shard)?;

        let by = block_size[0];
        let bx = block_size[1];

        let scale_dim0 = (out_dim + by - 1) / by;
        let scale_dim1 = (in_dim + bx - 1) / bx;

        let weight_scale = match vb.get_with_hints_dtype(
            (scale_dim0, scale_dim1),
            "weight_scale",
            shard,
            DType::F32,
        ) {
            Ok(s) => s,
            Err(_) => vb
                .get_with_hints_dtype(
                    (scale_dim0, scale_dim1),
                    "weight_scale_inv",
                    shard,
                    DType::F32,
                )
                .map_err(|_| {
                    candle_core::Error::Msg(
                        "LnFp8: Missing weight_scale or weight_scale_inv".into(),
                    )
                })?,
        };
        let input_scale = load_fp8_input_scale(&vb)?;

        #[cfg(feature = "cuda")]
        let sm_version = attention_rs::cuda_utils::sm_version(vb.device().as_cuda_device()?)
            .unwrap_or(0) as usize;

        #[cfg(not(feature = "cuda"))]
        let sm_version = 0;

        #[cfg(feature = "cutlass")]
        let weight_scale_cutlass = if sm_version >= 100 {
            Some(weight_scale.t()?)
        } else if sm_version >= 90 {
            Some(weight_scale.t()?.force_contiguous()?)
        } else {
            None
        };

        #[cfg(not(feature = "cutlass"))]
        let weight_scale_cutlass = None;

        // Load bias if present
        let bias = vb.get((out_dim,), "bias");
        let bias = if bias.is_ok() {
            let bs = bias.unwrap();
            let bs = if shard.world_size > 1 {
                let dim_size = bs.dim(0)?;
                let start = shard.rank * (dim_size / shard.world_size);
                bs.narrow(0, start, dim_size / shard.world_size)?
                    .contiguous()?
            } else {
                bs
            };
            Some(bs)
        } else {
            None
        };

        Ok(Self {
            weight,
            weight_scale,
            weight_scale_cutlass,
            input_scale,
            bias,
            weight_block_size: block_size,
            sm_version,
        })
    }
}

fn load_ln_fp8_with_hints(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    shard: Shard,
    quant_cfg: &QuantConfig,
    load_bias: bool,
) -> Result<LnFp8> {
    // Some FP8 exporters store a per-tensor weight scale as a scalar rather
    // than a 2-D block-scale matrix. Materialize it as the local scale matrix
    // so it remains valid when the weight is tensor-parallel sharded.
    fn load_scale(
        vb: &VarBuilder,
        name: &str,
        scale_dim0: usize,
        scale_dim1: usize,
        shard: Shard,
    ) -> Result<Option<Tensor>> {
        let no_shard = Shard::default();
        let scalar = vb
            .get_with_hints_dtype((), name, no_shard, DType::F32)
            .or_else(|_| vb.get_with_hints_dtype((1,), name, no_shard, DType::F32));
        if let Ok(scalar) = scalar {
            let local_dim0 = if shard.world_size > 1 && shard.dim == 0 {
                scale_dim0 / shard.world_size
            } else {
                scale_dim0
            };
            let local_dim1 = if shard.world_size > 1 && shard.dim == 1 {
                scale_dim1 / shard.world_size
            } else {
                scale_dim1
            };
            return Ok(Some(
                scalar
                    .broadcast_as((local_dim0, local_dim1))?
                    .contiguous()?,
            ));
        }
        Ok(None)
    }

    fn normalize_sharded_2d(
        t: Tensor,
        shard: Shard,
        global_dim0: usize,
        global_dim1: usize,
        name: &str,
    ) -> Result<Tensor> {
        if shard.world_size <= 1 {
            return Ok(t);
        }
        if shard.dim > 1 {
            candle_core::bail!("LnFp8: unsupported shard dim {} for {}", shard.dim, name);
        }
        let (d0, d1) = t.dims2()?;
        if shard.dim == 0 {
            let local = global_dim0 / shard.world_size;
            if d0 == local {
                return Ok(t);
            }
            if d0 == global_dim0 {
                return t.narrow(0, shard.rank * local, local)?.contiguous();
            }
            candle_core::bail!(
                "LnFp8: unexpected {} shape ({}, {}), shard dim 0 expects local {} or global {}",
                name,
                d0,
                d1,
                local,
                global_dim0
            )
        } else {
            let local = global_dim1 / shard.world_size;
            if d1 == local {
                return Ok(t);
            }
            if d1 == global_dim1 {
                return t.narrow(1, shard.rank * local, local)?.contiguous();
            }
            candle_core::bail!(
                "LnFp8: unexpected {} shape ({}, {}), shard dim 1 expects local {} or global {}",
                name,
                d0,
                d1,
                local,
                global_dim1
            )
        }
    }

    fn normalize_sharded_1d(
        t: Tensor,
        shard: Shard,
        global_dim: usize,
        name: &str,
    ) -> Result<Tensor> {
        if shard.world_size <= 1 {
            return Ok(t);
        }
        let d0 = t.dim(0)?;
        let local = global_dim / shard.world_size;
        if d0 == local {
            return Ok(t);
        }
        if d0 == global_dim {
            return t.narrow(0, shard.rank * local, local)?.contiguous();
        }
        candle_core::bail!(
            "LnFp8: unexpected {} shape ({}), expects local {} or global {}",
            name,
            d0,
            local,
            global_dim
        )
    }

    let mut block_size = quant_cfg.fp8_block_size(in_dim)?;

    let by = block_size[0];
    let bx = block_size[1];
    let scale_dim0 = (out_dim + by - 1) / by;
    let scale_dim1 = (in_dim + bx - 1) / bx;

    let weight = load_fp8_weight(&vb, (out_dim, in_dim), shard)?;
    let weight = normalize_sharded_2d(weight, shard, out_dim, in_dim, "weight")?;
    if quant_cfg.scale_fmt.as_deref() == Some("ue8m0") {
        let scales =
            vb.get_with_hints_dtype((scale_dim0, scale_dim1), "scale", shard, DType::F8E8M0)?;
        let weight_scale = normalize_sharded_2d(scales, shard, scale_dim0, scale_dim1, "scale")?;
        let bias = if load_bias {
            Some(vb.get_with_hints(
                out_dim,
                "bias",
                if shard.dim == 0 {
                    shard
                } else {
                    Shard::default()
                },
            )?)
        } else {
            None
        };
        return Ok(LnFp8 {
            weight,
            weight_scale,
            weight_scale_cutlass: None,
            input_scale: None,
            bias,
            weight_block_size: block_size,
            sm_version: 0,
        });
    }
    // compressed-tensors channel-wise FP8 stores one scale per output row,
    // [out_dim, 1], rather than a block-scale matrix.  A row-parallel
    // projection must not shard that singleton input dimension.
    let channel_shard = if shard.dim == 0 {
        shard
    } else {
        Shard::default()
    };
    let channel_scale = ["weight_scale", "weight_scale_inv", "scale"]
        .into_iter()
        .find_map(|name| {
            let scale = vb
                .get_with_hints_dtype((out_dim, 1), name, channel_shard, DType::F32)
                .ok()?;
            is_channel_scale_shape(scale.dims(), out_dim, channel_shard).then_some(scale)
        });
    let (weight_scale, scale_shard, scale_global_dim) = if let Some(scale) = channel_scale {
        // The kernel uses the local input width as the channel-wise block
        // width, including for row-parallel weights.
        block_size = vec![1, weight.dim(1)?];
        (scale, channel_shard, (out_dim, 1))
    } else {
        let weight_scale = if let Some(s) =
            load_scale(&vb, "weight_scale", scale_dim0, scale_dim1, shard)?
        {
            s
        } else if let Some(s) = load_scale(&vb, "weight_scale_inv", scale_dim0, scale_dim1, shard)?
        {
            s
        } else if let Some(s) = load_scale(&vb, "scale", scale_dim0, scale_dim1, shard)? {
            s
        } else {
            match vb.get_with_hints_dtype(
                (scale_dim0, scale_dim1),
                "weight_scale",
                shard,
                DType::F32,
            ) {
                Ok(s) => s,
                Err(_) => match vb.get_with_hints_dtype(
                    (scale_dim0, scale_dim1),
                    "weight_scale_inv",
                    shard,
                    DType::F32,
                ) {
                    Ok(s) => s,
                    Err(_) => vb
                        .get_with_hints_dtype((scale_dim0, scale_dim1), "scale", shard, DType::F32)
                        .map_err(|_| {
                            candle_core::Error::Msg(
                                "LnFp8: Missing weight_scale, weight_scale_inv, or scale".into(),
                            )
                        })?,
                },
            }
        };
        (weight_scale, shard, (scale_dim0, scale_dim1))
    };
    let weight_scale = normalize_sharded_2d(
        weight_scale,
        scale_shard,
        scale_global_dim.0,
        scale_global_dim.1,
        "weight_scale(_inv)",
    )?;
    let input_scale = load_fp8_input_scale(&vb)?;

    #[cfg(feature = "cuda")]
    let sm_version =
        attention_rs::cuda_utils::sm_version(vb.device().as_cuda_device()?).unwrap_or(0) as usize;

    #[cfg(not(feature = "cuda"))]
    let sm_version = 0;

    #[cfg(feature = "cutlass")]
    let weight_scale_cutlass = if sm_version >= 100 {
        Some(weight_scale.t()?)
    } else if sm_version >= 90 {
        Some(weight_scale.t()?.force_contiguous()?)
    } else {
        None
    };

    #[cfg(not(feature = "cutlass"))]
    let weight_scale_cutlass = None;

    let bias = if load_bias {
        vb.get_with_hints_dtype((out_dim,), "bias", shard, DType::F32)
            .ok()
            .map(|b| normalize_sharded_1d(b, shard, out_dim, "bias"))
            .transpose()?
    } else {
        None
    };

    Ok(LnFp8 {
        weight,
        weight_scale,
        weight_scale_cutlass,
        input_scale,
        bias,
        weight_block_size: block_size,
        sm_version,
    })
}

impl Module for LnFp8 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b_sz, seq_len, in_dim) = match x.dims() {
            [b, s, d] => (*b, *s, *d),
            [b, d] => (*b, 1, *d),
            _ => candle_core::bail!("LnFp8: Input should be 2D or 3D"),
        };

        let x_2d = x.reshape((b_sz * seq_len, in_dim))?;

        #[cfg(feature = "cuda")]
        if self.weight_scale.dtype() == DType::F8E8M0 {
            let out = attention_rs::fp8_linear::fp8_matmul_ue8m0(
                &x_2d,
                &self.weight,
                &self.weight_scale,
                &self.weight_block_size,
            )?;
            let out = if x.rank() == 3 {
                out.reshape((b_sz, seq_len, ()))?
            } else {
                out
            };
            return if let Some(b) = &self.bias {
                out.broadcast_add(b)
            } else {
                Ok(out)
            };
        }
        let out = attention_rs::fp8_linear::fp8_matmul_with_input_scale(
            &x_2d,
            &self.weight,
            &self.weight_scale,
            self.weight_scale_cutlass.as_ref(),
            &self.weight_block_size,
            self.input_scale,
            linear_is_prefill(),
        )?;

        let (_, out_dim) = out.dims2()?;
        let out = if seq_len > 1 {
            out.reshape((b_sz, seq_len, out_dim))?
        } else {
            out
        };

        match &self.bias {
            None => Ok(out),
            Some(bias) => out.broadcast_add(bias),
        }
    }
}

#[derive(Debug, Clone)]
pub enum LinearX {
    #[cfg(feature = "cuda")]
    Iq3Tiles(attention_rs::gguf_linear::Iq3Tiles),
    Linear(Linear),
    QLinear(QLinear),
    LnFp8(LnFp8),
    LnMxfp4(LnMxfp4),
    LnNvfp4(LnNvfp4),
}

impl Module for LinearX {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            #[cfg(feature = "cuda")]
            LinearX::Iq3Tiles(tiles) => tiles.forward(x, linear_is_prefill(), gguf_fp8_prefill()),
            LinearX::Linear(ln) => ln.forward(x),
            LinearX::QLinear(ln) => ln.forward(x),
            LinearX::LnFp8(ln) => ln.forward(x),
            LinearX::LnMxfp4(ln) => ln.forward(x),
            LinearX::LnNvfp4(ln) => ln.forward(x),
        }
    }
}

impl LinearX {
    pub(crate) fn from_gguf(weight: Arc<QTensor>, dtype: DType) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if weight.dtype() == candle_core::quantized::GgmlDType::IQ3_S
            && weight.device().is_cuda()
            && matches!(
                std::env::var("CANDLE_VLLM_GGUF_REPACK_IQ3_S").as_deref(),
                Ok("1" | "true")
            )
        {
            return Ok(Self::Iq3Tiles(attention_rs::gguf_linear::Iq3Tiles::new(
                &weight,
            )?));
        }
        Ok(Self::QLinear(QLinear::from_arc_qtensor(weight, dtype)))
    }

    pub fn as_nvfp4(&self) -> Option<&LnNvfp4> {
        match self {
            Self::LnNvfp4(ln) => Some(ln),
            _ => None,
        }
    }

    /// Run a dense linear while accepting activations with a different dtype.
    /// GGUF layout restoration can leave a dense F16/F32 matrix in the model
    /// even though the surrounding activations are F32.
    pub fn forward_dense_dtype_compatible(&self, x: &Tensor) -> Result<Tensor> {
        if let Self::Linear(linear) = self {
            let weight_dtype = linear.weight().dtype();
            if weight_dtype != x.dtype() {
                return linear
                    .forward(&x.to_dtype(weight_dtype)?)?
                    .to_dtype(x.dtype());
            }
        }
        self.forward(x)
    }

    pub fn new(
        weight: Tensor,
        bias: Option<Tensor>,
        quant: &Option<String>,
        quant_config: &Option<QuantConfig>,
    ) -> Self {
        let ln = Linear::new(weight, bias);
        if let Some(quantized_type) = quant {
            LinearX::QLinear(QLinear::from_linear_x(
                ln,
                quantized_type.clone(),
                quant_config,
            ))
        } else {
            LinearX::Linear(ln)
        }
    }

    #[cfg(feature = "cuda")]
    pub fn offload(&mut self) -> Result<()> {
        match self {
            LinearX::Linear(ln) => ln.offload(),
            LinearX::QLinear(ln) => ln.offload(),
            LinearX::LnFp8(_) => Ok(()),
            LinearX::LnMxfp4(_) => Ok(()),
            #[cfg(feature = "cuda")]
            LinearX::Iq3Tiles(_) => Ok(()),
            LinearX::LnNvfp4(_) => Ok(()),
        }
    }

    #[cfg(feature = "cuda")]
    pub fn reload(&mut self) -> Result<()> {
        match self {
            LinearX::Linear(ln) => ln.reload(),
            LinearX::QLinear(ln) => ln.reload(),
            LinearX::LnFp8(_) => Ok(()),
            LinearX::LnMxfp4(_) => Ok(()),
            #[cfg(feature = "cuda")]
            LinearX::Iq3Tiles(_) => Ok(()),
            LinearX::LnNvfp4(_) => Ok(()),
        }
    }
}

fn should_bypass_quant_for_module(vb: &VarBuilder, quant_config: &Option<QuantConfig>) -> bool {
    let Some(cfg) = quant_config else {
        return false;
    };
    let prefix = vb.prefix();
    if prefix.is_empty() {
        return false;
    }
    cfg.should_skip_module(&prefix)
}

fn has_fp4_scale_tensors(vb: &VarBuilder, is_mlx: bool) -> bool {
    if is_mlx {
        vb.contains_tensor("weight") && vb.contains_tensor("scales")
    } else {
        (vb.contains_tensor("weight_packed")
            || vb.contains_tensor("weight")
            || vb.contains_tensor("blocks"))
            && (vb.contains_tensor("weight_scale")
                || vb.contains_tensor("weight_scale_2")
                || vb.contains_tensor("weight_global_scale")
                || vb.contains_tensor("scales"))
    }
}

fn has_nvfp4_specific_tensors(vb: &VarBuilder, is_mlx: bool) -> bool {
    if is_mlx {
        vb.contains_tensor("weight") && vb.contains_tensor("scales")
    } else {
        vb.contains_tensor("weight_packed")
            || vb.contains_tensor("blocks")
            || vb.contains_tensor("weight_scale_2")
            || vb.contains_tensor("weight_global_scale")
    }
}

fn has_fp8_tensors(vb: &VarBuilder) -> bool {
    vb.contains_tensor("weight_scale")
        || vb.contains_tensor("weight_scale_inv")
        || vb.contains_tensor("scale")
}

pub fn linear_x(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    shard: Shard,
    quant: &Option<String>,
    quant_config: &Option<QuantConfig>,
    dtype: DType,
) -> Result<LinearX> {
    let bypass_quant = should_bypass_quant_for_module(&vb, quant_config);
    let quant_config_local = if bypass_quant {
        None
    } else {
        quant_config.clone()
    };
    let quant_local = if bypass_quant { None } else { quant.clone() };

    if let Some(cfg) = &quant_config_local {
        if cfg.quant_method == "fp8" {
            let has_fp8_scale = vb.contains_tensor("weight_scale")
                || vb.contains_tensor("weight_scale_inv")
                || vb.contains_tensor("scale");
            if !has_fp8_scale {
                let weight_probe = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
                if matches!(
                    weight_probe.dtype(),
                    DType::BF16 | DType::F16 | DType::F32 | DType::F64
                ) {
                    let ws = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
                    let ws = if ws.dtype() != dtype {
                        ws.to_dtype(dtype)?
                    } else {
                        ws
                    };
                    let bs = vb.get((out_dim,), "bias")?;
                    let bs = if bs.dtype() != dtype {
                        bs.to_dtype(dtype)?
                    } else {
                        bs
                    };
                    let ln = Linear::new(ws, Some(bs));
                    return Ok(LinearX::Linear(ln));
                }
            }
            let ln = load_ln_fp8_with_hints(in_dim, out_dim, vb, shard, cfg, true)?;
            return Ok(LinearX::LnFp8(ln));
        }

        if cfg.quant_method == "mxfp4" {
            if !has_fp4_scale_tensors(&vb, false) {
                let ws = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
                let ws = if ws.dtype() != dtype {
                    ws.to_dtype(dtype)?
                } else {
                    ws
                };
                let bs = vb.get((out_dim,), "bias")?;
                let bs = if bs.dtype() != dtype {
                    bs.to_dtype(dtype)?
                } else {
                    bs
                };
                return Ok(LinearX::Linear(Linear::new(ws, Some(bs))));
            }
            let ln = LnMxfp4::load(in_dim, out_dim, vb.clone(), shard, true)?;
            return Ok(LinearX::LnMxfp4(ln));
        }

        if cfg.quant_method == "nvfp4" {
            let is_mlx = cfg.is_mlx_nvfp4;
            if !has_fp4_scale_tensors(&vb, is_mlx) {
                let ws = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
                let ws = if ws.dtype() != dtype {
                    ws.to_dtype(dtype)?
                } else {
                    ws
                };
                let bs = vb.get((out_dim,), "bias")?;
                let bs = if bs.dtype() != dtype {
                    bs.to_dtype(dtype)?
                } else {
                    bs
                };
                return Ok(LinearX::Linear(Linear::new(ws, Some(bs))));
            }
            if !is_mlx && !has_nvfp4_specific_tensors(&vb, false) && has_fp8_tensors(&vb) {
                if let Ok(ln) =
                    load_ln_fp8_with_hints(in_dim, out_dim, vb.clone(), shard, cfg, true)
                {
                    return Ok(LinearX::LnFp8(ln));
                }
            }
            let ln = if is_mlx {
                LnNvfp4::load_mlx(in_dim, out_dim, vb.clone(), shard, true)?
            } else {
                LnNvfp4::load(in_dim, out_dim, vb.clone(), shard, true)?
            };
            return Ok(LinearX::LnNvfp4(ln));
        }

        // Compressed-tensors may leave some modules dense. Do not route
        // those modules into a packed WNA16 loader.
        if cfg.is_compressed_tensors && !vb.contains_tensor("weight_packed") {
            let ws = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
            let ws = if ws.dtype() != dtype {
                ws.to_dtype(dtype)?
            } else {
                ws
            };
            let bs = vb.get((out_dim,), "bias")?;
            let bs = if bs.dtype() != dtype {
                bs.to_dtype(dtype)?
            } else {
                bs
            };
            return Ok(LinearX::Linear(Linear::new(ws, Some(bs))));
        }

        if matches!(cfg.quant_method.as_str(), "gptq" | "awq" | "marlin") {
            let ln = qlinear(in_dim, out_dim, vb, shard, &quant_config_local, true, dtype)?;
            return Ok(LinearX::QLinear(QLinear::from_linear_x(
                ln,
                cfg.quant_method.clone(),
                &quant_config_local,
            )));
        }
    }

    if let Some(quantized_type) = &quant_local {
        let ln = qlinear(in_dim, out_dim, vb, shard, &quant_config_local, true, dtype)?;
        Ok(LinearX::QLinear(QLinear::from_linear_x(
            ln,
            quantized_type.clone(),
            &quant_config_local,
        )))
    } else {
        let ws = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;
        let ws = if ws.dtype() != dtype {
            ws.to_dtype(dtype)?
        } else {
            ws
        };
        let bs = vb.get((out_dim,), "bias")?;
        let bs = if bs.dtype() != dtype {
            bs.to_dtype(dtype)?
        } else {
            bs
        };
        let ln = Linear::new(ws, Some(bs));
        Ok(LinearX::Linear(ln))
    }
}

pub fn linear_no_bias_x(
    in_dim: usize,
    out_dim: usize,
    vb: VarBuilder,
    shards: Shard,
    quant: &Option<String>,
    quant_config: &Option<QuantConfig>,
    dtype: DType,
    merged_chunks: Option<(usize, usize)>, //(chunk_idx, num_of_chunks)
) -> Result<LinearX> {
    let bypass_quant = should_bypass_quant_for_module(&vb, quant_config);
    let quant_config_local = if bypass_quant {
        None
    } else {
        quant_config.clone()
    };
    let quant_local = if bypass_quant { None } else { quant.clone() };

    if let Some(cfg) = &quant_config_local {
        if cfg.quant_method == "fp8" {
            let has_fp8_scale = vb.contains_tensor("weight_scale")
                || vb.contains_tensor("weight_scale_inv")
                || vb.contains_tensor("scale");
            if !has_fp8_scale {
                let weight_probe = if let Some((chunk_idx, chunks)) = merged_chunks {
                    vb.get_with_hints(
                        (out_dim, in_dim),
                        "weight",
                        shard(
                            shards.dim,
                            chunk_idx * shards.world_size + shards.rank,
                            chunks * shards.world_size,
                        ),
                    )?
                } else {
                    vb.get_with_hints((out_dim, in_dim), "weight", shards)?
                };
                if matches!(
                    weight_probe.dtype(),
                    DType::BF16 | DType::F16 | DType::F32 | DType::F64
                ) {
                    let ws = if let Some((chunk_idx, chunks)) = merged_chunks {
                        vb.get_with_hints(
                            (out_dim, in_dim),
                            "weight",
                            shard(
                                shards.dim,
                                chunk_idx * shards.world_size + shards.rank,
                                chunks * shards.world_size,
                            ),
                        )?
                    } else {
                        vb.get_with_hints((out_dim, in_dim), "weight", shards)?
                    };
                    let ws = if ws.dtype() != dtype {
                        ws.to_dtype(dtype)?
                    } else {
                        ws
                    };
                    return Ok(LinearX::Linear(Linear::new(ws, None)));
                }
            }
            let ln = load_ln_fp8_with_hints(in_dim, out_dim, vb, shards, cfg, false)?;
            return Ok(LinearX::LnFp8(ln));
        }

        if cfg.quant_method == "mxfp4" {
            if !has_fp4_scale_tensors(&vb, false) {
                let ws = if let Some((chunk_idx, chunks)) = merged_chunks {
                    vb.get_with_hints(
                        (out_dim, in_dim),
                        "weight",
                        shard(
                            shards.dim,
                            chunk_idx * shards.world_size + shards.rank,
                            chunks * shards.world_size,
                        ),
                    )?
                } else {
                    vb.get_with_hints((out_dim, in_dim), "weight", shards)?
                };
                let ws = if ws.dtype() != dtype {
                    ws.to_dtype(dtype)?
                } else {
                    ws
                };
                return Ok(LinearX::Linear(Linear::new(ws, None)));
            }
            let ln = LnMxfp4::load(in_dim, out_dim, vb.clone(), shards, false)?;
            return Ok(LinearX::LnMxfp4(ln));
        }

        if cfg.quant_method == "nvfp4" {
            let is_mlx = cfg.is_mlx_nvfp4;
            if !has_fp4_scale_tensors(&vb, is_mlx) {
                let ws = if let Some((chunk_idx, chunks)) = merged_chunks {
                    vb.get_with_hints(
                        (out_dim, in_dim),
                        "weight",
                        shard(
                            shards.dim,
                            chunk_idx * shards.world_size + shards.rank,
                            chunks * shards.world_size,
                        ),
                    )?
                } else {
                    vb.get_with_hints((out_dim, in_dim), "weight", shards)?
                };
                let ws = if ws.dtype() != dtype {
                    ws.to_dtype(dtype)?
                } else {
                    ws
                };
                return Ok(LinearX::Linear(Linear::new(ws, None)));
            }
            if !is_mlx && !has_nvfp4_specific_tensors(&vb, false) && has_fp8_tensors(&vb) {
                if let Ok(ln) =
                    load_ln_fp8_with_hints(in_dim, out_dim, vb.clone(), shards, cfg, false)
                {
                    return Ok(LinearX::LnFp8(ln));
                }
            }
            let ln = if is_mlx {
                LnNvfp4::load_mlx(in_dim, out_dim, vb.clone(), shards, false)?
            } else {
                LnNvfp4::load(in_dim, out_dim, vb.clone(), shards, false)?
            };
            return Ok(LinearX::LnNvfp4(ln));
        }

        if cfg.is_compressed_tensors && !vb.contains_tensor("weight_packed") {
            let ws = vb.get_with_hints((out_dim, in_dim), "weight", shards)?;
            let ws = if ws.dtype() != dtype {
                ws.to_dtype(dtype)?
            } else {
                ws
            };
            return Ok(LinearX::Linear(Linear::new(ws, None)));
        }

        if matches!(cfg.quant_method.as_str(), "gptq" | "awq" | "marlin") {
            let ln = qlinear(
                in_dim,
                out_dim,
                vb,
                shard(
                    if shards.world_size < 2 || shards.dim == 1 {
                        0
                    } else {
                        1
                    },
                    shards.rank,
                    shards.world_size,
                ),
                &quant_config_local,
                false,
                dtype,
            )?;
            return Ok(LinearX::QLinear(QLinear::from_linear_x(
                ln,
                cfg.quant_method.clone(),
                &quant_config_local,
            )));
        }
    }

    if quant_local.is_some()
        && matches!(
            quant_local.as_ref().unwrap().as_str(),
            "gptq" | "awq" | "marlin"
        )
    {
        let quantized_type = quant_local.as_ref().unwrap().clone();
        //quantized weight in k x n (shift dim in original shards)
        let ln = qlinear(
            in_dim,
            out_dim,
            vb,
            shard(
                if shards.world_size < 2 || shards.dim == 1 {
                    0
                } else {
                    1
                },
                shards.rank,
                shards.world_size,
            ),
            &quant_config_local,
            false,
            dtype,
        )
        .unwrap();
        Ok(LinearX::QLinear(QLinear::from_linear_x(
            ln,
            quantized_type.clone(),
            &quant_config_local,
        )))
    } else {
        //weight in n x k (use original shards)
        let ws = if merged_chunks.is_some() {
            let (chunk_idx, chunks) = merged_chunks.unwrap();
            vb.get_with_hints(
                (out_dim, in_dim),
                "weight",
                shard(
                    shards.dim,
                    chunk_idx * shards.world_size + shards.rank,
                    chunks * shards.world_size,
                ),
            )?
        } else {
            vb.get_with_hints((out_dim, in_dim), "weight", shards)?
        };
        let ws = if ws.dtype() != dtype {
            ws.to_dtype(dtype)?
        } else {
            ws
        };

        let ln = Linear::new(ws, None);
        if quant_local.is_some() {
            let quantized_type = quant_local.as_ref().unwrap().clone();
            Ok(LinearX::QLinear(QLinear::from_linear_x(
                ln,
                quantized_type,
                &quant_config_local,
            )))
        } else {
            Ok(LinearX::Linear(ln))
        }
    }
}

pub fn linear_b_x(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: VarBuilder,
    shard: Shard,
    quant: &Option<String>,
    quant_config: &Option<QuantConfig>,
    dtype: DType,
    merged_chunks: Option<(usize, usize)>,
) -> Result<LinearX> {
    if bias {
        linear_x(in_dim, out_dim, vb, shard, quant, quant_config, dtype)
    } else {
        linear_no_bias_x(
            in_dim,
            out_dim,
            vb,
            shard,
            quant,
            quant_config,
            dtype,
            merged_chunks,
        )
    }
}

#[derive(Debug, Clone)]
pub struct LnMxfp4 {
    pub blocks: Tensor,
    pub scales: Tensor,
    pub bias: Option<Tensor>,
}

impl LnMxfp4 {
    pub fn load(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilder,
        shard: Shard,
        load_bias: bool,
    ) -> Result<Self> {
        let blocks = if vb.contains_tensor("weight_packed") {
            vb.get_with_hints_dtype((out_dim, in_dim / 2), "weight_packed", shard, DType::U8)?
        } else if vb.contains_tensor("weight") {
            vb.get_with_hints_dtype((out_dim, in_dim / 2), "weight", shard, DType::U8)?
        } else {
            vb.get_with_hints_dtype((out_dim, in_dim / 2), "blocks", shard, DType::U8)?
        };
        let scales = if vb.contains_tensor("weight_scale") {
            vb.get_with_hints_dtype((out_dim, in_dim / 32), "weight_scale", shard, DType::U8)?
        } else {
            vb.get_with_hints_dtype((out_dim, in_dim / 32), "scales", shard, DType::U8)?
        };
        let bias = if load_bias && vb.contains_tensor("bias") {
            Some(vb.get((out_dim,), "bias")?)
        } else {
            None
        };
        Ok(Self {
            blocks,
            scales,
            bias,
        })
    }
}

impl Module for LnMxfp4 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let input_dtype = x.dtype();
        let x = if input_dtype == DType::F32 {
            std::borrow::Cow::Owned(x.to_dtype(DType::BF16)?)
        } else {
            std::borrow::Cow::Borrowed(x)
        };

        let orig_dims = x.dims().to_vec();
        let x_2d = if orig_dims.len() > 2 {
            let features = orig_dims[orig_dims.len() - 1];
            let batch_size: usize = orig_dims[..orig_dims.len() - 1].iter().product();
            x.reshape((batch_size, features))?
        } else {
            x.into_owned()
        };

        let result = attention_rs::mxfp4_linear::mxfp4_matmul(
            &x_2d,
            &self.blocks,
            &self.scales,
            self.bias.as_ref(),
            linear_is_prefill(),
        )?;

        let result = if orig_dims.len() > 2 {
            let mut new_dims = orig_dims[..orig_dims.len() - 1].to_vec();
            new_dims.push(result.dim(1)?);
            result.reshape(new_dims)?
        } else {
            result
        };

        if input_dtype == DType::F32 {
            result.to_dtype(DType::F32)
        } else {
            Ok(result)
        }
    }
}

#[derive(Debug, Clone)]
pub struct LnNvfp4 {
    pub blocks: Tensor,
    pub scales: Tensor,
    pub global_scale: f32,
    pub input_scale: f32,
    pub bias: Option<Tensor>,
    pub weight_scale_swizzled: Option<Tensor>,
}

impl LnNvfp4 {
    fn load_scale_tensor(
        vb: &VarBuilder,
        out_dim: usize,
        scale_dim: usize,
        name: &str,
        shard: Shard,
    ) -> Result<Tensor> {
        vb.get_with_hints_dtype((out_dim, scale_dim), name, shard, DType::F8E4M3)
            .or_else(|_| vb.get_with_hints_dtype((out_dim, scale_dim), name, shard, DType::U8))
    }

    pub fn load(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilder,
        shard: Shard,
        load_bias: bool,
    ) -> Result<Self> {
        Self::load_inner(in_dim, out_dim, vb, shard, load_bias, false)
    }

    pub fn load_mlx(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilder,
        shard: Shard,
        load_bias: bool,
    ) -> Result<Self> {
        Self::load_inner(in_dim, out_dim, vb, shard, load_bias, true)
    }

    fn load_inner(
        in_dim: usize,
        out_dim: usize,
        vb: VarBuilder,
        shard: Shard,
        load_bias: bool,
        is_mlx: bool,
    ) -> Result<Self> {
        let blocks = if is_mlx {
            let weight =
                vb.get_with_hints_dtype((out_dim, in_dim / 8), "weight", shard, DType::U32)?;
            attention_rs::nvfp4_linear::mlx_repack_u32_to_u8(&weight)?
        } else if vb.contains_tensor("weight_packed") {
            vb.get_with_hints_dtype((out_dim, in_dim / 2), "weight_packed", shard, DType::U8)?
        } else if vb.contains_tensor("weight") {
            vb.get_with_hints_dtype((out_dim, in_dim / 2), "weight", shard, DType::U8)?
        } else {
            vb.get_with_hints_dtype((out_dim, in_dim / 2), "blocks", shard, DType::U8)?
        };

        let scale_dim = in_dim / 16;
        let scales = if vb.contains_tensor("weight_scale") {
            Self::load_scale_tensor(&vb, out_dim, scale_dim, "weight_scale", shard)?
        } else {
            Self::load_scale_tensor(&vb, out_dim, scale_dim, "scales", shard)?
        };

        let no_shard = Shard::default();
        let global_scale = if is_mlx {
            1.0
        } else if vb.contains_tensor("weight_global_scale") {
            let t = match vb.get_with_hints_dtype((1,), "weight_global_scale", no_shard, DType::F32)
            {
                Ok(t) => t,
                Err(_) => {
                    vb.get_with_hints_dtype((), "weight_global_scale", no_shard, DType::F32)?
                }
            };
            let raw = t.flatten_all()?.to_vec1::<f32>()?[0];
            if raw != 0.0 {
                1.0 / raw
            } else {
                1.0
            }
        } else if vb.contains_tensor("weight_scale_2") {
            let t = match vb.get_with_hints_dtype((1,), "weight_scale_2", no_shard, DType::F32) {
                Ok(t) => t,
                Err(_) => vb.get_with_hints_dtype((), "weight_scale_2", no_shard, DType::F32)?,
            };
            t.flatten_all()?.to_vec1::<f32>()?[0]
        } else {
            1.0f32
        };

        let input_scale = if is_mlx {
            1.0
        } else if vb.contains_tensor("input_scale") {
            let t = match vb.get_with_hints_dtype((1,), "input_scale", no_shard, DType::F32) {
                Ok(t) => t,
                Err(_) => vb.get_with_hints_dtype((), "input_scale", no_shard, DType::F32)?,
            };
            t.flatten_all()?.to_vec1::<f32>()?[0]
        } else if vb.contains_tensor("input_global_scale") {
            let t = match vb.get_with_hints_dtype((1,), "input_global_scale", no_shard, DType::F32)
            {
                Ok(t) => t,
                Err(_) => {
                    vb.get_with_hints_dtype((), "input_global_scale", no_shard, DType::F32)?
                }
            };
            let raw = t.flatten_all()?.to_vec1::<f32>()?[0];
            if raw != 0.0 {
                1.0 / raw
            } else {
                1.0
            }
        } else {
            1.0f32
        };

        let bias = if load_bias && vb.contains_tensor("bias") {
            Some(vb.get((out_dim,), "bias")?)
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        let weight_scale_swizzled = {
            let sm = attention_rs::cuda_utils::sm_version(vb.device().as_cuda_device()?)
                .unwrap_or(0) as usize;
            if sm >= 100 {
                Some(attention_rs::nvfp4_linear::swizzle_nvfp4_weight_scales(
                    &scales,
                )?)
            } else {
                None
            }
        };
        #[cfg(not(feature = "cuda"))]
        let weight_scale_swizzled: Option<Tensor> = None;

        Ok(Self {
            blocks,
            scales,
            global_scale,
            input_scale,
            bias,
            weight_scale_swizzled,
        })
    }
}

impl Module for LnNvfp4 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dims = x.dims().to_vec();
        let x_2d = if orig_dims.len() > 2 {
            let features = orig_dims[orig_dims.len() - 1];
            let batch_size: usize = orig_dims[..orig_dims.len() - 1].iter().product();
            x.reshape((batch_size, features))?
        } else {
            x.clone()
        };

        let result = attention_rs::nvfp4_linear::nvfp4_matmul(
            &x_2d,
            &self.blocks,
            &self.scales,
            self.global_scale,
            self.input_scale,
            self.bias.as_ref(),
            linear_is_prefill(),
            self.weight_scale_swizzled.as_ref(),
            None,
        )?;

        if orig_dims.len() > 2 {
            let mut new_dims = orig_dims[..orig_dims.len() - 1].to_vec();
            new_dims.push(result.dim(1)?);
            result.reshape(new_dims)
        } else {
            Ok(result)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::is_channel_scale_shape;
    use candle_nn::var_builder::Shard;

    #[test]
    fn channel_scale_probe_rejects_tp_block_scales() {
        let tp = Shard {
            dim: 0,
            rank: 0,
            world_size: 2,
        };

        assert!(is_channel_scale_shape(&[3072, 1], 6144, tp));
        assert!(is_channel_scale_shape(&[6144, 1], 6144, tp));
        assert!(!is_channel_scale_shape(&[24, 40], 6144, tp));
    }
}

pub mod attention;
pub mod deepstack;
pub mod deltanet;
pub mod ds_v4;
pub mod indexer;
pub mod mask;
#[cfg(feature = "metal-graph")]
pub(crate) mod metal_graph;
pub mod mla_attention;
pub mod mlp;
pub mod moe;
pub mod others;
pub mod qrmsnorm;
pub mod quantized_var_builder;
pub mod qwen4;
pub mod rotary_emb;

use candle_core::quantized::GgmlDType;

pub use crate::openai::distributed::VarBuilder as VarBuilderX;

pub fn isq_high_precision_quant(quant: &str) -> &'static str {
    match quant {
        "q8" | "q80" | "q8_0" => "q8_0",
        _ => "q6k",
    }
}

pub fn isq_high_precision_dtype(quant: Option<&str>) -> GgmlDType {
    match quant {
        Some("q8" | "q80" | "q8_0") => GgmlDType::Q8_0,
        _ => GgmlDType::Q6K,
    }
}

use candle_core::{Result, Tensor};
// Ordinary prefill samples one row per sequence. Verification needs every
// packed row, including the last one for the continuation after full acceptance.
pub(crate) fn logit_rows(xs: &Tensor, seqlens: &[u32], verify: bool) -> Result<Tensor> {
    if verify || seqlens.is_empty() {
        return Ok(xs.clone());
    }
    let indices: Vec<_> = seqlens.iter().map(|x| x - 1).collect();
    xs.index_select(
        &Tensor::from_vec(indices, (seqlens.len(),), xs.device())?,
        0,
    )
}

use crate::openai::distributed::{shard, Comm};
use crate::openai::models::layers::VarBuilderX;
use candle_core::{DType, Result, Tensor};
use std::rc::Rc;

/// Qwen4 Gated Residual (Hyper-Connection) read/write transform.
/// Reference: Qwen4ExpTextGatedResidual in HuggingFace modeling_qwen4_exp.py
pub struct Qwen4HyperConnection {
    hc_count: usize,
    hidden_size: usize,
    hc_norm_weight: Tensor,
    // Down projection followed by optional injection rows, as in GGUF.
    packed_down: Tensor,
    input_mix_weight_up: Tensor,
    rms_norm_eps: f64,
}

pub struct Qwen4HyperConnectionState {
    pub hyper_input: Tensor,
    pub injection_weights: Option<Tensor>,
}

impl Qwen4HyperConnection {
    pub fn new(
        vb: VarBuilderX,
        comm: Rc<Comm>,
        hc_count: usize,
        hidden_size: usize,
        hc_lowrank: usize,
        rms_norm_eps: f64,
        dtype: DType,
        use_combine: bool,
        prefix: &str,
    ) -> Result<Self> {
        let _ = comm;
        let hc_hidden = hc_count * hidden_size;
        // HC weights are replicated on every TP rank. The HF tp_plan shards
        // input_mix_weight_down row-wise (split input), which would require an
        // all-reduce of the low-rank mix output; these matrices are tiny
        // (e.g. 320x10240), so replication is cheap and exact.
        let rep = shard(0, 0, 1);
        let hc_norm_weight = vb.get_with_hints_dtype(
            (hc_hidden,),
            &format!("{prefix}.hc_norm.weight"),
            rep,
            dtype,
        )?;
        let down = vb.get_with_hints_dtype(
            (hc_lowrank, hc_hidden),
            &format!("{prefix}.input_mix_weight_down.weight"),
            rep,
            dtype,
        )?;
        let input_mix_weight_up = vb.get_with_hints_dtype(
            (hc_hidden, hc_lowrank),
            &format!("{prefix}.input_mix_weight_up.weight"),
            rep,
            dtype,
        )?;
        let packed_down = if use_combine {
            let inject = vb.get_with_hints_dtype(
                (hc_count, hc_hidden),
                &format!("{prefix}.block_inject_weight.weight"),
                rep,
                dtype,
            )?;
            Tensor::cat(&[&down, &inject], 0)?
        } else {
            down
        };
        Ok(Self::from_parts(
            hc_count,
            hidden_size,
            hc_norm_weight,
            packed_down,
            input_mix_weight_up,
            rms_norm_eps,
        ))
    }

    pub(in crate::openai::models) fn from_parts(
        hc_count: usize,
        hidden_size: usize,
        hc_norm_weight: Tensor,
        packed_down: Tensor,
        input_mix_weight_up: Tensor,
        rms_norm_eps: f64,
    ) -> Self {
        Self {
            hc_count,
            hidden_size,
            hc_norm_weight,
            packed_down,
            input_mix_weight_up,
            rms_norm_eps,
        }
    }

    /// Read: collapse hc branches to block input.
    pub fn read(&self, hyper_input: &Tensor) -> Result<(Tensor, Qwen4HyperConnectionState)> {
        #[cfg(feature = "cuda")]
        if hyper_input.device().is_cuda() && matches!(hyper_input.dtype(), DType::F16 | DType::BF16)
        {
            let (mixed, injection_weights) = attention_rs::qwen4::hc_read_grouped(
                &hyper_input.contiguous()?,
                &self.hc_norm_weight,
                &self.packed_down,
                &self.input_mix_weight_up,
                self.hc_count,
                self.rms_norm_eps as f32,
            )?;
            return Ok((
                mixed,
                Qwen4HyperConnectionState {
                    hyper_input: hyper_input.clone(),
                    injection_weights,
                },
            ));
        }
        self.read_candle(hyper_input)
    }

    fn read_candle(&self, hyper_input: &Tensor) -> Result<(Tensor, Qwen4HyperConnectionState)> {
        let (seq_len, _hc_hidden) = hyper_input.dims2()?;
        let hc = self.hc_count;
        let hidden = self.hidden_size;
        let in_dtype = hyper_input.dtype();
        // Reference computes the grouped RMSNorm in float32 with (1 + w) scale.
        let x = hyper_input
            .to_dtype(DType::F32)?
            .reshape((seq_len, hc, hidden))?;
        let variance = x.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let normed = x.broadcast_div(&(variance + self.rms_norm_eps)?.sqrt()?)?;
        let weight = (self.hc_norm_weight.to_dtype(DType::F32)? + 1.0)?.reshape((1, hc, hidden))?;
        let normed = normed
            .broadcast_mul(&weight)?
            .to_dtype(in_dtype)?
            .reshape((seq_len, hc, hidden))?;
        let flat = normed.flatten_from(1)?;
        let rank = self.input_mix_weight_up.dim(1)?;
        let down = self.packed_down.narrow(0, 0, rank)?;
        let mix_down = flat.matmul(&down.t()?)?;
        let mix_down = candle_nn::ops::silu(&(mix_down / (hc as f64))?)?;
        let mix_up = candle_nn::ops::sigmoid(&mix_down.matmul(&self.input_mix_weight_up.t()?)?)?;
        let mix_up = mix_up.reshape((seq_len, hc, hidden))?;
        let mixed = (mix_up * &normed)?.mean_keepdim(1)?.squeeze(1)?;
        // Reference: injection = 2 * sigmoid(W_inject @ normed / hc)
        let injection_weights = if self.packed_down.dim(0)? > rank {
            let w = self.packed_down.narrow(0, rank, hc)?;
            let inj = candle_nn::ops::sigmoid(&(flat.matmul(&w.t()?)? / (hc as f64))?)?;
            Some((inj * 2.0)?)
        } else {
            None
        };
        Ok((
            mixed,
            Qwen4HyperConnectionState {
                hyper_input: hyper_input.clone(),
                injection_weights,
            },
        ))
    }

    /// Write: inject block output back into hc branches.
    pub fn write(&self, block_out: &Tensor, state: &Qwen4HyperConnectionState) -> Result<Tensor> {
        let inject = state
            .injection_weights
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("hc write requires injection weights".into()))?;
        #[cfg(any(feature = "cuda", feature = "metal"))]
        {
            if block_out.device().is_cuda()
                || (block_out.device().is_metal()
                    && matches!(block_out.dtype(), DType::F16 | DType::BF16))
            {
                return attention_rs::qwen4::hc_write(
                    &state.hyper_input,
                    block_out,
                    inject,
                    self.hc_count,
                    self.hidden_size,
                );
            }
        }
        let seq_len = block_out.dim(0)?;
        let hc = self.hc_count;
        let hidden = self.hidden_size;
        let inject = inject.reshape((seq_len, hc, 1))?;
        let block = block_out.reshape((seq_len, 1, hidden))?;
        let injection = block.broadcast_mul(&inject)?.flatten_from(1)?;
        state.hyper_input.clone() + injection
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn check_packed_read(device: &Device, dtype: DType, tolerance: f32) -> Result<()> {
        // Two unit-RMS branches. The down logit is 1 and the optional
        // injection logits are 1 and -1 after scaling by the branch count.
        let x = Tensor::new(&[[1f32, 1., -1., -1.]], device)?.to_dtype(dtype)?;
        let packed = Tensor::new(
            &[[2f32, 0., 0., 0.], [2., 0., 0., 0.], [0., 0., 0., 2.]],
            device,
        )?
        .to_dtype(dtype)?;
        let up = Tensor::new(&[[1f32], [1.], [0.], [0.]], device)?.to_dtype(dtype)?;
        let sigmoid = |x: f32| 1. / (1. + (-x).exp());
        let expected = (sigmoid(sigmoid(1.)) - 0.5) / 2.;
        for rows in [1, 3] {
            let layer = Qwen4HyperConnection::from_parts(
                2,
                2,
                Tensor::zeros(4, dtype, device)?,
                packed.narrow(0, 0, rows)?,
                up.clone(),
                1e-6,
            );
            let (mixed, state) = layer.read(&x)?;
            assert_eq!(mixed.dims(), &[1, 2]);
            for value in mixed
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
            {
                assert!((value - expected).abs() < tolerance);
            }
            assert_eq!(state.injection_weights.is_some(), rows == 3);
            if let Some(inject) = state.injection_weights {
                let gates = inject.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                assert!((gates[0][0] - 2. * sigmoid(1.)).abs() < tolerance);
                assert!((gates[0][1] - 2. * sigmoid(-1.)).abs() < tolerance);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_read_with_and_without_injection() -> Result<()> {
        check_packed_read(&Device::Cpu, DType::F32, 1e-5)
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA GPU with BF16 support"]
    fn grouped_cuda_read_with_and_without_injection() -> Result<()> {
        let device = Device::new_cuda(0)?;
        check_packed_read(&device, DType::BF16, 0.005)?;
        check_packed_read(&device, DType::F16, 0.001)
    }
}

use candle_core::{DType, Device, Result, Tensor};

fn compressor_scratch_pair(device: &Device, head_dim: usize) -> Result<(Tensor, Tensor)> {
    Ok((
        Tensor::zeros((1, head_dim), DType::F32, device)?
            .transpose(0, 1)?
            .contiguous()?,
        Tensor::zeros((1, head_dim), DType::BF16, device)?
            .transpose(0, 1)?
            .contiguous()?,
    ))
}

/// Fixed-shape decode intermediates allocated once before CUDA graph capture.
/// All kernels write in-place into these buffers (no cudaMalloc during capture).
pub struct LayerDecodeBuffers {
    pub attn_out: Tensor,
    topk: Tensor,
    window: usize,
    pub indexer_scores: Option<Tensor>,
    pub compressor_weighted: Option<Tensor>,
    pub compressor_out: Option<Tensor>,
    pub indexer_compressor_weighted: Option<Tensor>,
    pub indexer_compressor_out: Option<Tensor>,
}

impl LayerDecodeBuffers {
    pub fn new(
        device: &Device,
        num_heads: usize,
        head_dim: usize,
        sliding_window: usize,
        compress_topk: usize,
        max_compressed_len: usize,
        compressor_head_dim: Option<usize>,
        indexer_head_dim: Option<usize>,
    ) -> Result<Self> {
        let total_topk = (sliding_window + compress_topk).max(1);
        let attn_out = Tensor::zeros((1, num_heads, head_dim), DType::BF16, device)?;
        let topk = Tensor::zeros((1, total_topk), DType::U32, device)?;
        let indexer_scores = indexer_head_dim
            .map(|_| Tensor::zeros(max_compressed_len.max(1), DType::F32, device))
            .transpose()?;
        let (compressor_weighted, compressor_out) = if let Some(hd) = compressor_head_dim {
            let (w, o) = compressor_scratch_pair(device, hd)?;
            (Some(w), Some(o))
        } else {
            (None, None)
        };
        let (indexer_compressor_weighted, indexer_compressor_out) =
            if let Some(hd) = indexer_head_dim {
                let (w, o) = compressor_scratch_pair(device, hd)?;
                (Some(w), Some(o))
            } else {
                (None, None)
            };
        Ok(Self {
            attn_out,
            topk,
            window: sliding_window,
            indexer_scores,
            compressor_weighted,
            compressor_out,
            indexer_compressor_weighted,
            indexer_compressor_out,
        })
    }

    /// Window and compressed-index kernels write disjoint views of the same row.
    /// Only expose the prefix written for this token. Unused slots may contain
    /// valid indices from an earlier request, including KV row zero.
    pub fn attention_indices(&self, compressed_len: usize) -> Result<Tensor> {
        let width = self.topk.dim(1)?.min(self.window + compressed_len);
        self.topk.narrow(1, 0, width)
    }
}

#[cfg(test)]
#[test]
fn attention_indices_exclude_unwritten_or_stale_slots() -> Result<()> {
    let buffers = LayerDecodeBuffers::new(&Device::Cpu, 2, 8, 4, 6, 16, None, None)?;
    for (live, expected) in [(0, 4), (2, 6), (12, 10), (1, 5)] {
        assert_eq!(buffers.attention_indices(live)?.dims(), [1, expected]);
    }
    let window = LayerDecodeBuffers::new(&Device::Cpu, 2, 8, 4, 0, 0, None, None)?;
    assert_eq!(window.attention_indices(0)?.dims(), [1, 4]);
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn decode_index_writes_share_one_row_across_requests() -> Result<()> {
    use attention_rs::deepseek_v4::{
        indexer_topk_decode_into, window_topk_indices_decode_from_pos_into,
    };
    let dev = Device::new_cuda(0)?;
    let buffers = LayerDecodeBuffers::new(&dev, 2, 8, 4, 6, 16, None, None)?;
    // Fill the whole row first, then simulate a shorter request reusing it.
    for n in [6, 2] {
        let row = buffers.attention_indices(n)?;
        let pos = Tensor::new(&[n as i64 * 4 - 1], &dev)?;
        window_topk_indices_decode_from_pos_into(&pos, 4, &row.narrow(1, 0, 4)?)?;
        let scores = Tensor::arange(0u32, n as u32, &dev)?.to_dtype(DType::F32)?;
        indexer_topk_decode_into(&scores, n, n, 4, &row.narrow(1, 4, n)?)?;
        let expected: Vec<_> = (0..4u32).chain((4..4 + n as u32).rev()).collect();
        assert_eq!(row.flatten_all()?.to_vec1::<u32>()?, expected);
    }
    Ok(())
}

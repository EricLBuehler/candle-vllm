use crate::openai::sampling_params::Logprobs;
use candle_core::{Device, Result, Tensor, WithDType};
use either::Either;
use hf_hub::api::sync::ApiBuilder;
use std::collections::HashMap;
use std::{env, fs};
/// The LLMEngine is effectively a wrapper around a ModulePipeline. It contains a Scheduler and a CacheEngine
/// which are used to scheduler and manage the cache during generation requests, respectively.
pub mod llm_engine;
mod muse_chat;
pub mod pipeline;
type TokenOrFinishReason = Either<Logprobs, String>;
use crate::openai::pipelines::pipeline::DefaultPipeline;

fn _make_tensor_with_pad<D: WithDType>(
    x: Vec<Vec<D>>,
    max_len: usize,
    pad: D,
    device: &Device,
) -> Result<Tensor> {
    let mut padded_x = Vec::new();
    for mut x_i in x {
        if x_i.len() < max_len {
            x_i.extend([pad].repeat(max_len - x_i.len()));
        }
        padded_x.push(x_i);
    }
    let flattened: Vec<_> = padded_x
        .iter()
        .flat_map(|slice| slice.iter())
        .map(|&xx| xx)
        .collect();
    Tensor::from_vec(flattened, (padded_x.len(), max_len), device)
}

#[cfg(all(feature = "cuda", feature = "graph"))]
#[macro_export]
macro_rules! graph_model_wrapper {
    ($model:expr, $device:expr, $( $variant:ident ),+ $(,)?) => {
        $crate::graph_model_wrapper!(@dispatch $model, $device, [HyV4Flash, MuseGlimmer, Qwen3VL, Gemma3VL, Mistral3VL], $( $variant ),+)
    };
    (@dispatch $model:expr, $device:expr, [$($vision:ident),+], $( $variant:ident ),+) => {
        match &$model {
            $(
                LLMModel::$vision(m) => {
                    let model_arc = Arc::clone(&m);
                    let closure = move |input_ids: &Tensor,
                                        positions: &Tensor,
                                        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
                                        input_metadata: &InputMetadata| {
                        let _prefill_guard =
                            crate::openai::models::linear::set_linear_is_prefill(
                                input_metadata.is_prefill,
                            );
                        model_arc.forward(input_ids, positions, kv_caches, input_metadata, None)
                    };
                    let boxed_closure: Box<ModelFn> = Box::new(closure);
                    CudaGraphWrapper::new(boxed_closure, $device.as_cuda_device()?.clone().into())
                },
            )+
            // Qwen4 PLE must use its graph-safe prepared input buffers during
            // capture and replay. The regular forward path performs host-side
            // lookups that invalidate CUDA stream capture.
            LLMModel::Qwen4(m) => {
                let model_arc = Arc::clone(&m);
                let closure = move |input_ids: &Tensor,
                                    positions: &Tensor,
                                    kv_caches: Option<&Vec<(Tensor, Tensor)>>,
                                    input_metadata: &InputMetadata| {
                    model_arc.forward_graph(
                        input_ids,
                        positions,
                        kv_caches,
                        input_metadata,
                        false,
                    )
                };
                let boxed_closure: Box<ModelFn> = Box::new(closure);
                CudaGraphWrapper::new(boxed_closure, $device.as_cuda_device()?.clone().into())
            },
            $(
                LLMModel::$variant(m) => {
                    let model_arc = Arc::clone(&m);
                    let closure = move |input_ids: &Tensor,
                                        positions: &Tensor,
                                        kv_caches: Option<&Vec<(Tensor, Tensor)>>,
                                        input_metadata: &InputMetadata| {
                        let _prefill_guard =
                            crate::openai::models::linear::set_linear_is_prefill(
                            input_metadata.is_prefill,
                        );
                        model_arc.forward(input_ids, positions, kv_caches, input_metadata)
                    };
                    let boxed_closure: Box<ModelFn> = Box::new(closure);
                    CudaGraphWrapper::new(boxed_closure, $device.as_cuda_device()?.clone().into())
                },
            )+
        }
    };
}

fn hub_builder(endpoint: Option<&str>) -> ApiBuilder {
    let mut builder = ApiBuilder::from_cache(hf_hub::Cache::from_env());
    if let Some(path) = env::var_os("HF_HUB_CACHE") {
        builder = builder.with_cache_dir(path.into());
    }
    if let Some(url) = endpoint
        .map(|s| s.trim().trim_end_matches('/'))
        .filter(|s| !s.is_empty())
    {
        // A mirror should not receive credentials cached for huggingface.co.
        if url != "https://huggingface.co" {
            builder = builder.with_token(None);
        }
        builder = builder.with_endpoint(url.to_owned());
    }
    builder
}

fn hub_api(
    progress: bool,
    token_var: Option<String>,
    token_path: Option<String>,
) -> Result<hf_hub::api::sync::Api> {
    let mut builder = hub_builder(env::var("HF_ENDPOINT").ok().as_deref()).with_progress(progress);
    let token = match (token_var, token_path) {
        (_, Some(path)) => Some(fs::read_to_string(path)?),
        (Some(var), None) => Some(env::var(var).map_err(candle_core::Error::wrap)?),
        (None, None) => None,
    };
    if let Some(token) = token {
        builder = builder.with_token(Some(token.trim().to_owned()));
    }
    builder.build().map_err(candle_core::Error::wrap)
}

#[cfg(test)]
mod hub_tests {
    #[test]
    fn hub_endpoint_applies_to_metadata_and_files() {
        for (setting, base) in [
            (
                Some(" https://example.org/mirror/ "),
                "https://example.org/mirror",
            ),
            (Some(""), "https://huggingface.co"),
            (None, "https://huggingface.co"),
        ] {
            let repo = super::hub_builder(setting)
                .build()
                .unwrap()
                .model("org/test".into());
            assert_eq!(
                repo.url("config.json"),
                format!("{base}/org/test/resolve/main/config.json")
            );
            assert_eq!(
                repo.info_request().url(),
                format!("{base}/api/models/org/test/revision/main")
            );
        }
    }
}

/// Per-request state for tokenizers' DecodeStream. Borrow the engine's
/// tokenizer for each step so streams need neither a vocabulary copy nor
/// a self-referential lifetime.
#[derive(Default)]
pub struct StreamDecoder {
    recipient: Option<muse_chat::RecipientDecoder>,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl StreamDecoder {
    fn step(
        &mut self,
        tokenizer: &tokenizers::Tokenizer,
        id: u32,
    ) -> candle_core::Result<Option<String>> {
        let text = tokenizers::tokenizer::step_decode_stream(
            tokenizer,
            id,
            false,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(candle_core::Error::wrap)?;
        Ok(match (&mut self.recipient, text) {
            (Some(recipient), Some(text)) => Some(recipient.push(&text)),
            (_, text) => text,
        })
    }
}

#[test]
fn interleaved_streams_match_tokenizer_decoders() {
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(
            ["one", "two", "three"]
                .into_iter()
                .enumerate()
                .map(|(i, word)| (word.to_string(), i as u32))
                .collect(),
        )
        .build()
        .unwrap();
    let tokenizer = tokenizers::Tokenizer::new(model);
    let mut streams = [StreamDecoder::default(), StreamDecoder::default()];
    let mut reference = [
        tokenizer.decode_stream(false),
        tokenizer.decode_stream(false),
    ];
    for (row, token) in [(0, 1), (1, 2), (0, 0), (0, 2), (1, 1)] {
        assert_eq!(
            streams[row].step(&tokenizer, token).unwrap(),
            reference[row].step(token).unwrap()
        );
    }
}

type StreamDecoderMap = HashMap<usize, StreamDecoder>;

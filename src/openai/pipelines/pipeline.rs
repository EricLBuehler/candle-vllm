use super::{hub_api, TokenOrFinishReason};
use crate::backend::gguf;
#[cfg(all(feature = "cuda", feature = "graph"))]
use crate::backend::graph::{CudaGraphFn, CudaGraphWrapper, GraphCapturer, ModelFn};
use crate::backend::progress::{progress_worker, ProgressLike, ProgressReporter};
use crate::openai::logits_processor::LogitsProcessor;
use crate::openai::models::layers::quantized_var_builder::VarBuilder as QVarBuilder;
use crate::openai::models::linear::set_linear_is_prefill;
use crate::openai::models::TokenID;
use crate::openai::multimodal::{get_image_config, ImageProcessConfig};
use crate::openai::requests::StopTokens;
use crate::openai::sampling_params::{GenerationConfig, Logprobs, TopLogprob};
use crate::openai::TokenizerConfig;
use crate::scheduler::sequence::{Sequence, SequenceGroup};
use crate::tools::stream_parser::{ToolConfig, ToolModelType};
#[cfg(all(feature = "cuda", feature = "graph", feature = "flashinfer"))]
use crate::FlashInferKvParams;
use crate::{
    openai::{
        conversation::default_conversation::{
            DefaultConversation, DefaultConversationSeparators, SeparatorStyle,
        },
        models::{
            deepseek::DeepSeek,
            deepseek4::DeepSeekV4ForCausalLM,
            dflash::{DFlashDrafter, DFlashModelConfig},
            gemma::Gemma,
            gemma3::Gemma3,
            gemma3_vl::Gemma3ForConditionalGeneration,
            gemma4::Gemma4,
            glm4::GLM4,
            glm4_moe_lite::GLM4MoeLiteForCausalLM,
            hy_v4_flash::HyV4FlashForConditionalGeneration,
            llama::Llama,
            llama4::LLama4ForConditionalGeneration,
            minimax::MiniMaxForCausalLM,
            mistral::Mistral,
            mistral3_vl::Mistral3ForConditionalGeneration,
            muse_glimmer::MuseGlimmerForConditionalGeneration,
            phi2::Phi2,
            phi4::Phi4ForCausalLM as Phi4,
            quantized_deepseek::GGUFDeepSeek,
            quantized_glm4::GGUFGLM4,
            quantized_llama::GGUFLLaMa,
            quantized_phi3::GGUFPhi3,
            quantized_qwen::GGUFQWen,
            quantized_qwen3_5::GGUFQWen3_5,
            quantized_qwen3_5_moe::GGUFQWen3_5MoE,
            quantized_qwen3_moe::GGUFQWenMoE,
            qwen::Qwen,
            qwen3_5::Qwen3_5,
            qwen3_5_moe::Qwen3_5MoE,
            qwen3_5_mtp::Qwen3_5MtpHead,
            qwen3_moe::Qwen3MoE,
            qwen3_vl::{Qwen3TextModel, Qwen3VLForConditionalGeneration},
            qwen4::Qwen4ForCausalLM,
            stable_lm::StableLM,
            yi::Yi,
            Config,
        },
        PipelineConfig,
    },
    InputMetadata,
};
use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Result, Tensor};
use either::Either;
use either::Either::{Left, Right};
use hf_hub::{Repo, RepoType};
use parking_lot::RwLock;
use rayon::prelude::*;
use regex::Regex;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
pub use std::rc::Rc;
use std::{path::PathBuf, sync::Arc};
use tokenizers::Tokenizer;
use tracing::{info, warn};

const EOS_TOKEN: &str = "</s>";
const SAMPLING_SEED: u64 = 299792458;
const MIN_GEN_TOKENS: usize = 128;
const MAX_GEN_TOKENS: usize = 16 * 1024;
pub enum LLMModel {
    Llama(Arc<Llama>),
    LLaMa4(Arc<LLama4ForConditionalGeneration>),
    Phi2(Arc<Phi2>),
    Phi4(Arc<Phi4>),
    Qwen(Arc<Qwen>),
    Qwen3MoE(Arc<Qwen3MoE>),
    Qwen3_5(Arc<Qwen3_5>),
    Qwen3_5MoE(Arc<Qwen3_5MoE>),
    HyV4Flash(Arc<HyV4FlashForConditionalGeneration>),
    MuseGlimmer(Arc<MuseGlimmerForConditionalGeneration>),
    DeepSeekV4(Arc<DeepSeekV4ForCausalLM>),
    Qwen4(Arc<Qwen4ForCausalLM>),
    Qwen3VL(Arc<Qwen3VLForConditionalGeneration>),
    Gemma(Arc<Gemma>),
    Gemma3(Arc<Gemma3>),
    Gemma3VL(Arc<Gemma3ForConditionalGeneration>),
    Gemma4(Arc<Gemma4>),
    MiniMax(Arc<MiniMaxForCausalLM>),
    Mistral(Arc<Mistral>),
    Mistral3VL(Arc<Mistral3ForConditionalGeneration>),
    Yi(Arc<Yi>),
    StableLM(Arc<StableLM>),
    GLM4(Arc<GLM4>),
    GLM4MoeLite(Arc<GLM4MoeLiteForCausalLM>),
    DeepSeek(Arc<DeepSeek>),
    GLM5(Arc<DeepSeek>),
    LlamaGGUF(Arc<GGUFLLaMa>),
    Phi3GGUF(Arc<GGUFPhi3>),
    QWenGGUF(Arc<GGUFQWen>),
    QWenGGUFMoE(Arc<GGUFQWenMoE>),
    QWen3_5GGUF(Arc<GGUFQWen3_5>),
    QWen3_5GGUFMoE(Arc<GGUFQWen3_5MoE>),
    GLM4GGUF(Arc<GGUFGLM4>),
    GLM5GGUF(Arc<GGUFDeepSeek>),
    DeepSeekGGUF(Arc<GGUFDeepSeek>),
}

fn tool_model_type_for(model: &LLMModel) -> ToolModelType {
    match model {
        LLMModel::LlamaGGUF(model)
            if model
                .get_config()
                .architectures
                .as_ref()
                .and_then(|a| a.first())
                .is_some_and(|a| a == "mistral3") =>
        {
            ToolModelType::Mistral
        }
        LLMModel::Llama(_) | LLMModel::LlamaGGUF(_) => ToolModelType::LLaMa,
        LLMModel::LLaMa4(_) => ToolModelType::LLaMa4,
        LLMModel::Qwen(_)
        | LLMModel::Qwen3_5(_)
        | LLMModel::Qwen4(_)
        | LLMModel::Qwen3VL(_)
        | LLMModel::QWenGGUF(_)
        | LLMModel::QWen3_5GGUF(_) => ToolModelType::Qwen3,
        LLMModel::Qwen3MoE(_)
        | LLMModel::Qwen3_5MoE(_)
        | LLMModel::QWenGGUFMoE(_)
        | LLMModel::QWen3_5GGUFMoE(_) => ToolModelType::Qwen3MoE,
        LLMModel::Gemma(_) => ToolModelType::Gemma,
        LLMModel::Gemma3(_) | LLMModel::Gemma3VL(_) => ToolModelType::Gemma3,
        LLMModel::Gemma4(_) => ToolModelType::Gemma4,
        LLMModel::HyV4Flash(_) => ToolModelType::HyV4Flash,
        LLMModel::MuseGlimmer(_) => ToolModelType::MuseGlimmer,
        LLMModel::MiniMax(_) => ToolModelType::MiniMax,
        LLMModel::Mistral(_) | LLMModel::Mistral3VL(_) => ToolModelType::Mistral,
        LLMModel::Yi(_) => ToolModelType::Yi,
        LLMModel::StableLM(_) => ToolModelType::StableLM,
        LLMModel::GLM4(_)
        | LLMModel::GLM4MoeLite(_)
        | LLMModel::GLM4GGUF(_)
        | LLMModel::GLM5(_)
        | LLMModel::GLM5GGUF(_) => ToolModelType::GLM4,
        LLMModel::DeepSeekV4(_) | LLMModel::DeepSeek(_) | LLMModel::DeepSeekGGUF(_) => {
            ToolModelType::DeepSeek
        }
        LLMModel::Phi2(_) | LLMModel::Phi3GGUF(_) => ToolModelType::Phi,
        LLMModel::Phi4(_) => ToolModelType::Phi4,
    }
}

// xInfer uses this Qwen fallback when a checkpoint only provides a custom
// Python tokenizer. Keep the serving template independent of the HF
// `tokenizer-compat` template, whose extended statements are unsupported by
// Minijinja and whose docs describe it as approximate compatibility only.
const QWEN4_FALLBACK_CHAT_TEMPLATE: &str = r#"
{%- for message in messages %}
{%- if message.content is string %}
{%- set content = message.content %}
{%- else %}
{%- set content = '' %}
{%- endif %}
{%- if message.role == "system" or message.role == "user" %}
{{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
{%- elif message.role == "assistant" %}
{%- set reasoning_content = '' %}
{%- if message.reasoning_content is string %}
{%- set reasoning_content = message.reasoning_content %}
{%- elif '</think>' in content %}
{%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
{%- set content = content.split('</think>')[-1].lstrip('\n') %}
{%- endif %}
{%- if reasoning_content %}
{{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') + '<|im_end|>\n' }}
{%- else %}
{{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
{%- endif %}
{%- elif message.role == "tool" %}
{{- '<|im_start|>user\n<tool_response>\n' + content + '\n</tool_response><|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- else %}
{{- '<think>\n' }}
{%- endif %}
{%- endif %}
"#;

/// top-p, multinomial, and argmax sampling are implemented. Beam search is not implemented.
pub struct DefaultPipeline {
    pub model: LLMModel,
    pub tokenizer: Tokenizer,
    pub logits_processor: LogitsProcessor,
    pub conversation: DefaultConversation,
    pub name: String,
    pub dtype: DType,
    pub device: Device,
    pub stop_token_ids: Vec<u32>,
    pub rank: usize,
    pub stream_decoders: RwLock<super::StreamDecoderMap>,
    pub tool_call_start_token_ids: Vec<u32>,
    pub tool_call_end_token_ids: Vec<u32>,
    pub json_end_token_id: Option<u32>,
    pub tool_call_regex: Regex,
    pub tool_config: ToolConfig,
    pub tool_model_type: ToolModelType,
    pub tool_parser_model_id: String,
    pub enforce_parser: Option<String>,
    pub image_config: Option<ImageProcessConfig>,
    pub mtp_head: Option<Arc<Qwen3_5MtpHead>>,
    pub mtp_num_speculative: usize,
    pub dflash_drafter: Option<Arc<DFlashDrafter>>,
    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub capturer: GraphCapturer<CudaGraphWrapper<CudaGraphFn>>,
}

pub struct DefaultLoader {
    model_id: Option<String>,
    weight_path: Option<String>,
    weight_file: Option<String>,
    enforce_parser: Option<String>,
    yarn_scaling_factor: Option<f64>,
    mtp_num_speculative: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct DefaultModelPaths {
    pub tokenizer_filename: PathBuf,
    pub tokenizer_config_filename: PathBuf,
    pub config_filename: PathBuf,
    pub generation_config_filename: PathBuf,
    pub filenames: Vec<PathBuf>,
    pub auxiliary_filenames: Vec<PathBuf>,
}

impl DefaultModelPaths {
    fn get_config_filename(&self) -> PathBuf {
        self.config_filename.clone()
    }
    fn get_tokenizer_filename(&self) -> PathBuf {
        self.tokenizer_filename.clone()
    }
    fn get_tokenizer_config_filename(&self) -> PathBuf {
        self.tokenizer_config_filename.clone()
    }
    fn get_weight_filenames(&self) -> Vec<PathBuf> {
        self.filenames.clone()
    }
    fn get_generation_config_filename(&self) -> PathBuf {
        self.generation_config_filename.clone()
    }
    fn get_auxiliary_filenames(&self) -> &[PathBuf] {
        &self.auxiliary_filenames
    }
}

impl DefaultLoader {
    pub fn new(
        model_id: Option<String>,
        weight_path: Option<String>,
        weight_file: Option<String>,
        enforce_parser: Option<String>,
        yarn_scaling_factor: Option<f64>,
    ) -> Self {
        Self {
            model_id,
            weight_path,
            weight_file,
            enforce_parser,
            yarn_scaling_factor,
            mtp_num_speculative: None,
        }
    }

    pub fn with_mtp(mut self, mtp_num_speculative: Option<usize>) -> Self {
        self.mtp_num_speculative = mtp_num_speculative;
        self
    }

    pub fn prepare_draft_model_weights(
        draft_model: &str,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<(DefaultModelPaths, bool)> {
        let draft_path = Path::new(draft_model);
        let loader = if draft_path.exists() {
            if draft_path.is_dir() {
                Self::new(None, Some(draft_model.to_string()), None, None, None)
            } else {
                Self::new(None, None, Some(draft_model.to_string()), None, None)
            }
        } else {
            Self::new(Some(draft_model.to_string()), None, None, None, None)
        };
        if loader.model_id.is_some() {
            return Ok((
                loader.download_safetensors(None, hf_token, hf_token_path, true)?,
                false,
            ));
        }
        loader.prepare_model_weights(hf_token, hf_token_path)
    }

    fn public_model_name(&self) -> Option<String> {
        if let Some(model_id) = &self.model_id {
            if !model_id.trim().is_empty() {
                return Some(model_id.clone());
            }
        }

        if let Some(weight_path) = &self.weight_path {
            let trimmed = weight_path.trim_end_matches(['/', '\\']);
            let path = Path::new(trimmed);
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if !name.is_empty() {
                    return Some(name.to_string());
                }
            }
            if let Some(component) = path.components().last() {
                let name = component.as_os_str().to_string_lossy().to_string();
                if !name.is_empty() {
                    return Some(name);
                }
            }
        }

        if let Some(weight_file) = &self.weight_file {
            let path = Path::new(weight_file);
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if !name.is_empty() {
                    return Some(name.to_string());
                }
            }
        }

        None
    }

    fn is_mmproj_filename(name: &str) -> bool {
        let lower = name.to_ascii_lowercase();
        lower.ends_with(".gguf") && lower.starts_with("mmproj")
    }

    fn mmproj_rank(name: &str, main_filename: Option<&str>) -> i32 {
        let lower = name.to_ascii_lowercase();
        let mut score = 0;
        if let Some(main) = main_filename {
            let exact = format!("mmproj-{}", main.to_ascii_lowercase());
            if lower == exact {
                score += 100;
            }
        }
        if lower.contains("bf16") {
            score += 30;
        }
        if lower.contains("f16") {
            score += 20;
        }
        if lower.contains("f32") {
            score += 5;
        }
        score
    }

    fn pick_mmproj_filename<'a, I>(candidates: I, main_filename: Option<&str>) -> Option<String>
    where
        I: IntoIterator<Item = &'a str>,
    {
        candidates
            .into_iter()
            .filter(|name| Self::is_mmproj_filename(name))
            .max_by(|left, right| {
                let lrank = Self::mmproj_rank(left, main_filename);
                let rrank = Self::mmproj_rank(right, main_filename);
                lrank.cmp(&rrank).then_with(|| left.cmp(right))
            })
            .map(ToString::to_string)
    }

    fn find_local_mmproj_file(main_file: &Path) -> Option<PathBuf> {
        let dir = main_file.parent()?;
        let main_name = main_file.file_name()?.to_str()?;
        let mut candidates = Vec::new();
        for entry in std::fs::read_dir(dir).ok()? {
            let path = entry.ok()?.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if Self::is_mmproj_filename(name) {
                candidates.push(path);
            }
        }
        candidates.into_iter().max_by(|left, right| {
            let lname = left
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let rname = right
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default();
            let lrank = Self::mmproj_rank(lname, Some(main_name));
            let rrank = Self::mmproj_rank(rname, Some(main_name));
            lrank.cmp(&rrank).then_with(|| lname.cmp(rname))
        })
    }
}

impl DefaultLoader {
    fn has_gguf_extension(path: &Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("gguf"))
            .unwrap_or(false)
    }

    fn find_main_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
        let entries = std::fs::read_dir(dir).ok()?;
        let mut candidates: Vec<(PathBuf, u64)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() || !Self::has_gguf_extension(&path) {
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if Self::is_mmproj_filename(name) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            candidates.push((path, size));
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Some(candidates[0].0.clone())
    }

    fn local_gguf_model(main_file: &Path) -> Result<DefaultModelPaths> {
        use crate::backend::gguf::find_gguf_shards;
        if !main_file.exists() {
            candle_core::bail!("GGUF file not found: {}", main_file.display());
        }
        let filenames = find_gguf_shards(main_file);
        let auxiliary_filenames = Self::find_local_mmproj_file(&main_file)
            .map(|p| {
                info!(
                    "Found auxiliary GGUF file for multimodal model: {}",
                    p.display()
                );
                vec![p]
            })
            .unwrap_or_default();
        Ok(DefaultModelPaths {
            tokenizer_filename: PathBuf::new(),
            tokenizer_config_filename: PathBuf::new(),
            config_filename: PathBuf::new(),
            filenames,
            generation_config_filename: "".into(),
            auxiliary_filenames,
        })
    }

    fn local_safetensors_model(path: &str) -> Result<DefaultModelPaths> {
        let path_owned = path.to_string();
        Ok(DefaultModelPaths {
            tokenizer_filename: Path::new(path).join("tokenizer.json"),
            tokenizer_config_filename: Path::new(path).join("tokenizer_config.json"),
            config_filename: Path::new(path).join("config.json"),
            filenames: if Path::new(path)
                .join("model.safetensors.index.json")
                .exists()
            {
                crate::hub_load_local_safetensors(&path_owned, "model.safetensors.index.json")?
            } else {
                vec![Path::new(path).join("model.safetensors")]
            },
            generation_config_filename: if Path::new(path).join("generation_config.json").exists() {
                Path::new(path).join("generation_config.json")
            } else {
                "".into()
            },
            auxiliary_filenames: vec![],
        })
    }

    pub fn prepare_model_weights(
        &self,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<(DefaultModelPaths, bool)> {
        let (paths, gguf): (DefaultModelPaths, bool) = match (
            &self.model_id,
            &self.weight_path,
            &self.weight_file,
        ) {
            // --w <local_dir> (or --m normalized to weight_path)
            (None, Some(path), None) => {
                let trimmed = path.trim_end_matches(['/', '\\']);
                let dir = Path::new(trimmed);
                if dir.is_dir() {
                    if let Some(main_gguf) = Self::find_main_gguf_in_dir(dir) {
                        info!(
                            "Auto-detected GGUF model in directory: {}",
                            main_gguf.display()
                        );
                        (Self::local_gguf_model(&main_gguf)?, true)
                    } else {
                        (Self::local_safetensors_model(trimmed)?, false)
                    }
                } else {
                    (Self::local_safetensors_model(trimmed)?, false)
                }
            }
            // --f <local_gguf> (with optional --w prefix)
            (None, path, Some(file)) => {
                let path = path.clone().unwrap_or_default();
                let main_file = Path::new(&path).join(file);
                (Self::local_gguf_model(&main_file)?, true)
            }
            // --m <model_id> --f <remote_gguf_file>
            (Some(_), None, Some(_)) => (
                self.download_gguf_with_token(None, hf_token, hf_token_path)?,
                true,
            ),
            // --m <model_id_or_path>
            (Some(model), None, None) => {
                let model_path = Path::new(model);
                if model_path.exists() {
                    if model_path.is_dir() {
                        if let Some(main_gguf) = Self::find_main_gguf_in_dir(model_path) {
                            info!(
                                "Auto-detected GGUF model in directory: {}",
                                main_gguf.display()
                            );
                            (Self::local_gguf_model(&main_gguf)?, true)
                        } else {
                            (
                                Self::local_safetensors_model(
                                    model_path.to_str().unwrap_or(model),
                                )?,
                                false,
                            )
                        }
                    } else if model_path.is_file() && Self::has_gguf_extension(model_path) {
                        (Self::local_gguf_model(model_path)?, true)
                    } else {
                        candle_core::bail!(
                            "--m local file must be a .gguf file. Use --m <dir> for safetensors."
                        );
                    }
                } else {
                    let loaded = self.download_model(None, hf_token.clone(), hf_token_path.clone());
                    if loaded.is_ok()
                        || std::env::var("HF_ENDPOINT").is_ok_and(|s| !s.trim().is_empty())
                    {
                        (loaded?, false)
                    } else {
                        info!("Try request model using cached huggingface token...");
                        if hf_token.is_none() && hf_token_path.is_none() {
                            let token_path = format!(
                                "{}/.cache/huggingface/token",
                                dirs::home_dir().unwrap().display()
                            );
                            if !Path::new(&token_path).exists() {
                                use std::io::Write;
                                let mut input_token = String::new();
                                warn!("Unable to request model, please provide your huggingface token to download model:\n");
                                std::io::stdin()
                                    .read_line(&mut input_token)
                                    .expect("Failed to read token!");
                                std::fs::create_dir_all(Path::new(&token_path).parent().unwrap())
                                    .unwrap();
                                let mut output = std::fs::File::create(token_path).unwrap();
                                write!(output, "{}", input_token.trim())
                                    .expect("Failed to save token!");
                            }
                        }
                        (
                            self.download_model(None, hf_token.clone(), hf_token_path.clone())?,
                            false,
                        )
                    }
                }
            }
            _ => {
                candle_core::bail!(
                    "No model provided!\n\
                    Usage:\n  \
                    Local GGUF:        --m /path/to/model.gguf  OR  --f /path/to/model.gguf\n  \
                    Local GGUF dir:    --m /path/to/gguf_dir/\n  \
                    Local safetensors: --m /path/to/hf_dir/  OR  --w /path/to/hf_dir/\n  \
                    Remote safetensors: --m org/model_name\n  \
                    Remote GGUF:       --m org/repo-GGUF --f filename.gguf"
                );
            }
        };

        Ok((paths, gguf))
    }

    pub fn download_model(
        &self,
        revision: Option<String>,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<DefaultModelPaths> {
        self.download_safetensors(revision, hf_token, hf_token_path, false)
    }

    fn download_safetensors(
        &self,
        revision: Option<String>,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
        draft: bool,
    ) -> Result<DefaultModelPaths> {
        let model = self
            .model_id
            .clone()
            .ok_or_else(|| candle_core::Error::msg("No model id provided"))?;
        let api = hub_api(true, hf_token, hf_token_path)?;
        let revision = revision.unwrap_or("main".to_string());
        let api = api.repo(Repo::with_revision(
            model,
            RepoType::Model,
            revision.clone(),
        ));

        let config_filename = api.get("config.json").map_err(candle_core::Error::wrap)?;
        // External drafts share the target tokenizer and often ship only config + weights.
        let (tokenizer_filename, tokenizer_config_filename, generation_config_filename) = if draft {
            Default::default()
        } else {
            let tokenizer = api
                .get("tokenizer.json")
                .map_err(candle_core::Error::wrap)?;
            if api.get("chat_template.jinja").is_err() {
                let _ = api.get("chat_template.json");
            }
            (
                tokenizer,
                api.get("tokenizer_config.json").unwrap_or_default(),
                api.get("generation_config.json").unwrap_or_default(),
            )
        };
        let mut filenames = vec![];
        for rfilename in api
            .info()
            .map_err(candle_core::Error::wrap)?
            .siblings
            .iter()
            .map(|x| x.rfilename.clone())
            .filter(|x| x.ends_with(".safetensors"))
        {
            let filename = api.get(&rfilename).map_err(candle_core::Error::wrap)?;
            filenames.push(filename);
        }

        Ok(DefaultModelPaths {
            tokenizer_filename,
            tokenizer_config_filename,
            config_filename,
            filenames,
            generation_config_filename,
            auxiliary_filenames: vec![],
        })
    }

    fn discover_remote_gguf_shards(filename: &str, remote_files: &HashSet<String>) -> Vec<String> {
        let re = Regex::new(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
        let Some(caps) = re.captures(filename) else {
            return vec![filename.to_string()];
        };
        let prefix = &caps[1];
        let total: usize = caps[3].parse().unwrap_or(1);

        let mut shards: Vec<String> = (1..=total)
            .map(|i| format!("{}-{:05}-of-{:05}.gguf", prefix, i, total))
            .filter(|name| remote_files.contains(name))
            .collect();

        if shards.len() != total {
            warn!(
                "Expected {} remote GGUF shards but found {}; using only {}",
                total,
                shards.len(),
                filename
            );
            return vec![filename.to_string()];
        }

        shards.sort();
        info!("Found {} remote GGUF shards for {}", shards.len(), prefix);
        shards
    }

    pub fn download_gguf_model(&self, revision: Option<String>) -> Result<DefaultModelPaths> {
        self.download_gguf_with_token(revision, None, None)
    }
    fn download_gguf_with_token(
        &self,
        revision: Option<String>,
        hf_token: Option<String>,
        hf_token_path: Option<String>,
    ) -> Result<DefaultModelPaths> {
        assert!(self.model_id.is_some(), "No model id provided!");
        let mut filename = self.weight_file.clone().unwrap();
        info!(
            "Downloading GGUF file {} from repo {}",
            filename,
            self.model_id.as_ref().unwrap(),
        );
        let api = hub_api(true, hf_token, hf_token_path)?;
        let revision = revision.unwrap_or("main".to_string());
        let repo = api.repo(hf_hub::Repo::with_revision(
            self.model_id.clone().unwrap(),
            hf_hub::RepoType::Model,
            revision.to_string(),
        ));

        let repo_info = repo.info().map_err(candle_core::Error::wrap)?;
        let remote_files: HashSet<String> = repo_info
            .siblings
            .iter()
            .map(|s| s.rfilename.clone())
            .collect();

        // If --f is a subfolder (no .gguf extension), discover GGUF files in it
        if !filename.ends_with(".gguf") {
            let subfolder = filename.trim_end_matches('/').to_string();
            let prefix = format!("{}/", subfolder);
            let mut gguf_files: Vec<String> = remote_files
                .iter()
                .filter(|f| {
                    f.starts_with(&prefix)
                        && f.ends_with(".gguf")
                        && !Self::is_mmproj_filename(f.rsplit('/').next().unwrap_or(f))
                })
                .cloned()
                .collect();
            gguf_files.sort();
            if gguf_files.is_empty() {
                candle_core::bail!(
                    "No GGUF files found in subfolder '{}' of repo {}. \
                     Available files: {:?}",
                    subfolder,
                    self.model_id.as_ref().unwrap(),
                    remote_files.iter().take(20).collect::<Vec<_>>()
                );
            }
            info!(
                "Subfolder '{}' contains {} GGUF file(s); using '{}' as primary",
                subfolder,
                gguf_files.len(),
                gguf_files[0]
            );
            filename = gguf_files[0].clone();
        }

        let mmproj_name =
            Self::pick_mmproj_filename(remote_files.iter().map(|s| s.as_str()), Some(&filename));

        let shard_names = Self::discover_remote_gguf_shards(&filename, &remote_files);

        let mut filenames = vec![];
        for shard_name in &shard_names {
            info!("Downloading GGUF: {}", shard_name);
            let downloaded = repo
                .get(shard_name.as_str())
                .map_err(candle_core::Error::wrap)?;
            filenames.push(downloaded);
        }

        let mut auxiliary_filenames = Vec::new();
        if let Some(mmproj_name) = mmproj_name {
            info!(
                "Downloading auxiliary GGUF file {} from repo {}",
                mmproj_name,
                self.model_id.as_ref().unwrap(),
            );
            let mmproj_path = repo
                .get(mmproj_name.as_str())
                .map_err(candle_core::Error::wrap)?;
            auxiliary_filenames.push(mmproj_path);
        }

        Ok(DefaultModelPaths {
            tokenizer_filename: "".into(),
            tokenizer_config_filename: "".into(),
            config_filename: "".into(),
            filenames,
            generation_config_filename: "".into(),
            auxiliary_filenames,
        })
    }

    //support loading in both multithreaded and multiprocess mode
    #[allow(unused_variables)]
    pub async fn load_model(
        &self,
        paths: DefaultModelPaths,
        draft_paths: Option<DefaultModelPaths>,
        dtype: DType,
        kv_cache_dtype: DType,
        gguf: bool,
        isq: Option<String>,
        block_size: usize,
        max_num_seqs: usize,
        device_ids: Vec<usize>, //pass only 1 device_id in multiprocess mode, otherwise, multiple device_ids in multithread mode
        #[cfg(feature = "nccl")] comm_id: Option<crate::openai::distributed::Id>, //must pass comm id in multiprocess mode
        local_rank: Option<usize>, //must pass current rank in multiprocess mode
        local_world_size: Option<usize>, //must pass the number of local devices used in multiprocess mode
        #[cfg(feature = "nccl")] global_rank: Option<usize>, //must pass current global rank in multi-node mode
        #[cfg(feature = "nccl")] global_world_size: Option<usize>, //must pass total number of devices used in multi-node mode
    ) -> Result<(Vec<Box<DefaultPipeline>>, PipelineConfig)> {
        let draft_config = if let Some(draft_paths) = draft_paths.as_ref() {
            let config_data = std::fs::read(draft_paths.get_config_filename()).map_err(|e| {
                candle_core::Error::msg(format!("Failed to read DFlash2 config: {e}"))
            })?;
            let config: DFlashModelConfig = serde_json::from_slice(&config_data).map_err(|e| {
                candle_core::Error::msg(format!("Failed to parse DFlash2 config: {e}"))
            })?;
            if !config.is_dflash2() {
                candle_core::bail!(
                    "The external draft model is not a DFlash2 checkpoint (missing DFlash2 config metadata)"
                );
            }
            Some(config)
        } else {
            None
        };
        let reporter = Arc::new(RwLock::new(ProgressReporter::new(local_rank.unwrap_or(0))));
        let num_subprogress = local_world_size.map_or(0, |n| n - 1);
        #[cfg(feature = "nccl")]
        let pipeline_num_shards = global_world_size
            .or(local_world_size)
            .unwrap_or(device_ids.len());
        #[cfg(not(feature = "nccl"))]
        let pipeline_num_shards = local_world_size.unwrap_or(device_ids.len());
        let _guard = candle_core::InferenceMode::enter();
        attention_rs::reset_paged_attention_layer_counter();
        let (models, devices, config, sep_style, mtp_heads, dflash_drafters) = if gguf {
            let device = crate::new_device(device_ids[0]).unwrap();
            let path = paths.get_weight_filenames()[0].clone();
            info!("Loading quantized model from file {}", path.display());
            let (arch, total_nlayers, decoder_nlayers) = {
                let mut file = match std::fs::File::open(path.clone())
                    .map_err(candle_core::Error::wrap)
                {
                    Ok(file) => file,
                    Err(e) => {
                        tracing::error!("Failed to open gguf file {}: {}\n ***Tips: use `--w` to load safetensors models.", path.display(), e);
                        return Err(e);
                    }
                };
                let content = match gguf_file::Content::read(&mut file)
                    .map_err(|e| e.with_path(path.clone()))
                    .map_err(candle_core::Error::wrap)
                {
                    Ok(content) => content,
                    Err(e) => {
                        tracing::error!("Failed to open gguf file {}: {}\n ***Tips: use `--w` to load safetensors models.", path.display(), e);
                        return Err(e);
                    }
                };
                let (arch, total_nlayers, decoder_nlayers) =
                    gguf::get_arch_and_layer_counts(content).map_err(candle_core::Error::wrap)?;
                if !matches!(
                    arch.as_str(),
                    "llama"
                        | "mistral3"
                        | "llama3"
                        | "phi3"
                        | "qwen2"
                        | "qwen3"
                        | "qwen2moe"
                        | "qwen3moe"
                        | "qwen35"
                        | "qwen35moe"
                        | "muse-glimmer"
                        | "qwen4exp"
                        | "glm4"
                        | "glm-dsa"
                        | "deepseek2"
                ) {
                    panic!("Model arch {} not supported!", arch);
                } else {
                    info!(
                        "Quantized {} model has {} decoder layers ({} total blocks).",
                        arch, decoder_nlayers, total_nlayers
                    );
                }
                (arch, total_nlayers, decoder_nlayers)
            };
            let handle = progress_worker(
                Some(num_subprogress),
                decoder_nlayers,
                Arc::clone(&reporter),
            )
            .await;
            let gguf_shard_paths = paths.get_weight_filenames();
            if gguf_shard_paths.len() > 1 {
                info!(
                    "Loading {} GGUF shard files for model",
                    gguf_shard_paths.len()
                );
            }
            let vb = QVarBuilder::from_gguf_files(&gguf_shard_paths, &device)
                .map_err(candle_core::Error::wrap)?;
            let gguf_rank = local_rank.unwrap_or(0);
            let gguf_world_size = pipeline_num_shards;
            #[cfg(feature = "nccl")]
            let gguf_comm: crate::openai::distributed::Rc<
                crate::openai::distributed::Comm,
            > = {
                use crate::openai::distributed::{Comm, Id, Rc};
                let id = if let Some(id) = comm_id {
                    id
                } else {
                    Id::new().unwrap()
                };
                let global_r = global_rank.unwrap_or(gguf_rank);
                let global_ws = global_world_size.unwrap_or(gguf_world_size);
                Rc::new(
                    Comm::from_rank(
                        device.as_cuda_device().unwrap().cuda_device(),
                        global_r,
                        global_ws,
                        id,
                    )
                    .expect("Failed to create NCCL communicator for GGUF"),
                )
            };
            #[cfg(not(feature = "nccl"))]
            let gguf_comm =
                crate::openai::distributed::Rc::new(crate::openai::distributed::Comm::default());

            if draft_config.is_some() && arch != "qwen4exp" {
                candle_core::bail!("DFlash2 supports Qwen4 GGUF targets, got {arch}");
            }
            let mtp_num_speculative = if draft_config.is_none() {
                self.mtp_num_speculative.unwrap_or(0)
            } else {
                0
            };
            let gguf_mtp_enabled = if mtp_num_speculative > 0 {
                let is_mtp_model = matches!(arch.as_str(), "qwen35" | "qwen35moe");
                if is_mtp_model {
                    let metadata = vb.first_content_metadata();
                    let mtp_block_idx = decoder_nlayers;
                    let has_mtp_weights =
                        Qwen3_5MtpHead::has_gguf_mtp_weights_at(&vb, mtp_block_idx);
                    if !has_mtp_weights {
                        warn!("MTP requested but GGUF model weights do not contain Qwen3.5 MTP layers. MTP disabled.");
                    }
                    has_mtp_weights
                } else {
                    warn!(
                        "MTP requested but GGUF model type {} does not support MTP. MTP disabled.",
                        arch
                    );
                    false
                }
            } else {
                false
            };

            let (model, config, sep_style) = match arch.as_str() {
                "llama" | "mistral3" => {
                    let model = GGUFLLaMa::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::LlamaGGUF(Arc::new(model)),
                        cfg,
                        if arch == "mistral3" {
                            SeparatorStyle::Mistral
                        } else {
                            SeparatorStyle::Llama
                        },
                    )
                }
                "llama3" => {
                    let model = GGUFLLaMa::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::LlamaGGUF(Arc::new(model)),
                        cfg,
                        SeparatorStyle::Llama3,
                    )
                }
                "phi3" => {
                    let model = GGUFPhi3::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::Phi3GGUF(Arc::new(model)),
                        cfg,
                        SeparatorStyle::Phi,
                    )
                }
                "qwen2" | "qwen3" => {
                    let model = GGUFQWen::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                        crate::openai::models::KvCacheDtype::get_global(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::QWenGGUF(Arc::new(model)),
                        cfg,
                        SeparatorStyle::Qwen,
                    )
                }
                "qwen2moe" | "qwen3moe" => {
                    let model = GGUFQWenMoE::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::QWenGGUFMoE(Arc::new(model)),
                        cfg,
                        SeparatorStyle::Qwen,
                    )
                }
                "qwen35" => {
                    let model = GGUFQWen3_5::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                        gguf_mtp_enabled,
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    let aux_files = paths.get_auxiliary_filenames();
                    if let Some(aux_path) = aux_files.first() {
                        info!(
                            "Loading GGUF multimodal vision tower from {}",
                            aux_path.display()
                        );
                        let gguf_info = {
                            let mut r = std::fs::File::open(path.clone())
                                .map_err(candle_core::Error::wrap)?;
                            let mut readers = vec![&mut r];
                            let ct =
                                crate::backend::gguf::Content::from_readers(&mut readers).unwrap();
                            crate::backend::gguf::get_gguf_info(&ct)
                                .map_err(candle_core::Error::wrap)?
                        };
                        let text_model = Qwen3TextModel::Dense35GGUF(model);
                        let (vl_model, vl_cfg) = Qwen3VLForConditionalGeneration::from_gguf(
                            text_model,
                            &cfg,
                            aux_path,
                            &gguf_info.tokenizer,
                            dtype,
                            &device,
                        )?;
                        (
                            LLMModel::Qwen3VL(Arc::new(vl_model)),
                            vl_cfg,
                            SeparatorStyle::Qwen,
                        )
                    } else {
                        warn!("No auxiliary GGUF mmproj file found. Vision is disabled; running in text-only mode.");
                        (
                            LLMModel::QWen3_5GGUF(Arc::new(model)),
                            cfg,
                            SeparatorStyle::Qwen,
                        )
                    }
                }
                "muse-glimmer" => {
                    let model = MuseGlimmerForConditionalGeneration::from_gguf(
                        &vb,
                        paths
                            .get_auxiliary_filenames()
                            .first()
                            .map(PathBuf::as_path),
                        gguf_comm.clone(),
                        dtype,
                        Arc::clone(&reporter),
                    )?;
                    let cfg = model.config.clone();
                    (
                        LLMModel::MuseGlimmer(Arc::new(model)),
                        cfg,
                        SeparatorStyle::Qwen,
                    )
                }
                "qwen4exp" => {
                    let model = Qwen4ForCausalLM::from_gguf(
                        &vb,
                        dtype,
                        kv_cache_dtype,
                        gguf_comm.clone(),
                        decoder_nlayers,
                        draft_config.as_ref().map(|draft| draft.block_size()),
                        Arc::clone(&reporter),
                    )?;
                    let cfg = model.get_config().clone();
                    (LLMModel::Qwen4(Arc::new(model)), cfg, SeparatorStyle::Qwen)
                }
                "qwen35moe" => {
                    let model = GGUFQWen3_5MoE::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                        gguf_mtp_enabled,
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    let aux_files = paths.get_auxiliary_filenames();
                    if let Some(aux_path) = aux_files.first() {
                        info!(
                            "Loading GGUF multimodal vision tower from {}",
                            aux_path.display()
                        );
                        let gguf_info = {
                            let mut r = std::fs::File::open(path.clone())
                                .map_err(candle_core::Error::wrap)?;
                            let mut readers = vec![&mut r];
                            let ct =
                                crate::backend::gguf::Content::from_readers(&mut readers).unwrap();
                            crate::backend::gguf::get_gguf_info(&ct)
                                .map_err(candle_core::Error::wrap)?
                        };
                        let text_model = Qwen3TextModel::MoE35GGUF(model);
                        let (vl_model, vl_cfg) = Qwen3VLForConditionalGeneration::from_gguf(
                            text_model,
                            &cfg,
                            aux_path,
                            &gguf_info.tokenizer,
                            dtype,
                            &device,
                        )?;
                        (
                            LLMModel::Qwen3VL(Arc::new(vl_model)),
                            vl_cfg,
                            SeparatorStyle::Qwen,
                        )
                    } else {
                        warn!("No auxiliary GGUF mmproj file found. Vision is disabled; running in text-only mode.");
                        (
                            LLMModel::QWen3_5GGUFMoE(Arc::new(model)),
                            cfg,
                            SeparatorStyle::Qwen,
                        )
                    }
                }
                "glm4" => {
                    let model = GGUFGLM4::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::GLM4GGUF(Arc::new(model)),
                        cfg,
                        SeparatorStyle::GLM,
                    )
                }
                "glm-dsa" => {
                    let model = GGUFDeepSeek::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::GLM5GGUF(Arc::new(model)),
                        cfg,
                        SeparatorStyle::GLM,
                    )
                }
                "deepseek2" => {
                    let model = GGUFDeepSeek::from_gguf(
                        &vb,
                        &device,
                        dtype,
                        kv_cache_dtype,
                        self.yarn_scaling_factor,
                        Arc::clone(&reporter),
                        gguf_rank,
                        gguf_world_size,
                        gguf_comm.clone(),
                    )
                    .map_err(candle_core::Error::wrap)?;
                    let cfg = model.get_config().clone();
                    (
                        LLMModel::DeepSeekGGUF(Arc::new(model)),
                        cfg,
                        SeparatorStyle::AddColonSingle,
                    )
                }
                _ => panic!("Model not supported!"),
            };
            let mtp_head = if mtp_num_speculative > 0 {
                if gguf_mtp_enabled {
                    match Qwen3_5MtpHead::new_gguf(
                        &vb,
                        gguf_comm.clone(),
                        &config,
                        dtype,
                        &device,
                        gguf_rank,
                        gguf_world_size,
                    ) {
                        Ok(head) => {
                            info!(
                                "GGUF MTP head loaded: {} speculative tokens per step",
                                mtp_num_speculative
                            );
                            Some(Arc::new(head))
                        }
                        Err(e) => {
                            warn!("Failed to load GGUF MTP head: {}. MTP disabled.", e);
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                None
            };
            handle.join().unwrap();
            let drafter = if let (Some(draft), Some(paths)) = (&draft_config, &draft_paths) {
                let width = draft.validate_target(
                    config.num_hidden_layers,
                    config.hidden_size,
                    Some(config.vocab_size),
                    self.mtp_num_speculative,
                )?;
                Some(Arc::new(DFlashDrafter::new(
                    draft,
                    &paths.get_weight_filenames(),
                    gguf_comm,
                    dtype,
                    &device,
                    Some(width),
                )?))
            } else {
                None
            };
            (
                vec![model],
                vec![device],
                config.to_owned(),
                sep_style,
                vec![mtp_head],
                vec![drafter],
            )
        } else {
            let cfile = paths.get_config_filename();
            let arch = Config::get_model_arch(&cfile)?;
            if draft_config.is_some()
                && !crate::openai::models::qwen4::is_qwen4_arch_name(&arch)
                && !matches!(
                    arch.as_str(),
                    "Qwen3_5ForCausalLM"
                        | "Qwen3_5ForConditionalGeneration"
                        | "Qwen3_5MoeForCausalLM"
                        | "Qwen3_5MoeForConditionalGeneration"
                        | "Qwen3NextForCausalLM"
                        | "Qwen3NextForConditionalGeneration"
                )
            {
                candle_core::bail!(
                    "DFlash2 supports Qwen4 and Qwen3.5-family target models, got {}",
                    arch
                );
            }

            let mut config = match arch.as_str() {
                "LlamaForCausalLM" => Llama::load_config(&cfile, isq.clone())?,
                "Llama4ForConditionalGeneration" => {
                    LLama4ForConditionalGeneration::load_config(&cfile, isq.clone())?
                }
                "PhiForCausalLM" | "Phi2ForCausalLM" => Phi2::load_config(&cfile, isq.clone())?,
                "Phi3ForCausalLM" | "Phi4ForCausalLM" => Phi4::load_config(&cfile, isq.clone())?,
                "Qwen2ForCausalLM" | "Qwen3ForCausalLM" | "Qwen3VLForConditionalGeneration" => {
                    Qwen::load_config(&cfile, isq.clone())?
                }
                "Qwen3_5ForCausalLM" | "Qwen3_5ForConditionalGeneration" => {
                    Qwen3_5::load_config(&cfile, isq.clone())?
                }
                "HYV4FlashForConditionalGeneration" | "HYV4FlashForCausalLM" | "hy_v4_flash" => {
                    HyV4FlashForConditionalGeneration::load_config(&cfile, isq.clone())?
                }
                "MuseGlimmerForConditionalGeneration"
                | "MuseGlimmerForCausalLM"
                | "muse-glimmer" => {
                    MuseGlimmerForConditionalGeneration::load_config(&cfile, isq.clone())?
                }
                "DeepseekV4ForCausalLM" | "DeepSeekV4ForCausalLM" => {
                    DeepSeekV4ForCausalLM::load_config(&cfile, isq.clone())?
                }
                "Qwen4ExpForCausalLM"
                | "Qwen4ExpForConditionalGeneration"
                | "Qwen4ForCausalLM"
                | "Qwen4ForConditionalGeneration"
                | "Qwen4MoeForCausalLM"
                | "Qwen4MoeForConditionalGeneration" => {
                    Qwen4ForCausalLM::load_config(&cfile, isq.clone())?
                }
                "Qwen2MoeForCausalLM"
                | "Qwen3MoeForCausalLM"
                | "Qwen3VLMoeForConditionalGeneration" => {
                    Qwen3MoE::load_config(&cfile, isq.clone())?
                }
                "Qwen3_5MoeForCausalLM" | "Qwen3_5MoeForConditionalGeneration" => {
                    Qwen3_5MoE::load_config(&cfile, isq.clone())?
                }
                "Qwen3NextForCausalLM" | "Qwen3NextForConditionalGeneration" => {
                    Qwen3_5MoE::load_config(&cfile, isq.clone())?
                }
                "Gemma2ForCausalLM" => Gemma::load_config(&cfile, isq.clone())?,
                "Gemma3ForConditionalGeneration" => Gemma3::load_config(&cfile, isq.clone())?,
                "Gemma4ForConditionalGeneration" | "Gemma4ForCausalLM" => {
                    Gemma4::load_config(&cfile, isq.clone())?
                }
                "MistralForCausalLM" => Mistral::load_config(&cfile, isq.clone())?,
                "Mistral3ForConditionalGeneration" => {
                    Mistral::load_text_config(&cfile, isq.clone())?
                }
                "yi" => Yi::load_config(&cfile, isq.clone())?,
                "StableLmForCausalLM" => StableLM::load_config(&cfile, isq.clone())?,
                "Glm4ForCausalLM" => GLM4::load_config(&cfile, isq.clone())?,
                "Glm4MoeLiteForCausalLM" => {
                    GLM4MoeLiteForCausalLM::load_config(&cfile, isq.clone())?
                }
                "DeepseekV2ForCausalLM"
                | "DeepseekV3ForCausalLM"
                | "DeepseekV32ForCausalLM"
                | "GlmMoeDsaForCausalLM" => DeepSeek::load_config(&cfile, isq.clone())?,
                "MiniMaxM2ForCausalLM" => MiniMaxForCausalLM::load_config(&cfile, isq.clone())?,
                _ => panic!("Model not supported!"),
            };
            if let Some(draft_config) = draft_config.as_ref() {
                draft_config.validate_target(
                    config.num_hidden_layers,
                    config.hidden_size,
                    Some(config.vocab_size),
                    self.mtp_num_speculative,
                )?;
            }
            if !matches!(
                arch.as_str(),
                "DeepseekV4ForCausalLM"
                    | "DeepSeekV4ForCausalLM"
                    | "DeepseekV2ForCausalLM"
                    | "DeepseekV3ForCausalLM"
                    | "DeepseekV32ForCausalLM"
                    | "GlmMoeDsaForCausalLM"
                    | "Glm4MoeLiteForCausalLM"
                    | "Llama4ForConditionalGeneration"
                    | "MiniMaxM2ForCausalLM"
            ) {
                config.apply_runtime_rope_overrides(self.yarn_scaling_factor);
            }
            let global_kvcache = crate::openai::models::KvCacheDtype::get_global();
            if global_kvcache != crate::openai::models::KvCacheDtype::Auto {
                if global_kvcache.is_turboquant()
                    && !cfg!(feature = "cuda")
                    && !cfg!(feature = "metal")
                {
                    tracing::warn!(
                        "TurboQuant ({:?}) requires CUDA or Metal, ignoring on this platform.",
                        global_kvcache
                    );
                } else {
                    config.kvcache_dtype = global_kvcache;
                }
            } else if kv_cache_dtype == DType::U8 {
                config.kvcache_dtype = crate::openai::models::KvCacheDtype::Fp8;
            }

            if config.needs_host_pages()
                && config.kvcache_dtype != crate::openai::models::KvCacheDtype::Auto
            {
                candle_core::bail!("{} requires the native BF16 cache", arch);
            }
            if let Some(qcfg) = &mut config.quantization_config {
                qcfg.normalize_compressed_tensors()?;
                if let Some(mode) = &qcfg.mode {
                    if mode.eq_ignore_ascii_case("mxfp4") {
                        panic!(
                            "MLX-quantized models (mode=\"{}\") are not supported. \
                             MLX MXFP4 uses an unsupported packing format. \
                             Please use a modelopt or compressed-tensors quantized model instead \
                             (e.g. an MLX NVFP4 model or nvidia/*-NVFP4).",
                            mode
                        );
                    }
                }
                assert!(
                    qcfg.quant_method == "gptq"
                        || qcfg.quant_method == "awq"
                        || qcfg.quant_method == "compressed-tensors"
                        || qcfg.quant_method == "fp8"
                        || qcfg.quant_method == "mxfp4"
                        || qcfg.quant_method == "nvfp4"
                        || qcfg.quant_method == "marlin",
                    "Invalid quantization format! Only `gptq`, `awq`, `compressed-tensors`, `fp8`, `mxfp4` and `nvfp4` supported, got `{}`",
                    qcfg.quant_method
                );
            }

            config.is_f16_mode = dtype == DType::F16;
            let speculative_tokens = draft_config
                .as_ref()
                .map(|draft| {
                    self.mtp_num_speculative
                        .unwrap_or_else(|| draft.block_size().saturating_sub(1))
                })
                .unwrap_or_else(|| self.mtp_num_speculative.unwrap_or(0));
            config.mtp_enabled = speculative_tokens > 0;
            // The current scheduler runs speculative verification for one
            // sequence at a time. Size this from the requested graph batch
            // while retaining the historical 16-row floor used by GDN.
            config.mtp_max_verify_tokens = max_num_seqs
                .max(1)
                .saturating_mul(speculative_tokens.saturating_add(1));

            // Raw JSON duplicates the parsed fields and includes the full quantization skip list.
            info!(
                "Model {:?}",
                Config {
                    extra_config_json: None,
                    ..config.clone()
                }
            );

            info!("Loading {} model.", arch);
            let handle = progress_worker(
                Some(num_subprogress),
                config.num_hidden_layers,
                Arc::clone(&reporter),
            )
            .await;

            use crate::openai::distributed::Comm;
            #[cfg(feature = "nccl")]
            let id = if comm_id.is_some() {
                comm_id.unwrap()
            } else {
                candle_core::cuda_backend::cudarc::nccl::safe::Id::new().unwrap()
            };
            #[cfg(feature = "nccl")]
            assert!(
                (comm_id.is_some() && device_ids.len() == 1)
                    || (comm_id.is_none() && device_ids.len() >= 1)
            );
            let results: Vec<_> = device_ids
                .par_iter()
                .enumerate()
                .map(|(rank, dev_id)| {
                    #[cfg(feature = "nccl")]
                    let rank = if global_rank.is_some() {
                        global_rank.unwrap()
                    } else {
                        rank
                    };
                    #[cfg(feature = "nccl")]
                    let num_shards = if global_world_size.is_some() {
                        global_world_size.unwrap()
                    } else {
                        device_ids.len()
                    };

                    let paths: Vec<PathBuf> = paths.get_weight_filenames();
                    let device = crate::new_device(*dev_id).unwrap();
                    #[cfg(feature = "nccl")]
                    let _ = device.as_cuda_device().unwrap().bind_to_thread();

                    #[cfg(feature = "nccl")]
                    tracing::warn!(
                        "create nccl comm channel rank {}, shards {}, id {:?}",
                        rank,
                        num_shards,
                        id
                    );

                    #[cfg(feature = "nccl")]
                    let comm = Rc::new(
                        Comm::from_rank(
                            device.as_cuda_device().unwrap().cuda_device(),
                            rank,
                            num_shards,
                            id,
                        )
                        .unwrap(),
                    );
                    #[cfg(feature = "nccl")]
                    tracing::warn!("nccl comm created for rank {}", rank);

                    #[cfg(not(feature = "nccl"))]
                    let comm = Rc::new(Comm::default());

                    let dflash_comm = comm.clone();

                    let vb = unsafe {
                        candle_nn::var_builder::ShardedSafeTensors::var_builder(
                            &paths, dtype, &device,
                        )
                        .unwrap()
                    };

                    let mtp_num_speculative = if draft_config.is_some() {
                        0
                    } else {
                        self.mtp_num_speculative.unwrap_or(0)
                    };
                    let mtp_head = if mtp_num_speculative > 0 {
                        let is_mtp_model = matches!(
                            arch.as_str(),
                            "Qwen3_5ForCausalLM"
                                | "Qwen3_5ForConditionalGeneration"
                                | "Qwen3_5MoeForCausalLM"
                                | "Qwen3_5MoeForConditionalGeneration"
                                | "Qwen3NextForCausalLM"
                                | "Qwen3NextForConditionalGeneration"
                        );
                        if is_mtp_model && Qwen3_5MtpHead::has_mtp_weights(&vb) {
                            match Qwen3_5MtpHead::new(
                                vb.clone(),
                                comm.clone(),
                                &config,
                                dtype,
                                &device,
                            ) {
                                Ok(head) => {
                                    info!(
                                        "MTP head loaded: {} speculative tokens per step",
                                        mtp_num_speculative
                                    );
                                    Some(Arc::new(head))
                                }
                                Err(e) => {
                                    warn!("Failed to load MTP head: {}. MTP disabled.", e);
                                    None
                                }
                            }
                        } else {
                            warn!(
                                "MTP requested but model weights/type do not expose Qwen3.5 MTP layers. MTP disabled."
                            );
                            None
                        }
                    } else {
                        None
                    };

                    let dflash_drafter = if let (Some(draft_config), Some(draft_paths)) =
                        (draft_config.as_ref(), draft_paths.as_ref())
                    {
                        let draft_weight_files = draft_paths.get_weight_filenames();
                        Some(Arc::new(DFlashDrafter::new(
                            draft_config,
                            &draft_weight_files,
                            dflash_comm,
                            dtype,
                            &device,
                            self.mtp_num_speculative,
                        )?))
                    } else {
                        None
                    };

                    // The hybrid GDN layers need speculative snapshot storage
                    // before model construction. DFlash2 shares this storage
                    // with built-in MTP, even though it has no MTP head.
                    // DFlash verification uses the same hybrid GDN snapshot and
                    // rollback machinery as MTP.  It does not load an MTP head,
                    // so the presence of an MTP head alone is insufficient to
                    // enable the per-layer speculative state buffers.
                    let speculative_mamba_enabled = mtp_head.is_some() || draft_config.is_some();

                    // Text-only exports can retain the multimodal architecture and
                    // language_model prefix without shipping a vision tower.
                    let has_vision = || {
                        vb.contains_tensor("vision_tower.patch_embed.proj.weight")
                            || vb.contains_tensor("model.visual.patch_embed.proj.weight")
                    };
                    let decoder_arch = match arch.as_str() {
                        "Qwen3_5ForConditionalGeneration" if !has_vision() => "Qwen3_5ForCausalLM",
                        "Qwen3_5MoeForConditionalGeneration" if !has_vision() => "Qwen3_5MoeForCausalLM",
                        name => name,
                    };
                    let (model, sep) = match decoder_arch {
                        "LlamaForCausalLM" => (
                            LLMModel::Llama(Arc::new(
                                Llama::load(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Llama3,
                        ),
                        "Llama4ForConditionalGeneration" => (
                            LLMModel::LLaMa4(Arc::new(
                                LLama4ForConditionalGeneration::new(
                                    &vb,
                                    comm,
                                    &config,
                                    dtype,
                                    &device,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Llama3,
                        ),
                        "PhiForCausalLM" | "Ph2ForCausalLM" => (
                            LLMModel::Phi2(Arc::new(
                                Phi2::new(vb, &config, dtype, &device, comm, Arc::clone(&reporter))
                                    .unwrap(),
                            )),
                            SeparatorStyle::Phi,
                        ),
                        "Phi3ForCausalLM" | "Phi4ForCausalLM" => (
                            LLMModel::Phi4(Arc::new(
                                Phi4::new(vb, &config, dtype, &device, comm, Arc::clone(&reporter))
                                    .unwrap(),
                            )),
                            SeparatorStyle::Phi,
                        ),
                        "Qwen2ForCausalLM" | "Qwen3ForCausalLM" => (
                            LLMModel::Qwen(Arc::new(
                                Qwen::new(vb, &config, dtype, &device, comm, Arc::clone(&reporter))
                                    .unwrap(),
                            )),
                            SeparatorStyle::Qwen,
                        ),
                        "HYV4FlashForConditionalGeneration" | "HYV4FlashForCausalLM" | "hy_v4_flash" => (
                            LLMModel::HyV4Flash(Arc::new(HyV4FlashForConditionalGeneration::new(
                                &vb, comm, &config, dtype, &paths, Arc::clone(&reporter),
                            )?)),
                            SeparatorStyle::Qwen,
                        ),
                        "MuseGlimmerForConditionalGeneration" | "MuseGlimmerForCausalLM" | "muse-glimmer" => (
                            LLMModel::MuseGlimmer(Arc::new(MuseGlimmerForConditionalGeneration::new(
                                &vb, comm, &config, dtype, Arc::clone(&reporter),
                            )?)),
                            SeparatorStyle::Qwen,
                        ),
                        "DeepseekV4ForCausalLM" | "DeepSeekV4ForCausalLM" => (
                            LLMModel::DeepSeekV4(Arc::new(DeepSeekV4ForCausalLM::new(
                                &vb, comm, &config, dtype, &device, Arc::clone(&reporter),
                            )?)),
                            SeparatorStyle::Qwen,
                        ),
                        "Qwen4ExpForCausalLM" | "Qwen4ExpForConditionalGeneration"
                        | "Qwen4ForCausalLM" | "Qwen4ForConditionalGeneration"
                        | "Qwen4MoeForCausalLM" | "Qwen4MoeForConditionalGeneration" => {
                            let weight_files = paths.clone();
                            (
                                LLMModel::Qwen4(Arc::new(Qwen4ForCausalLM::new_with_prefix_and_weights(
                                    &vb, comm, &config, dtype, true, &device, Arc::clone(&reporter),
                                    None, &weight_files,
                                ).map_err(|e| candle_core::Error::msg(format!(
                                    "Failed to load Qwen4 model for arch {} on rank {}: {}", arch, rank, e
                                )))?)),
                                SeparatorStyle::Qwen,
                            )
                        }
                        "Qwen3_5ForCausalLM" => (
                            LLMModel::Qwen3_5(Arc::new(
                                Qwen3_5::new_with_mtp(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                comm,
                                Arc::clone(&reporter),
                                    speculative_mamba_enabled,
                                )
                                .map_err(|e| {
                                    candle_core::Error::msg(format!(
                                        "Failed to load Qwen3.5 model for arch {} on rank {}: {}",
                                        arch, rank, e
                                    ))
                                })?
                            )),
                            SeparatorStyle::Qwen,
                        ),
                        "Qwen3_5ForConditionalGeneration" => (
                            LLMModel::Qwen3VL(Arc::new(
                                Qwen3VLForConditionalGeneration::new_with_mtp(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                    speculative_mamba_enabled,
                                )
                                .map_err(|e| {
                                    candle_core::Error::msg(format!(
                                        "Failed to load Qwen3-VL model for arch {} on rank {}: {}",
                                        arch, rank, e
                                    ))
                                })?,
                            )),
                            SeparatorStyle::Qwen,
                        ),
                        "Qwen2MoeForCausalLM" | "Qwen3MoeForCausalLM" => (
                            LLMModel::Qwen3MoE(Arc::new(
                                Qwen3MoE::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Qwen,
                        ),
                        "Qwen3_5MoeForCausalLM" | "Qwen3NextForCausalLM" => (
                            LLMModel::Qwen3_5MoE(Arc::new(
                                Qwen3_5MoE::new_with_mtp(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                    speculative_mamba_enabled,
                                )
                                .map_err(|e| {
                                    candle_core::Error::msg(format!(
                                        "Failed to load Qwen3.5-MoE model for arch {} on rank {}: {}",
                                        arch, rank, e
                                    ))
                                })?,
                            )),
                            SeparatorStyle::Qwen,
                        ),
                        "Qwen3_5MoeForConditionalGeneration"
                        | "Qwen3NextForConditionalGeneration"
                        | "Qwen3VLForConditionalGeneration"
                        | "Qwen3VLMoeForConditionalGeneration" => (
                            LLMModel::Qwen3VL(Arc::new(
                                Qwen3VLForConditionalGeneration::new_with_mtp(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                    speculative_mamba_enabled,
                                )
                                .map_err(|e| {
                                    candle_core::Error::msg(format!(
                                        "Failed to load Qwen3-VL model for arch {} on rank {}: {}",
                                        arch, rank, e
                                    ))
                                })?,
                            )),
                            SeparatorStyle::Qwen,
                        ),
                        "Gemma2ForCausalLM" => (
                            LLMModel::Gemma(Arc::new(
                                Gemma::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Gemma,
                        ),
                        "Gemma3ForConditionalGeneration" => (
                            LLMModel::Gemma3VL(Arc::new(
                                Gemma3ForConditionalGeneration::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Gemma,
                        ),
                        "Gemma4ForConditionalGeneration" | "Gemma4ForCausalLM" => (
                            LLMModel::Gemma4(Arc::new(
                                Gemma4::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Gemma,
                        ),
                        "MistralForCausalLM" => (
                            LLMModel::Mistral(Arc::new(
                                Mistral::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Mistral,
                        ),
                        "Mistral3ForConditionalGeneration" => (
                            LLMModel::Mistral3VL(Arc::new(
                                Mistral3ForConditionalGeneration::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .map_err(|e| {
                                    candle_core::Error::msg(format!(
                                        "Failed to load Mistral3-VL model for arch {} on rank {}: {}",
                                        arch, rank, e
                                    ))
                                })?,
                            )),
                            SeparatorStyle::Mistral,
                        ),
                        "yi" => (
                            LLMModel::Yi(Arc::new(
                                Yi::new(vb, &config, dtype, &device, comm, Arc::clone(&reporter))
                                    .unwrap(),
                            )),
                            SeparatorStyle::Yi,
                        ),
                        "StableLmForCausalLM" => (
                            LLMModel::StableLM(Arc::new(
                                StableLM::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::StableLM,
                        ),
                        "Glm4ForCausalLM" => (
                            LLMModel::GLM4(Arc::new(
                                GLM4::new(vb, &config, dtype, &device, comm, Arc::clone(&reporter))
                                    .unwrap(),
                            )),
                            SeparatorStyle::Llama,
                        ),
                        "Glm4MoeLiteForCausalLM" => (
                            LLMModel::GLM4MoeLite(Arc::new(
                                GLM4MoeLiteForCausalLM::new(
                                    &vb,
                                    comm,
                                    &config,
                                    dtype,
                                    false,
                                    &device,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Llama,
                        ),
                        "DeepseekV2ForCausalLM"
                        | "DeepseekV3ForCausalLM"
                        | "DeepseekV32ForCausalLM" => (
                            LLMModel::DeepSeek(Arc::new(
                                DeepSeek::load(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Llama3,
                        ),
                        "GlmMoeDsaForCausalLM" => (
                            LLMModel::GLM5(Arc::new(
                                DeepSeek::load(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .unwrap(),
                            )),
                            SeparatorStyle::Llama,
                        ),
                        "MiniMaxM2ForCausalLM" => (
                            LLMModel::MiniMax(Arc::new(
                                MiniMaxForCausalLM::new(
                                    vb,
                                    &config,
                                    dtype,
                                    &device,
                                    comm,
                                    Arc::clone(&reporter),
                                )
                                .map_err(|e| {
                                    candle_core::Error::msg(format!(
                                        "Failed to load MiniMax model for arch {} on rank {}: {}",
                                        arch, rank, e
                                    ))
                                })?,
                            )),
                            SeparatorStyle::Qwen,
                        ),
                        _ => panic!("Model not supported!"),
                    };

                    // Safetensors weights are mmap-backed and CUDA kernels
                    // may still be using the loading stream when the model
                    // becomes visible to the serving loop. Make completion
                    // explicit before returning this device/model pair.
                    #[cfg(feature = "cuda")]
                    device.synchronize()?;

                    Ok((model, device, sep, mtp_head, dflash_drafter))
                })
                .collect();
            let has_err = results.iter().any(|r| r.is_err());
            if has_err {
                reporter.write().set_progress(config.num_hidden_layers);
            }
            handle.join().unwrap();
            // Separate devices and models from the results
            let mut devices = Vec::new();
            let mut models = Vec::new();
            let mut sep_style = Vec::new();
            let mut mtp_heads = Vec::new();
            let mut dflash_drafters = Vec::new();

            for result in results {
                match result {
                    Ok((model, device, sep, mtp_head, dflash_drafter)) => {
                        devices.push(device);
                        models.push(model);
                        sep_style.push(sep);
                        mtp_heads.push(mtp_head);
                        dflash_drafters.push(dflash_drafter);
                    }
                    Err(e) => {
                        return Err(e);
                    }
                }
            }

            (
                models,
                devices,
                config,
                sep_style[0].clone(),
                mtp_heads,
                dflash_drafters,
            )
        };

        warn!("Done loading.");

        //max and min number of tokens generated per request
        let default_max_tokens = (config.max_seq_len / 5).clamp(MIN_GEN_TOKENS, MAX_GEN_TOKENS);

        let cfg_file = paths.get_generation_config_filename();
        let generation_cfg = if cfg_file.display().to_string() != "" && Path::exists(&cfg_file) {
            let str_cfg: Option<String> = std::fs::read_to_string(cfg_file).ok();
            let cfg: GenerationConfig = serde_json::from_str(str_cfg.unwrap().as_str()).unwrap();
            Some(cfg)
        } else {
            None
        };

        let pipeline_config = PipelineConfig {
            max_model_len: config.max_seq_len,
            default_max_tokens,
            generation_cfg,
        };

        #[cfg(feature = "nccl")]
        let global_rank = global_rank.unwrap_or(0);
        #[cfg(not(feature = "nccl"))]
        let global_rank = local_rank.unwrap_or(0);

        let public_model_name = self.public_model_name();
        let pipelines = models
            .into_iter()
            .enumerate()
            .map(|(rank, model)| {
                let mtp_head = mtp_heads.get(rank).cloned().unwrap_or(None);
                let dflash_drafter = dflash_drafters.get(rank).cloned().unwrap_or(None);
                let logits_processor = {
                    LogitsProcessor::new(
                        SAMPLING_SEED,
                        None,
                        None,
                        None,
                        None,
                    )
                };
                let tokenizer_file = {
                    let tokenizer_file = paths.get_tokenizer_filename();
                    if Path::exists(&tokenizer_file) {
                        tokenizer_file
                    } else {
                        // Some model repositories ship a custom tokenizer at the
                        // root and a standard Transformers-compatible tokenizer in
                        // `tokenizer-compat/` for runtimes that cannot load custom
                        // Python tokenizers (for example Qwen4).
                        let compat_tokenizer = tokenizer_file
                            .parent()
                            .unwrap_or_else(|| Path::new(""))
                            .join("tokenizer-compat")
                            .join("tokenizer.json");
                        if Path::exists(&compat_tokenizer) {
                            compat_tokenizer
                        } else {
                            tokenizer_file
                        }
                    }
                };
                let (tokenizer, chat_template, bos_token, eos_token): (
                    Tokenizer,
                    Option<String>,
                    Option<String>,
                    Option<String>,
                ) = if tokenizer_file.display().to_string() != "" && Path::exists(&tokenizer_file) {
                    let mut tokenizer = Tokenizer::from_file(tokenizer_file.clone())
                        .map_err(candle_core::Error::wrap).unwrap();
                    let _ = tokenizer.with_truncation(None);
                    let _ = tokenizer.with_padding(None);

                    let tokenizer_cfg_file = if tokenizer_file
                        .parent()
                        .and_then(Path::file_name)
                        .is_some_and(|name| name == "tokenizer-compat")
                    {
                        tokenizer_file
                            .parent()
                            .unwrap_or_else(|| Path::new(""))
                            .join("tokenizer_config.json")
                    } else {
                        paths.get_tokenizer_config_filename()
                    };
                    let (mut chat_template, bos, eos) = if Path::exists(&tokenizer_cfg_file) {
                        let tokenizer_cfg: Option<String> =
                            std::fs::read_to_string(tokenizer_cfg_file).ok();
                        let cfg_tokenizer: TokenizerConfig =
                            serde_json::from_str(tokenizer_cfg.unwrap().as_str()).unwrap();
                        (
                            cfg_tokenizer.chat_template,
                            cfg_tokenizer.bos_token,
                            cfg_tokenizer.eos_token,
                        )
                    } else {
                        (None, None, None)
                    };

                    let is_qwen4 = matches!(&model, LLMModel::Qwen4(_));
                    if is_qwen4 {
                        chat_template = Some(QWEN4_FALLBACK_CHAT_TEMPLATE.to_string());
                    } else if chat_template.is_none() {
                        if let Some(tokenizer_dir) = tokenizer_file.parent() {
                            let chat_template_jinja = tokenizer_dir.join("chat_template.jinja");
                            let chat_template_json = tokenizer_dir.join("chat_template.json");
                            if Path::exists(&chat_template_jinja) {
                                chat_template = std::fs::read_to_string(chat_template_jinja).ok();
                            } else if Path::exists(&chat_template_json) {
                                chat_template = std::fs::read_to_string(chat_template_json)
                                    .ok()
                                    .and_then(|raw| {
                                        if let Ok(v) =
                                            serde_json::from_str::<serde_json::Value>(&raw)
                                        {
                                            v.get("chat_template")
                                                .and_then(|s| s.as_str())
                                                .map(|s| s.to_string())
                                                .or_else(|| v.as_str().map(|s| s.to_string()))
                                        } else {
                                            Some(raw)
                                        }
                                    });
                            }
                        }
                    }
                    if chat_template.is_none() && matches!(&model, LLMModel::DeepSeekV4(_)) {
                        chat_template = Some(crate::openai::models::deepseek4::DEEPSEEK_V4_CHAT_TEMPLATE.into());
                    }
                    (tokenizer, chat_template, bos, eos)
                } else if gguf {
                    use crate::backend::gguf::{get_gguf_info, Content, GGUFInfo};
                    let gguf_paths = paths.get_weight_filenames();
                    let mut files: Vec<std::fs::File> = gguf_paths
                        .iter()
                        .map(|p| std::fs::File::open(p).unwrap())
                        .collect();
                    let mut readers: Vec<&mut std::fs::File> =
                        files.iter_mut().collect();
                    let content = Content::from_readers(&mut readers).unwrap();
                    let GGUFInfo {
                        tokenizer,
                        bos,
                        eos,
                        unk: _,
                        context_length: _,
                        chat_template,
                    } = get_gguf_info(&content).unwrap();
                    let chat_template = if matches!(&model, LLMModel::Qwen4(_)) {
                        Some(QWEN4_FALLBACK_CHAT_TEMPLATE.to_string())
                    } else {
                        chat_template
                    };
                    (
                        tokenizer,
                        chat_template,
                        bos,
                        eos,
                    )
                } else {
                    panic!("Missing tokenizer file!");
                };

                if rank == 0 && global_rank == 0 {
                    if chat_template.is_some() {
                        info!("Chat Template {} \n", chat_template.as_ref().unwrap());
                    } else {
                        info!("Warning: Missing tokenizer_config.json \n Warning: Chat Template not found, use built-in template which may not correct!");
                    }
                    info!("{:?}", pipeline_config);
                }

                let mut stop_token_ids = Vec::<u32>::new();
                if let Some(eos_token_id) = &config.eos_token_id {
                    match eos_token_id {
                        TokenID(Either::Left(eos_token)) => {
                            if let Some(tk) = eos_token {
                                stop_token_ids.push(*tk);
                            }
                        }
                        TokenID(Either::Right(eos_token_list)) => {
                            if let Some(tks) = eos_token_list {
                                stop_token_ids.extend(tks)
                            }
                        }
                    }
                }
                if matches!(&model, LLMModel::MuseGlimmer(_)) {
                    if let Some(eot) = tokenizer.token_to_id("<|eot|>") {
                        stop_token_ids.push(eot);
                    }
                }
                //custom stop tokens
                if let Some(custom_stop) = &config.custom_stop_tokens {
                    for stop in custom_stop {
                        if let Some(token) = tokenizer.get_vocab(true).get(stop).copied() {
                            stop_token_ids.push(token)
                        };
                    }
                }

                if let Some(eos) = &eos_token {
                    if let Some(token) = tokenizer.get_vocab(true).get(eos).copied() {
                        if !stop_token_ids.contains(&token) {
                            stop_token_ids.push(token)
                        }
                    };
                }

                if let Some(template) = chat_template.as_ref() {
                    if template.contains("<|eom_id|>") {
                        tracing::warn!("custom stop token <|eom_id|> in chat template");
                        stop_token_ids.push(128008);
                    }
                    if template.contains("<|eot_id|>") {
                        tracing::warn!("custom stop token <|eot_id|> in chat template");
                        stop_token_ids.push(128009);
                    }
                    if template.contains("<|end|>") {
                        tracing::warn!("custom stop token <|end|> in chat template");
                        if let Some(token) = tokenizer.get_vocab(true).get("<|end|>").copied() {
                            stop_token_ids.push(token);
                        }
                    }
                }

                if stop_token_ids.is_empty() {
                    //if no eos_token defined in the config, use default
                    if let Some(token) = tokenizer.get_vocab(true).get("<|endoftext|>").copied() {
                        stop_token_ids.push(token);
                    }
                    if let Some(token) = tokenizer.get_vocab(true).get("<|end|>").copied() {
                        stop_token_ids.push(token);
                    } else if stop_token_ids.is_empty() {
                        let token = tokenizer.token_to_id(EOS_TOKEN).unwrap_or(0);
                        stop_token_ids.push(token);
                    }
                }
                tracing::warn!("stop_token_ids {:?}", stop_token_ids);

                let conversation = DefaultConversation::new(
                    config.architectures.as_ref().unwrap()[0].clone(),
                    chat_template.clone(),
                    Vec::default(),
                    sep_style.clone(),
                    bos_token.clone(),
                    eos_token.clone(),
                    ("user".to_string(), "assistant".to_string()),
                    DefaultConversationSeparators {
                        sep: " ".to_string(),
                        sep2: Some(" </s></s>".to_string()),
                    },
                );

                Box::new(DefaultPipeline::new(
                        model,
                        tokenizer,
                        logits_processor,
                        &config,
                        conversation,
                        dtype,
                        &devices[rank],
                        stop_token_ids,
                        rank,
                        public_model_name.clone(),
                        self.model_id.clone(),
                        self.enforce_parser.clone(),
                        kv_cache_dtype,
                        pipeline_num_shards,
                        mtp_head,
                        self.mtp_num_speculative.unwrap_or(0),
                        dflash_drafter,
                        #[cfg(all(feature = "cuda", feature = "graph"))]
                        block_size,
                        #[cfg(all(feature = "cuda", feature = "graph"))]
                        max_num_seqs,
                    ).unwrap()
                )
            })
            .collect();

        Ok((pipelines, pipeline_config))
    }
}

impl DefaultPipeline {
    fn output_contains_tool_call_start(&self, seq: &Arc<Sequence>) -> bool {
        if !self.tool_call_start_token_ids.is_empty() {
            return seq
                .deref()
                .get_output_tokens()
                .iter()
                .any(|logprob| self.tool_call_start_token_ids.contains(&logprob.token));
        }
        if self.tool_config.start_token_str.is_empty() {
            return false;
        }

        let mut generated = String::new();
        for logprob in seq.deref().get_output_tokens() {
            generated.push_str(&logprob.bytes);
        }
        generated.contains(&self.tool_config.start_token_str)
    }

    fn is_nested_tool_call_start(&self, seq: &Arc<Sequence>, next_token: u32, text: &str) -> bool {
        let next_is_start = if !self.tool_call_start_token_ids.is_empty() {
            self.tool_call_start_token_ids.contains(&next_token)
        } else {
            !self.tool_config.start_token_str.is_empty()
                && text.contains(&self.tool_config.start_token_str)
        };

        next_is_start && self.output_contains_tool_call_start(seq)
    }

    pub fn new(
        model: LLMModel,
        tokenizer: Tokenizer,
        logits_processor: LogitsProcessor,
        config: &Config,
        conversation: DefaultConversation,
        dtype: DType,
        device: &Device,
        stop_token_ids: Vec<u32>,
        rank: usize,
        model_name: Option<String>,
        tool_parser_model_id: Option<String>,
        enforce_parser: Option<String>,
        _kv_cache_dtype: DType,
        _num_shards: usize,
        mtp_head: Option<Arc<Qwen3_5MtpHead>>,
        mtp_num_speculative: usize,
        dflash_drafter: Option<Arc<DFlashDrafter>>,
        #[cfg(all(feature = "cuda", feature = "graph"))] block_size: usize,
        #[cfg(all(feature = "cuda", feature = "graph"))] max_num_seqs: usize,
    ) -> Result<Self> {
        #[cfg(all(feature = "cuda", feature = "graph"))]
        let wrapper = crate::graph_model_wrapper!(
            model,
            device,
            Llama,
            LLaMa4,
            Phi2,
            Phi4,
            Qwen,
            Qwen3MoE,
            Qwen3_5,
            Qwen3_5MoE,
            Gemma,
            Gemma3,
            Gemma4,
            MiniMax,
            Mistral,
            Yi,
            StableLM,
            GLM4,
            GLM4MoeLite,
            DeepSeek,
            DeepSeekV4,
            GLM5,
            LlamaGGUF,
            Phi3GGUF,
            QWenGGUF,
            QWenGGUFMoE,
            QWen3_5GGUF,
            QWen3_5GGUFMoE,
            GLM4GGUF,
            GLM5GGUF,
            DeepSeekGGUF,
        );
        #[cfg(all(feature = "cuda", feature = "graph", feature = "flashinfer"))]
        let skip_flashinfer = !config.uses_flashinfer(_num_shards);

        #[cfg(all(feature = "cuda", feature = "graph", feature = "flashinfer"))]
        let flashinfer_kv_params = if skip_flashinfer {
            if config.kvcache_dtype.is_turboquant() {
                tracing::info!(
                    "Use native flash backend ({:?} kvcache, flashinfer disabled)",
                    config.kvcache_dtype
                );
            }
            None
        } else if config.is_mla() {
            Some(FlashInferKvParams {
                sliding_window: config.sliding_window,
                kv_dtype: _kv_cache_dtype,
                out_dtype: dtype,
                page_size: block_size,
                num_kv_heads: 1,
                head_dim: config.mla_kv_lora_rank(),
                num_qo_heads: config.num_attention_heads,
            })
        } else {
            Some(FlashInferKvParams {
                sliding_window: config.sliding_window,
                kv_dtype: _kv_cache_dtype,
                out_dtype: dtype,
                page_size: block_size,
                num_kv_heads: (config
                    .num_key_value_heads
                    .unwrap_or(config.num_attention_heads)
                    / _num_shards.max(1))
                .max(1),
                head_dim: config.k_head_dim(),
                num_qo_heads: config.num_attention_heads / _num_shards,
            })
        };

        let tool_model_type = tool_model_type_for(&model);
        let mut tool_config = ToolConfig::for_model_type(&tool_model_type);
        tool_config.validate_with_tokenizer(&tokenizer, &tool_model_type);
        let tool_call_start_token_ids = tool_config.tool_call_start_ids(&tokenizer);
        let tool_call_end_token_ids = tool_config.tool_call_end_ids(&tokenizer);
        let json_end_token_id = tokenizer
            .encode("}", false)
            .ok()
            .and_then(|tokens| tokens.get_ids().last().copied());
        let tool_call_regex =
            Regex::new(r#"(?s)\{\s*"name"\s*:.*"arguments"\s*:.*\}\s*$"#).unwrap();
        let pipeline_name = if let Some(name) = model_name {
            name
        } else {
            config.architectures.as_ref().unwrap()[0].clone()
        };
        let tool_parser_model_id = tool_parser_model_id.unwrap_or_else(|| pipeline_name.clone());
        let tool_markers = [
            tool_config.start_token_str.as_str(),
            tool_config.end_token_str.as_str(),
        ];
        let image_config = match &model {
            // The text decoder can come from a conditional-generation export.
            LLMModel::Qwen3_5(_) | LLMModel::Qwen3_5MoE(_) => None,
            _ => get_image_config(config)?,
        };
        let mut conversation = conversation;
        conversation.set_escape_tokens(DefaultConversation::collect_escape_tokens(
            &tokenizer,
            &tool_markers,
        ));
        conversation.set_preserve_tokens(
            image_config
                .as_ref()
                .map(|cfg| cfg.prompt_marker_tokens())
                .unwrap_or_default(),
        );
        Ok(Self {
            model,
            tokenizer,
            logits_processor,
            conversation,
            name: pipeline_name,
            dtype,
            device: device.clone(),
            stop_token_ids,
            rank,
            stream_decoders: RwLock::new(HashMap::new()),
            tool_call_start_token_ids,
            tool_call_end_token_ids,
            json_end_token_id,
            tool_call_regex,
            tool_config,
            tool_model_type,
            tool_parser_model_id,
            enforce_parser,
            image_config,
            mtp_head,
            mtp_num_speculative,
            dflash_drafter,
            #[cfg(all(feature = "cuda", feature = "graph"))]
            capturer: GraphCapturer::new(
                wrapper,
                max_num_seqs,
                config.max_seq_len,
                block_size,
                config.hidden_size,
                config.is_mla(),
                #[cfg(feature = "flashinfer")]
                &flashinfer_kv_params,
            ),
        })
    }

    pub fn forward(
        &self,
        input_tokens: Tensor,
        input_positions: &Tensor,
        kv_cache: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        images: Option<&crate::openai::multimodal::ImageData>,
    ) -> Result<Tensor> {
        // MTP/DFlash verification uses the prefill-shaped path for both the
        // hybrid GDN transition and quantized projection kernels.  This is
        // also the mode used while capturing the corresponding CUDA graph.
        let _fp8_linear_prefill_guard = set_linear_is_prefill(input_metadata.is_prefill);
        #[cfg(all(feature = "cuda", feature = "graph"))]
        if !input_metadata.is_prefill {
            let input_batch = input_tokens.dim(0)?;
            let require_exact_graph = input_metadata.mamba_slot_mapping.is_some();
            let can_replay = if require_exact_graph {
                self.capturer.is_exact_captured(input_batch)
            } else {
                self.capturer.is_captured(input_batch)
            };
            if can_replay {
                if let LLMModel::Qwen4(model) = &self.model {
                    let token_ids = input_tokens.to_vec1::<u32>()?;
                    let positions = input_positions.to_vec1::<i64>()?;
                    let sequence_ids = input_metadata.sequence_ids.as_ref().ok_or_else(|| {
                        candle_core::Error::Msg("Qwen4 graph replay requires sequence ids".into())
                    })?;
                    model.prepare_graph_ple_inputs(&token_ids, &positions, sequence_ids)?;
                }
                return match &self.model {
                    LLMModel::Qwen3_5(model) => {
                        let _guard = model.lock_mamba_cache_for_graph();
                        self.capturer
                            .replay(&input_tokens, &input_positions, &input_metadata)
                    }
                    LLMModel::Qwen3_5MoE(model) => {
                        let _guard = model.lock_mamba_cache_for_graph();
                        self.capturer
                            .replay(&input_tokens, &input_positions, &input_metadata)
                    }
                    LLMModel::Qwen4(model) => {
                        let _guard = model.lock_mamba_cache_for_graph();
                        self.capturer
                            .replay(&input_tokens, &input_positions, &input_metadata)
                    }
                    LLMModel::Qwen3VL(model) => {
                        if let Some(_guard) = model.lock_mamba_cache_for_graph() {
                            self.capturer
                                .replay(&input_tokens, &input_positions, &input_metadata)
                        } else {
                            self.capturer
                                .replay(&input_tokens, &input_positions, &input_metadata)
                        }
                    }
                    LLMModel::QWen3_5GGUF(model) => {
                        let _guard = model.lock_mamba_cache_for_graph();
                        self.capturer
                            .replay(&input_tokens, &input_positions, &input_metadata)
                    }
                    LLMModel::QWen3_5GGUFMoE(model) => {
                        let _guard = model.lock_mamba_cache_for_graph();
                        self.capturer
                            .replay(&input_tokens, &input_positions, &input_metadata)
                    }
                    _ => self
                        .capturer
                        .replay(&input_tokens, &input_positions, &input_metadata),
                };
            }
        }

        match &self.model {
            LLMModel::Llama(llama) => {
                llama.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::LLaMa4(m) => {
                m.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Phi2(phi) => {
                phi.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Phi4(phi) => {
                phi.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3MoE(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3_5(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::HyV4Flash(model) => model.forward(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                images,
            ),
            LLMModel::MuseGlimmer(model) => model.forward(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                images,
            ),
            LLMModel::DeepSeekV4(model) => {
                model.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen4(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3_5MoE(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3VL(qwen) => qwen.forward(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                images,
            ),
            LLMModel::Gemma(gemma) => {
                gemma.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Gemma3(gemma3) => {
                gemma3.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Gemma3VL(gemma3) => gemma3.forward(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                images,
            ),
            LLMModel::Gemma4(gemma4) => {
                gemma4.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::MiniMax(m) => {
                m.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Mistral(mistral) => {
                mistral.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Mistral3VL(mistral) => mistral.forward(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                images,
            ),
            LLMModel::Yi(yi) => {
                yi.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::StableLM(stablelm) => {
                stablelm.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM4(glm4) => {
                glm4.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM4MoeLite(m) => {
                m.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::DeepSeek(deepseek) => {
                deepseek.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM5(m) => {
                m.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Phi3GGUF(phi3) => {
                phi3.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::LlamaGGUF(llama) => {
                llama.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWenGGUF(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWenGGUFMoE(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWen3_5GGUF(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWen3_5GGUFMoE(qwen) => {
                qwen.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM4GGUF(glm4) => {
                glm4.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM5GGUF(m) | LLMModel::DeepSeekGGUF(m) => {
                m.forward(&input_tokens, input_positions, kv_cache, input_metadata)
            }
        }
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp_head.is_some() && self.mtp_num_speculative > 0
    }

    pub(crate) fn uses_existing_anchor(&self) -> bool {
        self.has_dflash() && (self.device.is_metal() || matches!(self.model, LLMModel::Qwen4(_)))
    }

    pub(crate) fn verify_existing_anchor(
        &self,
        seq_id: usize,
        start: usize,
        ids: &[u32],
        positions: &Tensor,
        metadata: &InputMetadata,
        kv: Option<&Vec<(Tensor, Tensor)>>,
    ) -> Result<(Tensor, Tensor)> {
        let draft = self
            .dflash_drafter
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("Missing DFlash2 drafter"))?;
        #[cfg(all(feature = "cuda", feature = "graph"))]
        if self.is_mtp_graph_captured(ids.len()) {
            if let LLMModel::Qwen4(model) = &self.model {
                model.prepare_verify_graph(seq_id, ids, start)?;
            }
        }
        #[cfg(not(all(feature = "cuda", feature = "graph")))]
        let _ = (seq_id, start);
        let _mode = set_linear_is_prefill(true);
        let (logits, taps) = self.forward_dflash_verify(
            Tensor::new(ids, self.device())?,
            positions,
            kv,
            metadata,
            draft.target_layer_ids(),
        )?;
        Ok((logits, draft.project_layer_hiddens(&taps)?))
    }

    pub(crate) fn commit_dflash_block(
        &self,
        seq_id: usize,
        projected: &Tensor,
        accepted: usize,
    ) -> Result<()> {
        let keep = accepted + 1;
        let width = projected.dim(0)?;
        if keep < width {
            if !self.mtp_rollback_mamba(seq_id, keep)? {
                candle_core::bail!("Cannot roll back DFlash2 sequence {seq_id}");
            }
        } else if keep > width {
            candle_core::bail!("DFlash2 acceptance exceeded verification width");
        }
        #[cfg(all(feature = "cuda", feature = "graph"))]
        if keep == width && self.is_mtp_graph_captured(width) {
            if let LLMModel::Qwen4(model) = &self.model {
                model.commit_graph_ple(seq_id, keep)?;
            }
        }
        self.dflash_drafter
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("Missing DFlash2 drafter"))?
            .append_verified_context(seq_id, projected, accepted)
    }

    pub(crate) fn sample_verified_block(
        &self,
        logits: &Tensor,
        group: &SequenceGroup,
        draft: &[u32],
    ) -> Result<crate::openai::models::qwen3_5_mtp::MtpVerifyResult> {
        let p = &group.sampling_params;
        let strategy = if p.temperature.is_some() {
            LogitsProcessor::get_strategy(p.temperature, p.top_k, p.top_p, p.min_p)
        } else {
            self.logits_processor.sampling.clone()
        };
        let sampled = self
            .logits_processor
            .sample_batch(logits, &vec![strategy; logits.dim(0)?])?;
        crate::openai::models::qwen3_5_mtp::verify_sampled_block(&sampled, draft)
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash_drafter.is_some()
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub fn is_mtp_graph_captured(&self, verify_len: usize) -> bool {
        self.capturer.is_mtp_captured(verify_len)
    }

    pub fn preallocate_dflash_verify_buffers(
        &self,
        target_layer_ids: &[usize],
        max_verify_len: usize,
    ) -> Result<()> {
        match &self.model {
            #[cfg(not(all(feature = "cuda", feature = "graph")))]
            LLMModel::Qwen4(_) => Ok(()),
            #[cfg(all(feature = "cuda", feature = "graph"))]
            LLMModel::Qwen4(model) => {
                model.allocate_verify_taps(target_layer_ids, max_verify_len)?;
                Ok(())
            }

            LLMModel::Qwen3_5(model) => {
                model.preallocate_dflash_verify_buffers(target_layer_ids, max_verify_len)
            }
            LLMModel::Qwen3_5MoE(model) => {
                model.preallocate_dflash_verify_buffers(target_layer_ids, max_verify_len)
            }
            LLMModel::Qwen3VL(model) => {
                model.preallocate_dflash_verify_buffers(target_layer_ids, max_verify_len)
            }
            _ => candle_core::bail!("DFlash2 requires a Qwen4 or Qwen3.5-family target model"),
        }
    }

    pub fn take_dflash_verify_hiddens(&self, num_tokens: usize) -> Option<Vec<Tensor>> {
        match &self.model {
            #[cfg(all(feature = "cuda", feature = "graph"))]
            LLMModel::Qwen4(model) => model.verify_hiddens(num_tokens).ok(),

            LLMModel::Qwen3_5(model) => model.take_dflash_verify_hiddens(num_tokens),
            LLMModel::Qwen3_5MoE(model) => model.take_dflash_verify_hiddens(num_tokens),
            LLMModel::Qwen3VL(model) => model.take_dflash_verify_hiddens(num_tokens),
            _ => None,
        }
    }

    pub fn forward_collecting_layers(
        &self,
        input_tokens: Tensor,
        input_positions: &Tensor,
        kv_cache: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        target_layer_ids: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>)> {
        // Keep eager DFlash verification in the same prefill kernel mode as
        // its GDN transition and CUDA-graph capture path.
        let _fp8_linear_prefill_guard = set_linear_is_prefill(input_metadata.is_prefill);
        match &self.model {
            LLMModel::Qwen4(model) => model.forward_collecting_layers(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                false,
                target_layer_ids,
            ),

            LLMModel::Qwen3_5(model) => model.forward_collecting_layers(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                target_layer_ids,
            ),
            LLMModel::Qwen3_5MoE(model) => model.forward_collecting_layers(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                target_layer_ids,
            ),
            LLMModel::Qwen3VL(model) => model.forward_collecting_layers(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                target_layer_ids,
            ),
            _ => candle_core::bail!("DFlash2 requires a Qwen4 or Qwen3.5-family target model"),
        }
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub fn replay_mtp_graph(
        &self,
        input_tokens: &Tensor,
        input_positions: &Tensor,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        // The graph replay mutates the hybrid model's recurrent state.  Keep
        // the write lock for the whole replay so the graph cannot race with
        // cache readers or with a state rollback.  This is the same ownership
        // rule as ordinary decode graph replay in `forward`.
        let _prefill_guard = set_linear_is_prefill(true);
        match &self.model {
            LLMModel::Qwen4(model) => {
                let _guard = model.lock_mamba_cache_for_graph();
                self.capturer
                    .replay_mtp(input_tokens, input_positions, input_metadata)
            }

            LLMModel::Qwen3_5(model) => {
                let _mamba_guard = model.lock_mamba_cache_for_graph();
                self.capturer
                    .replay_mtp(input_tokens, input_positions, input_metadata)
            }
            LLMModel::Qwen3_5MoE(model) => {
                let _mamba_guard = model.lock_mamba_cache_for_graph();
                self.capturer
                    .replay_mtp(input_tokens, input_positions, input_metadata)
            }
            LLMModel::QWen3_5GGUF(model) => {
                let _mamba_guard = model.lock_mamba_cache_for_graph();
                self.capturer
                    .replay_mtp(input_tokens, input_positions, input_metadata)
            }
            LLMModel::QWen3_5GGUFMoE(model) => {
                let _mamba_guard = model.lock_mamba_cache_for_graph();
                self.capturer
                    .replay_mtp(input_tokens, input_positions, input_metadata)
            }
            LLMModel::Qwen3VL(model) => {
                if let Some(_mamba_guard) = model.lock_mamba_cache_for_graph() {
                    self.capturer
                        .replay_mtp(input_tokens, input_positions, input_metadata)
                } else {
                    self.capturer
                        .replay_mtp(input_tokens, input_positions, input_metadata)
                }
            }
            _ => candle_core::bail!("MTP graph requires a Qwen3.5-family target model"),
        }
    }

    pub fn forward_dflash_verify(
        &self,
        input_tokens: Tensor,
        input_positions: &Tensor,
        kv_cache: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
        target_layer_ids: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>)> {
        #[cfg(all(feature = "cuda", feature = "graph"))]
        if self.capturer.is_mtp_captured(input_tokens.dim(0)?) {
            let logits = self.replay_mtp_graph(&input_tokens, input_positions, input_metadata)?;
            let layer_hiddens = self
                .take_dflash_verify_hiddens(input_tokens.dim(0)?)
                .ok_or_else(|| {
                    candle_core::Error::msg(
                        "DFlash2 verify graph did not produce intermediate layer hiddens",
                    )
                })?;
            return Ok((logits, layer_hiddens));
        }

        self.forward_collecting_layers(
            input_tokens,
            input_positions,
            kv_cache,
            input_metadata,
            target_layer_ids,
        )
    }

    pub fn dflash_draft_tokens(
        &self,
        seq_id: usize,
        target_hidden: &Tensor,
        anchor_token: u32,
    ) -> Result<Vec<u32>> {
        let drafter = self
            .dflash_drafter
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("DFlash2 drafter is not loaded"))?
            .clone();
        let embed_fn = |draft_tokens: &Tensor| -> Result<Tensor> {
            match &self.model {
                LLMModel::Qwen3_5(model) => model.embed_forward(draft_tokens),
                LLMModel::Qwen3_5MoE(model) => model.embed_forward(draft_tokens),
                LLMModel::Qwen4(model) => model.embed_forward(draft_tokens),
                LLMModel::Qwen3VL(model) => model.embed_forward(draft_tokens),
                _ => candle_core::bail!("DFlash2 supports Qwen4 and Qwen3.5-family target models"),
            }
        };
        let lm_head_fn = |hidden: &Tensor| -> Result<Tensor> {
            match &self.model {
                LLMModel::Qwen3_5(model) => model.forward_lm_head(hidden),
                LLMModel::Qwen3_5MoE(model) => model.forward_lm_head(hidden),
                LLMModel::Qwen4(model) => model.forward_lm_head(hidden),
                LLMModel::Qwen3VL(model) => model.forward_lm_head(hidden),
                _ => candle_core::bail!("DFlash2 supports Qwen4 and Qwen3.5-family target models"),
            }
        };
        drafter.draft_tokens_for_seq(
            Some(seq_id),
            target_hidden,
            &embed_fn,
            &lm_head_fn,
            anchor_token,
        )
    }

    pub fn preallocate_mtp_hidden_buffer(&self, max_batch_size: usize) -> Result<()> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.preallocate_mtp_hidden_buffer(max_batch_size),
            LLMModel::Qwen3_5MoE(model) => model.preallocate_mtp_hidden_buffer(max_batch_size),
            LLMModel::QWen3_5GGUF(model) => model.preallocate_mtp_hidden_buffer(max_batch_size),
            LLMModel::QWen3_5GGUFMoE(model) => model.preallocate_mtp_hidden_buffer(max_batch_size),
            LLMModel::Qwen3VL(model) => model.preallocate_mtp_hidden_buffer(max_batch_size),
            _ => Ok(()),
        }
    }

    pub fn take_last_hidden_for_mtp(&self) -> Option<Tensor> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.take_last_hidden_for_mtp(),
            LLMModel::Qwen3_5MoE(model) => model.take_last_hidden_for_mtp(),
            LLMModel::QWen3_5GGUF(model) => model.take_last_hidden_for_mtp(),
            LLMModel::QWen3_5GGUFMoE(model) => model.take_last_hidden_for_mtp(),
            LLMModel::Qwen3VL(model) => model.take_last_hidden_for_mtp(),
            _ => None,
        }
    }

    pub fn forward_with_hidden(
        &self,
        input_tokens: Tensor,
        input_positions: &Tensor,
        kv_cache: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<(Tensor, Tensor)> {
        let _fp8_linear_prefill_guard = set_linear_is_prefill(input_metadata.is_prefill);
        match &self.model {
            LLMModel::Qwen3_5(model) => {
                model.forward_with_hidden(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3_5MoE(model) => {
                model.forward_with_hidden(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3VL(model) => {
                model.forward_with_hidden(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            _ => candle_core::bail!("MTP requires Qwen3.5 model support"),
        }
    }

    pub fn mtp_embed_weight(&self) -> Result<Tensor> {
        match &self.model {
            LLMModel::Qwen3_5(model) => Ok(model.embed_weight().clone()),
            LLMModel::Qwen3_5MoE(model) => Ok(model.embed_weight().clone()),
            LLMModel::QWen3_5GGUF(model) => Ok(model.embed_weight().clone()),
            LLMModel::QWen3_5GGUFMoE(model) => Ok(model.embed_weight().clone()),
            LLMModel::Qwen3VL(model) => model.embed_weight(),
            _ => candle_core::bail!("MTP requires Qwen3.5 embedding weights"),
        }
    }

    pub fn mtp_forward_lm_head(&self, hidden: &Tensor) -> Result<Tensor> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.forward_lm_head(hidden),
            LLMModel::Qwen3_5MoE(model) => model.forward_lm_head(hidden),
            LLMModel::QWen3_5GGUF(model) => model.forward_lm_head(hidden),
            LLMModel::QWen3_5GGUFMoE(model) => model.forward_lm_head(hidden),
            LLMModel::Qwen3VL(model) => model.forward_lm_head(hidden),
            _ => candle_core::bail!("MTP requires Qwen3.5 lm_head"),
        }
    }

    pub fn mtp_rollback_mamba(&self, seq_id: usize, keep_tokens: usize) -> Result<bool> {
        match &self.model {
            LLMModel::Qwen4(model) => model.mtp_rollback_mamba(seq_id, keep_tokens),

            LLMModel::Qwen3_5(model) => model.mtp_rollback_mamba(seq_id, keep_tokens),
            LLMModel::Qwen3_5MoE(model) => model.mtp_rollback_mamba(seq_id, keep_tokens),
            LLMModel::QWen3_5GGUF(model) => model.mtp_rollback_mamba(seq_id, keep_tokens),
            LLMModel::QWen3_5GGUFMoE(model) => model.mtp_rollback_mamba(seq_id, keep_tokens),
            LLMModel::Qwen3VL(model) => model.mtp_rollback_mamba(seq_id, keep_tokens),
            _ => Ok(false),
        }
    }

    pub fn forward_embedding(
        &self,
        input_tokens: Tensor,
        input_positions: &Tensor,
        kv_cache: Option<&Vec<(Tensor, Tensor)>>,
        input_metadata: &InputMetadata,
    ) -> Result<Tensor> {
        let _fp8_linear_prefill_guard = set_linear_is_prefill(input_metadata.is_prefill);
        match &self.model {
            LLMModel::Llama(llama) => {
                llama.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::LLaMa4(m) => {
                m.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::MiniMax(m) => {
                m.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Mistral(mistral) => {
                mistral.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Phi4(phi) => {
                phi.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Gemma(gemma) => {
                gemma.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Gemma3(gemma3) => {
                gemma3.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Gemma3VL(gemma3) => gemma3.forward_embedding(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                None,
            ),
            LLMModel::Gemma4(gemma4) => {
                gemma4.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen(qwen) => {
                qwen.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3MoE(qwen3_moe) => qwen3_moe.forward_embedding(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
            ),
            LLMModel::Qwen3_5(qwen3_5) => {
                qwen3_5.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::HyV4Flash(model) => model.forward_embedding(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                None,
            ),
            LLMModel::MuseGlimmer(model) => model.forward_embedding(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
                None,
            ),
            LLMModel::DeepSeekV4(model) => {
                model.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen4(qwen4) => {
                qwen4.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Qwen3_5MoE(qwen3_5_moe) => qwen3_5_moe.forward_embedding(
                &input_tokens,
                input_positions,
                kv_cache,
                input_metadata,
            ),
            LLMModel::LlamaGGUF(llama) => {
                llama.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Phi3GGUF(phi3) => {
                phi3.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWenGGUF(qwen) => {
                qwen.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWenGGUFMoE(qwen_moe) => {
                qwen_moe.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWen3_5GGUF(qwen) => {
                qwen.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::QWen3_5GGUFMoE(qwen) => {
                qwen.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM4GGUF(glm4) => {
                glm4.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM5GGUF(m) | LLMModel::DeepSeekGGUF(m) => {
                m.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM4MoeLite(m) => {
                m.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::GLM5(m) => {
                m.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            LLMModel::Yi(yi) => {
                yi.forward_embedding(&input_tokens, input_positions, kv_cache, input_metadata)
            }
            _ => candle_core::bail!("Model not supported for embedding!"),
        }
    }

    pub fn sample(
        &mut self,
        logits: &Tensor,
        groups: &VecDeque<Arc<SequenceGroup>>,
    ) -> Result<Vec<TokenOrFinishReason>> {
        let strategies: Vec<_> = groups
            .iter()
            .map(|group| {
                let p = &group.sampling_params;
                if p.temperature.is_some() {
                    LogitsProcessor::get_strategy(p.temperature, p.top_k, p.top_p, p.min_p)
                } else {
                    self.logits_processor.sampling.clone()
                }
            })
            .collect();

        let penalties = |group: &SequenceGroup| {
            let p = &group.sampling_params;
            p.frequency_penalty != 0. || p.presence_penalty != 0.
        };
        let logits = if groups.iter().any(|g| penalties(g)) {
            let history = groups
                .iter()
                .map(|g| {
                    if penalties(g) {
                        let seq = g.get_seqs().values().next().unwrap();
                        seq.deref()
                            .penalty_context(g.sampling_params.repeat_last_n.unwrap_or(128))
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            self.logits_processor.apply_batch_repeat_penalty(
                logits,
                groups
                    .iter()
                    .map(|g| g.sampling_params.frequency_penalty)
                    .collect(),
                groups
                    .iter()
                    .map(|g| g.sampling_params.presence_penalty)
                    .collect(),
                history,
            )?
        } else {
            logits.clone()
        };

        let next_tokens = self.logits_processor.sample_batch(&logits, &strategies)?;
        let mut results = Vec::with_capacity(groups.len());
        for (group, next_token) in groups.iter().zip(next_tokens) {
            results.push(self.token_to_result(group, next_token, 0, true)?);
        }
        Ok(results)
    }

    fn token_to_result(
        &self,
        group: &SequenceGroup,
        next_token: u32,
        offset: usize,
        check_tools: bool,
    ) -> Result<TokenOrFinishReason> {
        let seq = group.get_seqs().values().next().unwrap();
        let generated = {
            let seq = seq.deref();
            seq.get_len() - seq.get_prompt_len() + offset
        };
        if generated >= group.sampling_params.max_tokens {
            return Ok(Right("length".to_string()));
        }
        let text = self
            .stream_decoders
            .write()
            .entry(group.group_id)
            .or_insert_with(|| super::StreamDecoder {
                recipient: matches!(&self.model, LLMModel::MuseGlimmer(_)).then(Default::default),
                ..Default::default()
            })
            .step(&self.tokenizer, next_token)?
            .unwrap_or_default();
        let custom_stop_token_match = match &group.sampling_params.stop {
            Some(StopTokens::Multi(v)) => v.iter().any(|s| s == text.trim()),
            Some(StopTokens::Single(v)) => v == text.trim(),
            _ => false,
        };
        if check_tools && group.sampling_params.mcp_mode.is_some() {
            if self.tool_call_end_token_ids.contains(&next_token) {
                if !self.tool_call_start_token_ids.is_empty() {
                    let has_start = self.output_contains_tool_call_start(seq);
                    if !has_start {
                        return Ok(Left(Logprobs {
                            token: next_token,
                            logprob: 0.0,
                            top_logprobs: Vec::<TopLogprob>::new(),
                            bytes: text,
                        }));
                    }
                }
                let finish_logprobs = Logprobs {
                    token: next_token,
                    logprob: 0.0,
                    top_logprobs: Vec::<TopLogprob>::new(),
                    bytes: text,
                };
                seq.deref_mut().deref_mut().pending_finish_logprobs = Some(finish_logprobs);
                return Ok(Right("tool_calls".to_string()));
            }
            if self.is_nested_tool_call_start(seq, next_token, &text) {
                warn!(
                            "Nested tool-call start marker detected for request {}; finishing current tool call early",
                            group.request_id
                        );
                let finish_logprobs = Logprobs {
                    token: next_token,
                    logprob: 0.0,
                    top_logprobs: Vec::<TopLogprob>::new(),
                    bytes: text,
                };
                seq.deref_mut().deref_mut().pending_finish_logprobs = Some(finish_logprobs);
                return Ok(Right("tool_calls".to_string()));
            }
            if self.tool_call_end_token_ids.is_empty() && self.json_end_token_id == Some(next_token)
            {
                let mut output_tokens: Vec<u32> = seq
                    .deref()
                    .get_output_tokens()
                    .iter()
                    .map(|logprob| logprob.token)
                    .collect();
                output_tokens.push(next_token);
                if let Ok(decoded) = self.tokenizer.decode(&output_tokens, true) {
                    if self.tool_call_regex.is_match(&decoded) {
                        let finish_logprobs = Logprobs {
                            token: next_token,
                            logprob: 0.0,
                            top_logprobs: Vec::<TopLogprob>::new(),
                            bytes: text,
                        };
                        seq.deref_mut().deref_mut().pending_finish_logprobs = Some(finish_logprobs);
                        return Ok(Right("tool_calls".to_string()));
                    }
                }
            }
        }

        let params = &group.sampling_params;
        if custom_stop_token_match
            || params.stop_token_ids.contains(&(next_token as usize))
            || (!params.ignore_eos && self.stop_token_ids.contains(&next_token))
        {
            Ok(Right("stop".to_string()))
        } else {
            Ok(Left(Logprobs {
                token: next_token,
                logprob: 0.0,
                top_logprobs: Vec::<TopLogprob>::new(),
                bytes: text,
            }))
        }
    }

    pub fn tokens_to_results(
        &self,
        tokens: &[u32],
        groups: &VecDeque<Arc<SequenceGroup>>,
    ) -> Result<Vec<TokenOrFinishReason>> {
        if groups.len() != 1 {
            candle_core::bail!("MTP token conversion supports a single sequence group");
        }
        let group = groups.front().unwrap();
        let mut results = Vec::with_capacity(tokens.len());
        for &next_token in tokens {
            let result = self.token_to_result(group, next_token, results.len(), false)?;
            let finished = result.is_right();
            results.push(result);
            if finished {
                break;
            }
        }
        Ok(results)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn get_conversation(&self) -> DefaultConversation {
        self.conversation.clone()
    }

    pub fn get_model_config(&self) -> Config {
        match &self.model {
            LLMModel::Llama(llama) => llama.get_config().clone(),
            LLMModel::LLaMa4(m) => m.get_config().clone(),
            LLMModel::Phi2(phi) => phi.get_config().clone(),
            LLMModel::Phi4(phi) => phi.get_config().clone(),
            LLMModel::Qwen(qwen) => qwen.get_config().clone(),
            LLMModel::Qwen3MoE(qwen) => qwen.get_config().clone(),
            LLMModel::Qwen3_5(qwen) => qwen.get_config().clone(),
            LLMModel::HyV4Flash(model) => model.config.clone(),
            LLMModel::MuseGlimmer(model) => model.config.clone(),
            LLMModel::DeepSeekV4(model) => model.config.clone(),
            LLMModel::Qwen4(qwen) => qwen.get_config().clone(),
            LLMModel::Qwen3_5MoE(qwen) => qwen.get_config().clone(),
            LLMModel::Qwen3VL(qwen) => qwen.get_config().clone(),
            LLMModel::Gemma(gemma) => gemma.get_config().clone(),
            LLMModel::Gemma3(gemma3) => gemma3.get_config().clone(),
            LLMModel::Gemma3VL(gemma3) => gemma3.get_config().clone(),
            LLMModel::Gemma4(gemma4) => gemma4.get_config().clone(),
            LLMModel::MiniMax(m) => m.get_config().clone(),
            LLMModel::Mistral(mistral) => mistral.get_config().clone(),
            LLMModel::Mistral3VL(mistral) => mistral.get_config().clone(),
            LLMModel::Yi(yi) => yi.get_config().clone(),
            LLMModel::StableLM(stablelm) => stablelm.get_config().clone(),
            LLMModel::GLM4(glm4) => glm4.get_config().clone(),
            LLMModel::GLM4MoeLite(m) => m.get_config().clone(),
            LLMModel::DeepSeek(deepseek) => deepseek.get_config().clone(),
            LLMModel::GLM5(m) => m.get_config().clone(),
            LLMModel::Phi3GGUF(phi3) => phi3.get_config().clone(),
            LLMModel::LlamaGGUF(llama) => llama.get_config().clone(),
            LLMModel::QWenGGUF(qwen) => qwen.get_config().clone(),
            LLMModel::QWenGGUFMoE(qwen) => qwen.get_config().clone(),
            LLMModel::QWen3_5GGUF(qwen) => qwen.get_config().clone(),
            LLMModel::QWen3_5GGUFMoE(qwen) => qwen.get_config().clone(),
            LLMModel::GLM4GGUF(glm4) => glm4.get_config().clone(),
            LLMModel::GLM5GGUF(m) | LLMModel::DeepSeekGGUF(m) => m.get_config().clone(),
        }
    }

    pub fn get_dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn reset_decoder(&mut self) {
        let mut map = self.stream_decoders.write();
        map.clear();
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn release_sequence_state(&self, sequence_id: usize) {
        if let Some(drafter) = &self.dflash_drafter {
            drafter.clear_seq_hidden(sequence_id);
        }
        match &self.model {
            LLMModel::Qwen3_5(model) => model.release_sequence_state(sequence_id),
            LLMModel::DeepSeekV4(model) => model.clear_seq_state(sequence_id),
            LLMModel::Qwen4(model) => model.release_sequence_state(sequence_id),
            LLMModel::Qwen3_5MoE(model) => model.release_sequence_state(sequence_id),
            LLMModel::Qwen3VL(model) => model.release_sequence_state(sequence_id),
            LLMModel::QWen3_5GGUF(model) => model.release_sequence_state(sequence_id),
            LLMModel::QWen3_5GGUFMoE(model) => model.release_sequence_state(sequence_id),
            _ => {}
        }
    }

    pub fn ensure_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.ensure_mamba_slots_for_sequences(sequence_ids),
            LLMModel::Qwen4(model) => model.ensure_mamba_slots_for_sequences(sequence_ids),
            LLMModel::Qwen3_5MoE(model) => model.ensure_mamba_slots_for_sequences(sequence_ids),
            LLMModel::Qwen3VL(model) => model.ensure_mamba_slots_for_sequences(sequence_ids),
            LLMModel::QWen3_5GGUF(model) => model.ensure_mamba_slots_for_sequences(sequence_ids),
            LLMModel::QWen3_5GGUFMoE(model) => model.ensure_mamba_slots_for_sequences(sequence_ids),
            _ => Ok(vec![]),
        }
    }

    pub fn get_mamba_slots_for_sequences(&self, sequence_ids: &[usize]) -> Result<Vec<usize>> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.get_mamba_slots_for_sequences(sequence_ids),
            LLMModel::Qwen4(model) => model.get_mamba_slots_for_sequences(sequence_ids),
            LLMModel::Qwen3_5MoE(model) => model.get_mamba_slots_for_sequences(sequence_ids),
            LLMModel::Qwen3VL(model) => model.get_mamba_slots_for_sequences(sequence_ids),
            LLMModel::QWen3_5GGUF(model) => model.get_mamba_slots_for_sequences(sequence_ids),
            LLMModel::QWen3_5GGUFMoE(model) => model.get_mamba_slots_for_sequences(sequence_ids),
            _ => Ok(vec![]),
        }
    }

    pub fn has_mamba_slot_for_sequence(&self, sequence_id: usize) -> bool {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.has_mamba_slot_for_sequence(sequence_id),
            LLMModel::Qwen4(model) => model.has_mamba_slot_for_sequence(sequence_id),
            LLMModel::Qwen3_5MoE(model) => model.has_mamba_slot_for_sequence(sequence_id),
            LLMModel::Qwen3VL(model) => model.has_mamba_slot_for_sequence(sequence_id),
            LLMModel::QWen3_5GGUF(model) => model.has_mamba_slot_for_sequence(sequence_id),
            LLMModel::QWen3_5GGUFMoE(model) => model.has_mamba_slot_for_sequence(sequence_id),
            _ => false,
        }
    }

    pub fn preallocate_mamba_cache(&self, max_num_seqs: usize) -> Result<()> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.preallocate_mamba_cache(max_num_seqs),
            LLMModel::Qwen4(model) => model.preallocate_mamba_cache(max_num_seqs),
            LLMModel::Qwen3_5MoE(model) => model.preallocate_mamba_cache(max_num_seqs),
            LLMModel::Qwen3VL(model) => model.preallocate_mamba_cache(max_num_seqs),
            LLMModel::QWen3_5GGUF(model) => model.preallocate_mamba_cache(max_num_seqs),
            LLMModel::QWen3_5GGUFMoE(model) => model.preallocate_mamba_cache(max_num_seqs),
            _ => Ok(()),
        }
    }

    pub fn set_mamba_prefix_cache_capacity(&self, capacity: usize) {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.set_mamba_prefix_cache_capacity(capacity),
            LLMModel::Qwen4(model) => model.set_mamba_prefix_cache_capacity(capacity),
            LLMModel::Qwen3_5MoE(model) => model.set_mamba_prefix_cache_capacity(capacity),
            LLMModel::Qwen3VL(model) => model.set_mamba_prefix_cache_capacity(capacity),
            LLMModel::QWen3_5GGUF(model) => model.set_mamba_prefix_cache_capacity(capacity),
            LLMModel::QWen3_5GGUFMoE(model) => model.set_mamba_prefix_cache_capacity(capacity),
            _ => {}
        }
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub fn clamp_mamba_graph_capture_batches(&mut self, mamba_slot_capacity: usize) {
        self.capturer
            .clamp_mamba_graph_batch_size(mamba_slot_capacity);
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub fn clamp_graph_capture_batches(&mut self, max_num_seqs: usize) {
        self.capturer.clamp_graph_batch_size(max_num_seqs);
    }

    pub fn capture_mamba_prefix_state(
        &self,
        seq_id: usize,
        hash: u64,
        preserve: bool,
    ) -> Result<bool> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            LLMModel::Qwen4(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            LLMModel::Qwen3_5MoE(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            LLMModel::Qwen3VL(model) => model.capture_mamba_prefix_state(seq_id, hash, preserve),
            LLMModel::QWen3_5GGUF(model) => {
                model.capture_mamba_prefix_state(seq_id, hash, preserve)
            }
            LLMModel::QWen3_5GGUFMoE(model) => {
                model.capture_mamba_prefix_state(seq_id, hash, preserve)
            }
            _ => Ok(false),
        }
    }

    pub fn has_mamba_prefix_state(&self, hash: u64) -> Result<bool> {
        match &self.model {
            LLMModel::Qwen3_5(model) => Ok(model.has_mamba_prefix_state(hash)),
            LLMModel::Qwen4(model) => Ok(model.has_mamba_prefix_state(hash)),
            LLMModel::Qwen3_5MoE(model) => Ok(model.has_mamba_prefix_state(hash)),
            LLMModel::Qwen3VL(model) => Ok(model.has_mamba_prefix_state(hash)),
            LLMModel::QWen3_5GGUF(model) => Ok(model.has_mamba_prefix_state(hash)),
            LLMModel::QWen3_5GGUFMoE(model) => Ok(model.has_mamba_prefix_state(hash)),
            _ => Ok(true),
        }
    }

    pub fn restore_mamba_prefix_state(&self, seq_id: usize, hash: u64) -> Result<bool> {
        match &self.model {
            LLMModel::Qwen3_5(model) => model.restore_mamba_prefix_state(seq_id, hash),
            LLMModel::Qwen4(model) => model.restore_mamba_prefix_state(seq_id, hash),
            LLMModel::Qwen3_5MoE(model) => model.restore_mamba_prefix_state(seq_id, hash),
            LLMModel::Qwen3VL(model) => model.restore_mamba_prefix_state(seq_id, hash),
            LLMModel::QWen3_5GGUF(model) => model.restore_mamba_prefix_state(seq_id, hash),
            LLMModel::QWen3_5GGUFMoE(model) => model.restore_mamba_prefix_state(seq_id, hash),
            _ => Ok(true),
        }
    }

    #[cfg(all(feature = "cuda", feature = "graph"))]
    pub fn warmup_capture(&mut self, kv_caches: Option<&Vec<(Tensor, Tensor)>>) -> Result<()> {
        match &self.model {
            LLMModel::HyV4Flash(_) => Ok(()),
            LLMModel::DeepSeekV4(_) => Ok(()),
            LLMModel::Phi4(_) => Ok(()),
            LLMModel::Phi3GGUF(_) => Ok(()),
            #[cfg(not(feature = "flashinfer"))]
            LLMModel::GLM4MoeLite(_) => Ok(()),
            #[cfg(not(feature = "flashinfer"))]
            LLMModel::DeepSeek(_) => Ok(()),
            #[cfg(not(feature = "flashinfer"))]
            LLMModel::GLM5(_) => Ok(()),
            _ => {
                if let (LLMModel::Qwen4(model), Some(draft)) = (&self.model, &self.dflash_drafter) {
                    draft.capture_qwen4(model)?;
                } else {
                    self.capturer.capture(&self.device, kv_caches)?;
                }
                if self.has_mtp() || self.has_dflash() {
                    let speculative_tokens = if self.has_dflash() {
                        self.dflash_drafter
                            .as_ref()
                            .expect("has_dflash requires a loaded drafter")
                            .num_speculative_tokens
                    } else {
                        self.mtp_num_speculative
                    };
                    self.capturer
                        .capture_mtp(&self.device, kv_caches, speculative_tokens)?;
                    if matches!(self.model, LLMModel::Qwen4(_)) && self.has_dflash() {
                        for width in crate::openai::models::dflash::SHORT_WINDOWS {
                            if width < speculative_tokens {
                                self.capturer.capture_mtp(&self.device, kv_caches, width)?;
                            }
                        }
                    }
                }
                match &self.model {
                    LLMModel::Qwen3_5(model) => model.reset_mamba_cache()?,
                    LLMModel::Qwen4(model) => model.reset_mamba_cache()?,
                    LLMModel::Qwen3_5MoE(model) => model.reset_mamba_cache()?,
                    LLMModel::Qwen3VL(model) => model.reset_mamba_cache()?,
                    LLMModel::QWen3_5GGUF(model) => model.reset_mamba_cache()?,
                    LLMModel::QWen3_5GGUFMoE(model) => model.reset_mamba_cache()?,
                    _ => {}
                }
                Ok(())
            }
        }
    }
}

unsafe impl Send for DefaultPipeline {}
unsafe impl Sync for DefaultPipeline {}

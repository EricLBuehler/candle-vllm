pub(crate) mod vision;
use crate::backend::progress::{ProgressLike, ProgressReporter};
use crate::openai::{
    distributed::{
        kv_head_shard, shard, Comm, MergedParallelColumnLinear,
        TensorParallelColumnLinear as Column, TensorParallelRowLinear as Row, VocabParallelLinear,
    },
    models::{
        layers::{
            attention::{Attention, AttentionParts, QkvProjection},
            mask::get_attention_causal_mask,
            mlp::Mlp,
            others::NormX,
            quantized_var_builder::VarBuilder as QVarBuilder,
            rotary_emb::ScalingRotaryEmbedding as RotaryEmbedding,
            VarBuilderX,
        },
        linear::LinearX,
        Config, KvCacheDtype,
    },
    multimodal::ImageData,
};
use attention_rs::InputMetadata;
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{var_builder::Shard, RmsNorm};
use parking_lot::RwLock;
use serde::Deserialize;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::{rc::Rc, sync::Arc};

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum LayerType {
    SlidingAttention,
    FullAttention,
}

#[derive(Deserialize)]
struct TextOptions {
    layer_types: Vec<LayerType>,
    layer_rope_theta: Vec<f64>,
    output_multiplier: f64,
    qk_scale_factor: Option<f64>,
    post_norm_eps: Option<f64>,
}

impl TextOptions {
    fn load(cfg: &Config) -> Result<Self> {
        let root: serde_json::Value =
            serde_json::from_str(cfg.extra_config_json.as_deref().unwrap_or("{}"))
                .map_err(candle_core::Error::wrap)?;
        let opts: Self = serde_json::from_value(root.get("text_config").cloned().unwrap_or(root))
            .map_err(candle_core::Error::wrap)?;
        if opts.layer_types.len() != cfg.num_hidden_layers
            || opts.layer_rope_theta.len() != cfg.num_hidden_layers
        {
            candle_core::bail!(
                "Muse Glimmer needs one attention type and RoPE base per decoder layer"
            );
        }
        if opts.layer_rope_theta.iter().any(|t| *t < 0.) || opts.output_multiplier <= 0. {
            candle_core::bail!("Invalid Muse Glimmer RoPE base or output multiplier");
        }
        Ok(opts)
    }
}

#[derive(Clone)]
enum Weights<'a> {
    Safe(VarBuilderX<'a>),
    Gguf(QVarBuilder),
}

impl Weights<'_> {
    fn pp(&self, path: &str) -> Self {
        match self {
            Self::Safe(v) => Self::Safe(v.pp(path)),
            Self::Gguf(v) => Self::Gguf(v.pp(path)),
        }
    }
    fn device(&self) -> &Device {
        match self {
            Self::Safe(v) => v.device(),
            Self::Gguf(v) => v.device(),
        }
    }
    fn get(&self, shape: impl Into<candle_core::Shape>, name: &str) -> Result<Tensor> {
        match self {
            Self::Safe(v) => v.get(shape, name),
            Self::Gguf(v) => v.get(shape, name)?.dequantize(v.device()),
        }
    }
    fn norm(&self, size: usize, eps: f64, center: bool) -> Result<NormX> {
        let w = match self {
            Self::Safe(v) => {
                v.get_with_hints_dtype(size, "weight", Shard::default(), DType::F32)?
            }
            Self::Gguf(_) => self.get(size, "weight")?.to_dtype(DType::F32)?,
        };
        Ok(rms_norm_from_weight(
            if center { (w + 1.)? } else { w },
            eps,
        ))
    }
}

fn rms_norm_from_weight(weight: Tensor, eps: f64) -> NormX {
    NormX::Rms(
        RmsNorm::new(weight.clone(), eps),
        DType::F32,
        Some(weight),
        eps as f32,
    )
}

struct DecoderLayer {
    attention: Attention,
    mlp: Mlp,
    input: NormX,
    post_attn: NormX,
    pre_ffn: NormX,
    post_ffn: NormX,
    sliding: bool,
    rope: Option<Arc<RotaryEmbedding>>,
}

impl DecoderLayer {
    fn new(
        vb: Weights,
        comm: Rc<Comm>,
        cfg: &Config,
        options: &TextOptions,
        dtype: DType,
        sliding: bool,
        rotary: Arc<RotaryEmbedding>,
        use_rope: bool,
    ) -> Result<Self> {
        let gguf = matches!(vb, Weights::Gguf(_));
        let hidden = cfg.hidden_size;
        let dim = cfg
            .head_dim
            .ok_or_else(|| candle_core::Error::Msg("Missing Muse Glimmer head_dim".into()))?;
        let window = if sliding {
            Some(cfg.sliding_window.filter(|n| *n > 0).ok_or_else(|| {
                candle_core::Error::Msg("Missing Muse Glimmer sliding window".into())
            })?)
        } else {
            None
        };
        let (rank, world) = (comm.rank(), comm.world_size());
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads.unwrap_or(heads);
        if heads % world != 0 {
            candle_core::bail!("Muse attention heads must divide evenly across ranks");
        }
        let (local_kv, kv_shard) = kv_head_shard(kv_heads, rank, world)?;
        let local = shard(0, rank, world);
        let col = |hf: &str, gg: &str, width: usize, sd: Shard| -> Result<Column> {
            match &vb {
                Weights::Safe(v) => Column::load_with_shard(
                    hidden,
                    width,
                    false,
                    v.pp(hf),
                    sd,
                    &cfg.isq_quant,
                    &cfg.quantization_config,
                ),
                Weights::Gguf(v) => Ok(Column::new(LinearX::from_gguf(
                    v.get_sharded_no_shape(gg, 0, sd.rank, sd.world_size)?,
                    dtype,
                )?)),
            }
        };
        let row = |hf: &str, gg: &str, width: usize| -> Result<Row> {
            match &vb {
                Weights::Safe(v) => Row::load_with_hints(
                    width,
                    hidden,
                    false,
                    v.pp(hf),
                    comm.clone(),
                    &cfg.isq_quant,
                    &cfg.quantization_config,
                ),
                Weights::Gguf(v) => Ok(Row::new(
                    LinearX::from_gguf(v.get_sharded_no_shape(gg, 1, rank, world)?, dtype)?,
                    comm.clone(),
                    dtype,
                )),
            }
        };
        // Concatenate compatible local shards before optional IQ3_S repacking.
        // Mixed quantization must retain each projection's original format.
        let packed = |columns: &[(&str, Shard)]| -> Result<Option<MergedParallelColumnLinear>> {
            let Weights::Gguf(v) = &vb else {
                return Ok(None);
            };
            let format = v.tensor_dtype(columns[0].0);
            if columns
                .iter()
                .any(|(name, _)| v.tensor_dtype(name) != format)
            {
                return Ok(None);
            }
            let parts = columns
                .iter()
                .map(|&(name, sd)| v.get_sharded_no_shape(name, 0, sd.rank, sd.world_size))
                .collect::<Result<Vec<_>>>()?;
            let weights = parts.iter().map(Arc::as_ref).collect::<Vec<_>>();
            let Ok(weight) = candle_core::quantized::QTensor::cat_rows(&weights) else {
                return Ok(None);
            };
            let splits = weights.iter().map(|w| w.shape().dims()[0]).collect();
            Ok(Some(MergedParallelColumnLinear {
                linears: vec![Column::new(LinearX::from_gguf(Arc::new(weight), dtype)?)],
                biases: vec![None],
                output_splits: Some(splits),
            }))
        };
        let qkv_proj = if let Some(qkv) = packed(&[
            ("attn_q.weight", local),
            ("attn_k.weight", kv_shard),
            ("attn_v.weight", kv_shard),
        ])? {
            QkvProjection::Packed(qkv)
        } else {
            QkvProjection::Separate {
                q_proj: col("self_attn.q_proj", "attn_q.weight", heads * dim, local)?,
                k_proj: col(
                    "self_attn.k_proj",
                    "attn_k.weight",
                    kv_heads * dim,
                    kv_shard,
                )?,
                v_proj: col(
                    "self_attn.v_proj",
                    "attn_v.weight",
                    kv_heads * dim,
                    kv_shard,
                )?,
            }
        };
        let (q, k) = if gguf {
            (
                vb.get(dim, "attn_q_norm.weight")?,
                vb.get(dim, "attn_k_norm.weight")?,
            )
        } else {
            let scale = options
                .qk_scale_factor
                .ok_or_else(|| candle_core::Error::Msg("Missing qk_scale_factor".into()))?;
            let ones = Tensor::ones(dim, DType::F32, vb.device())?;
            ((&ones * scale)?, ones)
        };
        let gate = col(
            "self_attn.gate_proj",
            "attn_gate.weight",
            heads * dim,
            local,
        )?;
        let attention = Attention::from_parts(
            cfg,
            vb.device(),
            dtype,
            rotary.clone(),
            AttentionParts {
                qkv_proj,
                o_proj: row("self_attn.o_proj", "attn_output.weight", heads * dim)?,
                q_norm: Some(RmsNorm::new(q, cfg.rms_norm_eps)),
                k_norm: Some(RmsNorm::new(k, cfg.rms_norm_eps)),
                q_norm_dtype: DType::F32,
                full_dim_qk_norm: false,
                attn_output_gate: false,
                attention_heads: heads / world,
                kv_heads: local_kv,
                qk_l2_norm: false,
                v_norm_eps: None,
                attention_scale: None,
                sliding_window: window,
            },
        )?
        .with_output_gate(gate);
        let rope = use_rope.then_some(rotary);
        let mid = cfg.intermediate_size;
        let down = row("mlp.down_proj", "ffn_down.weight", mid)?;
        let mlp = if let Some(merged) =
            packed(&[("ffn_gate.weight", local), ("ffn_up.weight", local)])?
        {
            Mlp::from_packed_projections(merged, down, candle_nn::Activation::Silu)
        } else {
            Mlp::from_projections(
                col("mlp.gate_proj", "ffn_gate.weight", mid, local)?,
                col("mlp.up_proj", "ffn_up.weight", mid, local)?,
                down,
                candle_nn::Activation::Silu,
            )
        };
        let norm = |hf: &str, quant: &str, eps| {
            vb.pp(if gguf { quant } else { hf })
                .norm(hidden, eps, !gguf)
        };
        let post_eps = options.post_norm_eps.unwrap_or(1e-8);
        Ok(Self {
            attention,
            mlp,
            sliding,
            rope,
            input: norm("input_layernorm", "attn_norm", cfg.rms_norm_eps)?,
            post_attn: norm("post_attention_layernorm", "post_attention_norm", post_eps)?,
            pre_ffn: norm("pre_feedforward_layernorm", "ffn_norm", cfg.rms_norm_eps)?,
            post_ffn: norm("post_feedforward_layernorm", "post_ffw_norm", post_eps)?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        mask: Option<&Vec<Tensor>>,
        positions: &Tensor,
        cache: Option<(&Tensor, &Tensor)>,
        meta: &InputMetadata,
    ) -> Result<Tensor> {
        let attn = self.attention.forward_ext(
            &self.input.forward(xs)?,
            self.rope.as_deref(),
            mask,
            positions,
            cache,
            meta,
            None,
        )?;
        let post = self.post_attn.forward(&attn)?.to_dtype(xs.dtype())?;
        let (ffn, residual) = self.pre_ffn.forward_add(&post, xs)?;
        let out = self.mlp.forward(&ffn)?;
        residual + self.post_ffn.forward(&out)?.to_dtype(xs.dtype())?
    }
}

pub struct MuseGlimmerForConditionalGeneration {
    pub(crate) config: Config,
    vision: Option<vision::Vision>,
    embeddings: candle_nn::Embedding,
    embed_norm: NormX,
    layers: Vec<DecoderLayer>,
    norm: NormX,
    head: VocabParallelLinear,
    vocab: usize,
    window: Option<usize>,
    multiplier: f64,
    cap: f64,
    dtype: DType,
}

impl MuseGlimmerForConditionalGeneration {
    pub fn load_config(path: &PathBuf, isq: Option<String>) -> Result<Config> {
        let mut cfg = Config::load_config(path.clone())?;
        cfg.isq_quant = isq;
        TextOptions::load(&cfg)?;
        Ok(cfg)
    }
    pub fn new(
        vb: &VarBuilderX,
        comm: Rc<Comm>,
        cfg: &Config,
        dtype: DType,
        reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        Self::load(Weights::Safe(vb.clone()), None, comm, cfg, dtype, reporter)
    }

    pub(crate) fn from_gguf(
        vb: &QVarBuilder,
        aux: Option<&Path>,
        comm: Rc<Comm>,
        dtype: DType,
        reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        let md = vb.first_content_metadata();
        let get = |name: &str| {
            md.get(name)
                .ok_or_else(|| candle_core::Error::Msg(format!("Missing {name}")))
        };
        let field = |name: &str| get(&format!("muse-glimmer.{name}"));
        let pattern = field("attention.sliding_window_pattern")?
            .to_vec()?
            .iter()
            .map(|v| v.to_bool())
            .collect::<Result<Vec<_>>>()?;
        let theta = field("rope.freq_base")?.to_f32()?;
        let layers: Vec<_> = pattern
            .iter()
            .map(|&local| {
                if local {
                    "sliding_attention"
                } else {
                    "full_attention"
                }
            })
            .collect();
        let angles: Vec<_> = pattern
            .iter()
            .map(|&local| if local { theta } else { 0. })
            .collect();
        let tokens = get("tokenizer.ggml.tokens")?.to_vec()?;
        let mut eos = vec![get("tokenizer.ggml.eos_token_id")?.to_u32()?];
        if let Some(eot) = md.get("tokenizer.ggml.eot_token_id") {
            let id = eot.to_u32()?;
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        let context = field("context_length")?.to_u32()?;
        let raw = json!({
            "architectures":["MuseGlimmerForConditionalGeneration"],
            "hidden_size":field("embedding_length")?.to_u32()?,
            "head_dim":field("attention.key_length")?.to_u32()?,
            "intermediate_size":field("feed_forward_length")?.to_u32()?,
            "vocab_size":tokens.len(),"num_hidden_layers":field("block_count")?.to_u32()?,
            "num_attention_heads":field("attention.head_count")?.to_u32()?,
            "num_key_value_heads":field("attention.head_count_kv")?.to_u32()?,
            "rms_norm_eps":field("attention.layer_norm_rms_epsilon")?.to_f32()?,
            "rope_theta":theta,"max_seq_len":context,"max_position_embeddings":context,
            "sliding_window":field("attention.sliding_window")?.to_u32()?,
            "eos_token_id":eos,"bos_token_id":get("tokenizer.ggml.bos_token_id")?.to_u32()?,
            "final_logit_softcapping":field("final_logit_softcapping")?.to_f32()?,
            "layer_types":layers,"layer_rope_theta":angles,"output_multiplier":field("logit_scale")?.to_f32()?,
        });
        let mut cfg: Config =
            serde_json::from_value(raw.clone()).map_err(candle_core::Error::wrap)?;
        cfg.extra_config_json = Some(raw.to_string());
        cfg.kvcache_dtype = KvCacheDtype::get_global();
        let mut vision = None;
        if let Some(path) = aux {
            let file =
                candle_core::quantized::gguf_file::Content::read(&mut std::fs::File::open(path)?)?;
            let patch = tokens
                .iter()
                .position(|t| t.to_string().is_ok_and(|v| v == "<|patch|>"))
                .map(|n| n as u32);
            cfg.extra_config_json = Some(vision::mmproj_config(&cfg, &file, patch)?);
            vision = Some(Weights::Gguf(QVarBuilder::from_gguf(path, vb.device())?));
        }
        Self::load(
            Weights::Gguf(vb.clone()),
            vision,
            comm,
            &cfg,
            dtype,
            reporter,
        )
    }
    fn load(
        vb: Weights,
        aux: Option<Weights>,
        comm: Rc<Comm>,
        cfg: &Config,
        dtype: DType,
        reporter: Arc<RwLock<ProgressReporter>>,
    ) -> Result<Self> {
        let device = vb.device();
        let opts = TextOptions::load(cfg)?;
        let gguf = matches!(vb, Weights::Gguf(_));
        let text = if gguf {
            vb.clone()
        } else if matches!(&vb,Weights::Safe(v) if v.contains_tensor("model.language_model.embed_tokens.weight"))
        {
            vb.pp("model.language_model")
        } else {
            vb.pp("model")
        };
        let vocab = cfg.vocab_size;
        let w = text.get(
            (vocab, cfg.hidden_size),
            if gguf {
                "token_embd.weight"
            } else {
                "embed_tokens.weight"
            },
        )?;
        let embeddings = candle_nn::Embedding::new(w.to_dtype(dtype)?, cfg.hidden_size);
        let embed_norm = rms_norm_from_weight(
            Tensor::ones(cfg.hidden_size, DType::F32, device)?,
            cfg.rms_norm_eps,
        );
        let mut ropes = std::collections::HashMap::<u64, Arc<RotaryEmbedding>>::new();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layer_vb = text.pp(if gguf { "blk" } else { "layers" });
        for (i, (&theta, kind)) in opts
            .layer_rope_theta
            .iter()
            .zip(&opts.layer_types)
            .enumerate()
        {
            // NoPE is independent of the window. GGUF Q/K rows are interleaved.
            let base = if theta == 0. { cfg.rope_theta } else { theta };
            let key = base.to_bits();
            if let std::collections::hash_map::Entry::Vacant(e) = ropes.entry(key) {
                let rope_cfg = Config {
                    rope_theta: base,
                    rope_scaling: None,
                    ..cfg.clone()
                };
                e.insert(Arc::new(RotaryEmbedding::new(
                    if gguf { DType::F32 } else { dtype },
                    &rope_cfg,
                    device,
                    !gguf,
                )?));
            }
            let rope = ropes[&key].clone();
            layers.push(DecoderLayer::new(
                layer_vb.pp(&i.to_string()),
                comm.clone(),
                cfg,
                &opts,
                dtype,
                matches!(kind, LayerType::SlidingAttention),
                rope,
                theta != 0.,
            )?);
            reporter.write().set_progress(i + 1);
        }
        let norm = text.pp(if gguf { "output_norm" } else { "norm" }).norm(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            false,
        )?;
        let head = match &vb {
            Weights::Safe(v) => VocabParallelLinear::load_no_bias(
                cfg.hidden_size,
                vocab,
                v.pp("lm_head"),
                comm,
                &None,
                &cfg.quantization_config,
                dtype,
            )?,
            Weights::Gguf(v) => {
                VocabParallelLinear::load_from_gguf(v, "output.weight", vocab, comm, dtype)?
            }
        };
        let cap = cfg
            .final_logit_softcapping
            .filter(|v| *v > 0.)
            .ok_or_else(|| candle_core::Error::Msg("Missing Muse Glimmer logit cap".into()))?;
        let vision = vision::Vision::load(aux.as_ref().unwrap_or(&vb), cfg, dtype)?;
        Ok(Self {
            config: cfg.clone(),
            vision,
            embeddings,
            embed_norm,
            layers,
            norm,
            head,
            vocab,
            window: cfg.sliding_window,
            multiplier: opts.output_multiplier,
            cap,
            dtype,
        })
    }

    fn run(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
        hidden: bool,
    ) -> Result<Tensor> {
        let mut xs = self.embeddings.forward(ids)?;
        if let Some(images) = images {
            let vision = self.vision.as_ref().ok_or_else(|| {
                candle_core::Error::Msg("No Muse Glimmer vision encoder loaded".into())
            })?;
            xs = vision.insert(xs, ids, images)?;
        }
        // Both text embeddings and projected image features use scaleless RMSNorm.
        let mut xs = self.embed_norm.forward(&xs)?;
        let lengths = meta.seqlens.clone().unwrap_or_default();
        let mask = |window| {
            get_attention_causal_mask(
                xs.device(),
                self.dtype,
                positions,
                &lengths,
                window,
                meta.is_prefill,
            )
        };
        let full = mask(None);
        let local = mask(self.window);
        if caches.is_some_and(|c| c.len() != self.layers.len()) {
            candle_core::bail!("Invalid Muse Glimmer KV cache count");
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let cache = caches.map(|c| (&c[i].0, &c[i].1));
            xs = layer.forward(
                &xs,
                if layer.sliding {
                    local.as_ref()
                } else {
                    full.as_ref()
                },
                positions,
                cache,
                meta,
            )?;
        }
        if hidden {
            return self.norm.forward(&xs)?.to_dtype(DType::F32);
        }
        if !lengths.is_empty() {
            let last = lengths.iter().map(|l| l - 1).collect::<Vec<_>>();
            xs = xs.index_select(&Tensor::from_vec(last, lengths.len(), xs.device())?, 0)?;
        }
        let xs = self.norm.forward(&xs)?;
        let logits = self.head.forward(&xs)?.to_dtype(DType::F32)?;
        (logits * (self.multiplier / self.cap))?.tanh()? * self.cap
    }

    pub fn forward(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, positions, caches, meta, images, false)
    }
    pub fn forward_embedding(
        &self,
        ids: &Tensor,
        positions: &Tensor,
        caches: Option<&Vec<(Tensor, Tensor)>>,
        meta: &InputMetadata,
        images: Option<&ImageData>,
    ) -> Result<Tensor> {
        self.run(ids, positions, caches, meta, images, true)
    }
    pub fn get_vocab_size(&self) -> usize {
        self.vocab
    }
}

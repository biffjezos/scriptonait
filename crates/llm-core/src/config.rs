//! Model topology configuration: the handful of "layers / nodes" knobs the
//! UI exposes, plus derived sizes and a memory estimator so the UI can warn
//! the user before they pick a config that won't fit in the browser tab.
//!
//! Architecture (a small Llama/Gemma-style decoder-only transformer):
//!   - byte-level tokenizer, vocab_size = 259 (256 bytes + PAD/BOS/EOS)
//!   - one shared input embedding table, weight-tied with the output head
//!   - per layer: RMSNorm -> RoPE causal (optionally sliding-window) self
//!     attention -> residual, then
//!     RMSNorm -> SwiGLU MLP -> residual, plus
//!     a per-layer embedding (PLE) added into the residual
//!     stream, gathered by token id (Gemma-3n-style): a plain
//!     vector lookup with no matmul, so it costs no GPU
//!     compute time.
//!   - final RMSNorm before the tied output projection
//!
//! The default vertical slice (byte-level tokens + sliding-window
//! attention) is tuned for long-form narrative material — film scripts,
//! stories, books — where documents are long but attention only needs to
//! reach back a bounded number of tokens to pick up local structure
//! (a scene, a line of dialogue, a paragraph), so `local_window` can stay
//! small and cheap even as `context_len` is pushed up to fit a whole scene
//! or chapter.

use crate::tokenizer::BASE_VOCAB_SIZE;
pub use hmmly_ml_llm_ops::Activation;

/// Output rows/columns per workgroup in `llm-gpu`'s tiled matmul kernels
/// (see `crates/llm-gpu/src/shaders/linear.wgsl`'s own `TILE` constant,
/// which this cross-references rather than imports — WGSL can't import a
/// Rust constant, so the two are kept in sync by hand and by this
/// comment). Named here, rather than a bare number buried inside
/// `tile_efficiency`, because it is llm-core estimating a GPU-specific
/// shape efficiency — a coupling worth being able to see.
const GPU_TILE_SIZE: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelConfig {
    /// Number of transformer blocks.
    pub num_layers: usize,
    /// Model/residual width ("nodes" in the simple UI).
    pub hidden_dim: usize,
    /// Number of attention heads. Must divide `hidden_dim`.
    pub num_heads: usize,
    /// Number of key/value heads (grouped-query attention). Must divide
    /// `num_heads`; equal to it means ordinary multi-head attention.
    ///
    /// Query heads are cheap — they read from the residual stream and
    /// throw the result away each step. Key/value heads are expensive
    /// twice over: they add parameters to `Wk`/`Wv`, and every token
    /// generated has to keep its keys and values around for the rest of
    /// the generation. Sharing one KV head across a group of query heads
    /// is the standard way to buy attention capacity without paying for
    /// either, and it's what makes a long generation's KV cache fit.
    pub num_kv_heads: usize,
    /// Max sequence length the model is trained/run with.
    pub context_len: usize,
    /// Size of the tokenizer's vocabulary, which fixes the embedding
    /// table and the tied output head. It is not a free knob: it must
    /// match the tokenizer the weights were trained with, or every token
    /// id means something different. `BASE_VOCAB_SIZE` is plain byte
    /// level (no merges learned).
    pub vocab_size: usize,
    /// RoPE frequency base. 10000 is the original paper's value and is
    /// right for short contexts; larger bases slow the low-frequency
    /// rotations down so positions stay distinguishable further out.
    pub rope_theta: f32,
    /// Whether each layer carries its own embedding table (Gemma 3n's
    /// per-layer embeddings), gathered by token id and added straight
    /// into that layer's residual stream.
    ///
    /// Off by default now, and that's a real reversal: with the old
    /// 259-token byte vocabulary a PLE table was a few tens of KB and
    /// essentially free. At an 8k BPE vocabulary each one is
    /// `vocab * hidden` — the same size as the entire input embedding —
    /// so a 6-layer model spends *more* parameters on PLE tables than on
    /// attention and MLP combined. That is not where this size of model
    /// should be spending them.
    pub use_ple: bool,
    /// Sliding-window attention span (Mistral-style): each position only
    /// attends to the `local_window` tokens before it instead of the full
    /// causal history. Attention cost scales as `context_len * local_window`
    /// instead of `context_len^2`, which matters once `context_len` is
    /// pushed up for book/script-length material. Set equal to (or above)
    /// `context_len` to disable and use plain full causal attention.
    pub local_window: usize,
    /// Whether — and how — depth positions share weights instead of each
    /// having their own. See `LayerSharing` and `layer_layout`.
    pub layer_sharing: LayerSharing,
    /// The feed-forward activation. It fixes the FFN width and how many
    /// weight matrices the block has, so it is stored with the model.
    pub activation: Activation,
}

/// How `num_layers` depth positions map to weight sets. Two independent
/// techniques in the same family, not variants of one setting a user
/// picks a number for:
///
/// - `UniformGroups` (ALBERT-style static grouping — Lan, Chen, Goodman,
///   Gimpel, Sharma & Soricut, *ALBERT: A Lite BERT for Self-Supervised
///   Learning of Language Representations*, 2019, arXiv:1909.11942; the
///   general "recurrent depth" family traces to Dehghani, Gouws, Vinyals,
///   Uszkoreit & Kaiser, *Universal Transformers*, 2018,
///   arXiv:1807.03819) fixes the grouping at model-creation time — a pure
///   function of `ModelConfig` alone.
/// - `RecurrentCore` (Geiping, McLeish, Jain, Kirchenbauer, Singh,
///   Bartoldson, Kailkhura, Bhatele & Goldstein, *Scaling up Test-Time
///   Compute with Latent Reasoning: A Recurrent Depth Approach*, 2025,
///   arXiv:2502.05171) does not: how many times the core loops is a
///   per-call choice — sampled per training step, chosen freely at
///   inference — so it needs `layer_layout`'s `core_loops` argument,
///   which `UniformGroups`/`Off` simply ignore.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LayerSharing {
    /// Every depth position has its own weights — today's default.
    Off,
    /// `num_layers` divided into `unique_layers` equal-length contiguous
    /// spans; must evenly divide `num_layers`.
    UniformGroups { unique_layers: usize },
    /// `prelude_layers` non-shared layers, then one shared "core" weight
    /// set looped some number of times in `core_loop_min..=core_loop_max`,
    /// then `coda_layers` non-shared layers. `num_layers` must equal
    /// `prelude_layers + core_loop_max + coda_layers` — the *maximum*
    /// total depth, which is what every buffer in this app is sized to;
    /// a call that loops fewer than `core_loop_max` times just leaves the
    /// tail of that buffer unused.
    RecurrentCore { prelude_layers: usize, coda_layers: usize, core_loop_min: usize, core_loop_max: usize },
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            num_layers: 4,
            hidden_dim: 128,
            num_heads: 4,
            num_kv_heads: 4,
            context_len: 256,
            local_window: 256,
            vocab_size: BASE_VOCAB_SIZE,
            rope_theta: DEFAULT_ROPE_THETA,
            use_ple: false,
            layer_sharing: LayerSharing::Off,
            activation: Activation::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConfigError {
    HeadsMustDivideHidden {
        hidden_dim: usize,
        num_heads: usize,
    },
    KvHeadsMustDivideHeads {
        num_heads: usize,
        num_kv_heads: usize,
    },
    HeadDimMustBeEven {
        head_dim: usize,
    },
    TooSmall {
        field: &'static str,
        min: usize,
    },
    /// The config's training memory is over the limit the caller gave
    /// `check_memory` (a browser tab's, or the server machine's).
    TooLarge {
        training_bytes: u64,
        limit: u64,
    },
    /// `unique_layers` doesn't evenly divide `num_layers` — some depth
    /// positions would have no well-defined group to share weights with.
    UniqueLayersMustDivideNumLayers {
        num_layers: usize,
        unique_layers: usize,
    },
    /// `RecurrentCore`'s `core_loop_min` is greater than its
    /// `core_loop_max` — an empty range with no valid loop count in it.
    CoreLoopRangeInverted {
        core_loop_min: usize,
        core_loop_max: usize,
    },
    /// `RecurrentCore`'s `prelude_layers + core_loop_max + coda_layers`
    /// doesn't equal `num_layers`, the maximum total depth every buffer
    /// in this app is sized to.
    RecurrentCoreDepthMismatch {
        expected: usize,
        num_layers: usize,
    },
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConfigError::HeadsMustDivideHidden { hidden_dim, num_heads } => {
                write!(f, "num_heads ({num_heads}) must evenly divide hidden_dim ({hidden_dim})")
            }
            ConfigError::KvHeadsMustDivideHeads { num_heads, num_kv_heads } => {
                write!(f, "num_kv_heads ({num_kv_heads}) must evenly divide num_heads ({num_heads})")
            }
            ConfigError::HeadDimMustBeEven { head_dim } => {
                write!(f, "hidden_dim / num_heads ({head_dim}) must be even (needed for RoPE pairing)")
            }
            ConfigError::TooSmall { field, min } => {
                write!(f, "{field} must be at least {min}")
            }
            ConfigError::TooLarge { training_bytes, limit } => write!(
                f,
                "this shape needs about {} MB to train, over the {} MB \
                 available — reduce context length, attention window, layers, or nodes \
                 (the attention cache alone costs layers x heads x context x window floats)",
                training_bytes / (1024 * 1024),
                limit / (1024 * 1024),
            ),
            ConfigError::UniqueLayersMustDivideNumLayers { num_layers, unique_layers } => {
                write!(f, "unique_layers ({unique_layers}) must evenly divide num_layers ({num_layers})")
            }
            ConfigError::CoreLoopRangeInverted { core_loop_min, core_loop_max } => {
                write!(f, "core loop minimum ({core_loop_min}) must not exceed the maximum ({core_loop_max})")
            }
            ConfigError::RecurrentCoreDepthMismatch { expected, num_layers } => {
                write!(f, "layers ({num_layers}) must equal prelude + max core loops + coda ({expected})")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// Bounds on a vocabulary, learned or chosen. The ceiling is what the
/// logits buffer (batch x context x vocabulary) and the embedding table
/// can reasonably cost in a browser tab; the shape estimate prices the
/// rest.
pub const MIN_VOCAB_SIZE: usize = 512;
pub const MAX_VOCAB_SIZE: usize = 32768;

/// The most of a model's parameters the token embedding table may take
/// when the vocabulary is computed. Past this, rows are capacity taken
/// from attention and the MLP, which a small model needs more.
const MAX_EMBEDDING_SHARE: f64 = 0.25;

/// Ceiling on a config's estimated training memory.
///
/// wasm32 tops out at a 4 GiB linear heap and browsers refuse to grow one
/// anywhere near that in practice, so a config past this point doesn't
/// train slowly — it allocates until the tab dies, and takes the machine
/// into swap on the way there. Rejecting it up front, with a message that
/// names the knob to turn, beats letting the UI offer a shape that can
/// only ever end that way.
pub const MAX_TRAINING_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// RoPE frequency base used unless a config says otherwise.
pub const DEFAULT_ROPE_THETA: f32 = 10000.0;

/// The depth-position-to-weight-group mapping for one `forward`/
/// `decode_step`/`backward_into` call, from `ModelConfig::layer_layout`.
///
/// A pure function of `ModelConfig` when sharing is `Off` or
/// `UniformGroups`, so building one costs nothing conceptually new there.
/// `RecurrentCore` is why this exists as its own type rather than a
/// `layer_group(depth)` method: which group answers for a depth position
/// depends on `core_loops`, a per-call value, so the mapping is built
/// once per call instead of being a fixed fact about the model.
#[derive(Clone)]
pub struct LayerLayout {
    groups: Vec<usize>,
}

impl LayerLayout {
    /// This call's total depth — `num_layers` unless sharing is
    /// `RecurrentCore` with `core_loops < core_loop_max`.
    pub fn depth(&self) -> usize {
        self.groups.len()
    }

    /// Which weight-set group answers for `depth` (`0..self.depth()`).
    pub fn group(&self, depth: usize) -> usize {
        self.groups[depth]
    }
}

/// The distillation settings every trainer checks before accepting a
/// teacher: the weight on the teacher is a share, and the softening
/// temperature is positive (NaN fails both).
pub fn validate_distillation(alpha: f32, temperature: f32) -> Result<(), String> {
    if !(0.0..=1.0).contains(&alpha) {
        return Err(format!("teacher weight {alpha} is outside 0 to 1"));
    }
    if temperature.is_nan() || temperature <= 0.0 {
        return Err(format!("temperature {temperature} must be above 0"));
    }
    Ok(())
}

impl ModelConfig {
    /// This step's core loop count, sampled uniformly from
    /// `core_loop_min..=core_loop_max` — `None` (every depth position, as
    /// usual) unless `layer_sharing` is `RecurrentCore`.
    pub fn sample_core_loops(&self, rng: &mut crate::rng::Rng) -> Option<usize> {
        match self.layer_sharing {
            LayerSharing::RecurrentCore { core_loop_min, core_loop_max, .. } => {
                let span = core_loop_max.saturating_sub(core_loop_min) + 1;
                Some(core_loop_min + rng.gen_range(span).expect("span is at least 1"))
            }
            LayerSharing::Off | LayerSharing::UniformGroups { .. } => None,
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.num_layers == 0 {
            return Err(ConfigError::TooSmall { field: "num_layers", min: 1 });
        }
        if self.hidden_dim < 8 {
            return Err(ConfigError::TooSmall { field: "hidden_dim", min: 8 });
        }
        if self.num_heads == 0 {
            return Err(ConfigError::TooSmall { field: "num_heads", min: 1 });
        }
        if self.context_len < 2 {
            return Err(ConfigError::TooSmall { field: "context_len", min: 2 });
        }
        if self.local_window == 0 {
            return Err(ConfigError::TooSmall { field: "local_window", min: 1 });
        }
        if self.vocab_size < BASE_VOCAB_SIZE {
            // Below this the tokenizer's own byte alphabet doesn't fit,
            // so some byte would have no embedding row at all.
            return Err(ConfigError::TooSmall { field: "vocab_size", min: BASE_VOCAB_SIZE });
        }
        if !self.hidden_dim.is_multiple_of(self.num_heads) {
            return Err(ConfigError::HeadsMustDivideHidden { hidden_dim: self.hidden_dim, num_heads: self.num_heads });
        }
        let head_dim = self.hidden_dim / self.num_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(ConfigError::HeadDimMustBeEven { head_dim });
        }
        if self.num_kv_heads == 0 {
            return Err(ConfigError::TooSmall { field: "num_kv_heads", min: 1 });
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(ConfigError::KvHeadsMustDivideHeads {
                num_heads: self.num_heads,
                num_kv_heads: self.num_kv_heads,
            });
        }
        if self.rope_theta <= 1.0 {
            return Err(ConfigError::TooSmall { field: "rope_theta", min: 2 });
        }
        match self.layer_sharing {
            LayerSharing::Off => {}
            LayerSharing::UniformGroups { unique_layers } => {
                if unique_layers == 0 {
                    return Err(ConfigError::TooSmall { field: "unique_layers", min: 1 });
                }
                if !self.num_layers.is_multiple_of(unique_layers) {
                    return Err(ConfigError::UniqueLayersMustDivideNumLayers {
                        num_layers: self.num_layers,
                        unique_layers,
                    });
                }
            }
            LayerSharing::RecurrentCore { prelude_layers, coda_layers, core_loop_min, core_loop_max } => {
                if core_loop_min == 0 {
                    return Err(ConfigError::TooSmall { field: "core_loop_min", min: 1 });
                }
                if core_loop_min > core_loop_max {
                    return Err(ConfigError::CoreLoopRangeInverted { core_loop_min, core_loop_max });
                }
                let expected = prelude_layers + core_loop_max + coda_layers;
                if expected != self.num_layers {
                    return Err(ConfigError::RecurrentCoreDepthMismatch { expected, num_layers: self.num_layers });
                }
            }
        }
        Ok(())
    }

    /// Whether this shape's training memory is within `limit_bytes`. The
    /// caller says what it can hold: a tab and a server differ.
    pub fn check_memory(&self, limit_bytes: u64) -> Result<(), ConfigError> {
        let training_bytes = self.memory_bytes_wide(true);
        if training_bytes > limit_bytes {
            return Err(ConfigError::TooLarge { training_bytes, limit: limit_bytes });
        }
        Ok(())
    }

    /// `check_memory` with the browser tab's limit.
    pub fn check_fits_browser(&self) -> Result<(), ConfigError> {
        self.check_memory(MAX_TRAINING_BYTES as u64)
    }

    /// Whether the weights alone fit the browser tab's limit: what loading a
    /// model to generate from needs. Training needs more; `check_fits_browser`.
    pub fn check_generates_in_browser(&self) -> Result<(), ConfigError> {
        let bytes = self.memory_bytes_wide(false);
        if bytes > MAX_TRAINING_BYTES as u64 {
            return Err(ConfigError::TooLarge { training_bytes: bytes, limit: MAX_TRAINING_BYTES as u64 });
        }
        Ok(())
    }

    /// The shape's own rules and the browser tab's limit.
    pub fn validate_for_browser(&self) -> Result<(), ConfigError> {
        self.validate()?;
        self.check_fits_browser()
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_heads
    }

    /// Width of the key and value projections: `num_kv_heads * head_dim`,
    /// which equals `hidden_dim` only when attention isn't grouped.
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim()
    }

    /// The window actually used at inference/training time, clamped to
    /// `context_len` (a `local_window` larger than `context_len` is just
    /// full attention).
    pub fn effective_window(&self) -> usize {
        self.local_window.min(self.context_len)
    }

    /// The feed-forward width, from the activation's own rule. Zero only
    /// for a `hidden_dim` of zero, which `validate` rejects.
    pub fn ffn_dim(&self) -> usize {
        self.activation.ffn_dim(self.hidden_dim).unwrap_or(0)
    }

    /// How many *distinct* sets of layer weights actually exist —
    /// `ModelWeights.layers.len()`, not `num_layers`. Equal to
    /// `num_layers` when sharing is off.
    pub fn unique_layer_count(&self) -> usize {
        match self.layer_sharing {
            LayerSharing::Off => self.num_layers,
            LayerSharing::UniformGroups { unique_layers } => unique_layers,
            LayerSharing::RecurrentCore { prelude_layers, coda_layers, .. } => prelude_layers + 1 + coda_layers,
        }
    }

    /// Build this call's depth-to-weight-group layout.
    ///
    /// `core_loops` only matters for `RecurrentCore` — every other mode
    /// ignores it. `None` means "as many as this model loops at most"
    /// (`core_loop_max`): what a fresh forward pass defaults to before
    /// training starts sampling a loop count per step, and what
    /// generation defaults to before a user picks a different depth
    /// (Geiping et al. 2025's "test-time compute scaling" — the same
    /// checkpoint answers at any depth in `core_loop_min..=core_loop_max`
    /// with no retraining). Out-of-range values are clamped rather than
    /// rejected, so a layout can never be built for a depth this model
    /// wasn't sized for.
    pub fn layer_layout(&self, core_loops: Option<usize>) -> LayerLayout {
        let groups = match self.layer_sharing {
            LayerSharing::Off => (0..self.num_layers).collect(),
            LayerSharing::UniformGroups { unique_layers } => {
                let group_size = self.num_layers / unique_layers.max(1);
                (0..self.num_layers).map(|d| d / group_size.max(1)).collect()
            }
            LayerSharing::RecurrentCore { prelude_layers, coda_layers, core_loop_min, core_loop_max } => {
                let min = core_loop_min.max(1);
                let max = core_loop_max.max(min);
                let loops = core_loops.unwrap_or(max).clamp(min, max);
                let mut groups = Vec::with_capacity(prelude_layers + loops + coda_layers);
                groups.extend(0..prelude_layers);
                groups.extend(std::iter::repeat_n(prelude_layers, loops));
                groups.extend((0..coda_layers).map(|i| prelude_layers + 1 + i));
                groups
            }
        };
        LayerLayout { groups }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Total trainable scalar parameters.
    ///
    /// Hand-derived per architecture (dense-only today: `per_layer_mlp`
    /// below is exactly the one FFN's Wgate/Wup/Wdown) rather than
    /// generic — contrast `ModelWeights::param_count()`, which sums
    /// whatever tensors actually exist. A future architecture (e.g.
    /// Mixture-of-Experts — see `llm_core::model::layer`'s `ffn_forward`
    /// and this crate's `PLAN.md`) would need its own version of
    /// `per_layer_mlp` here too, kept in sync with its actual weight
    /// shapes by hand the same way this one already has to be.
    ///
    /// Counts `unique_layer_count()` sets of layer weights, not
    /// `num_layers` depth positions — layer sharing (see `layer_layout`)
    /// is exactly the trade of storing fewer weight sets while still
    /// running every depth position's own activations.
    /// The vocabulary size computed for this shape and `corpus_chars`
    /// characters of text (0 means no corpus yet: no corpus limit).
    ///
    /// The smaller of two limits: what the corpus can support (see
    /// `corpus::suggested_vocab_size`), and what keeps the embedding
    /// table within `MAX_EMBEDDING_SHARE` of all parameters for this
    /// hidden size and depth — so a small model gets a smaller
    /// vocabulary than a large one fed the same text.
    pub fn auto_vocab_size(&self, corpus_chars: usize) -> usize {
        let mut body = *self;
        body.vocab_size = 0;
        let rest = body.param_count() as f64;
        let share = MAX_EMBEDDING_SHARE / (1.0 - MAX_EMBEDDING_SHARE);
        let by_share = (share * rest / self.hidden_dim.max(1) as f64) as usize;
        let by_corpus =
            if corpus_chars == 0 { MAX_VOCAB_SIZE } else { crate::corpus::suggested_vocab_size(corpus_chars) };
        by_corpus.min(by_share).clamp(MIN_VOCAB_SIZE, MAX_VOCAB_SIZE)
    }

    pub fn param_count(&self) -> usize {
        usize::try_from(self.param_count_wide()).unwrap_or(usize::MAX)
    }

    /// `param_count` in 64 bits: wasm32's `usize` cannot hold a large
    /// model's count, and the size shown for a shape has to be the real one.
    pub fn param_count_wide(&self) -> u64 {
        let (mul, add) = (u64::saturating_mul, u64::saturating_add);
        let v = self.vocab_size() as u64;
        let h = self.hidden_dim as u64;
        let f = self.ffn_dim() as u64;

        let kv = self.kv_dim() as u64;

        let embedding = mul(v, h); // weight-tied with the output head, counted once
                                   // One PLE table per layer, same shape as the input embedding -
                                   // which is why it's off by default at a BPE-sized vocabulary.
        let per_layer_ple = if self.use_ple { mul(v, h) } else { 0 };
        // Wq[h,h], Wo[h,h], and Wk/Wv[kv,h] - grouped-query attention
        // shrinks exactly those two.
        let per_layer_attn = add(h /* rmsnorm gain */, add(mul(2, mul(h, h)), mul(2, mul(kv, h))));
        let per_layer_mlp = add(h /* rmsnorm gain */, mul(self.activation.ffn_matrices() as u64, mul(h, f))); // Wgate,Wup,Wdown, or Wup,Wdown when ungated
        let per_layer = add(per_layer_ple, add(per_layer_attn, per_layer_mlp));
        let final_norm = h;

        add(add(embedding, mul(self.unique_layer_count() as u64, per_layer)), final_norm)
    }

    /// Bytes of activation memory one training step holds live, f32
    /// throughout.
    ///
    /// This is *not* the rounding error the old estimate implied by
    /// leaving it out. `forward` keeps a full activation cache for every
    /// layer because `backward` needs all of it, and the
    /// attention-probability part of that cache is
    /// `num_layers * num_heads * context_len * effective_window` floats —
    /// at a long context that single term dwarfs every parameter in the
    /// model. Surfacing it is what lets the UI say "this config needs
    /// 3 GB" *before* the tab dies trying.
    ///
    /// Batch size doesn't appear here: `train.rs` runs one sequence at a
    /// time and accumulates gradients, so a bigger batch costs time, not
    /// activation memory.
    pub fn activation_bytes(&self) -> usize {
        usize::try_from(self.activation_bytes_wide()).unwrap_or(usize::MAX)
    }

    /// `activation_bytes` in 64 bits, for the same reason as `param_count_wide`.
    pub fn activation_bytes_wide(&self) -> u64 {
        let t = self.context_len as u64;
        let h = self.hidden_dim as u64;
        let f = self.ffn_dim() as u64;
        let band = self.effective_window() as u64;

        // Per layer, from model.rs's LayerCache: h_after_ple, normed1, q,
        // concat, h_after_attn, normed2 (6 x [T,h]), k and v (2 x [T,kv]),
        // gate and up (2 x [T,f]), the banded attention probabilities, and
        // the two per-row inv_rms vectors.
        let (mul, add) = (u64::saturating_mul, u64::saturating_add);
        let kv = self.kv_dim() as u64;
        let per_layer = [
            mul(6, mul(t, h)),
            mul(2, mul(t, kv)),
            mul(self.activation.ffn_matrices() as u64 - 1, mul(t, f)),
            mul(self.num_heads as u64, mul(t, band)),
            mul(2, t),
        ]
        .into_iter()
        .fold(0, add);
        // Plus the residual stream and final-norm cache, logits and
        // d_logits, and - generously - the handful of [T,h]/[T,f]
        // temporaries backward holds while walking one layer.
        let shared =
            [mul(9, mul(t, h)), mul(2, mul(t, self.vocab_size() as u64)), mul(3, mul(t, f))].into_iter().fold(0, add);

        mul(add(mul(self.num_layers as u64, per_layer), shared), 4)
    }

    /// Rough memory estimate in bytes, f32 throughout (WebGPU's baseline
    /// numeric type). `training` accounts for gradients plus Adam's two
    /// moment buffers (~4x the raw weight bytes) *and* the per-step
    /// activation memory from `activation_bytes`.
    /// How much work the tiled matmul kernels dispatch for this shape,
    /// as a multiple of the arithmetic the shape actually needs.
    ///
    /// The kernels compute a 64x64 block of output per workgroup (see
    /// `shaders/linear.wgsl`), so a dimension that is not a multiple of
    /// 64 still costs a whole extra tile of mostly-idle threads. Both
    /// dimensions count and they multiply: the token count is the row
    /// dimension of every matmul in a step and the hidden size is the
    /// column dimension, so a shape off the grid on both pays the waste
    /// twice. 516 x 516 dispatches 9 x 9 tiles where 8.06 x 8.06 of work
    /// exists — 1.19, against 1.01 for 512 x 512.
    ///
    /// Returns 1.0 for a shape that fits the grid exactly. Nothing
    /// rejects a shape that does not; this is a few percent of every
    /// step forever, and worth being able to see before committing a
    /// run to it.
    pub fn tile_efficiency(&self) -> f64 {
        let tiles = |n: usize| n.div_ceil(GPU_TILE_SIZE) * GPU_TILE_SIZE;
        let (h, kv, ffn, t) = (self.hidden_dim, self.kv_dim(), self.ffn_dim(), self.context_len);
        let v = self.vocab_size();
        let layers = self.num_layers;
        // (contraction, output width, how many a step runs). The
        // contraction dimension is walked in slabs and does not pay tile
        // padding, so only rows and columns count here.
        let shapes = [
            (h, h, 2 * layers),                                      // Wq, Wo
            (h, kv, 2 * layers),                                     // Wk, Wv
            (h, ffn, (self.activation.ffn_matrices() - 1) * layers), // Wgate, Wup
            (ffn, h, layers),                                        // Wdown
            (h, v, 1),                                               // the tied output head
        ];
        let mut needed = 0.0f64;
        let mut dispatched = 0.0f64;
        for (k, n, times) in shapes {
            // In f64 before multiplying: the usize product wraps on wasm32.
            let work = |rows: usize, cols: usize| rows as f64 * k as f64 * cols as f64 * times as f64;
            needed += work(t, n);
            dispatched += work(tiles(t), tiles(n));
        }
        if needed == 0.0 {
            1.0
        } else {
            dispatched / needed
        }
    }

    pub fn memory_bytes(&self, training: bool) -> usize {
        usize::try_from(self.memory_bytes_wide(training)).unwrap_or(usize::MAX)
    }

    /// `memory_bytes` in 64 bits: what the page shows for a shape, which on
    /// wasm32 can be larger than any `usize`.
    pub fn memory_bytes_wide(&self, training: bool) -> u64 {
        let bytes_per_param = 4;
        let weight_bytes = self.param_count_wide().saturating_mul(bytes_per_param);
        if training {
            // weights + grad + adam.m + adam.v, plus one step's activations
            weight_bytes.saturating_mul(4).saturating_add(self.activation_bytes_wide())
        } else {
            weight_bytes
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn auto_vocab_follows_the_corpus_and_the_models_size() {
        let small =
            ModelConfig { hidden_dim: 384, num_layers: 6, num_heads: 6, num_kv_heads: 2, ..ModelConfig::default() };
        let large =
            ModelConfig { hidden_dim: 768, num_layers: 10, num_heads: 12, num_kv_heads: 4, ..ModelConfig::default() };
        let chars = 250_000_000;
        let (s, l) = (small.auto_vocab_size(chars), large.auto_vocab_size(chars));
        assert!(s < l, "a small model gets fewer rows: {s} vs {l}");
        assert!(l <= MAX_VOCAB_SIZE && s >= MIN_VOCAB_SIZE);
        // The embedding table stays inside its share of the parameters.
        let mut c = large;
        c.vocab_size = l;
        assert!((l * c.hidden_dim) as f64 <= 0.26 * c.param_count() as f64);
        // A little text supports few merges whatever the model.
        assert_eq!(large.auto_vocab_size(10_000), MIN_VOCAB_SIZE);
    }

    use super::*;

    #[test]
    fn a_shape_on_the_tile_grid_wastes_nothing_on_its_own_dimensions() {
        let c = ModelConfig {
            num_layers: 8,
            hidden_dim: 384,
            num_heads: 6,
            num_kv_heads: 2,
            context_len: 256,
            local_window: 256,
            vocab_size: 8192,
            ..Default::default()
        };
        // 384, 256, 128 and 8192 are all multiples of 64; only the ffn
        // dimension (1024) has to be checked, and it is one too.
        assert!((c.tile_efficiency() - 1.0).abs() < 1e-9, "{}", c.tile_efficiency());
    }

    #[test]
    fn being_off_the_grid_on_both_dimensions_multiplies() {
        let both = ModelConfig {
            num_layers: 12,
            hidden_dim: 516,
            num_heads: 6,
            num_kv_heads: 2,
            context_len: 516,
            local_window: 256,
            vocab_size: 8192,
            ..Default::default()
        };
        let one = ModelConfig { context_len: 512, ..both };
        let neither = ModelConfig { hidden_dim: 512, num_heads: 8, context_len: 512, ..both };
        assert!(both.tile_efficiency() > 1.15, "{}", both.tile_efficiency());
        assert!(one.tile_efficiency() < both.tile_efficiency());
        assert!(neither.tile_efficiency() < 1.02, "{}", neither.tile_efficiency());
    }

    #[test]
    fn default_config_is_valid() {
        assert!(ModelConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_heads_not_dividing_hidden() {
        let cfg = ModelConfig { hidden_dim: 100, num_heads: 3, num_kv_heads: 3, ..Default::default() };
        assert!(matches!(cfg.validate(), Err(ConfigError::HeadsMustDivideHidden { .. })));
    }

    #[test]
    fn rejects_kv_heads_that_do_not_divide_heads() {
        let cfg = ModelConfig { num_heads: 6, num_kv_heads: 4, hidden_dim: 96, ..Default::default() };
        assert!(matches!(cfg.validate(), Err(ConfigError::KvHeadsMustDivideHeads { .. })));
        let ok = ModelConfig { num_heads: 6, num_kv_heads: 3, hidden_dim: 96, ..Default::default() };
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn grouped_query_attention_shrinks_the_parameter_count() {
        let mha = ModelConfig { num_heads: 8, num_kv_heads: 8, hidden_dim: 256, ..Default::default() };
        let gqa = ModelConfig { num_kv_heads: 2, ..mha };
        assert!(gqa.param_count() < mha.param_count());
        assert_eq!(gqa.kv_dim(), 2 * gqa.head_dim());
    }

    #[test]
    fn per_layer_embeddings_dominate_at_a_bpe_vocabulary() {
        // The reason use_ple defaults to false now: one PLE table per
        // layer is the size of the whole input embedding.
        let off =
            ModelConfig { hidden_dim: 256, num_heads: 8, num_kv_heads: 8, vocab_size: 8192, ..Default::default() };
        let on = ModelConfig { use_ple: true, ..off };
        assert!(on.param_count() > 2 * off.param_count());
    }

    #[test]
    fn rejects_odd_head_dim() {
        // hidden_dim / num_heads = 5, odd -> RoPE can't pair dims.
        let cfg = ModelConfig { hidden_dim: 10, num_heads: 2, num_kv_heads: 2, ..Default::default() };
        assert!(matches!(cfg.validate(), Err(ConfigError::HeadDimMustBeEven { .. })));
    }

    #[test]
    fn ffn_dim_is_multiple_of_32() {
        let cfg = ModelConfig::default();
        assert_eq!(cfg.ffn_dim() % 32, 0);
        assert_eq!(cfg.ffn_dim(), 352); // 128*8/3 = 341.33 -> ceil to 352
        let relu = ModelConfig { activation: Activation::SquaredRelu, ..cfg };
        assert_eq!(relu.ffn_dim(), 512);
    }

    #[test]
    fn param_count_grows_with_layers() {
        let small = ModelConfig { num_layers: 2, ..Default::default() };
        let big = ModelConfig { num_layers: 8, ..Default::default() };
        assert!(big.param_count() > small.param_count());
    }

    #[test]
    fn sharing_layers_shrinks_the_parameter_count_without_changing_depth() {
        let dense = ModelConfig { num_layers: 8, ..Default::default() };
        let shared = ModelConfig { layer_sharing: LayerSharing::UniformGroups { unique_layers: 2 }, ..dense };
        assert!(shared.param_count() < dense.param_count());
        // Sharing trades parameters for repetition, not depth: both still
        // run every one of the 8 depth positions' own activations.
        assert_eq!(shared.num_layers, dense.num_layers);
        assert_eq!(shared.unique_layer_count(), 2);
        let layout = shared.layer_layout(None);
        assert_eq!(layout.depth(), 8);
        assert_eq!(layout.group(0), 0);
        assert_eq!(layout.group(3), 0);
        assert_eq!(layout.group(4), 1);
        assert_eq!(layout.group(7), 1);
    }

    #[test]
    fn rejects_unique_layers_that_does_not_divide_num_layers() {
        let cfg = ModelConfig {
            num_layers: 8,
            layer_sharing: LayerSharing::UniformGroups { unique_layers: 3 },
            ..Default::default()
        };
        assert!(matches!(cfg.validate(), Err(ConfigError::UniqueLayersMustDivideNumLayers { .. })));
    }

    #[test]
    fn recurrent_core_layout_repeats_the_shared_group_and_shrinks_with_fewer_loops() {
        let cfg = ModelConfig {
            num_layers: 6, // 1 prelude + 4 max loops + 1 coda
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 1,
                coda_layers: 1,
                core_loop_min: 2,
                core_loop_max: 4,
            },
            ..Default::default()
        };
        assert!(cfg.validate().is_ok(), "{:?}", cfg.validate());
        assert_eq!(cfg.unique_layer_count(), 3); // prelude + core + coda

        let max = cfg.layer_layout(None);
        assert_eq!(max.depth(), 6);
        assert_eq!(max.group(0), 0); // prelude
        assert_eq!(max.group(1), 1); // core, every loop shares group 1
        assert_eq!(max.group(2), 1);
        assert_eq!(max.group(3), 1);
        assert_eq!(max.group(4), 1);
        assert_eq!(max.group(5), 2); // coda

        let short = cfg.layer_layout(Some(2));
        assert_eq!(short.depth(), 4); // 1 prelude + 2 core loops + 1 coda
        assert_eq!(short.group(0), 0);
        assert_eq!(short.group(1), 1);
        assert_eq!(short.group(2), 1);
        assert_eq!(short.group(3), 2);

        // Out-of-range requests clamp rather than building an
        // unbuildable layout.
        assert_eq!(cfg.layer_layout(Some(0)).depth(), 1 + 2 + 1);
        assert_eq!(cfg.layer_layout(Some(99)).depth(), 1 + 4 + 1);
    }

    #[test]
    fn recurrent_core_rejects_a_depth_that_does_not_match_prelude_plus_max_loops_plus_coda() {
        let cfg = ModelConfig {
            num_layers: 6,
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 1,
                coda_layers: 1,
                core_loop_min: 2,
                core_loop_max: 3, // 1 + 3 + 1 = 5, not 6
            },
            ..Default::default()
        };
        assert!(matches!(cfg.validate(), Err(ConfigError::RecurrentCoreDepthMismatch { .. })));
    }

    #[test]
    fn recurrent_core_rejects_an_inverted_loop_range() {
        let cfg = ModelConfig {
            num_layers: 5,
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 1,
                coda_layers: 1,
                core_loop_min: 4,
                core_loop_max: 3,
            },
            ..Default::default()
        };
        assert!(matches!(cfg.validate(), Err(ConfigError::CoreLoopRangeInverted { .. })));
    }

    #[test]
    fn effective_window_clamps_to_context_len() {
        let cfg = ModelConfig { context_len: 100, local_window: 1000, ..Default::default() };
        assert_eq!(cfg.effective_window(), 100);
        let cfg2 = ModelConfig { context_len: 1000, local_window: 128, ..Default::default() };
        assert_eq!(cfg2.effective_window(), 128);
    }

    #[test]
    fn rejects_a_config_too_big_for_a_wasm_heap() {
        // The largest shape the UI's own input limits allowed: 16 layers,
        // 1024 nodes, 16 heads, full 4096-token attention. Its activation
        // cache alone is ~20 GB, which used to be reported to the user as
        // "3.1 GB while training" and then simply killed the tab.
        let cfg = ModelConfig {
            num_layers: 16,
            hidden_dim: 1024,
            num_heads: 16,
            num_kv_heads: 16,
            context_len: 4096,
            local_window: 4096,
            ..Default::default()
        };
        assert!(cfg.validate().is_ok());
        assert!(matches!(cfg.check_fits_browser(), Err(ConfigError::TooLarge { .. })));
        assert!(ModelConfig::default().check_fits_browser().is_ok());
        let needed = cfg.memory_bytes_wide(true);
        assert!(cfg.check_memory(needed).is_ok());
        assert!(matches!(cfg.check_memory(needed - 1), Err(ConfigError::TooLarge { .. })));
    }

    #[test]
    fn a_shape_past_the_address_space_saturates_instead_of_wrapping() {
        // usize wraps on wasm32 at 4 GiB; at this size even 64 bits would.
        let cfg = ModelConfig {
            num_layers: 1 << 20,
            hidden_dim: 1 << 20,
            num_heads: 16,
            num_kv_heads: 16,
            context_len: 1 << 20,
            local_window: 1 << 20,
            ..Default::default()
        };
        assert!(cfg.param_count() > 1 << 60);
        assert_eq!(cfg.memory_bytes(false), usize::MAX);
        assert_eq!(cfg.memory_bytes(true), usize::MAX);
        assert!(matches!(cfg.check_fits_browser(), Err(ConfigError::TooLarge { .. })));
        assert!(cfg.tile_efficiency().is_finite());
    }

    #[test]
    fn the_wide_estimates_hold_what_a_32_bit_usize_cannot() {
        let cfg = ModelConfig {
            num_layers: 32,
            hidden_dim: 4096,
            num_heads: 32,
            num_kv_heads: 32,
            context_len: 512,
            local_window: 512,
            ..Default::default()
        };
        let params = cfg.param_count_wide();
        assert!(params > u64::from(u32::MAX), "{params}");
        assert_eq!(cfg.memory_bytes_wide(false), params * 4);
        assert_eq!(cfg.memory_bytes_wide(true), params * 16 + cfg.activation_bytes_wide());
        assert_eq!(cfg.param_count() as u64, params);
    }

    #[test]
    fn rejects_zero_local_window() {
        let cfg = ModelConfig { local_window: 0, ..Default::default() };
        assert!(matches!(cfg.validate(), Err(ConfigError::TooSmall { field: "local_window", .. })));
    }

    #[test]
    fn training_memory_includes_optimizer_state_and_activations() {
        let cfg = ModelConfig::default();
        assert_eq!(cfg.memory_bytes(true), cfg.memory_bytes(false) * 4 + cfg.activation_bytes());
    }

    #[test]
    fn activation_memory_follows_the_window_not_context_squared() {
        // The whole point of sliding-window attention: doubling the
        // context at a fixed window must not quadruple anything.
        let narrow = ModelConfig { context_len: 2048, local_window: 128, ..Default::default() };
        let wide = ModelConfig { context_len: 4096, local_window: 128, ..Default::default() };
        assert!(
            wide.activation_bytes() < narrow.activation_bytes() * 3,
            "narrow={} wide={}",
            narrow.activation_bytes(),
            wide.activation_bytes()
        );
        // ...whereas full attention at that context genuinely is enormous
        // next to the weights, and the estimate has to say so.
        let full = ModelConfig { context_len: 4096, local_window: 4096, ..Default::default() };
        assert!(full.activation_bytes() > 10 * full.memory_bytes(false));
    }

    #[test]
    fn small_config_stays_under_a_few_tens_of_mb() {
        let cfg = ModelConfig {
            num_layers: 4,
            hidden_dim: 128,
            num_heads: 4,
            num_kv_heads: 4,
            context_len: 256,
            local_window: 256,
            ..Default::default()
        };
        // Byte-level vocab keeps embedding/PLE tables tiny (tens of KB
        // each); the attention/MLP matrices dominate the weights, and the
        // per-step activation cache is the same order again at this
        // context length. Both together still fit comfortably in a browser
        // tab - unlike the long-context configs the UI also allows, which
        // is exactly why the estimate counts activations at all.
        assert!(cfg.memory_bytes(true) < 48 * 1024 * 1024);
        assert!(cfg.memory_bytes(true) > cfg.memory_bytes(false) * 4);
    }

    #[test]
    fn a_model_can_be_loaded_to_generate_that_is_too_big_to_train_in_a_tab() {
        let cfg =
            ModelConfig { num_layers: 24, hidden_dim: 768, num_heads: 12, num_kv_heads: 4, ..ModelConfig::default() };
        assert!(cfg.check_fits_browser().is_err());
        assert!(cfg.check_generates_in_browser().is_ok());
    }
}

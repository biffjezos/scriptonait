//! One file that holds everything needed to run the model: its shape,
//! its weights, and the tokenizer those weights were trained against.
//!
//! Keeping the tokenizer *inside* the checkpoint is the point. Token id
//! 4,312 means whatever the merge list says it means; weights trained
//! against one vocabulary and run against another produce fluent-looking
//! nonsense with no error anywhere. Shipping them as one file makes that
//! mismatch impossible to construct by accident — the browser fetches a
//! single `.ckpt` and cannot get half of it.
//!
//! ```text
//!   magic   "SCCK"
//!   u32     format version
//!   u32     num_layers, hidden_dim, num_heads, num_kv_heads,
//!           context_len, local_window, vocab_size
//!   f32     rope_theta
//!   u32     use_ple (0/1)
//!   u32     layer sharing: a tag, then that variant's own numbers
//!           (see `write_layer_sharing`)
//!   u32     activation id length, then that many bytes of id
//!           (`swiglu`, `geglu`, `squared_relu`)
//!   u64     training step
//!   u64     tokens this model has been trained on, cumulative
//!   u32     planned total steps for the schedule, 0 = none set
//!   f32     plateau-cut multiplier on the learning rate, 1.0 = none
//!   u32     weight dtype: 0 = f32, 1 = bf16
//!   u32     tokenizer length, then that many bytes (hmmly-ml-llm-tokenizer format, magic HMTK)
//!   u32     weight length in bytes, then the weights
//! ```
//!
//! ## bf16
//!
//! The copy served to browsers is stored as bf16 — the top 16 bits of
//! each f32 — which halves the download for a file people wait on before
//! the page can do anything. bf16 rather than f16 because the conversion
//! is a shift and a rounding add in each direction, with no subnormal or
//! overflow handling to get subtly wrong: bf16 has f32's exponent range
//! and simply fewer mantissa bits. Inference at this model size doesn't
//! miss them (it is what large models are *trained* in), and the trainer
//! keeps f32 on disk for its own checkpoints, so nothing accumulates
//! rounding across a resume.
//!
//! Optimizer state is deliberately *not* here: it is three times the
//! size of the weights, and the GPU trainer keeps it in device memory
//! for the life of the run rather than round-tripping it through a
//! file.

use crate::bf16::from_bf16;
use crate::config::{LayerSharing, ModelConfig};
use crate::model::ModelWeights;
use crate::ops::OrText;
use crate::tokenizer::Tokenizer;
use hmmly_ml_llm_ops::Activation;

const MAGIC: &[u8; 4] = b"SCCK";
/// The one format this build reads and writes. A checkpoint records its
/// activation by id and carries its tokenizer in hmmly-ml's format, so a file
/// from before either was written is refused rather than guessed at: there is
/// no legacy reader.
const VERSION: u32 = 8;

/// How the weights are stored in a checkpoint file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightDtype {
    /// Full precision. What the trainer writes for its own resumes.
    F32,
    /// Half the bytes, same exponent range. What the site ships.
    Bf16,
}

impl WeightDtype {
    fn tag(self) -> u32 {
        match self {
            WeightDtype::F32 => 0,
            WeightDtype::Bf16 => 1,
        }
    }

    fn from_tag(tag: u32) -> Result<Self, String> {
        match tag {
            0 => Ok(WeightDtype::F32),
            1 => Ok(WeightDtype::Bf16),
            other => Err(format!("unknown weight dtype {other}")),
        }
    }
}

pub struct Checkpoint {
    pub config: ModelConfig,
    pub weights: ModelWeights,
    pub tokenizer: Tokenizer,
    /// Training step these weights came from, so a resumed run picks the
    /// learning-rate schedule back up where it left off instead of
    /// restarting warmup.
    pub step: u64,
    /// Tokens this model has been trained on, summed over every step of
    /// every run, and 0 when the file predates the count.
    ///
    /// The step count cannot stand in for this. A step is one batch, and
    /// a batch is however many sequences the machine could afford that
    /// day — so "step 4,573" means four times as much training at batch
    /// four as at batch one, and multiplying the step count by whatever
    /// the batch size happens to be *now* gets both runs wrong. This is
    /// the number that actually says how trained a model is, so it is
    /// counted as it happens and carried with the weights.
    pub tokens_seen: u64,
    /// The schedule's planned total steps, 0 when none has ever been set
    /// (files older than v4, or a model nobody has given a plan to yet).
    ///
    /// Carried here rather than left in memory so a resumed run continues
    /// the same absolute schedule — warmup already done, decay already
    /// under way — instead of restarting one anchored to whatever step it
    /// happens to resume at.
    pub planned_steps: u32,
    /// The plateau-cut multiplier on the learning rate, 1.0 (untouched)
    /// on files older than v4. See `train::TrainConfig::plateau_scale`.
    pub plateau_scale: f32,
}

/// Write a checkpoint from borrowed parts, at the requested width.
///
/// Borrowed, and streaming, for one reason: a 38M-parameter model is
/// 153 MB of f32 weights. Cloning them to build a `Checkpoint`, then
/// serializing that to an f32 `Vec`, then converting that to bf16, holds
/// four copies at once inside a wasm heap that also contains the live
/// weights and the copy just downloaded from the GPU. That is around
/// 750 MB, it is how an export ends in `rust_oom`, and an allocation
/// failure in wasm is not an error anybody catches — it aborts the
/// module and takes the model with it.
///
/// This holds one copy: the output.
#[allow(clippy::too_many_arguments)]
pub fn write_checkpoint(
    config: &ModelConfig,
    weights: &ModelWeights,
    tokenizer: &Tokenizer,
    step: u64,
    tokens_seen: u64,
    planned_steps: u32,
    plateau_scale: f32,
    dtype: WeightDtype,
) -> Vec<u8> {
    let tokenizer_bytes = tokenizer.to_bytes();
    let bf16 = dtype == WeightDtype::Bf16;
    let weight_len = weights.param_count() * if bf16 { 2 } else { 4 };
    let mut out = Vec::with_capacity(64 + tokenizer_bytes.len() + weight_len);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    for value in [
        config.num_layers,
        config.hidden_dim,
        config.num_heads,
        config.num_kv_heads,
        config.context_len,
        config.local_window,
        config.vocab_size,
    ] {
        out.extend_from_slice(&(value as u32).to_le_bytes());
    }
    out.extend_from_slice(&config.rope_theta.to_le_bytes());
    out.extend_from_slice(&u32::from(config.use_ple).to_le_bytes());
    write_layer_sharing(&mut out, config.layer_sharing);
    let activation = config.activation.id().as_bytes();
    out.extend_from_slice(&(activation.len() as u32).to_le_bytes());
    out.extend_from_slice(activation);
    out.extend_from_slice(&step.to_le_bytes());
    out.extend_from_slice(&tokens_seen.to_le_bytes());
    out.extend_from_slice(&planned_steps.to_le_bytes());
    out.extend_from_slice(&plateau_scale.to_le_bytes());
    out.extend_from_slice(&dtype.tag().to_le_bytes());
    out.extend_from_slice(&(tokenizer_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&tokenizer_bytes);
    out.extend_from_slice(&(weight_len as u32).to_le_bytes());
    weights.write_into(&mut out, bf16);
    out
}

/// `LayerSharing` (v6+): a tag, then that variant's own numbers.
/// `Off` is exactly one u32 wide, the same width v5's plain
/// `unique_layers` scalar always was — which is what lets the v2/v3/v4
/// "still loads" tests below cut precisely that width to simulate a file
/// with no layer-sharing field at all, unchanged by this version bump.
fn write_layer_sharing(out: &mut Vec<u8>, sharing: LayerSharing) {
    match sharing {
        LayerSharing::Off => out.extend_from_slice(&0u32.to_le_bytes()),
        LayerSharing::UniformGroups { unique_layers } => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(unique_layers as u32).to_le_bytes());
        }
        LayerSharing::RecurrentCore { prelude_layers, coda_layers, core_loop_min, core_loop_max } => {
            out.extend_from_slice(&2u32.to_le_bytes());
            for value in [prelude_layers, coda_layers, core_loop_min, core_loop_max] {
                out.extend_from_slice(&(value as u32).to_le_bytes());
            }
        }
    }
}

fn read_layer_sharing(r: &mut Reader) -> Result<LayerSharing, String> {
    match r.u32()? {
        0 => Ok(LayerSharing::Off),
        1 => Ok(LayerSharing::UniformGroups { unique_layers: r.u32()? as usize }),
        2 => Ok(LayerSharing::RecurrentCore {
            prelude_layers: r.u32()? as usize,
            coda_layers: r.u32()? as usize,
            core_loop_min: r.u32()? as usize,
            core_loop_max: r.u32()? as usize,
        }),
        other => Err(format!("unknown layer sharing tag {other}")),
    }
}

impl Checkpoint {
    /// Serialize at full precision — the trainer's own format.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_bytes_with(WeightDtype::F32)
    }

    /// Serialize with the weights in `dtype`. `Bf16` is what gets
    /// published to the site.
    pub fn to_bytes_with(&self, dtype: WeightDtype) -> Vec<u8> {
        write_checkpoint(
            &self.config,
            &self.weights,
            &self.tokenizer,
            self.step,
            self.tokens_seen,
            self.planned_steps,
            self.plateau_scale,
            dtype,
        )
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = Reader { bytes, at: 0 };
        if r.take(4)? != MAGIC {
            return Err("not a scriptonait checkpoint".to_string());
        }
        let version = r.u32()?;
        if version != VERSION {
            return Err(format!("checkpoint format version {version}, expected {VERSION}"));
        }
        let num_layers = r.u32()? as usize;
        let hidden_dim = r.u32()? as usize;
        let num_heads = r.u32()? as usize;
        let num_kv_heads = r.u32()? as usize;
        let context_len = r.u32()? as usize;
        let local_window = r.u32()? as usize;
        let vocab_size = r.u32()? as usize;
        let rope_theta = r.f32()?;
        let use_ple = r.u32()? != 0;
        let layer_sharing = read_layer_sharing(&mut r)?;
        let activation_len = r.u32()? as usize;
        let activation_id = std::str::from_utf8(r.take(activation_len)?)
            .map_err(|_| "checkpoint activation id is not text".to_string())?;
        let activation = Activation::from_id(activation_id)
            .ok_or_else(|| format!("checkpoint names an unknown activation {activation_id:?}"))?;
        let config = ModelConfig {
            num_layers,
            hidden_dim,
            num_heads,
            num_kv_heads,
            context_len,
            local_window,
            vocab_size,
            rope_theta,
            use_ple,
            layer_sharing,
            activation,
        };
        config.validate().map_err(|e| format!("checkpoint config is invalid: {e}"))?;
        let step = r.u64()?;
        let tokens_seen = r.u64()?;
        let planned_steps = r.u32()?;
        let plateau_scale = r.f32()?;
        let dtype = WeightDtype::from_tag(r.u32()?)?;

        let tokenizer_len = r.u32()? as usize;
        let tokenizer = Tokenizer::from_bytes(r.take(tokenizer_len)?).or_text()?;
        // The one consistency check that matters: if these disagree, the
        // model is indexing an embedding table with ids from a different
        // vocabulary.
        if tokenizer.vocab_size() != config.vocab_size {
            return Err(format!(
                "checkpoint is inconsistent: config says vocab_size {}, its tokenizer has {}",
                config.vocab_size,
                tokenizer.vocab_size()
            ));
        }

        let weight_len = r.u32()? as usize;
        let stored = r.take(weight_len)?;
        let weights = match dtype {
            WeightDtype::F32 => ModelWeights::from_bytes(stored, &config)?,
            WeightDtype::Bf16 => {
                if stored.len() % 2 != 0 {
                    return Err("bf16 weights have an odd byte count".to_string());
                }
                let widened: Vec<u8> = stored
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|c| from_bf16(u16::from_le_bytes(*c)).to_le_bytes())
                    .collect();
                ModelWeights::from_bytes(&widened, &config)?
            }
        };
        Ok(Checkpoint { config, weights, tokenizer, step, tokens_seen, planned_steps, plateau_scale })
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        // checked_add, not `self.at + n`: a corrupted or hand-edited length
        // field can be large enough to wrap a 32-bit usize (the real target
        // — wasm32 — not the 64-bit host `cargo test` runs on), which would
        // make an out-of-bounds request pass this check and then panic on
        // the slice below instead of returning this Err.
        let end = self.at.checked_add(n).filter(|&end| end <= self.bytes.len());
        let end = end.ok_or_else(|| {
            format!("checkpoint truncated: wanted {n} bytes at offset {}, file is {} bytes", self.at, self.bytes.len())
        })?;
        let slice = &self.bytes[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Checkpoint {
        let tokenizer = crate::tokenizer::learned(
            crate::tokenizer::TokenizerKind::Bpe,
            &[&"the cave and the fire and the shadows. ".repeat(30)],
            320,
        );
        let config = ModelConfig {
            num_layers: 2,
            hidden_dim: 16,
            num_heads: 4,
            num_kv_heads: 2,
            context_len: 32,
            local_window: 16,
            vocab_size: tokenizer.vocab_size(),
            rope_theta: 50000.0,
            use_ple: false,
            layer_sharing: LayerSharing::Off,
            activation: Activation::SwiGlu,
        };
        let weights = ModelWeights::init(&config, 5);
        Checkpoint {
            config,
            weights,
            tokenizer,
            step: 4242,
            tokens_seen: 9_000_000,
            planned_steps: 23_000,
            plateau_scale: 0.5,
        }
    }

    #[test]
    fn round_trips() {
        let original = sample();
        let restored = Checkpoint::from_bytes(&original.to_bytes()).unwrap();
        assert_eq!(restored.config, original.config);
        assert_eq!(restored.step, original.step);
        assert_eq!(restored.tokens_seen, original.tokens_seen);
        assert_eq!(restored.planned_steps, original.planned_steps);
        assert_eq!(restored.plateau_scale, original.plateau_scale);
        assert_eq!(restored.weights.to_bytes(), original.weights.to_bytes());
        assert_eq!(restored.tokenizer.to_bytes(), original.tokenizer.to_bytes());
    }

    #[test]
    fn every_activation_round_trips() {
        for activation in Activation::ALL {
            let mut original = sample();
            original.config.activation = activation;
            original.weights = ModelWeights::init(&original.config, 5);
            let restored = Checkpoint::from_bytes(&original.to_bytes()).unwrap();
            assert_eq!(restored.config.activation, activation);
            assert_eq!(restored.weights.to_bytes(), original.weights.to_bytes());
        }
    }

    #[test]
    fn an_older_format_version_is_refused() {
        let mut bytes = sample().to_bytes();
        bytes[4..8].copy_from_slice(&7u32.to_le_bytes());
        assert!(Checkpoint::from_bytes(&bytes).is_err());
    }

    #[test]
    fn an_unknown_activation_id_is_an_error() {
        let mut bytes = sample().to_bytes();
        let at = 8 + 7 * 4 + 4 + 4 + 4 + 4; // after layer sharing (Off) and the id length
        bytes[at] = b'x'; // "swiglu" -> "xwiglu"
        assert!(Checkpoint::from_bytes(&bytes).err().expect("must fail").contains("unknown activation"));
    }

    #[test]
    fn checkpoint_round_trips_with_uniform_groups() {
        let mut original = sample();
        original.config.num_layers = 4;
        original.config.layer_sharing = LayerSharing::UniformGroups { unique_layers: 2 };
        original.weights = ModelWeights::init(&original.config, 5);
        let restored = Checkpoint::from_bytes(&original.to_bytes()).unwrap();
        assert_eq!(restored.config, original.config);
        assert_eq!(restored.weights.layers.len(), 2);
        assert_eq!(restored.weights.to_bytes(), original.weights.to_bytes());
    }

    #[test]
    fn checkpoint_round_trips_with_recurrent_core() {
        let mut original = sample();
        original.config.num_layers = 5; // 1 prelude + 3 max loops + 1 coda
        original.config.layer_sharing =
            LayerSharing::RecurrentCore { prelude_layers: 1, coda_layers: 1, core_loop_min: 1, core_loop_max: 3 };
        original.weights = ModelWeights::init(&original.config, 5);
        let restored = Checkpoint::from_bytes(&original.to_bytes()).unwrap();
        assert_eq!(restored.config, original.config);
        assert_eq!(restored.weights.layers.len(), 3); // prelude + core + coda
        assert_eq!(restored.weights.to_bytes(), original.weights.to_bytes());
    }

    #[test]
    fn bf16_checkpoints_are_half_the_size_and_close_enough() {
        let original = sample();
        let f32_bytes = original.to_bytes();
        let bf16_bytes = original.to_bytes_with(WeightDtype::Bf16);
        // Only the weights shrink; the header and tokenizer don't.
        assert!(
            bf16_bytes.len() < f32_bytes.len() * 3 / 5,
            "bf16 file is {} bytes against f32's {}",
            bf16_bytes.len(),
            f32_bytes.len()
        );

        let restored = Checkpoint::from_bytes(&bf16_bytes).unwrap();
        assert_eq!(restored.config, original.config);
        assert_eq!(restored.step, original.step);
        let (restored_bytes, original_bytes) = (restored.weights.to_bytes(), original.weights.to_bytes());
        let worst = restored_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .zip(original_bytes.as_chunks::<4>().0)
            .map(|(a, b)| (f32::from_le_bytes(*a) - f32::from_le_bytes(*b)).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 0.01, "bf16 weights drifted by {worst}");
    }

    #[test]
    fn rejects_a_truncated_file() {
        let bytes = sample().to_bytes();
        for cut in [0, 4, 20, bytes.len() / 2, bytes.len() - 1] {
            assert!(Checkpoint::from_bytes(&bytes[..cut]).is_err(), "accepted a {cut}-byte file");
        }
    }

    #[test]
    fn take_rejects_a_length_that_would_overflow_the_read_offset() {
        // Not reachable through Checkpoint::from_bytes's own u32 length
        // fields on this 64-bit host (usize is 64-bit here, so `self.at +
        // n` never overflows for any value a u32 can hold) — the same
        // math wraps on the real target, wasm32, where usize is 32-bit.
        // Reader::take is tested directly, at an offset near usize::MAX,
        // so the overflow guard is verified on every host regardless.
        let bytes = [0u8; 8];
        let mut r = Reader { bytes: &bytes, at: usize::MAX - 2 };
        assert!(r.take(10).is_err(), "an overflowing take() should error, not panic");
    }

    #[test]
    fn rejects_a_foreign_file() {
        assert!(Checkpoint::from_bytes(b"not a checkpoint at all").is_err());
    }

    #[test]
    fn rejects_a_tokenizer_that_does_not_match_the_config() {
        // The failure this format exists to prevent: weights indexed by
        // one vocabulary, run against another.
        let mut original = sample();
        original.config.vocab_size += 1;
        original.weights = ModelWeights::init(&original.config, 5);
        let err = match Checkpoint::from_bytes(&original.to_bytes()) {
            Err(e) => e,
            Ok(_) => panic!("accepted a checkpoint whose tokenizer and config disagree"),
        };
        assert!(err.contains("inconsistent"), "unexpected error: {err}");
    }
}

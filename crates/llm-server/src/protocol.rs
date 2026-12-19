//! Wire shapes shared between this server and `frontend/backend/
//! remote-backend.js`. Deliberately mirrors what the page already sends
//! `worker.js` for the same actions (`upsert-source`'s `{id, text,
//! isHtml}`, `train`'s settings, `train-progress`/`train-stopped`'s
//! event shape) so the client's existing `onStream` handlers need no
//! new parsing logic to accept them from a remote source instead of a
//! local Worker.

use serde::{Deserialize, Serialize};

/// One corpus source, exactly the shape the page already sends
/// `upsert-source` (see `frontend/worker.js`).
#[derive(Deserialize)]
pub struct SourceUpload {
    pub id: String,
    pub text: String,
    #[serde(rename = "isHtml", default)]
    pub is_html: bool,
    /// What the source's instruction lines say it is about.
    #[serde(default)]
    pub subject: String,
    /// How often the source is drawn relative to the others.
    #[serde(default = "default_weight")]
    pub weight: f32,
    /// A document already on the server's volume (its `/library` id) to use
    /// instead of `text`, prepared as plain text at `max_line_chars`.
    #[serde(default)]
    pub library: Option<String>,
    /// Lines put in front of a library document's text (the page's metadata header).
    #[serde(default)]
    pub header: String,
    #[serde(default)]
    pub max_line_chars: usize,
}

fn default_weight() -> f32 {
    1.0
}

#[derive(Deserialize)]
pub struct ModelConfigUpload {
    pub num_layers: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub context_len: usize,
    pub local_window: usize,
    #[serde(default)]
    pub layer_sharing: Option<String>,
    #[serde(default)]
    pub prelude_layers: Option<usize>,
    #[serde(default)]
    pub coda_layers: Option<usize>,
    #[serde(default)]
    pub core_loop_min: Option<usize>,
    #[serde(default)]
    pub core_loop_max: Option<usize>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    /// The feed-forward activation id (`swiglu`, `geglu`, `squared_relu`).
    pub activation: String,
    pub seed: u64,
    /// Number of distinct weight sets for Uniform Groups sharing.
    /// Optional for older clients; absent means no sharing.
    /// Recurrent Core uses the explicit layer_sharing/prelude/coda/loop
    /// fields above.
    pub unique_layers: Option<usize>,
}

/// Exactly one of `config`/`checkpoint_base64` must be set: a fresh
/// model shape, or an existing checkpoint (the same bf16/f32 wire format
/// `llm_core::checkpoint` already reads and writes locally) to resume
/// training on. `sources` is the corpus snapshot uploaded once at
/// session creation — see the "snapshot at start, edits wait" design
/// note: this server never sees a source added or changed after this.
#[derive(Deserialize)]
pub struct CreateSessionRequest {
    pub config: Option<ModelConfigUpload>,
    pub checkpoint_base64: Option<String>,
    #[serde(default)]
    pub sources: Vec<SourceUpload>,
    /// An earlier session whose stored corpus this one starts from, keeping
    /// only the sources in `keep_ids`; the response lists what it holds so
    /// the page uploads only the rest.
    pub reuse_from: Option<String>,
    #[serde(default)]
    pub keep_ids: Vec<String>,
}

/// The most tokens one generation may produce. The same ceiling the length
/// guard puts on a generation that asks for no length (`max_tokens` 0), so 0
/// and the cap never disagree: a generation, and the text its job holds, is
/// never longer than this.
pub const MAX_GENERATION_TOKENS: usize = 8192;
/// The longest prompt, and the longest extra context, in characters.
pub const MAX_PROMPT_CHARS: usize = 20_000;
const MAX_TEMPERATURE: f32 = 10.0;
const MAX_REPETITION_PENALTY: f32 = 10.0;
const MAX_TOP_K: usize = 100_000;

/// A generation from a session's model: the sampling settings the page's
/// Inference panel holds, and the prompt.
#[derive(Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default)]
    pub extra_context: String,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    #[serde(default)]
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    /// 0 leaves the length to the prompt.
    #[serde(default)]
    pub max_tokens: usize,
    /// 0 is the model's own maximum.
    #[serde(default)]
    pub core_loops: usize,
}

impl GenerateRequest {
    /// Refuses, with the reason, what the sampler or the budget cannot take.
    /// The one check, made before a job starts. `core_loops` needs none: the
    /// model clamps it to the range its shape was sized for.
    pub fn validate(&self) -> Result<(), String> {
        for (name, text) in [("prompt", &self.prompt), ("extra_context", &self.extra_context)] {
            if text.chars().count() > MAX_PROMPT_CHARS {
                return Err(format!("{name} is longer than {MAX_PROMPT_CHARS} characters"));
            }
        }
        if self.max_tokens > MAX_GENERATION_TOKENS {
            return Err(format!("max_tokens is above {MAX_GENERATION_TOKENS}"));
        }
        let in_range = |value: f32, low: f32, high: f32| value.is_finite() && value >= low && value <= high;
        if !in_range(self.temperature, 0.0, MAX_TEMPERATURE) {
            return Err(format!("temperature must be between 0 and {MAX_TEMPERATURE}"));
        }
        if self.top_k > MAX_TOP_K {
            return Err(format!("top_k is above {MAX_TOP_K}"));
        }
        if !(in_range(self.top_p, 0.0, 1.0) && self.top_p > 0.0) {
            return Err("top_p must be above 0 and at most 1".to_string());
        }
        if !(in_range(self.min_p, 0.0, 1.0) && self.min_p < 1.0) {
            return Err("min_p must be at least 0 and below 1".to_string());
        }
        if !(in_range(self.repetition_penalty, 0.0, MAX_REPETITION_PENALTY) && self.repetition_penalty > 0.0) {
            return Err(format!("repetition_penalty must be above 0 and at most {MAX_REPETITION_PENALTY}"));
        }
        Ok(())
    }
}

/// More sources for a session that already exists: a corpus too big for
/// one request goes up in pieces, each of these, before training starts.
#[derive(Deserialize)]
pub struct AddSourcesRequest {
    pub sources: Vec<SourceUpload>,
}

/// `vocab_size` 0 means: compute it from the model's shape and the corpus.
/// `tokenizer` is a kind name (`bpe` or `unigram`); it has no default, so a
/// request always says which one it wants.
#[derive(Deserialize)]
pub struct LearnVocabularyRequest {
    #[serde(default)]
    pub vocab_size: usize,
    pub tokenizer: String,
}

#[derive(Serialize)]
pub struct BenchmarkRowOut {
    pub batch_size: usize,
    pub ms_per_step: f64,
    pub tokens_per_second: f64,
}

#[derive(Serialize)]
pub struct BenchmarkResponse {
    pub batch_size: usize,
    pub rows: Vec<BenchmarkRowOut>,
}

#[derive(Serialize)]
pub struct AddSourcesResponse {
    pub sources: usize,
    /// The length, in UTF-16 units, of every source built from the library.
    pub built: Vec<BuiltSource>,
}

#[derive(Serialize)]
pub struct BuiltSource {
    pub id: String,
    pub chars: usize,
}

#[derive(Serialize)]
pub struct CreateSessionResponse {
    #[serde(rename = "sessionId")]
    pub session_id: String,
    pub vocab_size: u32,
    pub params: f64,
    /// Sources already stored for this session, with their length in
    /// UTF-16 units (what a page's `string.length` counts).
    pub have: Vec<SourceHave>,
}

#[derive(Serialize)]
pub struct SourceHave {
    pub id: String,
    pub chars: usize,
    pub subject: String,
    pub weight: f32,
}

/// Mirrors `readTrainingSettings()`'s own fields (`frontend/app.js`) as
/// closely as this server's smaller v1 loop needs them — no held-out
/// loss, plateau detection, or advice yet (see this crate's own README
/// note in `main.rs`); just the numbers a step and a schedule need.
#[derive(Deserialize)]
pub struct TrainStartRequest {
    pub batch_size: u32,
    pub peak_learning_rate: f32,
    pub max_steps: u32,
    /// The lifetime step the schedule's stage began at; `max_steps` then
    /// counts from here.
    #[serde(default)]
    pub start_step: u64,
    #[serde(default)]
    pub weight_decay: f32,
    #[serde(default = "default_grad_clip")]
    pub grad_clip: f32,
    /// How often to emit a `train-progress` event, in milliseconds —
    /// same idea as `worker.js`'s `PROGRESS_INTERVAL_MS`.
    #[serde(default = "default_progress_interval_ms")]
    pub progress_interval_ms: u64,
    /// Seconds the page may stay silent before the run is stopped and
    /// saved; the page's own setting, sent again whenever it changes.
    #[serde(default)]
    pub idle_timeout_seconds: Option<u64>,
    /// Share of training windows served as instruction examples, moving
    /// linearly from start to end over `max_steps`.
    #[serde(default)]
    pub instruction_share_start: f32,
    #[serde(default)]
    pub instruction_share_end: f32,
    /// "even" or "size", as the page's Source balance setting.
    #[serde(default)]
    pub source_balance: String,
    /// Share of windows that start at a source's opening.
    #[serde(default)]
    pub boundary_sample_rate: Option<f32>,
    /// Steps between held-out loss measurements; 0 measures never.
    #[serde(default)]
    pub metrics_every: u64,
}

/// What a run in flight may be told to change. Every field is optional:
/// only those present are applied, the rest keep their value.
#[derive(Deserialize, Default)]
pub struct TrainSettingsPatch {
    pub batch_size: Option<u32>,
    pub peak_learning_rate: Option<f32>,
    pub max_steps: Option<u32>,
    pub weight_decay: Option<f32>,
    pub grad_clip: Option<f32>,
    pub instruction_share_start: Option<f32>,
    pub instruction_share_end: Option<f32>,
    pub source_balance: Option<String>,
    pub boundary_sample_rate: Option<f32>,
    pub metrics_every: Option<u64>,
}

#[derive(Deserialize)]
pub struct SettingsRequest {
    pub idle_timeout_seconds: u64,
}

#[derive(Serialize)]
pub struct StatusResponse {
    /// "training", "ready" (in memory, not training) or "snapshot" (on the
    /// server's volume only).
    pub state: &'static str,
    pub step: Option<u64>,
}

fn default_grad_clip() -> f32 {
    1.0
}

fn default_progress_interval_ms() -> u64 {
    250
}

/// One event on the training-progress stream (`GET /session/:id/train/
/// events`, Server-Sent Events). Field names match `worker.js`'s own
/// `post('train-progress', {...})`/`post('train-stopped', {...})`
/// payloads so `remote-backend.js` can hand these to the exact same
/// `onStream` handlers `app.js` already has wired up for local training.
#[derive(Serialize, Clone)]
#[serde(tag = "type")]
pub enum TrainEvent {
    #[serde(rename = "train-progress")]
    Progress {
        step: u64,
        loss: f32,
        #[serde(rename = "gradNorm")]
        grad_norm: f32,
        lr: f32,
        #[serde(rename = "tokensPerSecond")]
        tokens_per_second: f64,
        #[serde(rename = "elapsedSeconds")]
        elapsed_seconds: f64,
        #[serde(rename = "fractionDone")]
        fraction_done: f64,
        /// This step's batch, in draw order: `{id, excerpt}` per window, the
        /// same as the browser's trainer reports.
        sources: serde_json::Value,
    },
    /// What the server is doing between steps: building, sampling, ending,
    /// saving. The page shows it as the run's status.
    #[serde(rename = "train-phase")]
    Phase { step: u64, text: String },
    /// The held-out loss, and the loss on training text drawn the same way,
    /// both on the same fixed windows every time. Measured on the server so
    /// a model too large for the page still has them.
    #[serde(rename = "train-metrics")]
    Metrics {
        step: u64,
        #[serde(rename = "validationLoss")]
        validation_loss: f32,
        #[serde(rename = "trainingProbe")]
        training_probe: f32,
    },
    #[serde(rename = "train-stopped")]
    Stopped { step: u64, reason: String },
}

impl TrainEvent {
    pub fn step(&self) -> u64 {
        match self {
            TrainEvent::Progress { step, .. }
            | TrainEvent::Phase { step, .. }
            | TrainEvent::Metrics { step, .. }
            | TrainEvent::Stopped { step, .. } => *step,
        }
    }
}

#[derive(Serialize)]
pub struct HealthResponse {
    pub ok: bool,
    pub adapter: String,
    pub backend: String,
    #[serde(rename = "deviceType")]
    pub device_type: String,
    #[serde(rename = "isSoftware")]
    pub is_software: bool,
    /// The kernel variant a CUDA device runs.
    #[serde(rename = "kernelVariant")]
    pub kernel_variant: Option<String>,
}

#[derive(Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> GenerateRequest {
        GenerateRequest {
            prompt: "a story".to_string(),
            extra_context: String::new(),
            temperature: 0.9,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.1,
            seed: 1,
            max_tokens: 0,
            core_loops: 0,
        }
    }

    fn refused(change: impl FnOnce(&mut GenerateRequest)) -> String {
        let mut req = request();
        change(&mut req);
        req.validate().expect_err("the request is outside the limits")
    }

    #[test]
    fn a_request_inside_the_limits_is_accepted() {
        assert!(request().validate().is_ok());
    }

    #[test]
    fn a_request_at_exactly_the_limits_is_accepted() {
        let mut req = request();
        req.max_tokens = MAX_GENERATION_TOKENS;
        req.prompt = "x".repeat(MAX_PROMPT_CHARS);
        req.extra_context = "y".repeat(MAX_PROMPT_CHARS);
        req.temperature = MAX_TEMPERATURE;
        req.top_k = MAX_TOP_K;
        req.top_p = 1.0;
        req.min_p = 0.0;
        req.repetition_penalty = MAX_REPETITION_PENALTY;
        assert!(req.validate().is_ok());
    }

    #[test]
    fn each_request_outside_the_limits_is_refused_with_its_reason() {
        assert!(refused(|r| r.max_tokens = MAX_GENERATION_TOKENS + 1).contains("max_tokens"));
        assert!(refused(|r| r.max_tokens = 4_000_000_000).contains("max_tokens"));
        assert!(refused(|r| r.prompt = "x".repeat(MAX_PROMPT_CHARS + 1)).contains("prompt"));
        assert!(refused(|r| r.extra_context = "x".repeat(MAX_PROMPT_CHARS + 1)).contains("extra_context"));
        assert!(refused(|r| r.temperature = -0.1).contains("temperature"));
        assert!(refused(|r| r.temperature = f32::NAN).contains("temperature"));
        assert!(refused(|r| r.temperature = MAX_TEMPERATURE + 0.1).contains("temperature"));
        assert!(refused(|r| r.top_k = MAX_TOP_K + 1).contains("top_k"));
        assert!(refused(|r| r.top_p = 0.0).contains("top_p"));
        assert!(refused(|r| r.top_p = 1.1).contains("top_p"));
        assert!(refused(|r| r.min_p = -0.1).contains("min_p"));
        assert!(refused(|r| r.min_p = 1.0).contains("min_p"));
        assert!(refused(|r| r.repetition_penalty = 0.0).contains("repetition_penalty"));
        assert!(refused(|r| r.repetition_penalty = f32::INFINITY).contains("repetition_penalty"));
    }
}

/// One projection to time: `rows` inputs of `input` values to `output` values.
#[derive(Deserialize)]
pub struct KernelCase {
    pub rows: usize,
    pub input: usize,
    pub output: usize,
}

/// One attention to time over `rows` positions.
#[derive(Deserialize)]
pub struct AttentionKernelCase {
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
}

/// Which shapes to time and how many timed runs of each. The shapes come
/// from the model's shape in Settings, not from a list kept here.
#[derive(Deserialize)]
pub struct KernelBenchmarkRequest {
    pub cases: Vec<KernelCase>,
    pub attention: Vec<AttentionKernelCase>,
    pub runs: usize,
}

impl KernelBenchmarkRequest {
    pub fn validate(&self) -> Result<(), String> {
        if self.cases.is_empty() || self.cases.len() > 16 || self.attention.len() > 4 {
            return Err("cases must hold 1 to 16 shapes and attention at most 4".into());
        }
        for a in &self.attention {
            let named = [
                ("rows", a.rows),
                ("heads", a.heads),
                ("kv_heads", a.kv_heads),
                ("head_dim", a.head_dim),
                ("window", a.window),
            ];
            if let Some((name, value)) = named.iter().find(|(_, d)| !(1..=65536).contains(d)) {
                return Err(format!("attention {name} is {value}; it must be 1 to 65536"));
            }
            if a.heads % a.kv_heads != 0 {
                return Err(format!("attention heads ({}) must be a multiple of kv_heads ({})", a.heads, a.kv_heads));
            }
            if a.head_dim > 256 {
                return Err(format!("attention head_dim is {}; the kernels support at most 256", a.head_dim));
            }
            if a.rows.saturating_mul(a.heads).saturating_mul(a.head_dim) > 1 << 26 {
                return Err(format!(
                    "attention {} rows x {} heads x {} head_dim does not fit the benchmark's buffers",
                    a.rows, a.heads, a.head_dim
                ));
            }
        }
        if !(1..=50).contains(&self.runs) {
            return Err("runs must be 1 to 50".into());
        }
        for c in &self.cases {
            let named = [("rows", c.rows), ("input", c.input), ("output", c.output)];
            if let Some((name, value)) = named.iter().find(|(_, d)| !(1..=65536).contains(d)) {
                return Err(format!("{}x{}x{}: {name} is {value}; it must be 1 to 65536", c.rows, c.input, c.output));
            }
            if c.rows.saturating_mul(c.input).max(c.output.saturating_mul(c.input)).max(c.rows.saturating_mul(c.output))
                > 1 << 28
            {
                return Err(format!(
                    "{}x{}x{} does not fit the benchmark's buffers (a matrix may hold at most {} values)",
                    c.rows,
                    c.input,
                    c.output,
                    1u64 << 28
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod kernel_benchmark_tests {
    use super::*;

    #[test]
    fn a_refused_shape_names_the_dimension_and_its_value() {
        let zero_output = KernelBenchmarkRequest {
            cases: vec![KernelCase { rows: 2048, input: 1024, output: 0 }],
            attention: vec![],
            runs: 5,
        };
        let err = zero_output.validate().unwrap_err();
        assert!(err.contains("output is 0") && err.contains("2048x1024x0"), "{err}");
    }

    fn request(rows: usize, runs: usize) -> KernelBenchmarkRequest {
        KernelBenchmarkRequest { cases: vec![KernelCase { rows, input: 512, output: 512 }], attention: vec![], runs }
    }

    #[test]
    fn a_kernel_benchmark_request_is_bounded() {
        assert!(request(2048, 5).validate().is_ok());
        assert!(request(0, 5).validate().is_err());
        assert!(request(2048, 0).validate().is_err());
        assert!(request(2048, 51).validate().is_err());
        assert!(request(65537, 5).validate().is_err());
        assert!(KernelBenchmarkRequest { cases: vec![], attention: vec![], runs: 5 }.validate().is_err());
        let mut with_attention = request(2048, 5);
        with_attention.attention =
            vec![AttentionKernelCase { rows: 512, heads: 8, kv_heads: 2, head_dim: 64, window: 512 }];
        assert!(with_attention.validate().is_ok());
        with_attention.attention[0].kv_heads = 3;
        assert!(with_attention.validate().is_err(), "heads must be a multiple of kv_heads");
    }
}

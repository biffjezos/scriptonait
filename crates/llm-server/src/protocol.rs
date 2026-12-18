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

/// More sources for a session that already exists: a corpus too big for
/// one request goes up in pieces, each of these, before training starts.
#[derive(Deserialize)]
pub struct AddSourcesRequest {
    pub sources: Vec<SourceUpload>,
}

/// `vocab_size` 0 means: compute it from the model's shape and the corpus.
#[derive(Deserialize)]
pub struct LearnVocabularyRequest {
    #[serde(default)]
    pub vocab_size: usize,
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
    #[serde(rename = "train-stopped")]
    Stopped { step: u64, reason: String },
}

impl TrainEvent {
    pub fn step(&self) -> u64 {
        match self {
            TrainEvent::Progress { step, .. } | TrainEvent::Stopped { step, .. } => *step,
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
}

#[derive(Serialize)]
pub struct ErrorResponse {
    pub error: String,
}

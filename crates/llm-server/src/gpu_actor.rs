//! The one thread that ever touches the GPU.
//!
//! `GpuContext` carries `Cell`/`RefCell` fields (`dispatch_count`, the
//! params pool) inherited from its browser-tab origin, where nothing
//! needed to be thread-safe because JS is single-threaded. Sharing it
//! across axum's multi-threaded tokio runtime the way the wasm side
//! shares it across async callbacks on one JS thread would be unsound —
//! so instead of trying to make `GpuContext` `Sync`, this crate never
//! shares it at all: one dedicated OS thread owns it, every request that
//! needs the GPU sends a `Command` and awaits a reply, and the actor
//! processes exactly one thing at a time. That is the same one-thing-
//! at-a-time rule `wasm-app`'s own `busy` guard enforces client-side,
//! just enforced structurally here instead of by a flag anyone could
//! forget to check.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use tokio::sync::{broadcast, oneshot};

use hmmly_compute::ComputeDevice;
use hmmly_ml_llm::CudaLlmTrainer;
use hmmly_tokenizer::Tokenizer;
use llm_core::checkpoint::{Checkpoint, WeightDtype};
use llm_core::config::ModelConfig;
use llm_core::corpus::Corpus;
use llm_core::model::ModelWeights;
use llm_core::rng::Rng;
use llm_core::train::TrainConfig;
use llm_cuda::CudaLlmDevice;
use llm_gpu::{GpuContext, GpuTrainer};

pub enum Backend {
    Wgpu,
    Cuda { ordinal: u32 },
}
enum GpuBackend {
    Wgpu(GpuContext),
    Cuda(CudaLlmDevice),
}

impl GpuBackend {
    fn label(&self) -> &'static str {
        match self {
            Self::Wgpu(_) => "WebGPU",
            Self::Cuda(_) => "CUDA",
        }
    }
}

#[derive(Clone, Copy)]
struct StepReport {
    loss: f32,
    grad_norm: f32,
    lr: f32,
    tokens: usize,
}

enum SessionTrainer {
    Wgpu(Box<GpuTrainer>),
    Cuda(Box<CudaLlmTrainer>),
}

struct StepOptions {
    lr: f32,
    weight_decay: f32,
    grad_clip: f32,
    core_loops: Option<usize>,
}
impl SessionTrainer {
    fn new(
        backend: &GpuBackend,
        config: &ModelConfig,
        weights: &ModelWeights,
        context_len: usize,
    ) -> Result<Self, String> {
        match backend {
            GpuBackend::Wgpu(device) => GpuTrainer::new(device, config, weights, context_len)
                .map(Box::new)
                .map(Self::Wgpu)
                .map_err(|error| error.to_string()),
            GpuBackend::Cuda(device) => CudaLlmTrainer::new(device, *config, weights).map(Box::new).map(Self::Cuda),
        }
    }
    fn train_step(
        &mut self,
        backend: &GpuBackend,
        inputs: &[u32],
        targets: &[u32],
        options: StepOptions,
    ) -> Result<StepReport, String> {
        let StepOptions { lr, weight_decay, grad_clip, core_loops } = options;
        match (self, backend) {
            (Self::Wgpu(trainer), GpuBackend::Wgpu(device)) => {
                let report = pollster::block_on(trainer.train_step(
                    device,
                    inputs,
                    targets,
                    lr,
                    weight_decay,
                    grad_clip,
                    core_loops,
                ))
                .map_err(|error| error.to_string())?;
                Ok(StepReport { loss: report.loss, grad_norm: report.grad_norm, lr: report.lr, tokens: report.tokens })
            }
            (Self::Cuda(trainer), GpuBackend::Cuda(device)) => {
                let report = trainer.train_batch_with_core_loops(
                    device,
                    inputs,
                    targets,
                    lr,
                    weight_decay,
                    grad_clip,
                    core_loops,
                )?;
                Ok(StepReport { loss: report.loss, grad_norm: report.grad_norm, lr, tokens: report.tokens })
            }
            _ => Err("session trainer does not match the selected GPU backend".into()),
        }
    }
    /// The mean loss over `inputs`/`targets` (whole sequences) with the
    /// current weights: no gradient, no update.
    fn eval_loss(&mut self, backend: &GpuBackend, inputs: &[u32], targets: &[u32]) -> Result<f32, String> {
        match (self, backend) {
            (Self::Wgpu(trainer), GpuBackend::Wgpu(device)) => {
                pollster::block_on(trainer.eval_loss(device, inputs, targets)).map_err(|error| error.to_string())
            }
            (Self::Cuda(trainer), GpuBackend::Cuda(device)) => trainer.eval_loss(device, inputs, targets),
            _ => Err("session trainer does not match the selected GPU backend".into()),
        }
    }

    fn optimizer_state_bytes(&self, backend: &GpuBackend) -> Result<Option<Vec<u8>>, String> {
        match (self, backend) {
            (Self::Cuda(trainer), GpuBackend::Cuda(device)) => trainer.optimizer_state_bytes(device).map(Some),
            (Self::Wgpu(_), GpuBackend::Wgpu(_)) => Ok(None),
            _ => Err("session trainer does not match the selected GPU backend".into()),
        }
    }

    fn restore_optimizer_state_bytes(&mut self, backend: &GpuBackend, bytes: &[u8]) -> Result<(), String> {
        match (self, backend) {
            (Self::Cuda(trainer), GpuBackend::Cuda(device)) => trainer.restore_optimizer_state_bytes(device, bytes),
            // wgpu has its own optimizer state representation; ignore a
            // CUDA sidecar when a session is deliberately moved back to wgpu.
            (Self::Wgpu(_), GpuBackend::Wgpu(_)) => Ok(()),
            _ => Err("session trainer does not match the selected GPU backend".into()),
        }
    }

    fn download_weights(&self, backend: &GpuBackend) -> Result<ModelWeights, String> {
        match (self, backend) {
            (Self::Wgpu(trainer), GpuBackend::Wgpu(device)) => {
                pollster::block_on(trainer.download_weights(device)).map_err(|error| error.to_string())
            }
            (Self::Cuda(trainer), GpuBackend::Cuda(device)) => trainer.download_weights(device),
            _ => Err("session trainer does not match the selected GPU backend".into()),
        }
    }
}

use crate::activity::Activity;
use crate::protocol::{SourceHave, TrainEvent, TrainSettingsPatch};

pub type SessionId = String;

/// How many buffered events a training run's broadcast channel holds. A
/// slow or momentarily-disconnected SSE client that falls this far
/// behind just misses the oldest ones and picks up from whatever is
/// current — a dropped progress tick is not something worth stalling
/// the actual training loop over.
const EVENT_CHANNEL_CAPACITY: usize = 64;

/// Where a training run's event sender lives so a `GET .../train/events`
/// request — a separate HTTP call from the one that started the run —
/// can find it and subscribe. Shared directly between the GPU thread
/// and axum's async handlers rather than routed through `Command`,
/// since subscribing needs no GPU involvement at all: any clone of a
/// `broadcast::Sender` can mint new receivers on its own.
/// A run's event channel, and how it ended once it has. The channel only
/// delivers what is sent after a subscriber arrives, and the page subscribes
/// after `train/start` has answered, so a run that ends first (a short run, or
/// one that fails at once) would never be heard to end. `finished` is what a
/// late subscriber gets instead.
struct RunEvents {
    tx: broadcast::Sender<TrainEvent>,
    finished: Option<TrainEvent>,
    /// What a page that connects mid-run needs to pick the run up: the
    /// settings it is running under (as changed since it began) and how its
    /// loss has gone, thinned so a long run stays small.
    settings: TrainSettings,
    history: Vec<ProgressPoint>,
    latest: Option<TrainEvent>,
    /// The last thing the run said it was doing, and at which step.
    phase: Option<(u64, String)>,
    /// The latest held-out measurement (a `TrainEvent::Metrics`).
    metrics: Option<TrainEvent>,
}

/// One point of a run's loss curve.
#[derive(Clone, serde::Serialize)]
pub struct ProgressPoint {
    pub step: u64,
    pub loss: f32,
    pub lr: f32,
}

/// How many points of loss history a run keeps. At the cap every other point
/// is dropped, so the curve keeps its whole length at half the resolution.
const HISTORY_CAPACITY: usize = 2000;

impl RunEvents {
    fn record(&mut self, event: &TrainEvent) {
        if let TrainEvent::Progress { step, loss, lr, .. } = event {
            if self.history.len() >= HISTORY_CAPACITY {
                let mut keep = false;
                self.history.retain(|_| {
                    keep = !keep;
                    keep
                });
            }
            self.history.push(ProgressPoint { step: *step, loss: *loss, lr: *lr });
            self.latest = Some(event.clone());
        }
        if matches!(event, TrainEvent::Metrics { .. }) {
            self.metrics = Some(event.clone());
        }
    }
}

/// A run, as `GET /sessions` reports it.
#[derive(serde::Serialize)]
pub struct RunSummary {
    pub id: SessionId,
    /// "training", "finished" (ended, weights still held) or "snapshot"
    /// (stopped for silence; on the volume only).
    pub state: &'static str,
    pub step: Option<u64>,
    pub reason: Option<String>,
    pub settings: Option<TrainSettings>,
    pub history: Vec<ProgressPoint>,
    pub latest: Option<TrainEvent>,
    pub phase: Option<String>,
    pub metrics: Option<TrainEvent>,
}

type EventRegistry = Arc<Mutex<HashMap<SessionId, RunEvents>>>;

/// What `GET /session/:id/train/events` follows.
pub enum TrainStream {
    /// The run is going: its events from now on.
    /// `current` is what the run last said (its phase, its latest metrics), so a
    /// page that connects mid-run starts with it.
    Live { receiver: broadcast::Receiver<TrainEvent>, current: Vec<TrainEvent> },
    /// The run already ended: this is its closing event.
    Finished(TrainEvent),
}

struct Session {
    config: ModelConfig,
    weights: ModelWeights,
    corpus: Corpus,
    rng: Rng,
    trainer: Option<SessionTrainer>,
    cuda_optimizer_state: Option<Vec<u8>>,
    step: u64,
    tokens_seen: u64,
    /// The corpus is text on the server's volume, brought into memory only
    /// while something needs it. `corpus` holds just the tokenizer while
    /// `loaded` is false. Without a data directory it always stays loaded.
    loaded: bool,
    source_ids: std::collections::HashSet<String>,
    chunks: u32,
    last_used: Instant,
}

/// How long a loaded corpus stays in memory after its last use, so the
/// vocabulary, benchmark and training steps of one start do not each read
/// and tokenize it again.
const KEEP_LOADED_SECONDS: u64 = 60;

#[derive(serde::Serialize, serde::Deserialize)]
struct StoredSource {
    id: String,
    text: String,
    is_html: bool,
    #[serde(default)]
    subject: String,
    #[serde(default = "one")]
    weight: f32,
}

fn one() -> f32 {
    1.0
}

/// Hand one source, with its instruction subject and sampling weight, to a corpus.
fn upsert(corpus: &mut Corpus, id: &str, text: &str, is_html: bool, subject: &str, weight: f32) -> Result<(), String> {
    corpus.upsert(id, text, is_html).map_err(|e| format!("could not tokenize source {id}: {e}"))?;
    corpus.set_subject(id, subject);
    corpus.set_weight(id, weight);
    Ok(())
}

pub fn sources_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.sources"))
}

fn store_sources(dir: &Path, id: &str, chunk: u32, sources: &[SourceSpec]) -> Result<(), String> {
    let stored: Vec<StoredSource> = sources
        .iter()
        .map(|s| StoredSource {
            id: s.id.clone(),
            text: s.text.clone(),
            is_html: s.is_html,
            subject: s.subject.clone(),
            weight: s.weight,
        })
        .collect();
    write_stored(dir, id, chunk, &stored)
}

fn write_stored(dir: &Path, id: &str, chunk: u32, stored: &[StoredSource]) -> Result<(), String> {
    let folder = sources_path(dir, id);
    std::fs::create_dir_all(&folder).map_err(|e| format!("could not create {}: {e}", folder.display()))?;
    let json = serde_json::to_vec(stored).map_err(|e| e.to_string())?;
    let path = folder.join(format!("{chunk:06}.json"));
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, json).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("could not move {}: {e}", path.display()))?;
    Ok(())
}

fn chunk_files(folder: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = match std::fs::read_dir(folder) {
        Ok(entries) => entries.filter_map(|e| e.ok().map(|e| e.path())).collect(),
        Err(_) => Vec::new(),
    };
    files.retain(|p| p.extension().map(|e| e == "json").unwrap_or(false));
    files.sort();
    files
}

/// Start `to`'s stored corpus from `from`'s, keeping only `keep` ids. A
/// later chunk wins over an earlier one for the same id, as when loading.
/// Returns what is now stored (id, length in UTF-16 units) and how many
/// chunks were written.
fn reuse_sources(dir: &Path, from: &str, to: &str, keep: &[String]) -> Result<(Vec<SourceHave>, u32), String> {
    let keep: std::collections::HashSet<&str> = keep.iter().map(String::as_str).collect();
    let mut have: HashMap<String, SourceHave> = HashMap::new();
    let mut written = 0;
    for file in chunk_files(&sources_path(dir, from)) {
        let bytes = std::fs::read(&file).map_err(|e| format!("could not read {}: {e}", file.display()))?;
        let stored: Vec<StoredSource> =
            serde_json::from_slice(&bytes).map_err(|e| format!("could not parse {}: {e}", file.display()))?;
        let kept: Vec<StoredSource> = stored.into_iter().filter(|s| keep.contains(s.id.as_str())).collect();
        for source in &kept {
            have.insert(
                source.id.clone(),
                SourceHave {
                    id: source.id.clone(),
                    chars: source.text.encode_utf16().count(),
                    subject: source.subject.clone(),
                    weight: source.weight,
                },
            );
        }
        if !kept.is_empty() {
            write_stored(dir, to, written, &kept)?;
            written += 1;
        }
    }
    Ok((have.into_values().collect(), written))
}

/// Keep the newest session left on the volume that is not in memory and
/// delete the rest, so abandoned runs cannot fill the disk.
fn prune_old(dir: &Path, sessions: &HashMap<SessionId, Session>, current: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut newest: HashMap<String, std::time::SystemTime> = HashMap::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let Some(id) = name.strip_suffix(".ckpt").or_else(|| name.strip_suffix(".sources")) else { continue };
        if sessions.contains_key(id) || id == current {
            continue;
        }
        let modified = entry.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
        let slot = newest.entry(id.to_string()).or_insert(modified);
        if modified > *slot {
            *slot = modified;
        }
    }
    let mut ids: Vec<(String, std::time::SystemTime)> = newest.into_iter().collect();
    ids.sort_by_key(|id| std::cmp::Reverse(id.1));
    for (id, _) in ids.into_iter().skip(1) {
        let _ = std::fs::remove_file(snapshot_path(dir, &id));
        let _ = std::fs::remove_file(optimizer_state_path(dir, &id));
        let _ = std::fs::remove_dir_all(sources_path(dir, &id));
        println!("removed the stored files of old session {id}");
    }
}

/// The session with this id, its stored text read back in and marked as
/// just used. The one lookup every command that works on a session starts
/// with.
fn loaded_session<'a>(
    sessions: &'a mut HashMap<SessionId, Session>,
    id: &str,
    persist: &Persist,
) -> Result<&'a mut Session, String> {
    let session = sessions.get_mut(id).ok_or_else(|| format!("no session {id}"))?;
    ensure_loaded(session, id, persist)?;
    Ok(session)
}

/// Read the stored text back into the session's corpus, if it is not there.
fn ensure_loaded(session: &mut Session, id: &str, persist: &Persist) -> Result<(), String> {
    session.last_used = Instant::now();
    if session.loaded {
        return Ok(());
    }
    let Some(dir) = &persist.data_dir else { return Ok(()) };
    for file in chunk_files(&sources_path(dir, id)) {
        let bytes = std::fs::read(&file).map_err(|e| format!("could not read {}: {e}", file.display()))?;
        let stored: Vec<StoredSource> =
            serde_json::from_slice(&bytes).map_err(|e| format!("could not parse {}: {e}", file.display()))?;
        for source in stored {
            upsert(&mut session.corpus, &source.id, &source.text, source.is_html, &source.subject, source.weight)?;
        }
    }
    session.loaded = true;
    Ok(())
}

/// Drop the corpus from memory; the text stays on the volume.
fn unload_corpus(session: &mut Session, persist: &Persist) {
    if persist.data_dir.is_none() || !session.loaded {
        return;
    }
    let tokenizer = session.corpus.tokenizer().clone();
    session.corpus = Corpus::with_tokenizer(tokenizer);
    session.loaded = false;
}

#[derive(Clone, serde::Serialize)]
pub struct TrainSettings {
    pub batch_size: u32,
    pub peak_learning_rate: f32,
    pub max_steps: u32,
    /// The lifetime step a new stage began at; 0 when the plan is the whole run.
    pub start_step: u64,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub progress_interval_ms: u64,
    pub instruction_share_start: f32,
    pub instruction_share_end: f32,
    pub source_balance: String,
    pub boundary_sample_rate: Option<f32>,
    /// Steps between held-out loss measurements; 0 measures never.
    pub metrics_every: u64,
}

impl TrainSettings {
    /// The learning-rate schedule these settings describe.
    fn train_config(&self) -> TrainConfig {
        TrainConfig {
            lr: self.peak_learning_rate,
            total_steps: self.max_steps as u64,
            warmup_steps: TrainConfig::warmup_for(self.max_steps.max(1) as u64),
            start_step: self.start_step,
            weight_decay: self.weight_decay,
            grad_clip: self.grad_clip,
            ..TrainConfig::default()
        }
    }

    /// Applies what `patch` carries. Refuses a value that cannot be used
    /// (and changes nothing) rather than quietly keeping the old one.
    fn apply(&mut self, patch: &TrainSettingsPatch) -> Result<(), String> {
        let positive = |name: &str, value: Option<f32>| match value {
            Some(v) if !(v.is_finite() && v > 0.0) => Err(format!("{name} must be above 0")),
            _ => Ok(()),
        };
        if patch.batch_size == Some(0) {
            return Err("batch_size must be above 0".to_string());
        }
        if patch.max_steps == Some(0) {
            return Err("max_steps must be above 0".to_string());
        }
        positive("peak_learning_rate", patch.peak_learning_rate)?;
        positive("grad_clip", patch.grad_clip)?;
        for (name, value) in [
            ("instruction_share_start", patch.instruction_share_start),
            ("instruction_share_end", patch.instruction_share_end),
            ("boundary_sample_rate", patch.boundary_sample_rate),
        ] {
            if matches!(value, Some(v) if !(0.0..=1.0).contains(&v)) {
                return Err(format!("{name} must be between 0 and 1"));
            }
        }
        if matches!(patch.weight_decay, Some(v) if !(v.is_finite() && v >= 0.0)) {
            return Err("weight_decay must not be negative".to_string());
        }
        if let Some(v) = patch.batch_size {
            self.batch_size = v;
        }
        if let Some(v) = patch.peak_learning_rate {
            self.peak_learning_rate = v;
        }
        if let Some(v) = patch.max_steps {
            self.max_steps = v;
        }
        if let Some(v) = patch.weight_decay {
            self.weight_decay = v;
        }
        if let Some(v) = patch.grad_clip {
            self.grad_clip = v;
        }
        if let Some(v) = patch.instruction_share_start {
            self.instruction_share_start = v;
        }
        if let Some(v) = patch.instruction_share_end {
            self.instruction_share_end = v;
        }
        if let Some(v) = &patch.source_balance {
            self.source_balance = v.clone();
        }
        if patch.boundary_sample_rate.is_some() {
            self.boundary_sample_rate = patch.boundary_sample_rate;
        }
        if let Some(v) = patch.metrics_every {
            self.metrics_every = v;
        }
        Ok(())
    }
}

pub struct HealthInfo {
    /// The kernel variant a CUDA device runs; `None` on other backends.
    pub kernel_variant: Option<String>,
    /// The CUDA kernel class of the card; `None` on other backends.
    pub compute_class: Option<String>,
    pub adapter: String,
    pub backend: String,
    pub device_type: String,
    pub is_software: bool,
    /// The device's memory, when it can say.
    pub memory_bytes: Option<u64>,
}

/// One corpus source, plain enough to cross the actor channel — see the
/// module doc on `SessionSpec` for why this can't carry a built `Corpus`
/// instead.
pub struct SourceSpec {
    pub id: String,
    pub text: String,
    pub is_html: bool,
    pub subject: String,
    pub weight: f32,
}

/// Either shape a session can start from: a fresh model at some config,
/// or an existing checkpoint to resume. Kept as plain data (a `Copy`
/// config/seed, or raw checkpoint bytes) rather than the `ModelWeights`/
/// `Corpus` those actually build, for the same reason `SessionSpec`
/// itself is plain data.
pub enum SessionOrigin {
    Fresh { config: ModelConfig, seed: u64 },
    Checkpoint { bytes: Vec<u8> },
}

/// What `POST /session` hands the actor: everything needed to build a
/// session, but nothing that isn't `Send`. `llm_core::corpus::Corpus`
/// holds an `Rc<HashSet<String>>` (its cached word vocabulary) and so is
/// itself `!Send` — a `Command` carrying a built `Corpus` would make
/// `Command`, and therefore this whole actor's channel, `!Send` too,
/// which axum's handlers need transitively through `AppState`. So a
/// `Corpus` is never built until it's already on the actor thread:
/// `handle()`'s `CreateSession` arm builds one from this spec's plain
/// strings, it never crosses the channel.
pub struct SessionSpec {
    pub origin: SessionOrigin,
    pub sources: Vec<SourceSpec>,
    /// An earlier session to take its stored corpus from, and the source
    /// ids to keep of it.
    pub reuse: Option<(String, Vec<String>)>,
}

/// One batch size's timing from `Command::Benchmark`.
pub struct BenchmarkRow {
    pub batch_size: usize,
    pub ms_per_step: f64,
    pub tokens_per_second: f64,
}

/// What the server measured on its own device: every batch size tried,
/// and the one a run should use.
pub struct BenchmarkResult {
    pub batch_size: usize,
    pub rows: Vec<BenchmarkRow>,
}

/// What a generation needs of a session: its weights as a checkpoint, and
/// which tokens its corpus contains (a generation never emits any other).
pub struct GenerationModel {
    pub checkpoint: Vec<u8>,
    pub seen_tokens: Vec<bool>,
    /// False while the corpus holds no tokens at all: there is nothing to generate from.
    pub has_text: bool,
}

pub struct SessionStatus {
    pub step: u64,
    pub training: bool,
}

/// Where sessions go when the page has been silent too long, and how to
/// tell. `data_dir` is the server's volume; without one a timed-out run
/// is stopped but its session stays in memory.
pub struct Persist {
    pub data_dir: Option<PathBuf>,
    pub activity: Arc<Activity>,
}

pub fn optimizer_state_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.cudaopt"))
}

pub fn snapshot_path(dir: &Path, id: &str) -> PathBuf {
    dir.join(format!("{id}.ckpt"))
}

/// The ids of the snapshots on the volume.
pub fn snapshot_ids(dir: &Path) -> Vec<SessionId> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            (path.extension().is_some_and(|e| e == "ckpt")).then(|| path.file_stem()?.to_str().map(str::to_string))?
        })
        .collect()
}

/// Windows in each fixed set: the held-out text and the same-shaped sample of
/// training text. The page's own trainer measures the same number.
const FIXED_SET_WINDOWS: usize = 16;

/// Held-out loss and the loss on training text drawn the same way, each over
/// the same windows every time. `None` when the corpus holds no held-out
/// text yet.
fn measure_fixed_sets(ctx: &GpuBackend, session: &mut Session) -> Result<Option<(f32, f32)>, String> {
    let t_len = session.config.context_len;
    let Some(held_out) = session.corpus.validation_batch(FIXED_SET_WINDOWS, t_len) else { return Ok(None) };
    let Some(probe) = session.corpus.training_probe_batch(FIXED_SET_WINDOWS, t_len) else { return Ok(None) };
    let trainer = session.trainer.as_mut().ok_or("no trainer is built")?;
    let validation_loss = trainer.eval_loss(ctx, &held_out.inputs, &held_out.targets)?;
    let training_probe = trainer.eval_loss(ctx, &probe.inputs, &probe.targets)?;
    Ok(Some((validation_loss, training_probe)))
}

fn checkpoint_bytes(session: &Session) -> Vec<u8> {
    llm_core::checkpoint::write_checkpoint(
        &session.config,
        &session.weights,
        session.corpus.tokenizer(),
        session.step,
        session.tokens_seen,
        0,
        1.0,
        WeightDtype::Bf16,
    )
}

fn generation_model(session: &Session) -> GenerationModel {
    GenerationModel {
        checkpoint: checkpoint_bytes(session),
        seen_tokens: session.corpus.seen_tokens().to_vec(),
        has_text: session.corpus.total_tokens() > 0,
    }
}

/// Copy the trained weights from the device into the session's own copy.
/// Mid-run they live only on the GPU.
fn pull_weights(ctx: &GpuBackend, session: &mut Session) {
    if let Some(trainer) = &session.trainer {
        if let Ok(weights) = trainer.download_weights(ctx) {
            session.weights = weights;
        }
    }
}

fn pull_optimizer_state(ctx: &GpuBackend, session: &mut Session) {
    if let Some(trainer) = &session.trainer {
        if let Ok(state) = trainer.optimizer_state_bytes(ctx) {
            session.cuda_optimizer_state = state;
        }
    }
}

/// Written beside its final name and renamed, so a crash mid-write never
/// leaves half a snapshot where a good one was.
fn save_snapshot(dir: &Path, id: &str, session: &Session) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    let path = snapshot_path(dir, id);
    let tmp = path.with_extension("ckpt.tmp");
    std::fs::write(&tmp, checkpoint_bytes(session)).map_err(|e| format!("could not write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("could not move {}: {e}", path.display()))?;
    let optimizer = optimizer_state_path(dir, id);
    if let Some(state) = &session.cuda_optimizer_state {
        let optimizer_tmp = optimizer.with_extension("cudaopt.tmp");
        std::fs::write(&optimizer_tmp, state)
            .map_err(|e| format!("could not write {}: {e}", optimizer_tmp.display()))?;
        std::fs::rename(&optimizer_tmp, &optimizer)
            .map_err(|e| format!("could not move {}: {e}", optimizer.display()))?;
    } else {
        let _ = std::fs::remove_file(optimizer);
    }
    Ok(())
}

/// What the kernel benchmark times: projections as (rows, input, output) and
/// attentions as (rows, heads, kv_heads, head_dim, window).
pub struct KernelCases {
    pub gemm: Vec<(usize, usize, usize)>,
    pub attention: Vec<(usize, usize, usize, usize, usize)>,
}

/// The CPU cases, then each CUDA kernel variant on `cases`. One result
/// shape for all of it; a backend with no kernel variants reports the CPU
/// cases only.
fn kernel_benchmark(
    ctx: &GpuBackend,
    cases: &KernelCases,
    runs: usize,
    data_dir: Option<&std::path::Path>,
    job: &crate::jobs::Job,
) -> Result<Vec<llm_core::bench::BenchResult>, String> {
    job.report("cpu", 0, 0);
    job.set_label("cpu cases".to_string());
    let start = std::time::Instant::now();
    let mut clock = || start.elapsed().as_secs_f64() * 1000.0;
    let mut results = llm_core::bench::run_cpu(&mut clock);
    job.report("kernels", 0, 0);
    #[cfg(feature = "cuda")]
    if let GpuBackend::Cuda(device) = ctx {
        use llm_cuda::bench::{AttentionCase, GemmCase};
        let gemm: Vec<_> = cases.gemm.iter().map(|&(rows, input, output)| GemmCase { rows, input, output }).collect();
        let attention: Vec<_> = cases
            .attention
            .iter()
            .map(|&(rows, heads, kv_heads, head_dim, window)| AttentionCase { rows, heads, kv_heads, head_dim, window })
            .collect();
        let mut progress = |done: usize, total: usize, label: &str| {
            job.report("kernels", done, total);
            job.set_label(label.to_string());
        };
        let timings = llm_cuda::bench::bench_device(device.info().ordinal, &gemm, &attention, runs, &mut progress)
            .map_err(|e| e.to_string())?;
        results.extend(timings.into_iter().map(|t| llm_core::bench::BenchResult {
            backend: "cuda".into(),
            id: t.id.into(),
            variant: t.variant,
            shape: t.shape,
            median_ms: t.median_ms,
            rate: t.rate,
            unit: t.unit.into(),
            max_error: Some(t.max_error),
            selected: false,
        }));
    }
    llm_core::bench::mark_selected(&mut results);
    #[cfg(feature = "cuda")]
    if let (GpuBackend::Cuda(device), Some(dir)) = (ctx, data_dir) {
        if let Some(variant) = llm_core::bench::chosen_variant(&results, "cuda", "linear_fwd") {
            crate::kernel_choice::save(dir, device.class().name(), &variant)?;
        }
    }
    job.report("done", 0, 0);
    job.set_label(String::new());
    Ok(results)
}

fn health_info(ctx: &GpuBackend) -> HealthInfo {
    match ctx {
        GpuBackend::Wgpu(device) => HealthInfo {
            kernel_variant: None,
            compute_class: None,
            adapter: device.adapter_name.clone(),
            backend: device.backend.clone(),
            device_type: device.device_type.clone(),
            is_software: device.is_software,
            memory_bytes: None,
        },
        GpuBackend::Cuda(device) => {
            let info = device.info();
            HealthInfo {
                kernel_variant: Some(device.variant().to_string()),
                compute_class: Some(device.class().name().to_string()),
                adapter: info.name.clone(),
                backend: "CUDA".into(),
                device_type: "DiscreteGpu".into(),
                is_software: false,
                memory_bytes: info.total_memory_bytes,
            }
        }
    }
}

pub struct SessionCreated {
    pub session_id: SessionId,
    pub vocab_size: u32,
    pub params: f64,
    pub have: Vec<SourceHave>,
}

enum Command {
    Health {
        reply: oneshot::Sender<HealthInfo>,
    },
    CreateSession {
        spec: SessionSpec,
        reply: oneshot::Sender<Result<SessionCreated, String>>,
    },
    AddSources {
        session_id: SessionId,
        sources: Vec<SourceSpec>,
        reply: oneshot::Sender<Result<usize, String>>,
    },
    LearnVocabulary {
        session_id: SessionId,
        /// 0 asks for the size computed from the model's shape and the corpus.
        vocab_size: usize,
        kind: hmmly_tokenizer::TokenizerKind,
        /// Told how far the learning has got, for the status poll.
        job: Arc<crate::jobs::Job>,
        reply: oneshot::Sender<Result<(usize, f64), String>>,
    },
    Benchmark {
        session_id: SessionId,
        ceiling_ms: f64,
        /// Told how far the timing has got, and the clock its deadline runs on.
        job: Arc<crate::jobs::Job>,
        reply: oneshot::Sender<Result<BenchmarkResult, String>>,
    },
    KernelBenchmark {
        cases: KernelCases,
        runs: usize,
        job: Arc<crate::jobs::Job>,
        reply: oneshot::Sender<Result<Vec<llm_core::bench::BenchResult>, String>>,
    },
    StartTraining {
        session_id: SessionId,
        settings: TrainSettings,
        /// Sent back once the run has either started for real or failed
        /// to — by the time this arrives, a `GET .../train/events`
        /// subscription (via the registry above) is already able to
        /// find the run's sender.
        reply: oneshot::Sender<Result<(), String>>,
    },
    StopTraining {
        session_id: SessionId,
    },
    /// Change the settings of the run in progress on this session; answers
    /// with the settings now in force.
    UpdateTrainSettings {
        session_id: SessionId,
        patch: TrainSettingsPatch,
        reply: oneshot::Sender<Result<TrainSettings, String>>,
    },
    GetGenerationModel {
        session_id: SessionId,
        reply: oneshot::Sender<Result<GenerationModel, String>>,
    },
    GetCheckpoint {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Vec<u8>, String>>,
    },
    GetOptimizerState {
        session_id: SessionId,
        reply: oneshot::Sender<Result<Vec<u8>, String>>,
    },
    DeleteSession {
        session_id: SessionId,
        reply: oneshot::Sender<Result<(), String>>,
    },
    Status {
        session_id: SessionId,
        reply: oneshot::Sender<Result<SessionStatus, String>>,
    },
}

/// Answer a command that arrived while the actor was mid-training-loop
/// with the same "busy" refusal `wasm-app`'s own guard gives — the GPU
/// is doing exactly one thing, and that thing isn't this request.
fn reject_busy(cmd: Command) {
    let busy = "the GPU is already busy with another operation — wait for it to finish, \
                or stop the training run first"
        .to_string();
    match cmd {
        Command::Health { reply } => {
            // No natural "busy" answer for a health check specifically;
            // dropping the reply just makes the caller's request fail
            // with a generic error, which is an acceptable rough edge —
            // Test Connection isn't a button anyone clicks *during* an
            // active run to begin with.
            drop(reply);
        }
        Command::CreateSession { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::AddSources { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::LearnVocabulary { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::Benchmark { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::KernelBenchmark { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::StartTraining { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::StopTraining { .. } => {
            // Handled inline by the training loop itself before this
            // function is ever reached for it — see run_training below.
        }
        Command::UpdateTrainSettings { reply, .. } => {
            let _ = reply.send(Err("no run is going on that session".to_string()));
        }
        Command::GetCheckpoint { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::GetGenerationModel { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::GetOptimizerState { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::DeleteSession { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
        Command::Status { reply, .. } => {
            let _ = reply.send(Err(busy));
        }
    }
}

#[derive(Clone)]
pub struct GpuActorHandle {
    tx: std_mpsc::Sender<Command>,
    events: EventRegistry,
}

impl GpuActorHandle {
    async fn call<T>(&self, build: impl FnOnce(oneshot::Sender<T>) -> Command) -> Result<T, String> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx.send(build(reply_tx)).map_err(|_| "the GPU thread has stopped running".to_string())?;
        reply_rx.await.map_err(|_| "the GPU thread dropped the request".to_string())
    }

    pub async fn health(&self) -> Result<HealthInfo, String> {
        self.call(|reply| Command::Health { reply }).await
    }

    pub async fn create_session(&self, spec: SessionSpec) -> Result<SessionCreated, String> {
        self.call(|reply| Command::CreateSession { spec, reply }).await?
    }

    pub async fn add_sources(&self, session_id: SessionId, sources: Vec<SourceSpec>) -> Result<usize, String> {
        self.call(|reply| Command::AddSources { session_id, sources, reply }).await?
    }

    /// Learn a vocabulary from the session's corpus and rebuild its (untrained)
    /// model around it. Returns the vocabulary size and parameter count.
    pub async fn learn_vocabulary(
        &self,
        session_id: SessionId,
        vocab_size: usize,
        kind: hmmly_tokenizer::TokenizerKind,
        job: Arc<crate::jobs::Job>,
    ) -> Result<(usize, f64), String> {
        self.call(|reply| Command::LearnVocabulary { session_id, vocab_size, kind, job, reply }).await?
    }

    /// Time this device's kernel variants on `cases` (rows, input, output),
    /// and the CPU reference cases beside them. Only when asked.
    pub async fn kernel_benchmark(
        &self,
        cases: KernelCases,
        runs: usize,
        job: Arc<crate::jobs::Job>,
    ) -> Result<Vec<llm_core::bench::BenchResult>, String> {
        self.call(|reply| Command::KernelBenchmark { cases, runs, job, reply }).await?
    }

    pub async fn benchmark(
        &self,
        session_id: SessionId,
        ceiling_ms: f64,
        job: Arc<crate::jobs::Job>,
    ) -> Result<BenchmarkResult, String> {
        self.call(|reply| Command::Benchmark { session_id, ceiling_ms, job, reply }).await?
    }

    pub async fn start_training(&self, session_id: SessionId, settings: TrainSettings) -> Result<(), String> {
        self.call(|reply| Command::StartTraining { session_id, settings, reply }).await?
    }

    pub async fn update_train_settings(
        &self,
        session_id: SessionId,
        patch: TrainSettingsPatch,
    ) -> Result<TrainSettings, String> {
        self.call(|reply| Command::UpdateTrainSettings { session_id, patch, reply }).await?
    }

    pub fn stop_training(&self, session_id: SessionId) {
        let _ = self.tx.send(Command::StopTraining { session_id });
    }

    pub async fn get_checkpoint(&self, session_id: SessionId) -> Result<Vec<u8>, String> {
        self.call(|reply| Command::GetCheckpoint { session_id, reply }).await?
    }

    pub async fn get_generation_model(&self, session_id: SessionId) -> Result<GenerationModel, String> {
        self.call(|reply| Command::GetGenerationModel { session_id, reply }).await?
    }

    pub async fn get_optimizer_state(&self, session_id: SessionId) -> Result<Vec<u8>, String> {
        self.call(|reply| Command::GetOptimizerState { session_id, reply }).await?
    }

    pub async fn status(&self, session_id: SessionId) -> Result<SessionStatus, String> {
        self.call(|reply| Command::Status { session_id, reply }).await?
    }

    pub async fn delete_session(&self, session_id: SessionId) -> Result<(), String> {
        self.call(|reply| Command::DeleteSession { session_id, reply }).await?
    }

    /// `None` when nothing has ever started training on this session id
    /// — including "hasn't started yet"; a caller connecting the events
    /// stream before calling train/start sees this and should retry
    /// once it has.
    pub fn list_runs(&self) -> Vec<RunSummary> {
        let events = self.events.lock().unwrap();
        events
            .iter()
            .map(|(id, run)| {
                let (state, step, reason) = match &run.finished {
                    Some(TrainEvent::Stopped { step, reason }) => ("finished", Some(*step), Some(reason.clone())),
                    _ => ("training", run.latest.as_ref().map(TrainEvent::step), None),
                };
                RunSummary {
                    id: id.clone(),
                    state,
                    step,
                    reason,
                    settings: Some(run.settings.clone()),
                    history: run.history.clone(),
                    latest: run.latest.clone(),
                    phase: run.phase.as_ref().map(|(_, text)| text.clone()),
                    metrics: run.metrics.clone(),
                }
            })
            .collect()
    }

    pub fn subscribe_train_events(&self, session_id: &str) -> Option<TrainStream> {
        let events = self.events.lock().unwrap();
        let run = events.get(session_id)?;
        Some(match &run.finished {
            Some(event) => TrainStream::Finished(event.clone()),
            None => TrainStream::Live {
                receiver: run.tx.subscribe(),
                current: run
                    .phase
                    .as_ref()
                    .map(|(step, text)| TrainEvent::Phase { step: *step, text: text.clone() })
                    .into_iter()
                    .chain(run.metrics.clone())
                    .collect(),
            },
        })
    }
}

/// Start the GPU thread and wait for it to actually open a device before
/// returning — a server with no GPU has nothing to serve, and finding
/// that out on the first request instead of at startup would be a worse
/// failure mode than refusing to start at all.
pub fn spawn(persist: Persist, backend: Backend) -> Result<GpuActorHandle, String> {
    let (tx, rx) = std_mpsc::channel::<Command>();
    let (ready_tx, ready_rx) = std_mpsc::channel::<Result<(), String>>();
    let events: EventRegistry = Arc::new(Mutex::new(HashMap::new()));
    let events_for_actor = Arc::clone(&events);
    thread::Builder::new()
        .name("gpu-actor".to_string())
        .spawn(move || {
            let ctx = match backend {
                Backend::Wgpu => pollster::block_on(GpuContext::new()).map(GpuBackend::Wgpu),
                Backend::Cuda { ordinal } => {
                    let stored = persist
                        .data_dir
                        .as_deref()
                        .and_then(|dir| crate::kernel_choice::load(dir, llm_cuda::class_name(ordinal).ok()?));
                    CudaLlmDevice::with_preferred_variant(ordinal, stored.as_deref())
                        .map(GpuBackend::Cuda)
                        .map_err(|e| e.to_string())
                }
            };
            let ctx = match ctx {
                Ok(ctx) => ctx,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            let _ = ready_tx.send(Ok(()));
            run(ctx, rx, events_for_actor, persist);
        })
        .map_err(|err| format!("could not start the GPU thread: {err}"))?;
    ready_rx.recv().map_err(|_| "the GPU thread exited before it was ready".to_string())??;
    Ok(GpuActorHandle { tx, events })
}

fn run(ctx: GpuBackend, rx: std_mpsc::Receiver<Command>, events: EventRegistry, persist: Persist) {
    let mut actor =
        Actor { sessions: HashMap::new(), next_id: 1, vocabularies: llm_core::corpus::VocabularyCache::new() };
    loop {
        match rx.recv_timeout(std::time::Duration::from_secs(1)) {
            Ok(cmd) => handle(&ctx, &mut actor, &rx, &events, &persist, cmd),
            Err(std_mpsc::RecvTimeoutError::Timeout) => evict_idle(&mut actor.sessions, &events, &persist),
            Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

/// The page has been silent past its timeout and nothing is training: put
/// every session on the volume and free its memory.
fn evict_idle(sessions: &mut HashMap<SessionId, Session>, events: &EventRegistry, persist: &Persist) {
    for session in sessions.values_mut() {
        if session.loaded && session.last_used.elapsed().as_secs() >= KEEP_LOADED_SECONDS {
            unload_corpus(session, persist);
        }
    }
    if sessions.is_empty() || !persist.activity.idle_exceeded() {
        return;
    }
    let Some(dir) = &persist.data_dir else { return };
    let ids: Vec<SessionId> = sessions.keys().cloned().collect();
    for id in ids {
        let saved = sessions.get(&id).map(|s| save_snapshot(dir, &id, s));
        match saved {
            Some(Ok(())) => {
                println!("session {id} idle: saved a snapshot and freed its memory");
                sessions.remove(&id);
                events.lock().unwrap().remove(&id);
            }
            Some(Err(err)) => eprintln!("session {id} idle but could not be saved: {err}"),
            None => {}
        }
    }
}

/// What the GPU thread keeps between commands, and nobody else touches.
struct Actor {
    sessions: HashMap<SessionId, Session>,
    next_id: u64,
    /// Learned vocabularies, kept for the next run on the same text.
    vocabularies: llm_core::corpus::VocabularyCache,
}

fn handle(
    ctx: &GpuBackend,
    actor: &mut Actor,
    rx: &std_mpsc::Receiver<Command>,
    events: &EventRegistry,
    persist: &Persist,
    cmd: Command,
) {
    let Actor { sessions, next_id, vocabularies } = actor;
    match cmd {
        Command::Health { reply } => {
            let _ = reply.send(health_info(ctx));
        }

        Command::Status { session_id, reply } => {
            let _ = reply.send(match sessions.get(&session_id) {
                Some(s) => Ok(SessionStatus { step: s.step, training: false }),
                None => Err(format!("no such session {session_id}")),
            });
        }

        Command::CreateSession { spec, reply } => {
            // The time makes ids unique across restarts, so a snapshot on the
            // volume is never overwritten by a later process's session.
            let started =
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let id = format!("{started:x}-{}", *next_id);
            *next_id += 1;
            let mut chunks = 0;
            let resume_optimizer_state = spec.reuse.as_ref().and_then(|(from, _)| {
                sessions.get(from).and_then(|session| session.cuda_optimizer_state.clone()).or_else(|| {
                    persist.data_dir.as_ref().and_then(|dir| std::fs::read(optimizer_state_path(dir, from)).ok())
                })
            });
            let mut source_ids: std::collections::HashSet<String> = spec.sources.iter().map(|s| s.id.clone()).collect();
            let mut have: Vec<SourceHave> = Vec::new();
            if let (Some(dir), Some((from, keep))) = (&persist.data_dir, &spec.reuse) {
                match reuse_sources(dir, from, &id, keep) {
                    Ok((found, written)) => {
                        source_ids.extend(found.iter().map(|source| source.id.clone()));
                        have = found;
                        chunks = written;
                    }
                    Err(err) => {
                        let _ = reply.send(Err(err));
                        return;
                    }
                }
            }
            if let Some(dir) = &persist.data_dir {
                prune_old(dir, sessions, &id);
            }
            if let (Some(dir), false) = (&persist.data_dir, spec.sources.is_empty()) {
                if let Err(err) = store_sources(dir, &id, chunks, &spec.sources) {
                    let _ = reply.send(Err(err));
                    return;
                }
                chunks += 1;
            }
            let mut built = match build_session(spec) {
                Ok(built) => built,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    return;
                }
            };
            if built.cuda_optimizer_state.is_none() {
                built.cuda_optimizer_state = resume_optimizer_state;
            }
            let vocab_size = built.config.vocab_size as u32;
            let params = built.config.param_count() as f64;
            let rng = Rng::seed_from_u64(1);
            sessions.insert(
                id.clone(),
                Session {
                    config: built.config,
                    weights: built.weights,
                    corpus: built.corpus,
                    rng,
                    trainer: None,
                    cuda_optimizer_state: built.cuda_optimizer_state,
                    step: built.step,
                    tokens_seen: built.tokens_seen,
                    loaded: true,
                    source_ids,
                    chunks,
                    last_used: Instant::now(),
                },
            );
            let _ = reply.send(Ok(SessionCreated { session_id: id, vocab_size, params, have }));
        }

        Command::AddSources { session_id, sources, reply } => {
            let Some(session) = sessions.get_mut(&session_id) else {
                let _ = reply.send(Err(format!("no session {session_id}")));
                return;
            };
            // With a volume the text goes straight to disk and the corpus is
            // not built until something needs it.
            if let Some(dir) = &persist.data_dir {
                if let Err(err) = store_sources(dir, &session_id, session.chunks, &sources) {
                    let _ = reply.send(Err(err));
                    return;
                }
                session.chunks += 1;
                for source in &sources {
                    session.source_ids.insert(source.id.clone());
                }
            }
            if session.loaded {
                for source in &sources {
                    if let Err(err) = upsert(
                        &mut session.corpus,
                        &source.id,
                        &source.text,
                        source.is_html,
                        &source.subject,
                        source.weight,
                    ) {
                        let _ = reply.send(Err(err));
                        return;
                    }
                }
            }
            let count =
                if persist.data_dir.is_some() { session.source_ids.len() } else { session.corpus.num_sources() };
            let _ = reply.send(Ok(count));
        }

        Command::LearnVocabulary { session_id, vocab_size, kind, job, reply } => {
            let session = match loaded_session(sessions, &session_id, persist) {
                Ok(session) => session,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    return;
                }
            };
            // A trained model's weights are indexed by the vocabulary that
            // trained them.
            if session.step > 0 {
                let _ = reply.send(Err("this model is already trained; its vocabulary cannot change".to_string()));
                return;
            }
            let target = if vocab_size > 0 {
                vocab_size.clamp(llm_core::config::MIN_VOCAB_SIZE, llm_core::config::MAX_VOCAB_SIZE)
            } else {
                session.config.auto_vocab_size(session.corpus.cleaned_bytes())
            };
            let options = hmmly_tokenizer::TrainOptions { kind, vocab_size: target };
            let learned = session.corpus.learn_vocabulary(options, vocabularies, &mut |p| {
                let phase = match p.phase {
                    hmmly_tokenizer::TrainPhase::Counting => "counting",
                    hmmly_tokenizer::TrainPhase::Learning => "learning",
                };
                job.report(phase, p.done, p.total);
            });
            let size = match learned {
                Ok(Some(size)) => size,
                Ok(None) => {
                    let _ = reply.send(Err("there is no text to learn a vocabulary from".to_string()));
                    return;
                }
                Err(err) => {
                    let _ = reply.send(Err(err.to_string()));
                    return;
                }
            };
            let widened = ModelConfig { vocab_size: size, ..session.config };
            if let Err(err) = check_fits_machine(&widened) {
                let _ = reply.send(Err(err));
                return;
            }
            session.config.vocab_size = size;
            // A fresh random start for the new embedding table.
            let seed = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1);
            session.weights = ModelWeights::init(&session.config, seed);
            session.trainer = None;
            let _ = reply.send(Ok((size, session.config.param_count() as f64)));
        }

        Command::Benchmark { session_id, ceiling_ms, job, reply } => {
            let session = match loaded_session(sessions, &session_id, persist) {
                Ok(session) => session,
                Err(err) => {
                    let _ = reply.send(Err(err));
                    return;
                }
            };
            let result = benchmark_session(ctx, session, ceiling_ms, &job);
            // The timed steps changed the trainer's own copy of the
            // weights and its Adam state. Dropping it means the real run
            // builds a fresh one from the session's untouched weights.
            session.trainer = None;
            let _ = reply.send(result);
        }

        Command::KernelBenchmark { cases, runs, job, reply } => {
            let _ = reply.send(kernel_benchmark(ctx, &cases, runs, persist.data_dir.as_deref(), &job));
        }

        Command::GetOptimizerState { session_id, reply } => {
            let result = sessions
                .get(&session_id)
                .and_then(|session| session.cuda_optimizer_state.clone())
                .ok_or_else(|| format!("no CUDA optimizer state for session {session_id}"));
            let _ = reply.send(result);
        }

        Command::GetCheckpoint { session_id, reply } => {
            let Some(session) = sessions.get(&session_id) else {
                let _ = reply.send(Err(format!("no such session {session_id}")));
                return;
            };
            let _ = reply.send(Ok(checkpoint_bytes(session)));
        }

        Command::GetGenerationModel { session_id, reply } => {
            let result = loaded_session(sessions, &session_id, persist).map(|session| generation_model(session));
            let _ = reply.send(result);
        }

        Command::DeleteSession { session_id, reply } => {
            sessions.remove(&session_id);
            events.lock().unwrap().remove(&session_id);
            let _ = reply.send(Ok(()));
        }

        Command::UpdateTrainSettings { reply, .. } => {
            let _ = reply.send(Err("no run is going on that session".to_string()));
        }

        Command::StopTraining { .. } => {
            // Nothing is training right now (run_training below is the
            // only place that loops), so a stop that arrives outside a
            // run is simply a no-op — there's nothing to stop.
        }

        Command::StartTraining { session_id, settings, reply } => {
            run_training(ctx, sessions, rx, events, persist, session_id, settings, reply);
        }
    }
}

/// Refuses a shape whose training memory is past what the device holds: the
/// alternative is an allocation failure at the first step. A device that
/// cannot say how much it holds is not checked.
fn check_fits(ctx: &GpuBackend, config: &ModelConfig) -> Result<(), String> {
    match health_info(ctx).memory_bytes {
        Some(total) => config.check_memory(total).map_err(|err| format!("{} cannot train this: {err}", ctx.label())),
        None => Ok(()),
    }
}

/// Runs an entire training run to completion (or until stopped),
/// blocking this thread the whole time — which is exactly the point:
/// nothing else touches the GPU until this returns. Commands that arrive
/// meanwhile are drained between steps; a stop for this same session
/// ends the run, anything else is told the GPU is busy.
#[allow(clippy::too_many_arguments)]
fn run_training(
    ctx: &GpuBackend,
    sessions: &mut HashMap<SessionId, Session>,
    rx: &std_mpsc::Receiver<Command>,
    events: &EventRegistry,
    persist: &Persist,
    session_id: SessionId,
    settings: TrainSettings,
    reply: oneshot::Sender<Result<(), String>>,
) {
    let session = match loaded_session(sessions, &session_id, persist) {
        Ok(session) => session,
        Err(err) => {
            let _ = reply.send(Err(err));
            return;
        }
    };
    let t_len = session.config.context_len;
    session.corpus.set_balance(llm_core::corpus::SourceBalance::from_name(&settings.source_balance));
    if let Some(rate) = settings.boundary_sample_rate {
        session.corpus.set_boundary_sample_rate(rate);
    }
    if session.trainer.is_none() {
        if let Err(err) = check_fits(ctx, &session.config) {
            let _ = reply.send(Err(err));
            return;
        }
        match SessionTrainer::new(ctx, &session.config, &session.weights, t_len) {
            Ok(mut trainer) => {
                if let Some(state) = &session.cuda_optimizer_state {
                    if let Err(err) = trainer.restore_optimizer_state_bytes(ctx, state) {
                        let _ = reply.send(Err(format!("could not restore CUDA optimizer state: {err}")));
                        return;
                    }
                }
                session.trainer = Some(trainer);
            }
            Err(err) => {
                let _ = reply.send(Err(format!("could not start training: {err}")));
                return;
            }
        }
    }

    let event_tx = {
        let (tx, _rx) = broadcast::channel::<TrainEvent>(EVENT_CHANNEL_CAPACITY);
        events.lock().unwrap().insert(
            session_id.clone(),
            RunEvents {
                tx: tx.clone(),
                finished: None,
                settings: settings.clone(),
                history: Vec::new(),
                latest: None,
                phase: None,
                metrics: None,
            },
        );
        tx
    };
    if reply.send(Ok(())).is_err() {
        // The request that started this run is already gone (the HTTP
        // connection dropped before we replied) - there is no one left
        // to report progress to, so there is no point running at all.
        return;
    }

    // What the run is doing, said to the page and to the server's log: a run
    // that is slow or stuck must show where.
    let say = |step: u64, text: String| {
        println!("session {session_id}: {text}");
        if let Some(run) = events.lock().unwrap().get_mut(&session_id) {
            run.phase = Some((step, text.clone()));
        }
        let _ = event_tx.send(TrainEvent::Phase { step, text });
    };
    say(
        session.step,
        format!(
            "Training on {}: batch {}, context {}, {} parameters; step {} is running",
            ctx.label(),
            settings.batch_size,
            t_len,
            session.config.param_count(),
            session.step + 1
        ),
    );
    let mut settings = settings;
    let mut train = settings.train_config();
    let progress_every = std::time::Duration::from_millis(settings.progress_interval_ms.max(1));

    let started = Instant::now();
    let mut last_emit = Instant::now() - progress_every;
    let mut tokens_total: u64 = 0;
    let mut stop_reason: Option<String> = None;
    let mut idle = false;

    loop {
        if settings.max_steps > 0 && session.step >= settings.start_step + settings.max_steps as u64 {
            break;
        }

        // Drain whatever arrived since the last step. A stop for this
        // session ends the run; anything else has to wait its turn.
        loop {
            match rx.try_recv() {
                Ok(Command::StopTraining { session_id: id }) if id == session_id => {
                    stop_reason = Some("stopped".to_string());
                }
                // These two have to work mid-run: the page pings health, and
                // pulls the weights for its autosave while the run goes on.
                Ok(Command::Health { reply }) => {
                    let _ = reply.send(health_info(ctx));
                }
                Ok(Command::UpdateTrainSettings { session_id: id, patch, reply }) if id == session_id => {
                    let applied = settings.apply(&patch).map(|()| {
                        train = settings.train_config();
                        session
                            .corpus
                            .set_balance(llm_core::corpus::SourceBalance::from_name(&settings.source_balance));
                        if let Some(rate) = settings.boundary_sample_rate {
                            session.corpus.set_boundary_sample_rate(rate);
                        }
                        settings.clone()
                    });
                    if applied.is_ok() {
                        if let Some(run) = events.lock().unwrap().get_mut(&session_id) {
                            run.settings = settings.clone();
                        }
                    }
                    let _ = reply.send(applied);
                }
                Ok(Command::GetCheckpoint { session_id: id, reply }) if id == session_id => {
                    pull_weights(ctx, session);
                    let _ = reply.send(Ok(checkpoint_bytes(session)));
                }
                Ok(Command::GetGenerationModel { session_id: id, reply }) if id == session_id => {
                    pull_weights(ctx, session);
                    let _ = reply.send(Ok(generation_model(session)));
                }
                Ok(Command::Status { session_id: id, reply }) if id == session_id => {
                    let _ = reply.send(Ok(SessionStatus { step: session.step, training: true }));
                }
                Ok(other) => reject_busy(other),
                Err(std_mpsc::TryRecvError::Empty) => break,
                Err(std_mpsc::TryRecvError::Disconnected) => {
                    stop_reason = Some("the server is shutting down".to_string());
                }
            }
            if stop_reason.is_some() {
                break;
            }
        }
        if stop_reason.is_none() && persist.activity.idle_exceeded() {
            stop_reason = Some("the page stopped answering".to_string());
            idle = true;
        }
        if stop_reason.is_some() {
            break;
        }

        let progress = if settings.max_steps > 0 {
            (session.step.saturating_sub(settings.start_step) as f32 / settings.max_steps as f32).min(1.0)
        } else {
            0.0
        };
        session.corpus.set_instruction_share(
            settings.instruction_share_start
                + (settings.instruction_share_end - settings.instruction_share_start) * progress,
        );
        let Some(batch) = session.corpus.sample_batch(settings.batch_size as usize, t_len, &mut session.rng) else {
            stop_reason = Some("not enough text to sample a batch".to_string());
            break;
        };
        let lr = train.lr_at(session.step);
        let trainer = session.trainer.as_mut().expect("built above");
        // A recurrent-core model's loop count is sampled each step, as the
        // page does; any other layer sharing gets `None`.
        let core_loops = session.config.sample_core_loops(&mut session.rng);
        let result = trainer.train_step(
            ctx,
            &batch.inputs,
            &batch.targets,
            StepOptions { lr, weight_decay: train.weight_decay, grad_clip: train.grad_clip, core_loops },
        );
        let report = match result {
            Ok(report) => report,
            Err(err) => {
                stop_reason = Some(err);
                break;
            }
        };
        session.step += 1;
        if session.step <= settings.start_step + 3 {
            println!(
                "session {session_id}: step {} done, loss {}, {:.2} s since the run began",
                session.step,
                report.loss,
                started.elapsed().as_secs_f64()
            );
        }
        session.tokens_seen += report.tokens as u64;
        tokens_total += report.tokens as u64;

        if settings.metrics_every > 0 && session.step % settings.metrics_every == 0 {
            match measure_fixed_sets(ctx, session) {
                Ok(Some((validation_loss, training_probe))) => {
                    let event = TrainEvent::Metrics { step: session.step, validation_loss, training_probe };
                    if let Some(run) = events.lock().unwrap().get_mut(&session_id) {
                        run.record(&event);
                    }
                    let _ = event_tx.send(event);
                }
                // Not enough held-out text yet: nothing to measure.
                Ok(None) => {}
                Err(err) => say(session.step, format!("Held-out loss at step {} failed: {err}", session.step)),
            }
        }

        if last_emit.elapsed() >= progress_every {
            last_emit = Instant::now();
            let elapsed = started.elapsed().as_secs_f64();
            let event = TrainEvent::Progress {
                step: session.step,
                loss: report.loss,
                grad_norm: report.grad_norm,
                lr: report.lr,
                tokens_per_second: if elapsed > 0.0 { tokens_total as f64 / elapsed } else { 0.0 },
                elapsed_seconds: elapsed,
                fraction_done: train.progress_at(session.step) as f64,
                sources: serde_json::from_str(&llm_core::json::batch_draws(session.corpus.last_batch_draws()))
                    .expect("batch_draws writes valid JSON"),
            };
            if let Some(run) = events.lock().unwrap().get_mut(&session_id) {
                run.record(&event);
            }
            let _ = event_tx.send(event);
        }
    }

    // Say why it ended before the slow part: bringing the weights back and
    // writing the snapshot takes minutes for a large model, and the page
    // would hear nothing until then.
    say(
        session.step,
        format!(
            "Stopped at step {}: {}. Saving the model on the server…",
            session.step,
            stop_reason.as_deref().unwrap_or("finished")
        ),
    );
    // Pull the trained weights back into the session's own copy before
    // this run ends, the same reason `sync_from_gpu` exists client-side:
    // a checkpoint download or a later resumed run needs them here, not
    // still sitting on the device.
    pull_weights(ctx, session);
    pull_optimizer_state(ctx, session);
    unload_corpus(session, persist);

    // Persist weights and CUDA Adam moments together at the end of every
    // run. This leaves a resumable server-side snapshot even if the
    // process is restarted before the idle timeout fires.
    let mut saved = false;
    if let Some(dir) = &persist.data_dir {
        match save_snapshot(dir, &session_id, session) {
            Ok(()) => saved = true,
            Err(err) => eprintln!("session {session_id} ended but could not be saved: {err}"),
        }
    }

    let closing =
        TrainEvent::Stopped { step: session.step, reason: stop_reason.unwrap_or_else(|| "finished".to_string()) };
    {
        // Under the registry's lock, so a page subscribing right now either
        // gets this event from the channel or finds it recorded.
        let mut events = events.lock().unwrap();
        if let Some(run) = events.get_mut(&session_id) {
            run.finished = Some(closing.clone());
        }
        let _ = event_tx.send(closing);
    }
    if saved && idle {
        println!("session {session_id} stopped for silence: saved a snapshot and freed its memory");
        sessions.remove(&session_id);
        events.lock().unwrap().remove(&session_id);
    }
}

/// Time training steps at growing batch sizes on this device, with the
/// session's own corpus and model, and pick the batch size a run should
/// use: the one with the most tokens per second, never one whose step
/// takes longer than `ceiling_ms` (a long step makes Stop slow to land),
/// and stopping once a bigger batch is no faster per token. The same rule
/// the page's local benchmark follows.
fn benchmark_session(
    ctx: &GpuBackend,
    session: &mut Session,
    ceiling_ms: f64,
    job: &crate::jobs::Job,
) -> Result<BenchmarkResult, String> {
    // Total time this may take, counted from when the job started (so the
    // corpus being brought into memory counts too), so a slow device cannot
    // sit in it for long.
    const BUDGET_SECONDS: f64 = 60.0;
    const CANDIDATES: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
    const MIN_GAIN: f64 = 1.05;

    let t_len = session.config.context_len;
    let mut trainer = SessionTrainer::new(ctx, &session.config, &session.weights, t_len)
        .map_err(|err| format!("could not allocate training state: {err}"))?;
    let mut rng = Rng::seed_from_u64(7);
    let mut rows: Vec<BenchmarkRow> = Vec::new();
    let mut best: Option<usize> = None;

    const REPEATS: usize = 2;
    for &candidate in &CANDIDATES {
        let last = rows.last().map(|row| (row.batch_size, row.ms_per_step));
        // The smallest batch is always timed: without one row there is no answer.
        if !rows.is_empty() && !fits_budget(job.elapsed_seconds(), last, candidate, REPEATS, BUDGET_SECONDS) {
            break;
        }
        job.report("timing", rows.len(), CANDIDATES.len());
        let Some(batch) = session.corpus.sample_batch(candidate, t_len, &mut rng) else { break };
        // lr 0: the numbers matter, not what the step learns.
        let step = |trainer: &mut SessionTrainer| {
            trainer.train_step(
                ctx,
                &batch.inputs,
                &batch.targets,
                StepOptions { lr: 0.0, weight_decay: 0.0, grad_clip: 1.0, core_loops: None },
            )
        };
        // The first step allocates; it is not part of the timing, unless it
        // alone is already over the ceiling: then it is the answer, and the
        // timed repeats would only take longer.
        if candidate == CANDIDATES[0] {
            let warm = Instant::now();
            let report = step(&mut trainer).map_err(|err| format!("benchmark step failed: {err}"))?;
            let seconds = warm.elapsed().as_secs_f64();
            let ms = seconds * 1000.0;
            if ms > ceiling_ms {
                let rate = report.tokens as f64 / seconds.max(1e-9);
                rows.push(BenchmarkRow { batch_size: candidate, ms_per_step: ms, tokens_per_second: rate });
                best = Some(candidate);
                break;
            }
        }
        let timer = Instant::now();
        let mut tokens = 0usize;
        for _ in 0..REPEATS {
            let report = step(&mut trainer).map_err(|err| format!("benchmark step failed: {err}"))?;
            tokens += report.tokens;
        }
        let seconds = timer.elapsed().as_secs_f64();
        let ms = seconds * 1000.0 / REPEATS as f64;
        let rate = tokens as f64 / seconds.max(1e-9);
        let previous = rows.last().map(|row| row.tokens_per_second);
        rows.push(BenchmarkRow { batch_size: candidate, ms_per_step: ms, tokens_per_second: rate });
        if ms > ceiling_ms && best.is_some() {
            rows.pop();
            break;
        }
        if previous.is_some_and(|p| rate < p * MIN_GAIN) {
            break;
        }
        best = Some(candidate);
    }
    let batch_size = best.ok_or_else(|| "the benchmark could not time a single step on this device".to_string())?;
    Ok(BenchmarkResult { batch_size, rows })
}

/// Whether the next batch size can finish inside the budget. A step takes
/// about as long as the last one, scaled by the batch it carries.
fn fits_budget(
    elapsed_seconds: f64,
    last: Option<(usize, f64)>,
    candidate: usize,
    repeats: usize,
    budget: f64,
) -> bool {
    let predicted = last.map_or(0.0, |(batch, ms)| ms / 1000.0 * (candidate as f64 / batch as f64) * repeats as f64);
    elapsed_seconds + predicted <= budget
}

/// Refuses a shape this machine's memory cannot hold, before its weights
/// are allocated. The shape comes from a request or a file.
fn check_fits_machine(config: &ModelConfig) -> Result<(), String> {
    config.check_memory(crate::memory::limit_bytes()?).map_err(|err| err.to_string())
}

struct BuiltSession {
    config: ModelConfig,
    weights: ModelWeights,
    corpus: Corpus,
    step: u64,
    tokens_seen: u64,
    cuda_optimizer_state: Option<Vec<u8>>,
}

/// Turns a `SessionSpec` into an actual session — including the `Corpus`
/// it holds. Called only from `handle()`, on the actor thread, which is
/// the whole point: this is where a `Corpus` is allowed to come into
/// existence, never before crossing the channel from `routes.rs`.
fn build_session(spec: SessionSpec) -> Result<BuiltSession, String> {
    let mut built = match spec.origin {
        // A from-scratch model always starts from a freshly-built
        // byte-level tokenizer — the only kind this server builds a
        // from-scratch model with today, matching `wasm-app`'s own
        // `WasmLLM::new`.
        SessionOrigin::Fresh { config, seed } => {
            check_fits_machine(&config)?;
            BuiltSession {
                weights: ModelWeights::init(&config, seed),
                config,
                corpus: Corpus::with_tokenizer(Tokenizer::byte_level()),
                step: 0,
                tokens_seen: 0,
                cuda_optimizer_state: None,
            }
        }
        SessionOrigin::Checkpoint { bytes } => {
            let checkpoint = Checkpoint::from_bytes(&bytes)?;
            check_fits_machine(&checkpoint.config)?;
            BuiltSession {
                config: checkpoint.config,
                weights: checkpoint.weights,
                corpus: Corpus::with_tokenizer(checkpoint.tokenizer),
                step: checkpoint.step,
                tokens_seen: checkpoint.tokens_seen,
                cuda_optimizer_state: None,
            }
        }
    };
    for source in &spec.sources {
        upsert(&mut built.corpus, &source.id, &source.text, source.is_html, &source.subject, source.weight)?;
    }
    Ok(built)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_size_that_cannot_finish_in_the_budget_is_not_started() {
        assert!(fits_budget(0.0, None, 1, 2, 60.0));
        assert!(fits_budget(10.0, Some((1, 1000.0)), 2, 2, 60.0));
        assert!(!fits_budget(10.0, Some((4, 20_000.0)), 8, 2, 60.0));
        assert!(!fits_budget(61.0, None, 1, 2, 60.0));
    }

    #[test]
    fn a_shape_over_the_machines_memory_is_refused_before_it_is_allocated() {
        let config =
            ModelConfig { num_layers: 64, hidden_dim: 1 << 16, num_heads: 16, num_kv_heads: 16, ..Default::default() };
        assert!(config.validate().is_ok());
        let spec = SessionSpec { origin: SessionOrigin::Fresh { config, seed: 1 }, sources: Vec::new(), reuse: None };
        let err = build_session(spec).err().expect("the shape cannot fit");
        assert!(err.contains("needs about"), "{err}");
    }

    fn tiny_model(text: &str) -> GenerationModel {
        let config = ModelConfig {
            num_layers: 1,
            hidden_dim: 16,
            num_heads: 2,
            num_kv_heads: 2,
            context_len: 64,
            local_window: 64,
            ..Default::default()
        };
        let spec = SessionSpec {
            origin: SessionOrigin::Fresh { config, seed: 3 },
            sources: if text.is_empty() {
                Vec::new()
            } else {
                vec![SourceSpec {
                    id: "a".to_string(),
                    text: text.to_string(),
                    is_html: false,
                    subject: String::new(),
                    weight: 1.0,
                }]
            },
            reuse: None,
        };
        let built = build_session(spec).expect("a tiny session builds");
        GenerationModel {
            checkpoint: llm_core::checkpoint::write_checkpoint(
                &built.config,
                &built.weights,
                built.corpus.tokenizer(),
                0,
                0,
                0,
                1.0,
                WeightDtype::Bf16,
            ),
            seen_tokens: built.corpus.seen_tokens().to_vec(),
            has_text: built.corpus.total_tokens() > 0,
        }
    }

    fn generate_request(max_tokens: usize) -> crate::protocol::GenerateRequest {
        crate::protocol::GenerateRequest {
            prompt: "a story".to_string(),
            extra_context: String::new(),
            temperature: 0.8,
            top_k: 5,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 7,
            max_tokens,
            core_loops: 0,
        }
    }

    #[test]
    fn a_generation_returns_the_page_s_fields_and_shows_its_text_while_it_runs() {
        let model = tiny_model("the cat sat on the mat. the dog sat on the log. ".repeat(20).as_str());
        let job = crate::jobs::Jobs::default().start("s", crate::jobs::GENERATE).unwrap();
        let answer = crate::generation::run(model, generate_request(12), &job).expect("generates");
        assert_eq!(answer["stop_reason"], "length");
        assert!(answer["tokens_generated"].as_u64().unwrap() > 0);
        assert_eq!(job.status().text, answer["text"].as_str().unwrap());
    }

    #[test]
    fn a_stop_request_ends_a_generation_as_stopped() {
        let model = tiny_model("the cat sat on the mat. ".repeat(20).as_str());
        let job = crate::jobs::Jobs::default().start("s", crate::jobs::GENERATE).unwrap();
        job.request_stop();
        let answer = crate::generation::run(model, generate_request(500), &job).expect("generates");
        assert_eq!(answer["stop_reason"], "stopped");
    }

    #[test]
    fn a_session_with_no_text_says_no_data() {
        let model = tiny_model("");
        let job = crate::jobs::Jobs::default().start("s", crate::jobs::GENERATE).unwrap();
        let answer = crate::generation::run(model, generate_request(5), &job).expect("answers");
        assert_eq!(answer["stop_reason"], "no-data");
    }

    fn settings() -> TrainSettings {
        TrainSettings {
            batch_size: 8,
            peak_learning_rate: 1e-3,
            max_steps: 1000,
            start_step: 500,
            weight_decay: 0.1,
            grad_clip: 1.0,
            progress_interval_ms: 250,
            instruction_share_start: 0.0,
            instruction_share_end: 0.5,
            source_balance: "even".to_string(),
            boundary_sample_rate: None,
            metrics_every: 100,
        }
    }

    #[test]
    fn a_patch_changes_only_what_it_carries() {
        let mut s = settings();
        let patch = TrainSettingsPatch {
            peak_learning_rate: Some(5e-4),
            source_balance: Some("size".to_string()),
            boundary_sample_rate: Some(0.4),
            ..Default::default()
        };
        s.apply(&patch).unwrap();
        assert_eq!(
            (s.peak_learning_rate, s.source_balance.as_str(), s.boundary_sample_rate),
            (5e-4, "size", Some(0.4))
        );
        assert_eq!((s.batch_size, s.max_steps, s.start_step, s.instruction_share_end), (8, 1000, 500, 0.5));
    }

    #[test]
    fn a_bad_value_is_refused_and_nothing_changes() {
        let mut s = settings();
        let patch = TrainSettingsPatch { batch_size: Some(16), peak_learning_rate: Some(-1.0), ..Default::default() };
        assert!(s.apply(&patch).is_err());
        assert_eq!((s.batch_size, s.peak_learning_rate), (8, 1e-3));
        for patch in [
            TrainSettingsPatch { max_steps: Some(0), ..Default::default() },
            TrainSettingsPatch { instruction_share_end: Some(1.5), ..Default::default() },
            TrainSettingsPatch { grad_clip: Some(f32::NAN), ..Default::default() },
        ] {
            assert!(settings().apply(&patch).is_err());
        }
    }

    #[test]
    fn a_new_plan_length_reshapes_the_schedule_from_the_stage_start() {
        let mut s = settings();
        s.apply(&TrainSettingsPatch { max_steps: Some(2000), ..Default::default() }).unwrap();
        let train = s.train_config();
        assert_eq!((train.total_steps, train.start_step), (2000, 500));
    }
}

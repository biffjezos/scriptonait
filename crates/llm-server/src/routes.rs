//! HTTP surface. Kept as one file for now — six small handlers plus a
//! couple of shared helpers is nowhere near the size that earns a
//! `routes/` split the rest of this project's larger files got.

use std::convert::Infallible;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};

use base64::Engine;
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;

use llm_core::config::{LayerSharing, ModelConfig};
use llm_core::tokenizer::Tokenizer;

use crate::auth;
use crate::gpu_actor::{self, TrainSettings, TrainStream};
use crate::jobs;
use crate::protocol::{
    AddSourcesRequest, AddSourcesResponse, BenchmarkResponse, BenchmarkRowOut, CreateSessionRequest,
    CreateSessionResponse, ErrorResponse, GenerateRequest, HealthResponse, KernelBenchmarkRequest,
    LearnVocabularyRequest, SettingsRequest, StatusResponse, TrainSettingsPatch, TrainStartRequest,
};
use crate::state::AppState;

pub fn router(state: AppState) -> Router {
    let protected = Router::new()
        .route("/session", post(create_session))
        .route("/sessions", get(list_sessions))
        .route("/settings", post(update_settings))
        .route("/fetch", post(crate::library::fetch))
        .route("/import", post(crate::library::import))
        .route("/library", get(crate::library::list))
        .route("/library/:id", get(crate::library::get_document).delete(crate::library::delete_document))
        .route("/session/:id", get(session_status).delete(delete_session))
        .route("/session/:id/sources", post(add_sources))
        .route("/session/:id/vocabulary", post(learn_vocabulary).get(vocabulary_status))
        .route("/machine", get(machine))
        .route("/benchmark/kernels", post(kernel_benchmark).get(kernel_benchmark_status))
        .route("/session/:id/benchmark", post(benchmark).get(benchmark_status))
        .route("/session/:id/generate", post(generate).get(generate_status))
        .route("/session/:id/generate/stop", post(stop_generating))
        .route("/session/:id/train/start", post(start_training))
        .route("/session/:id/train/stop", post(stop_training))
        .route("/session/:id/train/settings", post(update_train_settings))
        .route("/session/:id/train/events", get(train_events))
        .route("/session/:id/checkpoint", get(get_checkpoint))
        .route("/session/:id/optimizer", get(get_optimizer_state))
        .route_layer(axum::middleware::from_fn_with_state(state.clone(), touch))
        .route_layer(axum::middleware::from_fn_with_state(state.clone(), auth::require_token));

    Router::new().route("/health", get(health)).merge(protected).with_state(state)
}

fn error_response(status: StatusCode, message: String) -> Response {
    (status, Json(ErrorResponse { error: message })).into_response()
}

/// Any authenticated request counts as the page being there.
async fn touch(State(state): State<AppState>, req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    state.activity.touch();
    next.run(req).await
}

/// Ids come from the URL and name files on the volume.
fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

fn read_snapshot(state: &AppState, id: &str) -> Option<Vec<u8>> {
    let dir = state.data_dir.as_ref()?;
    if !valid_id(id) {
        return None;
    }
    std::fs::read(gpu_actor::snapshot_path(dir, id)).ok()
}

async fn update_settings(State(state): State<AppState>, Json(req): Json<SettingsRequest>) -> Response {
    state.activity.set_timeout(req.idle_timeout_seconds);
    StatusCode::OK.into_response()
}

async fn session_status(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.gpu.status(id.clone()).await {
        Ok(status) => {
            Json(StatusResponse { state: if status.training { "training" } else { "ready" }, step: Some(status.step) })
                .into_response()
        }
        Err(err) => {
            let on_disk = state
                .data_dir
                .as_ref()
                .filter(|_| valid_id(&id))
                .map(|dir| gpu_actor::snapshot_path(dir, &id).is_file())
                .unwrap_or(false);
            if on_disk {
                Json(StatusResponse { state: "snapshot", step: None }).into_response()
            } else {
                error_response(StatusCode::NOT_FOUND, err)
            }
        }
    }
}

/// Every run this server knows of, so a page that has just been given the
/// server's address and token can find what is going on without having been
/// told a session id: runs in memory first (with their settings and loss
/// history), then stopped runs that only exist as a snapshot on the volume.
async fn list_sessions(State(state): State<AppState>) -> Response {
    let mut runs = state.gpu.list_runs();
    if let Some(dir) = state.data_dir.as_ref() {
        for id in gpu_actor::snapshot_ids(dir) {
            if !runs.iter().any(|run| run.id == id) {
                runs.push(gpu_actor::RunSummary {
                    id,
                    state: "snapshot",
                    step: None,
                    reason: None,
                    settings: None,
                    history: Vec::new(),
                    latest: None,
                    phase: None,
                    metrics: None,
                });
            }
        }
    }
    runs.sort_by(|a, b| b.id.cmp(&a.id));
    Json(runs).into_response()
}

async fn machine(State(state): State<AppState>) -> Response {
    match state.gpu.health().await {
        Ok(info) => Json(crate::machine::report(&info)).into_response(),
        Err(err) => error_response(StatusCode::SERVICE_UNAVAILABLE, err),
    }
}

async fn health(State(state): State<AppState>) -> Response {
    state.activity.touch();
    match state.gpu.health().await {
        Ok(info) => Json(HealthResponse {
            ok: true,
            adapter: info.adapter,
            backend: info.backend,
            device_type: info.device_type,
            is_software: info.is_software,
            kernel_variant: info.kernel_variant,
        })
        .into_response(),
        Err(err) => error_response(StatusCode::SERVICE_UNAVAILABLE, err),
    }
}

async fn create_session(State(state): State<AppState>, Json(req): Json<CreateSessionRequest>) -> Response {
    // Only plain, `Send`-safe data gets built here — the actual
    // `Corpus`/`ModelWeights` construction happens on the GPU actor
    // thread itself (see `gpu_actor::build_session`), since
    // `llm_core::corpus::Corpus` is `!Send` and must never cross the
    // actor's channel.
    let origin = if let Some(checkpoint_b64) = &req.checkpoint_base64 {
        let bytes = match base64::engine::general_purpose::STANDARD.decode(checkpoint_b64) {
            Ok(bytes) => bytes,
            Err(err) => return error_response(StatusCode::BAD_REQUEST, format!("bad base64: {err}")),
        };
        gpu_actor::SessionOrigin::Checkpoint { bytes }
    } else if let Some(cfg) = &req.config {
        let vocab_size = Tokenizer::byte_level().vocab_size();
        let Some(activation) = llm_core::config::Activation::from_id(&cfg.activation) else {
            return error_response(StatusCode::BAD_REQUEST, format!("unknown activation {:?}", cfg.activation));
        };
        let config = ModelConfig {
            num_layers: cfg.num_layers,
            hidden_dim: cfg.hidden_dim,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            context_len: cfg.context_len,
            local_window: cfg.local_window,
            rope_theta: cfg.rope_theta.unwrap_or(10_000.0),
            activation,
            vocab_size,
            layer_sharing: match cfg.layer_sharing.as_deref() {
                Some("recurrent") => LayerSharing::RecurrentCore {
                    prelude_layers: cfg.prelude_layers.unwrap_or(0),
                    coda_layers: cfg.coda_layers.unwrap_or(0),
                    core_loop_min: cfg.core_loop_min.unwrap_or(1),
                    core_loop_max: cfg.core_loop_max.unwrap_or(1),
                },
                Some("grouped") => {
                    LayerSharing::UniformGroups { unique_layers: cfg.unique_layers.unwrap_or(cfg.num_layers) }
                }
                _ => match cfg.unique_layers {
                    Some(unique_layers) if unique_layers != cfg.num_layers => {
                        LayerSharing::UniformGroups { unique_layers }
                    }
                    _ => LayerSharing::Off,
                },
            },
            ..Default::default()
        };
        if let Err(err) = config.validate() {
            return error_response(StatusCode::BAD_REQUEST, err.to_string());
        }
        gpu_actor::SessionOrigin::Fresh { config, seed: cfg.seed }
    } else {
        return error_response(StatusCode::BAD_REQUEST, "either config or checkpoint_base64 must be set".to_string());
    };

    let (sources, _) = match resolve_sources(&state, req.sources) {
        Ok(resolved) => resolved,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err),
    };
    let reuse = req.reuse_from.filter(|from| valid_id(from)).map(|from| (from, req.keep_ids));
    let spec = gpu_actor::SessionSpec { origin, sources, reuse };

    match state.gpu.create_session(spec).await {
        Ok(created) => Json(CreateSessionResponse {
            session_id: created.session_id,
            vocab_size: created.vocab_size,
            params: created.params,
            have: created.have,
        })
        .into_response(),
        Err(err) => error_response(StatusCode::SERVICE_UNAVAILABLE, err),
    }
}

async fn delete_session(
    State(state): State<AppState>,
    Path(id): Path<String>,
    axum::extract::Query(query): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    if let Some(dir) = state.data_dir.as_ref().filter(|_| valid_id(&id)) {
        let _ = std::fs::remove_file(gpu_actor::snapshot_path(dir, &id));
        let _ = std::fs::remove_file(gpu_actor::optimizer_state_path(dir, &id));
        // `keep_corpus`: the page may start its next run from this text.
        if query.get("keep_corpus").map(String::as_str) != Some("true") {
            let _ = std::fs::remove_dir_all(gpu_actor::sources_path(dir, &id));
        }
    }
    state.jobs.remove(&id);
    match state.gpu.delete_session(id).await {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(err) => error_response(StatusCode::SERVICE_UNAVAILABLE, err),
    }
}

/// Turn uploaded sources into the corpus's own, reading any that name a
/// document already on the volume instead of carrying its text.
fn resolve_sources(
    state: &AppState,
    uploads: Vec<crate::protocol::SourceUpload>,
) -> Result<(Vec<gpu_actor::SourceSpec>, Vec<crate::protocol::BuiltSource>), String> {
    let mut sources = Vec::with_capacity(uploads.len());
    let mut built = Vec::new();
    for s in uploads {
        let text = match &s.library {
            Some(document) if s.text.is_empty() => {
                let dir = state.data_dir.as_ref().ok_or("this server has no volume")?;
                let body = crate::library::load_plain(dir, document, s.max_line_chars)?;
                let text = if s.header.is_empty() { body } else { format!("{}\n\n{body}", s.header) };
                built.push(crate::protocol::BuiltSource { id: s.id.clone(), chars: text.encode_utf16().count() });
                text
            }
            _ => s.text,
        };
        sources.push(gpu_actor::SourceSpec {
            id: s.id,
            text,
            is_html: s.is_html,
            subject: s.subject,
            weight: s.weight,
        });
    }
    Ok((sources, built))
}

async fn add_sources(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<AddSourcesRequest>,
) -> Response {
    let (sources, built) = match resolve_sources(&state, req.sources) {
        Ok(resolved) => resolved,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, err),
    };
    match state.gpu.add_sources(id, sources).await {
        Ok(count) => Json(AddSourcesResponse { sources: count, built }).into_response(),
        Err(err) => error_response(StatusCode::CONFLICT, err),
    }
}

/// Learn a vocabulary from the uploaded corpus, on this machine, and
/// rebuild the session's untrained model around it.
async fn learn_vocabulary(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<LearnVocabularyRequest>,
) -> Response {
    let kind = match llm_core::tokenizer::TokenizerKind::from_name(&req.tokenizer) {
        Ok(kind) => kind,
        Err(err) => return error_response(StatusCode::BAD_REQUEST, format!("tokenizer {:?}: {err}", req.tokenizer)),
    };
    let Some(job) = state.jobs.start(&id, jobs::VOCABULARY) else {
        return error_response(StatusCode::CONFLICT, "the vocabulary is already being learned".to_string());
    };
    let gpu = state.gpu.clone();
    tokio::spawn(async move {
        let _ends = jobs::EndsJob(job.clone());
        let result = gpu.learn_vocabulary(id, req.vocab_size, kind, job.clone()).await;
        job.finish(
            result.map(|(vocab_size, params)| serde_json::json!({ "vocab_size": vocab_size, "params": params })),
        );
    });
    StatusCode::ACCEPTED.into_response()
}

/// Time steps on this server's own device and report the batch size to
/// use. Needs the corpus uploaded first: the steps are drawn from it.
async fn benchmark(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    // A step past this is slow to stop, the same ceiling the page's local
    // benchmark uses.
    const CEILING_MS: f64 = 1500.0;
    let Some(job) = state.jobs.start(&id, jobs::BENCHMARK) else {
        return error_response(StatusCode::CONFLICT, "the server is already being measured".to_string());
    };
    let gpu = state.gpu.clone();
    tokio::spawn(async move {
        let _ends = jobs::EndsJob(job.clone());
        let result = gpu.benchmark(id, CEILING_MS, job.clone()).await.map(|result| {
            serde_json::to_value(BenchmarkResponse {
                batch_size: result.batch_size,
                rows: result
                    .rows
                    .into_iter()
                    .map(|r| BenchmarkRowOut {
                        batch_size: r.batch_size,
                        ms_per_step: r.ms_per_step,
                        tokens_per_second: r.tokens_per_second,
                    })
                    .collect(),
            })
            .expect("a benchmark answer is plain numbers")
        });
        job.finish(result);
    });
    StatusCode::ACCEPTED.into_response()
}

/// The job key for work that belongs to the device, not to any session.
const DEVICE: &str = "device";

async fn kernel_benchmark(State(state): State<AppState>, Json(req): Json<KernelBenchmarkRequest>) -> Response {
    if let Err(reason) = req.validate() {
        return error_response(StatusCode::BAD_REQUEST, reason);
    }
    let Some(job) = state.jobs.start(DEVICE, jobs::KERNELS) else {
        return error_response(StatusCode::CONFLICT, "the kernels are already being measured".to_string());
    };
    let gpu = state.gpu.clone();
    tokio::spawn(async move {
        let _ends = jobs::EndsJob(job.clone());
        let cases = gpu_actor::KernelCases {
            gemm: req.cases.iter().map(|c| (c.rows, c.input, c.output)).collect(),
            attention: req.attention.iter().map(|a| (a.rows, a.heads, a.kv_heads, a.head_dim, a.window)).collect(),
        };
        let result = gpu.kernel_benchmark(cases, req.runs, job.clone()).await.map(|results| {
            serde_json::from_str(&llm_core::bench::to_json(&results)).expect("llm-core writes valid JSON")
        });
        job.finish(result);
    });
    StatusCode::ACCEPTED.into_response()
}

async fn kernel_benchmark_status(State(state): State<AppState>) -> Response {
    job_status(&state, DEVICE, jobs::KERNELS)
}

/// How far a job of a session has got, or its outcome. Read from shared
/// numbers, not from the GPU actor, which is busy doing the work.
fn job_status(state: &AppState, id: &str, kind: &'static str) -> Response {
    match state.jobs.get(id, kind) {
        Some(job) => Json(job.status()).into_response(),
        None => error_response(StatusCode::NOT_FOUND, format!("no {kind} job on that session")),
    }
}

async fn vocabulary_status(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    job_status(&state, &id, jobs::VOCABULARY)
}

async fn benchmark_status(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    job_status(&state, &id, jobs::BENCHMARK)
}

async fn generate(State(state): State<AppState>, Path(id): Path<String>, Json(req): Json<GenerateRequest>) -> Response {
    if let Err(reason) = req.validate() {
        return error_response(StatusCode::BAD_REQUEST, reason);
    }
    let Some(job) = state.jobs.start(&id, jobs::GENERATE) else {
        return error_response(StatusCode::CONFLICT, "this session is already generating".to_string());
    };
    let gpu = state.gpu.clone();
    tokio::spawn(async move {
        let _ends = jobs::EndsJob(job.clone());
        let result = match gpu.get_generation_model(id).await {
            Ok(model) => {
                let working = job.clone();
                tokio::task::spawn_blocking(move || crate::generation::run(model, req, &working))
                    .await
                    .unwrap_or_else(|_| Err("the generation thread failed".to_string()))
            }
            Err(error) => Err(error),
        };
        job.finish(result);
    });
    StatusCode::ACCEPTED.into_response()
}

async fn generate_status(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    job_status(&state, &id, jobs::GENERATE)
}

async fn stop_generating(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.jobs.get(&id, jobs::GENERATE) {
        Some(job) => {
            job.request_stop();
            StatusCode::ACCEPTED.into_response()
        }
        None => error_response(StatusCode::NOT_FOUND, "no generation on that session".to_string()),
    }
}

async fn start_training(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(req): Json<TrainStartRequest>,
) -> Response {
    let settings = TrainSettings {
        batch_size: req.batch_size,
        peak_learning_rate: req.peak_learning_rate,
        max_steps: req.max_steps,
        start_step: req.start_step,
        weight_decay: req.weight_decay,
        grad_clip: req.grad_clip,
        progress_interval_ms: req.progress_interval_ms,
        instruction_share_start: req.instruction_share_start,
        instruction_share_end: req.instruction_share_end,
        source_balance: req.source_balance,
        boundary_sample_rate: req.boundary_sample_rate,
        metrics_every: req.metrics_every,
    };
    if let Some(seconds) = req.idle_timeout_seconds {
        state.activity.set_timeout(seconds);
    }
    match state.gpu.start_training(id, settings).await {
        Ok(()) => StatusCode::OK.into_response(),
        Err(err) => error_response(StatusCode::CONFLICT, err),
    }
}

/// Change the settings of a run in progress. Only the fields sent change.
async fn update_train_settings(
    State(state): State<AppState>,
    Path(id): Path<String>,
    Json(patch): Json<TrainSettingsPatch>,
) -> Response {
    match state.gpu.update_train_settings(id, patch).await {
        Ok(settings) => Json(settings).into_response(),
        Err(err) => error_response(StatusCode::CONFLICT, err),
    }
}

async fn stop_training(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    state.gpu.stop_training(id);
    StatusCode::OK.into_response()
}

/// Server-Sent Events: connect after `start_training` has returned
/// successfully. Each event's `data` is the same JSON shape
/// `frontend/worker.js`'s `post('train-progress'|'train-stopped', ...)`
/// already sends, so `remote-backend.js` can hand it straight to
/// `app.js`'s existing `onStream` handlers.
async fn train_events(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let (receiver, current) = match state.gpu.subscribe_train_events(&id) {
        Some(TrainStream::Live { receiver, current }) => (receiver, current),
        // A run that ended before this page connected: say how, once.
        Some(TrainStream::Finished(event)) => {
            let json = serde_json::to_string(&event).unwrap_or_default();
            let closing = tokio_stream::once(Ok::<Event, Infallible>(Event::default().data(json)));
            return Sse::new(closing).into_response();
        }
        None => {
            return error_response(
                StatusCode::NOT_FOUND,
                "no training run has started for this session yet".to_string(),
            )
        }
    };
    // What the run is doing now comes first: a page that connects after the
    // run began would otherwise never hear it.
    let current = tokio_stream::iter(current.into_iter().map(Ok));
    let stream = current.chain(BroadcastStream::new(receiver)).map(|item| {
        let event = match item {
            Ok(event) => {
                let json = serde_json::to_string(&event).unwrap_or_default();
                Event::default().data(json)
            }
            // A receiver that falls far enough behind the broadcast
            // channel's buffer just skips the gap - a comment line the
            // client ignores, rather than an error that would close the
            // connection over a few missed progress ticks.
            Err(_) => Event::default().comment("missed some events"),
        };
        Ok::<Event, Infallible>(event)
    });
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}

async fn get_checkpoint(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    let result = match state.gpu.get_checkpoint(id.clone()).await {
        Ok(bytes) => Ok(bytes),
        // Not in memory: a session that timed out lives on the volume.
        Err(err) => read_snapshot(&state, &id).ok_or(err),
    };
    match result {
        Ok(bytes) => {
            (StatusCode::OK, [(axum::http::header::CONTENT_TYPE, "application/octet-stream")], bytes).into_response()
        }
        Err(err) => error_response(StatusCode::NOT_FOUND, err),
    }
}

async fn get_optimizer_state(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.gpu.get_optimizer_state(id.clone()).await {
        Ok(bytes) => {
            (StatusCode::OK, [(axum::http::header::CONTENT_TYPE, "application/octet-stream")], bytes).into_response()
        }
        Err(err) => {
            let on_disk = state
                .data_dir
                .as_ref()
                .filter(|_| valid_id(&id))
                .and_then(|dir| std::fs::read(gpu_actor::optimizer_state_path(dir, &id)).ok());
            match on_disk {
                Some(bytes) => {
                    (StatusCode::OK, [(axum::http::header::CONTENT_TYPE, "application/octet-stream")], bytes)
                        .into_response()
                }
                None => error_response(StatusCode::NOT_FOUND, err),
            }
        }
    }
}

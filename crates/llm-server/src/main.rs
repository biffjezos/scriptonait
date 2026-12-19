mod activity;
mod auth;
mod generation;
mod gpu_actor;
mod jobs;
mod kernel_choice;
mod library;
mod machine;
mod memory;
mod protocol;
mod routes;
mod state;

use axum::extract::DefaultBodyLimit;
use axum::http::HeaderValue;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};

use state::AppState;

const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bind = arg_value(&args, "--bind")
        .or_else(|| std::env::var("LLM_SERVER_BIND").ok())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let port: u16 = arg_value(&args, "--port")
        .or_else(|| std::env::var("LLM_SERVER_PORT").ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(8420);
    let token = arg_value(&args, "--token")
        .or_else(|| std::env::var("LLM_SERVER_TOKEN").ok())
        .filter(|value| !value.trim().is_empty());

    let loopback = bind == "localhost" || bind.parse::<std::net::IpAddr>().map(|ip| ip.is_loopback()).unwrap_or(false);
    if !loopback && token.is_none() {
        eprintln!("refusing to bind to {bind} without LLM_SERVER_TOKEN (or --token)");
        std::process::exit(2);
    }

    let data_dir = arg_value(&args, "--data-dir")
        .or_else(|| std::env::var("LLM_SERVER_DATA_DIR").ok())
        .map(std::path::PathBuf::from);
    let activity = std::sync::Arc::new(activity::Activity::new());
    activity.touch();

    let backend_name = arg_value(&args, "--backend")
        .or_else(|| std::env::var("LLM_SERVER_BACKEND").ok())
        .unwrap_or_else(|| "wgpu".to_string())
        .to_ascii_lowercase();
    let backend = match backend_name.as_str() {
        "wgpu" | "vulkan" => gpu_actor::Backend::Wgpu,
        "cuda" => {
            let ordinal = arg_value(&args, "--cuda-device")
                .or_else(|| std::env::var("LLM_CUDA_DEVICE").ok())
                .and_then(|value| value.parse::<u32>().ok())
                .unwrap_or(0);
            gpu_actor::Backend::Cuda { ordinal }
        }
        other => {
            eprintln!("unknown backend {other:?}; choose wgpu or cuda");
            std::process::exit(2);
        }
    };
    println!("Opening native GPU device using {backend_name} (no backend fallback)...");
    let gpu = match gpu_actor::spawn(
        gpu_actor::Persist { data_dir: data_dir.clone(), activity: activity.clone() },
        backend,
    ) {
        Ok(gpu) => gpu,
        Err(err) => {
            eprintln!("could not open a usable GPU device: {err}");
            std::process::exit(1);
        }
    };
    println!("GPU ready.");

    let runtime =
        tokio::runtime::Builder::new_multi_thread().enable_all().build().expect("failed to build the tokio runtime");
    runtime.block_on(serve(bind, port, token, gpu, data_dir, activity));
}

async fn serve(
    bind: String,
    port: u16,
    token: Option<String>,
    gpu: gpu_actor::GpuActorHandle,
    data_dir: Option<std::path::PathBuf>,
    activity: std::sync::Arc<activity::Activity>,
) {
    let origins = match std::env::var("ALLOWED_ORIGINS") {
        Ok(value) => value
            .split(',')
            .map(str::trim)
            .filter(|origin| !origin.is_empty())
            .map(|origin| {
                origin.parse::<HeaderValue>().map_err(|err| format!("invalid ALLOWED_ORIGINS entry {origin:?}: {err}"))
            })
            .collect::<Result<Vec<_>, _>>(),
        Err(std::env::VarError::NotPresent) => Ok(Vec::new()),
        Err(err) => Err(err.to_string()),
    };
    let origins = match origins {
        Ok(origins) => origins,
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(2);
        }
    };
    let cors = if origins.is_empty() {
        CorsLayer::new()
    } else {
        CorsLayer::new().allow_origin(AllowOrigin::list(origins)).allow_methods(Any).allow_headers(Any)
    };

    let state = AppState { gpu, token, data_dir, activity, jobs: Default::default() };
    let app = routes::router(state).layer(cors).layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES));
    let addr = format!("{bind}:{port}");
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(listener) => listener,
        Err(err) => {
            eprintln!("could not bind {addr}: {err}");
            std::process::exit(1);
        }
    };
    println!("Listening on http://{addr}");
    if let Err(err) = axum::serve(listener, app).await {
        eprintln!("server error: {err}");
    }
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

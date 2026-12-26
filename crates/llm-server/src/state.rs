use std::path::PathBuf;
use std::sync::Arc;

use hmmly_auth_core::StaticToken;

use crate::activity::Activity;
use crate::gpu_actor::GpuActorHandle;
use crate::jobs::Jobs;

/// Shared across every request. `Clone` is cheap: `GpuActorHandle` is
/// just a channel sender, and `token` is compared, never mutated.
#[derive(Clone)]
pub struct AppState {
    pub gpu: GpuActorHandle,
    pub token: Arc<StaticToken>,
    pub data_dir: Option<PathBuf>,
    pub activity: Arc<Activity>,
    pub jobs: Arc<Jobs>,
}

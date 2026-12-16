//! Backend-neutral compute contracts.
//!
//! This crate deliberately does not depend on wgpu, CUDA, Burn, Candle,
//! Axum, or a particular model family. Concrete device adapters implement
//! these small contracts; model plugins keep their own kernels.

use std::fmt;

/// The execution backend selected for a model operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Cuda,
    Wgpu,
}

/// The minimum capabilities a runtime needs from a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceRequirements {
    pub backend: ComputeBackend,
    pub minimum_memory_bytes: Option<u64>,
    pub supports_f32: bool,
}

impl DeviceRequirements {
    pub const fn cuda_f32() -> Self {
        Self {
            backend: ComputeBackend::Cuda,
            minimum_memory_bytes: None,
            supports_f32: true,
        }
    }
}

/// Stable, model-independent information about an initialized device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub backend: ComputeBackend,
    pub ordinal: u32,
    pub name: String,
    pub total_memory_bytes: Option<u64>,
}

/// Errors shared by compute adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComputeError {
    Initialization(String),
    Compilation(String),
    Allocation(String),
    Transfer(String),
    Launch(String),
    Unsupported(String),
}

impl fmt::Display for ComputeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Initialization(message) => write!(f, "device initialization failed: {message}"),
            Self::Compilation(message) => write!(f, "kernel compilation failed: {message}"),
            Self::Allocation(message) => write!(f, "device allocation failed: {message}"),
            Self::Transfer(message) => write!(f, "device transfer failed: {message}"),
            Self::Launch(message) => write!(f, "kernel launch failed: {message}"),
            Self::Unsupported(message) => write!(f, "unsupported compute request: {message}"),
        }
    }
}

impl std::error::Error for ComputeError {}

/// Intentionally small: the model plugin owns its buffers and kernel
/// dispatch; the server owns scheduling and never receives vendor handles.
pub trait ComputeDevice: Send + Sync {
    fn info(&self) -> &DeviceInfo;
    fn supports(&self, requirements: DeviceRequirements) -> bool {
        self.info().backend == requirements.backend
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_requirements_are_backend_specific() {
        let requirements = DeviceRequirements::cuda_f32();
        assert_eq!(requirements.backend, ComputeBackend::Cuda);
        assert!(requirements.supports_f32);
    }
}

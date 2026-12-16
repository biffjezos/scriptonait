//! Shared CUDA device lifecycle.
//!
//! This crate owns CUDA context creation and NVRTC module loading. It does
//! not contain model-specific kernels: LLM and audio runtimes compile and
//! own their own kernels while sharing this device infrastructure.

use std::sync::Arc;

use cudarc::{
    driver::{CudaContext, CudaModule, CudaStream},
    nvrtc::compile_ptx,
};
use hmmly_compute::{ComputeBackend, ComputeError, DeviceInfo};

/// One initialized CUDA device. Keep this value inside the process's
/// single-owner compute actor; model runtimes borrow its context/stream.
pub struct CudaRuntime {
    context: Arc<CudaContext>,
    info: DeviceInfo,
}

impl CudaRuntime {
    /// Opens the requested CUDA ordinal. There is deliberately no CPU or
    /// wgpu fallback: failure means the requested CUDA runtime is unusable.
    pub fn new(ordinal: u32) -> Result<Self, ComputeError> {
        let context = CudaContext::new(ordinal as usize)
            .map_err(|error| ComputeError::Initialization(error.to_string()))?;
        Ok(Self {
            context,
            info: DeviceInfo {
                backend: ComputeBackend::Cuda,
                ordinal,
                name: format!("NVIDIA CUDA device {ordinal}"),
                total_memory_bytes: None,
            },
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// The runtime/actor owns this context. Model adapters may retain an
    /// Arc clone, but must not create another context for the same actor.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.context
    }

    pub fn default_stream(&self) -> Arc<CudaStream> {
        self.context.default_stream()
    }

    /// Compile model-owned CUDA source using the runtime's NVRTC version
    /// and load it into this device context.
    pub fn compile_module(&self, source: &str) -> Result<Arc<CudaModule>, ComputeError> {
        let ptx = compile_ptx(source)
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        self.context
            .load_module(ptx)
            .map_err(|error| ComputeError::Compilation(error.to_string()))
    }
}

impl hmmly_compute::ComputeDevice for CudaRuntime {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires an NVIDIA driver/device; kept opt-in for ordinary CI.
    #[test]
    #[ignore = "requires a CUDA-capable host"]
    fn opens_cuda_device_and_compiles_nvrtc_module() {
        let runtime = CudaRuntime::new(0).expect("CUDA device 0");
        let module = runtime.compile_module(
            r#"extern "C" __global__ void hmmly_cuda_smoke(float *x) { x[0] = 1.0f; }"#,
        ).expect("NVRTC compilation and module load");
        assert!(module.load_function("hmmly_cuda_smoke").is_ok());
    }
}

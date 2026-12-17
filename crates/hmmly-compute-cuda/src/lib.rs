//! Shared CUDA device lifecycle.
//!
//! This crate owns CUDA context creation and NVRTC module loading. It does
//! not contain model-specific kernels: LLM and audio runtimes compile and
//! own their own kernels while sharing this device infrastructure.

//!
//! Kernels are chosen per GPU generation: a plugin embeds one entry file per
//! [`GpuClass`] plus shared headers ([`KernelSources`]), and
//! [`CudaRuntime::compile_kernels`] compiles the entry for the device's class
//! against its exact compute capability. One build serves every NVIDIA card.

mod class;
mod source;

use std::sync::Arc;

use cudarc::{
    driver::{CudaContext, CudaModule, CudaStream},
    nvrtc::{compile_ptx_with_opts, CompileOptions, Ptx},
};
use hmmly_compute::{ComputeBackend, ComputeError, DeviceInfo};

pub use class::{arch_option, GpuClass};
pub use source::{KernelSources, SourceFile};

/// A plugin's kernels compiled for one device.
pub struct CompiledKernels {
    pub module: Arc<CudaModule>,
    /// The device's class.
    pub class: GpuClass,
    /// The class whose entry file was used: the device's own, or the nearest
    /// older one when the plugin has no entry for it.
    pub entry_class: GpuClass,
}

/// Compiles `sources` for `class` to PTX for compute capability
/// `major.minor`. Needs only NVRTC, not a device, so a build host can check
/// every class.
pub fn compile_ptx_for(
    sources: &KernelSources,
    class: GpuClass,
    (major, minor): (i32, i32),
) -> Result<(Ptx, GpuClass), ComputeError> {
    let (entry_class, entry) = sources.entry_for(class)?;
    let text = sources.resolve(class)?;
    let options = CompileOptions {
        options: vec![arch_option(major, minor)],
        name: Some(entry.name.to_string()),
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(text, options)
        .map_err(|error| ComputeError::Compilation(format!("{} for sm_{major}{minor}: {error}", entry.name)))?;
    Ok((ptx, entry_class))
}

/// One initialized CUDA device. Keep this value inside the process's
/// single-owner compute actor; model runtimes borrow its context/stream.
pub struct CudaRuntime {
    context: Arc<CudaContext>,
    info: DeviceInfo,
    capability: (i32, i32),
}

impl CudaRuntime {
    /// Opens the requested CUDA ordinal. There is deliberately no CPU or
    /// wgpu fallback: failure means the requested CUDA runtime is unusable.
    pub fn new(ordinal: u32) -> Result<Self, ComputeError> {
        let init = |error: cudarc::driver::DriverError| ComputeError::Initialization(error.to_string());
        let context = CudaContext::new(ordinal as usize).map_err(init)?;
        let capability = context.compute_capability().map_err(init)?;
        let name = context.name().unwrap_or_else(|_| format!("NVIDIA CUDA device {ordinal}"));
        let total_memory_bytes = context.total_mem().ok().map(|bytes| bytes as u64);
        Ok(Self {
            context,
            info: DeviceInfo { backend: ComputeBackend::Cuda, ordinal, name, total_memory_bytes },
            capability,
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

    /// The device's compute capability, `(major, minor)`.
    pub fn capability(&self) -> (i32, i32) {
        self.capability
    }

    /// The device's kernel class, or an error for a card older than Pascal.
    pub fn class(&self) -> Result<GpuClass, ComputeError> {
        let (major, minor) = self.capability;
        GpuClass::from_compute_capability(major, minor).ok_or_else(|| {
            ComputeError::Unsupported(format!("{} is sm_{major}{minor}; Pascal (sm_60) or newer is required", self.info.name))
        })
    }

    /// Compiles the entry for this device's class against its exact compute
    /// capability and loads it.
    pub fn compile_kernels(&self, sources: &KernelSources) -> Result<CompiledKernels, ComputeError> {
        let class = self.class()?;
        let (ptx, entry_class) = compile_ptx_for(sources, class, self.capability)?;
        let module =
            self.context.load_module(ptx).map_err(|error| ComputeError::Compilation(error.to_string()))?;
        Ok(CompiledKernels { module, class, entry_class })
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
        const SMOKE: SourceFile =
            SourceFile { name: "smoke.cu", text: r#"extern "C" __global__ void hmmly_cuda_smoke(float *x) { x[0] = 1.0f; }"# };
        let sources = KernelSources { entries: &[(GpuClass::Pascal, SMOKE)], headers: &[] };
        let compiled = runtime.compile_kernels(&sources).expect("NVRTC compilation and module load");
        assert!(compiled.module.load_function("hmmly_cuda_smoke").is_ok());
    }
}

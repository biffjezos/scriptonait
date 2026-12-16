//! Native CUDA device adapter and first LLM training kernels.
//!
//! This is an incremental extraction boundary: the CUDA context, NVRTC
//! compilation and stream/buffer lifecycle follow Fahrstuhlmusik's proven
//! cudarc setup. Kernels here are LLM-specific and are not shared with the
//! audio model. The current wgpu trainer is not silently selected as a
//! CUDA fallback; the server integration must switch only when the full
//! LLM forward/backward kernel set has been ported and parity-tested.

use std::sync::Arc;

use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig},
    nvrtc::compile_ptx,
};
use hmmly_compute::{ComputeBackend, ComputeDevice, ComputeError, DeviceInfo};

pub struct CudaLlmDevice {
    context: Arc<CudaContext>,
    _module: Arc<cudarc::driver::CudaModule>,
    zero_kernel: CudaFunction,
    add_kernel: CudaFunction,
    adamw_kernel: CudaFunction,
    info: DeviceInfo,
}

impl CudaLlmDevice {
    /// Initialize a real CUDA device and compile the LLM kernels with NVRTC.
    /// This deliberately has no CPU or wgpu fallback.
    pub fn new(ordinal: u32) -> Result<Self, ComputeError> {
        let context = CudaContext::new(ordinal as usize)
            .map_err(|error| ComputeError::Initialization(error.to_string()))?;
        let ptx = compile_ptx(include_str!("kernels.cu"))
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let module = context.load_module(ptx)
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;

        let zero_kernel = module.load_function("llm_zero")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let add_kernel = module.load_function("llm_add_inplace")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let adamw_kernel = module.load_function("llm_adamw")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;

        Ok(Self {
            context,
            _module: module,
            zero_kernel,
            add_kernel,
            adamw_kernel,
            info: DeviceInfo {
                backend: ComputeBackend::Cuda,
                ordinal,
                name: format!("NVIDIA CUDA device {ordinal}"),
                total_memory_bytes: None,
            },
        })
    }

    pub fn allocate_f32(&self, count: usize) -> Result<CudaSlice<f32>, ComputeError> {
        self.context.default_stream().alloc_zeros::<f32>(count)
            .map_err(|error| ComputeError::Allocation(error.to_string()))
    }

    pub fn upload_f32(&self, values: &[f32]) -> Result<CudaSlice<f32>, ComputeError> {
        self.context.default_stream().clone_htod(values)
            .map_err(|error| ComputeError::Transfer(error.to_string()))
    }

    pub fn download_f32(&self, values: &CudaSlice<f32>) -> Result<Vec<f32>, ComputeError> {
        self.context.default_stream().clone_dtoh(values)
            .map_err(|error| ComputeError::Transfer(error.to_string()))
    }

    pub fn zero(&self, values: &mut CudaSlice<f32>, count: usize) -> Result<(), ComputeError> {
        self.check_count(count, values.len())?;
        if count == 0 { return Ok(()); }
        let count_i = count as i32;
        let stream = self.context.default_stream();
        let mut builder = stream.launch_builder(&self.zero_kernel);
        builder.arg(values);
        builder.arg(&count_i);
        unsafe {
            builder.launch(LaunchConfig::for_num_elems(count as u32))
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        stream.synchronize().map_err(|error| ComputeError::Launch(error.to_string()))
    }

    pub fn add_inplace(
        &self,
        destination: &mut CudaSlice<f32>,
        source: &CudaSlice<f32>,
        count: usize,
    ) -> Result<(), ComputeError> {
        self.check_count(count, destination.len())?;
        self.check_count(count, source.len())?;
        if count == 0 { return Ok(()); }
        let count_i = count as i32;
        let stream = self.context.default_stream();
        let mut builder = stream.launch_builder(&self.add_kernel);
        builder.arg(destination);
        builder.arg(source);
        builder.arg(&count_i);
        unsafe {
            builder.launch(LaunchConfig::for_num_elems(count as u32))
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        stream.synchronize().map_err(|error| ComputeError::Launch(error.to_string()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw(
        &self,
        weights: &mut CudaSlice<f32>,
        gradients: &CudaSlice<f32>,
        first_moment: &mut CudaSlice<f32>,
        second_moment: &mut CudaSlice<f32>,
        count: usize,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
        bias_correction1: f32,
        bias_correction2: f32,
    ) -> Result<(), ComputeError> {
        self.check_count(count, weights.len())?;
        self.check_count(count, gradients.len())?;
        self.check_count(count, first_moment.len())?;
        self.check_count(count, second_moment.len())?;
        if count == 0 { return Ok(()); }
        if ![learning_rate, beta1, beta2, epsilon, weight_decay, bias_correction1, bias_correction2]
            .iter().all(|value| value.is_finite())
            || learning_rate < 0.0 || !(0.0..1.0).contains(&beta1)
            || !(0.0..1.0).contains(&beta2) || epsilon <= 0.0
            || bias_correction1 <= 0.0 || bias_correction2 <= 0.0
        {
            return Err(ComputeError::Unsupported("invalid AdamW parameters".into()));
        }
        let count_i = count as i32;
        let stream = self.context.default_stream();
        let mut builder = stream.launch_builder(&self.adamw_kernel);
        builder.arg(weights);
        builder.arg(gradients);
        builder.arg(first_moment);
        builder.arg(second_moment);
        builder.arg(&count_i);
        builder.arg(&learning_rate);
        builder.arg(&beta1);
        builder.arg(&beta2);
        builder.arg(&epsilon);
        builder.arg(&weight_decay);
        builder.arg(&bias_correction1);
        builder.arg(&bias_correction2);
        unsafe {
            builder.launch(LaunchConfig::for_num_elems(count as u32))
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        stream.synchronize().map_err(|error| ComputeError::Launch(error.to_string()))
    }

    fn check_count(&self, requested: usize, available: usize) -> Result<(), ComputeError> {
        if requested > available || requested > i32::MAX as usize {
            return Err(ComputeError::Unsupported(format!(
                "kernel element count {requested} exceeds buffer length {available} or CUDA int32 range"
            )));
        }
        Ok(())
    }
}

impl ComputeDevice for CudaLlmDevice {
    fn info(&self) -> &DeviceInfo { &self.info }
}

#[cfg(test)]
mod tests {
    use super::*;

    // This test is intentionally opt-in: CI without an NVIDIA driver can
    // compile the crate, while a CUDA runner can execute the same test.
    #[test]
    #[ignore = "requires an NVIDIA CUDA device and driver"]
    fn cuda_vector_kernels_execute_on_device() {
        let device = CudaLlmDevice::new(0).expect("CUDA device and NVRTC must initialize");
        let mut a = device.upload_f32(&[1.0, 2.0, 3.0]).unwrap();
        let b = device.upload_f32(&[4.0, 5.0, 6.0]).unwrap();
        device.add_inplace(&mut a, &b, 3).unwrap();
        assert_eq!(device.download_f32(&a).unwrap(), vec![5.0, 7.0, 9.0]);
        device.zero(&mut a, 3).unwrap();
        assert_eq!(device.download_f32(&a).unwrap(), vec![0.0, 0.0, 0.0]);
    }
}

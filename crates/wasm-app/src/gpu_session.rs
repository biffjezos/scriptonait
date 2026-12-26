//! Opening a WebGPU device, uploading weights to it, and bringing the
//! trained copy back — the GPU session's lifecycle, independent of what
//! runs on it (training, in `training_api.rs`; generation, in
//! `inference.rs`).

use std::rc::Rc;
use std::sync::Arc;

use wasm_bindgen::prelude::*;

use hmmly_compute_wgpu::WgpuDevice;
use hmmly_ml_llm_wgpu::{WgpuModel, WgpuTrainer};
use hmmly_ml_ops::AdamW;

use crate::{js_err, GpuBackend, WasmLLM};
use hmmly_compute::{ComputeDevice, DType};

#[wasm_bindgen]
impl WasmLLM {
    /// Ask the browser for a WebGPU device and upload the weights to it.
    ///
    /// Call once after loading a model. Returns a short description of
    /// what the browser actually gave us — a device name, or why there
    /// isn't one. Generation survives a failure here (it finishes on the
    /// CPU); training does not, because there is no CPU training path.
    pub async fn init_gpu(&self) -> Result<String, JsValue> {
        self.acquire()?;
        let result = self.init_gpu_inner().await;
        self.release();
        result
    }

    /// Everything known about the device, as JSON, for the page to log.
    /// This is the answer to "is it actually using my GPU?".
    pub fn gpu_report(&self) -> String {
        let inner = self.0.borrow();
        let Some(gpu) = inner.gpu.as_ref() else {
            return "{\"available\":false}".to_string();
        };
        let info = gpu.device.adapter_info();
        let limits = gpu.device.device().limits();
        let f16 = gpu.device.dtypes().contains(&DType::F16);
        let training_bytes = gpu.trainer.as_ref().map(WgpuTrainer::allocated_bytes).unwrap_or(0);
        format!(
            "{{\"available\":true,\"adapter\":{},\"backend\":{},\"deviceType\":{},\
             \"f16\":{},\"maxWorkgroupsPerDimension\":{},\
             \"maxStorageBufferBindingSize\":{},\"maxBufferSize\":{},\
             \"trainingStateBytes\":{},\"trainerReady\":{}}}",
            llm_core::json::string(&info.name),
            llm_core::json::string(&format!("{:?}", info.backend)),
            llm_core::json::string(&format!("{:?}", info.device_type)),
            f16,
            limits.max_compute_workgroups_per_dimension,
            limits.max_storage_buffer_binding_size,
            limits.max_buffer_size,
            training_bytes,
            gpu.trainer.is_some(),
        )
    }

    /// What generation will actually run on: a device description, or
    /// "CPU". The page reports this rather than offering it as a choice.
    pub fn device_summary(&self) -> String {
        match &self.0.borrow().gpu {
            Some(gpu) => gpu.summary.clone(),
            None => "CPU".to_string(),
        }
    }

    pub fn using_gpu(&self) -> bool {
        self.0.borrow().gpu.is_some()
    }

    /// Bring the trained weights back from the GPU; see
    /// `sync_from_gpu_inner`.
    pub async fn sync_from_gpu(&self) -> Result<(), JsValue> {
        self.acquire()?;
        let result = self.sync_from_gpu_inner().await;
        self.release();
        result
    }
}

impl WasmLLM {
    async fn init_gpu_inner(&self) -> Result<String, JsValue> {
        let (config, weights) = {
            let inner = self.0.borrow();
            (inner.config, inner.weights.clone())
        };
        if !hmmly_ml_llm::gpu::supports(&config) {
            return Err(js_err("this model's shape is past what the GPU kernels handle"));
        }
        let device = Rc::new(WgpuDevice::request(0).await.map_err(js_err)?);
        let model = WgpuModel::upload(&device, Arc::new(weights), config).await.map_err(js_err)?;
        let info = device.adapter_info();
        let summary = format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);
        let step = self.0.borrow().step;
        self.0.borrow_mut().gpu = Some(GpuBackend {
            device,
            model: Some(model),
            trainer: None,
            uploaded_at_step: step,
            teacher_update: None,
            summary: summary.clone(),
        });
        Ok(summary)
    }

    /// Bring the trained weights back from the GPU and re-upload them to
    /// the generation path.
    ///
    /// Called before anything that reads the weights on this side —
    /// generating, exporting a checkpoint — rather than after every
    /// step: the weights are megabytes, a step is milliseconds, and
    /// between steps nothing here needs to see them.
    pub(crate) async fn sync_from_gpu_inner(&self) -> Result<(), JsValue> {
        let (device, trainer) = {
            let inner = &mut *self.0.borrow_mut();
            let step = inner.step;
            let Some(gpu) = inner.gpu.as_mut() else { return Ok(()) };
            if gpu.uploaded_at_step == step || gpu.trainer.is_none() {
                return Ok(());
            }
            (Rc::clone(&gpu.device), gpu.trainer.take())
        };
        let trainer = trainer.expect("checked above");
        let downloaded = trainer.weights().await;
        self.put_trainer(trainer);
        let weights = downloaded.map_err(js_err)?;

        let config = self.0.borrow().config;
        let model = WgpuModel::upload(&device, Arc::new(weights.clone()), config).await.map_err(js_err)?;
        let inner = &mut *self.0.borrow_mut();
        inner.weights = weights;
        let step = inner.step;
        if let Some(gpu) = inner.gpu.as_mut() {
            gpu.model = Some(model);
            gpu.uploaded_at_step = step;
        }
        Ok(())
    }

    /// The optimizer's moments as of the last step: the trainer's, or those
    /// loaded with the model and not yet trained from.
    pub(crate) async fn current_optimizer(&self) -> Result<Option<AdamW>, JsValue> {
        match self.take_gpu() {
            Some((_, Some(trainer))) => {
                let downloaded = trainer.optimizer().await;
                self.put_trainer(trainer);
                downloaded.map(Some).map_err(js_err)
            }
            _ => Ok(self.0.borrow().optimizer.clone()),
        }
    }
}

/// The GPU trainer is checked out of `WasmLLM` for the length of an
/// awaited operation (the `RefCell` cannot stay borrowed across it) and
/// put back after. These are the only places that do the checkout.
impl WasmLLM {
    /// The device and the trainer, taking the trainer out. `None` without a
    /// GPU device; the trainer is `None` until the first step builds it.
    /// Give it back with `put_trainer`.
    pub(crate) fn take_gpu(&self) -> Option<(Rc<WgpuDevice>, Option<WgpuTrainer>)> {
        let inner = &mut *self.0.borrow_mut();
        let gpu = inner.gpu.as_mut()?;
        Some((Rc::clone(&gpu.device), gpu.trainer.take()))
    }

    /// `take_gpu`, building the trainer from the current weights and moments
    /// when there is none yet. `no_gpu` is the message when there is no device.
    pub(crate) async fn take_or_build_trainer(&self, no_gpu: &str) -> Result<(Rc<WgpuDevice>, WgpuTrainer), JsValue> {
        let Some((device, trainer)) = self.take_gpu() else {
            return Err(js_err(no_gpu));
        };
        let trainer = match trainer {
            Some(existing) => existing,
            None => {
                let (config, weights, optimizer, step, seed) = {
                    let inner = self.0.borrow();
                    (inner.config, inner.weights.clone(), inner.optimizer.clone(), inner.step, inner.seed)
                };
                WgpuTrainer::new(&device, config, &weights, optimizer.as_ref(), step, seed).await.map_err(js_err)?
            }
        };
        Ok((device, trainer))
    }

    pub(crate) fn put_trainer(&self, trainer: WgpuTrainer) {
        if let Some(gpu) = self.0.borrow_mut().gpu.as_mut() {
            gpu.trainer = Some(trainer);
        }
    }
}

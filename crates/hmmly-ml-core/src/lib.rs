//! Model-agnostic ML runtime contracts shared by server and model plugins.
//!
//! This crate intentionally contains no HTTP, CUDA, wgpu, Burn, Candle,
//! tokenizer or architecture-specific code.

use std::collections::BTreeMap;

use hmmly_compute::{ComputeDevice, DeviceRequirements};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescriptor {
    pub id: String,
    pub version: String,
    pub description: String,
    pub training_backends: Vec<DeviceRequirements>,
    pub inference_backends: Vec<DeviceRequirements>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArtifact {
    pub format: String,
    pub format_version: u32,
    pub model_id: String,
    pub model_version: String,
    pub metadata: BTreeMap<String, String>,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrainingConfig {
    pub values: BTreeMap<String, f64>,
    pub labels: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingBatch {
    /// Model-plugin-defined serialized batch. The shared server transports
    /// it without interpreting model-specific tensors or token IDs.
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainMetrics {
    pub step: u64,
    pub loss: f64,
    pub learning_rate: f64,
    pub samples: u64,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainingSummary {
    pub final_step: u64,
    pub cancelled: bool,
    pub checkpoint: Option<ModelArtifact>,
}

pub trait Trainer: Send {
    fn train_batch(&mut self, batch: TrainingBatch) -> Result<TrainMetrics, String>;
    fn checkpoint(&mut self) -> Result<ModelArtifact, String>;
    fn restore(&mut self, artifact: &ModelArtifact) -> Result<(), String>;
    fn cancel(&mut self) -> Result<(), String>;
    fn finish(&mut self) -> Result<TrainingSummary, String>;
}

pub trait InferenceEngine: Send {
    fn infer(&mut self, request: &[u8]) -> Result<Vec<u8>, String>;
}

pub trait ModelRuntime: Send + Sync {
    fn descriptor(&self) -> ModelDescriptor;
    fn validate_artifact(&self, artifact: &ModelArtifact) -> Result<(), String>;
    fn create_trainer(
        &self,
        device: &dyn ComputeDevice,
        config: TrainingConfig,
    ) -> Result<Box<dyn Trainer>, String>;
    fn create_inference(
        &self,
        device: &dyn ComputeDevice,
        artifact: &ModelArtifact,
    ) -> Result<Box<dyn InferenceEngine>, String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_artifact_envelope_is_versioned_and_transportable() {
        let artifact = ModelArtifact {
            format: "hmmly.model".into(),
            format_version: 1,
            model_id: "example".into(),
            model_version: "0.1.0".into(),
            metadata: BTreeMap::new(),
            payload: vec![1, 2, 3],
        };
        assert_eq!(artifact.format_version, 1);
        assert_eq!(artifact.payload, [1, 2, 3]);
    }
}

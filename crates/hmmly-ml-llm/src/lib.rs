//! LLM-specific model runtime and training implementation.
//!
//! This crate is deliberately separate from the model-agnostic
//! `hmmly-ml-core` contracts and the shared CUDA device runtime. The
//! canonical CPU model in `llm-core` remains the source of truth for
//! parameter ordering and checkpoint-compatible serialization.

mod cuda_model;
mod cuda_trainer;
mod parameters;

pub use cuda_model::CudaLlmModel;
pub use cuda_trainer::{CudaLlmTrainer, CudaStepReport};

pub use parameters::{layer_tensor_count, ParameterLayout, ParameterTensor};

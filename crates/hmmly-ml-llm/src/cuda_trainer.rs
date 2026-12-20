//! CUDA-backed LLM training orchestration.
//!
//! The sequence-level schedule follows `llm-gpu::trainer`: clear
//! parameter gradients once per batch, run each sequence through forward
//! and backward while accumulating into shared gradient buffers, compute
//! the global norm of the batch-summed gradients, then apply one AdamW
//! update with batch averaging and clipping folded into its scale.

use std::collections::BTreeMap;

use cudarc::driver::CudaSlice;
use hmmly_ml_core::ModelArtifact;
use llm_core::{
    config::{LayerSharing, ModelConfig},
    model::{ModelWeights, ADAM_BETA1, ADAM_BETA2, ADAM_EPS},
    rng::Rng,
};
use llm_cuda::CudaLlmDevice;

use crate::{
    cuda_model::{CudaLlmModel, ForwardCache},
    layer_tensor_count, ParameterLayout,
};

const ADAM_EPSILON: f32 = ADAM_EPS;
const CHECKPOINT_FORMAT: &str = "hmmly.llm.cuda-checkpoint";
const CHECKPOINT_MAGIC: &[u8; 8] = b"HMLLCUDA";

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CudaStepReport {
    pub step: i32,
    pub loss: f32,
    pub grad_norm: f32,
    pub tokens: usize,
}

pub struct CudaLlmTrainer {
    model: CudaLlmModel,
    layout: ParameterLayout,
    gradients: Vec<CudaSlice<f32>>,
    first_moment: Vec<CudaSlice<f32>>,
    second_moment: Vec<CudaSlice<f32>>,
    step: i32,
}

struct BackwardScratch {
    d_hidden: CudaSlice<f32>,
    d_a: CudaSlice<f32>,
    d_b: CudaSlice<f32>,
    d_c: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_k: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    act: CudaSlice<f32>,
    d_act: CudaSlice<f32>,
    d_gate: CudaSlice<f32>,
    d_up: Option<CudaSlice<f32>>,
}

impl BackwardScratch {
    fn new(device: &CudaLlmDevice, config: &ModelConfig, rows: usize) -> Result<Self, String> {
        let h = config.hidden_dim;
        let kv = config.kv_dim();
        let ffn = config.ffn_dim();
        let alloc = |n| device.allocate_f32(n).map_err(|e| e.to_string());
        Ok(Self {
            d_hidden: alloc(rows * h)?,
            d_a: alloc(rows * h)?,
            d_b: alloc(rows * h)?,
            d_c: alloc(rows * h)?,
            d_q: alloc(rows * h)?,
            d_k: alloc(rows * kv)?,
            d_v: alloc(rows * kv)?,
            act: alloc(rows * ffn)?,
            d_act: alloc(rows * ffn)?,
            d_gate: alloc(rows * ffn)?,
            d_up: if config.activation.is_gated() { Some(alloc(rows * ffn)?) } else { None },
        })
    }
}

impl CudaLlmTrainer {
    pub fn new(device: &CudaLlmDevice, config: ModelConfig, weights: &ModelWeights) -> Result<Self, String> {
        let layout = ParameterLayout::for_config(&config)?;
        layout.validate_weights(weights)?;
        let model = CudaLlmModel::new(device, config, weights)?;
        let mut gradients = Vec::with_capacity(layout.tensors().len());
        let mut first_moment = Vec::with_capacity(layout.tensors().len());
        let mut second_moment = Vec::with_capacity(layout.tensors().len());
        for tensor in layout.tensors() {
            gradients.push(device.allocate_f32(tensor.elements).map_err(|e| e.to_string())?);
            first_moment.push(device.allocate_f32(tensor.elements).map_err(|e| e.to_string())?);
            second_moment.push(device.allocate_f32(tensor.elements).map_err(|e| e.to_string())?);
        }
        Ok(Self { model, layout, gradients, first_moment, second_moment, step: 0 })
    }

    pub fn config(&self) -> &ModelConfig {
        self.model.config()
    }

    pub fn step(&self) -> i32 {
        self.step
    }

    /// Train one batch. Inputs and targets are concatenated sequences of
    /// equal length; every sequence contributes an unaveraged gradient,
    /// and the batch average is applied once in the AdamW update.
    pub fn train_batch(
        &mut self,
        device: &CudaLlmDevice,
        inputs: &[u32],
        targets: &[u32],
        learning_rate: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) -> Result<CudaStepReport, String> {
        self.train_batch_with_core_loops(device, inputs, targets, learning_rate, weight_decay, grad_clip, None)
    }

    /// Sample recurrent-core depth from the same RNG policy as llm-core,
    /// once per batch/update, then use that layout for every sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn train_batch_sampled(
        &mut self,
        device: &CudaLlmDevice,
        inputs: &[u32],
        targets: &[u32],
        learning_rate: f32,
        weight_decay: f32,
        grad_clip: f32,
        rng: &mut Rng,
    ) -> Result<CudaStepReport, String> {
        let core_loops = self.model.config().sample_core_loops(rng);
        self.train_batch_with_core_loops(device, inputs, targets, learning_rate, weight_decay, grad_clip, core_loops)
    }

    /// Train using the same sampled recurrent-core depth for every sequence
    /// in this batch, matching llm-core's per-step layout semantics.
    #[allow(clippy::too_many_arguments)]
    pub fn train_batch_with_core_loops(
        &mut self,
        device: &CudaLlmDevice,
        inputs: &[u32],
        targets: &[u32],
        learning_rate: f32,
        weight_decay: f32,
        grad_clip: f32,
        core_loops: Option<usize>,
    ) -> Result<CudaStepReport, String> {
        let context = self.model.config().context_len;
        if inputs.is_empty() || inputs.len() != targets.len() {
            return Err("training inputs and targets must be nonempty and have equal lengths".into());
        }
        if !learning_rate.is_finite()
            || learning_rate < 0.0
            || !weight_decay.is_finite()
            || weight_decay < 0.0
            || !grad_clip.is_finite()
            || grad_clip <= 0.0
        {
            return Err("learning rate, weight decay, or gradient clip is invalid".into());
        }
        // The current trainer consumes fixed-length sequences. Infer the
        // row count from the caller's batch shape by requiring one full
        // context sequence per item; shorter sequence support is exposed
        // through train_sequence below.
        if inputs.len() > context && !inputs.len().is_multiple_of(context) {
            return Err(format!("batch length must be a multiple of context length {context}"));
        }
        let rows = if inputs.len() <= context { inputs.len() } else { context };
        if rows < 2 {
            return Err("training sequences must contain at least two tokens".into());
        }
        if !inputs.len().is_multiple_of(rows) {
            return Err("batch cannot be split into equal sequences".into());
        }
        let batch_size = inputs.len() / rows;

        for gradient in &mut self.gradients {
            device.zero(gradient, gradient.len()).map_err(|e| e.to_string())?;
        }

        let mut total_loss = 0.0f64;
        for batch_index in 0..batch_size {
            let start = batch_index * rows;
            let seq_inputs = &inputs[start..start + rows];
            let seq_targets = &targets[start..start + rows];
            let cache = self.model.forward_cached(device, seq_inputs, core_loops)?;
            let target_device = device.upload_u32(seq_targets).map_err(|e| e.to_string())?;
            let mut d_logits =
                device.allocate_f32(rows * self.model.config().vocab_size()).map_err(|e| e.to_string())?;
            let mut loss_rows = device.allocate_f32(rows).map_err(|e| e.to_string())?;
            device
                .cross_entropy(
                    &cache.logits,
                    &target_device,
                    &mut d_logits,
                    &mut loss_rows,
                    rows,
                    self.model.config().vocab_size(),
                )
                .map_err(|e| e.to_string())?;
            total_loss += device
                .download_f32(&loss_rows)
                .map_err(|e| e.to_string())?
                .iter()
                .map(|value| *value as f64)
                .sum::<f64>();
            let mut scratch = BackwardScratch::new(device, self.model.config(), rows)?;
            self.backward_sequence(device, &cache, &d_logits, &mut scratch)?;
        }

        // Match llm-gpu: the norm is computed from summed gradients and
        // scaled by 1/batch before clipping and AdamW.
        let mut scalar = device.allocate_f32(1).map_err(|e| e.to_string())?;
        let mut sum_sq = 0.0f64;
        for gradient in &self.gradients {
            device.reduce_sumsq(gradient, &mut scalar, gradient.len()).map_err(|e| e.to_string())?;
            sum_sq += device.download_f32(&scalar).map_err(|e| e.to_string())?[0] as f64;
        }
        let grad_norm = (sum_sq.sqrt() as f32) / batch_size as f32;
        let clip_scale =
            if grad_norm.is_finite() && grad_norm > grad_clip && grad_norm > 0.0 { grad_clip / grad_norm } else { 1.0 };
        let grad_scale = clip_scale / batch_size as f32;

        self.step = self.step.checked_add(1).ok_or_else(|| "optimizer step overflow".to_string())?;
        let bias1 = 1.0 - ADAM_BETA1.powi(self.step);
        let bias2 = 1.0 - ADAM_BETA2.powi(self.step);
        for index in 0..self.gradients.len() {
            let decay = if self.layout.tensors()[index].weight_decay { weight_decay } else { 0.0 };
            let count = self.layout.tensors()[index].elements;
            device
                .adamw(
                    &mut self.model.parameters[index],
                    &self.gradients[index],
                    &mut self.first_moment[index],
                    &mut self.second_moment[index],
                    count,
                    grad_scale,
                    learning_rate,
                    ADAM_BETA1,
                    ADAM_BETA2,
                    ADAM_EPSILON,
                    decay,
                    bias1,
                    bias2,
                )
                .map_err(|e| e.to_string())?;
        }

        Ok(CudaStepReport {
            step: self.step,
            loss: (total_loss / (batch_size * rows) as f64) as f32,
            grad_norm,
            tokens: batch_size * rows,
        })
    }

    /// The mean loss over whole sequences with the current weights; nothing is
    /// trained, so gradients and optimizer state are untouched.
    pub fn eval_loss(&mut self, device: &CudaLlmDevice, inputs: &[u32], targets: &[u32]) -> Result<f32, String> {
        let context = self.model.config().context_len;
        if inputs.is_empty() || inputs.len() != targets.len() || !inputs.len().is_multiple_of(context) {
            return Err(format!("evaluation needs whole sequences of {context} tokens"));
        }
        let vocab = self.model.config().vocab_size();
        let mut total = 0.0f64;
        for (seq_inputs, seq_targets) in inputs.chunks(context).zip(targets.chunks(context)) {
            let cache = self.model.forward_cached(device, seq_inputs, None)?;
            let target_device = device.upload_u32(seq_targets).map_err(|e| e.to_string())?;
            let mut d_logits = device.allocate_f32(context * vocab).map_err(|e| e.to_string())?;
            let mut loss_rows = device.allocate_f32(context).map_err(|e| e.to_string())?;
            device
                .cross_entropy(&cache.logits, &target_device, &mut d_logits, &mut loss_rows, context, vocab)
                .map_err(|e| e.to_string())?;
            total += device.download_f32(&loss_rows).map_err(|e| e.to_string())?.iter().map(|v| *v as f64).sum::<f64>();
        }
        Ok((total / inputs.len() as f64) as f32)
    }

    fn backward_sequence(
        &mut self,
        device: &CudaLlmDevice,
        cache: &ForwardCache,
        d_logits: &CudaSlice<f32>,
        scratch: &mut BackwardScratch,
    ) -> Result<(), String> {
        let c = self.model.config();
        let t = cache.ids.len();
        let h = c.hidden_dim;
        let kv = c.kv_dim();
        let ffn = c.ffn_dim();
        let vocab = c.vocab_size();
        let heads = c.num_heads;
        let kv_heads = c.num_kv_heads;
        let head_dim = c.head_dim();
        let band = t.min(c.effective_window());
        let stride = layer_tensor_count(c);
        let final_gain = 1 + c.unique_layer_count() * stride;

        // Tied output projection contributes to the same embedding
        // gradient later updated by the input-embedding scatter.
        device
            .linear_backward_weights(d_logits, &cache.final_normed, &mut self.gradients[0], t, h, vocab)
            .map_err(|e| e.to_string())?;
        device
            .linear_backward_input(d_logits, &self.model.parameters[0], &mut scratch.d_a, t, h, vocab)
            .map_err(|e| e.to_string())?;
        device
            .rmsnorm_backward_gain(
                &scratch.d_a,
                &cache.h_final,
                &cache.final_inv_rms,
                &mut self.gradients[final_gain],
                t,
                h,
            )
            .map_err(|e| e.to_string())?;
        device
            .rmsnorm_backward_input(
                &scratch.d_a,
                &cache.h_final,
                &self.model.parameters[final_gain],
                &cache.final_inv_rms,
                &mut scratch.d_hidden,
                t,
                h,
            )
            .map_err(|e| e.to_string())?;

        let layout = &cache.layout;
        for depth in (0..layout.depth()).rev() {
            let group = layout.group(depth);
            let base = 1 + group * stride;
            let weights = &self.model.parameters[base..base + stride];
            let down = stride - 1;
            let grads = base;

            let layer = &cache.layers[depth];
            // MLP branch.
            device
                .activation_forward(c.activation, &layer.gate, layer.up.as_ref(), &mut scratch.act, t * ffn)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_weights(&scratch.d_hidden, &scratch.act, &mut self.gradients[grads + down], t, ffn, h)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_input(&scratch.d_hidden, &weights[down], &mut scratch.d_act, t, ffn, h)
                .map_err(|e| e.to_string())?;
            device
                .activation_backward(
                    c.activation,
                    &scratch.d_act,
                    &layer.gate,
                    layer.up.as_ref(),
                    &mut scratch.d_gate,
                    scratch.d_up.as_mut(),
                    t * ffn,
                )
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_weights(&scratch.d_gate, &layer.normed2, &mut self.gradients[grads + 6], t, h, ffn)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_input(&scratch.d_gate, &weights[6], &mut scratch.d_a, t, h, ffn)
                .map_err(|e| e.to_string())?;
            if let Some(d_up) = &scratch.d_up {
                device
                    .linear_backward_weights(d_up, &layer.normed2, &mut self.gradients[grads + 7], t, h, ffn)
                    .map_err(|e| e.to_string())?;
                device
                    .linear_backward_input(d_up, &weights[7], &mut scratch.d_b, t, h, ffn)
                    .map_err(|e| e.to_string())?;
                device.add_inplace(&mut scratch.d_a, &scratch.d_b, t * h).map_err(|e| e.to_string())?;
            }
            device
                .rmsnorm_backward_gain(
                    &scratch.d_a,
                    &layer.h_after_attn,
                    &layer.inv_rms2,
                    &mut self.gradients[grads + 5],
                    t,
                    h,
                )
                .map_err(|e| e.to_string())?;
            device
                .rmsnorm_backward_input(
                    &scratch.d_a,
                    &layer.h_after_attn,
                    &weights[5],
                    &layer.inv_rms2,
                    &mut scratch.d_c,
                    t,
                    h,
                )
                .map_err(|e| e.to_string())?;
            device.add_inplace(&mut scratch.d_hidden, &scratch.d_c, t * h).map_err(|e| e.to_string())?;

            // Attention branch.
            device
                .linear_backward_weights(&scratch.d_hidden, &layer.concat, &mut self.gradients[grads + 4], t, h, h)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_input(&scratch.d_hidden, &weights[4], &mut scratch.d_a, t, h, h)
                .map_err(|e| e.to_string())?;
            device
                .attention_backward(
                    &scratch.d_a,
                    &layer.q,
                    &layer.k,
                    &layer.v,
                    &layer.probs,
                    &mut scratch.d_q,
                    &mut scratch.d_k,
                    &mut scratch.d_v,
                    t,
                    heads,
                    kv_heads,
                    head_dim,
                    band,
                )
                .map_err(|e| e.to_string())?;
            device.rope(&mut scratch.d_q, t, heads, head_dim, 0, c.rope_theta, true).map_err(|e| e.to_string())?;
            device.rope(&mut scratch.d_k, t, kv_heads, head_dim, 0, c.rope_theta, true).map_err(|e| e.to_string())?;
            device
                .linear_backward_weights(&scratch.d_q, &layer.normed1, &mut self.gradients[grads + 1], t, h, h)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_weights(&scratch.d_k, &layer.normed1, &mut self.gradients[grads + 2], t, h, kv)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_weights(&scratch.d_v, &layer.normed1, &mut self.gradients[grads + 3], t, h, kv)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_input(&scratch.d_q, &weights[1], &mut scratch.d_a, t, h, h)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_input(&scratch.d_k, &weights[2], &mut scratch.d_b, t, h, kv)
                .map_err(|e| e.to_string())?;
            device
                .linear_backward_input(&scratch.d_v, &weights[3], &mut scratch.d_c, t, h, kv)
                .map_err(|e| e.to_string())?;
            device.add_inplace(&mut scratch.d_a, &scratch.d_b, t * h).map_err(|e| e.to_string())?;
            device.add_inplace(&mut scratch.d_a, &scratch.d_c, t * h).map_err(|e| e.to_string())?;
            device
                .rmsnorm_backward_gain(&scratch.d_a, &layer.h_in, &layer.inv_rms1, &mut self.gradients[grads], t, h)
                .map_err(|e| e.to_string())?;
            device
                .rmsnorm_backward_input(&scratch.d_a, &layer.h_in, &weights[0], &layer.inv_rms1, &mut scratch.d_c, t, h)
                .map_err(|e| e.to_string())?;
            device.add_inplace(&mut scratch.d_hidden, &scratch.d_c, t * h).map_err(|e| e.to_string())?;
        }

        device
            .embedding_scatter_add(&cache.ids, &scratch.d_hidden, &mut self.gradients[0], t, vocab, h)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn download_weights(&self, device: &CudaLlmDevice) -> Result<ModelWeights, String> {
        let mut flat = Vec::with_capacity(self.layout.total_elements());
        for parameter in &self.model.parameters {
            flat.extend(device.download_f32(parameter).map_err(|e| e.to_string())?);
        }
        self.layout.restore(&flat, self.model.config())
    }

    /// Export Adam moments in the same canonical parameter order, along
    /// with the update count needed for bias correction after resume.
    pub fn download_optimizer_state(
        &self,
        device: &CudaLlmDevice,
    ) -> Result<(ModelWeights, ModelWeights, i32), String> {
        let mut first = Vec::with_capacity(self.layout.total_elements());
        let mut second = Vec::with_capacity(self.layout.total_elements());
        for tensor in &self.first_moment {
            first.extend(device.download_f32(tensor).map_err(|e| e.to_string())?);
        }
        for tensor in &self.second_moment {
            second.extend(device.download_f32(tensor).map_err(|e| e.to_string())?);
        }
        Ok((
            self.layout.restore(&first, self.model.config())?,
            self.layout.restore(&second, self.model.config())?,
            self.step,
        ))
    }

    pub fn restore_optimizer_state(
        &mut self,
        device: &CudaLlmDevice,
        first: &ModelWeights,
        second: &ModelWeights,
        step: i32,
    ) -> Result<(), String> {
        if step < 0 {
            return Err("optimizer step cannot be negative".into());
        }
        let first = self.layout.flatten(first)?;
        let second = self.layout.flatten(second)?;
        for (index, tensor) in self.layout.tensors().iter().enumerate() {
            let start: usize = self.layout.tensors()[..index].iter().map(|item| item.elements).sum();
            let end = start + tensor.elements;
            let first_device = device.upload_f32(&first[start..end]).map_err(|e| e.to_string())?;
            let second_device = device.upload_f32(&second[start..end]).map_err(|e| e.to_string())?;
            device
                .copy_f32(&first_device, &mut self.first_moment[index], tensor.elements)
                .map_err(|e| e.to_string())?;
            device
                .copy_f32(&second_device, &mut self.second_moment[index], tensor.elements)
                .map_err(|e| e.to_string())?;
        }
        self.step = step;
        Ok(())
    }

    /// Export model weights and Adam state in the shared, versioned
    /// artifact envelope. Tokenizer/corpus and session metadata remain
    /// owned by the session layer, not by this model plugin.
    pub fn checkpoint_artifact(
        &self,
        device: &CudaLlmDevice,
        model_id: impl Into<String>,
        model_version: impl Into<String>,
    ) -> Result<ModelArtifact, String> {
        let weights = self.download_weights(device)?.to_bytes();
        let optimizer = self.optimizer_state_bytes(device)?;
        let payload = encode_checkpoint_payload(&weights, &optimizer)?;
        let mut metadata = BTreeMap::new();
        metadata.insert("config_fingerprint".into(), config_fingerprint(self.model.config()));
        metadata.insert("step".into(), self.step.to_string());
        metadata.insert("weights_bytes".into(), weights.len().to_string());
        metadata.insert("optimizer_bytes".into(), optimizer.len().to_string());
        Ok(ModelArtifact {
            format: CHECKPOINT_FORMAT.into(),
            format_version: 1,
            model_id: model_id.into(),
            model_version: model_version.into(),
            metadata,
            payload,
        })
    }

    /// Restore a checkpoint produced by checkpoint_artifact. Shape and
    /// architecture checks happen before any live device parameters change.
    pub fn restore_artifact(&mut self, device: &CudaLlmDevice, artifact: &ModelArtifact) -> Result<(), String> {
        if artifact.format != CHECKPOINT_FORMAT || artifact.format_version != 1 {
            return Err("unsupported CUDA LLM checkpoint format or version".into());
        }
        let expected_config = config_fingerprint(self.model.config());
        if artifact.metadata.get("config_fingerprint") != Some(&expected_config) {
            return Err("checkpoint model configuration does not match this trainer".into());
        }
        let (weight_bytes, optimizer_bytes) = decode_checkpoint_payload(&artifact.payload)?;
        if artifact.metadata.get("weights_bytes").and_then(|value| value.parse::<usize>().ok())
            != Some(weight_bytes.len())
            || artifact.metadata.get("optimizer_bytes").and_then(|value| value.parse::<usize>().ok())
                != Some(optimizer_bytes.len())
        {
            return Err("checkpoint payload lengths do not match artifact metadata".into());
        }
        let weights = ModelWeights::from_bytes(weight_bytes, self.model.config())?;
        self.layout.validate_weights(&weights)?;
        // Validate optimizer format, shapes and step before changing any
        // live device buffer, so a corrupt artifact cannot half-restore.
        let optimizer = llm_core::model::AdamState::from_bytes(optimizer_bytes, self.model.config())?;
        let (first, second, step) = optimizer.parts();
        if artifact.metadata.get("step").and_then(|value| value.parse::<i32>().ok()) != Some(step) {
            return Err("checkpoint step metadata does not match its optimizer state".into());
        }
        let flat = self.layout.flatten(&weights)?;
        let mut offset = 0usize;
        for (index, tensor) in self.layout.tensors().iter().enumerate() {
            let end = offset
                .checked_add(tensor.elements)
                .ok_or_else(|| "checkpoint parameter offset overflows usize".to_string())?;
            let uploaded = device.upload_f32(&flat[offset..end]).map_err(|e| e.to_string())?;
            device
                .copy_f32(&uploaded, &mut self.model.parameters[index], tensor.elements)
                .map_err(|e| e.to_string())?;
            offset = end;
        }
        self.restore_optimizer_state(device, first, second, step)?;
        Ok(())
    }

    /// Serialize Adam moments and the update counter using llm-core's
    /// established optimizer-state format. This keeps CUDA checkpoints
    /// resumable by the existing training/checkpoint machinery.
    pub fn optimizer_state_bytes(&self, device: &CudaLlmDevice) -> Result<Vec<u8>, String> {
        let (first, second, step) = self.download_optimizer_state(device)?;
        Ok(llm_core::model::AdamState::from_parts(first, second, step).to_bytes())
    }

    /// Restore moments from the canonical llm-core optimizer-state format.
    pub fn restore_optimizer_state_bytes(&mut self, device: &CudaLlmDevice, bytes: &[u8]) -> Result<(), String> {
        let state = llm_core::model::AdamState::from_bytes(bytes, self.model.config())?;
        let (first, second, step) = state.parts();
        self.restore_optimizer_state(device, first, second, step)
    }

    pub fn forward(&self, device: &CudaLlmDevice, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.model.forward(device, tokens)
    }
}

fn config_fingerprint(config: &ModelConfig) -> String {
    let sharing = match config.layer_sharing {
        LayerSharing::Off => "off".to_string(),
        LayerSharing::UniformGroups { unique_layers } => format!("uniform:{unique_layers}"),
        LayerSharing::RecurrentCore { prelude_layers, coda_layers, core_loop_min, core_loop_max } => {
            format!("recurrent:{prelude_layers}:{coda_layers}:{core_loop_min}:{core_loop_max}")
        }
    };
    format!(
        "v2|layers={}|hidden={}|heads={}|kv_heads={}|context={}|vocab={}|rope={:08x}|ple={}|window={}|activation={}|sharing={sharing}",
        config.num_layers,
        config.hidden_dim,
        config.num_heads,
        config.num_kv_heads,
        config.context_len,
        config.vocab_size,
        config.rope_theta.to_bits(),
        config.use_ple,
        config.local_window,
        config.activation.id(),
    )
}

fn encode_checkpoint_payload(weights: &[u8], optimizer: &[u8]) -> Result<Vec<u8>, String> {
    let weights_len = u64::try_from(weights.len()).map_err(|_| "weights payload is too large")?;
    let optimizer_len = u64::try_from(optimizer.len()).map_err(|_| "optimizer payload is too large")?;
    let capacity = 24usize
        .checked_add(weights.len())
        .and_then(|value| value.checked_add(optimizer.len()))
        .ok_or_else(|| "checkpoint payload size overflows usize".to_string())?;
    let mut payload = Vec::with_capacity(capacity);
    payload.extend_from_slice(CHECKPOINT_MAGIC);
    payload.extend_from_slice(&weights_len.to_le_bytes());
    payload.extend_from_slice(&optimizer_len.to_le_bytes());
    payload.extend_from_slice(weights);
    payload.extend_from_slice(optimizer);
    Ok(payload)
}

fn decode_checkpoint_payload(payload: &[u8]) -> Result<(&[u8], &[u8]), String> {
    if payload.len() < 24 || &payload[..8] != CHECKPOINT_MAGIC {
        return Err("CUDA LLM checkpoint payload has an invalid header".into());
    }
    let weights_len = usize::try_from(u64::from_le_bytes(payload[8..16].try_into().unwrap()))
        .map_err(|_| "checkpoint weights length exceeds this platform's address space")?;
    let optimizer_len = usize::try_from(u64::from_le_bytes(payload[16..24].try_into().unwrap()))
        .map_err(|_| "checkpoint optimizer length exceeds this platform's address space")?;
    let weights_end =
        24usize.checked_add(weights_len).ok_or_else(|| "checkpoint weights length overflows usize".to_string())?;
    let payload_end = weights_end
        .checked_add(optimizer_len)
        .ok_or_else(|| "checkpoint optimizer length overflows usize".to_string())?;
    if payload_end != payload.len() {
        return Err("CUDA LLM checkpoint payload is truncated or has trailing data".into());
    }
    Ok((&payload[24..weights_end], &payload[weights_end..payload_end]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_core::{
        config::{LayerSharing, ModelConfig},
        model::{self, AdamState},
        ops,
    };

    fn max_f32_diff_from_bytes(left: &[u8], right: &[u8]) -> f32 {
        assert_eq!(left.len(), right.len());
        let (left_chunks, left_remainder) = left.as_chunks::<4>();
        let (right_chunks, right_remainder) = right.as_chunks::<4>();
        assert!(left_remainder.is_empty() && right_remainder.is_empty());
        left_chunks
            .iter()
            .zip(right_chunks.iter())
            .map(|(a, b)| (f32::from_le_bytes(*a) - f32::from_le_bytes(*b)).abs())
            .fold(0.0f32, f32::max)
    }

    fn tiny_config() -> ModelConfig {
        ModelConfig {
            num_layers: 2,
            hidden_dim: 8,
            num_heads: 2,
            num_kv_heads: 1,
            context_len: 6,
            local_window: 6,
            ..ModelConfig::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_step(
        weights: &mut ModelWeights,
        adam: &mut AdamState,
        config: &ModelConfig,
        inputs: &[u32],
        targets: &[u32],
        lr: f32,
        weight_decay: f32,
        grad_clip: f32,
        core_loops: Option<usize>,
    ) -> (f32, f32) {
        let rows = inputs.len().min(config.context_len);
        assert!(rows >= 2 && inputs.len().is_multiple_of(rows));
        assert_eq!(inputs.len(), targets.len());
        let batch_size = inputs.len() / rows;
        let mut gradients = ModelWeights::zeros(config);
        let mut total_loss = 0.0f32;
        let layout = config.layer_layout(core_loops);
        for batch_index in 0..batch_size {
            let start = batch_index * rows;
            let (logits, cache) = model::forward(weights, config, &inputs[start..start + rows], &layout).unwrap();
            let (loss, d_logits) =
                ops::cross_entropy(&logits, &targets[start..start + rows], rows, config.vocab_size()).unwrap();
            total_loss += loss;
            model::backward_into(weights, config, &cache, &d_logits, &mut gradients).unwrap();
        }
        gradients.scale_(1.0 / batch_size as f32);
        let grad_norm = model::clip_global_norm(&mut gradients, grad_clip);
        adam.step(weights, &gradients, lr, weight_decay);
        (total_loss / batch_size as f32, grad_norm)
    }

    #[test]
    fn checkpoint_payload_roundtrips_and_rejects_corruption() {
        let weights = [1u8, 2, 3, 4];
        let optimizer = [9u8, 8, 7];
        let encoded = encode_checkpoint_payload(&weights, &optimizer).unwrap();
        let (decoded_weights, decoded_optimizer) = decode_checkpoint_payload(&encoded).unwrap();
        assert_eq!(decoded_weights, weights);
        assert_eq!(decoded_optimizer, optimizer);

        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(decode_checkpoint_payload(&trailing).is_err());
        assert!(decode_checkpoint_payload(&encoded[..encoded.len() - 1]).is_err());
        assert!(decode_checkpoint_payload(b"not-a-checkpoint").is_err());
    }

    /// A recurrent core can run at a sampled depth smaller than its maximum.
    /// The backward pass must consume the exact layout saved by forward.
    #[test]
    #[ignore = "requires an NVIDIA CUDA device, driver, and NVRTC"]
    fn cuda_recurrent_core_step_matches_llm_core() {
        let config = ModelConfig {
            num_layers: 2,
            hidden_dim: 8,
            num_heads: 2,
            num_kv_heads: 1,
            context_len: 6,
            local_window: 6,
            layer_sharing: LayerSharing::RecurrentCore {
                prelude_layers: 0,
                coda_layers: 0,
                core_loop_min: 1,
                core_loop_max: 2,
            },
            ..ModelConfig::default()
        };
        let initial = ModelWeights::init(&config, 0xC0DA_2027);
        let inputs = [1u32, 7, 3, 11, 7, 2, 5, 1, 9, 3, 4, 8];
        let targets = [7u32, 3, 11, 7, 2, 4, 1, 9, 3, 4, 8, 2];
        let (lr, decay, clip, core_loops) = (2e-4, 0.03, 0.7, Some(1));

        let mut cpu_weights = initial.clone();
        let mut cpu_adam = AdamState::new(&config);
        let (cpu_loss, cpu_norm) =
            cpu_step(&mut cpu_weights, &mut cpu_adam, &config, &inputs, &targets, lr, decay, clip, core_loops);

        let device = CudaLlmDevice::new(0).expect("CUDA device and NVRTC must initialize");
        let mut cuda = CudaLlmTrainer::new(&device, config, &initial).unwrap();
        let report = cuda.train_batch_with_core_loops(&device, &inputs, &targets, lr, decay, clip, core_loops).unwrap();
        assert!((report.loss - cpu_loss).abs() <= 1e-3, "recurrent loss: CUDA={} CPU={}", report.loss, cpu_loss);
        assert!(
            (report.grad_norm - cpu_norm).abs() <= 2e-3,
            "recurrent grad norm: CUDA={} CPU={}",
            report.grad_norm,
            cpu_norm
        );

        let actual = cuda.download_weights(&device).unwrap().to_bytes();
        let expected = cpu_weights.to_bytes();
        let max_diff = max_f32_diff_from_bytes(&actual, &expected);
        assert!(max_diff <= 2e-3, "recurrent-core post-AdamW max weight difference {max_diff}");
    }

    /// Run with:
    /// cargo test --manifest-path crates/hmmly-ml-llm/Cargo.toml cuda_training_step_matches_llm_core -- --ignored
    /// This checks the complete backward/update path, not just individual kernels.
    #[test]
    #[ignore = "requires an NVIDIA CUDA device, driver, and NVRTC"]
    fn cuda_training_step_matches_llm_core() {
        let config = tiny_config();
        let initial = ModelWeights::init(&config, 0xC0DA_2026);
        let inputs = [1u32, 7, 3, 11, 7, 2];
        let targets = [7u32, 3, 11, 7, 2, 4];
        let (lr, decay, clip) = (2e-4, 0.03, 0.7);

        let mut cpu_weights = initial.clone();
        let mut cpu_adam = AdamState::new(&config);
        let (cpu_loss, cpu_norm) =
            cpu_step(&mut cpu_weights, &mut cpu_adam, &config, &inputs, &targets, lr, decay, clip, None);

        let device = CudaLlmDevice::new(0).expect("CUDA device and NVRTC must initialize");
        let mut cuda = CudaLlmTrainer::new(&device, config, &initial).unwrap();
        let report = cuda.train_batch(&device, &inputs, &targets, lr, decay, clip).unwrap();

        assert!((report.loss - cpu_loss).abs() <= 1e-3, "loss: CUDA={} CPU={}", report.loss, cpu_loss);
        assert!(
            (report.grad_norm - cpu_norm).abs() <= 2e-3,
            "gradient norm: CUDA={} CPU={}",
            report.grad_norm,
            cpu_norm
        );

        // A second update exercises the persistent Adam moments and
        // verifies that batch averaging/clipping stay aligned over time.
        let (cpu_loss_2, cpu_norm_2) =
            cpu_step(&mut cpu_weights, &mut cpu_adam, &config, &inputs, &targets, lr, decay, clip, None);
        let report_2 = cuda.train_batch(&device, &inputs, &targets, lr, decay, clip).unwrap();
        assert!((report_2.loss - cpu_loss_2).abs() <= 1e-3, "second loss: CUDA={} CPU={}", report_2.loss, cpu_loss_2);
        assert!(
            (report_2.grad_norm - cpu_norm_2).abs() <= 2e-3,
            "second gradient norm: CUDA={} CPU={}",
            report_2.grad_norm,
            cpu_norm_2
        );

        let cuda_weights = cuda.download_weights(&device).unwrap();
        let cpu_bytes = cpu_weights.to_bytes();
        let cuda_bytes = cuda_weights.to_bytes();
        assert_eq!(cuda_bytes.len(), cpu_bytes.len());
        let max_weight_diff = max_f32_diff_from_bytes(&cpu_bytes, &cuda_bytes);
        assert!(max_weight_diff <= 2e-3, "post-AdamW max weight difference {max_weight_diff}");

        // The serialized CUDA moments must be accepted by llm-core and
        // survive a download/restore cycle without losing the step count.
        let optimizer_bytes = cuda.optimizer_state_bytes(&device).unwrap();
        let restored = AdamState::from_bytes(&optimizer_bytes, &config).unwrap();
        assert_eq!(restored.parts().2, 2);
        let mut resumed = CudaLlmTrainer::new(&device, config, &cuda_weights).unwrap();
        resumed.restore_optimizer_state_bytes(&device, &optimizer_bytes).unwrap();
        assert_eq!(resumed.step(), 2);
        assert_eq!(resumed.optimizer_state_bytes(&device).unwrap(), optimizer_bytes);
    }
}

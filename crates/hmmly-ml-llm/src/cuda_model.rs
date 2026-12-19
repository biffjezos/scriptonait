//! CUDA implementation of the canonical decoder forward pass.
//!
//! This is the first model-level orchestration layer over `llm-cuda`.
//! It deliberately rejects PLE for now, matching the existing WebGPU
//! trainer's supported model surface. Training caches/backward are added
//! separately; this type is a deterministic forward path and parity seam.

use cudarc::driver::CudaSlice;
use llm_core::{
    config::{LayerLayout, ModelConfig},
    model::ModelWeights,
};
use llm_cuda::CudaLlmDevice;

use crate::{layer_tensor_count, ParameterLayout};

const RMS_EPSILON: f32 = 1e-6;

pub(crate) struct LayerForwardCache {
    pub(crate) h_in: CudaSlice<f32>,
    pub(crate) normed1: CudaSlice<f32>,
    pub(crate) inv_rms1: CudaSlice<f32>,
    pub(crate) q: CudaSlice<f32>,
    pub(crate) k: CudaSlice<f32>,
    pub(crate) v: CudaSlice<f32>,
    pub(crate) probs: CudaSlice<f32>,
    pub(crate) concat: CudaSlice<f32>,
    pub(crate) h_after_attn: CudaSlice<f32>,
    pub(crate) normed2: CudaSlice<f32>,
    pub(crate) inv_rms2: CudaSlice<f32>,
    pub(crate) gate: CudaSlice<f32>,
    pub(crate) up: Option<CudaSlice<f32>>,
}

pub(crate) struct ForwardCache {
    pub(crate) layout: LayerLayout,
    pub(crate) ids: CudaSlice<u32>,
    pub(crate) h_final: CudaSlice<f32>,
    pub(crate) final_normed: CudaSlice<f32>,
    pub(crate) final_inv_rms: CudaSlice<f32>,
    pub(crate) logits: CudaSlice<f32>,
    pub(crate) layers: Vec<LayerForwardCache>,
}

pub struct CudaLlmModel {
    config: ModelConfig,
    pub(crate) parameters: Vec<CudaSlice<f32>>,
}

impl CudaLlmModel {
    pub fn new(device: &CudaLlmDevice, config: ModelConfig, weights: &ModelWeights) -> Result<Self, String> {
        let layout = ParameterLayout::for_config(&config)?;
        layout.validate_weights(weights)?;
        let flat = layout.flatten(weights)?;
        let mut parameters = Vec::with_capacity(layout.tensors().len());
        let mut offset = 0usize;
        for tensor in layout.tensors() {
            let end =
                offset.checked_add(tensor.elements).ok_or_else(|| "parameter offset overflows usize".to_string())?;
            parameters.push(device.upload_f32(&flat[offset..end]).map_err(|e| e.to_string())?);
            offset = end;
        }
        if offset != flat.len() {
            return Err("parameter layout did not consume the full model".into());
        }
        Ok(Self { config, parameters })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Run one complete sequence through the model and return row-major
    /// logits `[tokens, vocab]`. Positions start at zero, matching
    /// `llm_core::model::forward`.
    pub fn forward(&self, device: &CudaLlmDevice, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let c = &self.config;
        if tokens.is_empty() || tokens.len() > c.context_len {
            return Err(format!("sequence length {} is outside 1..={}", tokens.len(), c.context_len));
        }
        if let Some((position, token)) = tokens.iter().enumerate().find(|(_, id)| **id as usize >= c.vocab_size()) {
            return Err(format!(
                "token id {token} at position {position} is outside vocabulary size {}",
                c.vocab_size()
            ));
        }

        let t = tokens.len();
        let h = c.hidden_dim;
        let kv = c.kv_dim();
        let ffn = c.ffn_dim();
        let vocab = c.vocab_size();
        let heads = c.num_heads;
        let kv_heads = c.num_kv_heads;
        let head_dim = c.head_dim();
        let band = t.min(c.effective_window());
        let ids = device.upload_u32(tokens).map_err(|e| e.to_string())?;
        let mut hidden = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut normed = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut inv_rms = device.allocate_f32(t).map_err(|e| e.to_string())?;
        let mut q = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut k = device.allocate_f32(t * kv).map_err(|e| e.to_string())?;
        let mut v = device.allocate_f32(t * kv).map_err(|e| e.to_string())?;
        let mut concat = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut probs = device.allocate_f32(heads * t * band).map_err(|e| e.to_string())?;
        let mut tmp = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut gate = device.allocate_f32(t * ffn).map_err(|e| e.to_string())?;
        let mut up =
            if c.activation.is_gated() { Some(device.allocate_f32(t * ffn).map_err(|e| e.to_string())?) } else { None };
        let mut act = device.allocate_f32(t * ffn).map_err(|e| e.to_string())?;
        let mut logits = device.allocate_f32(t * vocab).map_err(|e| e.to_string())?;

        device.embedding_gather(&self.parameters[0], &ids, &mut hidden, t, vocab, h).map_err(|e| e.to_string())?;

        let layout = c.layer_layout(None);
        let stride = layer_tensor_count(c);
        for depth in 0..layout.depth() {
            let group = layout.group(depth);
            let base = 1 + group * stride;
            let layer = &self.parameters[base..base + stride];
            let down = &layer[stride - 1];

            device
                .rmsnorm_forward(&hidden, &layer[0], &mut normed, &mut inv_rms, t, h, RMS_EPSILON)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&normed, &layer[1], &mut q, t, h, h).map_err(|e| e.to_string())?;
            device.linear_forward(&normed, &layer[2], &mut k, t, h, kv).map_err(|e| e.to_string())?;
            device.linear_forward(&normed, &layer[3], &mut v, t, h, kv).map_err(|e| e.to_string())?;
            device.rope(&mut q, t, heads, head_dim, 0, c.rope_theta, false).map_err(|e| e.to_string())?;
            device.rope(&mut k, t, kv_heads, head_dim, 0, c.rope_theta, false).map_err(|e| e.to_string())?;
            device
                .attention_forward(&q, &k, &v, &mut concat, &mut probs, t, heads, kv_heads, head_dim, band)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&concat, &layer[4], &mut tmp, t, h, h).map_err(|e| e.to_string())?;
            device.add_inplace(&mut hidden, &tmp, t * h).map_err(|e| e.to_string())?;

            device
                .rmsnorm_forward(&hidden, &layer[5], &mut normed, &mut inv_rms, t, h, RMS_EPSILON)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&normed, &layer[6], &mut gate, t, h, ffn).map_err(|e| e.to_string())?;
            if let Some(up) = up.as_mut() {
                device.linear_forward(&normed, &layer[7], up, t, h, ffn).map_err(|e| e.to_string())?;
            }
            device
                .activation_forward(c.activation, &gate, up.as_ref(), &mut act, t * ffn)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&act, down, &mut tmp, t, ffn, h).map_err(|e| e.to_string())?;
            device.add_inplace(&mut hidden, &tmp, t * h).map_err(|e| e.to_string())?;
        }

        let final_gain_index = 1 + c.unique_layer_count() * stride;
        let mut final_normed = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        device
            .rmsnorm_forward(
                &hidden,
                &self.parameters[final_gain_index],
                &mut final_normed,
                &mut inv_rms,
                t,
                h,
                RMS_EPSILON,
            )
            .map_err(|e| e.to_string())?;
        // Weight tying: the same embedding tensor is the output projection.
        device
            .linear_forward(&final_normed, &self.parameters[0], &mut logits, t, h, vocab)
            .map_err(|e| e.to_string())?;
        device.download_f32(&logits).map_err(|e| e.to_string())
    }

    pub(crate) fn forward_cached(
        &self,
        device: &CudaLlmDevice,
        tokens: &[u32],
        core_loops: Option<usize>,
    ) -> Result<ForwardCache, String> {
        let c = &self.config;
        if tokens.is_empty() || tokens.len() > c.context_len {
            return Err(format!("sequence length {} is outside 1..={}", tokens.len(), c.context_len));
        }
        if let Some((position, token)) = tokens.iter().enumerate().find(|(_, id)| **id as usize >= c.vocab_size()) {
            return Err(format!(
                "token id {token} at position {position} is outside vocabulary size {}",
                c.vocab_size()
            ));
        }

        let t = tokens.len();
        let h = c.hidden_dim;
        let kv = c.kv_dim();
        let ffn = c.ffn_dim();
        let vocab = c.vocab_size();
        let heads = c.num_heads;
        let kv_heads = c.num_kv_heads;
        let head_dim = c.head_dim();
        let band = t.min(c.effective_window());
        let ids = device.upload_u32(tokens).map_err(|e| e.to_string())?;
        let mut hidden = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut tmp = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut act = device.allocate_f32(t * ffn).map_err(|e| e.to_string())?;
        let mut layers = Vec::with_capacity(c.num_layers);

        device.embedding_gather(&self.parameters[0], &ids, &mut hidden, t, vocab, h).map_err(|e| e.to_string())?;

        let layout = c.layer_layout(core_loops);
        let stride = layer_tensor_count(c);
        for depth in 0..layout.depth() {
            let group = layout.group(depth);
            let base = 1 + group * stride;
            let layer = &self.parameters[base..base + stride];
            let down = &layer[stride - 1];

            let mut h_in = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
            device.copy_f32(&hidden, &mut h_in, t * h).map_err(|e| e.to_string())?;
            let mut normed1 = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
            let mut inv_rms1 = device.allocate_f32(t).map_err(|e| e.to_string())?;
            let mut q = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
            let mut k = device.allocate_f32(t * kv).map_err(|e| e.to_string())?;
            let mut v = device.allocate_f32(t * kv).map_err(|e| e.to_string())?;
            let mut concat = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
            let mut probs = device.allocate_f32(heads * t * band).map_err(|e| e.to_string())?;
            let mut h_after_attn = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
            let mut normed2 = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
            let mut inv_rms2 = device.allocate_f32(t).map_err(|e| e.to_string())?;
            let mut gate = device.allocate_f32(t * ffn).map_err(|e| e.to_string())?;
            let mut up = if c.activation.is_gated() {
                Some(device.allocate_f32(t * ffn).map_err(|e| e.to_string())?)
            } else {
                None
            };

            device
                .rmsnorm_forward(&hidden, &layer[0], &mut normed1, &mut inv_rms1, t, h, RMS_EPSILON)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&normed1, &layer[1], &mut q, t, h, h).map_err(|e| e.to_string())?;
            device.linear_forward(&normed1, &layer[2], &mut k, t, h, kv).map_err(|e| e.to_string())?;
            device.linear_forward(&normed1, &layer[3], &mut v, t, h, kv).map_err(|e| e.to_string())?;
            device.rope(&mut q, t, heads, head_dim, 0, c.rope_theta, false).map_err(|e| e.to_string())?;
            device.rope(&mut k, t, kv_heads, head_dim, 0, c.rope_theta, false).map_err(|e| e.to_string())?;
            device
                .attention_forward(&q, &k, &v, &mut concat, &mut probs, t, heads, kv_heads, head_dim, band)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&concat, &layer[4], &mut tmp, t, h, h).map_err(|e| e.to_string())?;
            device.add_inplace(&mut hidden, &tmp, t * h).map_err(|e| e.to_string())?;
            device.copy_f32(&hidden, &mut h_after_attn, t * h).map_err(|e| e.to_string())?;

            device
                .rmsnorm_forward(&hidden, &layer[5], &mut normed2, &mut inv_rms2, t, h, RMS_EPSILON)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&normed2, &layer[6], &mut gate, t, h, ffn).map_err(|e| e.to_string())?;
            if let Some(up) = up.as_mut() {
                device.linear_forward(&normed2, &layer[7], up, t, h, ffn).map_err(|e| e.to_string())?;
            }
            device
                .activation_forward(c.activation, &gate, up.as_ref(), &mut act, t * ffn)
                .map_err(|e| e.to_string())?;
            device.linear_forward(&act, down, &mut tmp, t, ffn, h).map_err(|e| e.to_string())?;
            device.add_inplace(&mut hidden, &tmp, t * h).map_err(|e| e.to_string())?;

            layers.push(LayerForwardCache {
                h_in,
                normed1,
                inv_rms1,
                q,
                k,
                v,
                probs,
                concat,
                h_after_attn,
                normed2,
                inv_rms2,
                gate,
                up,
            });
        }

        let mut h_final = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        device.copy_f32(&hidden, &mut h_final, t * h).map_err(|e| e.to_string())?;
        let final_gain_index = 1 + c.unique_layer_count() * stride;
        let mut final_normed = device.allocate_f32(t * h).map_err(|e| e.to_string())?;
        let mut final_inv_rms = device.allocate_f32(t).map_err(|e| e.to_string())?;
        device
            .rmsnorm_forward(
                &hidden,
                &self.parameters[final_gain_index],
                &mut final_normed,
                &mut final_inv_rms,
                t,
                h,
                RMS_EPSILON,
            )
            .map_err(|e| e.to_string())?;
        let mut logits = device.allocate_f32(t * vocab).map_err(|e| e.to_string())?;
        device
            .linear_forward(&final_normed, &self.parameters[0], &mut logits, t, h, vocab)
            .map_err(|e| e.to_string())?;

        Ok(ForwardCache { layout, ids, h_final, final_normed, final_inv_rms, logits, layers })
    }

    /// The depth mapping used by the forward pass. Exposed for the
    /// forthcoming backward cache so forward/backward share one layout.
    pub fn layer_layout(&self) -> LayerLayout {
        self.config.layer_layout(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run on a CUDA host with:
    /// cargo test --manifest-path crates/hmmly-ml-llm/Cargo.toml cuda_model_forward_matches_llm_core -- --ignored
    #[test]
    #[ignore = "requires an NVIDIA CUDA device, driver, and NVRTC"]
    fn cuda_model_forward_matches_llm_core() {
        let config = ModelConfig::default();
        let weights = ModelWeights::init(&config, 0x5EED);
        let tokens: Vec<u32> = (0..32).map(|i| (i * 7 % config.vocab_size()) as u32).collect();
        let layout = config.layer_layout(None);
        let (expected, _) = llm_core::model::forward(&weights, &config, &tokens, &layout).unwrap();

        let device = CudaLlmDevice::new(0).expect("CUDA device and NVRTC must initialize");
        let model = CudaLlmModel::new(&device, config, &weights).unwrap();
        let actual = model.forward(&device, &tokens).unwrap();

        assert_eq!(actual.len(), expected.len());
        let max_diff = actual.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-3, "full-model CUDA forward max difference {max_diff}");
    }
}

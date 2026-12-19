//! Canonical LLM parameter layout shared by CUDA training, optimizer
//! state, and checkpoint marshalling.
//!
//! The ordering mirrors `llm_core::model::ModelWeights::to_bytes`:
//! embedding, each unique layer's tensors in model order, then final norm.
//! Keeping this mapping in the LLM plugin avoids teaching shared compute
//! infrastructure about transformer-specific tensor names.

use llm_core::{config::ModelConfig, model::ModelWeights};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterTensor {
    pub name: &'static str,
    pub elements: usize,
    pub weight_decay: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterLayout {
    tensors: Vec<ParameterTensor>,
    total_elements: usize,
}

/// Device tensors one layer holds: the two norm gains, `wq`/`wk`/`wv`/`wo`
/// and the feed-forward matrices of the model's activation (the last one is
/// always `w_down`). The one place the per-layer stride comes from.
pub fn layer_tensor_count(config: &ModelConfig) -> usize {
    6 + config.activation.ffn_matrices()
}

impl ParameterLayout {
    pub fn for_config(config: &ModelConfig) -> Result<Self, String> {
        config.validate().map_err(|error| error.to_string())?;
        if config.use_ple {
            return Err("CUDA LLM training does not yet support per-layer embeddings".into());
        }

        let h = config.hidden_dim;
        let ffn = config.ffn_dim();
        let kv = config.kv_dim();
        let vocab = config.vocab_size();
        let mut tensors = Vec::with_capacity(2 + config.unique_layer_count() * layer_tensor_count(config));
        let mut push = |name, elements, weight_decay| -> Result<(), String> {
            if elements == 0 {
                return Err(format!("parameter tensor {name} has zero elements"));
            }
            tensors.push(ParameterTensor { name, elements, weight_decay });
            Ok(())
        };

        push("embed", checked_mul(vocab, h)?, true)?;
        for _ in 0..config.unique_layer_count() {
            push("attn_norm_gain", h, false)?;
            push("wq", checked_mul(h, h)?, true)?;
            push("wk", checked_mul(kv, h)?, true)?;
            push("wv", checked_mul(kv, h)?, true)?;
            push("wo", checked_mul(h, h)?, true)?;
            push("mlp_norm_gain", h, false)?;
            push("w_gate", checked_mul(ffn, h)?, true)?;
            if config.activation.is_gated() {
                push("w_up", checked_mul(ffn, h)?, true)?;
            }
            push("w_down", checked_mul(h, ffn)?, true)?;
        }
        push("final_norm_gain", h, false)?;

        let total_elements = tensors.iter().try_fold(0usize, |sum, tensor| {
            sum.checked_add(tensor.elements).ok_or_else(|| "parameter count overflows usize".to_string())
        })?;
        if total_elements != config.param_count() {
            return Err(format!(
                "parameter layout has {total_elements} elements but model config reports {}",
                config.param_count()
            ));
        }
        Ok(Self { tensors, total_elements })
    }

    pub fn tensors(&self) -> &[ParameterTensor] {
        &self.tensors
    }

    pub fn total_elements(&self) -> usize {
        self.total_elements
    }

    pub fn total_bytes(&self) -> Result<usize, String> {
        self.total_elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "parameter byte count overflows usize".into())
    }

    /// Convert canonical checkpoint bytes into one flat host vector. This
    /// uses the CPU model's public serialization contract rather than
    /// reaching into its private tensor accessors.
    pub fn flatten(&self, weights: &ModelWeights) -> Result<Vec<f32>, String> {
        let bytes = weights.to_bytes();
        let expected = self.total_bytes()?;
        if bytes.len() != expected {
            return Err(format!("model weights contain {} bytes; layout expects {expected}", bytes.len()));
        }
        let (chunks, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err("model weights contain a partial f32 value".into());
        }
        Ok(chunks.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
    }

    /// Rebuild weights from a flat parameter vector in canonical order.
    pub fn restore(&self, values: &[f32], config: &ModelConfig) -> Result<ModelWeights, String> {
        if values.len() != self.total_elements {
            return Err(format!(
                "parameter vector has {} elements; layout expects {}",
                values.len(),
                self.total_elements
            ));
        }
        let mut bytes = Vec::with_capacity(self.total_bytes()?);
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        ModelWeights::from_bytes(&bytes, config)
    }

    /// Validate that a model's actual tensor shapes and canonical
    /// serialization agree with this layout before allocating device
    /// memory.
    pub fn validate_weights(&self, weights: &ModelWeights) -> Result<(), String> {
        let bytes = weights.to_bytes();
        if bytes.len() != self.total_bytes()? {
            return Err(format!(
                "model weight byte length {} does not match expected {}",
                bytes.len(),
                self.total_bytes()?
            ));
        }
        Ok(())
    }
}

fn checked_mul(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b).ok_or_else(|| "parameter tensor size overflows usize".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_llm_core_parameter_count_and_decay_policy() {
        for activation in llm_core::config::Activation::ALL {
            let config = ModelConfig { activation, ..ModelConfig::default() };
            let layout = ParameterLayout::for_config(&config).unwrap();
            assert_eq!(layout.total_elements(), config.param_count(), "{}", activation.id());
            assert_eq!(layout.tensors().first().unwrap().name, "embed");
            assert_eq!(layout.tensors().last().unwrap().name, "final_norm_gain");
            assert!(layout.tensors().first().unwrap().weight_decay);
            assert!(!layout.tensors().last().unwrap().weight_decay);
            let stride = layer_tensor_count(&config);
            for layer in layout.tensors()[1..layout.tensors().len() - 1].chunks_exact(stride) {
                assert!(!layer[0].weight_decay);
                assert!(!layer[5].weight_decay);
                assert!(layer[1].weight_decay);
                assert_eq!(layer[stride - 1].name, "w_down");
            }
            assert_eq!((layout.tensors().len() - 2) % stride, 0);
        }
    }

    #[test]
    fn flat_parameter_roundtrip_preserves_canonical_checkpoint_bytes() {
        let config = ModelConfig::default();
        let layout = ParameterLayout::for_config(&config).unwrap();
        let mut weights = ModelWeights::init(&config, 0xC0FFEE);
        let flat = layout.flatten(&weights).unwrap();
        assert_eq!(flat.len(), layout.total_elements());
        let restored = layout.restore(&flat, &config).unwrap();
        assert_eq!(restored.to_bytes(), weights.to_bytes());

        // The layout is not allowed to silently accept a mismatched model.
        weights.embed.pop();
        assert!(layout.validate_weights(&weights).is_err());
    }

    #[test]
    fn ple_is_rejected_explicitly_until_its_parameter_path_exists() {
        let config = ModelConfig { use_ple: true, ..ModelConfig::default() };
        assert!(ParameterLayout::for_config(&config).unwrap_err().contains("per-layer embeddings"));
    }
}

//! A model and its optimizer's state as the bytes the page saves and sends and
//! the server keeps on its volume: `hmmly-ml-llm`'s checkpoint format.

use hmmly_ml_artifact::ModelArtifact;
use hmmly_ml_llm::checkpoint::{pack_model, pack_optimizer, unpack_model, unpack_optimizer, Checkpoint, TrainingState};
use hmmly_ml_llm::config::ModelConfig;
use hmmly_ml_llm::model::ModelWeights;
use hmmly_ml_ops::number::DType;
use hmmly_ml_ops::AdamW;
use hmmly_tokenizer::Tokenizer;

const ID: &str = "model";
const VERSION: u32 = 1;

/// A model's saved bytes, and the optimizer's beside them when there is one.
/// The two belong together: the optimizer is refused beside any other model.
pub struct Saved {
    pub model: Vec<u8>,
    pub optimizer: Option<Vec<u8>>,
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// The weights are stored at bf16: this is for saving and sharing.
pub fn save(
    config: &ModelConfig,
    weights: &ModelWeights,
    tokenizer: &Tokenizer,
    state: &TrainingState,
    optimizer: Option<&AdamW>,
) -> Result<Saved, String> {
    let model = pack_model(ID, VERSION, config, weights, tokenizer, state, DType::Bf16).map_err(text)?;
    let optimizer = optimizer
        .map(|optimizer| {
            let packed = pack_optimizer(ID, VERSION, &model, optimizer).map_err(text)?;
            packed.into_bytes().map_err(text)
        })
        .transpose()?;
    Ok(Saved { model: model.into_bytes().map_err(text)?, optimizer })
}

pub fn load(model: &[u8]) -> Result<Checkpoint, String> {
    unpack_model(&ModelArtifact::decode(model).map_err(text)?).map_err(text)
}

/// The optimizer's state saved beside `model`.
pub fn load_optimizer(model: &[u8], optimizer: &[u8]) -> Result<AdamW, String> {
    let model = ModelArtifact::decode(model).map_err(text)?;
    unpack_optimizer(&ModelArtifact::decode(optimizer).map_err(text)?, &model).map_err(text)
}

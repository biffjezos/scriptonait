use hmmly_corpus::Corpus;
use hmmly_ml_llm::config::ModelConfig;
use hmmly_pseudorandom::PseudoRandom;

use crate::{limits, respond};

/// Saved progress is a position in a shuffle rebuilt from the source's id, so
/// the same id and seed must keep giving the same windows.
#[test]
fn a_source_id_keeps_its_window_order() {
    let mut corpus = Corpus::new();
    corpus.upsert("alpha", &"abcdefghijklmnopqrstuvwxyz0123456789 ".repeat(20), false).unwrap();
    corpus.set_boundary_sample_rate(0.0);
    let mut rng = PseudoRandom::seed_from_u64(1);
    let mut draw = |corpus: &mut Corpus| corpus.sample_batch(1, 32, &mut rng).unwrap().inputs[0];
    let firsts: Vec<u32> = (0..40).map(|_| draw(&mut corpus)).collect();
    assert_eq!(
        firsts,
        [
            48, 55, 57, 107, 98, 108, 53, 112, 105, 257, 100, 118, 110, 113, 115, 52, 122, 120, 103, 117, 50, 120, 50,
            110, 118, 117, 107, 257, 115, 55, 105, 53, 48, 122, 113, 108, 98, 52, 100, 103
        ]
    );
    assert_eq!(corpus.window_progress("alpha"), Some((1, 19)));
}

#[test]
fn a_shape_past_the_tab_is_refused() {
    let small = ModelConfig::default();
    assert!(limits::validate_for_browser(&small).is_ok());
    assert!(limits::check_generates_in_browser(&small).is_ok());
    let huge = ModelConfig { num_layers: 64, hidden_dim: 4096, context_len: 8192, local_window: 8192, ..small };
    assert!(limits::check_fits_browser(&huge).is_err());
    assert!(limits::check_generates_in_browser(&huge).is_err());
}

#[test]
fn the_extra_context_joins_the_subject() {
    let subject = respond::request("a story", "").subject;
    assert_eq!(respond::request("a story", "  ").subject, subject);
    assert!(respond::request("a story", " a cave ").subject.ends_with("a cave"));
}

#[test]
fn a_saved_optimizer_reads_back_beside_its_model_only() {
    use hmmly_ml_llm::checkpoint::TrainingState;
    use hmmly_ml_llm::model::ModelWeights;
    let config = ModelConfig { num_layers: 1, hidden_dim: 8, num_heads: 2, num_kv_heads: 2, ..Default::default() };
    let weights = ModelWeights::init(&config, 1).unwrap();
    let tokenizer = hmmly_tokenizer::Tokenizer::byte_level();
    let optimizer = hmmly_ml_ops::AdamW::new(weights.param_count()).unwrap();
    let state = TrainingState { step: 3, ..Default::default() };
    let saved = crate::files::save(&config, &weights, &tokenizer, &state, Some(&optimizer)).unwrap();
    let optimizer_bytes = saved.optimizer.unwrap();
    assert_eq!(crate::files::load(&saved.model).unwrap().state, state);
    assert!(crate::files::load_optimizer(&saved.model, &optimizer_bytes).is_ok());
    let other =
        crate::files::save(&config, &ModelWeights::init(&config, 2).unwrap(), &tokenizer, &state, None).unwrap();
    assert!(crate::files::load_optimizer(&other.model, &optimizer_bytes).is_err());
}

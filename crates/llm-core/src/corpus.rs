//! The training corpus is hmmly-media's.

pub use hmmly_corpus::{
    suggested_vocab_size, words, Batch, BatchDraw, Corpus, ProgressError, SourceBalance, SourceStats, VocabularyCache,
};

#[cfg(test)]
mod tests {
    use super::Corpus;
    use crate::rng::Rng;

    /// Saved progress is a position in a shuffle rebuilt from the source's id,
    /// so the same id and seed must keep giving the same windows. The values are
    /// what this crate drew before the corpus moved to the library.
    #[test]
    fn a_source_id_keeps_its_window_order() {
        let mut corpus = Corpus::new();
        corpus.upsert("alpha", &"abcdefghijklmnopqrstuvwxyz0123456789 ".repeat(20), false).unwrap();
        corpus.set_boundary_sample_rate(0.0);
        let mut rng = Rng::seed_from_u64(1);
        let mut draw = |corpus: &mut Corpus| corpus.sample_batch(1, 32, &mut rng).unwrap().inputs[0];
        let firsts: Vec<u32> = (0..40).map(|_| draw(&mut corpus)).collect();
        assert_eq!(
            firsts,
            [
                48, 55, 57, 107, 98, 108, 53, 112, 105, 257, 100, 118, 110, 113, 115, 52, 122, 120, 103, 117, 50, 120,
                50, 110, 118, 117, 107, 257, 115, 55, 105, 53, 48, 122, 113, 108, 98, 52, 100, 103
            ]
        );
        assert_eq!(corpus.window_progress("alpha"), Some((1, 19)));
    }
}

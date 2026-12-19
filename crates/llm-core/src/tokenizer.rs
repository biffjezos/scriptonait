//! The tokenizers are owned by hmmly-ml (`hmmly-ml-llm-tokenizer`): byte-level
//! BPE and unigram behind one [`Tokenizer`]. This module re-exports them
//! under the path the rest of the workspace uses, so there is one definition.
//!
//! Plain encoding cannot fail (only dropout has preconditions), so [`encode`]
//! returns the ids directly. Decoding fails on an id the vocabulary lacks, and
//! training on a vocabulary above the maximum; callers turn those errors into
//! text with [`crate::ops::OrText`].

pub use hmmly_ml_llm_tokenizer::*;

use crate::ops::OrText;

/// `text` as token ids, plain (no dropout).
pub fn encode(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
    tokenizer.encode(text, &mut Encoding::Plain).expect("plain encoding has no preconditions to fail")
}

/// Ids as text; bytes cut inside a character render lossily.
pub fn decode(tokenizer: &Tokenizer, ids: &[u32]) -> Result<String, String> {
    tokenizer.decode(ids).or_text()
}

/// A vocabulary of `kind` learned from `texts`, for tests.
#[cfg(test)]
pub fn learned(kind: TokenizerKind, texts: &[&str], vocab_size: usize) -> Tokenizer {
    Tokenizer::train(texts, TrainOptions { kind, vocab_size }, &mut |_| {}).expect("a test vocabulary is within bounds")
}

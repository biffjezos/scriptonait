//! The two calls on [`Tokenizer`] the workspace shares. The tokenizers
//! themselves are `hmmly-tokenizer`'s.
//!
//! Plain encoding cannot fail (only dropout has preconditions), so [`encode`]
//! returns the ids directly. Decoding fails on an id the vocabulary lacks;
//! callers turn that error into text with [`crate::ops::OrText`].

use hmmly_tokenizer::{Encoding, Tokenizer};
#[cfg(test)]
use hmmly_tokenizer::{TokenizerKind, TrainOptions};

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

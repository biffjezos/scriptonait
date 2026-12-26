//! Answering an instruction: the request, how it is sampled and when it ends.
//! The writing itself is `hmmly-ml-llm`'s [`Generation`], the instruction
//! format `hmmly-instruct`'s.

use std::sync::Arc;

use hmmly_instruct::Request;
use hmmly_ml_llm::generate::{Decoder, Generation, Limits, Sampling, StopReason};
use hmmly_ml_ops::SampleFilter;
use hmmly_tokenizer::Tokenizer;

/// How the page or a request asks for tokens to be picked.
#[derive(Debug, Clone)]
pub struct Pick {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Pick {
    /// `allowed` flags the tokens the training text holds: nothing else is
    /// written, so a model early in training does not fill its samples with
    /// bytes the text never had.
    pub fn sampling(&self, allowed: Arc<[bool]>) -> Sampling {
        Sampling {
            filter: SampleFilter {
                temperature: self.temperature,
                top_k: self.top_k,
                min_p: self.min_p,
                top_p: self.top_p,
            },
            repetition_penalty: self.repetition_penalty,
            seed: self.seed,
            allowed: Some(allowed),
            ..Sampling::default()
        }
    }
}

/// The request for `prompt`, with `extra_context` added to its subject.
pub fn request(prompt: &str, extra_context: &str) -> Request {
    let mut request = Request::plain(prompt);
    let context = extra_context.trim();
    if !context.is_empty() {
        request.subject =
            if request.subject.is_empty() { context.to_string() } else { format!("{}; {context}", request.subject) };
    }
    request
}

/// The tokens a model reads before it answers `request`.
pub fn prompt_tokens(request: &Request, tokenizer: &Tokenizer) -> Vec<u32> {
    request.to_prompt_tokens(tokenizer).expect("plain encoding has no preconditions to fail")
}

/// The answer to `request`, written with `decoder`, which has read
/// [`prompt_tokens`]. `max_tokens` overrides the length the request implies.
pub fn answer<'a, D: Decoder>(
    decoder: D,
    tokenizer: &'a Tokenizer,
    request: &Request,
    sampling: Sampling,
    max_tokens: Option<usize>,
) -> Result<Generation<'a, D>, String> {
    let limits = Limits { max_tokens, target_words: request.target_words };
    Generation::new(decoder, tokenizer, sampling, limits).map_err(|error| error.to_string())
}

/// The name the page knows a stop by.
pub fn stop_reason_label(reason: StopReason) -> &'static str {
    match reason {
        StopReason::EndOfText => "end-of-text",
        StopReason::Budget | StopReason::Length => "length",
        StopReason::Caller => "stopped",
    }
}

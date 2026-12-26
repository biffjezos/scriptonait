//! Answering an instruction. The instruction format, its tokens and the
//! training examples in it are `hmmly-instruct`'s; here is the generation
//! that follows one and decides when to stop.

mod length_guard;

pub use hmmly_instruct::{request_for_text, synthesize_examples, Form, Request};
pub use length_guard::{generate_response, LengthGuard, Response, ResponseSession};

use hmmly_tokenizer::Tokenizer;

/// Token ids for `request`'s instruction, ending with `STORY`.
pub fn prompt_tokens(request: &Request, tokenizer: &Tokenizer) -> Vec<u32> {
    request.to_prompt_tokens(tokenizer).expect("plain encoding has no preconditions to fail")
}

//! Turning a prompt into an instruction the model was trained to answer.
//!
//! A plain language model continues text. Given "Write a 700 word novel
//! about two people in space related to Plato's allegory of the cave" it
//! will happily continue *that sentence* — more instructions, a synopsis,
//! anything but the story — because a sentence like that, in the books it
//! read, is followed by more prose about writing, not by the thing being
//! asked for.
//!
//! So the model is trained on a fixed instruction format instead:
//!
//! ```text
//!   BOS TASK form=novel; words=700; about: two people in space;
//!            echoing: Plato's allegory of the cave STORY <the text> EOS
//! ```
//!
//! `TASK` and `STORY` are single tokens (see `hmmly-tokenizer`), so the
//! boundary between "what was asked" and "the answer" is unambiguous and
//! costs two tokens rather than a paragraph of prompt scaffolding.
//! Training examples in this format are synthesized from the corpus by
//! [`synthesize_examples`]: each chunk of a real script or novel is
//! paired with the instruction that *would have* asked for it. The model
//! never sees a hand-written instruction during training, and doesn't
//! need to — what it has to learn is that the text after `STORY` is
//! shaped by the fields before it.
//!
//! A prompt is taken as written: the whole text is the subject, the form
//! is left to the model, and the length comes from the Length setting.

mod length_guard;
mod synthesize;

pub use length_guard::{generate_response, LengthGuard, Response, ResponseSession};
pub use synthesize::{request_for_text, synthesize_examples};

use crate::tokenizer;
use hmmly_tokenizer::Tokenizer;

/// The kind of thing being asked for. This is what the model conditions
/// its formatting on: prose paragraphs versus scene headings and
/// character cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Novel,
    Screenplay,
    Allegory,
    /// Nothing in the prompt said. Training examples get a concrete form
    /// (it's derived from the text), so this only appears at generation
    /// time and means "the model picks".
    Unspecified,
}

impl Form {
    /// The token written into the instruction. Stable: changing these
    /// strings changes what every checkpoint was trained against.
    pub fn as_str(self) -> &'static str {
        match self {
            Form::Novel => "novel",
            Form::Screenplay => "screenplay",
            Form::Allegory => "allegory",
            Form::Unspecified => "any",
        }
    }
}

/// A generation request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub form: Form,
    /// Target length in words, if one is set.
    pub target_words: Option<usize>,
    /// What it should be about.
    pub subject: String,
    /// A work or idea it should draw on ("Plato's allegory of the
    /// cave"), kept separate from the subject because they play
    /// different roles: the subject is what happens, this is what it
    /// rhymes with.
    pub reference: Option<String>,
}

impl Request {
    /// A prompt taken as written: it is the subject, nothing else is set.
    pub fn plain(subject: &str) -> Request {
        Request { form: Form::Unspecified, target_words: None, subject: subject.trim().to_string(), reference: None }
    }

    /// The canonical instruction line — exactly what goes between the
    /// `TASK` and `STORY` tokens, in training and at generation time
    /// alike. Any divergence between the two is a silent quality bug, so
    /// there is one function and both paths call it.
    pub fn instruction(&self) -> String {
        let mut out = format!("form={}", self.form.as_str());
        if let Some(words) = self.target_words {
            // Bucketed, not exact. The model cannot count, and training
            // it against exact word counts teaches it a number it can't
            // honour; buckets are a length *register* it can learn -
            // "this is a short one" - while the actual stopping is done
            // by the caller, which can count.
            out.push_str(&format!("; words={}", bucket_words(words)));
        }
        if !self.subject.is_empty() {
            out.push_str(&format!("; about: {}", self.subject));
        }
        if let Some(reference) = &self.reference {
            out.push_str(&format!("; echoing: {reference}"));
        }
        out
    }

    /// Token ids for the instruction, ending with `STORY` — feed this to
    /// the generator and it produces the answer.
    pub fn to_prompt_tokens(&self, tokenizer: &Tokenizer) -> Vec<u32> {
        let mut tokens = vec![hmmly_tokenizer::BOS, hmmly_tokenizer::TASK];
        tokens.extend(tokenizer::encode(tokenizer, &self.instruction()));
        tokens.push(hmmly_tokenizer::STORY);
        tokens
    }

    /// One complete training example: the instruction, the text that
    /// answers it, and the document boundary.
    pub fn to_training_tokens(&self, tokenizer: &Tokenizer, answer: &str) -> Vec<u32> {
        let mut tokens = self.to_prompt_tokens(tokenizer);
        tokens.extend(tokenizer::encode(tokenizer, answer));
        tokens.push(hmmly_tokenizer::EOS);
        tokens
    }
}

/// Length buckets the model is trained on. See `Request::instruction`.
fn bucket_words(words: usize) -> &'static str {
    match words {
        0..=150 => "very-short",
        151..=400 => "short",
        401..=900 => "medium",
        901..=2000 => "long",
        _ => "very-long",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Request {
        Request {
            form: Form::Novel,
            target_words: Some(700),
            subject: "two people in space".into(),
            reference: Some("Plato's allegory of the cave".into()),
        }
    }

    #[test]
    fn renders_a_stable_instruction_line() {
        assert_eq!(
            full().instruction(),
            "form=novel; words=medium; about: two people in space; echoing: Plato's allegory of the cave"
        );
    }

    #[test]
    fn word_counts_are_bucketed_not_verbatim() {
        // The model can't count, so it's trained on a register rather
        // than a number it would have to honour exactly.
        let short = Request { target_words: Some(100), ..full() }.instruction();
        let long = Request { target_words: Some(1500), ..full() }.instruction();
        assert!(short.contains("words=very-short"), "{short}");
        assert!(long.contains("words=long"), "{long}");
    }

    #[test]
    fn a_plain_prompt_is_the_whole_subject() {
        let request = Request::plain("  two astronauts and a locked door ");
        assert_eq!(request.form, Form::Unspecified);
        assert_eq!(request.target_words, None);
        assert_eq!(request.subject, "two astronauts and a locked door");
        assert_eq!(request.reference, None);
    }

    #[test]
    fn prompt_tokens_are_bracketed_by_the_special_tokens() {
        let t = Tokenizer::byte_level();
        let request = full();
        let tokens = request.to_prompt_tokens(&t);
        assert_eq!(tokens[0], hmmly_tokenizer::BOS);
        assert_eq!(tokens[1], hmmly_tokenizer::TASK);
        assert_eq!(*tokens.last().unwrap(), hmmly_tokenizer::STORY);
        // The instruction survives a round trip, since it's what the
        // model has to read.
        let body = tokenizer::decode(&t, &tokens[2..tokens.len() - 1]).unwrap();
        assert_eq!(body, request.instruction());
    }

    #[test]
    fn training_tokens_end_the_document() {
        let t = Tokenizer::byte_level();
        let tokens = Request::plain("a story about rain").to_training_tokens(&t, "It rained.");
        assert_eq!(*tokens.last().unwrap(), hmmly_tokenizer::EOS);
        assert!(tokenizer::decode(&t, &tokens).unwrap().ends_with("It rained."));
    }
}

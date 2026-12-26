//! Generating text from a session's model on the server's CPU, as a job. It
//! reads a checkpoint of the session's weights and decodes in its own thread,
//! so it never holds the GPU thread: a run keeps training while it generates.

use std::time::Instant;

use hmmly_ml_llm::generate::{CpuDecoder, StopReason};
use llm_core::files;
use llm_core::respond::{self, Pick};

use crate::gpu_actor::GenerationModel;
use crate::jobs::Job;
use crate::protocol::{GenerateRequest, MAX_GENERATION_TOKENS};

/// Generates `request` from `model`, reporting words and text to `job` as they
/// arrive and ending early when the job is asked to stop. The answer has the
/// same fields the page's own generation returns.
pub fn run(model: GenerationModel, request: GenerateRequest, job: &Job) -> Result<serde_json::Value, String> {
    if !model.has_text {
        return Ok(answer("", 0, 0, "no-data", 0.0));
    }
    let checkpoint = files::load(&model.checkpoint)?;
    let ask = respond::request(&request.prompt, &request.extra_context);
    let pick = Pick {
        temperature: request.temperature,
        top_k: request.top_k,
        top_p: request.top_p,
        min_p: request.min_p,
        repetition_penalty: request.repetition_penalty,
        seed: request.seed,
    };
    let max_tokens = (request.max_tokens > 0).then_some(request.max_tokens);
    let core_loops = (request.core_loops > 0).then_some(request.core_loops);
    let started = Instant::now();
    let prompt = respond::prompt_tokens(&ask, &checkpoint.tokenizer);
    let decoder = CpuDecoder::new(&checkpoint.weights, &checkpoint.config, &prompt, core_loops)
        .map_err(|error| error.to_string())?;
    let sampling = pick.sampling(model.seen_tokens.into());
    let mut writing = respond::answer(decoder, &checkpoint.tokenizer, &ask, sampling, max_tokens)?;
    // The job's two numbers are the words and the tokens so far.
    job.report("generating", 0, 0);
    let reason = loop {
        let (piece, reason) = writing.step().map_err(|error| error.to_string())?;
        job.append_text(&piece);
        job.report("generating", writing.words(), writing.tokens().len());
        if let Some(reason) = reason {
            break reason;
        }
        if job.stop_requested() || writing.tokens().len() >= MAX_GENERATION_TOKENS {
            job.append_text(&writing.cancel());
            break StopReason::Caller;
        }
    };
    Ok(answer(
        writing.text(),
        writing.text().split_whitespace().count(),
        writing.tokens().len(),
        respond::stop_reason_label(reason),
        started.elapsed().as_secs_f64(),
    ))
}

fn answer(text: &str, words: usize, tokens: usize, stop_reason: &str, elapsed_seconds: f64) -> serde_json::Value {
    serde_json::json!({
        "text": text,
        "word_count": words,
        "tokens_generated": tokens,
        "stop_reason": stop_reason,
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": if elapsed_seconds > 0.0 { tokens as f64 / elapsed_seconds } else { 0.0 },
    })
}

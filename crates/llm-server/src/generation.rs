//! Generating text from a session's model on the server's CPU, as a job. It
//! reads a checkpoint of the session's weights and decodes in its own thread,
//! so it never holds the GPU thread: a run keeps training while it generates.

use std::time::Instant;

use llm_core::checkpoint::Checkpoint;
use llm_core::generate::SamplingConfig;
use llm_core::generate::StopReason;
use llm_core::instruct;

use crate::gpu_actor::GenerationModel;
use crate::jobs::Job;
use crate::protocol::{GenerateRequest, MAX_GENERATION_TOKENS};

fn stop_reason_label(reason: StopReason) -> &'static str {
    match reason {
        StopReason::EndOfText => "end-of-text",
        StopReason::Budget => "length",
        StopReason::Caller => "stopped",
    }
}

/// Generates `request` from `model`, reporting words and text to `job` as they
/// arrive and ending early when the job is asked to stop. The answer has the
/// same fields the page's own generation returns.
pub fn run(model: GenerationModel, request: GenerateRequest, job: &Job) -> Result<serde_json::Value, String> {
    if !model.has_text {
        return Ok(answer("", 0, 0, "no-data", 0.0));
    }
    let checkpoint = Checkpoint::from_bytes(&model.checkpoint)?;
    let mut ask = instruct::Request::plain(&request.prompt);
    let context = request.extra_context.trim();
    if !context.is_empty() {
        ask.subject =
            if ask.subject.is_empty() { context.to_string() } else { format!("{}; {}", ask.subject, context) };
    }
    let sampling = SamplingConfig {
        temperature: request.temperature,
        top_k: request.top_k,
        top_p: request.top_p,
        min_p: request.min_p,
        repetition_penalty: request.repetition_penalty,
        seed: request.seed,
        allowed: Some(model.seen_tokens.into()),
        ..SamplingConfig::default()
    };
    let max_tokens = (request.max_tokens > 0).then_some(request.max_tokens);
    let core_loops = (request.core_loops > 0).then_some(request.core_loops);
    let started = Instant::now();
    let mut session = instruct::ResponseSession::new(
        &checkpoint.weights,
        &checkpoint.config,
        &checkpoint.tokenizer,
        &ask,
        sampling,
        max_tokens,
        core_loops,
    )?;
    // The job's two numbers are the words and the tokens so far.
    let mut tokens = 0;
    job.report("generating", 0, 0);
    loop {
        let (piece, reason) = session.step()?;
        tokens += 1;
        job.append_text(&piece);
        job.report("generating", session.words(), tokens);
        if reason.is_some() {
            break;
        }
        if job.stop_requested() || tokens >= MAX_GENERATION_TOKENS {
            job.append_text(&session.cancel());
            break;
        }
    }
    let response = session.finish()?;
    Ok(answer(
        &response.text,
        response.word_count,
        response.tokens_generated,
        stop_reason_label(response.stop_reason),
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

//! Generating an answer to a prompt, on the CPU or the GPU.
//!
//! CPU generation never checks `busy` and never awaits the GPU: it has
//! to keep working while training holds the device, using whatever
//! weights are already resident. GPU generation goes through the same
//! `acquire`/`release` guard every other GPU-touching operation does.

use wasm_bindgen::prelude::*;

use hmmly_instruct::Request;
use hmmly_ml_llm::generate::{Advance, CpuDecoder, Decoder, Generation, Pick as Next, Sampling, StopReason};
use hmmly_ml_llm_wgpu::WgpuDecoder;
use llm_core::respond::{self, Pick};

use crate::dto::GenerationResult;
use crate::WasmLLM;

/// Give the host's event loop one turn before continuing.
///
/// Scheduled via `setTimeout(0)` rather than a microtask (a bare
/// resolved `Promise`): a microtask queue drains completely before the
/// event loop is allowed to process anything else, including the
/// callback a GPU buffer-mapping readback resolves through, so a
/// microtask-only yield would not actually let a concurrently in-flight
/// training step's readback make progress. `setTimeout` is a macrotask,
/// scheduled the same way, so it does.
async fn yield_to_event_loop() {
    let promise = js_sys::Promise::new(&mut |resolve, _reject| {
        let global: JsValue = js_sys::global().into();
        let set_timeout = js_sys::Reflect::get(&global, &JsValue::from_str("setTimeout"))
            .ok()
            .and_then(|f| f.dyn_into::<js_sys::Function>().ok());
        match set_timeout {
            Some(set_timeout) => {
                // Errors here would mean the host has no `setTimeout`
                // (true of every wasm host this project runs in), so
                // there is nothing useful to do with one but drop it —
                // the `Promise` just never resolves, and neither
                // `resolve` nor `reject` were called.
                let resolve: JsValue = resolve.into();
                let _ = set_timeout.call2(&global, &resolve, &JsValue::from_f64(0.0));
            }
            None => {
                // No `setTimeout` on this host: resolve immediately
                // rather than hang forever on a yield nothing can ever
                // deliver.
                let _ = resolve.call0(&JsValue::UNDEFINED);
            }
        }
    });
    let _ = wasm_bindgen_futures::JsFuture::from(promise).await;
}

/// Hand one piece of text to the page. A callback that returns nothing
/// means "keep going" — only an explicit `false` stops the generation —
/// and one that throws stops it, because a page in that state has
/// nowhere to put the rest.
fn report(on_token: &js_sys::Function, piece: &str, words: usize) -> bool {
    let piece = JsValue::from_str(piece);
    let words = JsValue::from_f64(words as f64);
    match on_token.call2(&JsValue::UNDEFINED, &piece, &words) {
        Ok(value) => value.as_bool().unwrap_or(true),
        Err(_) => false,
    }
}

/// The CPU's decoder or the GPU's, so one loop writes with either.
enum Writer<'a> {
    Cpu(CpuDecoder<'a>),
    Gpu(WgpuDecoder<'a>),
}

impl Decoder for Writer<'_> {
    fn logits(&self) -> &[f32] {
        match self {
            Self::Cpu(decoder) => decoder.logits(),
            Self::Gpu(decoder) => decoder.logits(),
        }
    }

    fn tokens(&self) -> &[u32] {
        match self {
            Self::Cpu(decoder) => decoder.tokens(),
            Self::Gpu(decoder) => decoder.tokens(),
        }
    }
}

impl Writer<'_> {
    async fn advance(&mut self, token: u32) -> Result<(), String> {
        match self {
            Self::Cpu(decoder) => decoder.advance(token).map_err(|error| error.to_string()),
            Self::Gpu(decoder) => decoder.advance(token).await.map_err(|error| error.to_string()),
        }
    }
}

/// Write `writing` out, handing each piece to the page, one token at a time
/// with a turn for the browser's event loop between them.
///
/// wasm in a browser tab is single-threaded, so one uninterrupted call would
/// block the event loop for the whole answer — including the callback a
/// concurrently running GPU training step's readback waits on.
async fn write(
    mut writing: Generation<'_, Writer<'_>>,
    on_token: &js_sys::Function,
) -> Result<GenerationResult, String> {
    let reason = loop {
        let token = match writing.pick().map_err(|error| error.to_string())? {
            Next::End(rest, reason) => {
                if !rest.is_empty() {
                    report(on_token, &rest, writing.words());
                }
                break reason;
            }
            Next::Token(token) => token,
        };
        writing.decoder_mut().advance(token).await?;
        let (piece, stopped) = writing.accept(token).map_err(|error| error.to_string())?;
        let keep_going = report(on_token, &piece, writing.words());
        if let Some(reason) = stopped {
            break reason;
        }
        if !keep_going {
            let rest = writing.cancel();
            if !rest.is_empty() {
                report(on_token, &rest, writing.words());
            }
            break StopReason::Caller;
        }
        yield_to_event_loop().await;
    };
    Ok(GenerationResult {
        word_count: writing.text().split_whitespace().count() as u32,
        tokens_generated: writing.tokens().len() as u32,
        stop_reason: respond::stop_reason_label(reason).to_string(),
        text: writing.text().to_string(),
    })
}

#[wasm_bindgen]
impl WasmLLM {
    /// Generate an answer to `prompt`.
    ///
    /// `on_token` is called with `(piece: string, words: number)` as the
    /// text arrives; returning `false` from it stops the generation,
    /// which is how the UI's Stop button works.
    ///
    /// `extra_context`, if non-empty, is folded into the instruction's
    /// subject — that's how retrieved scenes and the story-state
    /// preamble get in without inventing a second prompt format.
    /// `prefer_gpu` chooses the device for this call, independent of
    /// whether training is using the GPU right now.
    ///
    /// When `false`, this deliberately takes none of the machinery below:
    /// no `acquire()`, no `busy` check, no `sync_from_gpu_inner()`. CPU
    /// inference has to work *while training holds the GPU*, using
    /// whatever weights are already resident on this side — the current
    /// state if a sync has already happened, the previous state if
    /// training hasn't synced back yet. Waiting for that sync, or being
    /// refused because the GPU is busy, is exactly the failure this
    /// avoids: there is nothing here for a concurrent training step to
    /// race, because this path never touches anything a training step
    /// touches.
    #[allow(clippy::too_many_arguments)]
    pub async fn generate(
        &self,
        prompt: String,
        extra_context: String,
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        repetition_penalty: f32,
        seed: f64,
        prefer_gpu: bool,
        // A hard ceiling on tokens generated, overriding the length the
        // prompt itself asked for ("write a 700 word novel..."). 0 means
        // no override — length stays whatever the prompt implies (or the
        // default budget, if it implies nothing), exactly as before this
        // parameter existed.
        max_tokens: u32,
        // How many times to loop the shared core when the loaded model's
        // Layer sharing is Recurrent core (Geiping et al. 2025's
        // test-time compute scaling — the same checkpoint answering at a
        // different depth with no retraining); 0 means "the model's own
        // maximum" and is ignored entirely for every other model.
        core_loops: u32,
        on_token: &js_sys::Function,
    ) -> Result<GenerationResult, JsError> {
        // Same signal train_step already gives worker.js when there's no
        // batch to train on ("no-data"): with an empty corpus, every id
        // but EOS is masked out by `allowed` (see sampling_config below),
        // so the very first token is always EOS — a silent, instant "0
        // words" that reads like a working, oddly terse model rather than
        // "there is nothing to generate from yet".
        if self.0.borrow().corpus.total_tokens() == 0 {
            return Ok(GenerationResult {
                text: String::new(),
                word_count: 0,
                tokens_generated: 0,
                stop_reason: "no-data".to_string(),
            });
        }
        let max_tokens_override = (max_tokens > 0).then_some(max_tokens as usize);
        let core_loops = (core_loops > 0).then_some(core_loops as usize);
        let request = respond::request(&prompt, &extra_context);
        // Never emit a token the training text does not contain.
        let pick = Pick { temperature, top_k: top_k as usize, top_p, min_p, repetition_penalty, seed: seed as u64 };
        let sampling = pick.sampling(self.0.borrow().corpus.seen_tokens());
        if !prefer_gpu {
            return self
                .generate_on_cpu(&request, &sampling, max_tokens_override, core_loops, on_token)
                .await
                .map_err(|error| JsError::new(&error));
        }

        // Generation owns the GPU for as long as it runs, and it pulls
        // the trained weights back across the bus first. Two of those at
        // once — or one alongside a save, which is what happened —
        // put two futures through `sync_from_gpu_inner` together and
        // exhausted the wasm heap between them. `busy` exists to stop
        // exactly that.
        //
        // A single attempt, not a retry: if the GPU is busy, this
        // returns "busy" once and stops. Nothing here polls or loops
        // waiting for training to let go of the device.
        if self.acquire().is_err() {
            return Ok(GenerationResult {
                text: String::new(),
                word_count: 0,
                tokens_generated: 0,
                stop_reason: "busy".to_string(),
            });
        }
        let result = self.generate_inner(&request, &sampling, max_tokens_override, core_loops, on_token).await;
        self.release();
        result.map_err(|error| JsError::new(&error))
    }
}

impl WasmLLM {
    async fn generate_inner(
        &self,
        request: &Request,
        sampling: &Sampling,
        max_tokens: Option<usize>,
        core_loops: Option<usize>,
        on_token: &js_sys::Function,
    ) -> Result<GenerationResult, String> {
        // Training since the last generation left the current weights on
        // the GPU's training buffers; bring them across and re-upload
        // them for decoding. Doing it here, once, is why a training step
        // itself never pays for a weight transfer. A failure is not
        // fatal: generation falls back to the CPU below.
        let _ = self.sync_from_gpu_inner().await;

        let gpu_is_current = {
            let inner = self.0.borrow();
            inner.gpu.as_ref().is_some_and(|g| g.uploaded_at_step == inner.step)
        };
        if gpu_is_current {
            match self.generate_on_gpu(request, sampling, max_tokens, core_loops, on_token).await {
                Ok(result) => return Ok(result),
                Err(_) => {
                    // A device that was lost or a kernel that failed:
                    // drop it and finish on the CPU rather than handing
                    // the user an error where a story should be.
                    self.0.borrow_mut().gpu = None;
                }
            }
        }
        self.generate_on_cpu(request, sampling, max_tokens, core_loops, on_token).await
    }

    /// Weights, config and tokenizer are cloned out of `inner` up front
    /// rather than borrowed across the loop: a `Ref` held across a yield
    /// point would panic the first `borrow_mut()` a concurrent caller made
    /// while this was suspended.
    async fn generate_on_cpu(
        &self,
        request: &Request,
        sampling: &Sampling,
        max_tokens: Option<usize>,
        core_loops: Option<usize>,
        on_token: &js_sys::Function,
    ) -> Result<GenerationResult, String> {
        let (weights, config, tokenizer) = {
            let inner = self.0.borrow();
            (inner.weights.clone(), inner.config, inner.corpus.tokenizer().clone())
        };
        let prompt = respond::prompt_tokens(request, &tokenizer);
        let decoder = CpuDecoder::new(&weights, &config, &prompt, core_loops).map_err(|error| error.to_string())?;
        let writing = respond::answer(Writer::Cpu(decoder), &tokenizer, request, sampling.clone(), max_tokens)?;
        write(writing, on_token).await
    }

    /// The same generation, decoded on the GPU.
    async fn generate_on_gpu(
        &self,
        request: &Request,
        sampling: &Sampling,
        max_tokens: Option<usize>,
        core_loops: Option<usize>,
        on_token: &js_sys::Function,
    ) -> Result<GenerationResult, String> {
        let tokenizer = self.0.borrow().corpus.tokenizer().clone();
        let prompt = respond::prompt_tokens(request, &tokenizer);
        // The model comes out of `Inner` for the rest of this call, the
        // same pattern `train_step_inner` uses for the trainer: CPU
        // inference never checks `busy`, by design, so it can run while a
        // token is in flight here. On an error it stays `None`, which is
        // fine because the caller drops the whole `gpu` backend then.
        let mut model = self.0.borrow_mut().gpu.as_mut().and_then(|gpu| gpu.model.take()).ok_or("no GPU")?;
        let result = {
            let decoder = WgpuDecoder::new(&mut model, &prompt, core_loops).await.map_err(|error| error.to_string())?;
            let writing = respond::answer(Writer::Gpu(decoder), &tokenizer, request, sampling.clone(), max_tokens)?;
            write(writing, on_token).await?
        };
        if let Some(gpu) = self.0.borrow_mut().gpu.as_mut() {
            gpu.model = Some(model);
        }
        Ok(result)
    }
}

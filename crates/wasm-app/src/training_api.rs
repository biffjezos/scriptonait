//! The training loop itself (one step's worth of GPU work per call, the
//! schedule it runs against, and the Adam moments that ride alongside a
//! checkpoint) and the profiling/benchmarking variants of a
//! step used to measure this machine.

use wasm_bindgen::prelude::*;

use hmmly_ml_llm::train::{ScheduleKind, Teacher, TrainConfig};
use llm_core::{files, limits};

use crate::dto::StepReport;
use crate::{js_err, performance_now, WasmLLM};

#[wasm_bindgen]
impl WasmLLM {
    /// Distill from the model in `checkpoint` as well as the real next
    /// token, from the next training step on: the loss becomes
    /// `(1 - alpha) * cross-entropy + alpha * temperature^2 * KL(teacher
    /// || student)`. The teacher is frozen. It must use the student's
    /// own tokenizer, because the two read the same token ids, and its
    /// context must cover the student's. Its depth and width are its own.
    ///
    /// Returns the teacher's parameter count. Takes effect when the next
    /// step starts, and needs no GPU guard: it only records the request.
    pub fn set_teacher(&self, checkpoint: &[u8], alpha: f32, temperature: f32) -> Result<f64, JsValue> {
        let teacher = files::load(checkpoint).map_err(js_err)?;
        limits::check_fits_browser(&teacher.config).map_err(js_err)?;
        hmmly_ml_llm::config::validate_distillation(alpha, temperature).map_err(js_err)?;
        let inner = &mut *self.0.borrow_mut();
        if teacher.tokenizer.to_bytes() != inner.corpus.tokenizer().to_bytes() {
            return Err(js_err(
                "the teacher was trained with a different vocabulary, so its token ids mean something else",
            ));
        }
        if teacher.config.context_len < inner.config.context_len {
            return Err(js_err(format!(
                "the teacher reads {} tokens at most, fewer than this model's {}",
                teacher.config.context_len, inner.config.context_len
            )));
        }
        if !hmmly_ml_llm::gpu::supports_training(&teacher.config) {
            return Err(js_err("the teacher's shape is not one the GPU kernels handle"));
        }
        let gpu = inner
            .gpu
            .as_mut()
            .ok_or_else(|| js_err("distillation needs WebGPU, and this browser did not give us a device"))?;
        let params = teacher.weights.param_count() as f64;
        gpu.teacher_update =
            Some(Some(Teacher { config: teacher.config, weights: teacher.weights, alpha, temperature }));
        Ok(params)
    }

    /// Go back to training on the real next token alone, from the next
    /// step on.
    pub fn clear_teacher(&self) {
        if let Some(gpu) = self.0.borrow_mut().gpu.as_mut() {
            gpu.teacher_update = Some(None);
        }
    }

    /// One training step over the current sources, on the GPU.
    pub async fn train_step(&self, batch_size: u32) -> Result<Option<StepReport>, JsValue> {
        self.acquire()?;
        let result = self.train_step_inner(batch_size).await;
        self.release();
        result
    }

    /// One step, timed per phase; see `profile_step_inner`.
    pub async fn profile_step(&self, batch_size: u32, dispatches_per_submit: u32) -> Result<String, JsValue> {
        self.acquire()?;
        let result = self.profile_step_inner(batch_size, dispatches_per_submit).await;
        self.release();
        result
    }

    /// Time one step at a given batch size and command-buffer size,
    /// changing nothing: no weight update, no step counter. This is the
    /// measurement the machine profile is built from.
    pub async fn bench_step(&self, batch_size: u32, dispatches_per_submit: u32) -> Result<f64, JsValue> {
        self.acquire()?;
        let result = self.bench_step_inner(batch_size, dispatches_per_submit).await;
        self.release();
        result
    }

    /// How many GPU operations currently share a command buffer.
    pub fn dispatches_per_submit(&self) -> u32 {
        self.0.borrow().dispatches_per_submit
    }

    /// Set it, from a stored machine profile or from a fresh benchmark.
    pub fn set_dispatches_per_submit(&self, n: u32) {
        self.0.borrow_mut().dispatches_per_submit = n.clamp(1, 1024);
    }

    /// Loss on a fixed set of held-out windows — the number that
    /// separates learning from memorizing. Returns -1 when there is not
    /// enough text to hold any out, or no training state on the GPU yet.
    ///
    /// `batch_size` is how many windows the set holds, not a sample
    /// size: the same windows come back every call, so two measurements
    /// differ only because the weights differ.
    pub async fn validation_loss(&self, batch_size: u32) -> Result<f32, JsValue> {
        self.acquire()?;
        let result = self.validation_loss_inner(batch_size).await;
        self.release();
        result
    }

    /// Loss on a fixed set of *training* windows, drawn exactly as the
    /// held-out set is drawn. The number to compare held-out against.
    pub async fn training_probe_loss(&self, batch_size: u32) -> Result<f32, JsValue> {
        self.acquire()?;
        let result = self.fixed_set_loss(batch_size, false).await;
        self.release();
        result
    }

    /// Time each kernel at this model's shapes, as JSON. What the phase
    /// profile is to a step, this is to a phase.
    pub async fn profile_kernels(&self, reps: u32) -> Result<String, JsValue> {
        self.acquire()?;
        let result = self.profile_kernels_inner(reps).await;
        self.release();
        result
    }

    /// Restore the moments `export_model` saved beside `model`. A mismatch
    /// with the current model is an error, not a silent reset. They take
    /// effect when the trainer is next built.
    pub async fn import_optimizer(&self, model: Vec<u8>, optimizer: Vec<u8>) -> Result<(), JsValue> {
        if optimizer.is_empty() {
            return Ok(());
        }
        self.acquire()?;
        let result = self.import_optimizer_inner(&model, &optimizer).await;
        self.release();
        result
    }

    /// Tell the schedule how long the whole project is planned to run —
    /// not just this sitting.
    ///
    /// The warmup and the cosine decay are both shaped by it, and both are
    /// anchored to the model's lifetime step (`start_step` stays 0): a
    /// project planned for 23,000 steps, stopped at 5,000 and resumed,
    /// picks the schedule back up at "5,000 of 23,000" — warmup already
    /// behind it, decay already under way — rather than restarting a
    /// fresh run's worth of warmup on whatever step it happens to resume
    /// at. That was this method's previous behavior
    /// (`start_step = inner.step` on every call); it's a deliberate
    /// reversal, not a bug fix — see the checkpoint's `planned_steps`
    /// field for how this now survives a reload.
    ///
    /// Idempotent: a call that doesn't change the plan is a no-op, so
    /// pressing Train again with the same Steps value neither resets the
    /// schedule nor re-triggers warmup. `steps == 0` means "leave the plan
    /// as it is" — it's the frontend's separate "train until Stop" loop
    /// sentinel, not a schedule length.
    pub fn set_project_plan(&self, steps: u32) {
        let inner = &mut *self.0.borrow_mut();
        if steps == 0 {
            return;
        }
        let steps = steps as u64;
        if inner.train.total_steps == steps {
            return;
        }
        // Inside a stage (see `begin_stage`) the plan is the stage's
        // length and the stage keeps its own starting step.
        inner.train.total_steps = steps;
        // Recomputed only when the plan actually changes (a fresh model,
        // or the plan deliberately extended/shortened) — not on every
        // Train press. Which formula: see `set_warmup_strategy`.
        inner.train.warmup_steps = if inner.warmup_variance {
            TrainConfig::warmup_for_variance(steps, inner.train.beta2)
        } else {
            TrainConfig::warmup_for(steps)
        };
        // A deliberate replan gets a fresh decay-start decision rather
        // than keeping one an earlier, now-superseded plan's plateau
        // pinned — unlike `extend_plan`, which grows the *same* plan and
        // must not move an already-pinned decay start. See
        // `set_decay_start`/`wsd_decay_start`.
        inner.train.decay_start_override = None;
    }

    /// Begin a new stage of `steps` steps at the model's current step:
    /// warm-up, the held rate and the cool-down all start over, so a
    /// trained model can be continued on new text with a fresh schedule.
    /// Weights and optimizer state are kept.
    pub fn begin_stage(&self, steps: u32) {
        let inner = &mut *self.0.borrow_mut();
        if steps == 0 {
            return;
        }
        let steps = steps as u64;
        let warmup = if inner.warmup_variance {
            TrainConfig::warmup_for_variance(steps, inner.train.beta2)
        } else {
            TrainConfig::warmup_for(steps)
        };
        let step = inner.step;
        inner.train.begin_stage(step, steps, warmup);
    }

    /// Put the current stage's starting step back after a checkpoint was
    /// loaded (the file carries the plan, not where the stage began).
    pub fn set_stage_start(&self, step: u32) {
        let inner = &mut *self.0.borrow_mut();
        if step > 0 && (step as u64) <= inner.step {
            inner.train.start_step = step as u64;
        }
    }

    /// For the Settings tab's "Decay start" control set to Adaptive:
    /// pin a `Wsd` run's decay window to begin at `step` instead of
    /// letting it fall out of the fixed `WSD_DECAY_FRACTION` point.
    /// Only ever called to move decay earlier than that point — see
    /// worker.js's own trigger condition — and holds until the plan is
    /// next deliberately replanned (`set_project_plan`), which clears
    /// it.
    pub fn set_decay_start(&self, step: u32) {
        let inner = &mut *self.0.borrow_mut();
        inner.train.decay_start_override = Some(step as u64);
    }

    /// For the Settings tab's "Plan length" control set to Adaptive,
    /// extends: grow the plan by `additional_steps` without resetting
    /// anything else `set_project_plan` would — most importantly, a
    /// `Wsd` run's `decay_start_override`, if one is already pinned.
    /// Extending a run already decaying should give its existing decay
    /// window more steps to reach the floor in, not redefine when that
    /// window began.
    pub fn extend_plan(&self, additional_steps: u32) {
        let inner = &mut *self.0.borrow_mut();
        inner.train.total_steps = inner.train.total_steps.saturating_add(additional_steps as u64);
    }

    /// Which formula chooses warmup length when the plan is (re)set: the
    /// existing 2%-of-plan heuristic (`false`) or RAdam's own
    /// beta2-derived length (`true`, `TrainConfig::warmup_for_variance`).
    /// Recomputes `warmup_steps` against the current plan immediately —
    /// flipping the control should be felt right away, not only the next
    /// time `set_project_plan` happens to run.
    pub fn set_warmup_strategy(&self, variance: bool) {
        let inner = &mut *self.0.borrow_mut();
        inner.warmup_variance = variance;
        inner.train.warmup_steps = if variance {
            TrainConfig::warmup_for_variance(inner.train.total_steps, inner.train.beta2)
        } else {
            TrainConfig::warmup_for(inner.train.total_steps)
        };
    }

    /// Where in the current run a given step falls, 0 to 1.
    pub fn run_progress(&self) -> f32 {
        let inner = self.0.borrow();
        inner.train.progress_at(inner.step)
    }

    /// Cut the learning rate because held-out loss stopped improving,
    /// and return the multiplier now in force.
    ///
    /// This multiplies whatever the cosine schedule asks for rather than
    /// replacing it, so a run that plateaus early still finishes on the
    /// schedule's shape — just lower. The floor exists because a rate
    /// small enough stops being training at all, and a run that has cut
    /// four times has a problem no fifth cut will fix.
    pub fn decay_on_plateau(&self, factor: f32, floor: f32) -> f32 {
        let inner = &mut *self.0.borrow_mut();
        let scaled = inner.train.plateau_scale * factor.clamp(0.05, 1.0);
        inner.train.plateau_scale = scaled.max(floor.clamp(0.001, 1.0));
        inner.train.plateau_scale
    }

    /// The plateau multiplier currently in force.
    pub fn plateau_scale(&self) -> f32 {
        self.0.borrow().train.plateau_scale
    }

    /// Put it back to 1.0 — a new run, or a corpus that just grew, is
    /// not on the plateau the last one found.
    pub fn reset_plateau_scale(&self) {
        self.0.borrow_mut().train.plateau_scale = 1.0;
    }

    /// Override the fine-tuning learning rate.
    pub fn set_learning_rate(&self, lr: f32) {
        self.0.borrow_mut().train.lr = lr;
    }

    /// Which shape the schedule takes from here on — `"wsd"` selects
    /// Warmup-Stable-Decay, anything else (including an unrecognized
    /// string) selects the classic cosine shape. See
    /// `hmmly_ml_llm::train::ScheduleKind` for what each one means.
    pub fn set_schedule_kind(&self, kind: &str) {
        self.0.borrow_mut().train.schedule = if kind == "wsd" { ScheduleKind::Wsd } else { ScheduleKind::Cosine };
    }

    pub fn step(&self) -> f64 {
        self.0.borrow().step as f64
    }
}

impl WasmLLM {
    /// One training step over the current sources, on the GPU.
    ///
    /// Errors when there is no WebGPU device: this is the whole training
    /// path, not an accelerated version of another one. Returns
    /// `undefined` when there isn't enough text yet to fill a single
    /// context window.
    ///
    /// The batch is sampled here — which windows of the user's text to
    /// train on — and handed over as token ids. Everything after that
    /// (forward, loss, backward, AdamW) happens on the GPU, and the weights
    /// stay in GPU memory between steps.
    async fn train_step_inner(&self, batch_size: u32) -> Result<Option<StepReport>, JsValue> {
        let (train, batch, sources_json) = {
            let inner = &mut *self.0.borrow_mut();
            if inner.gpu.is_none() {
                return Err(js_err("training needs WebGPU, and this browser did not give us a device"));
            }
            // A model loaded only to generate may be larger than this tab can
            // train; say so before the buffers fail.
            if inner.gpu.as_ref().is_some_and(|gpu| gpu.trainer.is_none()) {
                limits::check_fits_browser(&inner.config).map_err(js_err)?;
            }
            let context_len = inner.config.context_len;
            let Some(batch) = inner.corpus.sample_batch(batch_size as usize, context_len, &mut inner.rng) else {
                return Ok(None);
            };
            let sources_json = llm_core::json::batch_draws(inner.corpus.last_batch_draws());
            (inner.train, batch, sources_json)
        };

        // The resident trainer is moved out of `self` for the duration of
        // the step. Holding a `RefCell` borrow across an `await` would
        // panic the moment the page called any other method while the GPU
        // was still working — and the page does exactly that, because the
        // Stop button has to be answered mid-step.
        let (_, mut trainer) = self.take_or_build_trainer("no GPU device").await?;
        // A teacher change waits for here because the trainer does not
        // exist before the first step. The trainer goes back first if
        // it is refused, so a bad teacher cannot cost the run its
        // trainer state.
        let teacher_update = self.0.borrow_mut().gpu.as_mut().and_then(|gpu| gpu.teacher_update.take());
        let applied = match teacher_update {
            None => Ok(()),
            Some(None) => {
                trainer.clear_teacher();
                Ok(())
            }
            Some(Some(teacher)) => trainer.set_teacher(&teacher).await,
        };
        if let Err(err) = applied {
            self.put_trainer(trainer);
            return Err(js_err(err));
        }
        trainer.set_dispatches_per_submit(self.0.borrow().dispatches_per_submit as usize);
        let result = trainer.train_step(&batch.inputs, &batch.targets, &train).await;
        self.put_trainer(trainer);
        let report = result.map_err(js_err)?;

        let inner = &mut *self.0.borrow_mut();
        inner.step += 1;
        // The tokens this step actually consumed, not an estimate from
        // the batch size the page happens to be set to.
        inner.tokens_seen += report.tokens as u64;
        Ok(Some(StepReport {
            loss: report.loss,
            lr: report.lr,
            grad_norm: report.grad_norm,
            tokens: report.tokens as u32,
            step: inner.step as f64,
            sources_json,
        }))
    }

    /// Run one step with a device sync after each phase and report where
    /// the milliseconds went, as JSON.
    ///
    /// `dispatches_per_submit` also sets how much work goes into each
    /// command buffer for this step, which is the direct test of whether
    /// a step is bound by per-submission cost or by arithmetic: if the
    /// total falls as this rises, it was the submissions.
    async fn profile_step_inner(&self, batch_size: u32, dispatches_per_submit: u32) -> Result<String, JsValue> {
        let (train, batch) = {
            let inner = &mut *self.0.borrow_mut();
            if inner.gpu.is_none() {
                return Err(js_err("profiling needs a GPU device"));
            }
            let context_len = inner.config.context_len;
            let Some(batch) = inner.corpus.sample_batch(batch_size as usize, context_len, &mut inner.rng) else {
                return Err(js_err("not enough text to sample a batch"));
            };
            (inner.train, batch)
        };

        let (_, mut trainer) = self.take_or_build_trainer("no GPU device").await?;
        let previous = dispatches_per_submit.max(1);
        trainer.set_dispatches_per_submit(previous as usize);
        let mut clock = performance_now;
        let result = trainer.profile_step(&batch.inputs, &batch.targets, &train, &mut clock).await;
        self.put_trainer(trainer);
        let profile = result.map_err(js_err)?;
        self.0.borrow_mut().step += 1;
        let p = profile.phases;
        Ok(format!(
            "{{\"dispatchesPerSubmit\":{},\"dispatches\":{},\"submits\":{},\"totalMs\":{:.1},\
             \"zeroMs\":{:.1},\"forwardMs\":{:.1},\"lossMs\":{:.1},\"backwardMs\":{:.1},\
             \"reduceMs\":{:.1},\"readbackMs\":{:.1},\"adamMs\":{:.1},\"tokens\":{}}}",
            previous,
            profile.dispatches,
            profile.submits,
            p.total,
            p.zero,
            p.forward,
            p.loss,
            p.backward,
            p.reduce,
            p.readback,
            p.adam,
            profile.report.tokens,
        ))
    }

    /// One timed step that leaves no trace: nothing is learned from it, so a
    /// benchmark sweep costs time and nothing else.
    async fn bench_step_inner(&self, batch_size: u32, dispatches_per_submit: u32) -> Result<f64, JsValue> {
        let batch = {
            let inner = &mut *self.0.borrow_mut();
            if inner.gpu.is_none() {
                return Err(js_err("benchmarking needs a GPU device"));
            }
            let context_len = inner.config.context_len;
            let Some(batch) = inner.corpus.sample_batch(batch_size as usize, context_len, &mut inner.rng) else {
                return Err(js_err("not enough text to sample a batch"));
            };
            batch
        };

        let (_, mut trainer) = self.take_or_build_trainer("no GPU device").await?;
        trainer.set_dispatches_per_submit(dispatches_per_submit.max(1) as usize);
        let mut clock = performance_now;
        let result = trainer.bench_step(&batch.inputs, &batch.targets, &mut clock).await;
        self.put_trainer(trainer);
        // A run that never finishes leaves the trainer refusing steps.
        if result.is_err() {
            self.retire_trainer().await;
        }
        result.map_err(js_err)
    }

    async fn profile_kernels_inner(&self, reps: u32) -> Result<String, JsValue> {
        let Some((_, trainer)) = self.take_gpu() else {
            return Err(js_err("profiling needs a GPU device"));
        };
        let Some(mut trainer) = trainer else {
            return Err(js_err("no training state yet — train a few steps first"));
        };
        let mut clock = performance_now;
        let result = trainer.profile_kernels(reps, &mut clock).await;
        self.put_trainer(trainer);
        let rows: Vec<String> = result
            .map_err(js_err)?
            .iter()
            .map(|t| {
                format!(
                    "{{\"kernel\":{},\"msEach\":{:.3},\"perStep\":{},\"msPerStep\":{:.1}}}",
                    llm_core::json::string(t.kernel),
                    t.ms_each,
                    t.per_step,
                    t.ms_each * t.per_step as f64
                )
            })
            .collect();
        Ok(format!("[{}]", rows.join(",")))
    }

    async fn validation_loss_inner(&self, batch_size: u32) -> Result<f32, JsValue> {
        self.fixed_set_loss(batch_size, true).await
    }

    /// Loss on one of the two fixed sets: held-out text, or training
    /// text drawn the same way.
    ///
    /// Both exist so their difference means something. The per-step
    /// training loss cannot be compared with held-out loss, because 40%
    /// of training windows start at a source's opening and no held-out
    /// window ever does — so the two diverge as soon as the model learns
    /// what an opening looks like, which is not overfitting and happens
    /// within a few hundred steps.
    async fn fixed_set_loss(&self, batch_size: u32, held_out: bool) -> Result<f32, JsValue> {
        let batch = {
            let inner = &mut *self.0.borrow_mut();
            if inner.gpu.as_ref().is_none_or(|gpu| gpu.trainer.is_none()) {
                return Ok(-1.0);
            }
            let context_len = inner.config.context_len;
            // The same windows every time. A fresh random draw each
            // measurement makes consecutive numbers differ by which text
            // they happened to pick, and at a few thousand tokens a
            // measurement that term is larger than the learning.
            let picked = if held_out {
                inner.corpus.validation_batch(batch_size as usize, context_len)
            } else {
                inner.corpus.training_probe_batch(batch_size as usize, context_len)
            };
            match picked {
                Some(batch) => batch,
                None => return Ok(-1.0),
            }
        };
        let (_, trainer) = self.take_gpu().expect("checked above");
        let mut trainer = trainer.expect("checked above");
        let result = trainer.loss(&batch.inputs, &batch.targets).await;
        self.put_trainer(trainer);
        result.map_err(js_err)
    }

    async fn import_optimizer_inner(&self, model: &[u8], optimizer: &[u8]) -> Result<(), JsValue> {
        let moments = files::load_optimizer(model, optimizer).map_err(js_err)?;
        if moments.first.len() as u64 != self.0.borrow().config.param_count() {
            return Err(js_err("the optimizer's state belongs to a model of another shape"));
        }
        self.retire_trainer().await;
        self.0.borrow_mut().optimizer = Some(moments);
        Ok(())
    }

    /// Drops the trainer after bringing back what it holds, as far as it can
    /// still be read, for the next one to go on from.
    async fn retire_trainer(&self) {
        let Some((_, Some(trainer))) = self.take_gpu() else { return };
        if let (Ok(weights), Ok(optimizer)) = (trainer.weights().await, trainer.optimizer().await) {
            let inner = &mut *self.0.borrow_mut();
            inner.weights = weights;
            inner.optimizer = Some(optimizer);
        }
    }
}

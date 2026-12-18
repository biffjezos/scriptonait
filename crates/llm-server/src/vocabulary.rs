//! Vocabulary learning as a background job: a request starts it and returns
//! at once, and a status poll reads how far it has got. Learning runs on the
//! GPU actor's thread and can take minutes; no single HTTP request may be
//! held open that long (a tunnel cuts one at about 100 s), and the actor
//! cannot answer a poll while it is busy, so the numbers live here.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use llm_core::tokenizer::{TrainPhase, TrainProgress};
use serde::Serialize;

#[derive(Clone, Serialize, PartialEq, Debug)]
#[serde(tag = "state", rename_all = "lowercase")]
pub enum Outcome {
    Running,
    Done { vocab_size: usize, params: f64 },
    Failed { error: String },
}

const COUNTING: usize = 0;
const MERGING: usize = 1;

pub struct VocabularyJob {
    started: Instant,
    phase: AtomicUsize,
    done: AtomicUsize,
    total: AtomicUsize,
    outcome: Mutex<Outcome>,
    finished_at: Mutex<Option<Instant>>,
}

#[derive(Serialize)]
pub struct VocabularyStatus {
    #[serde(flatten)]
    pub outcome: Outcome,
    pub phase: &'static str,
    pub done: usize,
    pub total: usize,
    pub elapsed_seconds: f64,
}

impl VocabularyJob {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            phase: AtomicUsize::new(COUNTING),
            done: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
            outcome: Mutex::new(Outcome::Running),
            finished_at: Mutex::new(None),
        }
    }

    pub fn report(&self, progress: TrainProgress) {
        let phase = match progress.phase {
            TrainPhase::Counting => COUNTING,
            TrainPhase::Merging => MERGING,
        };
        self.phase.store(phase, Ordering::Relaxed);
        self.total.store(progress.total, Ordering::Relaxed);
        self.done.store(progress.done, Ordering::Relaxed);
    }

    pub fn finish(&self, result: Result<(usize, f64), String>) {
        *self.outcome.lock().unwrap() = match result {
            Ok((vocab_size, params)) => Outcome::Done { vocab_size, params },
            Err(error) => Outcome::Failed { error },
        };
        *self.finished_at.lock().unwrap() = Some(Instant::now());
    }

    pub fn status(&self) -> VocabularyStatus {
        let end = self.finished_at.lock().unwrap().unwrap_or_else(Instant::now);
        VocabularyStatus {
            outcome: self.outcome.lock().unwrap().clone(),
            phase: if self.phase.load(Ordering::Relaxed) == MERGING { "merging" } else { "counting" },
            done: self.done.load(Ordering::Relaxed),
            total: self.total.load(Ordering::Relaxed),
            elapsed_seconds: end.duration_since(self.started).as_secs_f64(),
        }
    }

    fn running(&self) -> bool {
        *self.outcome.lock().unwrap() == Outcome::Running
    }
}

/// One job per session: the latest, kept until the session is deleted.
#[derive(Default)]
pub struct VocabularyJobs {
    jobs: Mutex<HashMap<String, Arc<VocabularyJob>>>,
}

impl VocabularyJobs {
    /// A new job for `session`, or `None` while its last one is still running.
    pub fn start(&self, session: &str) -> Option<Arc<VocabularyJob>> {
        let mut jobs = self.jobs.lock().unwrap();
        if jobs.get(session).is_some_and(|job| job.running()) {
            return None;
        }
        let job = Arc::new(VocabularyJob::new());
        jobs.insert(session.to_string(), job.clone());
        Some(job)
    }

    pub fn get(&self, session: &str) -> Option<Arc<VocabularyJob>> {
        self.jobs.lock().unwrap().get(session).cloned()
    }

    pub fn remove(&self, session: &str) {
        self.jobs.lock().unwrap().remove(session);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_job_waits_for_the_first_to_finish() {
        let jobs = VocabularyJobs::default();
        let first = jobs.start("a").expect("first starts");
        assert!(jobs.start("a").is_none());
        assert!(jobs.start("b").is_some());
        first.finish(Ok((300, 1.0)));
        assert!(jobs.start("a").is_some());
    }

    #[test]
    fn the_status_is_the_json_the_page_reads() {
        let job = VocabularyJob::new();
        let running = serde_json::to_value(job.status()).unwrap();
        assert_eq!(running["state"], "running");
        assert_eq!(running["phase"], "counting");
        job.finish(Ok((300, 2.5)));
        let done = serde_json::to_value(job.status()).unwrap();
        assert_eq!(
            (done["state"].as_str(), done["vocab_size"].as_u64(), done["params"].as_f64()),
            (Some("done"), Some(300), Some(2.5))
        );
        job.finish(Err("no text".to_string()));
        let failed = serde_json::to_value(job.status()).unwrap();
        assert_eq!((failed["state"].as_str(), failed["error"].as_str()), (Some("failed"), Some("no text")));
    }

    #[test]
    fn status_reports_progress_and_the_outcome() {
        let job = VocabularyJob::new();
        job.report(TrainProgress { phase: TrainPhase::Counting, done: 3, total: 10 });
        let status = job.status();
        assert_eq!((status.phase, status.done, status.total), ("counting", 3, 10));
        assert_eq!(status.outcome, Outcome::Running);
        job.report(TrainProgress { phase: TrainPhase::Merging, done: 5, total: 40 });
        job.finish(Err("no text".to_string()));
        let status = job.status();
        assert_eq!((status.phase, status.done, status.total), ("merging", 5, 40));
        assert_eq!(status.outcome, Outcome::Failed { error: "no text".to_string() });
    }
}

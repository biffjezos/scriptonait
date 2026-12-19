//! Long work as a background job: a request starts it and returns at once,
//! and a status poll reads how far it has got. Vocabulary learning and the
//! benchmark both run on the GPU actor's thread and can take minutes; no
//! single HTTP request may be held open that long (a tunnel cuts one at about
//! 100 s), and the actor cannot answer a poll while it is busy, so the numbers
//! live here. One definition for every such job.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::Serialize;

pub const VOCABULARY: &str = "vocabulary";
pub const BENCHMARK: &str = "benchmark";
pub const KERNELS: &str = "kernels";
pub const GENERATE: &str = "generate";

#[derive(Clone, PartialEq, Debug)]
enum Outcome {
    Running,
    Done(serde_json::Value),
    Failed(String),
}

pub struct Job {
    started: Instant,
    phase: Mutex<&'static str>,
    label: Mutex<String>,
    done: AtomicUsize,
    total: AtomicUsize,
    outcome: Mutex<Outcome>,
    finished_at: Mutex<Option<Instant>>,
    text: Mutex<String>,
    stop: AtomicBool,
}

/// What the page reads: `state` is "running", "done" or "failed"; `result`
/// is the job's own answer once done, `error` its reason once failed.
#[derive(Serialize)]
pub struct JobStatus {
    pub state: &'static str,
    pub phase: &'static str,
    /// What the job is working on right now, for the page to show.
    pub label: String,
    pub done: usize,
    pub total: usize,
    pub elapsed_seconds: f64,
    pub result: Option<serde_json::Value>,
    pub error: Option<String>,
    /// Text a job has produced so far (a generation's words as they arrive).
    pub text: String,
}

impl Job {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            phase: Mutex::new(""),
            label: Mutex::new(String::new()),
            done: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
            outcome: Mutex::new(Outcome::Running),
            finished_at: Mutex::new(None),
            text: Mutex::new(String::new()),
            stop: AtomicBool::new(false),
        }
    }

    /// Adds text the job has produced, for the status poll to show.
    pub fn append_text(&self, piece: &str) {
        self.text.lock().unwrap().push_str(piece);
    }

    /// Asks the job to end early; the job's own loop checks `stop_requested`.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    pub fn stop_requested(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    pub fn report(&self, phase: &'static str, done: usize, total: usize) {
        *self.phase.lock().unwrap() = phase;
        self.total.store(total, Ordering::Relaxed);
        self.done.store(done, Ordering::Relaxed);
    }

    /// Names what the job is working on right now.
    pub fn set_label(&self, label: String) {
        *self.label.lock().unwrap() = label;
    }

    /// Seconds since the job was started, the one clock a job's own deadline
    /// is counted on.
    pub fn elapsed_seconds(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn finish(&self, result: Result<serde_json::Value, String>) {
        *self.outcome.lock().unwrap() = match result {
            Ok(value) => Outcome::Done(value),
            Err(error) => Outcome::Failed(error),
        };
        *self.finished_at.lock().unwrap() = Some(Instant::now());
    }

    /// Ends the job as failed if nothing has ended it yet: the one exit for a
    /// task that stops without reporting, so a job is never left "running".
    pub fn end_if_running(&self, reason: &str) {
        if self.running() {
            self.finish(Err(reason.to_string()));
        }
    }

    pub fn status(&self) -> JobStatus {
        let end = self.finished_at.lock().unwrap().unwrap_or_else(Instant::now);
        let (state, result, error) = match self.outcome.lock().unwrap().clone() {
            Outcome::Running => ("running", None, None),
            Outcome::Done(value) => ("done", Some(value), None),
            Outcome::Failed(error) => ("failed", None, Some(error)),
        };
        JobStatus {
            state,
            phase: *self.phase.lock().unwrap(),
            label: self.label.lock().unwrap().clone(),
            done: self.done.load(Ordering::Relaxed),
            total: self.total.load(Ordering::Relaxed),
            elapsed_seconds: end.duration_since(self.started).as_secs_f64(),
            result,
            error,
            text: self.text.lock().unwrap().clone(),
        }
    }

    fn running(&self) -> bool {
        *self.outcome.lock().unwrap() == Outcome::Running
    }
}

/// Held by the task that runs a job: if the task ends by any path that did not
/// finish the job (a panic, being dropped at shutdown), the job ends as failed.
pub struct EndsJob(pub Arc<Job>);

impl Drop for EndsJob {
    fn drop(&mut self) {
        self.0.end_if_running("the task ended before it finished");
    }
}

/// One job per session and kind: the latest, kept until the session is deleted.
#[derive(Default)]
pub struct Jobs {
    jobs: Mutex<HashMap<(String, &'static str), Arc<Job>>>,
}

impl Jobs {
    /// A new job of `kind` for `session`, or `None` while its last one is
    /// still running.
    pub fn start(&self, session: &str, kind: &'static str) -> Option<Arc<Job>> {
        let mut jobs = self.jobs.lock().unwrap();
        let key = (session.to_string(), kind);
        if jobs.get(&key).is_some_and(|job| job.running()) {
            return None;
        }
        let job = Arc::new(Job::new());
        jobs.insert(key, job.clone());
        Some(job)
    }

    pub fn get(&self, session: &str, kind: &'static str) -> Option<Arc<Job>> {
        self.jobs.lock().unwrap().get(&(session.to_string(), kind)).cloned()
    }

    pub fn remove(&self, session: &str) {
        self.jobs.lock().unwrap().retain(|(id, _), _| id != session);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_second_job_of_a_kind_waits_for_the_first_to_finish() {
        let jobs = Jobs::default();
        let first = jobs.start("a", VOCABULARY).expect("first starts");
        assert!(jobs.start("a", VOCABULARY).is_none());
        assert!(jobs.start("b", VOCABULARY).is_some());
        assert!(jobs.start("a", BENCHMARK).is_some());
        first.finish(Ok(json!({})));
        assert!(jobs.start("a", VOCABULARY).is_some());
    }

    #[test]
    fn a_task_that_ends_without_finishing_leaves_a_failed_job_not_a_running_one() {
        let jobs = Jobs::default();
        let job = jobs.start("a", BENCHMARK).unwrap();
        drop(EndsJob(job.clone()));
        assert_eq!(job.status().state, "failed");
        assert!(jobs.start("a", BENCHMARK).is_some(), "the next job may start");
        let done = jobs.start("b", BENCHMARK).unwrap();
        done.finish(Ok(json!({})));
        drop(EndsJob(done.clone()));
        assert_eq!(done.status().state, "done", "a finished job stays finished");
    }

    #[test]
    fn deleting_a_session_drops_all_its_jobs() {
        let jobs = Jobs::default();
        jobs.start("a", VOCABULARY);
        jobs.start("a", BENCHMARK);
        jobs.start("b", BENCHMARK);
        jobs.remove("a");
        assert!(jobs.get("a", VOCABULARY).is_none() && jobs.get("a", BENCHMARK).is_none());
        assert!(jobs.get("b", BENCHMARK).is_some());
    }

    #[test]
    fn the_status_is_the_json_the_page_reads() {
        let job = Job::new();
        job.report("counting", 3, 10);
        let running = serde_json::to_value(job.status()).unwrap();
        assert_eq!((running["state"].as_str(), running["phase"].as_str()), (Some("running"), Some("counting")));
        assert_eq!((running["done"].as_u64(), running["total"].as_u64()), (Some(3), Some(10)));
        job.finish(Ok(json!({ "vocab_size": 300 })));
        let done = serde_json::to_value(job.status()).unwrap();
        assert_eq!((done["state"].as_str(), done["result"]["vocab_size"].as_u64()), (Some("done"), Some(300)));
        job.finish(Err("no text".to_string()));
        let failed = serde_json::to_value(job.status()).unwrap();
        assert_eq!((failed["state"].as_str(), failed["error"].as_str()), (Some("failed"), Some("no text")));
    }
}

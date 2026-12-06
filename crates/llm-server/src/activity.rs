//! When the page last made contact, and how long the server waits without
//! it before it stops training and puts its sessions on disk. The page
//! pings `/health` and sends its settings; either counts as contact.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub struct Activity {
    origin: Instant,
    last_contact_ms: AtomicU64,
    /// Seconds without contact before sessions are saved and dropped from
    /// memory. 0 means the page has not asked for a timeout: never.
    timeout_seconds: AtomicU64,
}

impl Activity {
    pub fn new() -> Self {
        Self { origin: Instant::now(), last_contact_ms: AtomicU64::new(0), timeout_seconds: AtomicU64::new(0) }
    }

    fn now_ms(&self) -> u64 {
        self.origin.elapsed().as_millis() as u64
    }

    pub fn touch(&self) {
        self.last_contact_ms.store(self.now_ms(), Ordering::Relaxed);
    }

    pub fn set_timeout(&self, seconds: u64) {
        self.timeout_seconds.store(seconds, Ordering::Relaxed);
    }

    pub fn idle_exceeded(&self) -> bool {
        let timeout = self.timeout_seconds.load(Ordering::Relaxed);
        timeout > 0 && self.now_ms().saturating_sub(self.last_contact_ms.load(Ordering::Relaxed)) > timeout * 1000
    }
}

//! Lock-free timing accumulators for hot paths that are drained periodically.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// A snapshot returned by [`AtomicDurationWindow::take`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DurationSnapshot {
    pub count: u64,
    pub avg_ms: f64,
    pub max_ms: f64,
}

/// Windowed duration accumulator using relaxed atomic counters.

#[derive(Debug, Default)]
pub struct AtomicDurationWindow {
    count: AtomicU64,
    sum_us: AtomicU64,
    max_us: AtomicU64,
}

impl AtomicDurationWindow {
    pub fn record(&self, duration: Duration) {
        self.record_us(duration.as_micros() as u64);
    }

    pub fn record_us(&self, micros: u64) {
        self.sum_us.fetch_add(micros, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.max_us.fetch_max(micros, Ordering::Relaxed);
    }

    /// Drains the window and returns its count and average/maximum in
    /// milliseconds. An empty window has zero average and maximum.
    pub fn take(&self) -> DurationSnapshot {
        let count = self.count.swap(0, Ordering::Relaxed);
        let sum_us = self.sum_us.swap(0, Ordering::Relaxed);
        let max_us = self.max_us.swap(0, Ordering::Relaxed);
        DurationSnapshot {
            count,
            avg_ms: if count == 0 {
                0.0
            } else {
                sum_us as f64 / count as f64 / 1000.0
            },
            max_ms: max_us as f64 / 1000.0,
        }
    }
}

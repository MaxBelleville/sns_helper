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
///
/// Recording never blocks; `take` drains all three counters with `swap(0)`. The
/// three swaps are not a single atomic transaction, so a snapshot taken while
/// other threads record may mix values from different samples.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_drains_count_sum_and_max() {
        let window = AtomicDurationWindow::default();
        window.record(Duration::from_micros(1_000));
        window.record(Duration::from_micros(3_000));

        let snapshot = window.take();
        assert_eq!(snapshot.count, 2);
        assert_eq!(snapshot.avg_ms, 2.0);
        assert_eq!(snapshot.max_ms, 3.0);
        assert_eq!(window.take(), DurationSnapshot::default());
    }

    #[test]
    fn record_us_is_non_blocking_across_threads() {
        let window = AtomicDurationWindow::default();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..1_000 {
                        window.record_us(10);
                    }
                });
            }
        });

        let snapshot = window.take();
        assert_eq!(snapshot.count, 4_000);
        assert_eq!(snapshot.avg_ms, 0.01);
        assert_eq!(snapshot.max_ms, 0.01);
    }
}

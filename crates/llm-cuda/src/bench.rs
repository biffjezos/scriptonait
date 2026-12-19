//! Times each kernel variant a card can run, on the shapes a model uses.
//!
//! Nothing here runs unless asked to. The output is one line per variant and
//! shape; the caller stores it and later picks the variant, so the
//! measurement is made once per card, not on every start.

use std::time::Instant;

use hmmly_compute::ComputeError;

use crate::{variants_for, CudaLlmDevice};

/// One dense projection: `rows` inputs of `input` values to `output` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmCase {
    pub rows: usize,
    pub input: usize,
    pub output: usize,
}

impl GemmCase {
    fn flops(self) -> f64 {
        2.0 * (self.rows * self.input * self.output) as f64
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GemmTiming {
    pub variant: String,
    pub case: GemmCase,
    pub median_ms: f64,
    pub gflops: f64,
    /// Largest difference from a double-precision reference on the first
    /// rows. A variant that is fast and wrong must not be selectable.
    pub max_error: f32,
}

/// Rows checked against the reference; enough to touch every tile column.
const CHECKED_ROWS: usize = 8;
/// Launches per timed run, so one run is long next to the timer's own cost.
const LAUNCHES_PER_RUN: usize = 5;

fn pattern(count: usize, salt: u32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let mixed = (i as u32).wrapping_mul(2654435761).wrapping_add(salt.wrapping_mul(97));
            ((mixed >> 8) % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn reference_error(case: GemmCase, x: &[f32], w: &[f32], y: &[f32]) -> f32 {
    let mut worst = 0.0f32;
    for row in 0..CHECKED_ROWS.min(case.rows) {
        for col in 0..case.output {
            let mut sum = 0.0f64;
            for k in 0..case.input {
                sum += f64::from(x[row * case.input + k]) * f64::from(w[col * case.input + k]);
            }
            worst = worst.max((y[row * case.output + col] - sum as f32).abs());
        }
    }
    worst
}

/// Every variant of this card's class, on each case, `runs` timed runs each.
pub fn bench_gemm(ordinal: u32, cases: &[GemmCase], runs: usize) -> Result<Vec<GemmTiming>, ComputeError> {
    let class = hmmly_compute_cuda::CudaRuntime::new(ordinal)?.class()?;
    let mut out = Vec::new();
    for variant in variants_for(class) {
        let device = CudaLlmDevice::with_variant(ordinal, variant.id)?;
        for &case in cases {
            let x_host = pattern(case.rows * case.input, 1);
            let w_host = pattern(case.output * case.input, 2);
            let x = device.upload_f32(&x_host)?;
            let w = device.upload_f32(&w_host)?;
            let mut y = device.allocate_f32(case.rows * case.output)?;
            device.linear_forward(&x, &w, &mut y, case.rows, case.input, case.output)?; // warm-up
            let max_error = reference_error(case, &x_host, &w_host, &device.download_f32(&y)?);
            let mut times = Vec::with_capacity(runs);
            for _ in 0..runs.max(1) {
                device.synchronize()?;
                let start = Instant::now();
                for _ in 0..LAUNCHES_PER_RUN {
                    device.linear_forward(&x, &w, &mut y, case.rows, case.input, case.output)?;
                }
                device.synchronize()?;
                times.push(start.elapsed().as_secs_f64() * 1000.0 / LAUNCHES_PER_RUN as f64);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let median_ms = times[times.len() / 2];
            out.push(GemmTiming {
                variant: variant.id.to_string(),
                case,
                median_ms,
                gflops: case.flops() / 1e9 / (median_ms / 1000.0),
                max_error,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_check_sees_a_wrong_result() {
        let case = GemmCase { rows: 2, input: 3, output: 2 };
        let x = pattern(6, 1);
        let w = pattern(6, 2);
        let mut y = vec![0.0f32; 4];
        for r in 0..2 {
            for c in 0..2 {
                y[r * 2 + c] = (0..3).map(|k| x[r * 3 + k] * w[c * 3 + k]).sum();
            }
        }
        assert!(reference_error(case, &x, &w, &y) < 1e-5);
        y[3] += 0.5;
        assert!(reference_error(case, &x, &w, &y) > 0.4);
    }

    /// Needs a CUDA card: `cargo test -p llm-cuda -- --ignored bench_runs`.
    #[test]
    #[ignore = "requires an NVIDIA CUDA device and driver"]
    fn bench_runs_every_variant_and_each_matches_the_reference() {
        let cases = [GemmCase { rows: 256, input: 128, output: 192 }];
        let timings = bench_gemm(0, &cases, 3).unwrap();
        assert!(!timings.is_empty());
        for t in timings {
            assert!(t.max_error < 1e-2, "{} off by {}", t.variant, t.max_error);
            assert!(t.gflops > 0.0);
        }
    }
}

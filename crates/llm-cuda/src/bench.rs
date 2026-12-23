//! Times the kernels a card runs, on the shapes a model uses.
//!
//! Nothing here runs unless asked to. The output is one line per kernel
//! option and shape; the caller stores it and later picks the option, so the
//! measurement is made once per card, not on every start. Every result is
//! checked against the CPU reference in `llm-core`, the same one the parity
//! tests use, so a fast wrong kernel is visible as such.

use std::time::Instant;

use hmmly_compute::{ComputeDevice, ComputeError};
use hmmly_compute_cublas::CublasGemm;
use hmmly_compute_cuda::CudaRuntime;
use llm_core::bench::{BenchResult, Throughput};
use llm_core::ops::{
    attention_bwd, attention_fwd, band_width, linear_bwd, linear_fwd, AttentionGrad, AttentionShape, HeadLayout,
};

use crate::{variant_ids, CudaLlmDevice, CUBLAS, MAX_HEAD_DIM};

/// One dense projection: `rows` inputs of `input` values to `output` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmCase {
    pub rows: usize,
    pub input: usize,
    pub output: usize,
}

/// One causal sliding-window attention over `rows` positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionCase {
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
}

/// Rows of a projection checked against the reference; enough to touch every
/// tile column, cheap on the CPU.
const CHECKED_ROWS: usize = 8;
/// One result on `device`, in the shape every backend reports.
fn result(
    device: &CudaLlmDevice,
    benchmark: &str,
    option: &str,
    shape: &[usize],
    flops: f64,
    median_ms: f64,
    error: f32,
) -> BenchResult {
    BenchResult {
        benchmark: benchmark.into(),
        option: option.into(),
        device: device.info().clone(),
        gpu_class: Some(device.class().name().into()),
        shape: shape.iter().map(|&d| d as u64).collect(),
        median_ms,
        throughput: Throughput::Gflops(flops / 1e9 / (median_ms / 1000.0)),
        parity_error: Some(f64::from(error)),
    }
}

/// The largest difference from the reference of both gradients of a
/// projection, on the checked rows. The output gradient is scaled down so the
/// sums stay near one, where the tolerance means something.
fn backward_error(device: &CudaLlmDevice, case: GemmCase) -> Result<f32, ComputeError> {
    let GemmCase { rows, input, output } = case;
    let rows = CHECKED_ROWS.min(rows);
    let scale = (64.0 / output as f32).min(1.0);
    let x_host = pattern(rows * input, 1);
    let w_host = pattern(output * input, 2);
    let dy_host: Vec<f32> = pattern(rows * output, 7).into_iter().map(|v| v * scale).collect();
    let (x, w, dy) = (device.upload_f32(&x_host)?, device.upload_f32(&w_host)?, device.upload_f32(&dy_host)?);
    let mut dx = device.allocate_f32(rows * input)?;
    let mut dw = device.allocate_f32(output * input)?;
    device.linear_backward_input(&dy, &w, &mut dx, rows, input, output)?;
    device.linear_backward_weights(&dy, &x, &mut dw, rows, input, output)?;
    let (want_dx, want_dw) = linear_bwd(&dy_host, &x_host, &w_host, rows, input, output).map_err(reference_error)?;
    Ok(largest_difference(&device.download_f32(&dx)?, &want_dx)
        .max(largest_difference(&device.download_f32(&dw)?, &want_dw)))
}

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

fn largest_difference(got: &[f32], want: &[f32]) -> f32 {
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

fn median(mut times: Vec<f64>) -> f64 {
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

/// Milliseconds per launch of `launch`, the median over `runs` timed runs.
fn time_launches(
    device: &CudaLlmDevice,
    runs: usize,
    mut launch: impl FnMut() -> Result<(), ComputeError>,
) -> Result<f64, ComputeError> {
    launch()?; // warm-up
    let mut times = Vec::with_capacity(runs.max(1));
    for _ in 0..runs.max(1) {
        device.synchronize()?;
        let start = Instant::now();
        for _ in 0..LAUNCHES_PER_RUN {
            launch()?;
        }
        device.synchronize()?;
        times.push(start.elapsed().as_secs_f64() * 1000.0 / LAUNCHES_PER_RUN as f64);
    }
    Ok(median(times))
}

fn bench_linear(device: &CudaLlmDevice, case: GemmCase, runs: usize) -> Result<BenchResult, ComputeError> {
    let x_host = pattern(case.rows * case.input, 1);
    let w_host = pattern(case.output * case.input, 2);
    let x = device.upload_f32(&x_host)?;
    let w = device.upload_f32(&w_host)?;
    let mut y = device.allocate_f32(case.rows * case.output)?;
    device.linear_forward(&x, &w, &mut y, case.rows, case.input, case.output)?;
    let checked = CHECKED_ROWS.min(case.rows);
    let want = linear_fwd(&x_host[..checked * case.input], &w_host, checked, case.input, case.output)
        .map_err(reference_error)?;
    let got = device.download_f32(&y)?;
    let error = largest_difference(&got[..checked * case.output], &want).max(backward_error(device, case)?);
    let median_ms =
        time_launches(device, runs, || device.linear_forward(&x, &w, &mut y, case.rows, case.input, case.output))?;
    let flops = 2.0 * (case.rows * case.input * case.output) as f64;
    let shape = [case.rows, case.input, case.output];
    Ok(result(device, "linear_fwd", device.variant(), &shape, flops, median_ms, error))
}

/// Forward and backward of one attention shape, each against the reference.
fn bench_attention(device: &CudaLlmDevice, case: AttentionCase, runs: usize) -> Result<[BenchResult; 2], ComputeError> {
    let AttentionCase { rows, heads, kv_heads, head_dim, window } = case;
    let band = band_width(rows, window);
    let q_host = pattern(rows * heads * head_dim, 3);
    let k_host = pattern(rows * kv_heads * head_dim, 4);
    let v_host = pattern(rows * kv_heads * head_dim, 5);
    let dout_host = pattern(rows * heads * head_dim, 6);
    let (q, k, v) = (device.upload_f32(&q_host)?, device.upload_f32(&k_host)?, device.upload_f32(&v_host)?);
    let dout = device.upload_f32(&dout_host)?;
    let mut out = device.allocate_f32(q_host.len())?;
    let mut probs = device.allocate_f32(heads * rows * band)?;
    let mut dq = device.allocate_f32(q_host.len())?;
    let mut dk = device.allocate_f32(k_host.len())?;
    let mut dv = device.allocate_f32(v_host.len())?;

    device.attention_forward(&q, &k, &v, &mut out, &mut probs, rows, heads, kv_heads, head_dim, band)?;
    let shape = AttentionShape { t_len: rows, window, layout: HeadLayout { heads, kv_heads, head_dim } };
    let (want_out, want_probs) = attention_fwd(&q_host, &k_host, &v_host, shape).map_err(reference_error)?;
    let forward_error = largest_difference(&device.download_f32(&out)?, &want_out);

    device.zero(&mut dk, k_host.len())?;
    device.zero(&mut dv, v_host.len())?;
    device.attention_backward(
        &dout, &q, &k, &v, &probs, &mut dq, &mut dk, &mut dv, rows, heads, kv_heads, head_dim, band,
    )?;
    let AttentionGrad { dq: want_dq, dk: want_dk, dv: want_dv } =
        attention_bwd(&dout_host, &q_host, &k_host, &v_host, &want_probs, shape).map_err(reference_error)?;
    let backward_error = largest_difference(&device.download_f32(&dq)?, &want_dq)
        .max(largest_difference(&device.download_f32(&dk)?, &want_dk))
        .max(largest_difference(&device.download_f32(&dv)?, &want_dv));

    let forward_ms = time_launches(device, runs, || {
        device.attention_forward(&q, &k, &v, &mut out, &mut probs, rows, heads, kv_heads, head_dim, band)
    })?;
    let backward_ms = time_launches(device, runs, || {
        device.attention_backward(
            &dout, &q, &k, &v, &probs, &mut dq, &mut dk, &mut dv, rows, heads, kv_heads, head_dim, band,
        )
    })?;
    let shape = [rows, heads, kv_heads, head_dim, window];
    // Nominal multiply-adds: scores and weighted values, and about twice that
    // for the gradients.
    let flops = 4.0 * (rows * heads * band * head_dim) as f64;
    Ok([
        result(device, "attention_fwd", "default", &shape, flops, forward_ms, forward_error),
        result(device, "attention_bwd", "default", &shape, 2.0 * flops, backward_ms, backward_error),
    ])
}

/// Every matrix-multiply option of this card's class on each GEMM case (and
/// cuBLAS where its library loads), and attention on each attention case,
/// `runs` timed runs each. `progress` is told how many measurements are done
/// of how many, and what comes next.
pub fn bench_device(
    ordinal: u32,
    gemm: &[GemmCase],
    attention: &[AttentionCase],
    runs: usize,
    progress: &mut dyn FnMut(usize, usize, &str),
) -> Result<Vec<BenchResult>, ComputeError> {
    let runtime = CudaRuntime::new(ordinal)?;
    let mut ids = variant_ids(runtime.class()?);
    if CublasGemm::new(&runtime)?.is_some() {
        ids.push(CUBLAS);
    }
    let total = ids.len() * gemm.len() + attention.len();
    let mut done = 0;
    let mut out = Vec::new();
    for id in ids {
        let device = CudaLlmDevice::with_variant(ordinal, id)?;
        for &case in gemm {
            progress(done, total, &format!("linear_fwd {id} {}x{}x{}", case.rows, case.input, case.output));
            out.push(bench_linear(&device, case, runs)?);
            done += 1;
        }
    }
    let device = CudaLlmDevice::new(ordinal)?;
    for &case in attention {
        if case.head_dim > MAX_HEAD_DIM {
            return Err(ComputeError::Unsupported(format!("head dimension {} is past {MAX_HEAD_DIM}", case.head_dim)));
        }
        progress(
            done,
            total,
            &format!("attention t{} h{}/{} d{}", case.rows, case.heads, case.kv_heads, case.head_dim),
        );
        out.extend(bench_attention(&device, case, runs)?);
        done += 1;
    }
    progress(total, total, "");
    Ok(out)
}

/// A reference op's error as the device error.
fn reference_error(error: impl std::fmt::Display) -> ComputeError {
    ComputeError::Unsupported(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_difference_check_sees_a_wrong_result() {
        assert_eq!(largest_difference(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert!(largest_difference(&[1.0, 2.5], &[1.0, 2.0]) > 0.4);
        assert_eq!(median(vec![3.0, 1.0, 2.0]), 2.0);
    }

    /// Needs a CUDA card: `cargo test -p llm-cuda -- --ignored bench_runs`.
    #[test]
    #[ignore = "requires an NVIDIA CUDA device and driver"]
    fn bench_runs_every_kernel_and_each_matches_the_reference() {
        let gemm = [GemmCase { rows: 256, input: 128, output: 192 }];
        let attention = [AttentionCase { rows: 64, heads: 4, kv_heads: 2, head_dim: 32, window: 32 }];
        let timings = bench_device(0, &gemm, &attention, 3, &mut |_, _, _| {}).unwrap();
        assert!(
            timings.iter().any(|t| t.benchmark == "attention_bwd")
                && timings.iter().any(|t| t.benchmark == "linear_fwd")
        );
        for t in timings {
            t.validate().unwrap();
            assert!(t.within(llm_core::bench::MATCH_TOLERANCE), "{} {} off", t.benchmark, t.option);
        }
    }
}

//! CPU reference benchmarks, in the one result shape every backend's
//! benchmark fills (hmmly-compute's [`BenchResult`]).
//!
//! A benchmark here is a name, a unit of work and a closure; the clock is
//! passed in so the same code runs natively (`Instant`) and in the browser
//! (`performance.now`), neither of which this crate may assume. Nothing
//! runs unless a caller asks.

use crate::ops::{attention_fwd, linear_fwd, AttentionShape, HeadLayout};
use crate::rng::Rng;
use crate::tokenizer::{self, Tokenizer};

pub use hmmly_compute::{BenchResult, ComputeBackend, DeviceInfo, Throughput};

/// Largest difference from the reference an option may show and still be
/// chosen.
pub const MATCH_TOLERANCE: f64 = 1e-2;

/// `results` as the JSON rows the page and the server both read: each
/// result's own fields, plus `selected` where the caller marked it.
pub fn rows(results: &[BenchResult], selected: &[bool]) -> serde_json::Value {
    let rows = results.iter().enumerate().map(|(i, result)| {
        let mut row = serde_json::to_value(result).expect("a benchmark result serializes");
        row["selected"] = selected.get(i).copied().unwrap_or(false).into();
        row
    });
    serde_json::Value::Array(rows.collect())
}

/// Milliseconds from any monotonic clock.
pub type Clock<'a> = &'a mut dyn FnMut() -> f64;

fn median_ms(clock: Clock, runs: usize, mut work: impl FnMut()) -> f64 {
    work(); // warm-up, not timed
    let mut times: Vec<f64> = (0..runs)
        .map(|_| {
            let start = clock();
            work();
            clock() - start
        })
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

fn noise(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32() - 0.5).collect()
}

fn case(benchmark: &str, shape: &[usize], throughput: Throughput, ms: f64) -> BenchResult {
    BenchResult {
        benchmark: benchmark.into(),
        option: "default".into(),
        device: DeviceInfo { backend: ComputeBackend::Cpu, ordinal: 0, name: "cpu".into(), total_memory_bytes: None },
        gpu_class: None,
        shape: shape.iter().map(|&d| d as u64).collect(),
        median_ms: ms,
        throughput,
        parity_error: None,
    }
}

/// `work` units (flops or bytes) done in `ms`, in billions per second.
fn billions_per_second(work: f64, ms: f64) -> f64 {
    work / 1e9 / (ms.max(1e-9) / 1000.0)
}

/// The CPU cases: dense matmul, attention, tokenizer encode and train.
/// Sized to finish in about a second on a laptop core.
pub fn run_cpu(clock: Clock) -> Vec<BenchResult> {
    let mut rng = Rng::seed_from_u64(7);
    let mut out = Vec::new();

    let (rows, k, n) = (128, 256, 256);
    let (x, w) = (noise(&mut rng, rows * k), noise(&mut rng, n * k));
    let ms = median_ms(clock, 5, || {
        std::hint::black_box(linear_fwd(&x, &w, rows, k, n).expect("bench shapes are valid"));
    });
    let gflops = Throughput::Gflops(billions_per_second(2.0 * (rows * k * n) as f64, ms));
    out.push(case("linear_fwd", &[rows, k, n], gflops, ms));

    let (t, heads, kv, hd, window) = (128, 4, 2, 32, 64);
    let q = noise(&mut rng, t * heads * hd);
    let (kk, v) = (noise(&mut rng, t * kv * hd), noise(&mut rng, t * kv * hd));
    let shape = AttentionShape { t_len: t, window, layout: HeadLayout { heads, kv_heads: kv, head_dim: hd } };
    let ms = median_ms(clock, 5, || {
        std::hint::black_box(attention_fwd(&q, &kk, &v, shape).expect("bench shapes are valid"));
    });
    let flops = 4.0 * (t * heads * window * hd) as f64;
    out.push(case(
        "attention_fwd",
        &[t, heads, kv, hd, window],
        Throughput::Gflops(billions_per_second(flops, ms)),
        ms,
    ));

    let words = ["the", "story", "of", "a", "quiet", "house", "INT.", "night", "and", "rain"];
    let text: String = (0..60000)
        .map(|_| format!("{} ", words[rng.gen_range(words.len()).expect("the word list is not empty")]))
        .collect();
    let options = tokenizer::TrainOptions { kind: tokenizer::TokenizerKind::Bpe, vocab_size: 1000 };
    let tok = Tokenizer::train(&[&text], options, &mut |_| {}).expect("the bench vocabulary is within bounds");
    let ms = median_ms(clock, 3, || {
        std::hint::black_box(tokenizer::encode(&tok, &text));
    });
    let speed = |ms| Throughput::GigabytesPerSecond(billions_per_second(text.len() as f64, ms));
    out.push(case("tokenizer_encode", &[text.len()], speed(ms), ms));
    let ms = median_ms(clock, 1, || {
        std::hint::black_box(
            Tokenizer::train(&[&text], options, &mut |_| {}).expect("the bench vocabulary is within bounds"),
        );
    });
    out.push(case("tokenizer_train", &[text.len()], speed(ms), ms));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cpu_case_is_a_valid_result() {
        let start = std::time::Instant::now();
        let mut clock = || start.elapsed().as_secs_f64() * 1000.0;
        let results = run_cpu(&mut clock);
        assert_eq!(results.len(), 4);
        for r in &results {
            r.validate().unwrap_or_else(|e| panic!("{}: {e}", r.benchmark));
        }
        let json = rows(&results, &[true]);
        assert_eq!(json[0]["benchmark"], "linear_fwd");
        assert_eq!((&json[0]["selected"], &json[1]["selected"]), (&true.into(), &false.into()));
    }
}

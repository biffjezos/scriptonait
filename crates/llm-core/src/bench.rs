//! CPU reference benchmarks, in one shape every backend's benchmark fills.
//!
//! A benchmark here is a name, a unit of work and a closure; the clock is
//! passed in so the same code runs natively (`Instant`) and in the browser
//! (`performance.now`), neither of which this crate may assume. Nothing
//! runs unless a caller asks.

use crate::ops::{attention_fwd, linear_fwd};
use crate::rng::Rng;
use crate::tokenizer::Tokenizer;

/// One measured case: `rate` is `work / median seconds` in `unit`.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchResult {
    pub id: &'static str,
    pub median_ms: f64,
    pub rate: f64,
    pub unit: &'static str,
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

fn case(id: &'static str, unit: &'static str, work: f64, ms: f64) -> BenchResult {
    BenchResult { id, median_ms: ms, rate: work / (ms.max(1e-9) / 1000.0), unit }
}

/// The CPU cases: dense matmul, attention, tokenizer encode and train.
/// Sized to finish in about a second on a laptop core.
pub fn run_cpu(clock: Clock) -> Vec<BenchResult> {
    let mut rng = Rng::seed_from_u64(7);
    let mut out = Vec::new();

    let (rows, k, n) = (128, 256, 256);
    let (x, w) = (noise(&mut rng, rows * k), noise(&mut rng, n * k));
    let ms = median_ms(clock, 5, || {
        std::hint::black_box(linear_fwd(&x, &w, rows, k, n));
    });
    out.push(case("linear_fwd", "GFLOP/s", 2.0 * (rows * k * n) as f64 / 1e9, ms));

    let (t, heads, kv, hd, window) = (128, 4, 2, 32, 64);
    let q = noise(&mut rng, t * heads * hd);
    let (kk, v) = (noise(&mut rng, t * kv * hd), noise(&mut rng, t * kv * hd));
    let ms = median_ms(clock, 5, || {
        std::hint::black_box(attention_fwd(&q, &kk, &v, t, heads, kv, hd, window));
    });
    out.push(case("attention_fwd", "rows/s", (t * heads) as f64 / 1e3, ms));

    let words = ["the", "story", "of", "a", "quiet", "house", "INT.", "night", "and", "rain"];
    let text: String = (0..60000).map(|_| format!("{} ", words[rng.gen_range(words.len())])).collect();
    let tok = Tokenizer::train(&[&text], 1000);
    let ms = median_ms(clock, 3, || {
        std::hint::black_box(tok.encode(&text));
    });
    out.push(case("tokenizer_encode", "MB/s", text.len() as f64 / 1e6, ms));
    let ms = median_ms(clock, 1, || {
        std::hint::black_box(Tokenizer::train(&[&text], 1000));
    });
    out.push(case("tokenizer_train", "MB/s", text.len() as f64 / 1e6, ms));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cpu_case_reports_a_positive_rate() {
        let start = std::time::Instant::now();
        let mut clock = || start.elapsed().as_secs_f64() * 1000.0;
        let results = run_cpu(&mut clock);
        assert_eq!(results.len(), 4);
        for r in &results {
            assert!(r.rate > 0.0 && r.rate.is_finite(), "{} gave {}", r.id, r.rate);
            eprintln!("{:18} {:>9.2} ms  {:>10.2} {}", r.id, r.median_ms, r.rate, r.unit);
        }
    }
}

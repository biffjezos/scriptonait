//! CPU reference benchmarks, in one shape every backend's benchmark fills.
//!
//! A benchmark here is a name, a unit of work and a closure; the clock is
//! passed in so the same code runs natively (`Instant`) and in the browser
//! (`performance.now`), neither of which this crate may assume. Nothing
//! runs unless a caller asks.

use crate::ops::{attention_fwd, linear_fwd, AttentionShape, HeadLayout};
use crate::rng::Rng;
use crate::tokenizer;
use hmmly_tokenizer::Tokenizer;

/// One measured case: `rate` is `work / median seconds` in `unit`. The one
/// shape every backend reports in, whichever machine measured it.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchResult {
    /// Where it ran: "cpu", "cuda", "webgpu".
    pub backend: String,
    pub id: String,
    /// The kernel option measured, when the backend has several.
    pub variant: Option<String>,
    /// What was measured, e.g. "128x256x256".
    pub shape: String,
    pub median_ms: f64,
    pub rate: f64,
    pub unit: String,
    /// Largest difference from the reference, where one was checked.
    pub max_error: Option<f32>,
    /// Set by [`mark_selected`]: the option to prefer on this shape.
    pub selected: bool,
}

/// Largest difference from the reference an option may show and still be
/// chosen.
pub const MATCH_TOLERANCE: f32 = 1e-2;
/// A later-listed option replaces the current best only when this much
/// faster, so a choice does not flip between runs on noise.
pub const SWITCH_MARGIN: f64 = 0.98;

/// In each (backend, case, shape) group of options, marks the one to
/// prefer: among those that matched the reference, the earliest listed, unless
/// a later one is at least 2% faster than the best so far.
pub fn mark_selected(results: &mut [BenchResult]) {
    for r in results.iter_mut() {
        r.selected = false;
    }
    let mut best: Vec<(String, usize)> = Vec::new();
    for i in 0..results.len() {
        let r = &results[i];
        if r.variant.is_none() || !r.max_error.is_some_and(|e| e <= MATCH_TOLERANCE) {
            continue;
        }
        let key = format!("{}|{}|{}", r.backend, r.id, r.shape);
        match best.iter_mut().find(|(k, _)| *k == key) {
            None => best.push((key, i)),
            Some((_, at)) => {
                if r.median_ms < results[*at].median_ms * SWITCH_MARGIN {
                    *at = i;
                }
            }
        }
    }
    for (_, at) in best {
        results[at].selected = true;
    }
}

/// The variant to run for `backend` and case `id`: the one selected on the
/// most shapes, ties going to the lower total time. `None` when no option
/// matched the reference.
pub fn chosen_variant(results: &[BenchResult], backend: &str, id: &str) -> Option<String> {
    let mut tally: Vec<(&str, usize, f64)> = Vec::new();
    for r in results.iter().filter(|r| r.backend == backend && r.id == id) {
        let Some(variant) = r.variant.as_deref() else { continue };
        match tally.iter_mut().find(|(v, _, _)| *v == variant) {
            Some(t) => {
                t.1 += usize::from(r.selected);
                t.2 += r.median_ms;
            }
            None => tally.push((variant, usize::from(r.selected), r.median_ms)),
        }
    }
    tally.retain(|t| t.1 > 0);
    tally.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.total_cmp(&b.2)));
    tally.first().map(|t| t.0.to_string())
}

/// `results` as a JSON array, the form the page and the server both read.
pub fn to_json(results: &[BenchResult]) -> String {
    let rows: Vec<String> = results
        .iter()
        .map(|r| {
            let variant = r.variant.as_deref().map_or("null".to_string(), crate::json::string);
            let error = r.max_error.map_or("null".to_string(), |e| format!("{e}"));
            format!(
                "{{\"backend\":{},\"id\":{},\"variant\":{},\"shape\":{},\"medianMs\":{},\"rate\":{},\"unit\":{},\"maxError\":{},\"selected\":{}}}",
                crate::json::string(&r.backend),
                crate::json::string(&r.id),
                variant,
                crate::json::string(&r.shape),
                r.median_ms,
                r.rate,
                crate::json::string(&r.unit),
                error,
                r.selected
            )
        })
        .collect();
    format!("[{}]", rows.join(","))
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

fn case(id: &str, shape: String, unit: &str, work: f64, ms: f64) -> BenchResult {
    BenchResult {
        backend: "cpu".into(),
        id: id.into(),
        variant: None,
        shape,
        median_ms: ms,
        rate: work / (ms.max(1e-9) / 1000.0),
        unit: unit.into(),
        max_error: None,
        selected: false,
    }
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
    out.push(case("linear_fwd", format!("{rows}x{k}x{n}"), "GFLOP/s", 2.0 * (rows * k * n) as f64 / 1e9, ms));

    let (t, heads, kv, hd, window) = (128, 4, 2, 32, 64);
    let q = noise(&mut rng, t * heads * hd);
    let (kk, v) = (noise(&mut rng, t * kv * hd), noise(&mut rng, t * kv * hd));
    let shape = AttentionShape { t_len: t, window, layout: HeadLayout { heads, kv_heads: kv, head_dim: hd } };
    let ms = median_ms(clock, 5, || {
        std::hint::black_box(attention_fwd(&q, &kk, &v, shape).expect("bench shapes are valid"));
    });
    out.push(case("attention_fwd", format!("t{t} h{heads} d{hd} w{window}"), "rows/s", (t * heads) as f64 / 1e3, ms));

    let words = ["the", "story", "of", "a", "quiet", "house", "INT.", "night", "and", "rain"];
    let text: String = (0..60000)
        .map(|_| format!("{} ", words[rng.gen_range(words.len()).expect("the word list is not empty")]))
        .collect();
    let options = hmmly_tokenizer::TrainOptions { kind: hmmly_tokenizer::TokenizerKind::Bpe, vocab_size: 1000 };
    let tok = Tokenizer::train(&[&text], options, &mut |_| {}).expect("the bench vocabulary is within bounds");
    let ms = median_ms(clock, 3, || {
        std::hint::black_box(tokenizer::encode(&tok, &text));
    });
    out.push(case("tokenizer_encode", format!("{} bytes", text.len()), "MB/s", text.len() as f64 / 1e6, ms));
    let ms = median_ms(clock, 1, || {
        std::hint::black_box(
            Tokenizer::train(&[&text], options, &mut |_| {}).expect("the bench vocabulary is within bounds"),
        );
    });
    out.push(case("tokenizer_train", format!("{} bytes", text.len()), "MB/s", text.len() as f64 / 1e6, ms));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(variant: &str, shape: &str, ms: f64, error: f32) -> BenchResult {
        BenchResult {
            backend: "cuda".into(),
            id: "linear_fwd".into(),
            variant: Some(variant.into()),
            shape: shape.into(),
            median_ms: ms,
            rate: 1.0,
            unit: "GFLOP/s".into(),
            max_error: Some(error),
            selected: false,
        }
    }

    #[test]
    fn selection_prefers_the_earlier_option_within_two_percent_and_never_a_wrong_one() {
        let mut rows = vec![
            result("a", "s1", 10.0, 0.0),
            result("b", "s1", 9.9, 0.0), // 1% faster: not enough to switch
            result("c", "s1", 5.0, 0.5), // faster but wrong
            result("a", "s2", 10.0, 0.0),
            result("b", "s2", 9.0, 0.0), // 10% faster: switches
        ];
        mark_selected(&mut rows);
        let picked: Vec<_> =
            rows.iter().filter(|r| r.selected).map(|r| (r.variant.clone().unwrap(), r.shape.clone())).collect();
        assert_eq!(picked, [("a".to_string(), "s1".to_string()), ("b".to_string(), "s2".to_string())]);
        // One shape each; the total time breaks the tie.
        assert_eq!(chosen_variant(&rows, "cuda", "linear_fwd").as_deref(), Some("b"));
        assert_eq!(chosen_variant(&rows, "cuda", "attention_fwd"), None);
        let mut nan = vec![result("a", "s", 1.0, f32::NAN)];
        mark_selected(&mut nan);
        assert!(!nan[0].selected, "a NaN error does not match");
    }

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
        let json = to_json(&results);
        assert!(json.starts_with("[{\"backend\":\"cpu\"") && json.contains("\"variant\":null"));
        assert_eq!(json.matches("\"id\"").count(), results.len());
    }
}

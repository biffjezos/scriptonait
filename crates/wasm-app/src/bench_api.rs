//! The CPU benchmark, for the page's Benchmark tab. The cases themselves
//! are `hmmly-ml-llm`'s; this only supplies the browser's clock and returns
//! the same JSON the server does.

use wasm_bindgen::prelude::*;

use crate::performance_now;

/// Runs the CPU cases on this thread and returns them as a JSON array.
#[wasm_bindgen]
pub fn bench_cpu() -> String {
    let mut clock = performance_now;
    hmmly_compute::to_json(&hmmly_ml_llm::bench::run_cpu(&mut clock))
}

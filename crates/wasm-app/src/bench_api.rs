//! The CPU benchmark, for the page's Benchmark tab. The cases themselves
//! live in `llm_core::bench`; this only supplies the browser's clock and
//! returns the same JSON the server does.

use wasm_bindgen::prelude::*;

#[wasm_bindgen]
extern "C" {
    /// `performance.now()`: milliseconds, fractional, monotonic. Present
    /// on the page and in a worker alike.
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn performance_now() -> f64;
}

/// Runs the CPU cases on this thread and returns them as a JSON array.
#[wasm_bindgen]
pub fn bench_cpu() -> String {
    let mut clock = performance_now;
    llm_core::bench::rows(&llm_core::bench::run_cpu(&mut clock), &[]).to_string()
}

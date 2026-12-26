//! What a browser tab holds, and what a shape wastes on the GPU kernels.

use hmmly_ml_llm::config::{ConfigError, ModelConfig};

/// Ceiling on a model's memory in a browser tab. wasm32 tops out at a 4 GiB
/// linear heap and browsers refuse to grow one anywhere near that, so a shape
/// past this allocates until the tab dies.
pub const MAX_TRAINING_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Refuses a shape whose training memory is past the browser tab's limit.
pub fn check_fits_browser(config: &ModelConfig) -> Result<(), ConfigError> {
    config.check_memory(MAX_TRAINING_BYTES)
}

/// Whether the weights alone fit the browser tab's limit: what loading a model
/// to write with needs.
pub fn check_generates_in_browser(config: &ModelConfig) -> Result<(), ConfigError> {
    let bytes = config.memory_bytes(false);
    if bytes > MAX_TRAINING_BYTES {
        return Err(ConfigError::TooLarge { training_bytes: bytes, limit: MAX_TRAINING_BYTES });
    }
    Ok(())
}

/// The shape's own rules and the browser tab's limit.
pub fn validate_for_browser(config: &ModelConfig) -> Result<(), ConfigError> {
    config.validate()?;
    check_fits_browser(config)
}

/// The GPU matrix product's tile, `TILE` in `hmmly-ml-ops`' `matmul.wgsl`.
const GPU_TILE_SIZE: usize = 64;

/// How much work the tiled matmul kernels dispatch for this shape,
/// as a multiple of the arithmetic the shape actually needs.
///
/// The kernels compute a 64x64 block of output per workgroup (see
/// `matmul.wgsl`), so a dimension that is not a multiple of
/// 64 still costs a whole extra tile of mostly-idle threads. Both
/// dimensions count and they multiply: the token count is the row
/// dimension of every matmul in a step and the hidden size is the
/// column dimension, so a shape off the grid on both pays the waste
/// twice. 516 x 516 dispatches 9 x 9 tiles where 8.06 x 8.06 of work
/// exists — 1.19, against 1.01 for 512 x 512.
///
/// Returns 1.0 for a shape that fits the grid exactly. Nothing
/// rejects a shape that does not; this is a few percent of every
/// step forever, and worth being able to see before committing a
/// run to it.
pub fn tile_efficiency(config: &ModelConfig) -> f64 {
    let tiles = |n: usize| n.div_ceil(GPU_TILE_SIZE) * GPU_TILE_SIZE;
    let (h, kv, ffn, t) = (config.hidden_dim, config.kv_dim(), config.ffn_dim(), config.context_len);
    let v = config.vocab_size;
    let layers = config.num_layers;
    // (contraction, output width, how many a step runs). The
    // contraction dimension is walked in slabs and does not pay tile
    // padding, so only rows and columns count here.
    let shapes = [
        (h, h, 2 * layers),                                        // Wq, Wo
        (h, kv, 2 * layers),                                       // Wk, Wv
        (h, ffn, (config.activation.ffn_matrices() - 1) * layers), // Wgate, Wup
        (ffn, h, layers),                                          // Wdown
        (h, v, 1),                                                 // the tied output head
    ];
    let mut needed = 0.0f64;
    let mut dispatched = 0.0f64;
    for (k, n, times) in shapes {
        // In f64 before multiplying: the usize product wraps on wasm32.
        let work = |rows: usize, cols: usize| rows as f64 * k as f64 * cols as f64 * times as f64;
        needed += work(t, n);
        dispatched += work(tiles(t), tiles(n));
    }
    if needed == 0.0 {
        1.0
    } else {
        dispatched / needed
    }
}

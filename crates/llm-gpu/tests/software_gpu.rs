//! The GPU kernels, run for real and checked against `llm-core`'s
//! gradient-checked CPU reference.
//!
//! These need a Vulkan (or Metal, DX12) adapter. A software one is enough:
//! Mesa's lavapipe (`mesa-vulkan-drivers`) runs every kernel on the CPU, so
//! the whole suite works on a machine with no GPU, slowly. With no adapter at
//! all the tests skip, unless `LLM_GPU_REQUIRE_ADAPTER` is set (CI sets it), in
//! which case a missing adapter fails them.

use llm_core::config::{Activation, LayerSharing, ModelConfig};
use llm_core::model::{forward, ModelWeights};
use llm_core::ops::cross_entropy;
use llm_core::rng::Rng;
use llm_gpu::{supports_training, GpuContext, GpuModel, GpuTrainer};

/// Opens a device, or explains why the test is being skipped.
fn device() -> Option<GpuContext> {
    match pollster::block_on(GpuContext::new()) {
        Ok(ctx) => {
            eprintln!("adapter: {}", ctx.adapter_summary);
            Some(ctx)
        }
        Err(err) if std::env::var_os("LLM_GPU_REQUIRE_ADAPTER").is_some() => {
            panic!("no GPU adapter, and LLM_GPU_REQUIRE_ADAPTER is set: {err}")
        }
        Err(err) => {
            eprintln!("skipped, no GPU adapter: {err}");
            None
        }
    }
}

/// Small enough for a software adapter, with fewer key/value heads than
/// query heads so grouped-query attention is covered.
fn tiny() -> ModelConfig {
    ModelConfig {
        num_layers: 2,
        hidden_dim: 32,
        num_heads: 4,
        num_kv_heads: 2,
        context_len: 16,
        local_window: 8,
        ..ModelConfig::default()
    }
}

fn shared_layers() -> ModelConfig {
    ModelConfig { num_layers: 4, layer_sharing: LayerSharing::UniformGroups { unique_layers: 2 }, ..tiny() }
}

fn recurrent_core() -> ModelConfig {
    ModelConfig {
        num_layers: 5,
        layer_sharing: LayerSharing::RecurrentCore {
            prelude_layers: 1,
            coda_layers: 1,
            core_loop_min: 1,
            core_loop_max: 3,
        },
        ..tiny()
    }
}

/// Every config here, by name, for the checks that must hold for all of them.
fn configs() -> Vec<(&'static str, ModelConfig)> {
    let mut out = vec![("plain", tiny()), ("shared layers", shared_layers()), ("recurrent core", recurrent_core())];
    out.push(("geglu", ModelConfig { activation: Activation::GeGlu, ..tiny() }));
    out.push(("squared relu", ModelConfig { activation: Activation::SquaredRelu, ..tiny() }));
    out
}

/// `len` random byte-level token ids.
fn tokens(seed: u64, len: usize) -> Vec<u32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..len).map(|_| rng.gen_range(256).expect("256 is positive") as u32).collect()
}

/// A sequence and its next-token targets, one step ahead.
fn sequence(seed: u64, t_len: usize) -> (Vec<u32>, Vec<u32>) {
    let all = tokens(seed, t_len + 1);
    (all[..t_len].to_vec(), all[1..].to_vec())
}

fn cpu_loss(weights: &ModelWeights, config: &ModelConfig, inputs: &[u32], targets: &[u32]) -> f32 {
    let layout = config.layer_layout(None);
    let (logits, _) = forward(weights, config, inputs, &layout).unwrap();
    cross_entropy(&logits, targets, inputs.len(), config.vocab_size()).unwrap().0
}

#[test]
fn forward_logits_match_the_cpu() {
    let Some(ctx) = device() else { return };
    for (name, config) in configs() {
        assert!(supports_training(&config), "{name}: the GPU trainer should support this shape");
        let weights = ModelWeights::init(&config, 1);
        let t_len = config.context_len;
        let mut trainer = GpuTrainer::new(&ctx, &config, &weights, t_len).unwrap();
        let worst = pollster::block_on(trainer.debug_compare_forward(&ctx, &tokens(2, t_len))).unwrap();
        assert!(worst < 1e-2, "{name}: GPU and CPU logits differ by {worst}");
    }
}

#[test]
fn eval_loss_matches_the_cpu() {
    let Some(ctx) = device() else { return };
    for (name, config) in configs() {
        let weights = ModelWeights::init(&config, 3);
        let t_len = config.context_len;
        let (inputs, targets) = sequence(4, t_len);
        let mut trainer = GpuTrainer::new(&ctx, &config, &weights, t_len).unwrap();
        let gpu = pollster::block_on(trainer.eval_loss(&ctx, &inputs, &targets)).unwrap();
        let cpu = cpu_loss(&weights, &config, &inputs, &targets);
        assert!((gpu - cpu).abs() < 1e-3, "{name}: GPU loss {gpu} vs CPU loss {cpu}");
    }
}

#[test]
fn a_step_reports_the_loss_the_cpu_computes() {
    let Some(ctx) = device() else { return };
    let config = tiny();
    let weights = ModelWeights::init(&config, 5);
    let t_len = config.context_len;
    let (inputs, targets) = sequence(6, t_len);
    let mut trainer = GpuTrainer::new(&ctx, &config, &weights, t_len).unwrap();
    let report = pollster::block_on(trainer.train_step(&ctx, &inputs, &targets, 1e-3, 0.0, 1.0, None)).unwrap();
    let cpu = cpu_loss(&weights, &config, &inputs, &targets);
    assert!((report.loss - cpu).abs() < 1e-3, "step loss {} vs CPU loss {cpu}", report.loss);
    assert!(report.grad_norm.is_finite() && report.grad_norm > 0.0, "grad norm {}", report.grad_norm);
}

#[test]
fn training_learns_a_fixed_batch() {
    let Some(ctx) = device() else { return };
    for (name, config) in configs() {
        let weights = ModelWeights::init(&config, 7);
        let t_len = config.context_len;
        let (inputs, targets) = sequence(8, t_len);
        let mut trainer = GpuTrainer::new(&ctx, &config, &weights, t_len).unwrap();
        let mut first = f32::NAN;
        let mut last = f32::NAN;
        for step in 0..40 {
            let core_loops = config.sample_core_loops(&mut Rng::seed_from_u64(step));
            let report =
                pollster::block_on(trainer.train_step(&ctx, &inputs, &targets, 3e-3, 0.0, 1.0, core_loops)).unwrap();
            assert!(report.loss.is_finite(), "{name}: loss went non-finite at step {step}");
            if step == 0 {
                first = report.loss;
            }
            last = report.loss;
        }
        assert!(last < first * 0.7, "{name}: loss went {first} -> {last}, expected a clear fall");
    }
}

#[test]
fn trained_weights_come_back_and_agree_with_the_gpu_loss() {
    let Some(ctx) = device() else { return };
    let config = tiny();
    let weights = ModelWeights::init(&config, 9);
    let t_len = config.context_len;
    let (inputs, targets) = sequence(10, t_len);
    let mut trainer = GpuTrainer::new(&ctx, &config, &weights, t_len).unwrap();
    for _ in 0..5 {
        pollster::block_on(trainer.train_step(&ctx, &inputs, &targets, 3e-3, 0.0, 1.0, None)).unwrap();
    }
    let gpu = pollster::block_on(trainer.eval_loss(&ctx, &inputs, &targets)).unwrap();
    let downloaded = pollster::block_on(trainer.download_weights(&ctx)).unwrap();
    let cpu = cpu_loss(&downloaded, &config, &inputs, &targets);
    assert!((gpu - cpu).abs() < 1e-3, "GPU loss {gpu} vs the CPU's loss on the downloaded weights {cpu}");
}

#[test]
fn decode_steps_match_the_cpu() {
    let Some(ctx) = device() else { return };
    let config = tiny();
    let weights = ModelWeights::init(&config, 11);
    let mut model = GpuModel::upload(&ctx, &weights, &config).unwrap();
    let prompt = tokens(12, 6);
    let worst = pollster::block_on(model.debug_compare_step(&ctx, &weights, &prompt, 65)).unwrap();
    assert!(worst < 1e-2, "GPU and CPU decode logits differ by {worst}");
}

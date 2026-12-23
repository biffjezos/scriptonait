//! Native CUDA device adapter and first LLM training kernels.
//!
//! This is an incremental extraction boundary: the CUDA context, NVRTC
//! compilation and stream/buffer lifecycle follow Fahrstuhlmusik's proven
//! cudarc setup. Kernels here are LLM-specific and are not shared with the
//! audio model. The current wgpu trainer is not silently selected as a
//! CUDA fallback; the server integration must switch only when the full
//! LLM forward/backward kernel set has been ported and parity-tested.

pub mod bench;

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use hmmly_compute::{ComputeDevice, ComputeError, DeviceInfo};
use hmmly_compute_cpu::{MatmulShape, Transpose};
use hmmly_compute_cublas::CublasGemm;
use hmmly_compute_cuda::{CudaRuntime, GpuClass, KernelOption, KernelSources, SourceFile};
use llm_core::bench::BenchResult;
use llm_core::config::Activation;

macro_rules! kernel_file {
    ($name:literal) => {
        SourceFile { name: $name, text: include_str!(concat!("kernels/", $name)) }
    };
}

/// The name of the kernel class of card `ordinal`, as a stored choice records it.
pub fn class_name(ordinal: u32) -> Result<&'static str, ComputeError> {
    Ok(CudaRuntime::new(ordinal)?.class()?.name())
}

/// `LLM_MAX_HEAD_DIM` in attention.cuh; a test keeps the two equal.
/// The kernel's id for `activation`: its position in `Activation::ALL`,
/// which `elementwise.cuh` names `LLM_ACT_*`.
fn activation_kind(activation: Activation) -> i32 {
    Activation::ALL.iter().position(|a| *a == activation).map_or(0, |i| i as i32)
}

pub const MAX_HEAD_DIM: usize = 256;

const HEADERS: &[SourceFile] = &[
    kernel_file!("common.cuh"),
    kernel_file!("elementwise.cuh"),
    kernel_file!("embedding.cuh"),
    kernel_file!("rmsnorm.cuh"),
    kernel_file!("rope.cuh"),
    kernel_file!("attention.cuh"),
    kernel_file!("loss.cuh"),
    kernel_file!("matmul_common.cuh"),
    kernel_file!("matmul_tiled.cuh"),
    kernel_file!("matmul_async.cuh"),
];

/// One entry file per GPU class; each includes the shared headers and the
/// matrix-multiply flavour that suits its generation. This is what a device
/// uses until a benchmark has chosen something else for it.
pub const KERNEL_SOURCES: KernelSources = KernelSources {
    entries: &[
        (GpuClass::Pascal, kernel_file!("pascal.cu")),
        (GpuClass::Volta, kernel_file!("volta.cu")),
        (GpuClass::Turing, kernel_file!("turing.cu")),
        (GpuClass::Ampere, kernel_file!("ampere.cu")),
        (GpuClass::Ada, kernel_file!("ada.cu")),
        (GpuClass::Hopper, kernel_file!("hopper.cu")),
        (GpuClass::Blackwell, kernel_file!("blackwell.cu")),
    ],
    options: OPTIONS,
    headers: HEADERS,
};

/// A class's own entry file, listed as an option so it is measured and can be
/// chosen like any other. A test checks the id against the file's tile.
macro_rules! entry_option {
    ($class:expr, $id:literal, $file:literal) => {
        KernelOption { id: $id, class: $class, entry: kernel_file!($file) }
    };
}

/// An entry file written from its tile, so an option is one line of the
/// table below and not a file of its own. `tiled` or `async` names the
/// matrix-multiply header: plain shared-memory loads, or asynchronous
/// copies (sm_80 and newer).
macro_rules! tile_option {
    ($class:expr, $bm:literal, $bn:literal, $tm:literal, $tn:literal, $bk:literal, tiled) => {
        tile_option!(@ $class, $bm, $bn, $tm, $tn, $bk, "tiled", "")
    };
    ($class:expr, $bm:literal, $bn:literal, $tm:literal, $tn:literal, $bk:literal, async) => {
        tile_option!(@ $class, $bm, $bn, $tm, $tn, $bk, "async", "_async")
    };
    (@ $class:expr, $bm:literal, $bn:literal, $tm:literal, $tn:literal, $bk:literal, $header:literal, $suffix:literal) => {
        KernelOption {
            id: concat!("tile_", $bm, "x", $bn, "_", $tm, "x", $tn, "_bk", $bk, $suffix),
            class: $class,
            entry: SourceFile {
                name: concat!("tile_", $bm, "x", $bn, "_", $tm, "x", $tn, "_bk", $bk, ".cu"),
                text: concat!(
                    "#define LLM_BM ",
                    $bm,
                    "\n#define LLM_BN ",
                    $bn,
                    "\n#define LLM_BK ",
                    $bk,
                    "\n#define LLM_TM ",
                    $tm,
                    "\n#define LLM_TN ",
                    $tn,
                    "\n#include \"common.cuh\"\n#include \"matmul_",
                    $header,
                    ".cuh\"\n"
                ),
            },
        }
    };
}

/// What each class may run: its entry file's tile first, then alternatives.
/// Every one is the same kernel with a different tile, within 48 KB of static
/// shared memory (a test checks it); the Benchmark tab says which is fastest
/// on a given card.
const OPTIONS: &[KernelOption] = &[
    entry_option!(GpuClass::Pascal, "tile_64x64_4x4_bk8", "pascal.cu"),
    entry_option!(GpuClass::Volta, "tile_128x64_8x4_bk8", "volta.cu"),
    entry_option!(GpuClass::Turing, "tile_64x64_4x4_bk8", "turing.cu"),
    entry_option!(GpuClass::Ampere, "tile_128x64_8x4_bk8_async", "ampere.cu"),
    entry_option!(GpuClass::Ada, "tile_128x128_8x8_bk8_async", "ada.cu"),
    entry_option!(GpuClass::Hopper, "tile_128x128_8x8_bk16_async", "hopper.cu"),
    entry_option!(GpuClass::Blackwell, "tile_128x128_8x8_bk16_async", "blackwell.cu"),
    tile_option!(GpuClass::Pascal, 128, 64, 8, 4, 8, tiled),
    tile_option!(GpuClass::Pascal, 128, 128, 8, 8, 8, tiled),
    tile_option!(GpuClass::Pascal, 128, 128, 8, 8, 16, tiled),
    tile_option!(GpuClass::Volta, 64, 64, 4, 4, 8, tiled),
    tile_option!(GpuClass::Volta, 128, 128, 8, 8, 8, tiled),
    tile_option!(GpuClass::Volta, 128, 128, 8, 8, 16, tiled),
    tile_option!(GpuClass::Turing, 128, 64, 8, 4, 8, tiled),
    tile_option!(GpuClass::Turing, 128, 128, 8, 8, 8, tiled),
    tile_option!(GpuClass::Ampere, 64, 64, 4, 4, 8, async),
    tile_option!(GpuClass::Ampere, 128, 128, 8, 8, 8, async),
    tile_option!(GpuClass::Ampere, 128, 128, 8, 8, 16, async),
    tile_option!(GpuClass::Ada, 128, 64, 8, 4, 8, async),
    tile_option!(GpuClass::Ada, 128, 128, 8, 8, 16, async),
    tile_option!(GpuClass::Hopper, 128, 64, 8, 4, 8, async),
    tile_option!(GpuClass::Hopper, 128, 128, 8, 8, 8, async),
    tile_option!(GpuClass::Blackwell, 128, 64, 8, 4, 8, async),
    tile_option!(GpuClass::Blackwell, 128, 128, 8, 8, 8, async),
];

/// The option id of cuBLAS: the class's default kernels, with the matrix
/// multiply run by the library.
pub const CUBLAS: &str = hmmly_compute_cublas::OPTION_ID;

/// The kernel options of `class`, its default first.
pub fn variant_ids(class: GpuClass) -> Vec<&'static str> {
    KERNEL_SOURCES.options_for(class).map(|option| option.id).collect()
}

/// The option to run for `benchmark` given what was measured, or `None` when
/// none matched the reference. cuBLAS takes part only where it was measured,
/// which needs its library.
pub fn chosen(class: GpuClass, benchmark: &str, results: &[BenchResult]) -> Result<Option<&'static str>, ComputeError> {
    let measured = results.iter().any(|r| r.benchmark == benchmark && r.option == CUBLAS);
    let external: &[&'static str] = if measured { &[CUBLAS] } else { &[] };
    KERNEL_SOURCES.chosen_option(class, benchmark, external, results, llm_core::bench::MATCH_TOLERANCE)
}

/// For each result, whether it is the option [`chosen`] takes on its shape.
pub fn selected(class: GpuClass, results: &[BenchResult]) -> Result<Vec<bool>, ComputeError> {
    results
        .iter()
        .map(|result| {
            let same: Vec<_> = results
                .iter()
                .filter(|r| r.benchmark == result.benchmark && r.shape == result.shape)
                .cloned()
                .collect();
            Ok(chosen(class, &result.benchmark, &same)? == Some(result.option.as_str()))
        })
        .collect()
}

/// The matrix-multiply tile each entry file defines (`LLM_BM`, `LLM_BN`,
/// `LLM_TM`, `LLM_TN`): what the host needs to size the launch. A test
/// checks this table against the entry files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmTile {
    pub bm: u32,
    pub bn: u32,
    pub tm: u32,
    pub tn: u32,
}

impl GemmTile {
    /// Read from the entry file the kernels are compiled from, so the
    /// launch and the kernel cannot disagree.
    pub fn from_entry(text: &str) -> Result<Self, ComputeError> {
        let define = |name: &str| -> Result<u32, ComputeError> {
            text.lines()
                .find_map(|line| line.strip_prefix(&format!("#define {name} ")))
                .and_then(|value| value.trim().parse().ok())
                .ok_or_else(|| ComputeError::Compilation(format!("the entry file does not define {name}")))
        };
        Ok(Self { bm: define("LLM_BM")?, bn: define("LLM_BN")?, tm: define("LLM_TM")?, tn: define("LLM_TN")? })
    }

    pub fn threads(self) -> u32 {
        (self.bm / self.tm) * (self.bn / self.tn)
    }

    fn launch(self, m: usize, n: usize) -> LaunchConfig {
        LaunchConfig {
            grid_dim: ((n as u32).div_ceil(self.bn), (m as u32).div_ceil(self.bm), 1),
            block_dim: (self.threads(), 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

/// One strided product `C[M, N] (+)= A(m, k) * B(k, n)`; see matmul_common.cuh.
struct Gemm {
    m: usize,
    n: usize,
    k: usize,
    a_strides: (i32, i32),
    b_strides: (i32, i32),
    accumulate: bool,
}

/// The strides of a [`Gemm`] as cuBLAS's transpose flags: an operand whose
/// faster-moving index has stride 1 is stored as written.
fn transposes(g: &Gemm) -> (Transpose, Transpose) {
    let flag = |stride: i32| if stride == 1 { Transpose::No } else { Transpose::Yes };
    // A(m, k) = A[m * sam + k * sak]; B(k, n) = B[k * sbk + n * sbn].
    (flag(g.a_strides.1), flag(g.b_strides.1))
}

pub struct CudaLlmDevice {
    runtime: CudaRuntime,
    _module: Arc<cudarc::driver::CudaModule>,
    zero_kernel: CudaFunction,
    add_kernel: CudaFunction,
    copy_kernel: CudaFunction,
    adamw_kernel: CudaFunction,
    gemm_kernel: CudaFunction,
    gemm_tile: GemmTile,
    /// Runs the matrix multiply in place of `gemm_kernel` when chosen.
    cublas: Option<CublasGemm>,
    variant: &'static str,
    class: GpuClass,
    embedding_gather_kernel: CudaFunction,
    embedding_scatter_add_kernel: CudaFunction,
    rmsnorm_forward_kernel: CudaFunction,
    rmsnorm_backward_gain_kernel: CudaFunction,
    rmsnorm_backward_input_kernel: CudaFunction,
    rope_kernel: CudaFunction,
    activation_forward_kernel: CudaFunction,
    activation_backward_kernel: CudaFunction,
    attention_forward_kernel: CudaFunction,
    attention_backward_rows_kernel: CudaFunction,
    attention_backward_keys_kernel: CudaFunction,
    cross_entropy_kernel: CudaFunction,
    reduce_sum_kernel: CudaFunction,
    reduce_sumsq_kernel: CudaFunction,
    info: DeviceInfo,
}

/// Threads in a block of the attention kernels, which run one warp per
/// (query row, head).
const ATTENTION_BLOCK: u32 = 128;
const WARP: usize = 32;

/// The launch of `warps` warps for the attention kernels.
fn attention_launch(warps: usize) -> Result<LaunchConfig, ComputeError> {
    let threads =
        warps.checked_mul(WARP).ok_or_else(|| ComputeError::Unsupported("attention is too large to launch".into()))?;
    let blocks = u32::try_from(threads.div_ceil(ATTENTION_BLOCK as usize))
        .map_err(|_| ComputeError::Unsupported("attention is too large to launch".into()))?;
    Ok(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (ATTENTION_BLOCK, 1, 1), shared_mem_bytes: 0 })
}

impl CudaLlmDevice {
    /// Initialize a real CUDA device and compile the LLM kernels with NVRTC.
    /// This deliberately has no CPU or wgpu fallback.
    pub fn new(ordinal: u32) -> Result<Self, ComputeError> {
        Self::with_preferred_variant(ordinal, None)
    }

    /// The device running the kernel option `preferred`, or the class's
    /// default when none is named or this card cannot run it (a stored
    /// choice from another machine). Which one ran is [`Self::variant`].
    pub fn with_preferred_variant(ordinal: u32, preferred: Option<&str>) -> Result<Self, ComputeError> {
        let runtime = CudaRuntime::new(ordinal)?;
        let class = runtime.class()?;
        let cublas = match preferred {
            Some(CUBLAS) => CublasGemm::new(&runtime)?,
            _ => None,
        };
        let option = preferred.and_then(|id| KERNEL_SOURCES.option(class, id)).map(|o| o.id);
        Self::from_runtime(runtime, option, cublas)
    }

    /// The device running exactly the option `id` (one of [`variant_ids`], or
    /// [`CUBLAS`]); an error if this card cannot run it.
    pub fn with_variant(ordinal: u32, id: &str) -> Result<Self, ComputeError> {
        let runtime = CudaRuntime::new(ordinal)?;
        let class = runtime.class()?;
        if id == CUBLAS {
            let cublas = CublasGemm::new(&runtime)?
                .ok_or_else(|| ComputeError::Unsupported("the cuBLAS library is not installed".into()))?;
            return Self::from_runtime(runtime, None, Some(cublas));
        }
        let option = KERNEL_SOURCES.option(class, id).ok_or_else(|| {
            ComputeError::Unsupported(format!("the {} class has no kernel variant {id:?}", class.name()))
        })?;
        Self::from_runtime(runtime, Some(option.id), None)
    }

    /// The id of the kernel option this device runs.
    pub fn variant(&self) -> &str {
        self.variant
    }

    fn from_runtime(
        runtime: CudaRuntime,
        option: Option<&'static str>,
        cublas: Option<CublasGemm>,
    ) -> Result<Self, ComputeError> {
        let info = runtime.info().clone();
        let class = runtime.class()?;
        let id = match option {
            Some(id) => id,
            None => variant_ids(class)
                .first()
                .copied()
                .ok_or_else(|| ComputeError::Unsupported(format!("no kernels for the {} class", class.name())))?,
        };
        let entry = KERNEL_SOURCES
            .option(class, id)
            .ok_or_else(|| ComputeError::Unsupported(format!("no kernel option {id:?}")))?
            .entry;
        let compiled = runtime.compile_selected(&KERNEL_SOURCES, Some(id))?;
        let gemm_tile = GemmTile::from_entry(entry.text)?;
        let variant = if cublas.is_some() { CUBLAS } else { id };
        let module = compiled.module;

        let zero_kernel =
            module.load_function("llm_zero").map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let add_kernel =
            module.load_function("llm_add_inplace").map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let copy_kernel =
            module.load_function("llm_copy").map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let adamw_kernel =
            module.load_function("llm_adamw").map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let gemm_kernel =
            module.load_function("llm_gemm").map_err(|error| ComputeError::Compilation(error.to_string()))?;

        let embedding_gather_kernel = module
            .load_function("llm_embedding_gather")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let embedding_scatter_add_kernel = module
            .load_function("llm_embedding_scatter_add")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let rmsnorm_forward_kernel = module
            .load_function("llm_rmsnorm_forward")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let rmsnorm_backward_gain_kernel = module
            .load_function("llm_rmsnorm_backward_gain")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let rmsnorm_backward_input_kernel = module
            .load_function("llm_rmsnorm_backward_input")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let rope_kernel =
            module.load_function("llm_rope").map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let activation_forward_kernel = module
            .load_function("llm_activation_forward")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let activation_backward_kernel = module
            .load_function("llm_activation_backward")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let attention_forward_kernel = module
            .load_function("llm_attention_forward")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let attention_backward_rows_kernel = module
            .load_function("llm_attention_backward_rows")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let attention_backward_keys_kernel = module
            .load_function("llm_attention_backward_keys")
            .map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let cross_entropy_kernel =
            module.load_function("llm_cross_entropy").map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let reduce_sum_kernel =
            module.load_function("llm_reduce_sum").map_err(|error| ComputeError::Compilation(error.to_string()))?;
        let reduce_sumsq_kernel =
            module.load_function("llm_reduce_sumsq").map_err(|error| ComputeError::Compilation(error.to_string()))?;

        Ok(Self {
            runtime,
            _module: module,
            zero_kernel,
            add_kernel,
            copy_kernel,
            adamw_kernel,
            gemm_kernel,
            gemm_tile,
            cublas,
            variant,
            class: compiled.class,
            embedding_gather_kernel,
            embedding_scatter_add_kernel,
            rmsnorm_forward_kernel,
            rmsnorm_backward_gain_kernel,
            rmsnorm_backward_input_kernel,
            rope_kernel,
            activation_forward_kernel,
            activation_backward_kernel,
            attention_forward_kernel,
            attention_backward_rows_kernel,
            attention_backward_keys_kernel,
            cross_entropy_kernel,
            reduce_sum_kernel,
            reduce_sumsq_kernel,
            info,
        })
    }

    pub fn allocate_f32(&self, count: usize) -> Result<CudaSlice<f32>, ComputeError> {
        self.runtime
            .default_stream()
            .alloc_zeros::<f32>(count)
            .map_err(|error| ComputeError::Allocation(error.to_string()))
    }

    pub fn upload_f32(&self, values: &[f32]) -> Result<CudaSlice<f32>, ComputeError> {
        self.runtime.default_stream().clone_htod(values).map_err(|error| ComputeError::Transfer(error.to_string()))
    }

    pub fn upload_u32(&self, values: &[u32]) -> Result<CudaSlice<u32>, ComputeError> {
        self.runtime.default_stream().clone_htod(values).map_err(|error| ComputeError::Transfer(error.to_string()))
    }

    pub fn download_f32(&self, values: &CudaSlice<f32>) -> Result<Vec<f32>, ComputeError> {
        self.runtime.default_stream().clone_dtoh(values).map_err(|error| ComputeError::Transfer(error.to_string()))
    }

    pub fn zero(&self, values: &mut CudaSlice<f32>, count: usize) -> Result<(), ComputeError> {
        self.check_count(count, values.len())?;
        if count == 0 {
            return Ok(());
        }
        let count_i = count as i32;
        let stream = self.runtime.default_stream();
        let mut builder = stream.launch_builder(&self.zero_kernel);
        builder.arg(values);
        builder.arg(&count_i);
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(count as u32))
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        Ok(())
    }

    pub fn copy_f32(
        &self,
        source: &CudaSlice<f32>,
        destination: &mut CudaSlice<f32>,
        count: usize,
    ) -> Result<(), ComputeError> {
        self.check_count(count, source.len())?;
        self.check_count(count, destination.len())?;
        if count == 0 {
            return Ok(());
        }
        let count_i = count as i32;
        let stream = self.runtime.default_stream();
        let mut builder = stream.launch_builder(&self.copy_kernel);
        builder.arg(source);
        builder.arg(destination);
        builder.arg(&count_i);
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(count as u32))
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        Ok(())
    }

    pub fn add_inplace(
        &self,
        destination: &mut CudaSlice<f32>,
        source: &CudaSlice<f32>,
        count: usize,
    ) -> Result<(), ComputeError> {
        self.check_count(count, destination.len())?;
        self.check_count(count, source.len())?;
        if count == 0 {
            return Ok(());
        }
        let count_i = count as i32;
        let stream = self.runtime.default_stream();
        let mut builder = stream.launch_builder(&self.add_kernel);
        builder.arg(destination);
        builder.arg(source);
        builder.arg(&count_i);
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(count as u32))
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw(
        &self,
        weights: &mut CudaSlice<f32>,
        gradients: &CudaSlice<f32>,
        first_moment: &mut CudaSlice<f32>,
        second_moment: &mut CudaSlice<f32>,
        count: usize,
        gradient_scale: f32,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
        bias_correction1: f32,
        bias_correction2: f32,
    ) -> Result<(), ComputeError> {
        self.check_count(count, weights.len())?;
        self.check_count(count, gradients.len())?;
        self.check_count(count, first_moment.len())?;
        self.check_count(count, second_moment.len())?;
        if count == 0 {
            return Ok(());
        }
        if ![gradient_scale, learning_rate, beta1, beta2, epsilon, weight_decay, bias_correction1, bias_correction2]
            .iter()
            .all(|value| value.is_finite())
            || learning_rate < 0.0
            || !(0.0..1.0).contains(&beta1)
            || !(0.0..1.0).contains(&beta2)
            || epsilon <= 0.0
            || bias_correction1 <= 0.0
            || bias_correction2 <= 0.0
        {
            return Err(ComputeError::Unsupported("invalid AdamW parameters".into()));
        }
        let count_i = count as i32;
        let stream = self.runtime.default_stream();
        let mut builder = stream.launch_builder(&self.adamw_kernel);
        builder.arg(weights);
        builder.arg(gradients);
        builder.arg(first_moment);
        builder.arg(second_moment);
        builder.arg(&count_i);
        builder.arg(&gradient_scale);
        builder.arg(&learning_rate);
        builder.arg(&beta1);
        builder.arg(&beta2);
        builder.arg(&epsilon);
        builder.arg(&weight_decay);
        builder.arg(&bias_correction1);
        builder.arg(&bias_correction2);
        unsafe {
            builder
                .launch(LaunchConfig::for_num_elems(count as u32))
                .map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        Ok(())
    }

    /// Dense projection with the LLM row-major [out, in] weight convention.
    pub fn linear_forward(
        &self,
        input: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        rows: usize,
        input_size: usize,
        output_size: usize,
    ) -> Result<(), ComputeError> {
        let input_count = self.checked_product(rows, input_size)?;
        let weight_count = self.checked_product(output_size, input_size)?;
        let output_count = self.checked_product(rows, output_size)?;
        self.check_count(input_count, input.len())?;
        self.check_count(weight_count, weights.len())?;
        self.check_count(output_count, output.len())?;
        if output_count == 0 {
            return Ok(());
        }
        let input_i = self.dimension_i32(input_size)?;
        self.gemm(
            input,
            weights,
            output,
            Gemm {
                m: rows,
                n: output_size,
                k: input_size,
                a_strides: (input_i, 1),
                b_strides: (1, input_i),
                accumulate: false,
            },
        )
    }

    /// Dense projection weight gradient, adding the batch sum to dW.
    pub fn linear_backward_weights(
        &self,
        grad_output: &CudaSlice<f32>,
        input: &CudaSlice<f32>,
        grad_weights: &mut CudaSlice<f32>,
        rows: usize,
        input_size: usize,
        output_size: usize,
    ) -> Result<(), ComputeError> {
        let dy_count = self.checked_product(rows, output_size)?;
        let x_count = self.checked_product(rows, input_size)?;
        let dw_count = self.checked_product(output_size, input_size)?;
        self.check_count(dy_count, grad_output.len())?;
        self.check_count(x_count, input.len())?;
        self.check_count(dw_count, grad_weights.len())?;
        if dw_count == 0 {
            return Ok(());
        }
        let (input_i, output_i) = (self.dimension_i32(input_size)?, self.dimension_i32(output_size)?);
        self.gemm(
            grad_output,
            input,
            grad_weights,
            Gemm {
                m: output_size,
                n: input_size,
                k: rows,
                a_strides: (1, output_i),
                b_strides: (input_i, 1),
                accumulate: true,
            },
        )
    }

    /// Dense projection input gradient.
    pub fn linear_backward_input(
        &self,
        grad_output: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        grad_input: &mut CudaSlice<f32>,
        rows: usize,
        input_size: usize,
        output_size: usize,
    ) -> Result<(), ComputeError> {
        let dy_count = self.checked_product(rows, output_size)?;
        let weight_count = self.checked_product(output_size, input_size)?;
        let dx_count = self.checked_product(rows, input_size)?;
        self.check_count(dy_count, grad_output.len())?;
        self.check_count(weight_count, weights.len())?;
        self.check_count(dx_count, grad_input.len())?;
        if dx_count == 0 {
            return Ok(());
        }
        let (input_i, output_i) = (self.dimension_i32(input_size)?, self.dimension_i32(output_size)?);
        self.gemm(
            grad_output,
            weights,
            grad_input,
            Gemm {
                m: rows,
                n: input_size,
                k: output_size,
                a_strides: (output_i, 1),
                b_strides: (input_i, 1),
                accumulate: false,
            },
        )
    }

    pub fn embedding_gather(
        &self,
        table: &CudaSlice<f32>,
        ids: &CudaSlice<u32>,
        output: &mut CudaSlice<f32>,
        rows: usize,
        vocab: usize,
        hidden: usize,
    ) -> Result<(), ComputeError> {
        let count = self.checked_product(rows, hidden)?;
        self.check_count(count, output.len())?;
        self.check_count(rows, ids.len())?;
        self.check_count(self.checked_product(vocab, hidden)?, table.len())?;
        if count == 0 {
            return Ok(());
        }
        let (r, v, h) = self.shape_i32(rows, vocab, hidden)?;
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.embedding_gather_kernel);
        b.arg(table);
        b.arg(ids);
        b.arg(output);
        b.arg(&r);
        b.arg(&v);
        b.arg(&h);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(count as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    pub fn embedding_scatter_add(
        &self,
        ids: &CudaSlice<u32>,
        grad_rows: &CudaSlice<f32>,
        grad_table: &mut CudaSlice<f32>,
        rows: usize,
        vocab: usize,
        hidden: usize,
    ) -> Result<(), ComputeError> {
        let count = self.checked_product(rows, hidden)?;
        self.check_count(count, grad_rows.len())?;
        self.check_count(rows, ids.len())?;
        self.check_count(self.checked_product(vocab, hidden)?, grad_table.len())?;
        if count == 0 {
            return Ok(());
        }
        let (r, v, h) = self.shape_i32(rows, vocab, hidden)?;
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.embedding_scatter_add_kernel);
        b.arg(ids);
        b.arg(grad_rows);
        b.arg(grad_table);
        b.arg(&r);
        b.arg(&v);
        b.arg(&h);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(count as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_forward(
        &self,
        x: &CudaSlice<f32>,
        gain: &CudaSlice<f32>,
        y: &mut CudaSlice<f32>,
        inv_rms: &mut CudaSlice<f32>,
        rows: usize,
        hidden: usize,
        epsilon: f32,
    ) -> Result<(), ComputeError> {
        Self::check_dimensions(&[rows, hidden])?;
        if hidden == 0 {
            return Err(ComputeError::Unsupported("RMSNorm requires a nonzero hidden dimension".into()));
        }
        let count = self.checked_product(rows, hidden)?;
        self.check_count(count, x.len())?;
        self.check_count(count, y.len())?;
        self.check_count(hidden, gain.len())?;
        self.check_count(rows, inv_rms.len())?;
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(ComputeError::Unsupported("RMSNorm epsilon must be finite and positive".into()));
        }
        if rows == 0 {
            return Ok(());
        }
        let (r, h) = (rows as i32, hidden as i32);
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.rmsnorm_forward_kernel);
        b.arg(x);
        b.arg(gain);
        b.arg(y);
        b.arg(inv_rms);
        b.arg(&r);
        b.arg(&h);
        b.arg(&epsilon);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(rows as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    pub fn rmsnorm_backward_gain(
        &self,
        grad_y: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        inv_rms: &CudaSlice<f32>,
        grad_gain: &mut CudaSlice<f32>,
        rows: usize,
        hidden: usize,
    ) -> Result<(), ComputeError> {
        let count = self.checked_product(rows, hidden)?;
        self.check_count(count, grad_y.len())?;
        self.check_count(count, x.len())?;
        self.check_count(rows, inv_rms.len())?;
        self.check_count(hidden, grad_gain.len())?;
        if count == 0 {
            return Ok(());
        }
        let (r, h) = (rows as i32, hidden as i32);
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.rmsnorm_backward_gain_kernel);
        b.arg(grad_y);
        b.arg(x);
        b.arg(inv_rms);
        b.arg(grad_gain);
        b.arg(&r);
        b.arg(&h);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(count as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_backward_input(
        &self,
        grad_y: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        gain: &CudaSlice<f32>,
        inv_rms: &CudaSlice<f32>,
        grad_x: &mut CudaSlice<f32>,
        rows: usize,
        hidden: usize,
    ) -> Result<(), ComputeError> {
        let count = self.checked_product(rows, hidden)?;
        self.check_count(count, grad_y.len())?;
        self.check_count(count, x.len())?;
        self.check_count(hidden, gain.len())?;
        self.check_count(rows, inv_rms.len())?;
        self.check_count(count, grad_x.len())?;
        if rows == 0 {
            return Ok(());
        }
        let (r, h) = (rows as i32, hidden as i32);
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.rmsnorm_backward_input_kernel);
        b.arg(grad_y);
        b.arg(x);
        b.arg(gain);
        b.arg(inv_rms);
        b.arg(grad_x);
        b.arg(&r);
        b.arg(&h);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(rows as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
        head_dim: usize,
        position0: u32,
        theta: f32,
        inverse: bool,
    ) -> Result<(), ComputeError> {
        Self::check_dimensions(&[rows, heads, head_dim])?;
        if head_dim == 0 || !head_dim.is_multiple_of(2) || !theta.is_finite() || theta <= 0.0 {
            return Err(ComputeError::Unsupported("RoPE requires a positive even head dimension and theta".into()));
        }
        let count = self.checked_product(self.checked_product(rows, heads)?, head_dim)?;
        self.check_count(count, x.len())?;
        let pairs = count / 2;
        if pairs == 0 {
            return Ok(());
        }
        let (r, h, d, inv) = (rows as i32, heads as i32, head_dim as i32, i32::from(inverse));
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.rope_kernel);
        b.arg(x);
        b.arg(&r);
        b.arg(&h);
        b.arg(&d);
        b.arg(&position0);
        b.arg(&theta);
        b.arg(&inv);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(pairs as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    /// The feed-forward activation of `gate` (and `up` for a gated one).
    /// `up` is `None` exactly when `activation` is ungated.
    pub fn activation_forward(
        &self,
        activation: Activation,
        gate: &CudaSlice<f32>,
        up: Option<&CudaSlice<f32>>,
        output: &mut CudaSlice<f32>,
        count: usize,
    ) -> Result<(), ComputeError> {
        self.check_count(count, gate.len())?;
        self.check_count(count, output.len())?;
        let up = self.gated_input(activation, up, count)?;
        if count == 0 {
            return Ok(());
        }
        let n = count as i32;
        let kind = activation_kind(activation);
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.activation_forward_kernel);
        b.arg(gate);
        match up {
            Some(up) => b.arg(up),
            None => b.arg(&0u64),
        };
        b.arg(output);
        b.arg(&n);
        b.arg(&kind);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(count as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    /// Gradients of [`Self::activation_forward`]. `up` and `grad_up` are
    /// `None` exactly when `activation` is ungated.
    #[allow(clippy::too_many_arguments)]
    pub fn activation_backward(
        &self,
        activation: Activation,
        grad_output: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        up: Option<&CudaSlice<f32>>,
        grad_gate: &mut CudaSlice<f32>,
        grad_up: Option<&mut CudaSlice<f32>>,
        count: usize,
    ) -> Result<(), ComputeError> {
        for len in [grad_output.len(), gate.len(), grad_gate.len()] {
            self.check_count(count, len)?;
        }
        let up = self.gated_input(activation, up, count)?;
        if activation.is_gated() != grad_up.is_some() {
            return Err(ComputeError::Unsupported("grad_up must be given exactly for a gated activation".into()));
        }
        if let Some(grad_up) = &grad_up {
            self.check_count(count, grad_up.len())?;
        }
        if count == 0 {
            return Ok(());
        }
        let n = count as i32;
        let kind = activation_kind(activation);
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.activation_backward_kernel);
        b.arg(grad_output);
        b.arg(gate);
        match up {
            Some(up) => b.arg(up),
            None => b.arg(&0u64),
        };
        b.arg(grad_gate);
        match grad_up {
            Some(grad_up) => b.arg(grad_up),
            None => b.arg(&0u64),
        };
        b.arg(&n);
        b.arg(&kind);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(count as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    /// `up` checked against the activation: present and `count` long when
    /// gated, absent when not.
    fn gated_input<'a>(
        &self,
        activation: Activation,
        up: Option<&'a CudaSlice<f32>>,
        count: usize,
    ) -> Result<Option<&'a CudaSlice<f32>>, ComputeError> {
        if activation.is_gated() != up.is_some() {
            return Err(ComputeError::Unsupported("up must be given exactly for a gated activation".into()));
        }
        if let Some(up) = up {
            self.check_count(count, up.len())?;
        }
        Ok(up)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_forward(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        probs: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        band: usize,
    ) -> Result<(), ComputeError> {
        Self::check_dimensions(&[rows, heads, kv_heads, head_dim, band])?;
        let qn = self.checked_product(self.checked_product(rows, heads)?, head_dim)?;
        let kn = self.checked_product(self.checked_product(rows, kv_heads)?, head_dim)?;
        let pn = self.checked_product(self.checked_product(heads, rows)?, band)?;
        self.check_count(qn, q.len())?;
        self.check_count(kn, k.len())?;
        self.check_count(kn, v.len())?;
        self.check_count(qn, output.len())?;
        self.check_count(pn, probs.len())?;
        if heads == 0 || kv_heads == 0 || head_dim == 0 || !heads.is_multiple_of(kv_heads) || band == 0 {
            return Err(ComputeError::Unsupported("invalid grouped-query attention dimensions".into()));
        }
        if head_dim > MAX_HEAD_DIM {
            return Err(ComputeError::Unsupported(format!(
                "head dimension {head_dim} is past the {MAX_HEAD_DIM} the attention kernels hold"
            )));
        }
        let tasks = self.checked_product(rows, heads)?;
        if tasks == 0 {
            return Ok(());
        }
        let (r, h, kh, d, bw) = (rows as i32, heads as i32, kv_heads as i32, head_dim as i32, band as i32);
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.attention_forward_kernel);
        b.arg(q);
        b.arg(k);
        b.arg(v);
        b.arg(output);
        b.arg(probs);
        b.arg(&r);
        b.arg(&h);
        b.arg(&kh);
        b.arg(&d);
        b.arg(&bw);
        unsafe {
            b.launch(attention_launch(tasks)?).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward(
        &self,
        grad_out: &CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        probs: &CudaSlice<f32>,
        grad_q: &mut CudaSlice<f32>,
        grad_k: &mut CudaSlice<f32>,
        grad_v: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        band: usize,
    ) -> Result<(), ComputeError> {
        let qn = self.checked_product(self.checked_product(rows, heads)?, head_dim)?;
        let kn = self.checked_product(self.checked_product(rows, kv_heads)?, head_dim)?;
        let pn = self.checked_product(self.checked_product(heads, rows)?, band)?;
        for (need, have) in [
            (qn, grad_out.len()),
            (qn, q.len()),
            (kn, k.len()),
            (kn, v.len()),
            (pn, probs.len()),
            (qn, grad_q.len()),
            (kn, grad_k.len()),
            (kn, grad_v.len()),
        ] {
            self.check_count(need, have)?;
        }
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || band == 0 {
            return Err(ComputeError::Unsupported("invalid grouped-query attention dimensions".into()));
        }
        if head_dim > MAX_HEAD_DIM {
            return Err(ComputeError::Unsupported(format!(
                "head dimension {head_dim} is past the {MAX_HEAD_DIM} the attention kernels hold"
            )));
        }
        let tasks = self.checked_product(rows, heads)?;
        if tasks == 0 {
            return Ok(());
        }
        let (r, h, kh, d, bw) = (rows as i32, heads as i32, kv_heads as i32, head_dim as i32, band as i32);
        // Two passes, no atomics: the rows pass writes d_q and each row's
        // delta; the keys pass writes d_k and d_v whole, so nothing needs
        // clearing first.
        let delta = self.allocate_f32(tasks)?;
        let stream = self.runtime.default_stream();
        let mut rows_pass = stream.launch_builder(&self.attention_backward_rows_kernel);
        rows_pass.arg(grad_out);
        rows_pass.arg(q);
        rows_pass.arg(k);
        rows_pass.arg(v);
        rows_pass.arg(probs);
        rows_pass.arg(grad_q);
        rows_pass.arg(&delta);
        rows_pass.arg(&r);
        rows_pass.arg(&h);
        rows_pass.arg(&kh);
        rows_pass.arg(&d);
        rows_pass.arg(&bw);
        unsafe {
            rows_pass.launch(attention_launch(tasks)?).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        let mut keys_pass = stream.launch_builder(&self.attention_backward_keys_kernel);
        keys_pass.arg(grad_out);
        keys_pass.arg(q);
        keys_pass.arg(v);
        keys_pass.arg(probs);
        keys_pass.arg(&delta);
        keys_pass.arg(grad_k);
        keys_pass.arg(grad_v);
        keys_pass.arg(&r);
        keys_pass.arg(&h);
        keys_pass.arg(&kh);
        keys_pass.arg(&d);
        keys_pass.arg(&bw);
        unsafe {
            keys_pass
                .launch(attention_launch(self.checked_product(rows, kv_heads)?)?)
                .map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    pub fn cross_entropy(
        &self,
        logits: &CudaSlice<f32>,
        targets: &CudaSlice<u32>,
        grad_logits: &mut CudaSlice<f32>,
        loss_rows: &mut CudaSlice<f32>,
        rows: usize,
        vocab: usize,
    ) -> Result<(), ComputeError> {
        let count = self.checked_product(rows, vocab)?;
        self.check_count(count, logits.len())?;
        self.check_count(count, grad_logits.len())?;
        self.check_count(rows, targets.len())?;
        self.check_count(rows, loss_rows.len())?;
        if rows == 0 || vocab == 0 {
            return Err(ComputeError::Unsupported("cross entropy requires nonempty rows and vocabulary".into()));
        }
        Self::check_dimensions(&[rows, vocab])?;
        let host_targets = self
            .runtime
            .default_stream()
            .clone_dtoh(targets)
            .map_err(|error| ComputeError::Transfer(error.to_string()))?;
        if let Some((row, target)) = host_targets.iter().enumerate().find(|(_, target)| **target as usize >= vocab) {
            return Err(ComputeError::Unsupported(format!(
                "cross entropy target {target} at row {row} is outside vocabulary size {vocab}"
            )));
        }
        let (r, v) = (rows as i32, vocab as i32);
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.cross_entropy_kernel);
        b.arg(logits);
        b.arg(targets);
        b.arg(grad_logits);
        b.arg(loss_rows);
        b.arg(&r);
        b.arg(&v);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(rows as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    pub fn reduce_sum(
        &self,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        count: usize,
    ) -> Result<(), ComputeError> {
        self.check_count(count, input.len())?;
        self.check_count(1, output.len())?;
        if count == 0 {
            return Ok(());
        }
        self.zero(output, 1)?;
        let n = count as i32;
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.reduce_sum_kernel);
        b.arg(input);
        b.arg(output);
        b.arg(&n);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(count as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    pub fn reduce_sumsq(
        &self,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        count: usize,
    ) -> Result<(), ComputeError> {
        self.check_count(count, input.len())?;
        self.check_count(1, output.len())?;
        if count == 0 {
            return Ok(());
        }
        self.zero(output, 1)?;
        let n = count as i32;
        let stream = self.runtime.default_stream();
        let mut b = stream.launch_builder(&self.reduce_sumsq_kernel);
        b.arg(input);
        b.arg(output);
        b.arg(&n);
        unsafe {
            b.launch(LaunchConfig::for_num_elems(count as u32)).map_err(|e| ComputeError::Launch(e.to_string()))?;
        }
        Ok(())
    }

    fn check_dimensions(dimensions: &[usize]) -> Result<(), ComputeError> {
        if dimensions.iter().any(|&dimension| dimension > i32::MAX as usize) {
            return Err(ComputeError::Unsupported("tensor dimension exceeds CUDA int32 indexing".into()));
        }
        Ok(())
    }

    fn checked_product(&self, a: usize, b: usize) -> Result<usize, ComputeError> {
        let product =
            a.checked_mul(b).ok_or_else(|| ComputeError::Unsupported("tensor dimensions overflow usize".into()))?;
        if product > i32::MAX as usize {
            return Err(ComputeError::Unsupported("tensor dimensions exceed CUDA int32 indexing".into()));
        }
        Ok(product)
    }

    /// Waits for every launched kernel to finish. Launches are queued on one
    /// in-order stream and return at once; a readback (`download_f32`)
    /// already waits, so this is for timing and for surfacing a fault from a
    /// kernel that has not been read back yet.
    pub fn synchronize(&self) -> Result<(), ComputeError> {
        self.runtime.default_stream().synchronize().map_err(|error| ComputeError::Launch(error.to_string()))
    }

    /// The device's kernel class.
    pub fn class(&self) -> GpuClass {
        self.class
    }

    /// Launches the tiled product. Every operand count has been checked by
    /// the caller.
    fn gemm(
        &self,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        c: &mut CudaSlice<f32>,
        g: Gemm,
    ) -> Result<(), ComputeError> {
        if let Some(cublas) = &self.cublas {
            let shape = MatmulShape { rows: g.m, inner: g.k, cols: g.n };
            let (a_op, b_op) = transposes(&g);
            if !g.accumulate {
                return cublas.matmul(a, a_op, b, b_op, shape, c);
            }
            // cuBLAS overwrites its output, so a sum goes through a buffer.
            let count = self.checked_product(g.m, g.n)?;
            let mut product = self.allocate_f32(count)?;
            cublas.matmul(a, a_op, b, b_op, shape, &mut product)?;
            return self.add_inplace(c, &product, count);
        }
        let (m, n, k) = (self.dimension_i32(g.m)?, self.dimension_i32(g.n)?, self.dimension_i32(g.k)?);
        let accumulate = i32::from(g.accumulate);
        let stream = self.runtime.default_stream();
        let mut builder = stream.launch_builder(&self.gemm_kernel);
        builder.arg(a);
        builder.arg(&g.a_strides.0);
        builder.arg(&g.a_strides.1);
        builder.arg(b);
        builder.arg(&g.b_strides.0);
        builder.arg(&g.b_strides.1);
        builder.arg(c);
        builder.arg(&m);
        builder.arg(&n);
        builder.arg(&k);
        builder.arg(&accumulate);
        unsafe {
            builder.launch(self.gemm_tile.launch(g.m, g.n)).map_err(|error| ComputeError::Launch(error.to_string()))?;
        }
        Ok(())
    }

    fn dimension_i32(&self, value: usize) -> Result<i32, ComputeError> {
        i32::try_from(value).map_err(|_| ComputeError::Unsupported("tensor dimension exceeds CUDA int32 range".into()))
    }

    fn shape_i32(&self, rows: usize, input: usize, output: usize) -> Result<(i32, i32, i32), ComputeError> {
        Ok((self.dimension_i32(rows)?, self.dimension_i32(input)?, self.dimension_i32(output)?))
    }

    fn check_count(&self, requested: usize, available: usize) -> Result<(), ComputeError> {
        if requested > available || requested > i32::MAX as usize {
            return Err(ComputeError::Unsupported(format!(
                "kernel element count {requested} exceeds buffer length {available} or CUDA int32 range"
            )));
        }
        Ok(())
    }
}

impl ComputeDevice for CudaLlmDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defined(text: &str, name: &str) -> u32 {
        text.lines()
            .find_map(|line| line.strip_prefix(&format!("#define {name} ")))
            .unwrap_or_else(|| panic!("{name} is not defined"))
            .trim()
            .parse()
            .unwrap()
    }

    /// The tile an entry file defines, written as an option id.
    fn id_of(entry: &str) -> String {
        let suffix = if entry.contains("matmul_async") { "_async" } else { "" };
        format!(
            "tile_{}x{}_{}x{}_bk{}{suffix}",
            defined(entry, "LLM_BM"),
            defined(entry, "LLM_BN"),
            defined(entry, "LLM_TM"),
            defined(entry, "LLM_TN"),
            defined(entry, "LLM_BK")
        )
    }

    /// Every option of every class is a launchable tile named for what it
    /// compiles: a whole number of per-thread patches, at most 1024 threads,
    /// within static shared memory. The class's entry file is listed first.
    #[test]
    fn every_option_is_a_launchable_tile() {
        KERNEL_SOURCES.validate().unwrap();
        for class in GpuClass::ALL {
            let first = KERNEL_SOURCES.options_for(class).next().unwrap();
            assert_eq!(first.entry.name, KERNEL_SOURCES.entry_for(class).unwrap().1.name);
            for option in KERNEL_SOURCES.options_for(class) {
                assert_eq!(option.id, id_of(option.entry.text), "{}", class.name());
                let tile = GemmTile::from_entry(option.entry.text).unwrap();
                let label = format!("{} {}", class.name(), option.id);
                assert!(
                    tile.threads() <= 1024 && tile.bm.is_multiple_of(tile.tm) && tile.bn.is_multiple_of(tile.tn),
                    "{label}"
                );
                let bk = defined(option.entry.text, "LLM_BK");
                let stages = if option.entry.text.contains("matmul_async") { 2 } else { 1 };
                let shared_bytes = stages * bk * (tile.bm + tile.bn) * 4;
                assert!(shared_bytes <= 48 * 1024, "{label} needs {shared_bytes} bytes of static shared memory");
            }
        }
    }

    /// The strided product the kernel computes and the transposed product
    /// cuBLAS is asked for read the same elements.
    #[test]
    fn cublas_reads_the_elements_the_kernel_would() {
        let (m, n, k) = (3usize, 5usize, 4usize);
        let a: Vec<f32> = (0..m * k).map(|i| i as f32 - 3.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| 2.0 - i as f32).collect();
        for a_strides in [(k as i32, 1), (1, m as i32)] {
            for b_strides in [(n as i32, 1), (1, k as i32)] {
                let g = Gemm { m, n, k, a_strides, b_strides, accumulate: false };
                let at = |data: &[f32], s: (i32, i32), i: usize, j: usize| data[i * s.0 as usize + j * s.1 as usize];
                let kernel: Vec<f32> = (0..m * n)
                    .map(|c| (0..k).map(|i| at(&a, a_strides, c / n, i) * at(&b, b_strides, i, c % n)).sum())
                    .collect();
                let (a_op, b_op) = transposes(&g);
                let shape = MatmulShape { rows: m, inner: k, cols: n };
                let library = hmmly_compute_cpu::matmul_f32(&a, a_op, &b, b_op, shape).unwrap();
                assert_eq!(kernel, library, "{a_strides:?} {b_strides:?}");
            }
        }
    }

    #[test]
    fn variant_ids_are_the_published_ones() {
        assert_eq!(
            variant_ids(GpuClass::Pascal),
            ["tile_64x64_4x4_bk8", "tile_128x64_8x4_bk8", "tile_128x128_8x8_bk8", "tile_128x128_8x8_bk16"]
        );
        assert_eq!(variant_ids(GpuClass::Ampere)[0], "tile_128x64_8x4_bk8_async");
        assert_eq!(variant_ids(GpuClass::Hopper)[0], "tile_128x128_8x8_bk16_async");
        assert_eq!(
            variant_ids(GpuClass::Turing),
            ["tile_64x64_4x4_bk8", "tile_128x64_8x4_bk8", "tile_128x128_8x8_bk8"]
        );
    }

    #[test]
    fn the_faster_matching_option_is_chosen_including_cublas() {
        use llm_core::bench::{ComputeBackend, Throughput};
        let result = |option: &str, ms: f64, error: f64| BenchResult {
            benchmark: "linear_fwd".into(),
            option: option.into(),
            device: DeviceInfo {
                backend: ComputeBackend::Cuda,
                ordinal: 0,
                name: "card".into(),
                total_memory_bytes: None,
            },
            gpu_class: Some("pascal".into()),
            shape: vec![8, 8, 8],
            median_ms: ms,
            throughput: Throughput::Gflops(1.0),
            parity_error: Some(error),
        };
        let results = [
            result("tile_64x64_4x4_bk8", 10.0, 0.0),
            result("tile_128x64_8x4_bk8", 2.0, 0.5),
            result(CUBLAS, 5.0, 1e-5),
        ];
        assert_eq!(chosen(GpuClass::Pascal, "linear_fwd", &results).unwrap(), Some(CUBLAS));
        assert_eq!(selected(GpuClass::Pascal, &results).unwrap(), [false, false, true]);
    }

    #[test]
    fn the_head_dimension_limit_matches_the_kernel() {
        let attention = include_str!("kernels/attention.cuh");
        assert_eq!(defined(attention, "LLM_MAX_HEAD_DIM") as usize, MAX_HEAD_DIM);
    }

    #[test]
    fn a_missing_tile_define_is_an_error_not_a_zero() {
        assert!(GemmTile::from_entry("#define LLM_BM 64\n").is_err());
    }

    /// Every class's kernels resolve into one translation unit holding each
    /// kernel exactly once.
    #[test]
    fn every_class_resolves_to_the_full_kernel_set() {
        let kernels = [
            "llm_zero",
            "llm_add_inplace",
            "llm_copy",
            "llm_adamw",
            "llm_gemm",
            "llm_embedding_gather",
            "llm_embedding_scatter_add",
            "llm_rmsnorm_forward",
            "llm_rmsnorm_backward_gain",
            "llm_rmsnorm_backward_input",
            "llm_rope",
            "llm_activation_forward",
            "llm_activation_backward",
            "llm_attention_forward",
            "llm_attention_backward_rows",
            "llm_attention_backward_keys",
            "llm_cross_entropy",
            "llm_reduce_sum",
            "llm_reduce_sumsq",
        ];
        for class in GpuClass::ALL {
            for option in KERNEL_SOURCES.options_for(class) {
                let text = KERNEL_SOURCES.resolve_option(class, option.id).unwrap();
                for kernel in kernels {
                    assert_eq!(
                        text.matches(&format!(" {kernel}(")).count(),
                        1,
                        "{kernel} for {} {}",
                        class.name(),
                        option.id
                    );
                }
            }
        }
    }

    /// Compiles every class's kernels with NVRTC.
    /// Needs only the NVRTC library, not a GPU; runs when
    /// LLM_CUDA_NVRTC_CHECK is set (CI installs NVRTC and sets it).
    #[test]
    fn every_class_compiles_with_nvrtc() {
        if std::env::var_os("LLM_CUDA_NVRTC_CHECK").is_none() {
            eprintln!("skipped: set LLM_CUDA_NVRTC_CHECK with NVRTC on the library path");
            return;
        }
        // Each class at its base capability, plus common cards' exact ones.
        let exact = [(GpuClass::Pascal, (6, 1)), (GpuClass::Ampere, (8, 6)), (GpuClass::Blackwell, (12, 0))];
        let targets = GpuClass::ALL.map(|class| (class, class.base_capability()));
        for (class, capability) in targets.into_iter().chain(exact) {
            for option in KERNEL_SOURCES.options_for(class) {
                let (ptx, _) =
                    hmmly_compute_cuda::compile_ptx_for_option(&KERNEL_SOURCES, class, capability, Some(option.id))
                        .unwrap_or_else(|error| panic!("{} {} at {capability:?}: {error}", class.name(), option.id));
                assert!(ptx.to_src().contains(".entry llm_gemm"), "{} {}", class.name(), option.id);
            }
            let (ptx, _) = hmmly_compute_cuda::compile_ptx_for(&KERNEL_SOURCES, class, capability)
                .unwrap_or_else(|error| panic!("{} at {capability:?}: {error}", class.name()));
            let text = ptx.to_src();
            if class >= GpuClass::Ampere {
                assert!(text.contains("cp.async"), "{} uses asynchronous copies", class.name());
            }
        }
    }

    #[test]
    fn cuda_dimensions_must_fit_kernel_int32_arguments() {
        assert!(CudaLlmDevice::check_dimensions(&[1, 2, 4096]).is_ok());
        assert!(CudaLlmDevice::check_dimensions(&[i32::MAX as usize]).is_ok());
        assert!(CudaLlmDevice::check_dimensions(&[(i32::MAX as usize) + 1]).is_err());
    }

    // Primitive parity gate against the zero-dependency CPU reference.
    // Run on a CUDA host with:
    // cargo test --manifest-path crates/llm-cuda/Cargo.toml cuda_primitives_match_llm_core -- --ignored
    #[test]
    #[ignore = "requires an NVIDIA CUDA device, driver, and NVRTC"]
    fn cuda_primitives_match_llm_core() {
        fn close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
            assert_eq!(actual.len(), expected.len(), "{label} length");
            for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                let scale = a.abs().max(e.abs()).max(1.0);
                assert!(
                    (a - e).abs() <= tolerance * scale,
                    "{label}[{i}]: CUDA={a}, llm-core={e}, diff={}",
                    (a - e).abs()
                );
            }
        }

        let device = CudaLlmDevice::new(0).expect("CUDA/NVRTC initialization");
        let table_data = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2];
        let ids_data = vec![2u32, 0];
        let table = device.upload_f32(&table_data).unwrap();
        let ids = device.runtime.default_stream().clone_htod(&ids_data).unwrap();
        let mut gathered = device.allocate_f32(4).unwrap();
        device.embedding_gather(&table, &ids, &mut gathered, 2, 3, 2).unwrap();
        close(&device.download_f32(&gathered).unwrap(), &[0.9, 1.0, 0.1, 0.2], 1e-6, "embedding");

        let x_data = vec![0.3, -0.7, 1.2, 0.4, -0.2, 0.8, 0.5, -1.1];
        let gain_data = vec![1.0, 0.8, 1.1, 0.9];
        let (cpu_norm, cpu_inv) = llm_core::ops::rmsnorm_fwd(&x_data, &gain_data, 2, 4, 1e-6).unwrap();
        let x = device.upload_f32(&x_data).unwrap();
        let gain = device.upload_f32(&gain_data).unwrap();
        let mut norm = device.allocate_f32(8).unwrap();
        let mut inv = device.allocate_f32(2).unwrap();
        device.rmsnorm_forward(&x, &gain, &mut norm, &mut inv, 2, 4, 1e-6).unwrap();
        close(&device.download_f32(&norm).unwrap(), &cpu_norm, 2e-5, "RMSNorm");
        close(&device.download_f32(&inv).unwrap(), &cpu_inv, 2e-5, "RMSNorm inv");

        let upstream_norm_data = vec![0.4, -0.2, 0.1, 0.7, -0.3, 0.8, 0.2, -0.5];
        let (cpu_dnorm, cpu_dgain) =
            llm_core::ops::rmsnorm_bwd(&upstream_norm_data, &x_data, &gain_data, &cpu_inv, 2, 4).unwrap();
        let upstream_norm = device.upload_f32(&upstream_norm_data).unwrap();
        let mut dnorm = device.allocate_f32(8).unwrap();
        let mut dgain = device.allocate_f32(4).unwrap();
        device.rmsnorm_backward_input(&upstream_norm, &x, &gain, &inv, &mut dnorm, 2, 4).unwrap();
        device.rmsnorm_backward_gain(&upstream_norm, &x, &inv, &mut dgain, 2, 4).unwrap();
        close(&device.download_f32(&dnorm).unwrap(), &cpu_dnorm, 3e-5, "RMSNorm backward input");
        close(&device.download_f32(&dgain).unwrap(), &cpu_dgain, 3e-5, "RMSNorm backward gain");

        let rope_data = vec![0.2, 0.3, -0.4, 0.7, 0.8, -0.1, 0.5, 0.6];
        let mut cpu_rope = rope_data.clone();
        llm_core::ops::rope_apply(&mut cpu_rope, 2, 1, 4, 10_000.0, false).unwrap();
        let mut gpu_rope = device.upload_f32(&rope_data).unwrap();
        device.rope(&mut gpu_rope, 2, 1, 4, 0, 10_000.0, false).unwrap();
        close(&device.download_f32(&gpu_rope).unwrap(), &cpu_rope, 2e-5, "RoPE");

        let gate_data = vec![-1.0, 0.2, 0.7, 1.1];
        let up_data = vec![0.5, -0.3, 0.8, 1.2];
        let upstream_data = vec![0.3, -0.6, 0.2, 0.9];
        let gate = device.upload_f32(&gate_data).unwrap();
        let up = device.upload_f32(&up_data).unwrap();
        let upstream = device.upload_f32(&upstream_data).unwrap();
        for activation in Activation::ALL {
            let name = activation.id();
            let gated = activation.is_gated();
            let cpu_up: &[f32] = if gated { &up_data } else { &[] };
            let cpu_out = activation.forward(&gate_data, cpu_up).unwrap();
            let mut out = device.allocate_f32(4).unwrap();
            device.activation_forward(activation, &gate, gated.then_some(&up), &mut out, 4).unwrap();
            close(&device.download_f32(&out).unwrap(), &cpu_out, 2e-5, &format!("{name} forward"));

            let cpu_grad = activation.backward(&upstream_data, &gate_data, cpu_up).unwrap();
            let mut dgate = device.allocate_f32(4).unwrap();
            let mut dup = device.allocate_f32(4).unwrap();
            device
                .activation_backward(
                    activation,
                    &upstream,
                    &gate,
                    gated.then_some(&up),
                    &mut dgate,
                    gated.then_some(&mut dup),
                    4,
                )
                .unwrap();
            close(&device.download_f32(&dgate).unwrap(), &cpu_grad.d_gate, 3e-5, &format!("{name} backward gate"));
            if gated {
                close(&device.download_f32(&dup).unwrap(), &cpu_grad.d_up, 3e-5, &format!("{name} backward up"));
            }
        }

        let (rows, heads, kv_heads, head_dim, band) = (3usize, 2usize, 1usize, 2usize, 2usize);
        let q_data = vec![0.2, 0.4, -0.1, 0.3, 0.6, -0.2, 0.5, 0.7, -0.4, 0.8, 0.9, -0.3];
        let k_data = vec![0.1, -0.2, 0.5, 0.3, -0.7, 0.4];
        let v_data = vec![0.8, 0.2, -0.1, 0.6, 0.3, -0.5];
        let (cpu_attn, cpu_probs) = {
            let shape = llm_core::ops::AttentionShape {
                t_len: rows,
                window: band,
                layout: llm_core::ops::HeadLayout { heads, kv_heads, head_dim },
            };
            llm_core::ops::attention_fwd(&q_data, &k_data, &v_data, shape).unwrap()
        };
        let q = device.upload_f32(&q_data).unwrap();
        let k = device.upload_f32(&k_data).unwrap();
        let v = device.upload_f32(&v_data).unwrap();
        let mut attn = device.allocate_f32(q_data.len()).unwrap();
        let mut probs = device.allocate_f32(heads * rows * band).unwrap();
        device.attention_forward(&q, &k, &v, &mut attn, &mut probs, rows, heads, kv_heads, head_dim, band).unwrap();
        close(&device.download_f32(&attn).unwrap(), &cpu_attn, 5e-5, "attention output");
        close(&device.download_f32(&probs).unwrap(), &cpu_probs, 5e-5, "attention probabilities");

        let upstream_attn_data = vec![0.2, -0.1, 0.3, 0.4, -0.5, 0.6, 0.7, -0.2, 0.1, 0.8, -0.4, 0.5];
        let shape = llm_core::ops::AttentionShape {
            t_len: rows,
            window: band,
            layout: llm_core::ops::HeadLayout { heads, kv_heads, head_dim },
        };
        let llm_core::ops::AttentionGrad { dq: cpu_dq, dk: cpu_dk, dv: cpu_dv } =
            llm_core::ops::attention_bwd(&upstream_attn_data, &q_data, &k_data, &v_data, &cpu_probs, shape).unwrap();
        let upstream_attn = device.upload_f32(&upstream_attn_data).unwrap();
        let mut dq = device.allocate_f32(q_data.len()).unwrap();
        let mut dk = device.allocate_f32(k_data.len()).unwrap();
        let mut dv = device.allocate_f32(v_data.len()).unwrap();
        device
            .attention_backward(
                &upstream_attn,
                &q,
                &k,
                &v,
                &probs,
                &mut dq,
                &mut dk,
                &mut dv,
                rows,
                heads,
                kv_heads,
                head_dim,
                band,
            )
            .unwrap();
        close(&device.download_f32(&dq).unwrap(), &cpu_dq, 8e-5, "attention backward q");
        close(&device.download_f32(&dk).unwrap(), &cpu_dk, 8e-5, "attention backward k");
        close(&device.download_f32(&dv).unwrap(), &cpu_dv, 8e-5, "attention backward v");

        let logits_data = vec![0.1, 0.7, -0.2, 1.0, -0.5, 0.3, -0.1, 0.4, 0.9];
        let targets_data = vec![1u32, 0, 2];
        let (cpu_loss, cpu_grad) = llm_core::ops::cross_entropy(&logits_data, &targets_data, 3, 3).unwrap();
        let logits = device.upload_f32(&logits_data).unwrap();
        let targets = device.runtime.default_stream().clone_htod(&targets_data).unwrap();
        let mut grad_logits = device.allocate_f32(9).unwrap();
        let mut loss_rows = device.allocate_f32(3).unwrap();
        device.cross_entropy(&logits, &targets, &mut grad_logits, &mut loss_rows, 3, 3).unwrap();
        close(&device.download_f32(&grad_logits).unwrap(), &cpu_grad, 3e-5, "cross entropy gradient");
        let gpu_loss = device.download_f32(&loss_rows).unwrap().iter().sum::<f32>() / 3.0;
        assert!((gpu_loss - cpu_loss).abs() < 3e-5, "cross entropy loss: CUDA={gpu_loss}, llm-core={cpu_loss}");

        let linear_rows = 2usize;
        let linear_in = 3usize;
        let linear_out = 2usize;
        let linear_x_data = vec![0.2, -0.3, 0.7, 0.5, 0.1, -0.4];
        let linear_w_data = vec![0.4, -0.2, 0.3, -0.1, 0.6, 0.2];
        let linear_dy_data = vec![0.3, -0.5, 0.8, 0.2];
        let (cpu_dx, cpu_dw) = llm_core::ops::linear_bwd(
            &linear_dy_data,
            &linear_x_data,
            &linear_w_data,
            linear_rows,
            linear_in,
            linear_out,
        )
        .unwrap();
        let linear_x = device.upload_f32(&linear_x_data).unwrap();
        let linear_w = device.upload_f32(&linear_w_data).unwrap();
        let linear_dy = device.upload_f32(&linear_dy_data).unwrap();
        let mut linear_dx = device.allocate_f32(linear_rows * linear_in).unwrap();
        let mut linear_dw = device.allocate_f32(linear_out * linear_in).unwrap();
        device
            .linear_backward_input(&linear_dy, &linear_w, &mut linear_dx, linear_rows, linear_in, linear_out)
            .unwrap();
        device
            .linear_backward_weights(&linear_dy, &linear_x, &mut linear_dw, linear_rows, linear_in, linear_out)
            .unwrap();
        close(&device.download_f32(&linear_dx).unwrap(), &cpu_dx, 3e-5, "linear backward input");
        close(&device.download_f32(&linear_dw).unwrap(), &cpu_dw, 3e-5, "linear backward weights");

        let initial_weights = vec![0.5, -0.25, 1.0];
        let gradients = vec![0.2, -0.4, 0.1];
        let mut adam_weights = device.upload_f32(&initial_weights).unwrap();
        let adam_gradients = device.upload_f32(&gradients).unwrap();
        let mut first_moment = device.allocate_f32(3).unwrap();
        let mut second_moment = device.allocate_f32(3).unwrap();
        let (beta1, beta2, epsilon, learning_rate, weight_decay) = (0.9f32, 0.95f32, 1e-8f32, 0.01f32, 0.01f32);
        let mut expected_weights = initial_weights.clone();
        let mut expected_m = vec![0.0f32; 3];
        let mut expected_v = vec![0.0f32; 3];
        for step in 1..=2 {
            let bias1 = 1.0 - beta1.powi(step);
            let bias2 = 1.0 - beta2.powi(step);
            for i in 0..3 {
                expected_m[i] = beta1 * expected_m[i] + (1.0 - beta1) * gradients[i];
                expected_v[i] = beta2 * expected_v[i] + (1.0 - beta2) * gradients[i] * gradients[i];
                let m_hat = expected_m[i] / bias1;
                let v_hat = expected_v[i] / bias2;
                expected_weights[i] -=
                    learning_rate * (m_hat / (v_hat.sqrt() + epsilon) + weight_decay * expected_weights[i]);
            }
            device
                .adamw(
                    &mut adam_weights,
                    &adam_gradients,
                    &mut first_moment,
                    &mut second_moment,
                    3,
                    1.0,
                    learning_rate,
                    beta1,
                    beta2,
                    epsilon,
                    weight_decay,
                    bias1,
                    bias2,
                )
                .unwrap();
            close(&device.download_f32(&adam_weights).unwrap(), &expected_weights, 3e-5, "AdamW weights");
            close(&device.download_f32(&first_moment).unwrap(), &expected_m, 3e-5, "AdamW first moment");
            close(&device.download_f32(&second_moment).unwrap(), &expected_v, 3e-5, "AdamW second moment");
        }

        let reduction_input = device.upload_f32(&[1.0, -2.0, 3.0, 4.0]).unwrap();
        let mut sum = device.upload_f32(&[99.0]).unwrap();
        let mut sumsq = device.upload_f32(&[99.0]).unwrap();
        device.reduce_sum(&reduction_input, &mut sum, 4).unwrap();
        device.reduce_sumsq(&reduction_input, &mut sumsq, 4).unwrap();
        close(&device.download_f32(&sum).unwrap(), &[6.0], 1e-6, "sum reduction");
        close(&device.download_f32(&sumsq).unwrap(), &[30.0], 1e-6, "sum-square reduction");

        let invalid_targets_data = vec![1u32, 0, 3];
        let invalid_targets = device.runtime.default_stream().clone_htod(&invalid_targets_data).unwrap();
        assert!(matches!(
            device.cross_entropy(&logits, &invalid_targets, &mut grad_logits, &mut loss_rows, 3, 3),
            Err(ComputeError::Unsupported(_))
        ));
    }

    // This test is intentionally opt-in: CI without an NVIDIA driver can
    // compile the crate, while a CUDA runner can execute the same test.
    #[test]
    #[ignore = "requires an NVIDIA CUDA device and driver"]
    fn cuda_vector_kernels_execute_on_device() {
        let device = CudaLlmDevice::new(0).expect("CUDA device and NVRTC must initialize");
        let mut a = device.upload_f32(&[1.0, 2.0, 3.0]).unwrap();
        let b = device.upload_f32(&[4.0, 5.0, 6.0]).unwrap();
        device.add_inplace(&mut a, &b, 3).unwrap();
        assert_eq!(device.download_f32(&a).unwrap(), vec![5.0, 7.0, 9.0]);
        device.zero(&mut a, 3).unwrap();
        assert_eq!(device.download_f32(&a).unwrap(), vec![0.0, 0.0, 0.0]);
    }
}

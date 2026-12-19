// Gradients of activation.wgsl. Mirrors Activation::backward in
// hmmly-ml-llm-ops; for squared ReLU only `dgate` is written.
struct Params {
    len: u32,
    kind: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> d_act: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;
@group(0) @binding(3) var<storage, read> up: array<f32>;
@group(0) @binding(4) var<storage, read_write> dgate: array<f32>;
@group(0) @binding(5) var<storage, read_write> dup: array<f32>;

const GELU_SCALE: f32 = 0.7978846;
const GELU_CUBIC: f32 = 0.044715;

fn gate_fn(kind: u32, x: f32) -> f32 {
    if (kind == 0u) {
        return x / (1.0 + exp(-x));
    }
    let inner = GELU_SCALE * (x + GELU_CUBIC * x * x * x);
    return 0.5 * x * (1.0 + tanh(inner));
}

fn gate_grad(kind: u32, x: f32) -> f32 {
    if (kind == 0u) {
        let s = 1.0 / (1.0 + exp(-x));
        return s + x * s * (1.0 - s);
    }
    let inner = GELU_SCALE * (x + GELU_CUBIC * x * x * x);
    let t = tanh(inner);
    let d_inner = GELU_SCALE * (1.0 + 3.0 * GELU_CUBIC * x * x);
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * d_inner;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) {
        return;
    }
    if (p.kind == 2u) {
        dgate[i] = d_act[i] * 2.0 * max(gate[i], 0.0);
    } else {
        dgate[i] = d_act[i] * up[i] * gate_grad(p.kind, gate[i]);
        dup[i] = d_act[i] * gate_fn(p.kind, gate[i]);
    }
}

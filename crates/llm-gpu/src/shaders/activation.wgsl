// out[i] = activation(gate[i], up[i]). Mirrors Activation::forward in
// hmmly-ml-llm-ops. `kind` is the position in Activation::ALL:
// 0 SwiGLU, 1 GeGLU, 2 squared ReLU (ungated: `up` is never read).
struct Params {
    len: u32,
    kind: u32,
    _p1: u32,
    _p2: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

const GELU_SCALE: f32 = 0.7978846;
const GELU_CUBIC: f32 = 0.044715;

fn gate_fn(kind: u32, x: f32) -> f32 {
    if (kind == 0u) {
        return x / (1.0 + exp(-x));
    }
    let inner = GELU_SCALE * (x + GELU_CUBIC * x * x * x);
    return 0.5 * x * (1.0 + tanh(inner));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) {
        return;
    }
    if (p.kind == 2u) {
        let r = max(gate[i], 0.0);
        out[i] = r * r;
    } else {
        out[i] = gate_fn(p.kind, gate[i]) * up[i];
    }
}

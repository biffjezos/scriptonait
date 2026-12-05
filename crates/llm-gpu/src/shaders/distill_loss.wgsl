// Distillation loss per row, plus its gradient wrt the student's logits
// already divided by t_len - mirrors llm_core::ops::distill_loss:
//
//   loss = (1 - alpha) * CE(student, target)
//        + alpha * temp^2 * KL(softmax(teacher / temp) || softmax(student / temp))
//
// Same shape as cross_entropy.wgsl: one workgroup of 256 threads per row,
// the threads splitting the vocabulary and reducing in workgroup memory.
// The teacher's logits are read-only; nothing flows back into the teacher.
//
// alpha and temp arrive as the bit patterns of f32s: the shared
// four-word parameter block is all u32.
struct Params {
    t_len: u32,
    vocab: u32,
    alpha_bits: u32,
    temp_bits: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> teacher: array<f32>;
@group(0) @binding(3) var<storage, read> targets: array<u32>;
@group(0) @binding(4) var<storage, read_write> d_logits: array<f32>;
@group(0) @binding(5) var<storage, read_write> loss_out: array<f32>;

const THREADS: u32 = 256u;

var<workgroup> partial: array<f32, 256>;

// Every thread of the workgroup must call these together: they barrier.
fn reduce_max(lane: u32, value: f32) -> f32 {
    partial[lane] = value;
    workgroupBarrier();
    for (var s: u32 = THREADS / 2u; s > 0u; s = s / 2u) {
        if (lane < s) {
            partial[lane] = max(partial[lane], partial[lane + s]);
        }
        workgroupBarrier();
    }
    let result = partial[0];
    workgroupBarrier();
    return result;
}

fn reduce_sum(lane: u32, value: f32) -> f32 {
    partial[lane] = value;
    workgroupBarrier();
    for (var s: u32 = THREADS / 2u; s > 0u; s = s / 2u) {
        if (lane < s) {
            partial[lane] = partial[lane] + partial[lane + s];
        }
        workgroupBarrier();
    }
    let result = partial[0];
    workgroupBarrier();
    return result;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let t = wid.x;
    let lane = lid.x;
    // No early return: the barriers must stay in uniform control flow.
    // An out-of-range row runs and writes nothing.
    let live = t < p.t_len;
    let base = select(0u, t * p.vocab, live);
    let count = select(0u, p.vocab, live);
    let alpha = bitcast<f32>(p.alpha_bits);
    let temp = bitcast<f32>(p.temp_bits);
    let inv_temp = 1.0 / temp;

    var lane_max_s: f32 = -3.0e38;
    var lane_max_t: f32 = -3.0e38;
    for (var v: u32 = lane; v < count; v = v + THREADS) {
        lane_max_s = max(lane_max_s, logits[base + v]);
        lane_max_t = max(lane_max_t, teacher[base + v]);
    }
    let max_s = reduce_max(lane, lane_max_s);
    let max_t = reduce_max(lane, lane_max_t);

    // Three normalizers: the student at temperature 1 (the hard term),
    // the student at `temp`, and the teacher at `temp`.
    var lane_z1: f32 = 0.0;
    var lane_zs: f32 = 0.0;
    var lane_zt: f32 = 0.0;
    for (var v: u32 = lane; v < count; v = v + THREADS) {
        let s = logits[base + v] - max_s;
        lane_z1 = lane_z1 + exp(s);
        lane_zs = lane_zs + exp(s * inv_temp);
        lane_zt = lane_zt + exp((teacher[base + v] - max_t) * inv_temp);
    }
    let z1 = reduce_sum(lane, lane_z1);
    let zs = reduce_sum(lane, lane_zs);
    let zt = reduce_sum(lane, lane_zt);
    let log_zs = log(zs);
    let log_zt = log(zt);

    // KL(teacher || student) for this row, from log-probabilities so a
    // token the teacher rules out contributes 0 rather than 0 * -inf.
    var lane_kl: f32 = 0.0;
    for (var v: u32 = lane; v < count; v = v + THREADS) {
        let log_pt = (teacher[base + v] - max_t) * inv_temp - log_zt;
        let log_ps = (logits[base + v] - max_s) * inv_temp - log_zs;
        lane_kl = lane_kl + exp(log_pt) * (log_pt - log_ps);
    }
    let kl = reduce_sum(lane, lane_kl);

    // `target` is reserved in WGSL; see cross_entropy.wgsl.
    let tgt = select(0u, targets[t], live);
    if (live && lane == 0u) {
        let hard = log(z1) + max_s - logits[base + tgt];
        loss_out[t] = (1.0 - alpha) * hard + alpha * temp * temp * kl;
    }

    let inv_t = 1.0 / f32(p.t_len);
    for (var v: u32 = lane; v < count; v = v + THREADS) {
        let s = logits[base + v] - max_s;
        let p1 = exp(s) / z1;
        let ps = exp(s * inv_temp) / zs;
        let pt = exp((teacher[base + v] - max_t) * inv_temp) / zt;
        var indicator: f32 = 0.0;
        if (v == tgt) {
            indicator = 1.0;
        }
        d_logits[base + v] =
            (alpha * temp * (ps - pt) + (1.0 - alpha) * (p1 - indicator)) * inv_t;
    }
}

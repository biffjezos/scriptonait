//! The training loss and the greedy-decoding tie-breaker, grouped
//! together because both read the same `[T, vocab]` logits layout and
//! neither belongs to just the training or just the generation caller.

/// Index of the largest value (ties broken by first occurrence).
pub fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best
}

/// Mean cross-entropy loss over `T` rows plus its gradient wrt the logits
/// (already divided by `T`, i.e. ready to use as `d_logits` for backward).
pub fn cross_entropy(logits: &[f32], targets: &[u32], t_len: usize, vocab: usize) -> (f32, Vec<f32>) {
    let mut d_logits = vec![0.0f32; t_len * vocab];
    let mut total_loss = 0.0f32;
    for t in 0..t_len {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        let mut exps = vec![0.0f32; vocab];
        for (i, &v) in row.iter().enumerate() {
            let e = (v - max).exp();
            exps[i] = e;
            sum += e;
        }
        let target = targets[t] as usize;
        let log_z = sum.ln() + max;
        total_loss += log_z - row[target];
        let d_row = &mut d_logits[t * vocab..(t + 1) * vocab];
        for i in 0..vocab {
            let p = exps[i] / sum;
            d_row[i] = (p - if i == target { 1.0 } else { 0.0 }) / t_len as f32;
        }
    }
    (total_loss / t_len as f32, d_logits)
}

/// Knowledge-distillation loss: a blend of the usual cross-entropy
/// against the real next token and the KL divergence from a frozen
/// teacher's softened distribution to the student's (Hinton et al. 2015).
///
/// `loss = (1 - alpha) * CE(student, targets)
///       + alpha * T^2 * KL(softmax(teacher / T) || softmax(student / T))`,
/// each mean-reduced over the `T` rows (`t_len`; `temperature` is the
/// softening temperature, written `temp` here to keep the two apart).
/// The `temp^2` factor keeps the soft term's gradient the same size as
/// the hard term's whatever temperature is chosen. Returns the loss and
/// its gradient wrt the student's logits, ready to feed `backward`.
///
/// `alpha` is the weight on the teacher (0 is plain `cross_entropy`, 1
/// ignores the real targets); `temp` must be positive. The teacher's
/// logits are constants: nothing flows back into the teacher.
pub fn distill_loss(
    student: &[f32],
    teacher: &[f32],
    targets: &[u32],
    t_len: usize,
    vocab: usize,
    alpha: f32,
    temp: f32,
) -> (f32, Vec<f32>) {
    let (hard_loss, hard_grad) = cross_entropy(student, targets, t_len, vocab);
    let mut soft_loss = 0.0f32;
    let mut d_logits = vec![0.0f32; t_len * vocab];
    let mut p_student = vec![0.0f32; vocab];
    let mut p_teacher = vec![0.0f32; vocab];
    for t in 0..t_len {
        let row = t * vocab..(t + 1) * vocab;
        softmax_scaled(&student[row.clone()], temp, &mut p_student);
        softmax_scaled(&teacher[row.clone()], temp, &mut p_teacher);
        for i in 0..vocab {
            // 0 * ln(0 / q) is 0: a token the teacher rules out costs nothing.
            if p_teacher[i] > 0.0 {
                soft_loss += p_teacher[i] * (p_teacher[i].ln() - p_student[i].max(f32::MIN_POSITIVE).ln());
            }
            // d/d(student logit) of temp^2 * KL = temp * (p_student - p_teacher).
            d_logits[t * vocab + i] = alpha * temp * (p_student[i] - p_teacher[i]) / t_len as f32
                + (1.0 - alpha) * hard_grad[t * vocab + i];
        }
    }
    let loss = (1.0 - alpha) * hard_loss + alpha * temp * temp * soft_loss / t_len as f32;
    (loss, d_logits)
}

/// `softmax(row / temp)` into `out`.
fn softmax_scaled(row: &[f32], temp: f32, out: &mut [f32]) {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (o, &v) in out.iter_mut().zip(row) {
        *o = ((v - max) / temp).exp();
        sum += *o;
    }
    for o in out.iter_mut() {
        *o /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::test_support::{assert_close, numerical_grad, seeded_vec};

    #[test]
    fn cross_entropy_gradient_check() {
        let t_len = 3;
        let vocab = 6;
        let logits = seeded_vec(70, t_len * vocab);
        let targets = vec![1u32, 4, 0];

        let (loss, d_logits) = cross_entropy(&logits, &targets, t_len, vocab);
        assert!(loss > 0.0);

        // d(loss)/d(logits) checked directly (loss itself is the scalar).
        let num = numerical_grad(&logits, |l| cross_entropy(l, &targets, t_len, vocab).0, 1e-3);
        assert_close(&d_logits, &num, 1e-3, "cross entropy d_logits");
    }

    #[test]
    fn cross_entropy_matches_uniform_prediction_baseline() {
        // All-zero logits -> uniform distribution -> loss = ln(vocab).
        let t_len = 1;
        let vocab = 10;
        let logits = vec![0.0f32; vocab];
        let (loss, _) = cross_entropy(&logits, &[3], t_len, vocab);
        assert!((loss - (vocab as f32).ln()).abs() < 1e-4);
    }

    #[test]
    fn distill_loss_gradient_check() {
        let (t_len, vocab) = (3, 6);
        let student = seeded_vec(71, t_len * vocab);
        let teacher = seeded_vec(72, t_len * vocab);
        let targets = vec![2u32, 0, 5];
        for &(alpha, temp) in &[(0.5f32, 2.0f32), (1.0, 1.0), (0.3, 3.0)] {
            let (_, grad) = distill_loss(&student, &teacher, &targets, t_len, vocab, alpha, temp);
            let num = numerical_grad(
                &student,
                |s| distill_loss(s, &teacher, &targets, t_len, vocab, alpha, temp).0,
                1e-3,
            );
            assert_close(&grad, &num, 2e-3, "distill d_logits");
        }
    }

    #[test]
    fn distill_with_zero_weight_is_cross_entropy() {
        let (t_len, vocab) = (2, 5);
        let student = seeded_vec(73, t_len * vocab);
        let teacher = seeded_vec(74, t_len * vocab);
        let targets = vec![1u32, 3];
        let (loss, grad) = distill_loss(&student, &teacher, &targets, t_len, vocab, 0.0, 2.0);
        let (ce, ce_grad) = cross_entropy(&student, &targets, t_len, vocab);
        assert!((loss - ce).abs() < 1e-6);
        assert_close(&grad, &ce_grad, 1e-6, "alpha 0 gradient");
    }

    #[test]
    fn distilling_from_itself_has_no_soft_term() {
        // Teacher == student: the KL term and its gradient vanish, so
        // only the hard term (scaled by 1 - alpha) is left.
        let (t_len, vocab) = (2, 5);
        let logits = seeded_vec(75, t_len * vocab);
        let targets = vec![4u32, 0];
        let (loss, grad) = distill_loss(&logits, &logits, &targets, t_len, vocab, 0.7, 2.0);
        let (ce, ce_grad) = cross_entropy(&logits, &targets, t_len, vocab);
        assert!((loss - 0.3 * ce).abs() < 1e-5);
        let expected: Vec<f32> = ce_grad.iter().map(|g| 0.3 * g).collect();
        assert_close(&grad, &expected, 1e-5, "self-distillation gradient");
    }
}

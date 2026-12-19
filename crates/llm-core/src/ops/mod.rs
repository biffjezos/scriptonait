//! The numeric primitives of the transformer are owned by hmmly-ml
//! (`hmmly-ml-llm-ops`): each forward has its exact analytic backward and a
//! gradient check there. This module re-exports them under the path the rest
//! of the workspace uses, so there is one definition.
//!
//! Every op is fallible with checked shapes; [`OrText`] turns its error into
//! the text the model functions return.
//!
//! Conventions: sequences are row-major `[T, dim]`; linear weights are
//! `[out_dim, in_dim]` with no bias (`y = x @ w^T`); there is no batch
//! dimension, the model loops one sequence at a time.

pub use hmmly_ml_llm_ops::{
    argmax, attention_bwd, attention_fwd, attention_step, band_width, cross_entropy, distill_loss, linear_bwd,
    linear_fwd, rmsnorm_bwd, rmsnorm_fwd, rope_apply, rope_apply_at, AttentionGrad, AttentionShape, HeadLayout,
};

/// An op's error as the model's error text.
pub trait OrText<T> {
    fn or_text(self) -> Result<T, String>;
}

impl<T, E: std::fmt::Display> OrText<T> for Result<T, E> {
    fn or_text(self) -> Result<T, String> {
        self.map_err(|error| error.to_string())
    }
}

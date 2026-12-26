//! hmmly-ml's deterministic PRNG, as the source of randomness that hmmly-media
//! asks its caller for.

use std::ops::{Deref, DerefMut};

use hmmly_random::{RandomSource, SeededSource};

#[derive(Debug, Clone)]
pub struct Rng(hmmly_ml_llm_ops::Rng);

impl Rng {
    pub fn seed_from_u64(seed: u64) -> Self {
        Self(hmmly_ml_llm_ops::Rng::seed_from_u64(seed))
    }
}

impl Deref for Rng {
    type Target = hmmly_ml_llm_ops::Rng;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Rng {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl RandomSource for Rng {
    fn below(&mut self, n: usize) -> Option<usize> {
        self.gen_range(n)
    }

    fn unit(&mut self) -> f32 {
        self.next_f32()
    }
}

impl SeededSource for Rng {
    fn from_seed(seed: u64) -> Self {
        Self::seed_from_u64(seed)
    }
}

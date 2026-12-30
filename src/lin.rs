//! Quantized linear layer (Q8.24 weights and activations) with exact i64 Q16.48
//! accumulation.
//!
//! The forward pass computes `out[j] = requant( sum_i W[i][j] * x[i] + bias[j] )`.
//! Because Q8.24 x Q8.24 = Q16.48 and each product is an exact i32 x i32 -> i64,
//! the *accumulation is exact* (no intermediate rounding); rounding happens only
//! once, at the Q16.48 -> Q8.24 requantization ([crate::activation::requant_q16_to_q8]:
//! round half away from zero, saturate).
//!
//! # Overflow bound
//!
//! The accumulator is i64. With weights and activations bounded by |value| <= 4
//! (bits <= 2^26) and fan-in `F`, `|sum| <= F * 2^52`; the shipped golden uses
//! |value| <= 0.5 and F <= 8, so overflow is impossible there. For F < 2^10 and
//! |value| <= 4 the bound `F * 2^52 < 2^62` holds [proved by construction].

use crate::activation::{requant_q16_to_q8, Q8};
use crate::hash::splitmix32;

/// Deterministic Q8.24 value generator: `(splitmix32(seed) as i32) >> 8`,
/// i.e. a signed fraction in [-0.5, 0.5).
#[inline]
pub fn gen_q8(seed: u32) -> Q8 {
    (splitmix32(seed) as i32) >> 8
}

/// A quantized linear layer with borrowed (no-alloc) Q8.24 weights and biases.
/// `weight` is row-major: `weight[i * out_features + j] = W[i][j]`.
#[derive(Clone, Copy)]
pub struct Linear<'a> {
    pub in_features: usize,
    pub out_features: usize,
    pub weight: &'a [Q8],
    pub bias: &'a [Q8],
}

impl<'a> Linear<'a> {
    pub const fn new(
        in_features: usize,
        out_features: usize,
        weight: &'a [Q8],
        bias: &'a [Q8],
    ) -> Self {
        Self {
            in_features,
            out_features,
            weight,
            bias,
        }
    }

    /// Linear forward: `out[j] = requant(bias[j] + sum_i W[i][j] x[i])`.
    ///
    /// **Precondition:** `x.len() == in_features`, `out.len() == out_features`,
    /// `weight.len() == in_features * out_features`, `bias.len() == out_features`.
    pub fn forward(&self, x: &[Q8], out: &mut [Q8]) {
        for (j, o) in out.iter_mut().enumerate() {
            let mut acc: i64 = (self.bias[j] as i64) << 24;
            for (i, &xi) in x.iter().enumerate() {
                acc += (self.weight[i * self.out_features + j] as i64) * (xi as i64);
            }
            *o = requant_q16_to_q8(acc);
        }
    }

    /// Linear forward followed by an exact quantized ReLU on the outputs.
    pub fn forward_relu(&self, x: &[Q8], out: &mut [Q8]) {
        self.forward(x, out);
        for o in out.iter_mut() {
            *o = crate::activation::relu_q8(*o);
        }
    }
}

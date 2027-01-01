//! # ternary-engine
//!
//! Zero-dependency, allocation-free, #[no_std] fixed-point inference core for a
//! Cortex-M33-class microcontroller, using Q32.32 arithmetic on 32-bit limbs
//! (u32 pairs / u64 intermediates — **no i128 / u128 / `__int128` anywhere**).
//!
//! ## What it provides
//!
//! * [q32::Q32] — signed Q32.32 fixed point on two 32-bit limbs; limb carry/borrow
//!   add/sub that mirrors an ARMv8-M ADDS/ADC sequence, plus a limb-based multiply.
//! * [ternary] — packed ternary ({-1,0,+1}) tiles (2 bits/trit), the Q32 projection
//!   reduce (bit-exact against the ternary-slot golden), and an alpha-scaled
//!   ternary-weight matvec.
//! * [delta_slot] — the 48-byte gridclaw-wire DELTA_SLOT (tag 11) layout + FNV-1a128
//!   receipt, so the reference golden slot is reproduced byte-for-byte.
//! * [lin] — a quantized linear / MLP layer (Q8.24 weights and activations, exact
//!   i64 Q16.48 accumulation, documented requantization).
//! * [activation] — quantized ReLU (exact) and a deterministic fixed-point sigmoid
//!   approximation (piecewise-linear).
//! * [gru] — a small fixed-point GRU cell interface (experimental recurrent-cell interface).
//! * [hash] — FNV-1a128 in 32-bit limbs and splitmix32 (deterministic inputs).
//!
//! ## Safety and limits
//!
//! The crate is #[no_std], uses no alloc, and forbids unsafe. All arithmetic is
//! pure integer. Overflow behaviour is documented per operation (wrapping for the
//! Q32.32 core, saturation only at the activation requantization boundary).
//!
//! This is an *inference* kernel: it proves the bit-exact transport + arithmetic
//! link (GPU projection study -> M33-style consumer) and provides deterministic
//! fixed-point matvec/MLP primitives. It is **not** a trained model, and its
//! sigmoid is an approximation, not a libm-exact function. See README.md and
//! RESULTS.md for the honest-limit labels.

#![no_std]
#![forbid(unsafe_code)]

// Test-only std: the additive 0.2.0 modules ([pull], [ring], [wire]) carry
// in-crate unit tests that use std asserts. The shipped library build stays
// #[no_std] with zero std linkage; this attribute is cfg(test)-gated only.
#[cfg(test)]
extern crate std;

pub mod activation;
pub mod delta_slot;
pub mod gru;
pub mod hash;
pub mod lin;
pub mod pull;
pub mod q32;
pub mod ring;
pub mod ternary;
pub mod wire;

pub use activation::{relu_q8, requant_q16_to_q8, sigmoid_q8, tanh_q8, Q8};
pub use delta_slot::{DeltaSlot, DELTA_SLOT_LEN};
pub use hash::{fnv1a128, splitmix32, Fnv1a128};
pub use lin::Linear;
pub use pull::{
    pull_candidate_limb, pull_from_lattice, pull_query, pull_query_candidate, PullReport, PullSpec,
    Verdict, MAX_PHYS,
};
pub use q32::Q32;
pub use ring::{deflate_step_ops, Limb, RingCoord, MAX_DEG_D, MAX_DIM_N};
pub use ternary::{
    code_to_weight, mag_word, tile_word, try_matvec, try_matvec_alpha, try_project, ReservedCode,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
pub use wire::{
    AlgebraSpec, WireError, ALGEBRA_SPEC_LEN, ALGEBRA_SPEC_MAGIC, ALGEBRA_SPEC_VERSION,
};

/// Typed runtime errors for the additive 0.2.0 inverse-pull surface
/// ([ring], [pull]). The published 0.1.0 Q32 surface wraps on overflow;
/// this surface never wraps silently — overflow is reported with the
/// generation depth reached (the runtime-visible g_max of AUDIT-M4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PullError {
    /// A checked ring operation overflowed the limb width at deflation /
    /// inflation depth `depth` (steps completed before the failing step).
    DepthOverflow {
        /// Generation depth reached (number of successful steps before overflow).
        depth: u32,
    },
    /// A checked Q32 operation overflowed the Q32.32 range during lifting or
    /// projection at generation depth `depth`.
    Q32Overflow {
        /// Generation depth reached when the projection overflowed.
        depth: u32,
    },
    /// The lift (physical query -> nearest lattice point) overflowed or left
    /// the i32 lattice range.
    LiftOverflow,
    /// Specification violates a structural bound (N > MAX_DIM_N, D > MAX_DEG_D,
    /// N > 6 for ternary enumeration, |c0| != 1, D < 1, phys_d > N).
    BadSpec,
}

impl core::fmt::Display for PullError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PullError::DepthOverflow { depth } => {
                write!(f, "ring arithmetic overflow at generation depth {}", depth)
            }
            PullError::Q32Overflow { depth } => {
                write!(f, "Q32 projection overflow at generation depth {}", depth)
            }
            PullError::LiftOverflow => f.write_str("lift overflow"),
            PullError::BadSpec => f.write_str("invalid inverse-pull specification"),
        }
    }
}

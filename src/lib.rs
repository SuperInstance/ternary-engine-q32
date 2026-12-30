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

pub mod activation;
pub mod delta_slot;
pub mod gru;
pub mod hash;
pub mod lin;
pub mod q32;
pub mod ternary;

pub use activation::{relu_q8, requant_q16_to_q8, sigmoid_q8, tanh_q8, Q8};
pub use delta_slot::{DeltaSlot, DELTA_SLOT_LEN};
pub use hash::{fnv1a128, splitmix32, Fnv1a128};
pub use lin::Linear;
pub use q32::Q32;
pub use ternary::{code_to_weight, mag_word, tile_word};

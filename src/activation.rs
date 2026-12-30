//! Quantized activation functions and the Q8.24 requantization rule.
//!
//! `Q8` is a signed 32-bit fixed point with **24 fraction bits** (value = bits / 2^24,
//! range [-128, 128)). It is the activation/weight type for [crate::lin] and [crate::gru].
//!
//! # Requantization rule (the only place rounding + saturation occur)
//!
//! [requant_q16_to_q8] converts a Q16.48 accumulator (i64) to Q8.24:
//! **round half away from zero** (ties round away from zero), then **saturate** to the
//! full Q8.24 range ([-2^31, 2^31 - 1] in bits, i.e. value [-128, 128)). All other
//! Q32.32 arithmetic in this crate wraps (see [crate::q32]); saturation is confined
//! to this activation boundary.

/// Signed Q8.24 fixed point (value = bits / 2^24).
pub type Q8 = i32;

/// One in Q8.24.
pub const Q8_ONE: Q8 = 1 << 24;

/// Q16.48 -> Q8.24. Round half away from zero; saturate to the Q8.24 range.
pub fn requant_q16_to_q8(x: i64) -> Q8 {
    const HALF: i64 = 1 << 23;
    let r = if x >= 0 {
        (x.saturating_add(HALF)) >> 24
    } else {
        -((x.saturating_neg().saturating_add(HALF)) >> 24)
    };
    if r > i32::MAX as i64 {
        i32::MAX
    } else if r < i32::MIN as i64 {
        i32::MIN
    } else {
        r as Q8
    }
}

/// Exact quantized ReLU on Q8.24.
#[inline]
pub fn relu_q8(x: Q8) -> Q8 {
    if x < 0 {
        0
    } else {
        x
    }
}

// Sigmoid piecewise-linear approximation: knots at every integer k in -8..=8,
// value sigmoid(k) = 1/(1+e^-k) rounded to Q8.24; between knots, linear with the
// Q8.24 segment slope. Symmetric by construction (Y[-k] = (1<<24)-Y[k],
// S[-k] = S[k]). Constants precomputed in scripts/derive_sigmoid.py.

/// Sigmoid Q8.24 values at the non-negative knots k = 0..=8.
const Y0: [Q8; 9] = [
    0x0080_0000, // 0
    0x00bb_26a8, // 1
    0x00e1_7beb, // 2
    0x00f3_dbe6, // 3
    0x00fb_6541, // 4
    0x00fe_4961, // 5
    0x00ff_5df4, // 6
    0x00ff_c44b, // 7
    0x00ff_ea06, // 8
];
/// Segment slopes (Q8.24) for segments [0,1]..[7,8]; reused for mirrored segments.
const SLOPE: [Q8; 8] = [
    0x003b_26a8, // [0,1]
    0x0026_5543, // [1,2]
    0x0012_5ffb, // [2,3]
    0x0007_895c, // [3,4]
    0x0002_e41f, // [4,5]
    0x0001_1494, // [5,6]
    0x0000_6657, // [6,7]
    0x0000_25bb, // [7,8]
];

/// Sigmoid value at a non-negative knot 0..=8.
#[inline]
const fn knot_y(k: i64) -> Q8 {
    Y0[k as usize]
}

/// Slope of the unit segment whose non-negative mirror index is k (0..=7).
#[inline]
const fn knot_slope_nonneg(k: i64) -> Q8 {
    SLOPE[k as usize]
}

/// Deterministic fixed-point sigmoid approximation, piecewise-linear with knots at
/// every integer. Input is Q16.48; output is Q8.24 in [0, 1]. Monotone non-decreasing;
/// symmetric to ~1 ulp. Saturates to 0/1 for |x| >= 8.
///
/// This is an *approximation* ([design]), not a libm-exact sigmoid; max absolute
/// error (measured against an f64 oracle in the test suite) is ~1.1% of full scale.
pub fn sigmoid_q8(x: i64) -> Q8 {
    const LO: i64 = -8 << 48;
    const HI: i64 = 8 << 48;
    let xc = x.clamp(LO, HI);
    if xc == LO {
        return 0;
    }
    if xc == HI {
        return Q8_ONE;
    }
    let k = xc >> 48; // floor, in [-8, 7]
    let t = xc - (k << 48); // Q16.48, [0, 2^48)
    let u = (t >> 16) as u32; // Q0.32 fraction of the unit segment, [0, 2^32)
    let (y0, slope) = if k < 0 {
        (Q8_ONE - knot_y(-k), knot_slope_nonneg(-k - 1))
    } else {
        (knot_y(k), knot_slope_nonneg(k))
    };
    let delta = (slope as i64 * u as i64) >> 32; // Q8.24
    y0 + delta as Q8
}

/// Deterministic fixed-point tanh, via tanh(x) = 2*sigmoid(2x) - 1.
/// Input Q16.48, output Q8.24 in [-1, 1]. Saturates for |x| >= 4.
pub fn tanh_q8(x: i64) -> Q8 {
    let xc = x.clamp(-(4i64 << 48), 4i64 << 48);
    let s = sigmoid_q8(xc << 1); // 2x in [-8, 8]
    (s << 1) - Q8_ONE
}

//! Linear/MLP layer and activation tests.

mod common;

use common::Rng;
use ternary_engine::activation::{relu_q8, requant_q16_to_q8, sigmoid_q8, tanh_q8, Q8, Q8_ONE};
use ternary_engine::lin::{gen_q8, Linear};

/// Independent requant reference (i128 formulation).
fn requant_ref(x: i128) -> Q8 {
    let r = if x >= 0 {
        (x + (1i128 << 23)) >> 24
    } else {
        -((-x + (1i128 << 23)) >> 24)
    };
    r.clamp(i32::MIN as i128, i32::MAX as i128) as Q8
}

#[test]
fn requant_rounds_half_away_from_zero_and_saturates() {
    assert_eq!(requant_q16_to_q8(0), 0);
    assert_eq!(requant_q16_to_q8(1i64 << 48), 1 << 24); // value 1
    assert_eq!(requant_q16_to_q8(-(1i64 << 48)), -(1 << 24));
    assert_eq!(requant_q16_to_q8(1i64 << 24), 1); // value 2^-24 -> bits 1
                                                  // tie: x / 2^24 = 0.5 exactly (low 24 bits == 2^23) -> round half away from zero
    assert_eq!(requant_q16_to_q8(1i64 << 23), 1);
    assert_eq!(requant_q16_to_q8(-(1i64 << 23)), -1);
    // just below tie stays down
    assert_eq!(requant_q16_to_q8((1i64 << 23) - 1), 0);
    // saturation
    assert_eq!(requant_q16_to_q8(200i64 << 48), i32::MAX);
    assert_eq!(requant_q16_to_q8(-200i64 << 48), i32::MIN);
}

#[test]
fn requant_matches_i128_reference() {
    let mut rng = Rng::new(0x7E01);
    for _ in 0..200_000 {
        // bounded accumulator in the safe Q16.48 range
        let x = (rng.next_u64() as i64) >> 6; // |x| < 2^58
        let s = if (rng.next_u32() & 1) == 0 { x } else { -x };
        assert_eq!(requant_q16_to_q8(s), requant_ref(s as i128), "x={s}");
    }
}

#[test]
fn relu_is_exact() {
    assert_eq!(relu_q8(-5), 0);
    assert_eq!(relu_q8(0), 0);
    assert_eq!(relu_q8(3), 3);
    assert_eq!(relu_q8(i32::MIN), 0);
    assert_eq!(relu_q8(i32::MAX), i32::MAX);
}

fn f64_sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn sigmoid_is_monotone_symmetric_and_bounded() {
    let n = 4000i64;
    let step = (16i64 << 48) / n;
    let mut prev = i32::MIN;
    for i in 0..n {
        // x in [-8, 8] Q16.48
        let x = -8i64 * (1 << 48) + i * step;
        let y = sigmoid_q8(x);
        assert!((0..=Q8_ONE).contains(&y), "range y={y}");
        assert!(y >= prev, "monotone at x={x}: {y} < {prev}");
        prev = y;
        // symmetry to a few Q8.24 ulps
        let yneg = sigmoid_q8(-x);
        let sum = y as i64 + yneg as i64;
        assert!(
            (sum - Q8_ONE as i64).abs() <= 4,
            "symmetry at x={x}: {sum} vs {Q8_ONE}"
        );
    }
    // clamp
    assert_eq!(sigmoid_q8(-(8i64 << 48) - 1000), 0);
    assert_eq!(sigmoid_q8((8i64 << 48) + 1000), Q8_ONE);
    assert_eq!(sigmoid_q8(0), Q8_ONE / 2);
}

#[test]
fn sigmoid_max_error_bounded_vs_f64() {
    let mut worst = 0.0f64;
    let mut worst_x = 0i64;
    let n = 20000i64;
    let step = (16i64 << 48) / n;
    for i in 0..n {
        let x = -8i64 * (1 << 48) + i * step;
        let approx = sigmoid_q8(x) as f64 / Q8_ONE as f64;
        let true_v = f64_sigmoid(x as f64 / (1i64 << 48) as f64);
        let err = (approx - true_v).abs();
        if err > worst {
            worst = err;
            worst_x = x;
        }
    }
    // piecewise-linear with unit knots: expect ~1.2% max absolute error.
    assert!(worst < 0.02, "worst={worst} at x={worst_x}");
}

#[test]
fn tanh_is_odd_and_bounded() {
    assert_eq!(tanh_q8(0), 0);
    assert!(tanh_q8(100i64 << 48) > Q8_ONE - (1 << 12), "saturates high");
    assert!(
        tanh_q8(-(100i64 << 48)) < -(Q8_ONE - (1 << 12)),
        "saturates low"
    );
    let n = 2000i64;
    let step = (8i64 << 48) / n;
    for i in 0..n {
        let x = -4i64 * (1 << 48) + i * step;
        let a = tanh_q8(x);
        let b = tanh_q8(-x);
        assert!((a as i64 + b as i64).abs() <= 4, "odd at x={x}");
        assert!((-(Q8_ONE)..=Q8_ONE).contains(&a), "range a={a}");
    }
}

#[test]
fn gen_q8_is_deterministic_and_in_half_range() {
    for seed in [0u32, 1, 0xDE03, 0xFFFF_FFFF] {
        let a = gen_q8(seed);
        let b = gen_q8(seed);
        assert_eq!(a, b);
        assert!(
            (-(1 << 23)..(1 << 23)).contains(&a),
            "gen_q8({seed})={a} out of [-0.5,0.5)"
        );
    }
}

/// Independent i128-oracle forward pass.
fn forward_ref(w: &[Q8], b: &[Q8], x: &[Q8], in_f: usize, out_f: usize) -> Vec<Q8> {
    let mut out = vec![0i32; out_f];
    for j in 0..out_f {
        let mut acc: i128 = (b[j] as i128) << 24;
        for i in 0..in_f {
            acc += (w[i * out_f + j] as i128) * (x[i] as i128);
        }
        out[j] = requant_ref(acc);
    }
    out
}

#[test]
fn linear_forward_matches_i128_reference() {
    let mut rng = Rng::new(0x11EA);
    for &(in_f, out_f) in &[(4usize, 8usize), (8, 3), (1, 1), (16, 16)] {
        let w: Vec<Q8> = (0..in_f * out_f).map(|_| gen_q8(rng.next_u32())).collect();
        let b: Vec<Q8> = (0..out_f).map(|_| gen_q8(rng.next_u32())).collect();
        let x: Vec<Q8> = (0..in_f).map(|_| gen_q8(rng.next_u32())).collect();
        let layer = Linear::new(in_f, out_f, &w, &b);
        let mut got = vec![0i32; out_f];
        layer.forward(&x, &mut got);
        assert_eq!(got, forward_ref(&w, &b, &x, in_f, out_f));
    }
}

#[test]
fn linear_forward_relu_matches_reference() {
    let w: Vec<Q8> = (0..4 * 8).map(|i| gen_q8(0x1000 + i as u32)).collect();
    let b: Vec<Q8> = (0..8).map(|i| gen_q8(0x2000 + i as u32)).collect();
    let x: Vec<Q8> = (0..4).map(|i| gen_q8(0x3000 + i as u32)).collect();
    let layer = Linear::new(4, 8, &w, &b);
    let mut out = vec![0i32; 8];
    layer.forward_relu(&x, &mut out);
    let plain = forward_ref(&w, &b, &x, 4, 8);
    for (j, &o) in out.iter().enumerate() {
        assert_eq!(o, relu_q8(plain[j]));
    }
}

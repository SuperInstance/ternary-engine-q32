//! Q32.32 limb arithmetic validated against i64 / i128 oracles.

mod common;

use common::Rng;
use ternary_engine::q32::Q32;

fn q32_add_frac_ref(a: Q32, f: u32) -> Q32 {
    Q32::from_bits(a.to_bits().wrapping_add(f as u64))
}
fn q32_sub_frac_ref(a: Q32, f: u32) -> Q32 {
    Q32::from_bits(a.to_bits().wrapping_sub(f as u64))
}

/// i128 oracle for Q32.32 x Q32.32 -> Q32.32 (round half away from zero, wrap).
fn q32_mul_ref(a: Q32, b: Q32) -> Q32 {
    let a128 = (a.to_bits() as i64) as i128;
    let b128 = (b.to_bits() as i64) as i128;
    let prod = a128 * b128;
    let rounded = if prod >= 0 {
        (prod + (1i128 << 31)) >> 32
    } else {
        -((-prod + (1i128 << 31)) >> 32)
    };
    Q32::from_bits(rounded as u64)
}

#[test]
fn add_sub_frac_match_u64_oracle() {
    let mut rng = Rng::new(0xADD5);
    // edge cases
    let edges = [
        Q32::ZERO,
        Q32::ONE,
        Q32::MAX,
        Q32::MIN,
        Q32::HALF,
        Q32::NEG_ONE,
        Q32::from_bits(0xFFFF_FFFF_FFFF_FFFF),
        Q32::from_bits(0x8000_0000_0000_0000),
    ];
    for &a in &edges {
        for f in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF] {
            let mut x = a;
            x.add_frac(f);
            assert_eq!(x, q32_add_frac_ref(a, f), "add a={a:?} f={f:#x}");
            let mut y = a;
            y.sub_frac(f);
            assert_eq!(y, q32_sub_frac_ref(a, f), "sub a={a:?} f={f:#x}");
        }
    }
    for _ in 0..100_000 {
        let a = Q32::from_bits(rng.next_u64());
        let f = rng.next_u32();
        let mut x = a;
        x.add_frac(f);
        assert_eq!(x, q32_add_frac_ref(a, f));
        let mut y = a;
        y.sub_frac(f);
        assert_eq!(y, q32_sub_frac_ref(a, f));
    }
}

#[test]
fn mul_matches_i128_oracle() {
    let mut rng = Rng::new(0x4D55_4C00);
    let edges = [
        Q32::ZERO,
        Q32::ONE,
        Q32::NEG_ONE,
        Q32::HALF,
        Q32::MIN,
        Q32::MAX,
        Q32::from_bits(0x0000_0000_8000_0000), // +0.5
        Q32::from_bits(0xFFFF_FFFF_8000_0000), // -0.5
        Q32::from_bits(0x0000_0001_0000_0000), // 1 + 2^-32
        Q32::from_bits(0xFFFF_FFFF_FFFF_FFFF),
    ];
    for &a in &edges {
        for &b in &edges {
            assert_eq!(a * b, q32_mul_ref(a, b), "mul {a:?} * {b:?}");
        }
    }
    for _ in 0..200_000 {
        let a = Q32::from_bits(rng.next_u64());
        let b = Q32::from_bits(rng.next_u64());
        assert_eq!(a * b, q32_mul_ref(a, b), "mul {a:?} * {b:?}");
    }
}

#[test]
fn mul_frac_matches_oracle() {
    let mut rng = Rng::new(0xFACC);
    for _ in 0..50_000 {
        let a = Q32::from_bits(rng.next_u64());
        let f = rng.next_u32();
        assert_eq!(a.mul_frac(f), q32_mul_ref(a, Q32::from_frac(f)));
    }
}

#[test]
fn wrapping_add_sub_neg_are_limb_two_complement() {
    let mut rng = Rng::new(0x0BAD);
    for _ in 0..50_000 {
        let a = Q32::from_bits(rng.next_u64());
        let b = Q32::from_bits(rng.next_u64());
        assert_eq!(
            a.wrapping_add(b),
            Q32::from_bits(a.to_bits().wrapping_add(b.to_bits()))
        );
        assert_eq!(
            a.wrapping_sub(b),
            Q32::from_bits(a.to_bits().wrapping_sub(b.to_bits()))
        );
        assert_eq!(a.wrapping_neg(), Q32::from_bits(a.to_bits().wrapping_neg()));
    }
    // add_frac accumulates exactly like repeated wrapping_add of a fractional unit
    let mut acc = Q32::ZERO;
    for i in 0..1000u32 {
        acc.add_frac(i);
    }
    let mut ref_acc = Q32::ZERO;
    for i in 0..1000u32 {
        ref_acc = ref_acc.wrapping_add(Q32::from_frac(i));
    }
    assert_eq!(acc, ref_acc);
}

#[test]
fn ordering_and_sign() {
    assert!(Q32::NEG_ONE < Q32::ZERO);
    assert!(Q32::ZERO < Q32::ONE);
    assert!(Q32::HALF < Q32::ONE);
    assert!(Q32::MIN < Q32::MAX);
    assert!(Q32::from_i32(-5) < Q32::from_i32(3));
    assert!(Q32::NEG_ONE.is_negative());
    assert!(!Q32::ONE.is_negative());
    assert!(Q32::MIN.is_negative());
}

#[test]
fn constants_have_documented_values() {
    assert_eq!(Q32::ONE.to_bits(), 0x0000_0001_0000_0000);
    assert_eq!(Q32::HALF.to_bits(), 0x0000_0000_8000_0000);
    assert_eq!(Q32::NEG_ONE.to_bits(), 0xFFFF_FFFF_0000_0000);
    assert_eq!(Q32::MIN.to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(Q32::MAX.to_bits(), 0x7FFF_FFFF_FFFF_FFFF);
    assert_eq!(Q32::from_i32(42).to_bits(), 42u64 << 32);
    assert_eq!(Q32::from_i32(-1).to_bits(), 0xFFFF_FFFF_0000_0000);
}

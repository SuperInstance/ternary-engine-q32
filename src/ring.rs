//! Exact register-resident ring state in Z[lambda]^N and the checked
//! companion / inverse-companion steps (additive 0.2.0 surface, ported from
//! the P0.2 inverse-pull spike under the house law of REVIEW.md §4.1).
//!
//! Translation of the reference spec (`src-inverse-pull.md` §1B, §2) under
//! house law: the reference's `wrapping_sub`/`wrapping_mul` become checked
//! operations; overflow returns [crate::PullError::DepthOverflow] carrying the
//! generation depth reached, so the AUDIT-M4 silent wrap at g = 47 (i32) /
//! g = 93 (i64) for lambda = phi is a typed, observable stop.
//!
//! For lambda^D = sum_{k=0}^{D-1} c_k lambda^k with c0 in {-1, +1}:
//! * inflate (multiply by lambda): `x'_0 = c0*x_{D-1}`,
//!   `x'_k = x_{k-1} + c_k*x_{D-1}`;
//! * deflate (multiply by lambda^-1, zero division):
//!   `x'_{D-1} = c0*x_0`, `x'_k = x_{k+1} - c0*c_{k+1}*x_0`.
//!
//! deflate(inflate(x)) == x exactly while the coefficients fit the limb.
//!
//! House-law delta over the P0.2 source: the algebraic descriptor is now the
//! fixed-width [crate::wire::AlgebraSpec] (`dim_n`/`deg_d` are `u32`, never
//! `usize` — REVIEW.md §1 A2), so this module's bounds are `u32` throughout.

use crate::ternary::{code_to_weight, trit_code};
use crate::wire::AlgebraSpec;
use crate::PullError;

/// Maximum embedding dimension (reference MAX_DIM_N); array dimension.
pub const MAX_DIM_N: usize = 16;
/// Maximum algebraic degree (reference MAX_DEG_D); array dimension.
pub const MAX_DEG_D: usize = 8;

/// Trit value of a packed 2-bit delta code at trit index `i` (published
/// convention: 00 -> 0, 01 -> +1, 10 -> -1, 11 -> reserved -> 0).
#[inline]
const fn delta_step(word: u32, i: u32) -> i32 {
    code_to_weight(trit_code(word, i))
}

/// Checked fixed-width limb arithmetic. Implemented for i32 and i64 so the
/// regime table can measure both widths through one code path.
pub trait Limb: Copy + PartialEq + core::fmt::Debug {
    /// Zero.
    fn zero() -> Self;
    /// From a small integer coefficient (specs use small c_k).
    fn from_i32(v: i32) -> Self;
    /// Checked add.
    fn cadd(self, o: Self) -> Option<Self>;
    /// Checked sub.
    fn csub(self, o: Self) -> Option<Self>;
    /// Checked mul.
    fn cmul(self, o: Self) -> Option<Self>;
    /// Widen to i64 for magnitude reporting (exact for i32 and i64).
    fn to_i64(self) -> i64;
    /// Checked construction from an i64 lattice coordinate.
    fn from_i64_checked(v: i64) -> Option<Self>;
}

impl Limb for i32 {
    fn zero() -> Self {
        0
    }
    fn from_i32(v: i32) -> Self {
        v
    }
    fn cadd(self, o: Self) -> Option<Self> {
        self.checked_add(o)
    }
    fn csub(self, o: Self) -> Option<Self> {
        self.checked_sub(o)
    }
    fn cmul(self, o: Self) -> Option<Self> {
        self.checked_mul(o)
    }
    fn to_i64(self) -> i64 {
        self as i64
    }
    fn from_i64_checked(v: i64) -> Option<Self> {
        if v < i32::MIN as i64 || v > i32::MAX as i64 {
            None
        } else {
            Some(v as i32)
        }
    }
}

impl Limb for i64 {
    fn zero() -> Self {
        0
    }
    fn from_i32(v: i32) -> Self {
        v as i64
    }
    fn cadd(self, o: Self) -> Option<Self> {
        self.checked_add(o)
    }
    fn csub(self, o: Self) -> Option<Self> {
        self.checked_sub(o)
    }
    fn cmul(self, o: Self) -> Option<Self> {
        self.checked_mul(o)
    }
    fn to_i64(self) -> i64 {
        self
    }
    fn from_i64_checked(v: i64) -> Option<Self> {
        Some(v)
    }
}

/// O(1) register-resident algebraic state in Z[lambda]^N (reference
/// RingCoord): a fixed N x D stack array, no heap, no tree nodes.
#[derive(Clone, Copy, Debug)]
pub struct RingCoord<L: Limb> {
    /// Coordinate i, coefficient of lambda^k in slot `[i][k]`.
    pub x: [[L; MAX_DEG_D]; MAX_DIM_N],
}

impl<L: Limb> RingCoord<L> {
    /// Zero state.
    pub fn zero() -> Self {
        RingCoord {
            x: [[L::zero(); MAX_DEG_D]; MAX_DIM_N],
        }
    }

    /// Initialize from a lifted integer lattice point n in Z^N (coefficient
    /// of lambda^0 only), as in the reference `from_lattice`.
    pub fn from_lattice(n: &[i32], dim_n: u32) -> Self {
        let mut s = Self::zero();
        let mut i = 0u32;
        while i < dim_n && (i as usize) < n.len() {
            s.x[i as usize][0] = L::from_i32(n[i as usize]);
            i += 1;
        }
        s
    }

    /// Initialize from i64 lattice coordinates with checked limb conversion
    /// (deep-generation regime entry: coordinates may exceed i32).
    pub fn from_lattice_wide(n: &[i64], dim_n: u32) -> Result<Self, PullError> {
        let mut s = Self::zero();
        let mut i = 0u32;
        while i < dim_n && (i as usize) < n.len() {
            s.x[i as usize][0] =
                L::from_i64_checked(n[i as usize]).ok_or(PullError::DepthOverflow { depth: 0 })?;
            i += 1;
        }
        Ok(s)
    }

    /// Apply a packed 2-bit ternary delta to the lambda^0 coefficients
    /// (reference `apply_ternary_delta`, checked).
    pub fn apply_ternary_delta(&mut self, packed: u32, dim_n: u32) -> Result<(), PullError> {
        let mut i = 0u32;
        while i < dim_n {
            let step = delta_step(packed, i);
            if step != 0 {
                self.x[i as usize][0] = self.x[i as usize][0]
                    .cadd(L::from_i32(step))
                    .ok_or(PullError::DepthOverflow { depth: 0 })?;
            }
            i += 1;
        }
        Ok(())
    }

    /// One exact forward companion step (multiply every coordinate by lambda),
    /// checked. `depth` is the step index about to be executed, carried into
    /// any overflow error.
    pub fn inflate_step(&mut self, spec: &AlgebraSpec, depth: u32) -> Result<(), PullError> {
        let ov = PullError::DepthOverflow { depth };
        let n = spec.dim_n;
        let d = spec.deg_d;
        let c0 = L::from_i32(spec.c0);
        let mut i = 0u32;
        while i < n {
            let top = self.x[i as usize][(d - 1) as usize];
            let mut k = d - 1;
            while k >= 1 {
                let ck = L::from_i32(spec.coeffs[k as usize]);
                let t = ck.cmul(top).ok_or(ov)?;
                self.x[i as usize][k as usize] =
                    self.x[i as usize][(k - 1) as usize].cadd(t).ok_or(ov)?;
                k -= 1;
            }
            self.x[i as usize][0] = c0.cmul(top).ok_or(ov)?;
            i += 1;
        }
        Ok(())
    }

    /// One exact inverse-companion deflation step (multiply every coordinate
    /// by lambda^-1), zero division, checked. This is the reference
    /// `deflate_step` with every `wrapping_*` replaced by checked semantics.
    pub fn deflate_step(&mut self, spec: &AlgebraSpec, depth: u32) -> Result<(), PullError> {
        let ov = PullError::DepthOverflow { depth };
        let n = spec.dim_n;
        let d = spec.deg_d;
        let s = spec.c0;
        let mut i = 0u32;
        while i < n {
            let x0 = self.x[i as usize][0];
            let mut k = 0u32;
            while k < d - 1 {
                // x'_k = x_{k+1} - c0*c_{k+1}*x0
                let c = L::from_i32(s * spec.coeffs[(k + 1) as usize]);
                let t = c.cmul(x0).ok_or(ov)?;
                self.x[i as usize][k as usize] =
                    self.x[i as usize][(k + 1) as usize].csub(t).ok_or(ov)?;
                k += 1;
            }
            self.x[i as usize][(d - 1) as usize] = L::from_i32(s).cmul(x0).ok_or(ov)?;
            i += 1;
        }
        Ok(())
    }

    /// Walk `generations` deflation steps in place; on overflow return the
    /// typed depth reached (steps completed). O(1) memory: one register array.
    pub fn deflate_walk(&mut self, spec: &AlgebraSpec, generations: u32) -> Result<(), PullError> {
        let mut g = 0u32;
        while g < generations {
            self.deflate_step(spec, g)?;
            g += 1;
        }
        Ok(())
    }

    /// Walk `generations` inflation steps in place (forward companion).
    pub fn inflate_walk(&mut self, spec: &AlgebraSpec, generations: u32) -> Result<(), PullError> {
        let mut g = 0u32;
        while g < generations {
            self.inflate_step(spec, g)?;
            g += 1;
        }
        Ok(())
    }

    /// Maximum |coefficient| over the active N x D block (i64 magnitude).
    pub fn max_abs_coeff(&self, spec: &AlgebraSpec) -> i64 {
        let mut m = 0i64;
        let mut i = 0u32;
        while i < spec.dim_n {
            let mut k = 0u32;
            while k < spec.deg_d {
                let v = self.x[i as usize][k as usize].to_i64();
                let a = if v == i64::MIN { i64::MAX } else { v.abs() };
                if a > m {
                    m = a;
                }
                k += 1;
            }
            i += 1;
        }
        m
    }
}

/// Limb-operations performed by one deflate step on an N x D block, counted
/// the way AUDIT-M4 counts them: each checked mul/sub/add is one limb-op.
/// Per coordinate: (D-1) muls + (D-1) subs + 1 mul = 2D-1; times N.
pub const fn deflate_step_ops(n: u32, d: u32) -> u64 {
    (n as u64) * (2 * d as u64 - 1)
}

/// Words needed to pack N trits (published 16-trit words).
pub const fn delta_words(n: u32) -> u32 {
    (n + crate::ternary::TRITS_PER_WORD - 1) / crate::ternary::TRITS_PER_WORD
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PullError;

    /// Z[phi]: lambda^2 = lambda + 1 (c0 = +1, coeffs [1, 1]).
    fn phi_spec() -> AlgebraSpec {
        AlgebraSpec::new(2, 2, &[1, 1]).unwrap()
    }

    /// splitmix64, seeded (test-only deterministic PRNG; no RNG crate).
    fn splitmix64(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(1);
            splitmix64(self.0)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
        fn coeff(&mut self, range: i64) -> i64 {
            (self.next() % (2 * range as u64 + 1)) as i64 - range
        }
    }

    /// (name, D, coefficients) covering D in {2,3,4} and c0 in {+1,-1}
    /// (ported from the P0.2 property suite).
    const ALGEBRAS: &[(&str, u32, &[i32])] = &[
        ("phi", 2, &[1, 1]),              // lambda^2 = lambda + 1, c0=+1
        ("silver", 2, &[1, 2]),           // lambda^2 = 2 lambda + 1, c0=+1
        ("phi2", 2, &[-1, 3]),            // lambda^2 = 3 lambda - 1, c0=-1
        ("2+sqrt3", 2, &[-1, 4]),         // lambda^2 = 4 lambda - 1, c0=-1
        ("plastic", 3, &[1, 1, 0]),       // lambda^3 = lambda + 1, c0=+1
        ("d3neg", 3, &[-1, 2, 1]),        // lambda^3 = lambda^2 + 2 lambda - 1, c0=-1
        ("tetranacci", 4, &[1, 1, 1, 1]), // lambda^4 = lambda^3+lambda^2+lambda+1, c0=+1
        ("d4neg", 4, &[-1, 0, 0, 1]),     // lambda^4 = lambda^3 + 1, c0=-1
    ];

    fn roundtrip<L: Limb>(cases_per_alg: usize, seed: u64) -> u64 {
        let mut rng = Rng(seed);
        let mut checks = 0u64;
        for &(name, d, coeffs) in ALGEBRAS {
            let n = d; // companion embedding N = D
            let spec = AlgebraSpec::new(n, d, coeffs).unwrap();
            for _ in 0..cases_per_alg {
                let mut x: RingCoord<L> = RingCoord::zero();
                for i in 0..n {
                    for k in 0..d {
                        x.x[i as usize][k as usize] = L::from_i32(rng.coeff(1000) as i32);
                    }
                }
                let t = 1 + rng.below(8) as u32; // depth 1..8
                let orig = x;
                // inflate then deflate: exact identity while coefficients fit.
                let up = x.inflate_walk(&spec, t);
                if up.is_ok() {
                    let down = x.deflate_walk(&spec, t);
                    checks += 1;
                    assert!(
                        down.is_ok() && x.x == orig.x,
                        "roundtrip fail {} t={}",
                        name,
                        t
                    );
                } else {
                    // overflow must be typed with a depth < t
                    match up {
                        Err(PullError::DepthOverflow { depth }) => assert!(depth < t),
                        other => panic!("unexpected {:?}", other),
                    }
                }
                // deflate then inflate: also an exact identity (lambda is a unit).
                let mut y = orig;
                let down = y.deflate_walk(&spec, t);
                if down.is_ok() {
                    let up2 = y.inflate_walk(&spec, t);
                    checks += 1;
                    assert!(
                        up2.is_ok() && y.x == orig.x,
                        "reverse roundtrip fail {}",
                        name
                    );
                }
            }
        }
        checks
    }

    #[test]
    fn roundtrip_seeded_i32() {
        // 8 algebras x 1250 = 10_000 seeded cases per width (each up to 2
        // identity checks); scaled down from P0.2's 100k for spike speed —
        // same seed, same algebras, same property.
        let checks = roundtrip::<i32>(1250, 0x1F5E_ED02);
        assert!(checks >= 10_000, "checks {} < 10_000", checks);
    }

    #[test]
    fn roundtrip_seeded_i64() {
        let checks = roundtrip::<i64>(1250, 0x1F5E_ED02);
        assert!(checks >= 10_000, "checks {} < 10_000", checks);
    }

    #[test]
    fn wrap_depth_golden_phi() {
        // AUDIT-M4 / E1 (ported P0.2 golden): Z[phi] from the unit 1 inflates
        // exactly for steps 1..46 / 1..92; the checked walk stops typed at the
        // first overflowing step index — 46 (i32) / 92 (i64).
        let spec = AlgebraSpec::new(1, 2, &[1, 1]).unwrap();

        let mut x32: RingCoord<i32> = RingCoord::from_lattice(&[1], 1);
        let mut g = 0u32;
        loop {
            match x32.inflate_step(&spec, g) {
                Ok(()) => g += 1,
                Err(PullError::DepthOverflow { depth }) => {
                    assert_eq!(depth, 46, "i32 phi inflate wrap depth");
                    assert_eq!(g, 46);
                    break;
                }
                Err(other) => panic!("unexpected {:?}", other),
            }
            assert!(g < 200, "no overflow seen (i32)");
        }

        let mut x64: RingCoord<i64> = RingCoord::from_lattice(&[1], 1);
        let mut g = 0u32;
        loop {
            match x64.inflate_step(&spec, g) {
                Ok(()) => g += 1,
                Err(PullError::DepthOverflow { depth }) => {
                    assert_eq!(depth, 92, "i64 phi inflate wrap depth");
                    assert_eq!(g, 92);
                    break;
                }
                Err(other) => panic!("unexpected {:?}", other),
            }
            assert!(g < 400, "no overflow seen (i64)");
        }
    }

    #[test]
    fn deflate_from_unit_stops_one_fibonacci_index_ahead() {
        // Deflating the unit 1 multiplies by lambda^-1, whose coefficients are
        // ((-1)^g F_{g+1}, (-1)^{g+1} F_g) — one Fibonacci index AHEAD of
        // inflation — so the typed stop lands at 45 (i32) / 91 (i64).
        // (P0.2 golden, ported; direction matters.)
        let spec = phi_spec();
        let mut x32: RingCoord<i32> = RingCoord::from_lattice(&[1, 0], 2);
        assert!(x32.deflate_walk(&spec, 45).is_ok());
        assert!(matches!(
            x32.deflate_step(&spec, 45),
            Err(PullError::DepthOverflow { depth: 45 })
        ));

        let mut x64: RingCoord<i64> = RingCoord::from_lattice(&[1, 0], 2);
        assert!(x64.deflate_walk(&spec, 91).is_ok());
        assert!(matches!(
            x64.deflate_step(&spec, 91),
            Err(PullError::DepthOverflow { depth: 91 })
        ));
    }

    #[test]
    fn lattice_entry_overflow_is_typed() {
        // A lattice coordinate beyond the i32 limb stops typed at construction.
        let r = RingCoord::<i32>::from_lattice_wide(&[1i64 << 40, 0], 2);
        assert!(matches!(r, Err(PullError::DepthOverflow { depth: 0 })));
        let ok = RingCoord::<i64>::from_lattice_wide(&[1i64 << 40, 0], 2);
        assert!(ok.is_ok());
    }

    #[test]
    fn ternary_delta_and_magnitude() {
        let spec = phi_spec();
        // packed word: trit j in bits [2j+1:2j]; code 01 = +1, 10 = -1.
        let mut s: RingCoord<i64> = RingCoord::from_lattice(&[1, 0], 2);
        s.apply_ternary_delta(2, 2).unwrap(); // trit 0 = code 10 = -1
        let mut t: RingCoord<i64> = RingCoord::from_lattice(&[1, 0], 2);
        t.apply_ternary_delta(1, 2).unwrap(); // trit 0 = code 01 = +1
        assert_eq!(s.x[0][0], 0); // 1 + (-1) = 0
        assert_eq!(s.x[1][0], 0);
        assert_eq!(t.x[0][0], 2); // 1 + (+1) = 2
        assert_eq!(t.x[1][0], 0);
        assert_eq!(s.max_abs_coeff(&spec), 0);
        assert_eq!(t.max_abs_coeff(&spec), 2);
    }

    #[test]
    fn op_counts_and_delta_words() {
        assert_eq!(deflate_step_ops(2, 2), 2 * 3); // N * (2D - 1)
        assert_eq!(delta_words(16), 1);
        assert_eq!(delta_words(17), 2);
    }
}

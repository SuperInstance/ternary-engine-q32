//! The inverse-pull query: lift -> ternary-delta neighbors -> checked
//! deflation -> Q32 window membership with a typed REFUSE band (additive
//! 0.2.0 surface, ported from the P0.2 inverse-pull spike per REVIEW.md §4.1).
//!
//! Reference: `src-inverse-pull.md` §2 `pull_query_candidate`. House-law
//! differences, stated plainly:
//! * all arithmetic checked; overflow is typed with the depth reached;
//! * the reference's silent `perp_norm_sq > max_sq` flip is guarded by a
//!   REFUSE band: when the shadow norm lies within `margin` of the window
//!   radius, the verdict is [Verdict::BoundaryUncertain] carrying the exact
//!   squared gap. Motivation (AUDIT-M4 §3.3, E3 measured): detection is 100%
//!   for internal s < 0.6, 18.0% for 0.6 <= s < 0.7, and 0% for s >= 0.7 —
//!   the window test carries no information near the boundary, so the engine
//!   must refuse rather than flip a coin.
//!
//! Checked Q32 layer: the published [Q32] wraps on overflow (0.1.0 contract,
//! unchanged); this module carries private checked mirrors of add/sub/mul/scale
//! whose bit patterns, limb layout and rounding direction are identical to the
//! published ops wherever both are defined, returning `None` at the range
//! boundary instead of wrapping.
//!
//! Port deviation (disclosed): the P0.2 source's `round_to_i32` used
//! `floor(bits - 2^31)` for negative values, which rounds negative non-tie
//! values one step low (e.g. -2.4 -> -3), diverging from its own documented
//! "ties away from zero" intent. The 0.2.0 port corrects this to true
//! round-half-away-from-zero; positive-value behavior is unchanged. All P0.2
//! golden tests (positive lifts) pass identically under the correction.

use crate::q32::Q32;
use crate::ring::{deflate_step_ops, Limb, RingCoord, MAX_DIM_N};
use crate::wire::AlgebraSpec;
use crate::PullError;

/// Maximum lattice dimension for full 3^N neighbor enumeration (house cap:
/// 3^6 = 729 candidates, one packed u32 word).
pub const MAX_ENUM_N: usize = 6;

/// Maximum physical query dimension supported by the stack output.
pub const MAX_PHYS: usize = 4;

/// Trit value for a 2-bit code (11 -> 0, reserved).
#[inline]
const fn code_w(code: u32) -> u32 {
    match code & 3 {
        1 => 1,
        2 => 2,
        _ => 0,
    }
}

/// The `idx`-th delta (idx in 0..3^n) as a packed trit word, digits in
/// little-endian base 3: digit 0 -> code 00 (0), 1 -> 01 (+1), 2 -> 10 (-1).
/// Enumeration order is deterministic and independent of any RNG.
#[inline]
pub const fn delta_word(idx: u32, n: u32) -> u32 {
    let mut w = 0u32;
    let mut rest = idx;
    let mut j = 0u32;
    while j < n {
        let digit = rest % 3;
        rest /= 3;
        w |= code_w(digit) << (2 * j);
        j += 1;
    }
    w
}

/// Number of candidates in the full ternary neighborhood: 3^n.
#[inline]
pub const fn neighbor_count(n: u32) -> u32 {
    let mut c = 1u32;
    let mut i = 0;
    while i < n {
        c *= 3;
        i += 1;
    }
    c
}

/// Pack a delta slice (values in {-1, 0, +1}) into one u32 word (n <= 16).
/// Values outside {-1, 0, +1} are clamped to 0 (defensive; callers enumerate).
#[inline]
pub const fn pack_delta(delta: &[i32]) -> u32 {
    let mut w = 0u32;
    let mut j = 0u32;
    while j < crate::ternary::TRITS_PER_WORD && (j as usize) < delta.len() {
        let code = match delta[j as usize] {
            1 => 1u32,
            -1 => 2u32,
            _ => 0u32,
        };
        w |= code << (2 * j);
        j += 1;
    }
    w
}

/// Geometric + algebraic descriptor of one inverse-pull situation.
///
/// House-law delta over the P0.2 source: `phys_d` is `u32` (fixed-width), so
/// no field of any descriptor that could cross an ABI is platform-width
/// (REVIEW.md §1 A2). The geometric half is large by nature — REVIEW.md §1 A2:
/// a single 128 B spec cannot hold the pull geometry; this struct is the
/// compute-side descriptor, not a wire type.
#[derive(Clone, Copy, Debug)]
pub struct PullSpec {
    /// Algebraic half (N, D, c0, coefficients) — fixed-width wire-safe.
    pub alg: AlgebraSpec,
    /// d: physical query dimension (perp dimension is N - d).
    pub phys_d: u32,
    /// Lift matrix P_parallel^T (reference layout `[phys_d][dim_n]`), Q32.
    /// For an orthogonal basis this is the transpose of the parallel rows up
    /// to the known scale S; the harness may supply the exact inverse-basis
    /// lift rows instead.
    pub basis_par_t: [[Q32; MAX_DIM_N]; MAX_PHYS],
    /// Perpendicular projection rows `[dim_n - phys_d][dim_n]`, Q32.
    pub basis_perp: [[Q32; MAX_DIM_N]; MAX_DIM_N],
    /// Phason shift gamma in E_perp (first N - phys_d entries used).
    pub gamma: [Q32; MAX_DIM_N],
    /// Acceptance window radius (perp norm), Q32, non-negative.
    pub radius: Q32,
    /// REFUSE band half-width in perp-norm units, Q32, 0 <= margin <= radius.
    /// Queries whose shadow norm lies strictly inside (radius - margin,
    /// radius + margin) are refused as boundary-uncertain.
    pub margin: Q32,
}

impl PullSpec {
    /// Validate structural bounds (does not validate the geometry).
    pub fn validate(&self) -> Result<(), PullError> {
        let n = self.alg.dim_n;
        if n > MAX_ENUM_N as u32
            || self.phys_d == 0
            || self.phys_d > n
            || self.phys_d > MAX_PHYS as u32
        {
            return Err(PullError::BadSpec);
        }
        if self.radius.is_negative() || self.margin.is_negative() {
            return Err(PullError::BadSpec);
        }
        if self.margin.cmp_signed(&self.radius) == core::cmp::Ordering::Greater {
            return Err(PullError::BadSpec);
        }
        Ok(())
    }
}

/// Typed outcome of one candidate pull. Never a silent boundary flip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// Shadow inside the window, outside the refuse band; `phys` is the exact
    /// E_parallel position (Q32) of the accepted tile, first phys_d entries.
    Accepted {
        /// Exact E_parallel position, Q32; first phys_d entries are meaningful.
        phys: [Q32; MAX_PHYS],
    },
    /// Shadow outside the window and outside the refuse band.
    Rejected,
    /// Shadow norm within `margin` of the radius: REFUSED. `gap_sq` is the
    /// exact |norm_sq - radius_sq| in Q32 (squared-norm units — no sqrt, no
    /// rounding); `inside` says which side of the radius the shadow fell on.
    BoundaryUncertain {
        /// Exact |norm_sq - radius_sq| in Q32 (squared-norm units, no sqrt).
        gap_sq: Q32,
        /// Measured perpendicular shadow squared norm, Q32.
        norm_sq: Q32,
        /// Window radius squared, Q32.
        radius_sq: Q32,
        /// Which side of the radius the shadow fell on (true = inside).
        inside: bool,
    },
    /// Ring coefficients overflowed the limb width; `depth` steps completed.
    DepthOverflow {
        /// Deflation steps completed before the overflow.
        depth: u32,
    },
    /// Q32 lift/projection overflowed at the given depth.
    Q32Overflow {
        /// Generation depth at which the projection overflowed.
        depth: u32,
    },
    /// The lift left the i32 lattice range.
    LiftOverflow,
}

/// Counters accumulated across one full 3^N query sweep.
#[derive(Clone, Copy, Debug, Default)]
pub struct PullReport {
    /// Candidates examined (3^N when N <= 6).
    pub candidates: u32,
    /// Accepted candidates.
    pub accepted: u32,
    /// Rejected candidates.
    pub rejected: u32,
    /// Refused boundary-uncertain candidates.
    pub uncertain: u32,
    /// Candidates stopped by typed depth overflow.
    pub depth_overflow: u32,
    /// Candidates stopped by typed Q32 overflow / lift overflow.
    pub q32_overflow: u32,
    /// Total checked limb-ops executed (deflation + projection + lift).
    pub ops: u64,
    /// First accepted physical position (if any).
    pub first_phys: Option<[Q32; MAX_PHYS]>,
}

// ---------------------------------------------------------------------------
// Checked Q32 mirrors (private). Bit patterns / rounding identical to the
// published [Q32] ops wherever both are defined; `None` at the range bound.
// ---------------------------------------------------------------------------

/// Unsigned 64x64 -> 128 product as four little-endian u32 limbs (mirror of
/// the published [Q32::mul] limb product, with the top limb kept).
fn umul128_limbs(a: u64, b: u64) -> [u32; 4] {
    let a0 = a as u32;
    let a1 = (a >> 32) as u32;
    let b0 = b as u32;
    let b1 = (b >> 32) as u32;
    let p00 = (a0 as u64) * (b0 as u64);
    let p01 = (a0 as u64) * (b1 as u64);
    let p10 = (a1 as u64) * (b0 as u64);
    let p11 = (a1 as u64) * (b1 as u64);
    let l0 = p00 as u32;
    let s1 = (p00 >> 32) + (p01 & 0xFFFF_FFFF) + (p10 & 0xFFFF_FFFF);
    let l1 = s1 as u32;
    let c1 = s1 >> 32;
    let s2 = (p01 >> 32) + (p10 >> 32) + (p11 & 0xFFFF_FFFF) + c1;
    let l2 = s2 as u32;
    let c2 = s2 >> 32;
    let l3 = (p11 >> 32) + c2;
    [l0, l1, l2, l3 as u32]
}

fn q32_magnitude(v: Q32) -> u64 {
    if v.is_negative() {
        (!v.to_bits()).wrapping_add(1)
    } else {
        v.to_bits()
    }
}

/// Checked limb-wise two's-complement add; `None` on overflow.
fn q32_checked_add(a: Q32, b: Q32) -> Option<Q32> {
    let lo = a.lo.wrapping_add(b.lo);
    let carry = (lo < a.lo) as u32;
    let hi = a.hi.wrapping_add(b.hi).wrapping_add(carry);
    let same_sign = (a.hi ^ b.hi) & 0x8000_0000 == 0;
    let flipped = (a.hi ^ hi) & 0x8000_0000 != 0;
    if same_sign && flipped {
        return None;
    }
    Some(Q32 { lo, hi })
}

/// Checked limb-wise two's-complement sub; `None` on overflow.
fn q32_checked_sub(a: Q32, b: Q32) -> Option<Q32> {
    let lo = a.lo.wrapping_sub(b.lo);
    let borrow = (a.lo < b.lo) as u32;
    let hi = a.hi.wrapping_sub(b.hi).wrapping_sub(borrow);
    let diff_sign = (a.hi ^ b.hi) & 0x8000_0000 != 0;
    let flipped = (a.hi ^ hi) & 0x8000_0000 != 0;
    if diff_sign && flipped {
        return None;
    }
    Some(Q32 { lo, hi })
}

/// Checked two's-complement negation; `None` only for MIN.
fn q32_checked_neg(v: Q32) -> Option<Q32> {
    if v.to_bits() == 0x8000_0000_0000_0000 {
        return None;
    }
    let nlo = (!v.lo).wrapping_add(1);
    let carry = (nlo == 0) as u32;
    Some(Q32 {
        lo: nlo,
        hi: (!v.hi).wrapping_add(carry),
    })
}

/// Checked Q32.32 multiply: round half away from zero (same direction as the
/// published [Q32::mul]), `None` when the result leaves the Q32.32 range.
/// No 128-bit type is used.
fn q32_checked_mul(a: Q32, b: Q32) -> Option<Q32> {
    let neg = a.is_negative() ^ b.is_negative();
    let l = umul128_limbs(q32_magnitude(a), q32_magnitude(b));
    // Result magnitude bits are product bits [32, 96): limbs l1, l2.
    let mut r_lo = l[1];
    let mut r_hi = l[2];
    if l[3] != 0 {
        return None; // product magnitude >= 2^96: far out of range
    }
    if l[0] >= 0x8000_0000 {
        // round half away from zero
        let lo = r_lo.wrapping_add(1);
        let carry = (lo < r_lo) as u32;
        r_lo = lo;
        r_hi = r_hi.wrapping_add(carry);
    }
    if r_hi & 0x8000_0000 != 0 {
        return None; // magnitude >= 2^31 in Q32 units
    }
    let mag = Q32 { lo: r_lo, hi: r_hi };
    if neg {
        // -2^31 is representable (MIN); mag == 2^31 with neg is allowed.
        if mag.hi == 0x8000_0000 && mag.lo == 0 {
            return Some(Q32 {
                lo: 0,
                hi: 0x8000_0000,
            });
        }
        q32_checked_neg(mag)
    } else {
        Some(mag)
    }
}

/// Checked `a * num` for an i32 integer scale (exact: zero fractional part).
fn q32_checked_scale_i32(a: Q32, num: i32) -> Option<Q32> {
    q32_checked_mul(a, Q32::from_i32(num))
}

/// Round to the nearest i32, ties away from zero, both signs (see module doc
/// for the disclosed P0.2 deviation). `None` when the value leaves i32 range.
fn q32_round_to_i32(v: Q32) -> Option<i32> {
    let bits = v.to_bits() as i64;
    let neg = bits < 0;
    let half: u64 = 1u64 << 31;
    let mag = if neg {
        (bits.wrapping_neg()) as u64
    } else {
        bits as u64
    };
    let rounded = mag + half; // < 2^63 + 2^31 < 2^64: no overflow
    let n = (rounded >> 32) as i64;
    let n = if neg { -n } else { n };
    if n > i32::MAX as i64 || n < i32::MIN as i64 {
        None
    } else {
        Some(n as i32)
    }
}

// ---------------------------------------------------------------------------
// Pull pipeline
// ---------------------------------------------------------------------------

/// Lift a physical query to the nearest integer lattice point n0 in Z^N
/// (reference step 1), checked. `ops` counts Q32 mul/add limb-ops.
fn lift(x_query: &[Q32], spec: &PullSpec, ops: &mut u64) -> Result<[i32; MAX_DIM_N], PullError> {
    let n = spec.alg.dim_n;
    let d = spec.phys_d;
    let mut n_lat = [0i32; MAX_DIM_N];
    let mut i = 0u32;
    while i < n {
        let mut acc = Q32::ZERO;
        let mut j = 0u32;
        while j < d && (j as usize) < x_query.len() {
            let t = q32_checked_mul(
                spec.basis_par_t[j as usize][i as usize],
                x_query[j as usize],
            )
            .ok_or(PullError::LiftOverflow)?;
            *ops += 1;
            acc = q32_checked_add(acc, t).ok_or(PullError::LiftOverflow)?;
            *ops += 1;
            j += 1;
        }
        n_lat[i as usize] = q32_round_to_i32(acc).ok_or(PullError::LiftOverflow)?;
        i += 1;
    }
    Ok(n_lat)
}

/// Pull one candidate: the reference `pull_query_candidate` with checked
/// arithmetic and the typed refuse band. `delta` is a packed 2-bit trit word
/// (one u32 covers N <= 16). Returns the verdict and the limb-ops executed.
pub fn pull_query_candidate(
    x_query: &[Q32],
    delta: u32,
    generations: u32,
    spec: &PullSpec,
) -> (Verdict, u64) {
    pull_candidate_limb::<i64>(x_query, delta, generations, spec)
}

/// Generic-limb candidate pull (i32 or i64 registers) — same pipeline as
/// [pull_query_candidate]; used by the regime table to measure both widths.
pub fn pull_candidate_limb<L: Limb>(
    x_query: &[Q32],
    delta: u32,
    generations: u32,
    spec: &PullSpec,
) -> (Verdict, u64) {
    let mut ops = 0u64;
    let n_lat = match lift(x_query, spec, &mut ops) {
        Ok(v) => v,
        Err(_) => return (Verdict::LiftOverflow, ops),
    };
    let mut wide = [0i64; MAX_DIM_N];
    let mut i = 0u32;
    while i < spec.alg.dim_n {
        wide[i as usize] = n_lat[i as usize] as i64;
        i += 1;
    }
    pull_from_lattice::<L>(&wide, delta, generations, spec)
}

/// Deflation + window-membership pipeline from an explicit lifted lattice
/// point (i64 coordinates, checked limb conversion). This is the regime-table
/// entry point: the Q32 lift stage has its own representability bound
/// (|x_query| < 2^31), reported separately; the ring deflation regime
/// (g_max, typed overflow, decision degradation) lives here.
pub fn pull_from_lattice<L: Limb>(
    n_lat: &[i64],
    delta: u32,
    generations: u32,
    spec: &PullSpec,
) -> (Verdict, u64) {
    let mut ops = 0u64;
    let n = spec.alg.dim_n;
    let d_phys = spec.phys_d;
    let mut state: RingCoord<L> = match RingCoord::from_lattice_wide(n_lat, n) {
        Ok(s) => s,
        Err(_) => return (Verdict::DepthOverflow { depth: 0 }, ops),
    };
    if state.apply_ternary_delta(delta, n).is_err() {
        return (Verdict::DepthOverflow { depth: 0 }, ops);
    }
    ops += n as u64;
    let mut g = 0u32;
    while g < generations {
        if state.deflate_step(&spec.alg, g).is_err() {
            return (Verdict::DepthOverflow { depth: g }, ops);
        }
        ops += deflate_step_ops(n, spec.alg.deg_d);
        g += 1;
    }

    // Window test on the lambda^0 coefficients, widened to i64 for Q32 scale.
    let mut coeffs = [0i32; MAX_DIM_N];
    let mut k = 0u32;
    while k < n {
        let c = state.x[k as usize][0].to_i64();
        if c < i32::MIN as i64 || c > i32::MAX as i64 {
            return (Verdict::Q32Overflow { depth: generations }, ops);
        }
        coeffs[k as usize] = c as i32;
        k += 1;
    }
    match window_test_i32(&coeffs, spec, generations, &mut ops) {
        Ok((norm_sq, radius_sq, lo_sq, hi_sq)) => {
            let inside = norm_sq.cmp_signed(&radius_sq) != core::cmp::Ordering::Greater;
            let in_band = norm_sq.cmp_signed(&lo_sq) == core::cmp::Ordering::Greater
                && norm_sq.cmp_signed(&hi_sq) == core::cmp::Ordering::Less;
            if in_band {
                let gap_sq = if inside {
                    q32_checked_sub(radius_sq, norm_sq)
                } else {
                    q32_checked_sub(norm_sq, radius_sq)
                };
                match gap_sq {
                    Some(gap) => (
                        Verdict::BoundaryUncertain {
                            gap_sq: gap,
                            norm_sq,
                            radius_sq,
                            inside,
                        },
                        ops,
                    ),
                    None => (Verdict::Q32Overflow { depth: generations }, ops),
                }
            } else if inside {
                let mut phys = [Q32::ZERO; MAX_PHYS];
                let mut j = 0u32;
                while j < d_phys {
                    let mut acc = Q32::ZERO;
                    let mut k = 0u32;
                    while k < n {
                        let t = match q32_checked_scale_i32(
                            spec.basis_par_t[j as usize][k as usize],
                            coeffs[k as usize],
                        ) {
                            Some(t) => t,
                            None => return (Verdict::Q32Overflow { depth: generations }, ops),
                        };
                        ops += 1;
                        acc = match q32_checked_add(acc, t) {
                            Some(a) => a,
                            None => return (Verdict::Q32Overflow { depth: generations }, ops),
                        };
                        ops += 1;
                        k += 1;
                    }
                    phys[j as usize] = acc;
                    j += 1;
                }
                (Verdict::Accepted { phys }, ops)
            } else {
                (Verdict::Rejected, ops)
            }
        }
        Err(e) => (e, ops),
    }
}

/// Q32 window test from i32 lambda^0 coefficients. Returns
/// (norm_sq, radius_sq, (r-m)^2, (r+m)^2), all checked.
fn window_test_i32(
    coeffs: &[i32; MAX_DIM_N],
    spec: &PullSpec,
    depth: u32,
    ops: &mut u64,
) -> Result<(Q32, Q32, Q32, Q32), Verdict> {
    let ov = Verdict::Q32Overflow { depth };
    let n = spec.alg.dim_n;
    let d_perp = n - spec.phys_d;
    let mut norm_sq = Q32::ZERO;
    let mut p = 0u32;
    while p < d_perp {
        let mut coord = spec.gamma[p as usize];
        let mut k = 0u32;
        while k < n {
            let t =
                q32_checked_scale_i32(spec.basis_perp[p as usize][k as usize], coeffs[k as usize])
                    .ok_or(ov)?;
            *ops += 1;
            coord = q32_checked_add(coord, t).ok_or(ov)?;
            *ops += 1;
            k += 1;
        }
        let sq = q32_checked_mul(coord, coord).ok_or(ov)?;
        *ops += 1;
        norm_sq = q32_checked_add(norm_sq, sq).ok_or(ov)?;
        *ops += 1;
        p += 1;
    }
    let radius_sq = q32_checked_mul(spec.radius, spec.radius).ok_or(ov)?;
    *ops += 1;
    let r_minus = q32_checked_sub(spec.radius, spec.margin).ok_or(ov)?;
    let r_plus = q32_checked_add(spec.radius, spec.margin).ok_or(ov)?;
    *ops += 2;
    let lo_sq = q32_checked_mul(r_minus, r_minus).ok_or(ov)?;
    let hi_sq = q32_checked_mul(r_plus, r_plus).ok_or(ov)?;
    *ops += 2;
    Ok((norm_sq, radius_sq, lo_sq, hi_sq))
}

/// Full query: enumerate all 3^N ternary neighbors of the lift (N <= 6 cap),
/// pull each, aggregate. Deterministic enumeration order (base-3 digits).
pub fn pull_query<L: Limb>(
    x_query: &[Q32],
    generations: u32,
    spec: &PullSpec,
) -> Result<PullReport, PullError> {
    spec.validate()?;
    let n = spec.alg.dim_n;
    let count = neighbor_count(n);
    let mut rep = PullReport {
        candidates: count,
        ..Default::default()
    };
    let mut idx = 0u32;
    while idx < count {
        let delta = delta_word(idx, n);
        let (v, ops) = pull_candidate_limb::<L>(x_query, delta, generations, spec);
        rep.ops += ops;
        match v {
            Verdict::Accepted { phys } => {
                rep.accepted += 1;
                if rep.first_phys.is_none() {
                    rep.first_phys = Some(phys);
                }
            }
            Verdict::Rejected => rep.rejected += 1,
            Verdict::BoundaryUncertain { .. } => rep.uncertain += 1,
            Verdict::DepthOverflow { .. } => rep.depth_overflow += 1,
            Verdict::Q32Overflow { .. } | Verdict::LiftOverflow => rep.q32_overflow += 1,
        }
        idx += 1;
    }
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::std::string::ToString;
    use crate::PullError;

    // f64 appears ONLY in test descriptor construction (the library has no
    // float); the Q32 bit patterns below are exact dyadic evaluations.
    fn q(x: f64) -> Q32 {
        Q32::from_bits((x * 4294967296.0).round() as i64 as u64)
    }

    fn phi_spec(margin: f64, gamma0: f64) -> PullSpec {
        let lam = (1.0 + 5f64.sqrt()) / 2.0;
        let s = 1.0 + lam * lam;
        let alg = AlgebraSpec::new(2, 2, &[1, 1]).unwrap();
        let mut spec = PullSpec {
            alg,
            phys_d: 1,
            basis_par_t: [[Q32::ZERO; MAX_DIM_N]; MAX_PHYS],
            basis_perp: [[Q32::ZERO; MAX_DIM_N]; MAX_DIM_N],
            gamma: [Q32::ZERO; MAX_DIM_N],
            radius: q(1.0),
            margin: q(margin),
        };
        spec.basis_par_t[0][0] = q(1.0 / s);
        spec.basis_par_t[0][1] = q(lam / s);
        spec.basis_perp[0][0] = q(1.0);
        spec.basis_perp[0][1] = q(-1.0 / lam);
        spec.gamma[0] = q(gamma0);
        spec
    }

    /// Independent i128 deflation of the ring element 1 (test oracle): returns
    /// (a_g, b_g) = coefficients of lambda^-g. For phi: (a,b) -> (b-a, a).
    fn lambda_inv_coeffs(g: u32) -> (i128, i128) {
        let mut a: i128 = 1;
        let mut b: i128 = 0;
        for _ in 0..g {
            let na = b - a;
            let nb = a;
            a = na;
            b = nb;
        }
        (a, b)
    }

    #[test]
    fn accepted_tile_recovers_seed_exactly() {
        let lam = (1.0 + 5f64.sqrt()) / 2.0;
        let spec = phi_spec(0.05, 0.0);
        let g = 2u32;
        let seed = [1i64, 1]; // perp shadow 0.382; a_2 = 2 -> 0.764, outside band
        let x = q(seed[0] as f64 + lam * seed[1] as f64);
        let rep = pull_query::<i64>(&[x], g, &spec).unwrap();
        assert!(rep.accepted >= 1, "report {:?}", rep);
        let (a_g, _) = lambda_inv_coeffs(g);
        // expected physical position: exact dyadic evaluation of the descriptor
        // rows on the deflated lambda^0 coefficients a_g * seed[k].
        let mut acc: i128 = 0;
        for (k, &sv) in seed.iter().enumerate() {
            acc += spec.basis_par_t[0][k].to_bits() as i64 as i128 * (a_g * sv as i128);
        }
        let expected = Q32::from_bits(acc as u64);
        let mut found = false;
        for idx in 0..neighbor_count(2) {
            let (v, _) = pull_query_candidate(&[x], delta_word(idx, 2), g, &spec);
            if let Verdict::Accepted { phys } = v {
                if phys[0] == expected {
                    found = true;
                }
            }
        }
        assert!(
            found,
            "accepted candidate must reproduce the exact deflated position"
        );
    }

    #[test]
    fn boundary_refusal_gap_zero() {
        let lam = (1.0 + 5f64.sqrt()) / 2.0;
        let spec = phi_spec(0.05, 0.0);
        let g = 0u32; // a_0 = 1: shadow of (1,0) is exactly the radius
        let seed = [1i64, 0];
        let x = q(seed[0] as f64 + lam * seed[1] as f64);
        let mut saw_gap0 = false;
        for idx in 0..neighbor_count(2) {
            let (v, _) = pull_query_candidate(&[x], delta_word(idx, 2), g, &spec);
            if let Verdict::BoundaryUncertain {
                gap_sq,
                inside,
                norm_sq,
                radius_sq,
            } = v
            {
                assert!(inside);
                assert_eq!(norm_sq, radius_sq);
                if gap_sq == Q32::ZERO {
                    saw_gap0 = true;
                }
            }
        }
        assert!(
            saw_gap0,
            "shadow on the radius must be refused with exact gap 0"
        );
    }

    #[test]
    fn refuse_band_carries_exact_gap() {
        let spec = phi_spec(0.05, -0.02); // shadow norm 0.98: inside band
        let g = 0u32;
        let seed = [1i64, 0];
        let x = q(seed[0] as f64);
        let mut saw = false;
        for idx in 0..neighbor_count(2) {
            let (v, _) = pull_query_candidate(&[x], delta_word(idx, 2), g, &spec);
            if let Verdict::BoundaryUncertain {
                gap_sq,
                inside,
                norm_sq,
                radius_sq,
            } = v
            {
                if inside && norm_sq.cmp_signed(&radius_sq) == core::cmp::Ordering::Less {
                    assert_eq!(gap_sq, q32_checked_sub(radius_sq, norm_sq).unwrap());
                    assert!(gap_sq != Q32::ZERO);
                    saw = true;
                }
            }
        }
        assert!(
            saw,
            "near-boundary shadow must be refused with nonzero exact gap"
        );
    }

    #[test]
    fn outside_band_rejects() {
        let lam = (1.0 + 5f64.sqrt()) / 2.0;
        let spec = phi_spec(0.05, 0.0);
        let g = 0u32;
        let seed = [2i64, 1]; // perp = 2 - 1/phi = 1.382 > 1.05, lift residual <= 1
        let x = q(seed[0] as f64 + lam * seed[1] as f64);
        let s = 1.0 + lam * lam;
        let lift0 = (seed[0] as f64 + lam * seed[1] as f64) / s;
        let lift1 = lam * (seed[0] as f64 + lam * seed[1] as f64) / s;
        let d0 = seed[0] - lift0.round() as i64;
        let d1 = seed[1] - lift1.round() as i64;
        assert!(d0.abs() <= 1 && d1.abs() <= 1);
        let w = pack_delta(&[d0 as i32, d1 as i32]);
        let (v, _) = pull_query_candidate(&[x], w, g, &spec);
        assert_eq!(v, Verdict::Rejected);
    }

    #[test]
    fn deep_deflate_overflow_is_typed_with_depth() {
        // Deflating the O(1) lift (1,0): lambda^-g = ((-1)^g F_{g+1}, ...), so
        // the walk reaches F_{g+1} — one Fibonacci index AHEAD of inflation
        // (lambda^g reaches F_g). AUDIT-M4 E1 measured inflate wrap at 47/93;
        // deflate-from-unit therefore stops typed at depth 45 (i32) / 91 (i64):
        // the last fitting depths are 45/91, wrap steps 46/92. Direction matters.
        let spec = phi_spec(0.05, 0.0);
        let (v, _) = pull_from_lattice::<i32>(&[1, 0], 0, 60, &spec);
        assert_eq!(v, Verdict::DepthOverflow { depth: 45 });
        let (v, _) = pull_from_lattice::<i64>(&[1, 0], 0, 120, &spec);
        assert_eq!(v, Verdict::DepthOverflow { depth: 91 });
        // lattice coordinate beyond i32: typed stop at construction.
        let (v, _) = pull_from_lattice::<i32>(&[1i64 << 40, 0], 0, 2, &spec);
        assert_eq!(v, Verdict::DepthOverflow { depth: 0 });
    }

    #[test]
    fn lift_overflow_typed() {
        let mut spec = phi_spec(0.05, 0.0);
        spec.basis_par_t[0][0] = q(1e6);
        spec.basis_par_t[0][1] = q(1e6);
        let x = q(1e6);
        let rep = pull_query::<i64>(&[x], 2, &spec).unwrap();
        assert_eq!(rep.q32_overflow, rep.candidates);
        assert_eq!(rep.accepted, 0);
    }

    #[test]
    fn bad_specs_are_typed() {
        assert!(AlgebraSpec::new(2, 2, &[2, 1]).is_err());
        let alg = AlgebraSpec::new(7, 2, &[1, 1]).unwrap();
        let mut spec = phi_spec(0.05, 0.0);
        spec.alg = alg;
        assert!(spec.validate().is_err());
        let mut spec2 = phi_spec(0.05, 0.0);
        spec2.margin = q(2.0);
        assert!(spec2.validate().is_err());
        let bad = PullError::BadSpec;
        assert_eq!(bad.to_string(), "invalid inverse-pull specification");
    }

    #[test]
    fn round_to_i32_ties_away_from_zero_both_signs() {
        // Disclosed port correction (module doc): true round-half-away-from-zero
        // for both signs; the P0.2 source's negative branch rounded non-tie
        // values one step low. Positive behavior is identical to P0.2.
        assert_eq!(q32_round_to_i32(q(2.5)), Some(3));
        assert_eq!(q32_round_to_i32(q(2.4)), Some(2));
        assert_eq!(q32_round_to_i32(q(2.6)), Some(3));
        assert_eq!(q32_round_to_i32(q(0.0)), Some(0));
        assert_eq!(q32_round_to_i32(q(-2.5)), Some(-3));
        assert_eq!(q32_round_to_i32(q(-2.4)), Some(-2));
        assert_eq!(q32_round_to_i32(q(-2.6)), Some(-3));
        // Out-of-range stays typed.
        assert_eq!(q32_round_to_i32(Q32::MAX), None);
    }

    #[test]
    fn checked_q32_matches_published_wrapping_in_range() {
        // Where both are defined, the checked mirrors agree bit-for-bit with
        // the published wrapping ops (parity with the 0.1.0 contract).
        let a = q(1.25);
        let b = q(-0.5);
        assert_eq!(q32_checked_add(a, b), Some(a.wrapping_add(b)));
        assert_eq!(q32_checked_sub(a, b), Some(a.wrapping_sub(b)));
        assert_eq!(q32_checked_mul(a, a), Some(a * a));
        assert_eq!(q32_checked_neg(a), Some(a.wrapping_neg()));
        // NOTE: the published Q32::scale_i32 is a FRACTIONAL scale
        // (self * num / 2^32, per its doc); the checked mirror used by the pull
        // pipeline is an INTEGER scale (self * num), matching P0.2 pull
        // semantics. Deliberately different operations — do not conflate.
        assert_eq!(q32_checked_scale_i32(a, 3), Some(q(3.75)));
        // Range bounds become typed None, never a wrap.
        assert_eq!(q32_checked_add(Q32::MAX, Q32::ONE), None);
        assert_eq!(q32_checked_sub(Q32::MIN, Q32::ONE), None);
        assert_eq!(q32_checked_mul(Q32::MAX, Q32::from_i32(2)), None);
    }
}

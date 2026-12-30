//! Signed Q32.32 fixed point on two 32-bit limbs (no i128/u128).
//!
//! A [Q32] value is a signed 64-bit two's-complement integer split into two 32-bit
//! limbs `{ lo, hi }`, where the low 32 bits are the fractional part and the high
//! 32 bits are the integer part. The numeric value is `bits / 2^32`, so the
//! representable range is `[-2^31, 2^31 - 2^-32]`.
//!
//! # Semantics
//!
//! * **Addition/subtraction of a 32-bit fractional addend** ([Q32::add_frac],
//!   [Q32::sub_frac]) is implemented with explicit 32-bit carry/borrow and
//!   **wraps** on overflow — this is the Cortex-M33-mirroring core that the projection study
//!   (ternary-slot) uses, and it is reproduced bit-exactly here.
//! * **Full add/sub/neg** ([Q32::wrapping_add], [Q32::wrapping_sub],
//!   [Q32::wrapping_neg]) are limb-wise two's-complement and **wrap**.
//! * **Multiply** ([Q32::mul], [Q32::mul_frac]) is a full 64x64 product computed
//!   from 32-bit limbs with u64 intermediates only (no 128-bit type), rounded
//!   **half away from zero** (ties round away from zero) and **wrapping** (the top
//!   32 product bits are discarded). It is validated against an i128 oracle in
//!   the test suite.
//!
//! Saturation is deliberately **not** applied inside Q32 arithmetic (matching the
//! reference consumer); saturation appears only at the activation requantization
//! boundary in [crate::activation].

use core::cmp::Ordering;

/// Signed Q32.32 value stored as two 32-bit limbs. `hi` is the signed high word
/// (two's complement); `lo` is the low word.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Q32 {
    /// Low 32 bits (fractional part plus low integer bits).
    pub lo: u32,
    /// High 32 bits (signed integer part, two's complement).
    pub hi: u32,
}

impl Q32 {
    pub const ZERO: Q32 = Q32 { lo: 0, hi: 0 };
    pub const ONE: Q32 = Q32 { lo: 0, hi: 1 };
    pub const NEG_ONE: Q32 = Q32 {
        lo: 0,
        hi: 0xFFFF_FFFF,
    };
    pub const HALF: Q32 = Q32 {
        lo: 0x8000_0000,
        hi: 0,
    };
    /// Smallest representable value, -2^31.
    pub const MIN: Q32 = Q32 {
        lo: 0,
        hi: 0x8000_0000,
    };
    /// Largest representable value, 2^31 - 2^-32.
    pub const MAX: Q32 = Q32 {
        lo: 0xFFFF_FFFF,
        hi: 0x7FFF_FFFF,
    };

    /// Reinterpret the 64-bit two's-complement bit pattern.
    pub const fn from_bits(bits: u64) -> Q32 {
        Q32 {
            lo: bits as u32,
            hi: (bits >> 32) as u32,
        }
    }

    /// The 64-bit two's-complement bit pattern.
    pub const fn to_bits(self) -> u64 {
        ((self.hi as u64) << 32) | self.lo as u64
    }

    /// Construct from an i32 integer (exact; value == n).
    pub const fn from_i32(n: i32) -> Q32 {
        Q32 {
            lo: 0,
            hi: n as u32,
        }
    }

    /// Construct from a raw fractional word: value == frac / 2^32 (unsigned, hi=0).
    pub const fn from_frac(frac: u32) -> Q32 {
        Q32 { lo: frac, hi: 0 }
    }

    /// Sign bit (true when negative).
    pub const fn is_negative(self) -> bool {
        (self.hi & 0x8000_0000) != 0
    }

    /// `self += f` where `f` is a non-negative 32-bit fractional addend
    /// (value `f / 2^32`). Explicit 32-bit carry; **wrapping**.
    #[inline]
    pub fn add_frac(&mut self, f: u32) {
        let lo = self.lo.wrapping_add(f);
        let carry = (lo < self.lo) as u32;
        self.lo = lo;
        self.hi = self.hi.wrapping_add(carry);
    }

    /// `self -= f` where `f` is a non-negative 32-bit fractional addend.
    /// Explicit 32-bit borrow; **wrapping**.
    #[inline]
    pub fn sub_frac(&mut self, f: u32) {
        let lo = self.lo;
        let borrow = (lo < f) as u32;
        self.lo = lo.wrapping_sub(f);
        self.hi = self.hi.wrapping_sub(borrow);
    }

    /// Limb-wise two's-complement add; **wrapping**.
    pub const fn wrapping_add(self, o: Q32) -> Q32 {
        let lo = self.lo.wrapping_add(o.lo);
        let carry = (lo < self.lo) as u32;
        Q32 {
            lo,
            hi: self.hi.wrapping_add(o.hi).wrapping_add(carry),
        }
    }

    /// Limb-wise two's-complement sub; **wrapping**.
    pub const fn wrapping_sub(self, o: Q32) -> Q32 {
        let lo = self.lo.wrapping_sub(o.lo);
        let borrow = (self.lo < o.lo) as u32;
        Q32 {
            lo,
            hi: self.hi.wrapping_sub(o.hi).wrapping_sub(borrow),
        }
    }

    /// Two's-complement negation; **wrapping** (MIN maps to itself).
    pub const fn wrapping_neg(self) -> Q32 {
        let nlo = (!self.lo).wrapping_add(1);
        let carry = (nlo == 0) as u32;
        Q32 {
            lo: nlo,
            hi: (!self.hi).wrapping_add(carry),
        }
    }

    /// Magnitude of the raw 64-bit bit pattern (|bits as i64|); used only by
    /// the limb multiply. Not the numeric Q32.32 magnitude.
    fn magnitude(self) -> u64 {
        if self.is_negative() {
            (!self.to_bits()).wrapping_add(1)
        } else {
            self.to_bits()
        }
    }

    /// Signed comparison (two's-complement).
    pub fn cmp_signed(&self, o: &Q32) -> Ordering {
        let a = self.hi as i32;
        let b = o.hi as i32;
        match a.cmp(&b) {
            Ordering::Equal => self.lo.cmp(&o.lo),
            other => other,
        }
    }

    /// `self * (frac / 2^32)` for a non-negative fraction `frac` (value in [0, 1)).
    /// Same rounding/wrapping as [Q32]'s [Mul](core::ops::Mul) implementation.
    pub fn mul_frac(self, frac: u32) -> Q32 {
        self * Q32::from_frac(frac)
    }

    /// A fixed signed fraction `self * num / 2^32`, where `num` is a signed 32-bit
    /// scale (value `num / 2^32`). Rounds half away from zero; **wrapping**.
    pub fn scale_i32(self, num: i32) -> Q32 {
        let neg = num < 0;
        let m = if neg {
            (num as u32).wrapping_neg()
        } else {
            num as u32
        };
        let mag = self.mul_frac(m);
        if neg {
            mag.wrapping_neg()
        } else {
            mag
        }
    }
}

impl PartialOrd for Q32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(core::cmp::Ord::cmp(self, other))
    }
}
impl Ord for Q32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_signed(other)
    }
}

/// Q32.32 x Q32.32 -> Q32.32: round half away from zero; **wrapping** (the top
/// 32 product bits are discarded). No 128-bit type is used.
impl core::ops::Mul for Q32 {
    type Output = Q32;

    fn mul(self, o: Q32) -> Q32 {
        let neg = self.is_negative() ^ o.is_negative();
        let l = umul128(self.magnitude(), o.magnitude());
        // 128-bit product P = [l3, l2, l1, l0]; Q32.32 result = bits [32, 96).
        let mut r_lo = l[1];
        let mut r_hi = l[2];
        if l[0] >= 0x8000_0000 {
            // round half away from zero
            let lo = r_lo.wrapping_add(1);
            let carry = (lo < r_lo) as u32;
            r_lo = lo;
            r_hi = r_hi.wrapping_add(carry);
        }
        let mag = Q32 { lo: r_lo, hi: r_hi };
        if neg {
            mag.wrapping_neg()
        } else {
            mag
        }
    }
}

impl core::fmt::Debug for Q32 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Q32(0x{:016x})", self.to_bits())
    }
}

/// Unsigned 64x64 -> 128 product, returned as four little-endian 32-bit limbs
/// (l0 least significant). The top limb (l3) may wrap and is only meaningful when
/// the caller only needs the low 96 bits — [Q32::mul] discards it, which is the
/// documented wrapping behaviour.
#[inline]
fn umul128(a: u64, b: u64) -> [u32; 4] {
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

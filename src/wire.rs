//! Fixed-width little-endian wire descriptors — the K3 wire-fidelity surface.
//!
//! This module ships the fixed-width algebraic descriptor that the design
//! review (REVIEW.md §1 A2, §4.1) requires before any descriptor crosses an
//! ABI: P0.2's `AlgebraSpec` carried `dim_n: usize` / `deg_d: usize`, which
//! are platform-width types (4 bytes on a 32-bit MCU, 8 on a 64-bit host) and
//! therefore wire-unsafe. Every field here is a fixed-width integer
//! (`u32`/`i32`/`i64`/`u64` family); **no wire field may ever be `usize` /
//! `isize`**.
//!
//! # Wire contract (pinned)
//!
//! * **Endianness: little-endian** for every multi-byte field — the same
//!   convention as the published 48 B `DeltaSlot` (whose layout is never
//!   resized; this descriptor is a separate wire type and never overlaps it).
//! * **Field order is fixed**: `magic`, `version`, `dim_n`, `deg_d`, `c0`,
//!   `coeffs[0..8]`, `reserved`. Reordering or resizing is a wire break; new
//!   fields may only arrive with a `version` bump and a new wire length.
//! * **Reserved bits are zero**: the `reserved` word and the coefficient
//!   slots beyond `deg_d` must decode as zero; encoders always write zero and
//!   decoders reject non-zero.
//! * **No alignment/padding dependence**: encoding is a sequence of explicit
//!   little-endian writes over a byte slice (`write_to`/`read_to` with
//!   checked lengths), never a memory copy of the struct; decoding never
//!   reads struct layout. The encoded byte string is therefore identical on
//!   32-bit and 64-bit targets by construction (K3, REVIEW.md §5).
//!
//! Zero third-party dependencies, `no_std`, `forbid(unsafe_code)` — the leaf
//! house law. Manual encoding follows the crate's own `to_le_bytes` model
//! (see [crate::delta_slot]); no `bytemuck`, no `unsafe impl Pod`.

/// Domain tag of the algebra-spec descriptor wire type (ASCII "TEAS",
/// little-endian). Prevents confusion with other wire types (the 48 B
/// DeltaSlot has its own tag space); domain separation per REVIEW.md §2.4.
pub const ALGEBRA_SPEC_MAGIC: u32 = 0x5341_4554;

/// Wire format version. Version 1 = the layout documented on this module.
pub const ALGEBRA_SPEC_VERSION: u32 = 1;

/// Encoded length of one [AlgebraSpec] descriptor, in bytes:
/// magic(4) + version(4) + dim_n(4) + deg_d(4) + c0(4) + coeffs(8*4) +
/// reserved(4) = 56.
pub const ALGEBRA_SPEC_LEN: usize = 56;

/// Maximum lattice embedding dimension N (matches [crate::ring::MAX_DIM_N]).
pub const MAX_DIM_N: u32 = 16;

/// Maximum algebraic degree D (matches [crate::ring::MAX_DEG_D]).
pub const MAX_DEG_D: u32 = 8;

/// Typed wire failures. Nothing in this module panics on malformed input:
/// every decode error and every short buffer is reported, never unwrapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    /// The destination/source buffer is shorter than the field or descriptor
    /// requires (`need` bytes needed, `got` available).
    BufferTooShort {
        /// Bytes required.
        need: usize,
        /// Bytes available.
        got: usize,
    },
    /// The magic word does not match [ALGEBRA_SPEC_MAGIC]: the bytes are not
    /// an algebra-spec descriptor (or belong to a different wire type).
    MagicMismatch {
        /// The magic word that was found.
        got: u32,
    },
    /// The version word is not [ALGEBRA_SPEC_VERSION].
    BadVersion {
        /// The version that was found.
        got: u32,
    },
    /// A reserved word, or a coefficient slot beyond `deg_d`, is non-zero.
    ReservedNonZero {
        /// The non-zero reserved word that was found.
        got: u32,
    },
    /// Structural bounds violated (N or D out of range, |c0| != 1, too few
    /// coefficients supplied).
    BadSpec,
}

impl core::fmt::Display for WireError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            WireError::BufferTooShort { need, got } => {
                write!(f, "wire buffer too short: need {} bytes, got {}", need, got)
            }
            WireError::MagicMismatch { got } => {
                write!(f, "bad algebra-spec magic word: {:#010x}", got)
            }
            WireError::BadVersion { got } => write!(f, "unsupported wire version {}", got),
            WireError::ReservedNonZero { got } => {
                write!(f, "reserved wire word is non-zero: {:#010x}", got)
            }
            WireError::BadSpec => f.write_str("invalid algebra specification"),
        }
    }
}

/// Encode a `u32` little-endian into `out` (needs >= 4 bytes); typed short-buffer error.
pub fn write_u32_le(out: &mut [u8], v: u32) -> Result<(), WireError> {
    if out.len() < 4 {
        return Err(WireError::BufferTooShort {
            need: 4,
            got: out.len(),
        });
    }
    out[..4].copy_from_slice(&v.to_le_bytes());
    Ok(())
}

/// Decode a `u32` little-endian from `buf` (needs >= 4 bytes); typed short-buffer error.
pub fn read_u32_le(buf: &[u8]) -> Result<u32, WireError> {
    if buf.len() < 4 {
        return Err(WireError::BufferTooShort {
            need: 4,
            got: buf.len(),
        });
    }
    Ok(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
}

/// Encode an `i32` little-endian into `out` (needs >= 4 bytes); typed short-buffer error.
pub fn write_i32_le(out: &mut [u8], v: i32) -> Result<(), WireError> {
    if out.len() < 4 {
        return Err(WireError::BufferTooShort {
            need: 4,
            got: out.len(),
        });
    }
    out[..4].copy_from_slice(&v.to_le_bytes());
    Ok(())
}

/// Decode an `i32` little-endian from `buf` (needs >= 4 bytes); typed short-buffer error.
pub fn read_i32_le(buf: &[u8]) -> Result<i32, WireError> {
    if buf.len() < 4 {
        return Err(WireError::BufferTooShort {
            need: 4,
            got: buf.len(),
        });
    }
    Ok(i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
}

/// Encode an `i64` little-endian into `out` (needs >= 8 bytes); typed short-buffer error.
pub fn write_i64_le(out: &mut [u8], v: i64) -> Result<(), WireError> {
    if out.len() < 8 {
        return Err(WireError::BufferTooShort {
            need: 8,
            got: out.len(),
        });
    }
    out[..8].copy_from_slice(&v.to_le_bytes());
    Ok(())
}

/// Decode an `i64` little-endian from `buf` (needs >= 8 bytes); typed short-buffer error.
pub fn read_i64_le(buf: &[u8]) -> Result<i64, WireError> {
    if buf.len() < 8 {
        return Err(WireError::BufferTooShort {
            need: 8,
            got: buf.len(),
        });
    }
    Ok(i64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]))
}

/// Encode a `u64` little-endian into `out` (needs >= 8 bytes); typed short-buffer error.
pub fn write_u64_le(out: &mut [u8], v: u64) -> Result<(), WireError> {
    if out.len() < 8 {
        return Err(WireError::BufferTooShort {
            need: 8,
            got: out.len(),
        });
    }
    out[..8].copy_from_slice(&v.to_le_bytes());
    Ok(())
}

/// Decode a `u64` little-endian from `buf` (needs >= 8 bytes); typed short-buffer error.
pub fn read_u64_le(buf: &[u8]) -> Result<u64, WireError> {
    if buf.len() < 8 {
        return Err(WireError::BufferTooShort {
            need: 8,
            got: buf.len(),
        });
    }
    Ok(u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]))
}

/// The fixed-width algebraic descriptor (REVIEW.md §1 A2 / §4.1): P0.2's
/// `AlgebraSpec` with its platform-width `usize` fields converted to `u32`.
///
/// For the minimal polynomial lambda^D = sum_{k=0}^{D-1} c_k lambda^k with
/// c0 in {-1, +1} (unimodular unit). `coeffs` holds c_0..c_{D-1} in
/// little-endian order; slots beyond `deg_d` are pinned zero by [Self::new]
/// and validated zero on decode.
///
/// All fields are fixed-width integers; this struct is a wire type and must
/// never grow a `usize`/`isize` field (K3 kill law, REVIEW.md §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AlgebraSpec {
    /// N: lattice embedding dimension, 1..=16.
    pub dim_n: u32,
    /// D: degree of the minimal polynomial of lambda, 1..=8.
    pub deg_d: u32,
    /// c_0, in {-1, +1} (unimodular unit requirement).
    pub c0: i32,
    /// c_0 .. c_{D-1} in little-endian order; slots beyond `deg_d` are zero.
    pub coeffs: [i32; MAX_DEG_D as usize],
}

impl AlgebraSpec {
    /// Build from a coefficient slice; validates structural bounds and
    /// |c0| = 1. Slots beyond `deg_d` are pinned zero.
    pub fn new(dim_n: u32, deg_d: u32, coeffs: &[i32]) -> Result<Self, WireError> {
        if dim_n == 0 || dim_n > MAX_DIM_N || deg_d == 0 || deg_d > MAX_DEG_D {
            return Err(WireError::BadSpec);
        }
        if coeffs.len() < deg_d as usize {
            return Err(WireError::BadSpec);
        }
        let c0 = coeffs[0];
        if c0 != 1 && c0 != -1 {
            return Err(WireError::BadSpec);
        }
        let mut c = [0i32; MAX_DEG_D as usize];
        let mut k = 0;
        while k < deg_d as usize {
            c[k] = coeffs[k];
            k += 1;
        }
        Ok(AlgebraSpec {
            dim_n,
            deg_d,
            c0,
            coeffs: c,
        })
    }

    /// Validate the invariants of a (possibly manually constructed) spec.
    /// Used by both the encoder (so an invalid struct can never reach the
    /// wire) and the decoder (so malformed bytes never become a struct).
    fn validate(&self) -> Result<(), WireError> {
        if self.dim_n == 0 || self.dim_n > MAX_DIM_N || self.deg_d == 0 || self.deg_d > MAX_DEG_D {
            return Err(WireError::BadSpec);
        }
        if self.c0 != 1 && self.c0 != -1 {
            return Err(WireError::BadSpec);
        }
        let mut k = self.deg_d as usize;
        while k < self.coeffs.len() {
            if self.coeffs[k] != 0 {
                return Err(WireError::BadSpec);
            }
            k += 1;
        }
        Ok(())
    }

    /// The 56-byte little-endian wire encoding (magic, version, fields,
    /// reserved=0). Validates first: an invalid struct is a typed error, never
    /// bytes on the wire.
    pub fn to_le_bytes(&self) -> Result<[u8; ALGEBRA_SPEC_LEN], WireError> {
        self.validate()?;
        let mut out = [0u8; ALGEBRA_SPEC_LEN];
        let mut o = 0usize;
        write_u32_le(&mut out[o..], ALGEBRA_SPEC_MAGIC)?;
        o += 4;
        write_u32_le(&mut out[o..], ALGEBRA_SPEC_VERSION)?;
        o += 4;
        write_u32_le(&mut out[o..], self.dim_n)?;
        o += 4;
        write_u32_le(&mut out[o..], self.deg_d)?;
        o += 4;
        write_i32_le(&mut out[o..], self.c0)?;
        o += 4;
        let mut k = 0;
        while k < self.coeffs.len() {
            write_i32_le(&mut out[o..], self.coeffs[k])?;
            o += 4;
            k += 1;
        }
        write_u32_le(&mut out[o..], 0)?; // reserved: pinned zero
        Ok(out)
    }

    /// Stream form of [Self::to_le_bytes] over a byte slice: writes the
    /// descriptor into `out` (needs >= [ALGEBRA_SPEC_LEN] bytes; extra bytes
    /// are untouched), with checked lengths.
    pub fn write_to(&self, out: &mut [u8]) -> Result<(), WireError> {
        let bytes = self.to_le_bytes()?;
        if out.len() < ALGEBRA_SPEC_LEN {
            return Err(WireError::BufferTooShort {
                need: ALGEBRA_SPEC_LEN,
                got: out.len(),
            });
        }
        out[..ALGEBRA_SPEC_LEN].copy_from_slice(&bytes);
        Ok(())
    }

    /// Decode from exactly [ALGEBRA_SPEC_LEN] little-endian bytes.
    pub fn from_le_bytes(b: &[u8; ALGEBRA_SPEC_LEN]) -> Result<Self, WireError> {
        Self::read_from(b)
    }

    /// Stream form of [Self::from_le_bytes] over a byte slice: reads the
    /// first [ALGEBRA_SPEC_LEN] bytes (extra bytes ignored — stream framing is
    /// the caller's), validating magic, version, field bounds, zeroed
    /// reserved/coefficient slots.
    pub fn read_from(buf: &[u8]) -> Result<Self, WireError> {
        if buf.len() < ALGEBRA_SPEC_LEN {
            return Err(WireError::BufferTooShort {
                need: ALGEBRA_SPEC_LEN,
                got: buf.len(),
            });
        }
        let magic = read_u32_le(&buf[0..4])?;
        if magic != ALGEBRA_SPEC_MAGIC {
            return Err(WireError::MagicMismatch { got: magic });
        }
        let version = read_u32_le(&buf[4..8])?;
        if version != ALGEBRA_SPEC_VERSION {
            return Err(WireError::BadVersion { got: version });
        }
        let dim_n = read_u32_le(&buf[8..12])?;
        let deg_d = read_u32_le(&buf[12..16])?;
        let c0 = read_i32_le(&buf[16..20])?;
        let mut coeffs = [0i32; MAX_DEG_D as usize];
        let mut k = 0;
        let mut o = 20usize;
        while k < coeffs.len() {
            coeffs[k] = read_i32_le(&buf[o..o + 4])?;
            o += 4;
            k += 1;
        }
        let reserved = read_u32_le(&buf[o..o + 4])?;
        if reserved != 0 {
            return Err(WireError::ReservedNonZero { got: reserved });
        }
        let spec = AlgebraSpec {
            dim_n,
            deg_d,
            c0,
            coeffs,
        };
        spec.validate()?;
        Ok(spec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::splitmix32;

    /// Canonical golden descriptor: Z[phi] with lambda^2 = lambda + 1
    /// (N = 2, D = 2, c = [1, 1]), the algebra the P0.2 regime table measured.
    fn golden_phi() -> AlgebraSpec {
        AlgebraSpec::new(2, 2, &[1, 1]).unwrap()
    }

    /// Pinned golden encoding of [golden_phi] (REVIEW.md §5 K3: the canonical
    /// fixed-width LE byte string, frozen so any layout/width drift breaks this
    /// test on every target). Hex view, little-endian fields:
    /// 54454153 01000000 02000000 02000000 01000000 01000000 01000000
    /// 00000000 x6 00000000.
    const GOLDEN_PHI_BYTES: [u8; ALGEBRA_SPEC_LEN] = [
        0x54, 0x45, 0x41, 0x53, // magic "TEAS" LE
        0x01, 0x00, 0x00, 0x00, // version 1
        0x02, 0x00, 0x00, 0x00, // dim_n 2
        0x02, 0x00, 0x00, 0x00, // deg_d 2
        0x01, 0x00, 0x00, 0x00, // c0 +1
        0x01, 0x00, 0x00, 0x00, // coeffs[0] = 1
        0x01, 0x00, 0x00, 0x00, // coeffs[1] = 1
        0x00, 0x00, 0x00, 0x00, // coeffs[2] zero
        0x00, 0x00, 0x00, 0x00, // coeffs[3] zero
        0x00, 0x00, 0x00, 0x00, // coeffs[4] zero
        0x00, 0x00, 0x00, 0x00, // coeffs[5] zero
        0x00, 0x00, 0x00, 0x00, // coeffs[6] zero
        0x00, 0x00, 0x00, 0x00, // coeffs[7] zero
        0x00, 0x00, 0x00, 0x00, // reserved zero
    ];

    /// Seeded descriptor generator: deterministic via the crate's own
    /// splitmix32 (no RNG crate, no host entropy).
    fn seeded_spec(seed: u32) -> AlgebraSpec {
        let mut state = seed;
        let mut next = move || {
            state = splitmix32(state);
            state
        };
        let dim_n = 1 + next() % MAX_DIM_N;
        let deg_d = 1 + next() % MAX_DEG_D;
        let mut coeffs = [0i32; MAX_DEG_D as usize];
        coeffs[0] = if next() % 2 == 0 { 1 } else { -1 };
        let mut k = 1;
        while k < deg_d as usize {
            coeffs[k] = (next() % 2001) as i32 - 1000;
            k += 1;
        }
        AlgebraSpec::new(dim_n, deg_d, &coeffs).unwrap()
    }

    #[test]
    fn golden_phi_descriptor_hex_is_pinned() {
        let spec = golden_phi();
        let bytes = spec.to_le_bytes().unwrap();
        assert_eq!(bytes, GOLDEN_PHI_BYTES);
        // decode -> re-encode is canonical (byte-identical)
        let back = AlgebraSpec::read_from(&bytes).unwrap();
        assert_eq!(back, spec);
        assert_eq!(back.to_le_bytes().unwrap(), bytes);
    }

    #[test]
    fn seeded_roundtrip_determinism() {
        // K3 property: encode -> decode -> encode is byte-identical for every
        // seeded descriptor; the encoding depends only on field values.
        for seed in 0..256u32 {
            let spec = seeded_spec(seed);
            let b1 = spec.to_le_bytes().unwrap();
            assert_eq!(b1.len(), ALGEBRA_SPEC_LEN);
            assert_eq!(read_u32_le(&b1).unwrap(), ALGEBRA_SPEC_MAGIC);
            let dec = AlgebraSpec::read_from(&b1).unwrap();
            assert_eq!(dec, spec, "seed {}", seed);
            let b2 = dec.to_le_bytes().unwrap();
            assert_eq!(b1, b2, "roundtrip determinism, seed {}", seed);
        }
    }

    #[test]
    fn encoding_depends_only_on_field_values() {
        // Same logical descriptor built two ways (validated constructor vs
        // struct literal) must encode identically: construction path, memory
        // layout and pointer width play no part in the byte string.
        let a = AlgebraSpec::new(2, 2, &[1, 1]).unwrap();
        let b = AlgebraSpec {
            dim_n: 2,
            deg_d: 2,
            c0: 1,
            coeffs: [1, 1, 0, 0, 0, 0, 0, 0],
        };
        assert_eq!(a.to_le_bytes().unwrap(), b.to_le_bytes().unwrap());
    }

    #[test]
    fn negative_control_usize_divergence_is_detectable() {
        // K3 negative control (REVIEW.md §5 K3): P0.2's AlgebraSpec carried
        // dim_n/deg_d as usize — platform-width. On a 64-bit test host a
        // usize-typed field encodes to 8 bytes (usize::to_le_bytes) and
        // diverges from the pinned 4-byte golden field, so the golden-hex test
        // fails: the suite catches the divergence. (On a 32-bit host the widths
        // coincide; there the pinned golden plus the thumbv8m.main compile-only
        // gate carry detection — see SPIKE-NOTES.md.)
        assert_eq!(
            core::mem::size_of::<usize>(),
            8,
            "64-bit test host assumption (x86_64 gate)"
        );
        assert_eq!(2usize.to_le_bytes().len(), 8);
        // The shipped wire struct carries no platform-width field: fixed 44 B
        // (u32 + u32 + i32 + [i32; 8], all 4-byte, no padding).
        assert_eq!(core::mem::size_of::<AlgebraSpec>(), 4 + 4 + 4 + 8 * 4);
    }

    #[test]
    fn short_buffers_are_typed_errors_not_panics() {
        let spec = golden_phi();
        let mut short = [0u8; ALGEBRA_SPEC_LEN - 1];
        assert!(matches!(
            spec.write_to(&mut short),
            Err(WireError::BufferTooShort { .. })
        ));
        assert!(matches!(
            AlgebraSpec::read_from(&short),
            Err(WireError::BufferTooShort { .. })
        ));
        assert!(matches!(
            write_u32_le(&mut [0u8; 3], 7),
            Err(WireError::BufferTooShort { .. })
        ));
        assert!(matches!(
            read_u32_le(&[]),
            Err(WireError::BufferTooShort { .. })
        ));
        assert!(matches!(
            write_i64_le(&mut [0u8; 7], 7),
            Err(WireError::BufferTooShort { .. })
        ));
        assert!(matches!(
            read_i64_le(&[0u8; 4]),
            Err(WireError::BufferTooShort { .. })
        ));
        // Exact-length buffers work; extra bytes are ignored on read.
        let mut exact = [0u8; ALGEBRA_SPEC_LEN];
        spec.write_to(&mut exact).unwrap();
        assert!(AlgebraSpec::read_from(&exact).is_ok());
        let mut padded = [0u8; ALGEBRA_SPEC_LEN + 5];
        spec.write_to(&mut padded).unwrap();
        assert_eq!(AlgebraSpec::read_from(&padded).unwrap(), spec);
    }

    #[test]
    fn reserved_and_beyond_deg_must_be_zero() {
        let spec = golden_phi();
        let mut bytes = spec.to_le_bytes().unwrap();
        bytes[52] = 1; // reserved word non-zero
        assert!(matches!(
            AlgebraSpec::read_from(&bytes),
            Err(WireError::ReservedNonZero { .. })
        ));
        let mut bytes2 = spec.to_le_bytes().unwrap();
        bytes2[28] = 7; // coeffs[2] (offset 20 + 2*4) non-zero with deg_d = 2
        assert!(matches!(
            AlgebraSpec::read_from(&bytes2),
            Err(WireError::BadSpec)
        ));
        // magic / version gates
        let mut bytes3 = spec.to_le_bytes().unwrap();
        bytes3[0] ^= 0xFF;
        assert!(matches!(
            AlgebraSpec::read_from(&bytes3),
            Err(WireError::MagicMismatch { .. })
        ));
        let mut bytes4 = spec.to_le_bytes().unwrap();
        bytes4[4] = 2;
        assert!(matches!(
            AlgebraSpec::read_from(&bytes4),
            Err(WireError::BadVersion { .. })
        ));
    }

    #[test]
    fn invalid_descriptors_are_typed() {
        assert!(AlgebraSpec::new(0, 2, &[1, 1]).is_err());
        assert!(AlgebraSpec::new(17, 2, &[1, 1]).is_err());
        assert!(AlgebraSpec::new(2, 9, &[1, 1]).is_err());
        assert!(AlgebraSpec::new(2, 3, &[1, 1]).is_err()); // coeffs.len() < deg_d
        assert!(AlgebraSpec::new(2, 2, &[2, 1]).is_err()); // c0 != ±1
        assert!(AlgebraSpec::new(2, 2, &[-1, 1]).is_ok()); // c0 = -1 valid
                                                           // A manually corrupted struct cannot reach the wire either.
        let mut bad = golden_phi();
        bad.c0 = 0;
        assert!(bad.to_le_bytes().is_err());
        assert!(bad.write_to(&mut [0u8; ALGEBRA_SPEC_LEN]).is_err());
    }

    #[test]
    fn primitive_codecs_roundtrip_values() {
        let mut buf = [0u8; 32];
        write_u32_le(&mut buf[..4], 0xDEAD_BEEF).unwrap();
        assert_eq!(read_u32_le(&buf[..4]).unwrap(), 0xDEAD_BEEF);
        write_i32_le(&mut buf[4..8], -123_456).unwrap();
        assert_eq!(read_i32_le(&buf[4..8]).unwrap(), -123_456);
        write_i64_le(&mut buf[8..16], -1i64 << 62).unwrap();
        assert_eq!(read_i64_le(&buf[8..16]).unwrap(), -1i64 << 62);
        write_u64_le(&mut buf[16..24], u64::MAX).unwrap();
        assert_eq!(read_u64_le(&buf[16..24]).unwrap(), u64::MAX);
        // Little-endian check: least-significant byte first.
        write_u32_le(&mut buf[..4], 0x0102_0304).unwrap();
        assert_eq!(&buf[..4], &[4, 3, 2, 1]);
    }

    #[test]
    fn limit_constants_match_ring_arrays() {
        // wire::MAX_DIM_N / MAX_DEG_D (u32, wire fields) must agree with the
        // ring module's array dimensions (usize).
        assert_eq!(crate::ring::MAX_DIM_N as u32, MAX_DIM_N);
        assert_eq!(crate::ring::MAX_DEG_D as u32, MAX_DEG_D);
    }
}

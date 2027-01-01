//! Packed ternary ({-1, 0, +1}) tiles and their reductions.
//!
//! Packing follows the z3-sm89 / ternary-slot convention: 2 bits per trit,
//! 16 trits per u32 word, little-endian trit order (trit j in bits [2j+1 : 2j]).
//! Codes: 00 = 0, 01 = +1, 10 = -1, 11 = reserved (never emitted; treated as 0).
//!
//! [project] reproduces the reference (ternary-slot) reduction **bit-exactly**: the two
//! Q32.32 projections `dot`/`dot2` over the canonical tile are accumulated with
//! [Q32::add_frac]/[Q32::sub_frac] (32-bit limb carry/borrow, no 64-bit add, no
//! 128-bit type), which is what the Cortex-M33-mirror consumer does.
//!
//! [matvec] / [matvec_alpha] are the *inference* form of the same kernel: a
//! ternary-weight dot product against real (fixed-point) inputs, optionally scaled
//! by a shared alpha.

use crate::hash::splitmix32;
use crate::q32::Q32;

/// Chirp constant for the primary projection (golden-ratio).
pub const C: u32 = 0x9E37_79B9;
/// Independent second chirp constant.
pub const C2: u32 = 0x85EB_CA6B;

/// Trit value for a 2-bit code (11 -> 0, reserved).
#[inline]
pub const fn code_to_weight(code: u32) -> i32 {
    match code & 3 {
        1 => 1,
        2 => -1,
        _ => 0,
    }
}

/// Number of trits packed in one u32 word.
pub const TRITS_PER_WORD: u32 = 16;

/// Generate one packed word (16 trits) deterministically. Trit j uses
/// `splitmix32(base + j + seed) & 3`, code 3 -> 0 (reserved never emitted).
/// Byte-identical to the projection study's `tile_word`.
#[inline]
pub fn tile_word(base: u32, seed: u32) -> u32 {
    let mut w = 0u32;
    let mut j = 0u32;
    while j < TRITS_PER_WORD {
        let code = splitmix32(base.wrapping_add(j).wrapping_add(seed)) & 3;
        let c = if code == 3 { 0 } else { code };
        w |= (c & 3) << (2 * j);
        j += 1;
    }
    w
}

/// Trit code (0..3) at position j (little-endian) within a word.
#[inline]
pub const fn trit_code(word: u32, j: u32) -> u32 {
    (word >> (2 * j)) & 3
}

/// Number of nonzero trit codes in a word (any code != 00), matching the projection study's
/// `mag_word`. The reserved code 11 is counted as nonzero by this formula, but
/// [tile_word] never emits it.
#[inline]
pub fn mag_word(word: u32) -> u32 {
    ((word | (word >> 1)) & 0x5555_5555).count_ones()
}

/// Reduce one packed word into a Q32 accumulator at step `t` with chirp `c`,
/// using the 32-bit-limb add/sub (no 64-bit add in the core).
#[inline]
pub fn reduce_word_limb(acc: &mut Q32, word: u32, w: u32, t: u32, c: u32) {
    let base = w.wrapping_mul(TRITS_PER_WORD).wrapping_add(t);
    let mut j = 0u32;
    while j < TRITS_PER_WORD {
        let code = trit_code(word, j);
        let x = base.wrapping_add(j).wrapping_mul(c);
        if code == 1 {
            acc.add_frac(x);
        } else if code == 2 {
            acc.sub_frac(x);
        }
        j += 1;
    }
}

/// The two Q32.32 projections plus the nonzero-weight count for a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Projection {
    pub dot: Q32,
    pub dot2: Q32,
    pub mag: u64,
}

/// Reduce a whole packed ternary tile (words) at step `t` into the reference
/// projections. Bit-exact against the ternary-slot host/GPU reduction.
pub fn project(words: &[u32], t: u32) -> Projection {
    let mut d1 = Q32::ZERO;
    let mut d2 = Q32::ZERO;
    let mut m = 0u64;
    for (w, &word) in words.iter().enumerate() {
        reduce_word_limb(&mut d1, word, w as u32, t, C);
        reduce_word_limb(&mut d2, word, w as u32, t, C2);
        m += mag_word(word) as u64;
    }
    Projection {
        dot: d1,
        dot2: d2,
        mag: m,
    }
}

/// Ternary-weight dot product `sum_i w_i * x_i` (no alpha), where `w_i` are packed
/// in `words` (16 trits/word) and `x_i` are Q0.32 fractional inputs (`x_i / 2^32`).
///
/// **Precondition:** `xs.len() == words.len() * 16`. Accumulation is wrapping
/// (documented: `|sum| < 2^31` for the result to be exact, i.e. at most ~2^31
/// active weights of magnitude 1).
pub fn matvec(words: &[u32], xs: &[u32]) -> Q32 {
    let mut acc = Q32::ZERO;
    let mut i = 0usize;
    for &word in words {
        let mut j = 0u32;
        while j < TRITS_PER_WORD {
            // Skip trailing inputs if the caller's lengths mismatch (defensive:
            // documented precondition keeps this from firing in valid use).
            if i < xs.len() {
                let code = trit_code(word, j);
                let x = xs[i];
                if code == 1 {
                    acc.add_frac(x);
                } else if code == 2 {
                    acc.sub_frac(x);
                }
            }
            i += 1;
            j += 1;
        }
    }
    acc
}

/// `alpha * matvec(words, xs)`: a ternary-weight layer scaled by a shared Q32.32
/// factor (round half away from zero; wrapping, see [Q32::mul]).
pub fn matvec_alpha(words: &[u32], xs: &[u32], alpha: Q32) -> Q32 {
    matvec(words, xs) * alpha
}

/// A reserved trit code (`11`) found in an externally supplied word.
///
/// The wrapping paths ([matvec], [matvec_alpha], [project]) keep the
/// published contract: code `11` contributes weight 0. The strict paths
/// refuse the word instead of guessing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservedCode {
    /// Code `11` at trit `trit` of `words[word]`.
    Reserved {
        /// Index of the packed word.
        word: usize,
        /// Trit index within that word, `0..16`.
        trit: u32,
    },
}

impl core::fmt::Display for ReservedCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ReservedCode::Reserved { word, trit } => {
                write!(f, "reserved trit code 11 at word {word} trit {trit}")
            }
        }
    }
}

/// First reserved code in `words`, scanning words in order and trits
/// little-endian within each word. `None` when every code is a trit.
pub fn first_reserved(words: &[u32]) -> Option<ReservedCode> {
    for (w, &word) in words.iter().enumerate() {
        let mut j = 0u32;
        while j < TRITS_PER_WORD {
            if trit_code(word, j) == 3 {
                return Some(ReservedCode::Reserved { word: w, trit: j });
            }
            j += 1;
        }
    }
    None
}

/// Strict matvec. Refuses any externally supplied word that carries
/// reserved code `11`. On accepted words the result bits equal [matvec].
pub fn try_matvec(words: &[u32], xs: &[u32]) -> Result<Q32, ReservedCode> {
    if let Some(err) = first_reserved(words) {
        return Err(err);
    }
    Ok(matvec(words, xs))
}

/// Strict alpha-scaled matvec. Same refusal rule as [try_matvec].
pub fn try_matvec_alpha(words: &[u32], xs: &[u32], alpha: Q32) -> Result<Q32, ReservedCode> {
    let acc = try_matvec(words, xs)?;
    Ok(acc * alpha)
}

/// Strict projection. Refuses reserved code `11` before the wrapping
/// reduce. On accepted words the result equals [project].
pub fn try_project(words: &[u32], t: u32) -> Result<Projection, ReservedCode> {
    if let Some(err) = first_reserved(words) {
        return Err(err);
    }
    Ok(project(words, t))
}

//! Deterministic hashing/mixing used for golden inputs and receipts.
//!
//! * [splitmix32] — the splitmix32 finalizer, byte-identical to the reference
//!   (ternary-slot) deterministic tile generator.
//! * [Fnv1a128] / [fnv1a128] — FNV-1a 128-bit non-cryptographic digest, computed
//!   with 32-bit limbs and u64 intermediates (no u128/i128), byte-identical to the
//!   gridclaw-wire / ternary-slot receipts.
//!
//! FNV-1a is **not** cryptographic; it is a stable transport-level checksum.

/// FNV-1a 128-bit offset basis (standard), as four little-endian limbs.
const FNV128_OFFSET: [u32; 4] = [0x6295_c58d, 0x62b8_2175, 0x07bb_0142, 0x6c62_272e];
/// FNV 128-bit prime = 2^88 + 0x13b; multiplied limb-wise as h*0x13b + h<<88.
const FNV128_PRIME_LOW: u32 = 0x0000_013b;

/// splitmix32 finalizer (deterministic 32-bit mixer).
#[inline]
pub fn splitmix32(x: u32) -> u32 {
    let mut x = x.wrapping_add(0x9e37_79b9);
    x = (x ^ (x >> 16)).wrapping_mul(0x21f0_aaad);
    x = (x ^ (x >> 15)).wrapping_mul(0x735a_2d97);
    x ^ (x >> 15)
}

/// FNV-1a 128-bit hasher on 32-bit limbs. Non-cryptographic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fnv1a128 {
    l0: u32,
    l1: u32,
    l2: u32,
    l3: u32,
}

impl Default for Fnv1a128 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv1a128 {
    pub const fn new() -> Self {
        Self {
            l0: FNV128_OFFSET[0],
            l1: FNV128_OFFSET[1],
            l2: FNV128_OFFSET[2],
            l3: FNV128_OFFSET[3],
        }
    }

    /// Feed raw bytes.
    #[inline(never)]
    pub fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.l0 ^= b as u32;
            self.mul_prime();
        }
    }

    /// `h *= prime` where prime = 2^88 + 0x13b, on 32-bit limbs (no u128).
    fn mul_prime(&mut self) {
        let (h0, h1, h2, h3) = (self.l0, self.l1, self.l2, self.l3);
        let mut t = (h0 as u64) * (FNV128_PRIME_LOW as u64);
        let r0 = t as u32;
        let mut carry = t >> 32;
        t = (h1 as u64) * (FNV128_PRIME_LOW as u64) + carry;
        let r1 = t as u32;
        carry = t >> 32;
        t = (h2 as u64) * (FNV128_PRIME_LOW as u64) + carry;
        let r2 = t as u32;
        carry = t >> 32;
        t = (h3 as u64) * (FNV128_PRIME_LOW as u64) + carry;
        let r3 = t as u32;
        // h<<88 contributes (h0 & 0xff)<<24 to limb 2 and (h0>>8 | (h1&0xff)<<24) to limb 3.
        let s2 = (h0 & 0xFF) << 24;
        let s3 = (h0 >> 8) | ((h1 & 0xFF) << 24);
        let a2 = r2.wrapping_add(s2);
        let cy = (a2 < r2) as u32;
        let a3 = r3.wrapping_add(s3).wrapping_add(cy);
        self.l0 = r0;
        self.l1 = r1;
        self.l2 = a2;
        self.l3 = a3;
    }

    /// The 128-bit digest as 16 big-endian bytes (most significant first).
    pub fn finish(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.l3.to_be_bytes());
        out[4..8].copy_from_slice(&self.l2.to_be_bytes());
        out[8..12].copy_from_slice(&self.l1.to_be_bytes());
        out[12..16].copy_from_slice(&self.l0.to_be_bytes());
        out
    }

    /// The digest as four limbs, most-significant-first ([l3, l2, l1, l0]).
    pub fn limbs_msb(self) -> [u32; 4] {
        [self.l3, self.l2, self.l1, self.l0]
    }
}

/// One-shot FNV-1a 128 digest as 16 big-endian bytes. Non-cryptographic.
pub fn fnv1a128(bytes: &[u8]) -> [u8; 16] {
    let mut h = Fnv1a128::new();
    h.update(bytes);
    h.finish()
}

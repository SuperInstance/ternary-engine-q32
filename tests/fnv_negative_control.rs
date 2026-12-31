//! K2 (REVIEW.md kill): the FNV-1a128 fingerprint's exact carry structure is
//! pinned by an INDEPENDENT u128 implementation, and mutations of its
//! constants/carries are PROVEN to change the digest.
//!
//! Why this test exists: the CPU<->GPU identity work (P0.3) caught a
//! rewrite of this same multiplication that regrouped carries and was
//! "equivalent-looking" but corrupted the digest class of results. A
//! pinned vector only proves THIS build matches ITSELF; an independent
//! formula proves the limb algorithm matches the definition it claims
//! (h <- (h xor b); h *= 2^88 + 0x13b, mod 2^128). The mutation probes
//! prove the pin is load-bearing: remove a carry term or bump the prime
//! and the suite fails.

use ternary_engine::hash::Fnv1a128;

const PRIME: u128 = (1u128 << 88) + 0x13b;
const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;

fn reference_fnv1a(bytes: &[u8]) -> [u8; 16] {
    let mut h = OFFSET;
    for &b in bytes {
        h ^= b as u128;
        h = h.wrapping_mul(PRIME);
    }
    h.to_be_bytes()
}

fn crate_digest(bytes: &[u8]) -> [u8; 16] {
    let mut f = Fnv1a128::new();
    f.update(bytes);
    f.finish()
}

#[test]
fn limb_algorithm_matches_u128_definition_on_pinned_inputs() {
    let cases: Vec<Vec<u8>> = vec![
        vec![],
        b"a".to_vec(),
        b"foobar".to_vec(),
        (0u8..=255).collect(),
    ];
    for c in &cases {
        assert_eq!(crate_digest(c), reference_fnv1a(c), "len {}", c.len());
    }
    // empty input is the offset basis, big-endian
    assert_eq!(&crate_digest(&[])[..], &OFFSET.to_be_bytes()[..]);
}

#[test]
fn seeded_sweep_matches_independent_definition() {
    // fixed seed, no deps: xorshift64*
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut buf = vec![0u8; 1024];
    for round in 0..64u32 {
        for b in buf.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s >> (round % 57)) as u8;
        }
        let n = 1 + ((buf[0] as usize) << 4) % buf.len();
        assert_eq!(
            crate_digest(&buf[..n]),
            reference_fnv1a(&buf[..n]),
            "round {}",
            round
        );
    }
}

/// A copy of the limb algorithm with a MUTATED prime constant. Must differ.
fn limb_variant(
    mut state: [u32; 4],
    bytes: &[u8],
    prime_low: u32,
    drop_shift: bool,
    drop_carry: bool,
) -> [u8; 16] {
    let (mut l0, mut l1, mut l2, mut l3) = (state[0], state[1], state[2], state[3]);
    for &b in bytes {
        l0 ^= b as u32;
        let (h0, h1, h2, h3) = (l0, l1, l2, l3);
        let mut t = (h0 as u64) * (prime_low as u64);
        let r0 = t as u32;
        let mut carry = t >> 32;
        t = (h1 as u64) * (prime_low as u64) + carry;
        let r1 = t as u32;
        carry = t >> 32;
        t = (h2 as u64) * (prime_low as u64) + carry;
        let r2 = t as u32;
        carry = t >> 32;
        t = (h3 as u64) * (prime_low as u64) + carry;
        let r3 = t as u32;
        let (mut a2, mut a3) = (r2, r3);
        if !drop_shift {
            let s2 = (h0 & 0xFF) << 24;
            let s3 = (h0 >> 8) | ((h1 & 0xFF) << 24);
            a2 = r2.wrapping_add(s2);
            let cy = (a2 < r2) as u32;
            a3 = r3.wrapping_add(s3);
            if !drop_carry {
                a3 = a3.wrapping_add(cy);
            }
        }
        (l0, l1, l2, l3) = (r0, r1, a2, a3);
    }
    state = [l0, l1, l2, l3];
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&state[3].to_be_bytes());
    out[4..8].copy_from_slice(&state[2].to_be_bytes());
    out[8..12].copy_from_slice(&state[1].to_be_bytes());
    out[12..16].copy_from_slice(&state[0].to_be_bytes());
    out
}

fn offset_limbs() -> [u32; 4] {
    [0x6295_c58d, 0x62b8_2175, 0x07bb_0142, 0x6c62_272e]
}

#[test]
fn mutated_prime_changes_the_digest() {
    let input = b"ternary";
    let honest = limb_variant(offset_limbs(), input, 0x0000_013b, false, false);
    assert_eq!(
        honest,
        crate_digest(input),
        "the copy itself must agree first"
    );
    let mutated = limb_variant(offset_limbs(), input, 0x0000_013c, false, false);
    assert_ne!(mutated, honest, "prime mutation must move the digest");
}

#[test]
fn dropped_carry_term_changes_the_digest() {
    let input = b"carry315";
    let honest = limb_variant(offset_limbs(), input, 0x0000_013b, false, false);
    let nocarry = limb_variant(offset_limbs(), input, 0x0000_013b, false, true);
    let noshift = limb_variant(offset_limbs(), input, 0x0000_013b, true, false);
    assert_ne!(nocarry, honest, "dropping the limb-3 carry must be visible");
    assert_ne!(noshift, honest, "dropping the <<88 add must be visible");
}

//! Ternary tile / matvec / projection tests, including an independent 64-bit oracle.

mod common;

use common::Rng;
use ternary_engine::q32::Q32;
use ternary_engine::ternary::{self, code_to_weight, mag_word, matvec, project, tile_word};

/// Independent u64-oracle reduce of one word (mirrors the projection study reduce_word_u64).
fn reduce_word_u64(acc: u64, word: u32, w: u32, t: u32, c: u32) -> u64 {
    let base = w.wrapping_mul(16).wrapping_add(t);
    let mut a = acc;
    for j in 0..16u32 {
        let code = (word >> (2 * j)) & 3;
        let x = (base.wrapping_add(j).wrapping_mul(c)) as u64;
        if code == 1 {
            a = a.wrapping_add(x);
        } else if code == 2 {
            a = a.wrapping_sub(x);
        }
    }
    a
}

#[test]
fn tile_word_is_deterministic_and_never_emits_reserved_code() {
    for seed in [0xDE03u32, 0x12345, 0, 0xFFFF_FFFF] {
        for base in [0u32, 16, 1024, 0xFFFF_FFF0] {
            let a = tile_word(base, seed);
            let b = tile_word(base, seed);
            assert_eq!(a, b, "determinism");
            for j in 0..16u32 {
                assert_ne!((a >> (2 * j)) & 3, 3, "reserved code 11 must not appear");
            }
        }
    }
}

#[test]
fn mag_word_counts_nonzero_trits() {
    let mut rng = Rng::new(0x6A6);
    for _ in 0..10_000 {
        let word = rng.next_u32();
        let mut expected = 0u32;
        for j in 0..16u32 {
            let c = (word >> (2 * j)) & 3;
            if c != 0 {
                expected += 1;
            }
        }
        assert_eq!(mag_word(word), expected);
    }
    assert_eq!(mag_word(0), 0);
    assert_eq!(mag_word(0x5555_5555), 16); // all +1
    assert_eq!(mag_word(0xAAAA_AAAA), 16); // all -1
    assert_eq!(mag_word(0xFFFF_FFFF), 16); // all reserved 11 (counted nonzero, the projection study semantics)
}

#[test]
fn code_to_weight_is_canonical() {
    assert_eq!(code_to_weight(0), 0);
    assert_eq!(code_to_weight(1), 1);
    assert_eq!(code_to_weight(2), -1);
    assert_eq!(code_to_weight(3), 0); // reserved -> 0
}

#[test]
fn project_matches_u64_oracle_across_tiles_and_steps() {
    let mut rng = Rng::new(0x9A7);
    for &nwords in &[1usize, 3, 64, 1024] {
        let mut words = vec![0u32; nwords];
        for (w, slot) in words.iter_mut().enumerate() {
            *slot = tile_word((w as u32) * 16, 0xDE03);
        }
        for &t in &[0u32, 1, 7, 10000] {
            let p = project(&words, t);
            let mut o1 = 0u64;
            let mut o2 = 0u64;
            let mut m = 0u64;
            for (w, &word) in words.iter().enumerate() {
                o1 = reduce_word_u64(o1, word, w as u32, t, ternary::C);
                o2 = reduce_word_u64(o2, word, w as u32, t, ternary::C2);
                m += mag_word(word) as u64;
            }
            assert_eq!(p.dot.to_bits(), o1, "dot nw={nwords} t={t}");
            assert_eq!(p.dot2.to_bits(), o2, "dot2 nw={nwords} t={t}");
            assert_eq!(p.mag, m);
        }
        // silence unused rng warning while keeping determinism harness available
        let _ = rng.next_u64();
    }
}

/// Independent i64-oracle matvec: sum_i w_i * x_i.
fn matvec_ref(words: &[u32], xs: &[u32]) -> i64 {
    let mut acc: i64 = 0;
    for (w, &word) in words.iter().enumerate() {
        for j in 0..16u32 {
            let code = (word >> (2 * j)) & 3;
            let x = xs[w * 16 + j as usize] as i64;
            acc += match code {
                1 => x,
                2 => -x,
                _ => 0,
            };
        }
    }
    acc
}

#[test]
fn matvec_matches_i64_oracle() {
    let mut rng = Rng::new(0x4E17);
    for &nwords in &[1usize, 2, 16, 64] {
        let n = nwords * 16;
        let words: Vec<u32> = (0..nwords)
            .map(|w| tile_word((w as u32) * 16, 0xDE04))
            .collect();
        let xs: Vec<u32> = (0..n).map(|_| rng.next_u32()).collect();
        let got = matvec(&words, &xs);
        assert_eq!(
            got.to_bits(),
            matvec_ref(&words, &xs) as u64,
            "nwords={nwords}"
        );
    }
}

#[test]
fn matvec_is_deterministic_and_alpha_scales() {
    let words: Vec<u32> = (0..16u32).map(|w| tile_word(w * 16, 0xDE04)).collect();
    let xs: Vec<u32> = (0..256u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
    let a = matvec(&words, &xs);
    let b = matvec(&words, &xs);
    assert_eq!(a, b);
    let alpha = Q32::from_frac(0x6000_0000); // 0.375
    let scaled = ternary::matvec_alpha(&words, &xs, alpha);
    assert_eq!(scaled, a * alpha);
    // scale by ONE leaves the value unchanged
    assert_eq!(ternary::matvec_alpha(&words, &xs, Q32::ONE), a);
}

//! Strict decode of reserved code 11.
//!
//! Seed `0xC0DE00115EED0003`, 10,000 words, each forced to carry at least
//! one code 11. The wrapping path stays the published contract. The
//! strict path must refuse. The denominator is printed.

mod common;

use common::Rng;
use ternary_engine::ternary::{
    code_to_weight, mag_word, matvec, tile_word, try_matvec, try_project, ReservedCode,
    TRITS_PER_WORD,
};

const SEED: u64 = 0xC0DE_0011_5EED_0003;
const CASES: usize = 10_000;

fn reserved_word(rng: &mut Rng) -> u32 {
    let mut word = rng.next_u32();
    let trit = rng.next_u32() % TRITS_PER_WORD;
    word |= 3u32 << (2 * trit);
    word
}

#[test]
fn reserved_code_words_are_refused_by_strict_decode() {
    let mut rng = Rng::new(SEED);
    let mut refused = 0usize;
    let mut wrapping_matched = 0usize;

    for case in 0..CASES {
        let word = reserved_word(&mut rng);
        let mut saw_reserved = false;
        for j in 0..TRITS_PER_WORD {
            if (word >> (2 * j)) & 3 == 3 {
                saw_reserved = true;
            }
        }
        assert!(saw_reserved, "case {case} must carry code 11");

        let xs: Vec<u32> = (0..TRITS_PER_WORD).map(|_| rng.next_u32()).collect();
        match try_matvec(&[word], &xs) {
            Err(ReservedCode::Reserved { word: w, trit }) => {
                assert_eq!(w, 0, "case {case}");
                assert_eq!((word >> (2 * trit)) & 3, 3, "case {case} trit {trit}");
                refused += 1;
            }
            Ok(bits) => panic!("case {case} accepted a reserved word: {bits:?}"),
        }
        match try_project(&[word], 0) {
            Err(ReservedCode::Reserved { .. }) => {}
            Ok(_) => panic!("case {case} strict project accepted a reserved word"),
        }

        // Wrapping contract: code 11 contributes weight 0, same as the
        // published matvec. mag_word still counts that code as nonzero.
        let wrapped = matvec(&[word], &xs);
        let mut expect: i64 = 0;
        for j in 0..TRITS_PER_WORD {
            let code = (word >> (2 * j)) & 3;
            let x = xs[j as usize] as i64;
            expect += match code {
                1 => x,
                2 => -x,
                _ => 0,
            };
        }
        assert_eq!(wrapped.to_bits(), expect as u64, "wrapping case {case}");
        wrapping_matched += 1;
    }

    println!("reserved-code refused: {refused}/{CASES}");
    println!("wrapping reserved-code words matched: {wrapping_matched}/{CASES}");
    assert_eq!(refused, CASES);
    assert_eq!(wrapping_matched, CASES);
}

#[test]
fn valid_tile_words_are_accepted_and_match_wrapping_matvec() {
    let mut accepted = 0usize;
    const VALID: usize = 64;
    for w in 0..VALID {
        let word = tile_word((w as u32) * TRITS_PER_WORD, 0xDE04);
        let xs: Vec<u32> = (0..TRITS_PER_WORD as usize)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9))
            .collect();
        let strict = try_matvec(&[word], &xs).expect("tile_word never emits code 11");
        let wrapped = matvec(&[word], &xs);
        assert_eq!(strict.to_bits(), wrapped.to_bits());
        accepted += 1;
    }
    println!("valid tile words accepted: {accepted}/{VALID}");
    assert_eq!(accepted, VALID);
}

#[test]
fn code_to_weight_and_mag_word_split_stays_published() {
    assert_eq!(code_to_weight(3), 0);
    assert_eq!(mag_word(0xFFFF_FFFF), 16);
    let word = 0b11u32;
    let xs = [0xFFFF_FFFFu32; 16];
    assert_eq!(matvec(&[word], &xs).to_bits(), 0);
    assert_eq!(
        try_matvec(&[word], &xs),
        Err(ReservedCode::Reserved { word: 0, trit: 0 })
    );
}

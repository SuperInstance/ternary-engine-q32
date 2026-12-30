//! Golden-vector files: recompute from the library and match the committed files,
//! plus hardcoded digests as independent ground truth.

use std::fs;
use std::path::PathBuf;

use ternary_engine::activation::relu_q8;
use ternary_engine::delta_slot::golden_slot;
use ternary_engine::hash::{fnv1a128, splitmix32};
use ternary_engine::lin::{gen_q8, Linear};
use ternary_engine::q32::Q32;
use ternary_engine::ternary::{matvec_alpha, tile_word, TRITS_PER_WORD};

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_pair(name: &str) -> (String, Vec<u8>) {
    let hex = fs::read_to_string(manifest().join("golden").join(format!("{name}.hex"))).unwrap();
    let bin = fs::read(manifest().join("golden").join(format!("{name}.bin"))).unwrap();
    (hex.trim().to_string(), bin)
}

fn hex_encode(b: &[u8]) -> String {
    let mut s = String::new();
    for &x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

fn hex_digest(b: &[u8]) -> String {
    hex_encode(&fnv1a128(b))
}

#[test]
fn de03_slot_file_matches_recompute() {
    let (hex, bin) = read_pair("delta_slot_48_ternary");
    let (slot, ..) = golden_slot();
    assert_eq!(hex, hex_encode(&slot));
    assert_eq!(bin, slot);
    assert_eq!(
        hex,
        "0b00000003de000000000000000000006fb6e9ac090000000de81ff61900000000000000000000000100000000000000"
    );
    assert_eq!(hex_digest(&bin), "da03cefe48c8a8ec22b27d60cccdee1a");
}

#[test]
fn matvec_file_matches_recompute_and_digest() {
    let (hex, bin) = read_pair("matvec_ternary");
    let nwords = 16usize;
    let n = nwords * TRITS_PER_WORD as usize;
    let alpha = Q32::from_frac(0x6000_0000);
    let xs: Vec<u32> = (0..n).map(|i| splitmix32(0xE000 + i as u32)).collect();
    let mut bytes = Vec::with_capacity(4 * 8);
    for row in 0..4u32 {
        let words: Vec<u32> = (0..nwords)
            .map(|w| tile_word((w as u32) * TRITS_PER_WORD, 0xDE04 + row))
            .collect();
        bytes.extend_from_slice(&matvec_alpha(&words, &xs, alpha).to_bits().to_le_bytes());
    }
    assert_eq!(hex, hex_encode(&bytes));
    assert_eq!(bin, bytes);
    assert_eq!(
        hex,
        "9376a42a030000000e90018b020000008e77fd9603000000df9138a300000000"
    );
    assert_eq!(hex_digest(&bin), "cdc291b3a86300f4e54f08a1ed866bcf");
}

#[test]
fn mlp_file_matches_recompute_and_digest() {
    let (hex, bin) = read_pair("mlp");
    let x: Vec<i32> = (0..4).map(|i| gen_q8(0xC000 + i as u32)).collect();
    let w1: Vec<i32> = (0..4 * 8).map(|k| gen_q8(0xA100 + k as u32)).collect();
    let b1: Vec<i32> = (0..8).map(|j| gen_q8(0xB100 + j as u32)).collect();
    let w2: Vec<i32> = (0..8 * 3).map(|k| gen_q8(0xA200 + k as u32)).collect();
    let b2: Vec<i32> = (0..3).map(|j| gen_q8(0xB200 + j as u32)).collect();
    let l1 = Linear::new(4, 8, &w1, &b1);
    let l2 = Linear::new(8, 3, &w2, &b2);
    let mut h = vec![0i32; 8];
    l1.forward(&x, &mut h);
    for v in h.iter_mut() {
        *v = relu_q8(*v);
    }
    let mut out = vec![0i32; 3];
    l2.forward(&h, &mut out);
    let mut bytes = Vec::with_capacity(12);
    for &v in &out {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(hex, hex_encode(&bytes));
    assert_eq!(bin, bytes);
    assert_eq!(hex, "f42bf9ff5af2c8ff8079d2ff");
    assert_eq!(hex_digest(&bin), "0fe1709594365340676a1f5dc76e6b45");
}

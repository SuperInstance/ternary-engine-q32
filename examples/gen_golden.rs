//! Golden-vector generator (std example). Writes the inference golden files under
//! `golden/` (relative to the crate root) and prints their FNV-1a128 receipts.
//!
//! The the projection study slot golden is produced by the library; the matvec/MLP goldens are the
//! canonical deterministic inputs defined here (the same seeds are used in tests).
//! Run from the crate root: `cargo run --release --example gen_golden`.

use std::fs;
use std::path::Path;

use ternary_engine::activation::{relu_q8, Q8};
use ternary_engine::delta_slot::golden_slot;
use ternary_engine::hash::{fnv1a128, splitmix32};
use ternary_engine::lin::{gen_q8, Linear};
use ternary_engine::q32::Q32;
use ternary_engine::ternary::{matvec_alpha, tile_word, TRITS_PER_WORD};

fn write_pair(dir: &Path, name: &str, bytes: &[u8]) {
    fs::create_dir_all(dir).unwrap();
    let mut hex = String::new();
    for &b in bytes {
        hex.push_str(&format!("{:02x}", b));
    }
    fs::write(dir.join(format!("{name}.hex")), format!("{hex}\n")).unwrap();
    fs::write(dir.join(format!("{name}.bin")), bytes).unwrap();
    let d = fnv1a128(bytes);
    let dh: String = d.iter().map(|b| format!("{b:02x}")).collect();
    println!("{name}: {hex}");
    println!("{name} fnv1a128 = {dh}");
}

fn main() {
    let dir = Path::new("golden");

    // ---- 1. the projection study DELTA_SLOT golden ----
    let (slot, dot, dot2, mag) = golden_slot();
    write_pair(dir, "delta_slot_48_ternary", &slot);
    println!(
        "dot(0)=0x{:016x} dot2(0)=0x{:016x} mag={mag}",
        dot.to_bits(),
        dot2.to_bits()
    );

    // ---- 2. ternary-weight matvec golden: 4 rows x 256 trits ----
    let nwords = 16usize; // 256 trits per row
    let n = nwords * TRITS_PER_WORD as usize; // 256 inputs
    let alpha = Q32::from_frac(0x6000_0000); // 0.375
    let xs: Vec<u32> = (0..n).map(|i| splitmix32(0xE000 + i as u32)).collect();
    let mut bytes = Vec::with_capacity(4 * 8);
    for row in 0..4u32 {
        let words: Vec<u32> = (0..nwords)
            .map(|w| tile_word((w as u32) * TRITS_PER_WORD, 0xDE04 + row))
            .collect();
        let out = matvec_alpha(&words, &xs, alpha);
        bytes.extend_from_slice(&out.to_bits().to_le_bytes());
        println!("matvec row {row}: out=0x{:016x}", out.to_bits());
    }
    write_pair(dir, "matvec_ternary", &bytes);

    // ---- 3. two-layer MLP golden: 4 -> 8 (ReLU) -> 3 ----
    let x: Vec<Q8> = (0..4).map(|i| gen_q8(0xC000 + i as u32)).collect();
    let w1: Vec<Q8> = (0..4 * 8).map(|k| gen_q8(0xA100 + k as u32)).collect();
    let b1: Vec<Q8> = (0..8).map(|j| gen_q8(0xB100 + j as u32)).collect();
    let w2: Vec<Q8> = (0..8 * 3).map(|k| gen_q8(0xA200 + k as u32)).collect();
    let b2: Vec<Q8> = (0..3).map(|j| gen_q8(0xB200 + j as u32)).collect();

    let l1 = Linear::new(4, 8, &w1, &b1);
    let l2 = Linear::new(8, 3, &w2, &b2);
    let mut h = vec![0i32; 8];
    l1.forward(&x, &mut h);
    for v in h.iter_mut() {
        *v = relu_q8(*v);
    }
    let mut out = vec![0i32; 3];
    l2.forward(&h, &mut out);
    println!("mlp hidden = {h:?}");
    println!("mlp out = {out:?}");
    let mut bytes2 = Vec::with_capacity(3 * 4);
    for &v in &out {
        bytes2.extend_from_slice(&v.to_le_bytes());
    }
    write_pair(dir, "mlp", &bytes2);
}

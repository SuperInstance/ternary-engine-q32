# ternary-engine — 0-dep no_std Q32.32 tiny inference core

A zero-dependency `#![no_std]` `#![forbid(unsafe_code)]` Rust crate that implements the
**bit-exact fixed-point tiny inference core** for a Cortex-M33-class MCU: Q32.32
arithmetic on 32-bit limbs (no i128/u128/__int128 anywhere), a ternary-weight matvec,
quantized linear/MLP layers with quantized activations, a small GRU cell interface, and
the FNV-1a128 receipt. It reproduces the canonical 48 B DELTA_SLOT golden
**byte-for-byte**.

`ternary-engine-q32` 0.2.0 is live on crates.io
([verified-by-fetch], checksum
`fbc5bcf4bdbf5a2fc52beae1a9d42c789215bb68d583ed9fb0f55dd5f13f8753`).
This tree was the 0.3.0 candidate. This lane does not publish it. 0.3.0 was subsequently published on crates.io (max 0.3.0 at this prose correction).

```text
cargo add ternary-engine-q32     # the library crate name is ternary_engine
cargo test --locked
cargo +1.70.0 test --locked
cargo +1.101.0 clippy --all-targets -- -D warnings
cargo fmt --check
```

---

## What this is (and is not)

**Is**: a deterministic, pure-integer inference/arithmetic kernel that provides a
bit-exact cross-architecture fixed-point contract (two Q32.32 projections packed into a
48 B DELTA_SLOT) for a 32-bit-limb Cortex-M33 consumer — and provides the same
limb-accurate arithmetic for a tiny ternary MLP / linear / GRU inference.

**Is not**: a trained model, a floating-point emulation, or a libm-exact nonlinearity.
The sigmoid/tanh are documented piecewise-linear *approximations* ([design]). The
DELTA_SLOT projection is a fixed-point fingerprint/checksum, **not** a neural forward pass
(no activation, no matmul against real inputs). Runtime on the physical UNO Q M33 silicon
is **unverified** (board offline; no qemu). See the honest-limit labels in RESULTS.md.

---

## Fixed-point spec

### Q32.32 — the accumulator / "main" format (q32::Q32)

A signed 64-bit two's-complement integer split into two 32-bit limbs {lo, hi};
value = bits / 2^32, range [-2^31, 2^31 - 2^-32].

| operation | semantics |
|---|---|
| add_frac(f) / sub_frac(f) | add/sub a non-negative 32-bit fractional addend f (value f/2^32) with explicit 32-bit carry/borrow — **wrapping**; the Cortex-M33-mirroring core |
| wrapping_add / wrapping_sub / wrapping_neg | limb-wise two's-complement — **wrapping** |
| a * b (impl Mul) / mul_frac(f) | full Q32.32 × Q32.32 → Q32.32 computed from 32-bit limbs + u64 intermediates (no 128-bit type); **round half away from zero** (ties away from zero); **wrapping** (top 32 product bits discarded) |
| scale_i32(n) | self * n / 2^32 for a signed 32-bit scale; round half away, wrapping |
| cmp / partial_cmp | signed two's-complement comparison |

mul is validated against an independent i128 oracle over edge cases + 200 k random
pairs in the test suite; add_frac/sub_frac against a u64 oracle over 100 k cases.

### Q8.24 — weights / activations (activation::Q8 = i32)

Signed 32-bit, 24 fraction bits; value = bits / 2^24, range [-128, 128).

### Q16.48 — the exact linear-layer accumulator (i64)

weight(Q8.24) × input(Q8.24) is an exact i32 × i32 → i64 product in Q16.48; the layer
**accumulates exactly** (no intermediate rounding). Overflow bound: with
|weight|, |input| ≤ 4 and fan-in F, |sum| ≤ F · 2^52; the shipped golden uses
|value| ≤ 0.5 and F ≤ 8, so overflow is impossible there [proved by construction].

### Requantization rule — the only place rounding + saturation occur

requant_q16_to_q8(x) = clamp_i32( round_half_away_from_zero(x / 2^24) ).

- **Tie-breaking**: a discarded fraction of exactly 0.5 rounds **away from zero**
  (+0.5 → +1, -0.5 → -1).
- **Saturation**: results outside the Q8.24 range clamp to i32::MIN / i32::MAX
  (value -128 / 127.9999…).
- Everywhere else, Q32.32 arithmetic **wraps**; saturation is confined
  to this activation boundary.

### Ternary packing (2 bits per trit)

2 bits per trit, 16 trits per u32 word, little-endian trit order (trit j in bits
[2j+1 : 2j]). Codes: 00 = 0, 01 = +1, 10 = -1, 11 = reserved. `tile_word` never
emits code 11. Externally supplied words can still carry it.

The published functions disagree on that code, and both behaviours stay:

| reader | code 11 |
|---|---|
| `code_to_weight` | weight **0** |
| wrapping `matvec` / `project` | contributes **0**, the same weight |
| `mag_word` | counts the lane as **nonzero** |
| `try_matvec` / `try_project` | **refuses** the word |

`mag_word` is a nonzero-code count, not a count of nonzero trit weights.
On a word of sixteen reserved codes, `code_to_weight` reads every lane as
0 and `mag_word` returns 16. The wrapping path keeps that split so the
0.2.0 goldens stay byte-identical. The strict path refuses the word
instead of picking one of the two readings.

On the 0.3.0 candidate the seeded sweep printed
`reserved-code refused: 10000/10000` [measured]. The wrapping path on
those same words printed `wrapping reserved-code words matched: 10000/10000`.

```rust
use ternary_engine::ternary::{matvec, try_matvec, ReservedCode};

let words = [0b11u32];
let xs = [1u32; 16];
assert_eq!(matvec(&words, &xs).to_bits(), 0);
assert_eq!(
    try_matvec(&words, &xs),
    Err(ReservedCode::Reserved { word: 0, trit: 0 })
);
```

---

## API

| module | items |
|---|---|
| q32 | Q32 (limbs, add_frac/sub_frac, wrapping add/sub/neg, Mul, mul_frac, scale_i32, compare) |
| hash | splitmix32, Fnv1a128 (limb-based), fnv1a128(bytes) |
| ternary | tile_word, trit_code, code_to_weight, mag_word, project, matvec, matvec_alpha, try_project, try_matvec, try_matvec_alpha |
| delta_slot | DeltaSlot (48 B layout, to/from_le_bytes), golden_slot() |
| activation | requant_q16_to_q8, relu_q8, sigmoid_q8 (piecewise-linear), tanh_q8, Q8_ONE |
| lin | gen_q8, Linear (forward, forward_relu) |
| gru | GruCell (step(x, h_in, h_out), Jacobi semantics) |

Typical use (all buffers caller-provided; no alloc):

```rust
use ternary_engine::q32::Q32;
use ternary_engine::ternary::{matvec_alpha, tile_word, TRITS_PER_WORD};

let words: [u32; 16] = core::array::from_fn(|w| tile_word((w as u32) * TRITS_PER_WORD, 0xDE04));
let xs: [u32; 256] = core::array::from_fn(|i| i as u32); // Q0.32 inputs
let out: Q32 = matvec_alpha(&words, &xs, Q32::from_frac(0x6000_0000)); // alpha = 0.375
```

---

## DELTA_SLOT golden match (bit-exact)

golden_slot() regenerates the canonical tile (N = 1024 trits, seed/cell 0xDE03,
clock 0, replica 1, tie 0) and its two Q32.32 projections, and packs the 48 B DELTA_SLOT:

```text
hex:     0b00000003de000000000000000000006fb6e9ac090000000de81ff61900000000000000000000000100000000000000
dot(0)  = 0x00000009ace9b66f
dot2(0) = 0x00000019f61fe80d
mag     = 557
fnv1a128(slot) = da03cefe48c8a8ec22b27d60cccdee1a
```

Byte-identical to the committed golden files; asserted in tests/golden.rs and
tests/golden_files.rs. The FNV-1a128 uses the standard offset basis
0x6c62272e07bb014262b821756295c58d and prime 2^88 + 0x13b, computed on 32-bit limbs;
it is cross-checked against the standard FNV-1a128 vector for the empty input and for
the single byte 0x61.

## Golden vectors (inference ops)

Generated by `cargo run --release --example gen_golden` → golden/:

| file | contents | fnv1a128 |
|---|---|---|
| delta_slot_48_ternary.{hex,bin} | 48 B DELTA_SLOT (above) | da03cefe48c8a8ec22b27d60cccdee1a |
| matvec_ternary.{hex,bin} | 32 B: 4-row × 256-trit ternary matvec, Q0.32 inputs, alpha 0.375 → 4× Q32.32 | cdc291b3a86300f4e54f08a1ed866bcf |
| mlp.{hex,bin} | 12 B: 4→8 ReLU →3 Q8.24 MLP outputs | 0fe1709594365340676a1f5dc76e6b45 |

---

## Compile-only MCU check (honest)

No upload/flash/adb/usbipd. Two compile-only measurements:

1. **Rust crate for Cortex-M33** (thumbv8m.main-none-eabihf, release, opt=s):
   scripts/footprint.sh → **4,111 B flash** (.text 3,532 + .rodata 363 + .ARM.exidx 216),
   **0 B static RAM**. Full crate incl. GRU + sigmoid constants.
2. **arduino-cli sketch** mirroring the same kernel in C++
   (sketches/ternary_engine_bench/, scripts/mcu_compile.sh),
   arduino:zephyr:unoq:link_mode=static:
   **29,796 B flash / 8,024 B RAM** total; delta over the hello baseline
   (28,644 / 8,024) = **+1,152 B flash / +0 B RAM**.
   Both within the +≤4 KiB flash / +≤2 KiB RAM budget.

Linking the Rust *staticlib* into the Zephyr toolchain is impractical without a
bare-metal panic_handler (which conflicts with `#![forbid(unsafe_code)]` and the std test
harness), so the rlib footprint + the C++ mirror sketch are the documented compile-only
substitute (RESULTS.md §6).

---

## Files

src/{lib,q32,hash,ternary,delta_slot,activation,lin,gru}.rs ·
tests/{golden,golden_files,q32,ternary,lin,gru}.rs (+common/) ·
examples/gen_golden.rs · golden/*.{hex,bin} ·
sketches/unoq_hello_baseline/ · sketches/ternary_engine_bench/ ·
scripts/{validate,gen_golden,footprint,mcu_compile}.sh · scripts/derive_sigmoid.py ·
RESULTS.md.

## Limits / unverified

- **[design]** sigmoid/tanh are piecewise-linear approximations (max abs error ~1.2%
  of full scale, measured vs an f64 oracle; symmetric to a few Q8.24 ulps).
- **[design]** GruCell is an interface, not a trained/verified model.
- **[design]** Cortex-M33 runtime bit-identity: the crate compiles for
  thumbv8m.main-none-eabihf and its arithmetic is oracle-proven on x86-64, but it has
  not executed on the physical STM32U585 (board offline, no qemu). The M33 runtime
  leg stays hardware-gated.
- **[measured]** FNV-1a128 is non-cryptographic (transport checksum, not a MAC).
- **[design]** the DELTA_SLOT projection ≠ neural forward pass (no activation/real-input
  matmul).

## 0.2.0: the wire contract

Descriptors cross targets as bytes, never as memory. `wire::AlgebraSpec`
is 56 bytes: little-endian, fixed-width fields, reserved bits zero,
identical on 32- and 64-bit targets (compile-verified for
`thumbv8m.main-none-eabihf`; runtime-on-silicon is exercised separately).
The pull kernel answers with a typed verdict - accept, refine, or REFUSE
outside the certified band - and the fingerprint digest is pinned against
an independent implementation plus negative controls, so an
equivalent-looking rewrite that drops a carry cannot pass.

## License

MIT OR Apache-2.0 — see [`LICENSE-MIT`](LICENSE-MIT) and [`LICENSE-APACHE`](LICENSE-APACHE).

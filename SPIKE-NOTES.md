# SPIKE-NOTES — `ternary-engine-q32` 0.2.0 first additive spike

**Lane:** te-020-spike (Worker, delegated) · **Date:** 2026-12-30 AKST · **Status:** SPIKE — additive, `publish = false`, not published. The dated spike record stays. The crate was subsequently published on crates.io (max 0.3.0 at this prose correction).
**Binding input:** `.research-cache/algebraic-ai/te-workspace/REVIEW.md` (extend-by-version, never fork; leaf law zero deps, `no_std`, `forbid(unsafe_code)`, MSRV 1.70).
**Base:** published crate tarball `ternary-engine-q32-0.1.0`, sha256 `81ace589bce57af06686f1f50e36e07b267a3c55d19a3f306b0190f1025944ac` (matches REVIEW.md registry checksum), fetched to `.research-cache/staging/te-020-spike/te.crate` and extracted here.
**Scope:** REVIEW.md §4 version ladder items + kills K3 (K1/K3-later MMA skipped — needs nvcc lanes, separate later lane).
**Evidence labels** (per `docs/VERIFY.md`): `[proved]` exhaustive/definitional · `[measured]` run here with a pointer · `[design]` proposed, not measured · `[unverified]` not checkable here.

---

## 1. What shipped additively

**Modified (2 files, additions-only):**
- `Cargo.toml` — `version = "0.2.0"`, `publish = false`. Nothing else. `[measured: diff vs tarball = 2 lines]`
- `src/lib.rs` — pure additions: `#[cfg(test)] extern crate std;` (test-only std for in-crate unit tests; shipped build stays `no_std`), `pub mod pull/ring/wire`, root re-exports of the new surface, and the new `PullError` enum (`DepthOverflow{depth}`, `Q32Overflow{depth}`, `LiftOverflow`, `BadSpec`) + `Display`. No 0.1.0 line removed or changed. `[measured: diff shows only '>' lines]`

**New (3 files, 1,874 lines incl. tests):**
- `src/wire.rs` — the K3 fixed-width descriptor module: `AlgebraSpec` (`dim_n: u32`, `deg_d: u32`, `c0: i32`, `coeffs: [i32; 8]` — P0.2's `usize` fields converted per REVIEW.md §1 A2), `WireError`, manual little-endian codecs (`write_u32_le`/`read_u32_le`, `write_i32_le`/`read_i32_le`, `write_i64_le`/`read_i64_le`, `write_u64_le`/`read_u64_le`, checked lengths), `AlgebraSpec::{new, to_le_bytes, from_le_bytes, write_to, read_from}` with magic `"TEAS"` + version + reserved-zero envelope, 56 B wire. Wire contract pinned in the module doc: **LE endianness, fixed field order, reserved bits zero, no platform-width fields, no alignment/padding dependence** (explicit LE writes, never a memory copy).
- `src/ring.rs` — `Limb` trait (i32/i64), `RingCoord<L>` with checked companion/inverse-companion steps; every reference `wrapping_*` is a typed stop carrying the generation depth (AUDIT-M4 silent wrap becomes observable). P0.2 port with `u32` bounds.
- `src/pull.rs` — `PullSpec` (`phys_d: u32` — fixed-width), `Verdict` with the REFUSE band (`BoundaryUncertain{gap_sq, norm_sq, radius_sq, inside}`, exact Q32 squared gap, no sqrt), `pull_query_candidate`, `pull_candidate_limb`, `pull_from_lattice`, `pull_query` + `PullReport`, enumeration helpers (`delta_word`, `neighbor_count`, `pack_delta`, `MAX_ENUM_N`), and private checked Q32 mirrors (add/sub/neg/mul/scale/round) of the published wrapping ops — bit patterns and rounding identical wherever both are defined, `None` at the range bound.

**Untouched:** every other 0.1.0 file is byte-identical to the tarball (q32.rs, ternary.rs, delta_slot.rs, hash.rs, lin.rs, gru.rs, activation.rs, all 6 tests/ files, examples/, golden/, scripts/, README, RESULTS). `[measured: diff -rq + cmp vs fresh tarball extract]`

**Scope interpretation (stated plainly):** "u32/i64 fields ONLY" is implemented as *fixed-width integer family* (`u32`/`i32`/`i64`/`u64`); the forbidden class is platform-width (`usize`/`isize`). `c0`/`coeffs` stay `i32` as in P0.2 (REVIEW.md §1 A2 flags only `dim_n`/`deg_d`). No wire field anywhere in the spike is `usize` `[proved: field lists + size pins below]`.

**Disclosed port deviation:** P0.2's `round_to_i32` used `floor(bits - 2^31)` for negatives, which rounds negative non-tie values one step low (e.g. -2.4 -> -3), diverging from its own documented "ties away from zero" intent. The port corrects this to true round-half-away-from-zero (both signs); positive behavior is unchanged, and all ported P0.2 golden tests (positive lifts) pass identically. Pinned by `pull::tests::round_to_i32_ties_away_from_zero_both_signs`. `[measured]`

---

## 2. K3 verdict: **PASS** (compile+encode gate, per REVIEW.md §5 scope)

**Kill tested:** "any wire struct whose encoding depends on usize / endianness / alignment". The spike adds exactly one new wire struct (`AlgebraSpec`); absence of all three dependencies:

1. **No `usize` dependence — `[proved]` + `[measured]`:** all fields fixed-width; `size_of::<AlgebraSpec>()` pinned to 44 B (no padding, no platform word) by `wire::tests::negative_control_usize_divergence_is_detectable`; a usize-typed field would be 52 B on a 64-bit host and would encode `dim_n` as 8 bytes instead of the pinned 4 — the golden test fails, i.e. the suite *catches* the divergence (negative control, same test). On 32-bit hosts the widths coincide; there the pinned golden + compile gate carry detection (stated in the test doc).
2. **No endianness dependence — `[proved]`:** encoding is an explicit sequence of `to_le_bytes` writes over `&mut [u8]` with checked lengths (the crate's own `delta_slot` model); decoding reads fixed LE offsets. No target-native integer serialization anywhere. Little-endian byte order pinned by `wire::tests::primitive_codecs_roundtrip_values` (0x01020304 -> bytes 4,3,2,1).
3. **No alignment/padding dependence — `[proved]`:** never a memory copy of the struct; `write_to`/`read_from` operate on byte slices only.

**Evidence runs (all in this workspace):**
- Golden descriptor (Z[phi], N=2, D=2, c=[1,1]) encodes to the pinned 56 B byte string (`wire::tests::golden_phi_descriptor_hex_is_pinned`): `54454153 01000000 02000000 02000000 01000000 01000000 01000000 00000000×6 00000000` `[measured]`.
- Round-trip determinism: encode→decode→encode byte-identical for the golden + 256 splitmix32-seeded descriptors (`wire::tests::seeded_roundtrip_determinism`); same logical descriptor built two ways encodes identically (`encoding_depends_only_on_field_values`) `[measured]`.
- Cross-target sanity: `cargo build --target thumbv8m.main-none-eabihf` (32-bit ARM, the K3 compile-only leg) **compiles clean** `[measured]`. Encoding is pure fixed-width arithmetic, so the byte string is width-invariant by construction (1–3 above).
- Reserved/zero enforcement both ways: decoder rejects non-zero reserved word and non-zero coefficient slots beyond `deg_d`; encoder refuses invalid structs (`reserved_and_beyond_deg_must_be_zero`, `invalid_descriptors_are_typed`) `[measured]`.
- Short-buffer safety: typed `WireError::BufferTooShort`, never a panic (`short_buffers_are_typed_errors_not_panics`) `[measured]`.
- The published 48 B `DeltaSlot` + FNV golden byte-identity remains covered by the untouched 0.1.0 golden tests (8 golden/golden_files tests pass; digest `da03cefe48c8a8ec22b27d60cccdee1a`) — the 48 B wire was never resized (SUBSTRATE-M4 law) `[measured]`.

**Remaining K3 legs `[unverified]`:** runtime execution on 32-bit silicon/qemu (no qemu here; REVIEW.md §6 keeps M33 runtime `[unverified]`; this kill is explicitly a compile+encode gate). Cross-target *runtime* byte comparison of the golden on a 32-bit device remains for the publish gate.

---

## 3. Test counts: before / after

- **Before (pristine 0.1.0):** 31 tests, all pass — matches AUDIT-M4's "31 tests" `[measured: cargo test on fresh tarball extract]`.
- **After (spike):** 56 tests, all pass = 31 preserved 0.1.0 integration tests (byte-identical files, unchanged results) + 25 new in-crate unit tests (wire 11, ring 6, pull 8) `[measured]`.
- Golden byte-identity: the 0.1.0 golden tests pass byte-identical (untouched files; `golden/delta_slot_48_ternary.{hex,bin}` and `matvec`/`mlp` goldens unchanged) `[measured]`.

## 4. Gates (all run in this workspace)

| Gate | Result |
|---|---|
| `cargo test` (stable 1.99.1) | PASS — 56/56 `[measured]` |
| `cargo test --release` | PASS — 56/56 `[measured]` |
| `cargo +1.70.0 test` (lock moved aside, restored) | PASS — 56/56 `[measured]` |
| Cargo.lock integrity | byte-identical restore after the MSRV run; only diff vs tarball original is the intended `version` line (0.1.0→0.2.0) `[measured: diff]` |
| `cargo clippy --all-targets -- -D warnings` | PASS — clean `[measured]` |
| `cargo fmt --check` | PASS `[measured]` |
| `#![forbid(unsafe_code)]` | intact at `src/lib.rs:36`; zero `unsafe` in `src/` (doc-comment mentions only) `[measured: grep]` |
| Zero deps | no `[dependencies]`/`[dev-dependencies]` sections in Cargo.toml `[measured: grep]` |
| `cargo build --target thumbv8m.main-none-eabihf` | PASS — 32-bit compile leg (K3) `[measured]` |

## 5. What remains for the 0.2.0 publish gate

1. **K1 MMA byte-identity lane** — separate later lane, needs nvcc; NOT attempted here (task scope excludes CUDA/MMA). Adversarial non-aligned K (133,143/133,144/133,145) + ≥10^6 seeds per REVIEW.md §5 K1. `[design]`
2. **K2 FNV negative-control lane** — carry-315 detection suite (two-64-bit-halves rewrite must be caught). FNV itself is untouched 0.1.0 code and its golden still reproduces, but the *kill suite* is not in this spike. `[design]`
3. **PullSpec wire codec** — `PullSpec` ships as a compute-side descriptor (`phys_d` already `u32`); if it ever crosses an ABI it needs its own fixed-width wire form + pinned golden (its geometry is ~2.6 KB — REVIEW.md §1 A2: no 128 B spec can hold it). `[design]`
4. **README `cargo add` name fix** (`ternary-engine` → `ternary-engine-q32`, REVIEW.md §4.1) — metadata-only, not in this spike's scope. `[design]`
5. **`mag_word` doc fix + optional `parity_word`** (REVIEW.md §4.1, AUDIT-M4 F3 fix-lane) — not in this spike's scope. `[design]`
6. **Optional P0.1 SWAR u64 dual-bitplane matvec** behind an `alloc` feature (REVIEW.md §4.1) — not in this spike's scope. `[design]`
7. **32-bit runtime leg** — execute the golden/encode suite on Cortex-M33 silicon or qemu (currently compile-only; `[unverified]`).
8. **Decision point:** ratify the disclosed `round_to_i32` correction (§1) or revert to the literal P0.2 behavior; the correction is what the P0.2 doc-comment promised, and every ported golden passes under it.
9. Publish mechanics: flip `publish = true`, regenerate goldens if any wire addition lands, run the full K1/K2/K3 suite in CI (stable + MSRV 1.70, fmt, clippy `-D warnings`). `[design]`

## 6. Honest limits

- The 25 new unit tests are house tests (fixed seeds, deterministic); they do **not** re-measure P0.2's 170,277-decided-agreement regime result — that measurement belongs to the P0.2 harness and is cited as provenance, not re-run here. `[measured: provenance from RESULTS-P02.md]`
- f64 appears only in test descriptor construction (library has no float), matching the published crate's test-oracle precedent and P0.2's documented practice.
- i128 appears only in test oracles (review-licensed: "dev/test oracles legitimately use i128"); the library path is 32/64-bit limbs only. `[proved: grep]`

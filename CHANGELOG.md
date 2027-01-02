# Changelog

## 0.3.1 — 2027-01-01

Prose hygiene patch. No code change. Present-tense unpublished claims
are corrected to publication truth: `ternary-engine-q32` 0.3.0 is live on crates.io.
Historical build-session measurements and dated HTTP 404 records stay.
`src/` and `tests/` are unchanged.

## 0.3.0

Additive strict decode. The wrapping `matvec`, `matvec_alpha`, and
`project` paths are unchanged.

### Added
- `try_matvec`, `try_matvec_alpha`, and `try_project` refuse reserved
  code `11` on externally supplied words, with a typed
  `ReservedCode::Reserved { word, trit }`.
- README states the published split: `code_to_weight(3) == 0`, and
  `mag_word` counts code `11` as nonzero.

### Unchanged
- Goldens, wrapping arithmetic, and the 0.2.0 suite.
- Cortex-M33 runtime on the physical board stays `[design]`.

This lane does not publish 0.3.0. 0.3.0 was subsequently published on crates.io.

## 0.2.0 - 2026-12-30


Strictly additive: every 0.1.0 public item, golden and behavior is
unchanged; all 0.1.0 test files are byte-identical and still pass.

### Added
- `wire`: fixed-width little-endian descriptor codecs. `AlgebraSpec`
  (u32/i64 fields only - no `usize` anywhere near the wire) encodes to a
  pinned 56-byte envelope (magic, version, reserved bits zero); the byte
  form is target-independent and proven so by test, including a clean
  compile for `thumbv8m.main-none-eabihf` (32-bit).
- `ring`: `Limb` / `RingCoord` ring coordinates with typed depth-overflow
  stops.
- `pull`: inverse-pull query kernel with a REFUSE band - candidates
  outside the certified radius are refused with a typed verdict, never
  silently approximated. Ported from measured P0.2 regime-table results
  (170,277 decisions, 0 silent mismatches).
- `tests/fnv_negative_control.rs`: the FNV-1a128 limb algorithm is proven
  equivalent to the independent u128 definition (empty, `a`, `foobar`,
  all 256 single bytes, 64 seeded sweeps), and mutations are proven
  visible: prime +1, dropped shift-add, or dropped carry term all change
  the digest. This pins the exact carry structure that an
  equivalent-looking rewrite once silently corrupted.

### Changed
- Internal rounding of negative fractional coordinates to true
  half-away-from-zero, matching the documented rule; pinned by test
  (e.g. -2.4 -> -2). Positive inputs unaffected.
- `mag_word` documentation states plainly that it is a nonzero-lane count,
  sign-blind, and not a magnitude comparison.

### Not included
GPU/MMA backends remain out of the leaf crate by design: composition
 crates consume this one by version.

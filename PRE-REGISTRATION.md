# PRE-REGISTRATION — ternary-engine-q32 0.3.0 reserved-code strict decode

Frozen before the first `cargo test` of this 0.3.0 candidate, and before
RESULTS.md was updated for this pass. Kill text below is not retuned
after measuring.

Base: published crates.io tarball `ternary-engine-q32` 0.2.0, sha256
`fbc5bcf4bdbf5a2fc52beae1a9d42c789215bb68d583ed9fb0f55dd5f13f8753`.

Scope: additive strict decode that refuses reserved code 11 on externally
supplied words. The wrapping `matvec`, `matvec_alpha`, and `project`
paths stay byte-identical. `code_to_weight(3) == 0` and `mag_word`
counting code 11 as nonzero stay the published split.

Two-number law: every rate printed from this battery carries its
denominator.

## Seed

Reserved-code sweep seed `0xC0DE00115EED0003`, generator xorshift64
(same generator as `tests/common/mod.rs`). 10,000 words. Each word is
drawn from the generator and then forced to contain at least one code
11, at a trit index chosen from the same generator. Inputs are 16
`u32` values from the same generator.

## Kills

A kill holds only when the observed comparison matches the expected
row. A mismatch is not repaired by relaxing semantics, changing a
golden, or dropping a case.

| ID | Procedure | Expected |
| --- | --- | --- |
| K1 | Re-run the published 0.2.0 suite on the candidate: 35 integration tests and 25 library unit tests. | 35/35 integration and 25/25 unit pass. Existing test bodies stay the published assertions. |
| K2 | Strict decode over the 10,000 seeded reserved-code words. Each word contains code 11. `try_matvec` must refuse. | Every reserved word is refused. Print `reserved-code refused: N/N`. |
| K3 | Wrapping path byte-identical goldens: `delta_slot_48_ternary`, `matvec_ternary`, `mlp`. Existing `matvec` on a reserved-code word still treats code 11 as weight 0. | Golden bytes and digests unchanged. Wrapping `matvec` bits unchanged on the reserved-code words. |

ANY failure of K1, K2, or K3 stops the release.

A valid `tile_word` input must be accepted by `try_matvec` and must
return the same bits as wrapping `matvec`. That check is part of K2's
companion, not a substitute for the refusal denominator.

## MSRV lock procedure

The crate lockfile shipped in the 0.2.0 tarball is version 3. There is
no parent workspace lock. If `cargo +1.70.0 test --locked` cannot read
the lockfile, move `Cargo.lock` aside, run the MSRV tests, then restore
the lockfile byte-identical and record both sha256 values. The lockfile
is not edited to make the MSRV leg pass.

## Non-claims

Cortex-M33 runtime on the physical board stays `[design]`. The board is
offline. This pass does not re-measure flash footprint or the C++ mirror
sketch. This lane does not publish 0.3.0.

Kills registered: 3.

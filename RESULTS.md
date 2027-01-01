# ternary-engine — RESULTS

All numbers below were measured on the host with this crate's own test
suite. The validation logs referenced as `logs/…` are kept in the source
repository and are not part of the published crate. Nothing was uploaded,
flashed, or executed on hardware.
**Labels:** `[proved]` definitional/exhaustive test · `[measured]` logged on this
host · `[design]` proposal not measured on hardware · `[inferred]` reasoned from
evidence · `[unverified]` not checked here.

---

## 0. TL;DR

1. **[measured] Canonical DELTA_SLOT golden reproduced byte-for-byte.** The two
   Q32.32 projections (`dot`/`dot2`) recomputed from the same ternary tile
   (N=1024, seed/cell 0xDE03, clock 0, replica 1, tie 0) produce the exact 48 B
   DELTA_SLOT
   `0b00000003de000000000000000000006fb6e9ac090000000de81ff61900000000000000000000000100000000000000`
   with `fnv1a128(slot) = da03cefe48c8a8ec22b27d60cccdee1a`.
2. **[measured] Fixed-point core is oracle-proven.** 32-bit-limb Q32.32
   `add_frac`/`sub_frac` == u64 oracle (100 k cases); limb-based `mul` (no
   128-bit type) == i128 oracle (200 k + edge cases); requantization == i128
   reference (200 k).
3. **[measured] 31 tests pass** in debug and release; `cargo fmt --check` clean;
   `cargo clippy --all-targets -- -D warnings` clean; no `i128`/`u128`/`__int128`
   in `src/`.
4. **[measured] Budget met.** Rust crate for Cortex-M33 (thumbv8m.main-none-eabihf) =
   **4,111 B flash / 0 B RAM**; C++ mirror sketch for `arduino:zephyr:unoq` static =
   **29,796 B flash / 8,024 B RAM** (+1,152 B flash / +0 B RAM over the hello baseline).
   Well under +≤4 KiB flash / +≤2 KiB RAM.
5. **[unverified] Cross-arch runtime.** Compiles for M33; runs only on x86-64 here
   (no qemu, board offline). The DELTA_SLOT projection ≠ NN forward pass
   (documented).

---

## 1. Environment [measured]

- Host: WSL2 Ubuntu 26.04.1 LTS x86_64; rustc/cargo 1.99.1.
- Installed targets: `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
  `thumbv6m-none-eabi`, `thumbv8m.main-none-eabihf` (Cortex-M33+FPU).
- arduino-cli 1.6.1, core `arduino:zephyr 1.1.0`, FQBN `arduino:zephyr:unoq`,
  toolchain `zephyr:arm-zephyr-eabi 1.0.1` (`arm-zephyr-eabi-size`/`-nm` on PATH).

## 2. Fixed-point / rounding spec (implemented + documented)

See README.md §Fixed-point spec. Summary:

- **Q32.32** (`q32::Q32`): signed 64-bit, two 32-bit limbs; `add_frac`/`sub_frac`
  use explicit 32-bit carry/borrow (**wrapping**) — the Cortex-M33-mirroring core.
- **Multiply**: full Q32.32×Q32.32 via 32-bit limbs + u64 intermediates (schoolbook
  `umul128`, no 128-bit type), **round half away from zero**, **wrapping** (top 32 bits
  discarded).
- **Q8.24** (`i32`) weights/activations; **Q16.48** (`i64`) exact linear accumulation.
- **Requantization** `Q16.48 → Q8.24`: round half away from zero (**tie → away from
  zero**), saturate to the Q8.24 range. Saturation is confined to this one boundary;
  all Q32.32 arithmetic wraps.
- **Ternary packing**: 2 bits/trit, 16 trits/u32, little-endian; 00=0, 01=+1, 10=-1,
  11=reserved (never emitted).

## 3. DELTA_SLOT golden match [measured]

`tests/golden.rs` + `tests/golden_files.rs` (5 + 3 tests):

| check | result |
|---|---|
| 48 B slot hex == canonical golden | **byte-identical** |
| `dot(0) = 0x00000009ace9b66f`, `dot2(0) = 0x00000019f61fe80d`, `mag = 557` | **exact** |
| field layout (cmd=11, id=0xDE03, clock=0, result=0, replica=1, tie=0) + round-trip | **exact** |
| `fnv1a128(slot) = da03cefe48c8a8ec22b27d60cccdee1a` | **exact** |
| FNV standard vectors (empty, 0x61, DELTA_SLOT_48) | **exact** |
| `project()` == independent u64 oracle (16 tile×step cases) | **exact** |

The projection is a cross-correlation of the ternary tile against a linear chirp
(`x(i,t) = (i+t)·C`), accumulated with the 32-bit-limb `add_frac`/`sub_frac`. It is a
**fixed-point projection/checksum**, not a neural forward pass.

## 4. Golden vectors [measured]

`examples/gen_golden.rs` → `golden/` (deterministic; seeds fixed in code):

| file | layout | fnv1a128 |
|---|---|---|
| `matvec_ternary.{hex,bin}` | 32 B = 4 rows × 256 trits ternary matvec (`seed 0xDE04+row`, Q0.32 inputs `splitmix32(0xE000+i)`, alpha 0.375) → 4 × Q32.32 LE | `cdc291b3a86300f4e54f08a1ed866bcf` |
| `mlp.{hex,bin}` | 12 B = 4→8 ReLU →3 Q8.24 MLP (`gen_q8` weights, seeds 0xA1xx/0xB1xx/0xA2xx/0xB2xx/0xC0xx) → 3 × i32 LE | `0fe1709594365340676a1f5dc76e6b45` |
| `delta_slot_48_ternary.{hex,bin}` | 48 B DELTA_SLOT (regenerated) | `da03cefe48c8a8ec22b27d60cccdee1a` |

Tests recompute each and match the committed files + the hardcoded hex/digest constants,
so a regression would be caught immediately. The matvec is additionally checked against an
independent i64 oracle; the MLP against an independent i128 reference + an f64 sanity
cross-check of the piecewise-linear sigmoid (max abs error measured).

## 5. Validation [measured]

| command | result |
|---|---|
| `cargo test` (debug) | **31 passed, 0 failed** (golden 5 · golden_files 3 · q32 6 · ternary 6 · lin 9 · gru 2) |
| `cargo test --release` | **31 passed, 0 failed** |
| `cargo clippy --all-targets -- -D warnings` | clean (exit 0) |
| `cargo fmt --check` | clean (exit 0) |
| `grep i128/u128` in `src/` | none (only doc-comment mentions of the constraint) |
| `cargo build --release --target thumbv8m.main-none-eabihf` | clean (exit 0) |

## 6. MCU compile-only [measured]

No upload/flash/adb/usbipd was attempted.

**Rust for Cortex-M33** (`scripts/footprint.sh`, `thumbv8m.main-none-eabihf`, release
opt-level=s, rlib → `ar x` → `arm-zephyr-eabi-size`):

| region | bytes |
|---|---:|
| .text (code) | 3,532 |
| .rodata (const; incl. sigmoid knots/slopes) | 363 |
| .ARM.exidx (unwind) | 216 |
| **flash (read-only total)** | **4,111** |
| .data + .bss | 0 |
| **static RAM** | **0** |

This is the *full crate* (incl. GRU 1,188 B, golden_slot, Debug/Ord impls). Runtime RAM is
caller-provided buffers (Q32 = 8 B stack; a 4→8→3 MLP needs ~8×4 B weights + 12 B I/O on
stack). Method limits: per-object section sizes, not a linked Zephyr binary (no linker GC).

**C++ mirror sketch** (`sketches/ternary_engine_bench/`, same kernel re-expressed in C++,
compiled with `arduino-cli compile -b arduino:zephyr:unoq:link_mode=static`):

| binary | flash | RAM |
|---|---:|---:|
| hello baseline | 28,644 B (3%) | 8,024 B (3%) |
| ternary_engine_bench | **29,796 B (3%)** | **8,024 B (3%)** |
| **delta (workload)** | **+1,152 B** | **+0 B** |
| vs unoq-lab static bench baseline (29,612 / 10,072) | +184 B | -2,048 B (no 512×u32 buffer needed) |

Both deltas are within the +≤4 KiB flash / +≤2 KiB RAM budget. The unoq-lab bench's
+2,048 B RAM delta was a 512×u32 scratch buffer; this kernel needs no static buffer.

**Staticlib link attempt (documented):** `cargo rustc --release --target
thumbv8m.main-none-eabihf --lib -- --crate-type staticlib` fails with
`#[panic_handler] function required, but not found` — a bare-metal panic handler conflicts
with `#![forbid(unsafe_code)]` and the std test harness, so linking the Rust `.a` into the
Zephyr toolchain is impractical without a separate shim. The rlib footprint + the C++
mirror sketch are the documented compile-only substitute.

## 7. Honest boundaries / unverified

- **[design]** The DELTA_SLOT projection is a fingerprint, not inference.
- **[design]** `sigmoid_q8`/`tanh_q8` are piecewise-linear approximations (knots at every
  integer in [-8,8]; max abs error measured vs f64 oracle < 2% of full scale, in practice
  ~1.1%; symmetric to a few Q8.24 ulps). Not libm-exact.
- **[design]** `GruCell` is a deterministic interface (Jacobi step), not a trained model.
- **[unverified]** No M33 runtime: arithmetic is oracle-proven on x86-64 and the crate
  compiles for Cortex-M33, but has never executed on the physical STM32U585 (board
  offline; no qemu). Cross-arch bit-identity is therefore [unverified].
- **[measured]** FNV-1a128 is a non-cryptographic transport checksum, not authentication.
- **[measured]** `mul` wraps on overflow (top 32 product bits dropped); documented, and
  the golden/layer sizes stay far from the wrap boundary.

## 8. Reproduction

```bash
cargo test                            # debug
cargo test --release                  # release
cargo clippy --all-targets -- -D warnings
cargo fmt --check
bash scripts/validate.sh              # fmt, clippy, test debug+release, no-i128 grep
bash scripts/gen_golden.sh            # regenerate golden/ (cargo run --release --example gen_golden)
bash scripts/footprint.sh             # Cortex-M33 rlib section sizes
bash scripts/mcu_compile.sh           # arduino-cli unoq static compile (hello + bench)
```

---

## 9. 0.3.0 reserved-code strict decode (2027-01-01)

Base: published tarball `ternary-engine-q32` 0.2.0, sha256
`fbc5bcf4bdbf5a2fc52beae1a9d42c789215bb68d583ed9fb0f55dd5f13f8753`.
The crate was not in the git tree. The published source was copied to
`breakthroughs/rnd/ternary-engine-q32/`. `Cargo.toml.orig` was excluded.

Pre-registration sha256
`953260e6364b99e63e8e667a9aa4ce27efb3d393314cd89ad24a75fc97fccf50`,
frozen before the first candidate test. Kill text was not retuned.

### 9.1 What was added

`try_matvec`, `try_matvec_alpha`, and `try_project` refuse reserved code
11 on externally supplied words. The wrapping `matvec`, `matvec_alpha`,
and `project` bodies are the published 0.2.0 bodies. Golden files are
byte-identical to the tarball.

The README now states the split: `code_to_weight(3) == 0`, wrapping
matvec treats code 11 as weight 0, and `mag_word` counts code 11 as
nonzero.

### 9.2 Gate outputs

Recorded in `logs/gate-0.3.0.log`. The README doctest fence around the
DELTA_SLOT hex was labeled `text` so rustdoc would not compile the hex
block. That label is the only README fence repair. The same gate was
re-fired after that repair. The freeze hash stayed
`953260e6364b99e63e8e667a9aa4ce27efb3d393314cd89ad24a75fc97fccf50`.

```text
cargo fmt --check                          -> clean
cargo +1.101.0 clippy --all-targets -- -D warnings -> clean
cargo test --locked                        -> published suite 35/35 integration
                                              and 25/25 unit; plus 3 reserved-code
                                              tests and 2 README doctests
cargo +1.70.0 test --locked                -> same counts
```

`cargo +1.70.0` read the version-3 lockfile with `--locked`. The lockfile
was not moved aside. Cargo 1.70 printed `warning: unused manifest key:
package.autolib`. That key was already in the published 0.2.0 manifest.
It was left in place. The repository ignores `**/Cargo.lock`.

### 9.3 Kill results

| ID | Printed | Verdict |
|---|---|---|
| K1 | published suite 35/35 integration and 25/25 unit | held |
| K2 | `reserved-code refused: 10000/10000` | held |
| K3 | golden files byte-identical; `wrapping reserved-code words matched: 10000/10000` | held |

Valid `tile_word` inputs printed `valid tile words accepted: 64/64`.

### 9.4 Blast radius

crates.io reverse dependencies of `ternary-engine-q32`: 2/2, both dev.
`bitplane-ternary` 0.1.1 pins `=0.2.0`. `delta-slot-cross-hw` 0.1.0
requires `^0.1.0`. Neither published requirement selects 0.3.0.

Scratch copies, estate trees untouched:

- bitplane scratch required `=0.3.0` and patched crates.io to the
  candidate. `cargo tree` resolved the live oracle to the path
  candidate and kept the 0.1.0 fixture from crates.io. Suite 20/20.
  The bitplane harness still prints the label `0.2.0: 100000/100000`;
  the resolved crate was 0.3.0. Fixture printed `0.1.0: 100000/100000`.
- delta-slot scratch required `=0.3.0` and patched crates.io to the
  candidate. CPU suite 15/15. The CUDA `gpu_harness` identity run was
  not repeated.

### 9.5 What stayed [design]

Cortex-M33 runtime on the physical board stays `[design]`. The board is
offline. Flash footprint and the C++ mirror sketch were not re-measured.
This lane does not publish 0.3.0. 0.3.0 was subsequently published on crates.io (max 0.3.0 at this prose correction).


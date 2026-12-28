# Agent & Contributor Guide (`AGENT_GUIDE.md`)

Concise architectural rules and verification commands for coding agents and contributors working on **BloodSpark**.

## Toolchain & Commands

- **Language:** Pure [Blood](https://github.com/anomalyco/blood) `0.0.23` (zero Python/C/FFI runtime dependencies; Python/Rust/C under `benchmarks/` are for oracles and benchmarks only).
- **Inner loop:** `blood test`
- **Full verification gate (must pass before any PR):**
  ```bash
  ./scripts/verify_release.sh
  ```
  This runs `blood pkg fetch`, `blood check`, `blood lint` (`0` findings required), `blood test --release`, `examples/regression.blood`, an external `.Git` consumer smoke test, and the repo hygiene check.
- **Release / benchmark build:** `BLOOD_CPU=native blood build --opt 3 --lto full`

## Core Engineering Invariants

1. **Unified N-D Strided `Tensor` (`src/core/layout.blood`, `src/core/tensor.blood`):**
   - Single `shape`/`strides`/`offset` representation for `f32` and `f64` (no separate `Matrix2D` type).
   - Views (`transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`) must stay zero-copy.
2. **Zero-GC Arena `StoragePool` & `@budget(max_heap_allocs: 0)`:**
   - All tensor storage lives in flat `f32`/`f64` slabs inside `StoragePool`, addressed by generational `StorageId` handles.
   - Hot-path ops, forward/backward passes, and optimizer steps must remain compiler-checked at `@budget(max_heap_allocs: 0)` on a warmed `StoragePool`/`Tape`/`GradStore` with `O(1)` `pool_reset`.
3. **Explicit `needs` / `fails` Effects:**
   - Pure tensor compute must take **zero** host capabilities (`std.sys.Fs`, `std.sys.Stdio`, `std.sys.Random`).
   - Randomness flows explicitly through `needs { std.sys.Random }` (deterministic via `provide { bloodspark.rng.SeededRandom(seed) }`); checkpoint I/O flows through `needs { std.sys.Fs }`.
   - Use typed failure structs (`fails { ... }`); never introduce silent catch-all arms (`lint[silent_catch]`).
4. **External `.Git` Consumer Safety (Hard Rule):**
   - Downstream users fetch BloodSpark via `.Git` (`caps: [.Fs, .Random]`). Blood does **not** fetch `test_deps` (`verify`) for external dependencies and rejects `std.dbg` inside non-test files (`dbg_in_external`).
   - **Never** place `test` blocks using `verify` or `std.dbg` inside `lib.blood` or non-`*_tests.blood` files under `src/`. Place all unit/property tests in sibling `*_tests.blood` files or `tests/`.
5. **Verification Requirements:**
   - Compile-time checks: ownership, `@budget(max_heap_allocs: 0)`, explicit `needs`/`fails`, typed error guards.
   - Numerical parity: PyTorch/NumPy reference checks (`<= 1e-5` `f32`, `<= 1e-12` `f64`) and bit-exact seeded replay.
   - Property & gradient checks: `pkg/verify` property tests and `f64` central finite-difference gradient checks (`src/autograd/gradcheck.blood`).
   - End-to-end integration: train -> save `BSPK` -> reload into a fresh pool -> bit-exact resume.
6. **Strict IEEE-754 Benchmarking:**
   - Every new or optimized compute/memory op should be benchmarked `1T` via `benchmarks/run.py` with strict IEEE-754 flags (no `-ffast-math`) and verified output checksum parity.

## Directory Map

- `lib.blood` — flat public API surface (`bloodspark.*`)
- `src/{core,ops,autograd,nn,io}/` — pure-Blood library modules + sibling `*_tests.blood`
- `tests/` — cross-module golden-oracle, stress, and seam tests
- `examples/` — runnable pure-Blood examples (`regression.blood`, `mnist.blood`)
- `benchmarks/` — Blood, C, Rust, Rust `candle`, NumPy, and PyTorch harnesses
- `scripts/verify_release.sh` — deterministic CI & release gate

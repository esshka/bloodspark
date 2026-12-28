# Contributing to BloodSpark

## Prerequisites

- [Blood `0.0.23`](https://blood-lang.org) (`blood -V`) and Clang 16+
- Optional (for comparison benchmarks only): Python 3 (`numpy`, `torch`) and Rust (`cargo`)

## Repository Structure

- `lib.blood` — root public API (`bloodspark.*`)
- `src/{core,ops,autograd,nn,io}/` — pure-Blood library modules and sibling `*_tests.blood` unit tests
- `tests/` — cross-module PyTorch/NumPy parity, `pkg/verify` property stress, and end-to-end integration tests
- `examples/` — runnable workspace programs (`regression.blood`, `mnist.blood`)
- `benchmarks/` — reproducible benchmarks (`blood/`, `c/`, `rust/`, `python/`, `candle/`, `mnist/`, `neural_shaders/`)
- `scripts/verify_release.sh` — deterministic verification gate run in CI

## Architectural Invariants

1. **Zero-allocation hot paths:** Forward ops, backward passes, and optimizer steps must remain `@budget(max_heap_allocs: 0)` on a warmed `StoragePool`, `Tape`, and `GradStore`.
2. **External `.Git` consumer safety:** Blood skips `test_deps` (`verify`) for external `.Git` packages and forbids `std.dbg` in non-test library files (`dbg_in_external`). Never place `test` blocks using `verify` or `std.dbg` inside `lib.blood` or non-`*_tests.blood` files under `src/`; put all tests in sibling `*_tests.blood` files or `tests/`.
3. **Explicit capabilities & typed failures:** Pure tensor math and autograd must not require `std.sys.Fs`, `std.sys.Stdio`, or `std.sys.Random`. Propagate typed failure structs (`fails { ... }`) without silent catch-all arms (`lint[silent_catch]`).
4. **Numerical parity:** New ops and kernel optimizations must match PyTorch/NumPy reference values (`<= 1e-5` for `f32`, `<= 1e-12` for `f64`) and pass `f64` central finite-difference gradient checks (`src/autograd/gradcheck.blood`).

## Verification Gate

Run the full check before opening a pull request:

```sh
./scripts/verify_release.sh
```

This runs `blood pkg fetch`, `blood check`, `blood lint` (`0` findings required), `blood test --release`, the regression example, an isolated external `.Git` consumer build, and the repository hygiene check.

## Running Benchmarks

When adding or modifying a compute or memory kernel, run the relevant single-threaded (`1T`) benchmark suite and include before/after timings and `max_abs_diff` in your pull request:

```sh
benchmarks/.venv/bin/python benchmarks/run.py ops mlp_step
```

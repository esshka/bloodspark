# Contributing to BloodSpark

Thank you for contributing to BloodSpark! This guide covers our architecture invariants, verification gate, and conventions (for coding agents, see also [`AGENT_GUIDE.md`](./AGENT_GUIDE.md)).

## Prerequisites

- **Blood `0.0.23`** (`blood -V`) + Clang 16+
- Optional (only for running Python/Rust comparison benchmarks): Python 3 + `benchmarks/.venv` (`numpy`, `torch`) and Rust (`cargo`)

## Repository Layout

- `lib.blood` — flat `bloodspark.*` root public API
- `src/{core,ops,autograd,nn,io}/` — pure-Blood library implementation (zero runtime dependencies, zero `std.dbg` calls)
- `src/**/*_tests.blood` & `tests/` — test batches (automatically skipped for external `.Git` consumers)
- `examples/` — runnable workspace programs (`blood run bloodspark_examples.<name>.main --release`)
- `benchmarks/` — reproducible 4-way/5-way benchmarks (`Blood`, `C`, `Rust`, `Rust candle`, `NumPy`, `PyTorch`)
- `scripts/verify_release.sh` — single deterministic verification gate run in CI

## Core Invariants (Non-Negotiable)

1. **Zero-alloc hot paths:** Training steps, forward/backward ops, and optimizer steps must stay `@budget(max_heap_allocs: 0)` on a warmed `StoragePool`/`Tape`/`GradStore`.
2. **External `.Git` consumer safety:** Never put `test` blocks using `verify` (`test_deps`) or `std.dbg` inside `lib.blood` or non-`*_tests.blood` files under `src/`. Put tests in sibling `*_tests.blood` files or `tests/`.
3. **Explicit effects & typed failures:** Pure compute functions must not take `std.sys.Fs` or `std.sys.Stdio`. Propagate typed failure structs cleanly (`fails { ... }`); never add silent catch-all arms (`lint[silent_catch]`).
4. **Strict IEEE-754 parity:** Every new op or kernel optimization must match PyTorch/NumPy golden oracles (`≤ 1e-5` `f32`, `≤ 1e-12` `f64`) and pass `f64` central finite-difference grad-checks (`src/autograd/gradcheck.blood`).

## Verification Gate (Run Before Every PR)

```bash
./scripts/verify_release.sh
```

This runs:
1. `blood check && blood lint` (`0` lint findings required)
2. `blood test --release` (full `T1–T4` regression suite)
3. Runnable example check (`bloodspark_examples.regression.main`)
4. External `.Git` consumer smoke test (`blood pkg lock && blood check && blood test --release`)
5. Public repo hygiene check

## Benchmarking New Ops or Optimizations

If your PR adds or optimizes a compute/memory op, run the matching benchmark suite and include before/after `1T` numbers + parity diff in your PR description:

```bash
benchmarks/.venv/bin/python benchmarks/run.py --gate G1.2
benchmarks/.venv/bin/python benchmarks/run.py --gate G2.3
```

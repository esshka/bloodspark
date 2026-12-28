# 0002: Pure Blood, Zero-FFI Runtime with Explicit Capabilities

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Many tensor libraries delegate core math to C/C++ or Python bindings. While convenient for prototyping, FFI boundaries obscure memory lifetimes, weaken static capability tracking, complicate downstream package consumption, and hide numerical discrepancies behind opaque libraries.

BloodSpark is consumed directly as a Blood package (`caps: [.Fs, .Random]`), where the compiler enforces capability boundaries and rejects `std.dbg` inside non-test library files.

## Decision

Keep the entire BloodSpark runtime 100% pure Blood with zero FFI and minimal, explicit capabilities:

- **Zero runtime FFI:** `lib.blood` and everything under `src/` are pure Blood using `std.simd` (AVX2 `f32x8` / `f64x4`) kernels—zero Python, C, or foreign library dependencies at runtime.
- **Pure math & autograd:** Tensor operations, views, reductions, `matmul`, and reverse-mode autograd declare **no** host capabilities (`std.sys.Fs`, `std.sys.Stdio`, `std.sys.Random`).
- **Scoped capabilities:** Only APIs that inherently perform I/O or OS randomness declare effects—for example, `randn_f32`/`rand_f32` declare `needs { std.sys.Random }`, and checkpoint file I/O lives in `src/io/`.
- **Offline parity tooling:** Python (`PyTorch`/`NumPy`) is strictly confined to `scripts/parity/` and `benchmarks/` for numerical parity verification and performance comparisons, never imported or required by the library.

## Consequences

- **Easier:** Single-toolchain builds (`blood check && blood test`), deterministic capability auditing, safe consumption as an external `.Git` dependency, and transparent end-to-end debugging across kernels and autograd.
- **Harder:** Compute kernels, PRNG, and binary checkpoint serialization (`BSPK` v1 with SHA-256) must be implemented and optimized directly in Blood rather than wrapping BLAS or NumPy.
- **Constraint:** Never add C/Python/FFI runtime dependencies to `lib.blood` or `src/`, and never leak host capabilities into pure math or autograd functions.

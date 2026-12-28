# BloodSpark

[![CI](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml/badge.svg)](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml)
[![Blood 0.0.23](https://img.shields.io/badge/Blood-0.0.23-9e1b32)](https://github.com/anomalyco/blood)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

**A pure-[Blood](https://github.com/anomalyco/blood) machine learning and tensor computing framework.**

BloodSpark implements N-D strided tensors, reverse-mode autograd, neural network layers, optimizers, and SHA-256 checkpoints directly in Blood — with zero garbage collection, compiler-enforced `0`-heap-alloc training steps, and zero Python, C, or BLAS runtime dependencies.

## How It Works

```text
StoragePool (flat f32/f64 arena) ──► Tensor (N-D strided views, zero-copy)
       ▲                                       │
       │ O(1) pool_reset                       ▼
       │ (0 heap allocs/step)        Wengert Tape & GradStore (reverse-mode)
       │                                       │
       └────────── AdamW / SGD ◄─── AVX2 SIMD Kernels & Fused Losses
```

- **Zero-allocation training loops:** All temporaries live in a flat `StoragePool` arena reclaimed in $O(1)$ per step and statically verified with `@budget(max_heap_allocs: 0)`.
- **Pure-Blood AVX2 SIMD (`std.simd`):** `6×16` FMA GEMM with L1 `B`-panel packing and zero-copy `NN`/`NT`/`TN`/`TT` dispatch, 8-wide `f32x8` `exp`/`silu`/`softmax`, and fused 1-pass `cross_entropy_indices` & `mse_loss`.
- **Capability-checked effects:** Pure tensor compute requires zero host permissions. Deterministic RNG flows through `needs { std.sys.Random }` (`SeededRandom`); atomic SHA-256 `BSPK` checkpoints flow through `needs { std.sys.Fs }`.
- **4-layer verification (`120/120` release tests):** Compile/`@budget` checks, PyTorch/NumPy golden oracles (`≤ 1e-5` `f32`, `≤ 1e-12` `f64`), `pkg/verify` `f64` finite-difference grad-checks, and checkpoint save/reload/resume seams.

## Benchmarks

5-epoch real MNIST (`60,000` train / `10,000` test, `784 → 128 → 10` ReLU + CrossEntropy + AdamW, `bs=64`, strict IEEE-754, `BLOOD_CPU=native --opt 3 --lto full`, `x86_64` Linux):

| Engine | Threads | Total (5 ep) | ms/epoch | vs. BloodSpark | Test Acc |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **[BloodSpark](./examples/mnist.blood)** (`0` heap allocs/step) | `1T` | **5.21 s** | **1,041.0 ms** | 1.00x | 97.26% |
| [NumPy](./benchmarks/mnist/bench_pytorch_numpy.py) (manual bwd + OpenBLAS) | `1T` | 5.40 s | 1,080.2 ms | 1.04x slower | 97.46% |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (MKL `1T`) | `1T` | 6.89 s | 1,378.5 ms | 1.32x slower | 97.70% |
| [Rust `candle`](./benchmarks/candle/src/bin/mnist.rs) (`candle-core` + `gemm`) | `1T` | 8.70 s | 1,741.0 ms | 1.67x slower | 97.36% |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (default `16T`) | `16T` | 34.61 s | 6,922.3 ms | 6.65x slower | 97.70% |

Full 19-op micro-benchmarks (`Blood`, `C`, `Rust`, `Rust candle`, `NumPy`, `PyTorch`) live in **[BENCHMARKS.md](./BENCHMARKS.md)**; real-world neural-shader MLP retraining results live in **[benchmarks/mirage/README.md](./benchmarks/mirage/README.md)**.

## Get Started

Requires **Blood `0.0.23`** and Clang 16+.

```bash
blood pkg add github:gl00mt1t4n/bloodspark@v0.1.0 --caps Fs,Random
```

> `--caps Fs,Random` grants the two optional host capabilities used by BloodSpark's public API: `.Random` for weight initialization (`randn`, `linear_init`) and `.Fs` for `BSPK` checkpoints. Pure tensor math and autograd require zero capabilities.

### Minimal Example

```blood
// Pre-allocate arena, tape, and grad store once
let pool = bloodspark.pool_with_capacity(256, 65536, 1024)
let tape = bloodspark.tape_with_capacity(64)
let grads = bloodspark.grad_store_with_capacity(64)

// Deterministic init + AdamW
let layer = provide { bloodspark.rng.SeededRandom(42) } {
    bloodspark.linear_init_f32(mut pool, 3, 1)?
}
let opt = bloodspark.adamw_new(bloodspark.adamw_default(0.05))
bloodspark.adamw_add_linear(mut pool, mut opt, layer)?

// Zero-alloc training step (wrap in @budget(max_heap_allocs: 0))
let mark = bloodspark.pool_mark(pool)
bloodspark.tape_reset(mut tape)
let lv = bloodspark.linear_bind(mut tape, layer)
let xv = bloodspark.tape_const(mut tape, x)
let yv = bloodspark.tape_const(mut tape, y)
let pred = bloodspark.linear_forward(mut pool, mut tape, lv, xv)?
let loss = bloodspark.mse_loss(mut pool, mut tape, pred, yv)?
bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
let _ = bloodspark.adamw_step_tape(mut pool, mut opt, tape, grads)?
bloodspark.pool_reset(mut pool, mark)
```

### Run Locally

```bash
./scripts/verify_release.sh                             # full 5-check gate (120 tests + .Git consumer test)
blood run bloodspark_examples.regression.main --release # linear + nonlinear sine MLP + seeded replay
./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.mnist.main --release
```

## Project Layout

- **[`lib.blood`](./lib.blood)** — Flat public API surface (`bloodspark.*`)
- **[`src/`](./src/README.md)** — Core tensor engine (`core/`), AVX2 kernels (`ops/`), autograd (`autograd/`), layers & optimizers (`nn/`), `BSPK` checkpoints (`io/`)
- **[`examples/`](./examples/README.md)** — Runnable pure-Blood regression and MNIST proofs
- **[`tests/`](./tests/)** — Golden-oracle parity, `pkg/verify` property stress, and end-to-end seams
- **[`benchmarks/`](./benchmarks/README.md)** — Reproducible Blood, C, Rust, `candle`, NumPy, and PyTorch suites
- **[`ROADMAP.md`](./ROADMAP.md)** — Honest `v0.1.0` limits, current PyTorch/`candle` perf gaps, and `v0.2`–`v0.4` plan
- **[`AGENT_GUIDE.md`](./AGENT_GUIDE.md)** & **[`CONTRIBUTING.md`](./CONTRIBUTING.md)** — Architecture invariants and PR guidelines

## Status & License

`v0.1.0` is an early single-threaded CPU foundation (`f32`/`f64`). It does **not** yet include `Conv2d`, `LayerNorm`/Attention, `f16`/`bf16`, multi-threading, or GPU execution — see **[ROADMAP.md](./ROADMAP.md)** for the full gap breakdown and plan.

Licensed under [MIT](./LICENSE).

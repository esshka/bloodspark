# BloodSpark

[![CI](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml/badge.svg)](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml)
[![Blood 0.0.23](https://img.shields.io/badge/Blood-0.0.23-9e1b32)](https://github.com/anomalyco/blood)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

A pure-[Blood](https://github.com/anomalyco/blood) machine learning and tensor computing framework.

BloodSpark implements N-D strided tensors, arena-managed reverse-mode autograd, neural network layers, fused losses, optimizers, and SHA-256 verified binary checkpoints directly in Blood — with zero garbage collection, zero Python/C/FFI runtime dependencies, and compiler-enforced zero-allocation training steps.

---

## Overview & Design

Rather than wrapping a C++ runtime, BloodSpark is designed around Blood's language and memory primitives:

- **Arena Memory (`StoragePool`) + `@budget(max_heap_allocs: 0)`:** All `f32`/`f64` tensor storage lives in contiguous flat slabs inside a pre-sized `StoragePool`, referenced by generational `StorageId` handles (which catch use-after-reset at runtime). Calling `pool_mark` before a training step and `pool_reset` afterward reclaims every forward/backward temporary in $O(1)$. Training loops are statically checked by Blood's `@budget(max_heap_allocs: 0)` attribute to perform **zero heap allocations per step**.
- **Unified N-D Strided `Tensor`:** A single `Layout(shape, strides, offset)` representation supports zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, and `squeeze` across arbitrary ranks (`f32` and `f64`).
- **Reverse-Mode Wengert `Tape`:** Records forward ops into a reusable `Tape` with $O(\text{leaves})$ parameter deduplication (supporting weight tying and recurrent reuse without duplicating gradient slots) and accumulates gradients into a pre-allocated `GradStore`.
- **Capability-Checked `needs` / `fails` Effects:** Pure tensor compute requires no host capabilities. Random initialization (`needs { std.sys.Random }`) supports scoped deterministic replay via `provide { bloodspark.rng.SeededRandom(seed) }`. Checkpoints (`needs { std.sys.Fs }`) write atomic SHA-256 verified `BSPK` v1 binaries.
- **Pure-Blood AVX2 SIMD (`std.simd`):** Includes a `6×16` AVX2 FMA GEMM micro-kernel with L1-resident `B`-panel packing and automatic zero-copy 2D `NN`/`NT`/`TN`/`TT` dispatch, 8-wide `f32x8` polynomial `exp`/`sigmoid`/`silu`/`softmax`, fused 1-pass `cross_entropy_indices` and `mse_loss`, and `4×` unrolled elementwise/ReLU kernels.
- **4-Layer Verification (`120/120` release tests):** Compile/ownership/budget checks, deterministic PyTorch/NumPy golden oracles (`≤ 1e-5` `f32`, `≤ 1e-12` `f64`), `pkg/verify` `f64` central finite-difference grad-checks + algebraic property fuzzing, and end-to-end checkpoint save/reload/resume seams.

---

## Installation

Requires **Blood `0.0.23`** and Clang 16+. Install directly from GitHub via `blood pkg`:

```bash
blood pkg add github:gl00mt1t4n/bloodspark@v0.1.0 --caps Fs,Random
```

Or add to `package.blood`:

```blood
Package {
    name: "my_app"
    version: "0.1.0"
    deps: [
        Dep {
            name: "bloodspark"
            source: .Git { url: "https://github.com/gl00mt1t4n/bloodspark", tag: "v0.1.0" }
            caps: [.Fs, .Random]
        }
    ]
}
```

---

## Quickstart

Complete minimal example using the flat `bloodspark.*` API (zero-alloc linear regression step with deterministic initialization):

```blood
namespace demo

@budget(max_heap_allocs: 0)
fn train_step(
    mut pool: bloodspark.storage.StoragePool,
    mut tape: bloodspark.autograd.Tape,
    mut grads: bloodspark.autograd.GradStore,
    mut opt: bloodspark.optim.AdamW,
    layer: bloodspark.nn.Linear,
    x_t: bloodspark.tensor.Tensor,
    y_t: bloodspark.tensor.Tensor,
    mark: bloodspark.storage.StorageMark,
) -> f32 fails {
    bloodspark.storage.InvalidStorageId,
    bloodspark.storage.DtypeMismatch,
    bloodspark.layout.RankOverflow,
    bloodspark.layout.IndexOutOfBounds,
    bloodspark.layout.AxisOutOfBounds,
    bloodspark.layout.BroadcastIncompatible,
    bloodspark.layout.NonContiguousView,
    bloodspark.layout.CannotSqueezeNonUnitDim,
    bloodspark.ops.matmul.MatmulShapeMismatch,
    bloodspark.ops.reduce.EmptyReduction,
    bloodspark.autograd.NonScalarBackward,
    bloodspark.autograd.InvalidNodeId,
    bloodspark.optim.ParamGradMismatch,
} {
    bloodspark.tape_reset(mut tape)
    let x = bloodspark.tape_const(mut tape, x_t)
    let y = bloodspark.tape_const(mut tape, y_t)
    let lv = bloodspark.linear_bind(mut tape, layer)
    let pred = bloodspark.linear_forward(mut pool, mut tape, lv, x)?
    let loss = bloodspark.mse_loss(mut pool, mut tape, pred, y)?
    bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
    let loss_val = bloodspark.get_f32(pool, loss.tensor, [])?
    let _ = bloodspark.adamw_step_tape(mut pool, mut opt, tape, grads)?
    bloodspark.pool_reset(mut pool, mark)
    loss_val
}
```

Full runnable programs live in [`examples/regression.blood`](./examples/regression.blood) and [`examples/mnist.blood`](./examples/mnist.blood):

```bash
# Run full deterministic verification gate (check, lint, 120 release tests, consumer smoke test)
./scripts/verify_release.sh

# Linear + nonlinear sine MLP regression with bit-exact seeded replay
blood run bloodspark_examples.regression.main --release

# Pure-Blood MNIST (60,000 train / 10,000 test, SHA-256 BSPK save/reload, ASCII digits)
./examples/fetch_mnist.sh data/mnist
blood run bloodspark_examples.mnist.main --release
```

---

## Benchmarks (Summary)

All benchmarks use strict IEEE-754 flags (no `-ffast-math`), verified output checksum parity, and `BLOOD_CPU=native blood build --opt 3 --lto full` on `x86_64` Linux.

### End-to-End MNIST (`60,000` train / `10,000` test, `784 → 128 → 10` ReLU + CrossEntropy + AdamW, 5 epochs, `bs=64`)

| Engine | Threads | Total (5 ep) | ms/epoch | Relative to BloodSpark | Held-Out Test Acc |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **[BloodSpark](./examples/mnist.blood)** (`0` heap allocs/step) | `1T` | **5.21 s** | **1,041.0 ms** | 1.00x | 97.26% (9,726/10,000) |
| [NumPy](./benchmarks/mnist/bench_pytorch_numpy.py) (manual bwd + OpenBLAS) | `1T` | 5.40 s | 1,080.2 ms | 1.04x slower | 97.46% (9,746/10,000) |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (MKL `1T`) | `1T` | 6.89 s | 1,378.5 ms | 1.32x slower | 97.70% (9,770/10,000) |
| [Rust `candle`](./benchmarks/candle/src/bin/mnist.rs) (`candle-core` + `gemm`) | `1T` | 8.70 s | 1,741.0 ms | 1.67x slower | 97.36% (9,736/10,000) |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (default `16T`) | `16T` | 34.61 s | 6,922.3 ms | 6.65x slower | 97.70% (9,770/10,000) |

See **[BENCHMARKS.md](./BENCHMARKS.md)** for the full 19-op micro-benchmark scoreboard (`Blood`, `C`, `Rust`, `Rust candle`, `NumPy`, `PyTorch`) and **[benchmarks/mirage/README.md](./benchmarks/mirage/README.md)** for real-world neural-shader MLP retraining results.

---

## Repository Index

| Path | Description |
| :--- | :--- |
| [`lib.blood`](./lib.blood) | Flat public API surface (`bloodspark.*`) |
| [`src/`](./src/README.md) | Core N-D tensor engine, AVX2 ops, autograd, `nn`, `optim`, and `BSPK` I/O |
| [`examples/`](./examples/README.md) | Runnable pure-Blood regression and MNIST proofs |
| [`tests/`](./tests/) | Golden-oracle parity, `pkg/verify` property stress, and end-to-end seam suites |
| [`benchmarks/`](./benchmarks/README.md) | Reproducible Blood, C, Rust, Rust `candle`, NumPy, and PyTorch harnesses |
| [`BENCHMARKS.md`](./BENCHMARKS.md) | Verified `v0.1.0` benchmark scoreboard and parity receipts |
| [`ROADMAP.md`](./ROADMAP.md) | Honest `v0.1.0` scope, missing PyTorch features, current perf gaps, and `v0.2`–`v0.4` plan |
| [`AGENT_GUIDE.md`](./AGENT_GUIDE.md) | Architectural invariants and workflow rules for contributors and coding agents |
| [`CONTRIBUTING.md`](./CONTRIBUTING.md) | Development setup, verification gate, and PR guidelines |
| [`scripts/verify_release.sh`](./scripts/verify_release.sh) | Deterministic 5-check release and Blood-toolchain verification gate |

---

## Scope & Roadmap

`v0.1.0` is an early, single-threaded CPU foundation (`f32`/`f64`) covering core tensor ops, reverse-mode autograd, `Linear`, losses, `SGD`/`AdamW`, and checkpoints. It does **not** yet include `Conv2d`, `LayerNorm`/Attention, `f16`/`bf16`, multi-threading, or GPU execution.

For a complete breakdown of what BloodSpark cannot do yet, where PyTorch and `candle` currently outperform it (with exact numbers and root causes), and how we plan to close those gaps, see **[ROADMAP.md](./ROADMAP.md)**.

---

## License

[MIT](./LICENSE)

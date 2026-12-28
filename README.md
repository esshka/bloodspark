# BloodSpark

[![CI](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml/badge.svg)](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml)
[![Blood 0.0.23](https://img.shields.io/badge/Blood-0.0.23-9e1b32)](https://github.com/anomalyco/blood)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

A pure-[Blood](https://github.com/anomalyco/blood) machine learning and tensor computing framework.

Zero garbage collection. Compiler-enforced `0`-heap-alloc training steps. Zero Python, C, or BLAS runtime dependencies.

---

## Benchmarks

5-epoch real MNIST (`60,000` train / `10,000` test, `784 → 128 → 10` ReLU + CrossEntropy + AdamW, `bs=64`, strict IEEE-754, `BLOOD_CPU=native --opt 3 --lto full`, `x86_64` Linux):

| Engine | Threads | Total (5 ep) | ms/epoch | vs. BloodSpark | Held-Out Test Acc |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **[BloodSpark](./examples/mnist.blood)** (`0` heap allocs/step) | `1T` | **5.21 s** | **1,041.0 ms** | 1.00x | 97.26% (9,726/10,000) |
| [NumPy](./benchmarks/mnist/bench_pytorch_numpy.py) (manual bwd + OpenBLAS) | `1T` | 5.40 s | 1,080.2 ms | 1.04x slower | 97.46% (9,746/10,000) |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (MKL `1T`) | `1T` | 6.89 s | 1,378.5 ms | 1.32x slower | 97.70% (9,770/10,000) |
| [Rust `candle`](./benchmarks/candle/src/bin/mnist.rs) (`candle-core` + `gemm`) | `1T` | 8.70 s | 1,741.0 ms | 1.67x slower | 97.36% (9,736/10,000) |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (default `16T`) | `16T` | 34.61 s | 6,922.3 ms | 6.65x slower | 97.70% (9,770/10,000) |

Full 19-op micro-benchmarks (`Blood`, `C`, `Rust`, `Rust candle`, `NumPy`, `PyTorch`): **[BENCHMARKS.md](./BENCHMARKS.md)** · Real-world neural-shader MLPs: **[benchmarks/mirage/README.md](./benchmarks/mirage/README.md)**.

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
| [`ROADMAP.md`](./ROADMAP.md) | Honest `v0.1.0` limits, where PyTorch beats BloodSpark today, and `v0.2`–`v0.4` plan |
| [`AGENT_GUIDE.md`](./AGENT_GUIDE.md) | Architecture invariants and workflow rules for contributors and coding agents |
| [`CONTRIBUTING.md`](./CONTRIBUTING.md) | Development setup, verification gate, and PR guidelines |
| [`scripts/verify_release.sh`](./scripts/verify_release.sh) | Deterministic 5-check release and Blood-toolchain verification gate |

---

## Architecture at a Glance

| Pillar | How BloodSpark Works |
| :--- | :--- |
| **Arena Memory** | Flat `f32`/`f64` slabs in `StoragePool` with generational `StorageId` handles; `pool_mark` / `pool_reset` reclaims every step in $O(1)$ under `@budget(max_heap_allocs: 0)`. |
| **Unified N-D `Tensor`** | Single `Layout(shape, strides, offset)` for `f32`/`f64`; zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`. |
| **Arena Autograd** | Reusable Wengert `Tape` with $O(\text{leaves})$ weight-tying dedup + pre-allocated `GradStore` + `f64` finite-diff grad-checker. |
| **Explicit Effects** | Pure tensor compute needs zero host caps; `needs { std.sys.Random }` (`SeededRandom`) for bit-exact replay; `needs { std.sys.Fs }` for atomic SHA-256 `BSPK` checkpoints. |
| **Pure-Blood AVX2 SIMD** | `6×16` FMA GEMM with L1 `B`-pack and zero-copy `NN`/`NT`/`TN`/`TT` dispatch, 8-wide `f32x8` `exp`/`silu`/`softmax`, fused 1-pass `cross_entropy_indices` & `mse_loss`. |
| **Verification** | `120/120` release tests (`0` lint findings): ownership/`@budget`, PyTorch/NumPy golden oracles (`1e-5` `f32`, `1e-12` `f64`), `pkg/verify` grad-checks, and checkpoint resume seams. |

---

## Installation

Requires **Blood `0.0.23`** and Clang 16+:

```bash
blood pkg add github:gl00mt1t4n/bloodspark@v0.1.0 --caps Fs,Random
```

- `--caps Fs,Random` grants BloodSpark the two optional host capabilities its public API uses: **`.Random`** for weight initialization (`randn`, `linear_init`) and **`.Fs`** for saving/loading `BSPK` checkpoints. Pure tensor math and autograd require zero capabilities.

---

## Quickstart

```blood
// 1. Allocate a fixed arena, tape, and grad store once
let pool = bloodspark.pool_with_capacity(256, 65536, 1024)
let tape = bloodspark.tape_with_capacity(64)
let grads = bloodspark.grad_store_with_capacity(64)

// 2. Deterministic parameter initialization + multi-param AdamW
let layer = provide { bloodspark.rng.SeededRandom(42) } {
    bloodspark.linear_init_f32(mut pool, 3, 1)?
}
let opt = bloodspark.adamw_new(bloodspark.adamw_default(0.05))
bloodspark.adamw_add_linear(mut pool, mut opt, layer)?

// 3. Snapshot arena, then run zero-alloc forward -> loss -> backward -> step -> reset
let mark = bloodspark.pool_mark(pool)
bloodspark.tape_reset(mut tape)
let lv = bloodspark.linear_bind(mut tape, layer)
let xv = bloodspark.tape_const(mut tape, x)
let yv = bloodspark.tape_const(mut tape, y)
let pred = bloodspark.linear_forward(mut pool, mut tape, lv, xv)?
let loss = bloodspark.mse_loss(mut pool, mut tape, pred, yv)?
bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
let _ = bloodspark.adamw_step_tape(mut pool, mut opt, tape, grads)?
bloodspark.pool_reset(mut pool, mark) // O(1) reclaim, 0 heap allocs
```

Run the full working examples and verification gate:

```bash
# Deterministic 5-check release gate (check, lint, 120 release tests, regression, .Git consumer test)
./scripts/verify_release.sh

# Linear + nonlinear sine MLP regression with bit-exact seeded replay
blood run bloodspark_examples.regression.main --release

# Pure-Blood MNIST (60k train / 10k test -> 97.26% test acc, SHA-256 BSPK reload, ASCII digits)
./examples/fetch_mnist.sh data/mnist
blood run bloodspark_examples.mnist.main --release
```

---

## Scope & Roadmap

`v0.1.0` is an early, single-threaded CPU foundation (`f32`/`f64`) covering core tensor ops, reverse-mode autograd, `Linear`, losses, `SGD`/`AdamW`, and checkpoints. It does **not** yet include `Conv2d`, `LayerNorm`/Attention, `f16`/`bf16`, multi-threading, or GPU execution.

See **[ROADMAP.md](./ROADMAP.md)** for the full capability matrix, every op where PyTorch or `candle` currently beats BloodSpark (with exact numbers and root causes), and our `v0.2`–`v0.4` engineering plan.

---

## License

[MIT](./LICENSE)

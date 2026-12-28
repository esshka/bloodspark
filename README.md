# BloodSpark

[![CI](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml/badge.svg)](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml)
[![Blood 0.0.23](https://img.shields.io/badge/Blood-0.0.23-9e1b32)](https://github.com/anomalyco/blood)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

A tensor, autograd, and neural network library written in [Blood](https://github.com/anomalyco/blood).

No Python, C, or BLAS runtime dependencies. Tensors live in a pre-allocated arena (`StoragePool`) reclaimed in $O(1)$ per training step and checked by Blood's `@budget(max_heap_allocs: 0)`.

## How It Works

```text
StoragePool (f32/f64 arena) ──► Tensor (N-D strided views)
      ▲                                  │
      │ pool_reset (0 heap allocs)       ▼
      │                        Tape & GradStore (reverse-mode)
      │                                  │
      └────── AdamW / SGD ◄─── AVX2 Kernels & Losses
```

- **Arena memory:** Forward and backward temporaries allocate into a flat `StoragePool` and reset at the end of each step (`pool_mark` / `pool_reset`), with generational handles catching stale access.
- **Pure-Blood AVX2:** `6×16` FMA matmul with L1 packing and zero-copy transposed dispatch, 8-wide `exp` and `softmax`, and fused cross-entropy and MSE in `std.simd`.
- **Explicit effects:** Tensor math needs no host permissions. RNG flows through `needs { std.sys.Random }` (deterministic via `SeededRandom`), and atomic SHA-256 `BSPK` checkpoints flow through `needs { std.sys.Fs }`.
- **Tested:** 120 release tests checked against PyTorch and NumPy (`1e-5` `f32`, `1e-12` `f64`), `f64` finite-difference gradient checks (`pkg/verify`), and checkpoint save/reload round-trips.

## Benchmarks

5-epoch MNIST (`60,000` train / `10,000` test, `784 → 128 → 10` ReLU + CrossEntropy + AdamW, `bs=64`, strict IEEE-754, `BLOOD_CPU=native --opt 3 --lto full`, `x86_64` Linux):

| Engine | Threads | Total (5 ep) | ms/epoch | Relative | Test Acc |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **[BloodSpark](./examples/mnist.blood)** | `1T` | **5.21 s** | **1,041.0 ms** | 1.00x | 97.26% |
| [NumPy](./benchmarks/mnist/bench_pytorch_numpy.py) (manual bwd + OpenBLAS) | `1T` | 5.40 s | 1,080.2 ms | 1.04x | 97.46% |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (MKL `1T`) | `1T` | 6.89 s | 1,378.5 ms | 1.32x | 97.70% |
| [Rust `candle`](./benchmarks/candle/src/bin/mnist.rs) (`candle-core` + `gemm`) | `1T` | 8.70 s | 1,741.0 ms | 1.67x | 97.36% |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (default `16T`) | `16T` | 34.61 s | 6,922.3 ms | 6.65x | 97.70% |

Micro-benchmarks (`Blood`, `C`, `Rust`, `candle`, `NumPy`, `PyTorch`): **[BENCHMARKS.md](./BENCHMARKS.md)** · Neural-shader MLPs: **[benchmarks/mirage/README.md](./benchmarks/mirage/README.md)**.

## Install & Quickstart

Requires **Blood `0.0.23`** and Clang 16+:

```bash
blood pkg add github:gl00mt1t4n/bloodspark@v0.1.0 --caps Fs,Random
```

`--caps Fs,Random` grants `.Random` (for weight initialization) and `.Fs` (for `BSPK` checkpoints); pure tensor math needs no capabilities.

```blood
// Allocate arena, tape, and grad store once
let pool = bloodspark.pool_with_capacity(256, 65536, 1024)
let tape = bloodspark.tape_with_capacity(64)
let grads = bloodspark.grad_store_with_capacity(64)

// Deterministic init + AdamW
let layer = provide { bloodspark.rng.SeededRandom(42) } {
    bloodspark.linear_init_f32(mut pool, 3, 1)?
}
let opt = bloodspark.adamw_new(bloodspark.adamw_default(0.05))
bloodspark.adamw_add_linear(mut pool, mut opt, layer)?

// One training step (wrap in @budget(max_heap_allocs: 0))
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

### Run Examples & Tests

```bash
./scripts/verify_release.sh                             # check, lint, 120 release tests, .Git consumer test
blood run bloodspark_examples.regression.main --release # linear + sine MLP regression
./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.mnist.main --release
```

## Layout

- **[`lib.blood`](./lib.blood)** — flat public API (`bloodspark.*`)
- **[`src/`](./src/README.md)** — `core/` (layout, arena, tensor, RNG), `ops/` (AVX2 kernels), `autograd/`, `nn/`, `io/` (`BSPK`)
- **[`examples/`](./examples/README.md)** — runnable regression and MNIST examples
- **[`tests/`](./tests/)** — PyTorch/NumPy parity, `pkg/verify` property tests, and end-to-end tests
- **[`benchmarks/`](./benchmarks/README.md)** — Blood, C, Rust, `candle`, NumPy, and PyTorch benchmarks
- **[`ROADMAP.md`](./ROADMAP.md)** — what `v0.1.0` does not do yet, where PyTorch is faster today, and what comes next
- **[`AGENT_GUIDE.md`](./AGENT_GUIDE.md)** & **[`CONTRIBUTING.md`](./CONTRIBUTING.md)** — invariants and PR checklist

## Scope & License

`v0.1.0` is single-threaded CPU (`f32`/`f64`) only — no `Conv2d`, `LayerNorm`/Attention, `f16`/`bf16`, multi-threading, or GPU yet. See **[ROADMAP.md](./ROADMAP.md)** for the full breakdown.

[MIT](./LICENSE)

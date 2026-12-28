# BloodSpark

[![CI](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml/badge.svg)](https://github.com/gl00mt1t4n/bloodspark/actions/workflows/ci.yml)
[![Blood 0.0.23](https://img.shields.io/badge/Blood-0.0.23-9e1b32)](https://github.com/anomalyco/blood)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

A tensor, autograd, and neural network library written in [Blood](https://github.com/anomalyco/blood).

BloodSpark has no Python, C, or external BLAS runtime dependencies. Tensors allocate from a flat arena (`StoragePool`), temporary activations and gradients are reclaimed in `O(1)` at the end of each step, and training loops can enforce zero heap allocations with Blood's `@budget(max_heap_allocs: 0)`.

## Architecture

```text
StoragePool (f32/f64 arena) ──► Tensor (N-D strided views)
      ▲                                  │
      │ pool_reset (O(1), 0 heap allocs) ▼
      │                        Tape & GradStore (reverse-mode)
      │                                  │
      └────── AdamW / SGD ◄─── AVX2 Kernels & Losses
```

- **Arena memory:** Model weights and optimizer state sit below a `StorageMark`; forward and backward temporaries allocate above it and reset in `O(1)` per step (`pool_mark` / `pool_reset`), with generational handles rejecting stale access.
- **SIMD kernels:** `6x16` AVX2 FMA matrix multiplication with L1 packing and transposed dispatch, 8-wide `exp` and `softmax`, and fused cross-entropy and MSE kernels implemented via `std.simd`.
- **Explicit capabilities:** Pure tensor math and autograd need no host permissions. Randomness is tracked via `needs { std.sys.Random }` (or deterministically handled in user space with `SeededRandom`), and atomic SHA-256 `BSPK` checkpoints require `needs { std.sys.Fs }`.
- **Verification:** 120 release tests covering PyTorch/NumPy numerical parity (`1e-5` for `f32`, `1e-12` for `f64`), `f64` finite-difference gradient checks (`pkg/verify`), and checkpoint save/reload round-trips.

## Benchmarks

5-epoch MNIST (`60,000` train / `10,000` test, `784 -> 128 -> 10` ReLU MLP + CrossEntropy + AdamW, batch size `64`, strict IEEE-754, `BLOOD_CPU=native --opt 3 --lto full` on `x86_64` Linux):

| Metric | [BloodSpark (1T)](./examples/mnist.blood) | [NumPy (1T)](./benchmarks/mnist/bench_pytorch_numpy.py) | [PyTorch (1T)](./benchmarks/mnist/bench_pytorch_numpy.py) | [Rust candle (1T)](./benchmarks/candle/src/bin/mnist.rs) | [PyTorch (16T)](./benchmarks/mnist/bench_pytorch_numpy.py) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **5-epoch total** | **5.21 s** | 5.40 s | 6.89 s | 8.70 s | 34.61 s |
| **ms / epoch** | **1,041.0 ms** | 1,080.2 ms | 1,378.5 ms | 1,741.0 ms | 6,922.3 ms |
| **Relative time** | **1.00x** | 1.04x | 1.32x | 1.67x | 6.65x |
| **Test accuracy** | 97.26% | 97.46% | 97.70% | 97.36% | 97.70% |

`NumPy` uses a handwritten backward pass over OpenBLAS; `PyTorch` uses MKL (`1T` pinned vs. default `16T` thread pool, where thread synchronization overhead dominates at `bs=64`); `candle` uses `candle-core` + `gemm`.

Full operator micro-benchmarks (`Blood`, `C`, `Rust`, `candle`, `NumPy`, `PyTorch`): **[BENCHMARKS.md](./BENCHMARKS.md)** · Neural-shader MLP workloads: **[benchmarks/mirage/README.md](./benchmarks/mirage/README.md)**.

## Install

Requires **Blood `0.0.23`** and Clang 16+.

Add BloodSpark to an existing Blood package:

```bash
blood pkg add github:gl00mt1t4n/bloodspark@v0.1.0 --caps Fs,Random
```

**Why `--caps Fs,Random`?** Blood sandboxes external packages by default: a dependency cannot touch system randomness or files unless the consumer explicitly grants those capabilities. BloodSpark uses `.Random` only for random tensor/layer initialization and `.Fs` only for saving or loading `BSPK` checkpoint files. Pure tensor math, forward inference, and autograd use neither.

To clone and verify from source (runs `blood check`, `blood lint`, all 120 release tests, the regression example, and an isolated `.Git` consumer package build):

```bash
git clone https://github.com/gl00mt1t4n/bloodspark.git
cd bloodspark
./scripts/verify_release.sh
```

## Quickstart

Fit a linear model `y = 2x + 1` on four points while reclaiming all per-step activations and gradients in `O(1)`:

```blood
namespace my_app

test "fit y = 2x + 1 with O(1) per-step arena reset" {
    let pool = bloodspark.pool_with_capacity(64, 4096, 256)
    let tape = bloodspark.tape_with_capacity(32)
    let grads = bloodspark.grad_store_with_capacity(32)

    // Data and model parameters are allocated before `mark` so they persist across steps.
    let x = bloodspark.from_slice_f32(mut pool, [4, 1], [0.0, 1.0, 2.0, 3.0])?
    let y = bloodspark.from_slice_f32(mut pool, [4, 1], [1.0, 3.0, 5.0, 7.0])?
    let model = provide { bloodspark.rng.SeededRandom(42) } {
        bloodspark.linear_init_f32(mut pool, 1, 1)?
    }

    let opt = bloodspark.sgd_new(bloodspark.sgd_default(0.1))
    bloodspark.sgd_add_linear(mut pool, mut opt, model)?

    let mark = bloodspark.pool_mark(pool)
    let step: u64 = 0
    while step < 200 {
        bloodspark.tape_reset(mut tape)
        let lv = bloodspark.linear_bind(mut tape, model)
        let xv = bloodspark.tape_const(mut tape, x)
        let yv = bloodspark.tape_const(mut tape, y)

        let pred = bloodspark.linear_forward(mut pool, mut tape, lv, xv)?
        let loss = bloodspark.mse_loss(mut pool, mut tape, pred, yv)?
        bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
        let _ = bloodspark.sgd_step_tape(mut pool, mut opt, tape, grads)?

        bloodspark.pool_reset(mut pool, mark) // reclaim step temporaries in O(1)
        step += 1
    }

    let w = bloodspark.get_f32(pool, model.weight, [0, 0])? // ~2.0
    let b = bloodspark.get_f32(pool, model.bias, [0])?      // ~1.0
    assert w > 1.99 && w < 2.01
    assert b > 0.99 && b < 1.01
}
```

For `@budget(max_heap_allocs: 0)` step functions, multi-layer MLPs, AdamW, tape-free inference (`linear_eval`), and `BSPK` checkpointing, see **[`examples/regression.blood`](./examples/regression.blood)** and **[`examples/mnist.blood`](./examples/mnist.blood)**:

```bash
blood run bloodspark_examples.regression.main --release
./examples/fetch_mnist.sh data/mnist && blood run bloodspark_examples.mnist.main --release
```

## Repository Layout

- **[`lib.blood`](./lib.blood)** — flat root public API (`bloodspark.*`)
- **[`src/`](./src/README.md)** — `core/` (layout, arena, tensor, RNG), `ops/` (AVX2 kernels), `autograd/`, `nn/`, `io/` (`BSPK` checkpoints)
- **[`examples/`](./examples/README.md)** — self-contained regression (linear + SiLU sine MLP) and MNIST classifiers
- **[`tests/`](./tests/)** — PyTorch/NumPy golden parity, `pkg/verify` gradient checks, and end-to-end seam tests
- **[`benchmarks/`](./benchmarks/README.md)** — reproducible harnesses comparing Blood, C, Rust, `candle`, NumPy, and PyTorch
- **[`ROADMAP.md`](./ROADMAP.md)** — current boundaries, remaining kernel gaps vs. MKL/OpenBLAS, and planned work
- **[`AGENT_GUIDE.md`](./AGENT_GUIDE.md)** & **[`CONTRIBUTING.md`](./CONTRIBUTING.md)** — architectural invariants and contribution checklist

## Scope & License

`v0.1.0` targets single-threaded CPU (`f32`/`f64`) dense tensor and MLP workloads. It does not yet include `Conv2d`, `LayerNorm`/Attention, `f16`/`bf16`, multi-threaded execution, or GPU backends; see **[ROADMAP.md](./ROADMAP.md)** for details.

Licensed under [MIT](./LICENSE).

# Changelog

All notable changes to **BloodSpark** are documented in this file.
This project follows pre-`1.0` [Semantic Versioning](https://semver.org/) (`0.MINOR.PATCH`).

## [Unreleased]

## [0.1.0] - 2026-12-28

First public release of **BloodSpark** (tested on **Blood `0.0.23`**).

### Added
- **Core N-D Tensor Engine (`src/core/`):**
  - Unified strided `Tensor` (`shape`, `strides`, `offset`, `f32`/`f64`) with zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, and `squeeze`.
  - Generational flat-slab arena `StoragePool` with `O(1)` `pool_mark`/`pool_reset` and stale-handle detection.
  - Stateful `bloodspark.rng.SeededRandom(seed)` (`std.sys.Random` effect layer) for bit-exact deterministic replay.
- **Pure-Blood AVX2 SIMD Ops (`src/ops/`):**
  - `6×16` AVX2 FMA GEMM with 8 KB L1-resident `B`-panel packing and automatic zero-copy 2D `NN`/`NT`/`TN`/`TT` dispatch, plus full 1D/batched N-D `matmul`.
  - 8-wide `f32x8` polynomial `exp`/`sigmoid`/`silu`/`softmax`/`log_softmax`, `4×` unrolled elementwise/bias/ReLU kernels, and reductions (`sum`, `mean`, `max`, `argmax_axis`).
- **Arena Reverse-Mode Autograd (`src/autograd/`):**
  - Zero-alloc `Tape` and `GradStore` with `O(leaves)` weight-tying leaf deduplication and full VJPs across elemwise, unary, reductions, activations, softmax, batched/1D matmul, and view ops (`transpose`, `permute`, `slice`, `reshape`, `unsqueeze`, `squeeze`).
  - Reusable `f64` central finite-difference grad-checker integrated with `pkg/verify`.
- **Neural Layers, Losses, Optimizers & Checkpoints (`src/nn/`, `src/io/`):**
  - Validated `Linear` (biased, bias-free, and tape-free `linear_eval`).
  - Fused 1-pass `cross_entropy_indices` (arbitrary rank `>= 1`), 1-pass SIMD `mse_loss`, plus `l1_loss`, `huber_loss`, and `smooth_l1_loss`.
  - Multi-parameter `Sgd` (with momentum) and decoupled `AdamW` with zero-alloc `*_step_tape` updates.
  - Atomic SHA-256 verified `BSPK` v1 binary checkpoints (`needs { std.sys.Fs }`) supporting full train → save → reload → bit-exact resume.
- **Flat Root API (`lib.blood`):** Single `bloodspark.*` namespace covering storage, tensors, autograd, layers, losses, optimizers, and checkpoints.
- **Runnable Pure-Blood Examples & Benchmarks (`examples/`, `benchmarks/`):**
  - [examples/regression.blood](./examples/regression.blood): linear + nonlinear sine MLP + bit-exact seeded replay.
  - [examples/mnist.blood](./examples/mnist.blood): pure-Blood IDX parser + 5-epoch `784 → 128 → 10` MNIST training (**`97.26%`** held-out accuracy in **`5.21 s`**, `#1` vs. NumPy, PyTorch CPU, and Rust `candle`).
  - [scripts/verify_release.sh](./scripts/verify_release.sh): deterministic 5-check release & toolchain verification gate (`120/120` release tests, `0` lint findings, `.Git` consumer smoke test).

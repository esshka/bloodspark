# BloodSpark

**Pure-[Blood](https://github.com/anomalyco/blood) Machine Learning & Tensor Computing — zero GC, compiler-enforced `0`-heap-alloc training steps, explicit `needs`/`fails` effects, and hand-tuned AVX2 SIMD.**

> Tested on **Blood `0.0.23`** · Zero runtime dependencies (no Python, no C/FFI, no MKL/OpenBLAS).

---

## Proof It Works: Real MNIST (`60,000` train / `10,000` test)

5 epochs of `784 → 128 → 10` ReLU MLP + fused cross-entropy + decoupled `AdamW` (`bs=64`, `lr=1e-3`, `wd=1e-4`), compiled at `BLOOD_CPU=native --opt 3 --lto full` vs. NumPy (OpenBLAS), PyTorch CPU (MKL), and Hugging Face's Rust `candle` (`lto="fat"`, `target-cpu=native`):

| Engine | Threads | Total (5 ep) | ms/epoch | BloodSpark Speedup | Held-Out Test Acc |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **🏆 [BloodSpark](./examples/mnist.blood)** (`0` heap allocs/step) | `1T` | **`5.21 s`** | **`1,041.0 ms`** | `1.00×` | `97.26% (9,726/10,000)` |
| [NumPy](./benchmarks/mnist/bench_pytorch_numpy.py) (manual bwd + OpenBLAS `@`) | `1T` | `5.40 s` | `1,080.2 ms` | **`1.04×`** | `97.46% (9,746/10,000)` |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (MKL `1T`) | `1T` | `6.89 s` | `1,378.5 ms` | **`1.32×`** | `97.70% (9,770/10,000)` |
| [Rust `candle`](./benchmarks/candle/src/bin/mnist.rs) (`candle-core` + `gemm`) | `1T` | `8.70 s` | `1,741.0 ms` | **`1.67×`** | `97.36% (9,736/10,000)` |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (default `16T`) | `16T` | `34.61 s` | `6,922.3 ms` | **`6.65×`** | `97.70% (9,770/10,000)` |

Full reproducible micro-benchmarks (`BloodSpark` vs. `C`, `Rust`, `Rust candle`, `NumPy`, `PyTorch`) and real-world neural-shader MLP retraining receipts (`SkyNet`, `CloudNet`, `TerrainNet`) live in **[BENCHMARKS.md](./BENCHMARKS.md)** and **[benchmarks/mirage/README.md](./benchmarks/mirage/README.md)**.

---

## Why BloodSpark?

BloodSpark is built around Blood's language guarantees rather than wrapping a C++ runtime:

- **Zero-GC Arena `StoragePool` + `@budget(max_heap_allocs: 0)`:** Pre-allocate one flat slab (`pool_with_capacity`), snapshot with `pool_mark`, and reclaim every forward/backward temporary in `O(1)` via `pool_reset`. Training loops are **compiler-checked** to allocate `0` bytes on the heap per step.
- **Unified N-D Strided `Tensor` (`f32` / `f64`):** Single `shape`/`strides`/`offset` representation with zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, and `squeeze`, backed by generational `StorageId` handles that reject use-after-reset at runtime.
- **Explicit `needs` / `fails` Effects:** Pure tensor math needs **zero** host capabilities. Randomness (`needs { std.sys.Random }`) uses scoped `provide { bloodspark.rng.SeededRandom(seed) }` for bit-exact deterministic replay; checkpoint I/O (`needs { std.sys.Fs }`) writes atomic SHA-256 verified `BSPK` v1 binaries.
- **Pure-Blood AVX2 SIMD (`std.simd`):** `6×16` FMA GEMM with L1-resident `B`-panel packing and automatic zero-copy `NN`/`NT`/`TN`/`TT` dispatch, 8-wide `f32x8` polynomial `exp`/`sigmoid`/`silu`/`softmax`, fused 1-pass `cross_entropy_indices` & `mse_loss`, and `4×` unrolled elementwise/ReLU kernels.
- **4-Layer Verification (`120/120` release tests):** Compile/ownership/budget checks, deterministic PyTorch/NumPy golden oracles (`≤ 1e-5` `f32`, `≤ 1e-12` `f64`), `pkg/verify` `f64` central finite-difference grad-checks + algebraic property fuzzing, and end-to-end checkpoint resume seams.

---

## Install

Add BloodSpark directly from GitHub with Blood's package manager:

```bash
blood pkg add github:gl00mt1t4n/bloodspark@v0.1.0 --caps Fs,Random
```

Or declare it in `package.blood`:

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

## Quickstart (`bloodspark.*` Flat API)

```blood
@budget(max_heap_allocs: 0)
fn train_step(
    mut pool: bloodspark.storage.StoragePool,
    mut tape: bloodspark.autograd.Tape,
    mut grads: bloodspark.autograd.GradStore,
    mut opt: bloodspark.optim.AdamW,
    l1: bloodspark.nn.Linear,
    l2: bloodspark.nn.Linear,
    x_t: bloodspark.tensor.Tensor,
    targets: [u64],
    mark: bloodspark.storage.StorageMark,
) -> f32 fails { ... } {
    bloodspark.tape_reset(mut tape)
    let x = bloodspark.tape_const(mut tape, x_t)
    let v1 = bloodspark.linear_bind(mut tape, l1)
    let v2 = bloodspark.linear_bind(mut tape, l2)

    let h1 = bloodspark.var_relu(mut pool, mut tape, bloodspark.linear_forward(mut pool, mut tape, v1, x)?)?
    let logits = bloodspark.linear_forward(mut pool, mut tape, v2, h1)?
    let loss = bloodspark.cross_entropy_indices(mut pool, mut tape, logits, targets)?

    bloodspark.tape_backward_into(mut pool, tape, loss, mut grads)?
    let loss_val = bloodspark.get_f32(pool, loss.tensor, [])?
    let _ = bloodspark.adamw_step_tape(mut pool, mut opt, tape, grads)?
    bloodspark.pool_reset(mut pool, mark)
    loss_val
}
```

See complete runnable programs in [examples/regression.blood](./examples/regression.blood) and [examples/mnist.blood](./examples/mnist.blood).

---

## Reproduce Everything

```bash
# 1. Full deterministic verification gate (check, lint, 120 release tests, regression example, .Git consumer test)
./scripts/verify_release.sh

# 2. Pure-Blood linear + nonlinear sine regression + bit-exact seeded replay
blood run bloodspark_examples.regression.main --release

# 3. Pure-Blood MNIST (60k train / 10k test -> 97.26% test acc, SHA-256 BSPK reload, ASCII digits)
./examples/fetch_mnist.sh data/mnist
blood run bloodspark_examples.mnist.main --release

# 4. 4-way MNIST benchmark (BloodSpark vs. NumPy, PyTorch CPU, Rust candle)
benchmarks/.venv/bin/python benchmarks/mnist/run.py 5
```

---

## Repository Index

| Path | Description |
| :--- | :--- |
| [`lib.blood`](./lib.blood) | Flat public API surface (`bloodspark.*`) |
| [`src/`](./src/README.md) | Core N-D tensor engine, AVX2 ops, autograd, `nn`, `optim`, and `BSPK` I/O |
| [`examples/`](./examples/README.md) | Runnable pure-Blood regression & MNIST proofs |
| [`tests/`](./tests/) | Golden-oracle parity, `pkg/verify` property stress, and end-to-end seam suites |
| [`benchmarks/`](./benchmarks/README.md) | Reproducible Blood, C, Rust, Rust `candle`, NumPy, and PyTorch harnesses |
| [`BENCHMARKS.md`](./BENCHMARKS.md) | Verified `v0.1.0` benchmark scoreboard & parity receipts |
| [`ROADMAP.md`](./ROADMAP.md) | Honest `v0.1.0` limits, where PyTorch beats BloodSpark today, and how we fix it |
| [`scripts/verify_release.sh`](./scripts/verify_release.sh) | Deterministic 5-check release & Blood-toolchain verification gate |

---

## Honest Scope (`v0.1.0`) & Roadmap

`v0.1.0` is an early, focused, single-threaded CPU tensor & MLP engine (`f32`/`f64`) — it covers the core PyTorch primitives (`Tensor`, strided views, reverse-mode autograd, `Linear`, losses, `SGD`/`AdamW`, checkpoints), **not** the full PyTorch surface.

For a full, brutally honest breakdown of what BloodSpark **cannot** do yet (`Conv2d`, `LayerNorm`/Attention, `f16`/`bf16`, multi-threading, GPU), every op where PyTorch or `candle` currently beats BloodSpark (with root causes), and our `v0.2`–`v0.4` engineering plan, see **[ROADMAP.md](./ROADMAP.md)**.

---

## Contributing & License

See [CONTRIBUTING.md](./CONTRIBUTING.md) for development setup, testing layers (`T1–T4`), and PR rules. Licensed under [MIT](./LICENSE).

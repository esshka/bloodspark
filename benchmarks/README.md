# Benchmarks (`benchmarks/`)

Reproducible, parity-gated benchmarks comparing **BloodSpark** against **C**, **Rust**, **Rust `candle`**, **NumPy**, and **PyTorch CPU**.

> Full results scoreboard: [`../BENCHMARKS.md`](../BENCHMARKS.md)

## Suites

| Directory / Runner | Workload | Rivals | Command |
| :--- | :--- | :--- | :--- |
| [`run.py`](./run.py) (`blood/`, `c/`, `rust/`, `python/`) | 19 micro-ops & 2-layer MLP steps (arena, views, elemwise, exp, softmax, GEMM, backward, full training step) | C (`clang -O3`), Rust (`rustc -O3`), NumPy, PyTorch (`1T`) | `benchmarks/.venv/bin/python benchmarks/run.py` |
| [`candle/`](./candle/) | 11 core ops + full MLP training steps (`1T`, strict checksum parity) | Rust `candle-core` + `candle-nn` (`lto="fat"`, `target-cpu=native`) | `cd benchmarks/candle && RUSTFLAGS="-C target-cpu=native" cargo build --release && RAYON_NUM_THREADS=1 ./target/release/bloodspark_candle_bench` |
| [`mnist/`](./mnist/) | Real 5-epoch MNIST (`60k` train / `10k` test, `784→128→10` ReLU + CE + AdamW, `bs=64`) | NumPy (`1T`), PyTorch (`1T` & `16T`), Rust `candle` (`1T`) | `benchmarks/.venv/bin/python benchmarks/mnist/run.py 5` |
| [`mirage/`](./mirage/) ([report](./mirage/README.md)) | 3 real-world neural-shader MLPs (`SkyNet`, `CloudNet`, `TerrainNet`) with 10-step exact-weight lockstep parity (`≤ 7.45e-08`) | PyTorch (`1T` & `16T`) | `benchmarks/.venv/bin/python benchmarks/mirage/run.py` |

## Methodology & Fairness Rules
- **Matched strict IEEE-754 compiler flags (no `-ffast-math`):**
  - Blood: `BLOOD_CPU=native blood build --opt 3 --lto full`
  - C: `clang -O3 -march=native -flto=full -ffp-contract=off`
  - Rust / `candle`: `rustc -C opt-level=3 -C target-cpu=native -C lto=fat`
- **Single-threaded (`1T`) apples-to-apples baseline** across all micro-ops (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`), plus default multi-threaded PyTorch (`16T`) on end-to-end workloads to reflect out-of-the-box user behavior.
- **Parity-gated:** Every op verifies weighted IEEE-754 output checksums against PyTorch/NumPy; any divergence fails the run.

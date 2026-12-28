# BloodSpark — 4-Way Benchmarks

> **1-to-1 strict IEEE-754 (`1T`):** Blood `0.0.23` (`BLOOD_CPU=native --opt 3 --lto full`) · C (`clang -O3 -march=native -flto=full -ffp-contract=off`) · Rust (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`) · NumPy & PyTorch CPU
> **Host:** `x86_64` Linux · **Log:** [results.jsonl](./benchmarks/results.jsonl) · **Run:** `benchmarks/.venv/bin/python benchmarks/run.py`

## At a Glance

| Ops Benchmarked | #1 Overall | Faster than C | Faster than Rust | Faster than NumPy | Faster than PyTorch | Worst Parity Diff |
| --------------: | ---------: | ------------: | ---------------: | ----------------: | ------------------: | ----------------: |
|              19 |     🏆 3/19 |         12/19 |            14/19 |             10/19 |                9/19 |         7.3e-05 ✅ |

> **Reading the tables:** **Bold** marks the fastest engine in each row (`🏆` = Blood #1 overall). `vs C` and `vs PT` show `rival / blood` (**`> 1×`** = Blood faster).

## End-to-End Training Workloads (`v0.1`)

### Real MNIST (`60,000` train / `10,000` test, `784 → 128 → 10` ReLU + CrossEntropy + AdamW, 5 epochs, `bs=64`)

> **Run:** `./examples/fetch_mnist.sh data/mnist && benchmarks/.venv/bin/python benchmarks/mnist/run.py 5` · **Data:** [results.json](./benchmarks/mnist/results.json)

| Engine | Threads | Total (5 ep) | ms/epoch | BloodSpark Speedup | Held-Out Test Acc |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **🏆 [BloodSpark](./examples/mnist.blood)** (`0` heap allocs/step) | `1T` | **`5.21 s`** | **`1,041.0 ms`** | `1.00×` | `97.26% (9,726/10,000)` |
| [NumPy](./benchmarks/mnist/bench_pytorch_numpy.py) (manual bwd + OpenBLAS `@`) | `1T` | `5.40 s` | `1,080.2 ms` | **`1.04×`** | `97.46% (9,746/10,000)` |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (MKL `1T`) | `1T` | `6.89 s` | `1,378.5 ms` | **`1.32×`** | `97.70% (9,770/10,000)` |
| [Rust `candle`](./benchmarks/candle/src/bin/mnist.rs) (`candle-core` + `gemm`) | `1T` | `8.70 s` | `1,741.0 ms` | **`1.67×`** | `97.36% (9,736/10,000)` |
| [PyTorch CPU](./benchmarks/mnist/bench_pytorch_numpy.py) (default `16T` MKL/OMP) | `16T` | `34.61 s` | `6,922.3 ms` | **`6.65×`** | `97.70% (9,770/10,000)` |

### Real-World Neural Shader MLPs (Mirage `SkyNet` / `CloudNet` / `TerrainNet`, `0` heap allocs/step)

> Full report, exact 10-step lockstep parity (`≤ 7.45e-08`), and quality metrics: [benchmarks/mirage/README.md](./benchmarks/mirage/README.md)

| Workload | BloodSpark (`1T`) | PyTorch (`1T`) | PyTorch (`16T` default) | Blood vs PT `1T` | Blood vs PT `16T` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `SkyNet` (`6→16→16→3`, 60 ep, `L1`) | `20.72 s` | **`16.44 s`** | `34.70 s` | `0.79×` | **`1.68×`** |
| `CloudNet` (`6→12→12→3`, 120 ep, `SmoothL1`) | 🏆 **`9.23 s`** | `9.60 s` | `15.21 s` | **`1.04×`** | **`1.65×`** |
| `TerrainNet` (`12→24→24→3`, 180 ep, `Huber+MSE`) | `7.72 s` | **`7.54 s`** | `12.12 s` | `0.98×` | **`1.57×`** |

### BloodSpark vs. Rust `candle` (`1T`, Back-to-Back Micro-Kernels & Full MLP Steps)

> Pure-Blood (`BLOOD_CPU=native --opt 3 --lto full`) vs. pure-Rust `candle-core v0.9.2` + `candle-nn v0.9.2` (`lto="fat"`, `target-cpu=native`, `RAYON_NUM_THREADS=1`). Source: [benchmarks/candle/src/main.rs](./benchmarks/candle/src/main.rs). BloodSpark wins **7/11 ops**, including both full MLP training loops.

| Op | Shape | BloodSpark (`1T`) | Rust `candle` (`1T`) | Blood vs `candle` | Parity Diff |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `add_contig_262k` | `512×512 f32` | `94.17 µs` | **`86.07 µs`** | `0.91×` | `1.07e-13` ✅ |
| `add_bias_512` | `512×512 + 512 f32` | **`109.51 µs`** | `308.88 µs` | **`2.82×`** | `1.18e-13` ✅ |
| `exp_262k` | `512×512 f32` | **`577.91 µs`** | `690.87 µs` | **`1.20×`** | `5.55e-08` ✅ |
| `sum_axis0_512` | `512×512 → 512 f32` | **`33.33 µs`** | `1,472.92 µs` | **`44.20×`** | `7.26e-05` ✅ |
| `relu_262k` | `512×512 f32` | **`62.83 µs`** | `64.44 µs` | **`1.03×`** | `1.55e-15` ✅ |
| `softmax_512` | `512×512 f32` | **`669.23 µs`** | `2,667.91 µs` | **`3.99×`** | `1.18e-09` ✅ |
| `matmul_64` | `64×64 f32` | `10.27 µs` | **`8.89 µs`** | `0.87×` | `2.98e-13` ✅ |
| `matmul_256` | `256×256 f32` | `567.08 µs` | **`512.61 µs`** | `0.90×` | `3.71e-13` ✅ |
| `matmul_512` | `512×512 f32` | `4,523.52 µs` | **`4,039.17 µs`** | `0.89×` | `2.84e-13` ✅ |
| `mlp_train_b32_h64` | `32×64→64→16` | **`63.45 µs`** | `95.22 µs` | **`1.50×`** | `7.95e-11` ✅ |
| `mlp_train_b64_h128` | `64×128→128→32` | **`319.44 µs`** | `335.51 µs` | **`1.05×`** | `3.96e-10` ✅ |

## Micro-Benchmark Scoreboard (`1T`)

### Arena & Memory Pillars

| Op                                                          | Shape      |    Blood |            C |     Rust |     NumPy |   PyTorch |  vs C |     vs PT |    Parity |
| :---------------------------------------------------------- | :--------- | -------: | -----------: | -------: | --------: | --------: | ----: | --------: | --------: |
| [arena_step_50](./benchmarks/blood/g0_2_pillars.blood)      | 50x256 f32 | 22.67 µs | **16.22 µs** | 17.31 µs | 226.23 µs | 431.38 µs | 0.72× | **19.0×** | 1.3e-13 ✅ |
| [dot_f64_256](./benchmarks/blood/g0_2_pillars.blood)        | 256 f64    |  0.29 µs |  **0.25 µs** |  0.25 µs |   0.62 µs |   1.40 µs | 0.85× | **4.85×** | 5.7e-14 ✅ |
| [poly_gradcheck_250](./benchmarks/blood/g0_2_pillars.blood) | 250 f64    |  2.43 µs |  **2.12 µs** |  2.23 µs |  14.31 µs |  30.34 µs | 0.87× | **12.5×** | 0.0e+00 ✅ |

### Strided Views & Contiguous

| Op                                                               | Shape       |     Blood |         C |      Rust |        NumPy |       PyTorch |      vs C |     vs PT |    Parity |
| :--------------------------------------------------------------- | :---------- | --------: | --------: | --------: | -----------: | ------------: | --------: | --------: | --------: |
| [transpose_contig_512](./benchmarks/blood/g1_1_contiguous.blood) | 512x512 f32 | 476.94 µs | 491.39 µs | 404.65 µs |    452.92 µs | **249.39 µs** | **1.03×** |     0.52× | 0.0e+00 ✅ |
| [slice_contig_512](./benchmarks/blood/g1_1_contiguous.blood)     | 256x512 f32 |  21.58 µs |  21.35 µs |  23.23 µs | **20.39 µs** |      22.32 µs |     0.99× | **1.03×** | 0.0e+00 ✅ |
| [bcast_contig_512](./benchmarks/blood/g1_1_contiguous.blood)     | 512x512 f32 |  33.63 µs |  42.05 µs |  42.77 µs |     38.76 µs |  **32.69 µs** | **1.25×** |     0.97× | 0.0e+00 ✅ |

### Core Tensor Ops & GEMM

| Op                                                   | Shape              |          Blood |            C |         Rust |           NumPy |       PyTorch |      vs C |     vs PT |    Parity |
| :--------------------------------------------------- | :----------------- | -------------: | -----------: | -----------: | --------------: | ------------: | --------: | --------: | --------: |
| [add_contig_262k](./benchmarks/blood/g1_2_ops.blood) | 512x512 f32        |      101.88 µs | **66.53 µs** |    121.96 µs |        75.03 µs |      73.46 µs |     0.65× |     0.72× | 0.0e+00 ✅ |
| [add_bias_512](./benchmarks/blood/g1_2_ops.blood)    | 512x512 + 512 f32  |       71.85 µs |     50.25 µs |     48.34 µs |        70.22 µs |  **42.14 µs** |     0.70× |     0.59× | 0.0e+00 ✅ |
| [exp_262k](./benchmarks/blood/g1_2_ops.blood)        | 512x512 f32        |      513.73 µs |    853.10 µs |  1,071.41 µs |       283.48 µs |  **93.55 µs** | **1.66×** |     0.18× | 1.3e-07 ✅ |
| [sum_axis0_512](./benchmarks/blood/g1_2_ops.blood)   | 512x512 -> 512 f32 |       27.99 µs | **26.39 µs** |     39.74 µs |        50.32 µs |      34.28 µs |     0.94× | **1.22×** | 7.3e-05 ✅ |
| [relu_262k](./benchmarks/blood/g1_2_ops.blood)       | 512x512 f32        | 🏆 **39.24 µs** |     53.29 µs |     41.94 µs |        82.02 µs |      42.58 µs | **1.36×** | **1.09×** | 0.0e+00 ✅ |
| [softmax_512](./benchmarks/blood/g1_2_ops.blood)     | 512x512 f32        |      627.79 µs |  1,634.35 µs |  1,639.26 µs |       641.49 µs | **341.75 µs** | **2.60×** |     0.54× | 1.9e-09 ✅ |
| [matmul_64](./benchmarks/blood/g1_2_ops.blood)       | 64x64 f32          |       10.18 µs |     53.44 µs |     40.69 µs |        10.21 µs |   **9.24 µs** | **5.25×** |     0.91× | 6.1e-08 ✅ |
| [matmul_256](./benchmarks/blood/g1_2_ops.blood)      | 256x256 f32        |      564.23 µs |  3,626.58 µs |  3,265.68 µs |   **526.01 µs** |     527.71 µs | **6.43×** |     0.94× | 6.4e-08 ✅ |
| [matmul_512](./benchmarks/blood/g1_2_ops.blood)      | 512x512 f32        |    4,454.98 µs | 33,751.70 µs | 26,632.37 µs | **4,188.45 µs** |   4,249.74 µs | **7.58×** |     0.95× | 1.0e-07 ✅ |

### Autograd Forward + Backward

| Op                                                         | Shape           |     Blood |         C |      Rust |         NumPy |   PyTorch |      vs C |     vs PT |    Parity |
| :--------------------------------------------------------- | :-------------- | --------: | --------: | --------: | ------------: | --------: | --------: | --------: | --------: |
| [mlp_bwd_b32_h64](./benchmarks/blood/g2_1_autograd.blood)  | 32x64->64->16   |  62.00 µs | 109.16 µs | 105.48 µs |  **41.69 µs** |  90.08 µs | **1.76×** | **1.45×** | 9.8e-07 ✅ |
| [mlp_bwd_b64_h128](./benchmarks/blood/g2_1_autograd.blood) | 64x128->128->32 | 311.72 µs | 556.40 µs | 596.96 µs | **141.48 µs** | 175.25 µs | **1.78×** |     0.56× | 9.1e-07 ✅ |

### End-to-End 2-Layer MLP Training Step (Forward + Loss + Backward + AdamW)

| Op                                                        | Shape           |           Blood |         C |      Rust |     NumPy |   PyTorch |      vs C |     vs PT |    Parity |
| :-------------------------------------------------------- | :-------------- | --------------: | --------: | --------: | --------: | --------: | --------: | --------: | --------: |
| [mlp_train_b32_h64](./benchmarks/blood/g2_3_train.blood)  | 32x64->64->16   |  🏆 **36.86 µs** | 135.96 µs | 130.81 µs |  87.31 µs | 306.39 µs | **3.69×** | **8.31×** | 1.1e-10 ✅ |
| [mlp_train_b64_h128](./benchmarks/blood/g2_3_train.blood) | 64x128->128->32 | 🏆 **176.87 µs** | 577.69 µs | 566.17 µs | 232.09 µs | 433.22 µs | **3.27×** | **2.45×** | 2.7e-10 ✅ |

<details>
<summary><strong>Recent Run Log (last 20 runs)</strong></summary>

| Timestamp            | Op                      | Regime                      |       Blood |            C |         Rust |       NumPy |     PyTorch |    Diff |
| :------------------- | :---------------------- | :-------------------------- | ----------: | -----------: | -----------: | ----------: | ----------: | ------: |
| 2026-12-28 05:36 UTC | G1.2/relu_262k          | memory/activation (1T)      |    38.24 µs |     51.11 µs |     54.24 µs |    83.18 µs |    42.23 µs | 0.0e+00 |
| 2026-12-28 05:36 UTC | G1.2/softmax_512        | compute/softmax (1T)        |   647.30 µs |  1,638.45 µs |  1,638.60 µs |   637.29 µs |   332.45 µs | 1.9e-09 |
| 2026-12-28 05:36 UTC | G1.2/matmul_64          | compute/gemm-L1 (1T)        |    13.95 µs |     53.47 µs |     40.64 µs |    10.26 µs |     9.32 µs | 6.1e-08 |
| 2026-12-28 05:36 UTC | G1.2/matmul_256         | compute/gemm-L2 (1T)        | 1,063.19 µs |  3,617.93 µs |  3,265.79 µs |   524.42 µs |   525.42 µs | 6.4e-08 |
| 2026-12-28 05:36 UTC | G1.2/matmul_512         | compute/gemm-L3 (1T)        | 8,575.07 µs | 33,539.51 µs | 26,710.95 µs | 4,074.14 µs | 4,172.23 µs | 1.0e-07 |
| 2026-12-28 05:37 UTC | G2.3/mlp_train_b32_h64  | L1/L2 (1T)                  |    80.14 µs |    131.87 µs |    107.69 µs |    86.57 µs |   290.71 µs | 1.1e-10 |
| 2026-12-28 05:37 UTC | G2.3/mlp_train_b64_h128 | L2 (1T)                     |   394.45 µs |    576.52 µs |    564.27 µs |   235.52 µs |   408.00 µs | 2.7e-10 |
| 2026-12-28 06:03 UTC | G1.2/add_contig_262k    | memory/elemwise (1T)        |   101.88 µs |     66.53 µs |    121.96 µs |    75.03 µs |    73.46 µs | 0.0e+00 |
| 2026-12-28 06:03 UTC | G1.2/add_bias_512       | memory/broadcast (1T)       |    71.85 µs |     50.25 µs |     48.34 µs |    70.22 µs |    42.14 µs | 0.0e+00 |
| 2026-12-28 06:03 UTC | G1.2/exp_262k           | compute/transcendental (1T) |   513.73 µs |    853.10 µs |  1,071.41 µs |   283.48 µs |    93.55 µs | 1.3e-07 |
| 2026-12-28 06:03 UTC | G1.2/sum_axis0_512      | memory/reduce-col (1T)      |    27.99 µs |     26.39 µs |     39.74 µs |    50.32 µs |    34.28 µs | 7.3e-05 |
| 2026-12-28 06:03 UTC | G1.2/relu_262k          | memory/activation (1T)      |    39.24 µs |     53.29 µs |     41.94 µs |    82.02 µs |    42.58 µs | 0.0e+00 |
| 2026-12-28 06:03 UTC | G1.2/softmax_512        | compute/softmax (1T)        |   627.79 µs |  1,634.35 µs |  1,639.26 µs |   641.49 µs |   341.75 µs | 1.9e-09 |
| 2026-12-28 06:03 UTC | G1.2/matmul_64          | compute/gemm-L1 (1T)        |    10.18 µs |     53.44 µs |     40.69 µs |    10.21 µs |     9.24 µs | 6.1e-08 |
| 2026-12-28 06:03 UTC | G1.2/matmul_256         | compute/gemm-L2 (1T)        |   564.23 µs |  3,626.58 µs |  3,265.68 µs |   526.01 µs |   527.71 µs | 6.4e-08 |
| 2026-12-28 06:03 UTC | G1.2/matmul_512         | compute/gemm-L3 (1T)        | 4,454.98 µs | 33,751.70 µs | 26,632.37 µs | 4,188.45 µs | 4,249.74 µs | 1.0e-07 |
| 2026-12-28 06:03 UTC | G2.1/mlp_bwd_b32_h64    | L1/L2 (1T)                  |    62.00 µs |    109.16 µs |    105.48 µs |    41.69 µs |    90.08 µs | 9.8e-07 |
| 2026-12-28 06:03 UTC | G2.1/mlp_bwd_b64_h128   | L2 (1T)                     |   311.72 µs |    556.40 µs |    596.96 µs |   141.48 µs |   175.25 µs | 9.1e-07 |
| 2026-12-28 06:04 UTC | G2.3/mlp_train_b32_h64  | L1/L2 (1T)                  |    36.86 µs |    135.96 µs |    130.81 µs |    87.31 µs |   306.39 µs | 1.1e-10 |
| 2026-12-28 06:04 UTC | G2.3/mlp_train_b64_h128 | L2 (1T)                     |   176.87 µs |    577.69 µs |    566.17 µs |   232.09 µs |   433.22 µs | 2.7e-10 |

</details>

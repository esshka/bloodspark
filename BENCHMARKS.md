# BloodSpark — 4-Way Benchmarks

> **1-to-1 strict IEEE-754 (`1T`):** Blood `0.0.23` (`BLOOD_CPU=native --opt 3 --lto full`) · C (`clang -O3 -march=native -flto=full -ffp-contract=off`) · Rust (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`) · NumPy & PyTorch CPU
> **Host:** `x86_64` Linux · **Log:** [results.jsonl](./benchmarks/results.jsonl) · **Run:** `benchmarks/.venv/bin/python benchmarks/run.py`

## At a Glance

| Ops Benchmarked | #1 Overall | Faster than C | Faster than Rust | Faster than NumPy | Faster than PyTorch | Worst Parity Diff |
| --------------: | ---------: | ------------: | ---------------: | ----------------: | ------------------: | ----------------: |
|              19 |     🏆 1/19 |         11/19 |            11/19 |              7/19 |                7/19 |         7.3e-05 ✅ |

> **Reading the tables:** **Bold** marks the fastest engine in each row (`🏆` = Blood #1 overall). `vs C` and `vs PT` show `rival / blood` (**`> 1×`** = Blood faster).

## Scoreboard by Gate

### G0.2 — Blood Pillars Baseline

| Op                                                          | Shape      |    Blood |            C |     Rust |     NumPy |   PyTorch |  vs C |     vs PT |    Parity |
| :---------------------------------------------------------- | :--------- | -------: | -----------: | -------: | --------: | --------: | ----: | --------: | --------: |
| [arena_step_50](./benchmarks/blood/g0_2_pillars.blood)      | 50x256 f32 | 22.67 µs | **16.22 µs** | 17.31 µs | 226.23 µs | 431.38 µs | 0.72× | **19.0×** | 1.3e-13 ✅ |
| [dot_f64_256](./benchmarks/blood/g0_2_pillars.blood)        | 256 f64    |  0.29 µs |  **0.25 µs** |  0.25 µs |   0.62 µs |   1.40 µs | 0.85× | **4.85×** | 5.7e-14 ✅ |
| [poly_gradcheck_250](./benchmarks/blood/g0_2_pillars.blood) | 250 f64    |  2.43 µs |  **2.12 µs** |  2.23 µs |  14.31 µs |  30.34 µs | 0.87× | **12.5×** | 0.0e+00 ✅ |

### G1.1 — Strided Views & Contiguous

| Op                                                               | Shape       |     Blood |         C |      Rust |        NumPy |       PyTorch |      vs C |     vs PT |    Parity |
| :--------------------------------------------------------------- | :---------- | --------: | --------: | --------: | -----------: | ------------: | --------: | --------: | --------: |
| [transpose_contig_512](./benchmarks/blood/g1_1_contiguous.blood) | 512x512 f32 | 476.94 µs | 491.39 µs | 404.65 µs |    452.92 µs | **249.39 µs** | **1.03×** |     0.52× | 0.0e+00 ✅ |
| [slice_contig_512](./benchmarks/blood/g1_1_contiguous.blood)     | 256x512 f32 |  21.58 µs |  21.35 µs |  23.23 µs | **20.39 µs** |      22.32 µs |     0.99× | **1.03×** | 0.0e+00 ✅ |
| [bcast_contig_512](./benchmarks/blood/g1_1_contiguous.blood)     | 512x512 f32 |  33.63 µs |  42.05 µs |  42.77 µs |     38.76 µs |  **32.69 µs** | **1.25×** |     0.97× | 0.0e+00 ✅ |

### G1.2 — Core Ops & GEMM

| Op                                                   | Shape              |     Blood |         C |         Rust |        NumPy |       PyTorch |      vs C | vs PT |    Parity |
| :--------------------------------------------------- | :----------------- | --------: | --------: | -----------: | -----------: | ------------: | --------: | ----: | --------: |
| [add_contig_262k](./benchmarks/blood/g1_2_ops.blood) | 512x512 f32        | 117.41 µs |  80.40 µs | **74.69 µs** |     90.72 µs |      75.03 µs |     0.68× | 0.64× | 0.0e+00 ✅ |
| [add_bias_512](./benchmarks/blood/g1_2_ops.blood)    | 512x512 + 512 f32  |  89.47 µs |  52.37 µs |     57.28 µs |     73.19 µs |  **37.12 µs** |     0.59× | 0.41× | 0.0e+00 ✅ |
| [exp_262k](./benchmarks/blood/g1_2_ops.blood)        | 512x512 f32        |  1.621 ms | 747.90 µs |    689.58 µs |    355.33 µs |  **91.11 µs** |     0.46× | 0.06× | 5.8e-08 ✅ |
| [sum_axis0_512](./benchmarks/blood/g1_2_ops.blood)   | 512x512 -> 512 f32 |  27.85 µs |  33.71 µs |     27.95 µs |     66.84 µs |  **25.22 µs** | **1.21×** | 0.91× | 7.3e-05 ✅ |
| [relu_262k](./benchmarks/blood/g1_2_ops.blood)       | 512x512 f32        |  48.62 µs |  52.27 µs |     54.45 µs |     83.01 µs |  **41.84 µs** | **1.08×** | 0.86× | 0.0e+00 ✅ |
| [softmax_512](./benchmarks/blood/g1_2_ops.blood)     | 512x512 f32        |  1.836 ms |  1.632 ms |     1.635 ms |    635.71 µs | **330.42 µs** |     0.89× | 0.18× | 3.9e-09 ✅ |
| [matmul_64](./benchmarks/blood/g1_2_ops.blood)       | 64x64 f32          |  13.99 µs |  53.43 µs |     40.66 µs |     12.96 µs |  **12.11 µs** | **3.82×** | 0.87× | 6.1e-08 ✅ |
| [matmul_256](./benchmarks/blood/g1_2_ops.blood)      | 256x256 f32        |  1.060 ms |  3.618 ms |     3.274 ms |    602.31 µs | **526.60 µs** | **3.41×** | 0.50× | 6.4e-08 ✅ |
| [matmul_512](./benchmarks/blood/g1_2_ops.blood)      | 512x512 f32        |  8.731 ms | 33.548 ms |    26.672 ms | **4.086 ms** |      4.187 ms | **3.84×** | 0.48× | 1.0e-07 ✅ |

### G2.1 — Autograd Forward + Backward

| Op                                                         | Shape           |     Blood |         C |      Rust |         NumPy |   PyTorch |      vs C |     vs PT |    Parity |
| :--------------------------------------------------------- | :-------------- | --------: | --------: | --------: | ------------: | --------: | --------: | --------: | --------: |
| [mlp_bwd_b32_h64](./benchmarks/blood/g2_1_autograd.blood)  | 32x64->64->16   |  66.70 µs |  90.22 µs |  92.07 µs |  **53.28 µs** |  92.81 µs | **1.35×** | **1.39×** | 9.8e-07 ✅ |
| [mlp_bwd_b64_h128](./benchmarks/blood/g2_1_autograd.blood) | 64x128->128->32 | 360.52 µs | 556.06 µs | 584.94 µs | **141.07 µs** | 178.05 µs | **1.54×** |     0.49× | 9.1e-07 ✅ |

### G2.3 — End-to-End Training Step (MLP + CE + AdamW)

| Op                                                        | Shape           |          Blood |         C |      Rust |         NumPy |   PyTorch |      vs C |     vs PT |    Parity |
| :-------------------------------------------------------- | :-------------- | -------------: | --------: | --------: | ------------: | --------: | --------: | --------: | --------: |
| [mlp_train_b32_h64](./benchmarks/blood/g2_3_train.blood)  | 32x64->64->16   | 🏆 **84.24 µs** | 125.06 µs | 106.71 µs |      86.29 µs | 288.86 µs | **1.48×** | **3.43×** | 1.1e-10 ✅ |
| [mlp_train_b64_h128](./benchmarks/blood/g2_3_train.blood) | 64x128->128->32 |      391.60 µs | 572.37 µs | 563.10 µs | **228.72 µs** | 404.98 µs | **1.46×** | **1.03×** | 2.7e-10 ✅ |

<details>
<summary><strong>Recent Run Log (last 20 runs)</strong></summary>

| Timestamp            | Op                        | Regime                      |     Blood |         C |      Rust |     NumPy |   PyTorch |    Diff |
| :------------------- | :------------------------ | :-------------------------- | --------: | --------: | --------: | --------: | --------: | ------: |
| 2026-12-26 08:39 UTC | G0.2/poly_gradcheck_250   | compute/L1 (1T)             |   2.83 µs |   1.76 µs |   2.65 µs |  14.13 µs |  29.99 µs | 0.0e+00 |
| 2026-12-26 08:41 UTC | G0.2/arena_step_50        | memory/arena (1T)           |  22.67 µs |  16.22 µs |  17.31 µs | 226.23 µs | 431.38 µs | 1.3e-13 |
| 2026-12-26 08:41 UTC | G0.2/dot_f64_256          | dispatch/L1 (1T)            |   0.29 µs |   0.25 µs |   0.25 µs |   0.62 µs |   1.40 µs | 5.7e-14 |
| 2026-12-26 08:41 UTC | G0.2/poly_gradcheck_250   | compute/L1 (1T)             |   2.43 µs |   2.12 µs |   2.23 µs |  14.31 µs |  30.34 µs | 0.0e+00 |
| 2026-12-27 06:43 UTC | G1.1/transpose_contig_512 | memory/strided (1T)         | 476.94 µs | 491.39 µs | 404.65 µs | 452.92 µs | 249.39 µs | 0.0e+00 |
| 2026-12-27 06:43 UTC | G1.1/slice_contig_512     | memory/unit-stride (1T)     |  21.58 µs |  21.35 µs |  23.23 µs |  20.39 µs |  22.32 µs | 0.0e+00 |
| 2026-12-27 06:43 UTC | G1.1/bcast_contig_512     | memory/splat (1T)           |  33.63 µs |  42.05 µs |  42.77 µs |  38.76 µs |  32.69 µs | 0.0e+00 |
| 2026-12-27 12:48 UTC | G1.2/add_contig_262k      | memory/elemwise (1T)        | 117.41 µs |  80.40 µs |  74.69 µs |  90.72 µs |  75.03 µs | 0.0e+00 |
| 2026-12-27 12:48 UTC | G1.2/add_bias_512         | memory/broadcast (1T)       |  89.47 µs |  52.37 µs |  57.28 µs |  73.19 µs |  37.12 µs | 0.0e+00 |
| 2026-12-27 12:48 UTC | G1.2/exp_262k             | compute/transcendental (1T) |  1.621 ms | 747.90 µs | 689.58 µs | 355.33 µs |  91.11 µs | 5.8e-08 |
| 2026-12-27 12:48 UTC | G1.2/sum_axis0_512        | memory/reduce-col (1T)      |  27.85 µs |  33.71 µs |  27.95 µs |  66.84 µs |  25.22 µs | 7.3e-05 |
| 2026-12-27 12:48 UTC | G1.2/relu_262k            | memory/activation (1T)      |  48.62 µs |  52.27 µs |  54.45 µs |  83.01 µs |  41.84 µs | 0.0e+00 |
| 2026-12-27 12:48 UTC | G1.2/softmax_512          | compute/softmax (1T)        |  1.836 ms |  1.632 ms |  1.635 ms | 635.71 µs | 330.42 µs | 3.9e-09 |
| 2026-12-27 12:48 UTC | G1.2/matmul_64            | compute/gemm-L1 (1T)        |  13.99 µs |  53.43 µs |  40.66 µs |  12.96 µs |  12.11 µs | 6.1e-08 |
| 2026-12-27 12:48 UTC | G1.2/matmul_256           | compute/gemm-L2 (1T)        |  1.060 ms |  3.618 ms |  3.274 ms | 602.31 µs | 526.60 µs | 6.4e-08 |
| 2026-12-27 12:48 UTC | G1.2/matmul_512           | compute/gemm-L3 (1T)        |  8.731 ms | 33.548 ms | 26.672 ms |  4.086 ms |  4.187 ms | 1.0e-07 |
| 2026-12-27 13:35 UTC | G2.1/mlp_bwd_b32_h64      | L1/L2 (1T)                  |  66.70 µs |  90.22 µs |  92.07 µs |  53.28 µs |  92.81 µs | 9.8e-07 |
| 2026-12-27 13:35 UTC | G2.1/mlp_bwd_b64_h128     | L2 (1T)                     | 360.52 µs | 556.06 µs | 584.94 µs | 141.07 µs | 178.05 µs | 9.1e-07 |
| 2026-12-27 13:58 UTC | G2.3/mlp_train_b32_h64    | L1/L2 (1T)                  |  84.24 µs | 125.06 µs | 106.71 µs |  86.29 µs | 288.86 µs | 1.1e-10 |
| 2026-12-27 13:58 UTC | G2.3/mlp_train_b64_h128   | L2 (1T)                     | 391.60 µs | 572.37 µs | 563.10 µs | 228.72 µs | 404.98 µs | 2.7e-10 |

</details>

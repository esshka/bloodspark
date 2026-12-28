# BloodSpark — 4-Way Benchmarks

> **1-to-1 strict IEEE-754 (`1T`):** Blood `0.0.23` (`BLOOD_CPU=native --opt 3 --lto full`) · C (`clang -O3 -march=native -flto=full -ffp-contract=off`) · Rust (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`) · NumPy & PyTorch CPU
> **Host:** `x86_64` Linux · **Log:** [results.jsonl](./benchmarks/results.jsonl) · **Run:** `benchmarks/.venv/bin/python benchmarks/run.py`

## At a Glance

| Ops Benchmarked | #1 Overall | Faster than C | Faster than Rust | Faster than NumPy | Faster than PyTorch | Worst Parity Diff |
| --------------: | ---------: | ------------: | ---------------: | ----------------: | ------------------: | ----------------: |
|              19 |     🏆 2/19 |         12/19 |            12/19 |              7/19 |                8/19 |         7.3e-05 ✅ |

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

| Op                                                   | Shape              |          Blood |            C |         Rust |           NumPy |       PyTorch |      vs C |     vs PT |    Parity |
| :--------------------------------------------------- | :----------------- | -------------: | -----------: | -----------: | --------------: | ------------: | --------: | --------: | --------: |
| [add_contig_262k](./benchmarks/blood/g1_2_ops.blood) | 512x512 f32        |      118.39 µs |     71.38 µs |     75.86 µs |        94.30 µs |  **69.46 µs** |     0.60× |     0.59× | 0.0e+00 ✅ |
| [add_bias_512](./benchmarks/blood/g1_2_ops.blood)    | 512x512 + 512 f32  |       91.51 µs |     49.29 µs |     48.96 µs |        71.73 µs |  **37.95 µs** |     0.54× |     0.41× | 0.0e+00 ✅ |
| [exp_262k](./benchmarks/blood/g1_2_ops.blood)        | 512x512 f32        |      513.88 µs |    672.65 µs |    690.25 µs |       356.17 µs |  **89.58 µs** | **1.31×** |     0.17× | 1.3e-07 ✅ |
| [sum_axis0_512](./benchmarks/blood/g1_2_ops.blood)   | 512x512 -> 512 f32 |       28.06 µs | **22.07 µs** |     27.92 µs |        53.61 µs |      25.37 µs |     0.79× |     0.90× | 7.3e-05 ✅ |
| [relu_262k](./benchmarks/blood/g1_2_ops.blood)       | 512x512 f32        | 🏆 **38.24 µs** |     51.11 µs |     54.24 µs |        83.18 µs |      42.23 µs | **1.34×** | **1.10×** | 0.0e+00 ✅ |
| [softmax_512](./benchmarks/blood/g1_2_ops.blood)     | 512x512 f32        |      647.30 µs |  1,638.45 µs |  1,638.60 µs |       637.29 µs | **332.45 µs** | **2.53×** |     0.51× | 1.9e-09 ✅ |
| [matmul_64](./benchmarks/blood/g1_2_ops.blood)       | 64x64 f32          |       13.95 µs |     53.47 µs |     40.64 µs |        10.26 µs |   **9.32 µs** | **3.83×** |     0.67× | 6.1e-08 ✅ |
| [matmul_256](./benchmarks/blood/g1_2_ops.blood)      | 256x256 f32        |    1,063.19 µs |  3,617.93 µs |  3,265.79 µs |   **524.42 µs** |     525.42 µs | **3.40×** |     0.49× | 6.4e-08 ✅ |
| [matmul_512](./benchmarks/blood/g1_2_ops.blood)      | 512x512 f32        |    8,575.07 µs | 33,539.51 µs | 26,710.95 µs | **4,074.14 µs** |   4,172.23 µs | **3.91×** |     0.49× | 1.0e-07 ✅ |

### G2.1 — Autograd Forward + Backward

| Op                                                         | Shape           |     Blood |         C |      Rust |         NumPy |   PyTorch |      vs C |     vs PT |    Parity |
| :--------------------------------------------------------- | :-------------- | --------: | --------: | --------: | ------------: | --------: | --------: | --------: | --------: |
| [mlp_bwd_b32_h64](./benchmarks/blood/g2_1_autograd.blood)  | 32x64->64->16   |  66.70 µs |  90.22 µs |  92.07 µs |  **53.28 µs** |  92.81 µs | **1.35×** | **1.39×** | 9.8e-07 ✅ |
| [mlp_bwd_b64_h128](./benchmarks/blood/g2_1_autograd.blood) | 64x128->128->32 | 360.52 µs | 556.06 µs | 584.94 µs | **141.07 µs** | 178.05 µs | **1.54×** |     0.49× | 9.1e-07 ✅ |

### G2.3 — End-to-End Training Step (MLP + CE + AdamW)

| Op                                                        | Shape           |          Blood |         C |      Rust |         NumPy |   PyTorch |      vs C |     vs PT |    Parity |
| :-------------------------------------------------------- | :-------------- | -------------: | --------: | --------: | ------------: | --------: | --------: | --------: | --------: |
| [mlp_train_b32_h64](./benchmarks/blood/g2_3_train.blood)  | 32x64->64->16   | 🏆 **80.14 µs** | 131.87 µs | 107.69 µs |      86.57 µs | 290.71 µs | **1.65×** | **3.63×** | 1.1e-10 ✅ |
| [mlp_train_b64_h128](./benchmarks/blood/g2_3_train.blood) | 64x128->128->32 |      394.45 µs | 576.52 µs | 564.27 µs | **235.52 µs** | 408.00 µs | **1.46×** | **1.03×** | 2.7e-10 ✅ |

<details>
<summary><strong>Recent Run Log (last 20 runs)</strong></summary>

| Timestamp            | Op                      | Regime                      |       Blood |            C |         Rust |       NumPy |     PyTorch |    Diff |
| :------------------- | :---------------------- | :-------------------------- | ----------: | -----------: | -----------: | ----------: | ----------: | ------: |
| 2026-12-28 04:54 UTC | G1.2/add_contig_262k    | memory/elemwise (1T)        |   135.62 µs |     68.08 µs |     66.96 µs |    71.66 µs |    65.11 µs | 0.0e+00 |
| 2026-12-28 04:54 UTC | G1.2/add_bias_512       | memory/broadcast (1T)       |    81.40 µs |     49.27 µs |     54.72 µs |    68.34 µs |    40.96 µs | 0.0e+00 |
| 2026-12-28 04:54 UTC | G1.2/exp_262k           | compute/transcendental (1T) |   512.85 µs |    705.56 µs |    689.50 µs |   283.62 µs |    92.61 µs | 1.3e-07 |
| 2026-12-28 04:54 UTC | G1.2/sum_axis0_512      | memory/reduce-col (1T)      |    27.54 µs |     22.02 µs |     28.09 µs |    52.37 µs |    33.37 µs | 7.3e-05 |
| 2026-12-28 04:54 UTC | G1.2/relu_262k          | memory/activation (1T)      |    38.77 µs |     52.01 µs |     54.48 µs |    79.39 µs |    40.39 µs | 0.0e+00 |
| 2026-12-28 04:54 UTC | G1.2/softmax_512        | compute/softmax (1T)        |   625.84 µs |  1,629.90 µs |  1,630.89 µs |   622.87 µs |   337.65 µs | 1.9e-09 |
| 2026-12-28 04:54 UTC | G1.2/matmul_64          | compute/gemm-L1 (1T)        |    13.95 µs |     53.30 µs |     40.51 µs |    10.00 µs |     9.10 µs | 6.1e-08 |
| 2026-12-28 04:54 UTC | G1.2/matmul_256         | compute/gemm-L2 (1T)        | 1,059.98 µs |  3,606.66 µs |  3,251.87 µs |   522.92 µs |   522.31 µs | 6.4e-08 |
| 2026-12-28 04:54 UTC | G1.2/matmul_512         | compute/gemm-L3 (1T)        | 8,562.85 µs | 33,454.29 µs | 26,459.78 µs | 4,063.34 µs | 4,133.16 µs | 1.0e-07 |
| 2026-12-28 05:36 UTC | G1.2/add_contig_262k    | memory/elemwise (1T)        |   118.39 µs |     71.38 µs |     75.86 µs |    94.30 µs |    69.46 µs | 0.0e+00 |
| 2026-12-28 05:36 UTC | G1.2/add_bias_512       | memory/broadcast (1T)       |    91.51 µs |     49.29 µs |     48.96 µs |    71.73 µs |    37.95 µs | 0.0e+00 |
| 2026-12-28 05:36 UTC | G1.2/exp_262k           | compute/transcendental (1T) |   513.88 µs |    672.65 µs |    690.25 µs |   356.17 µs |    89.58 µs | 1.3e-07 |
| 2026-12-28 05:36 UTC | G1.2/sum_axis0_512      | memory/reduce-col (1T)      |    28.06 µs |     22.07 µs |     27.92 µs |    53.61 µs |    25.37 µs | 7.3e-05 |
| 2026-12-28 05:36 UTC | G1.2/relu_262k          | memory/activation (1T)      |    38.24 µs |     51.11 µs |     54.24 µs |    83.18 µs |    42.23 µs | 0.0e+00 |
| 2026-12-28 05:36 UTC | G1.2/softmax_512        | compute/softmax (1T)        |   647.30 µs |  1,638.45 µs |  1,638.60 µs |   637.29 µs |   332.45 µs | 1.9e-09 |
| 2026-12-28 05:36 UTC | G1.2/matmul_64          | compute/gemm-L1 (1T)        |    13.95 µs |     53.47 µs |     40.64 µs |    10.26 µs |     9.32 µs | 6.1e-08 |
| 2026-12-28 05:36 UTC | G1.2/matmul_256         | compute/gemm-L2 (1T)        | 1,063.19 µs |  3,617.93 µs |  3,265.79 µs |   524.42 µs |   525.42 µs | 6.4e-08 |
| 2026-12-28 05:36 UTC | G1.2/matmul_512         | compute/gemm-L3 (1T)        | 8,575.07 µs | 33,539.51 µs | 26,710.95 µs | 4,074.14 µs | 4,172.23 µs | 1.0e-07 |
| 2026-12-28 05:37 UTC | G2.3/mlp_train_b32_h64  | L1/L2 (1T)                  |    80.14 µs |    131.87 µs |    107.69 µs |    86.57 µs |   290.71 µs | 1.1e-10 |
| 2026-12-28 05:37 UTC | G2.3/mlp_train_b64_h128 | L2 (1T)                     |   394.45 µs |    576.52 µs |    564.27 µs |   235.52 µs |   408.00 µs | 2.7e-10 |

</details>

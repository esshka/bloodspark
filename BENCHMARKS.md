# BloodSpark — 4-Way Benchmarks

> **1-to-1 strict IEEE-754 (`1T`):** Blood `0.0.23` (`BLOOD_CPU=native --opt 3 --lto full`) · C (`clang -O3 -march=native -flto=full -ffp-contract=off`) · Rust (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`) · NumPy & PyTorch CPU
> **Host:** `x86_64` Linux · **Log:** [results.jsonl](./benchmarks/results.jsonl) · **Run:** `benchmarks/.venv/bin/python benchmarks/run.py`

## At a Glance

| Ops Benchmarked | #1 Overall | Faster than C | Faster than Rust | Faster than NumPy | Faster than PyTorch | Worst Parity Diff |
| --------------: | ---------: | ------------: | ---------------: | ----------------: | ------------------: | ----------------: |
|              19 |     🏆 2/19 |         12/19 |            13/19 |              7/19 |                9/19 |         7.3e-05 ✅ |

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
| [add_contig_262k](./benchmarks/blood/g1_2_ops.blood) | 512x512 f32        |      135.62 µs |     68.08 µs |     66.96 µs |        71.66 µs |  **65.11 µs** |     0.50× |     0.48× | 0.0e+00 ✅ |
| [add_bias_512](./benchmarks/blood/g1_2_ops.blood)    | 512x512 + 512 f32  |       81.40 µs |     49.27 µs |     54.72 µs |        68.34 µs |  **40.96 µs** |     0.61× |     0.50× | 0.0e+00 ✅ |
| [exp_262k](./benchmarks/blood/g1_2_ops.blood)        | 512x512 f32        |      512.85 µs |    705.56 µs |    689.50 µs |       283.62 µs |  **92.61 µs** | **1.38×** |     0.18× | 1.3e-07 ✅ |
| [sum_axis0_512](./benchmarks/blood/g1_2_ops.blood)   | 512x512 -> 512 f32 |       27.54 µs | **22.02 µs** |     28.09 µs |        52.37 µs |      33.37 µs |     0.80× | **1.21×** | 7.3e-05 ✅ |
| [relu_262k](./benchmarks/blood/g1_2_ops.blood)       | 512x512 f32        | 🏆 **38.77 µs** |     52.01 µs |     54.48 µs |        79.39 µs |      40.39 µs | **1.34×** | **1.04×** | 0.0e+00 ✅ |
| [softmax_512](./benchmarks/blood/g1_2_ops.blood)     | 512x512 f32        |      625.84 µs |  1,629.90 µs |  1,630.89 µs |       622.87 µs | **337.65 µs** | **2.60×** |     0.54× | 1.9e-09 ✅ |
| [matmul_64](./benchmarks/blood/g1_2_ops.blood)       | 64x64 f32          |       13.95 µs |     53.30 µs |     40.51 µs |        10.00 µs |   **9.10 µs** | **3.82×** |     0.65× | 6.1e-08 ✅ |
| [matmul_256](./benchmarks/blood/g1_2_ops.blood)      | 256x256 f32        |    1,059.98 µs |  3,606.66 µs |  3,251.87 µs |       522.92 µs | **522.31 µs** | **3.40×** |     0.49× | 6.4e-08 ✅ |
| [matmul_512](./benchmarks/blood/g1_2_ops.blood)      | 512x512 f32        |    8,562.85 µs | 33,454.29 µs | 26,459.78 µs | **4,063.34 µs** |   4,133.16 µs | **3.91×** |     0.48× | 1.0e-07 ✅ |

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

| Timestamp            | Op                      | Regime                      |       Blood |            C |         Rust |       NumPy |     PyTorch |    Diff |
| :------------------- | :---------------------- | :-------------------------- | ----------: | -----------: | -----------: | ----------: | ----------: | ------: |
| 2026-12-27 13:58 UTC | G2.3/mlp_train_b32_h64  | L1/L2 (1T)                  |    84.24 µs |    125.06 µs |    106.71 µs |    86.29 µs |   288.86 µs | 1.1e-10 |
| 2026-12-27 13:58 UTC | G2.3/mlp_train_b64_h128 | L2 (1T)                     |   391.60 µs |    572.37 µs |    563.10 µs |   228.72 µs |   404.98 µs | 2.7e-10 |
| 2026-12-28 04:53 UTC | G1.2/add_contig_262k    | memory/elemwise (1T)        |   125.47 µs |     78.45 µs |     85.08 µs |    79.71 µs |    68.22 µs | 0.0e+00 |
| 2026-12-28 04:53 UTC | G1.2/add_bias_512       | memory/broadcast (1T)       |    98.68 µs |     56.96 µs |     48.43 µs |    68.52 µs |    43.55 µs | 0.0e+00 |
| 2026-12-28 04:53 UTC | G1.2/exp_262k           | compute/transcendental (1T) |   605.64 µs |    674.67 µs |    692.89 µs |   280.84 µs |    91.18 µs | 1.3e-07 |
| 2026-12-28 04:53 UTC | G1.2/sum_axis0_512      | memory/reduce-col (1T)      |    35.96 µs |     26.44 µs |     27.96 µs |    51.65 µs |    34.97 µs | 7.3e-05 |
| 2026-12-28 04:53 UTC | G1.2/relu_262k          | memory/activation (1T)      |    45.36 µs |     52.74 µs |     54.00 µs |   103.05 µs |    43.41 µs | 0.0e+00 |
| 2026-12-28 04:53 UTC | G1.2/softmax_512        | compute/softmax (1T)        |   639.21 µs |  1,634.21 µs |  1,638.74 µs |   626.44 µs |   362.28 µs | 1.9e-09 |
| 2026-12-28 04:53 UTC | G1.2/matmul_64          | compute/gemm-L1 (1T)        |    13.98 µs |     53.55 µs |     40.83 µs |    13.01 µs |    11.88 µs | 6.1e-08 |
| 2026-12-28 04:53 UTC | G1.2/matmul_256         | compute/gemm-L2 (1T)        | 1,058.38 µs |  3,620.63 µs |  3,263.57 µs |   669.02 µs |   527.76 µs | 6.4e-08 |
| 2026-12-28 04:53 UTC | G1.2/matmul_512         | compute/gemm-L3 (1T)        | 8,642.81 µs | 33,626.01 µs | 26,593.57 µs | 4,081.04 µs | 4,155.55 µs | 1.0e-07 |
| 2026-12-28 04:54 UTC | G1.2/add_contig_262k    | memory/elemwise (1T)        |   135.62 µs |     68.08 µs |     66.96 µs |    71.66 µs |    65.11 µs | 0.0e+00 |
| 2026-12-28 04:54 UTC | G1.2/add_bias_512       | memory/broadcast (1T)       |    81.40 µs |     49.27 µs |     54.72 µs |    68.34 µs |    40.96 µs | 0.0e+00 |
| 2026-12-28 04:54 UTC | G1.2/exp_262k           | compute/transcendental (1T) |   512.85 µs |    705.56 µs |    689.50 µs |   283.62 µs |    92.61 µs | 1.3e-07 |
| 2026-12-28 04:54 UTC | G1.2/sum_axis0_512      | memory/reduce-col (1T)      |    27.54 µs |     22.02 µs |     28.09 µs |    52.37 µs |    33.37 µs | 7.3e-05 |
| 2026-12-28 04:54 UTC | G1.2/relu_262k          | memory/activation (1T)      |    38.77 µs |     52.01 µs |     54.48 µs |    79.39 µs |    40.39 µs | 0.0e+00 |
| 2026-12-28 04:54 UTC | G1.2/softmax_512        | compute/softmax (1T)        |   625.84 µs |  1,629.90 µs |  1,630.89 µs |   622.87 µs |   337.65 µs | 1.9e-09 |
| 2026-12-28 04:54 UTC | G1.2/matmul_64          | compute/gemm-L1 (1T)        |    13.95 µs |     53.30 µs |     40.51 µs |    10.00 µs |     9.10 µs | 6.1e-08 |
| 2026-12-28 04:54 UTC | G1.2/matmul_256         | compute/gemm-L2 (1T)        | 1,059.98 µs |  3,606.66 µs |  3,251.87 µs |   522.92 µs |   522.31 µs | 6.4e-08 |
| 2026-12-28 04:54 UTC | G1.2/matmul_512         | compute/gemm-L3 (1T)        | 8,562.85 µs | 33,454.29 µs | 26,459.78 µs | 4,063.34 µs | 4,133.16 µs | 1.0e-07 |

</details>

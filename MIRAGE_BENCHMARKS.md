# BloodSpark — Mirage MLP Retraining Benchmarks

> **Goal:** Real-world end-to-end macro-benchmark retraining the three Mirage neural shader MLPs (`SkyNet`, `CloudNet`, `TerrainNet`) in pure BloodSpark (`needs { std.sys.Fs, std.sys.Random }`, `0` heap allocs/step) vs. their original Python/PyTorch trainers, measuring **Pre-`G2.7` Baseline** → **Post-`G2.7` Perf Upgrades** speedups.
> **Note:** In-game Mirage GPU shader execution is unchanged — this benchmark strictly compares offline MLP training speed, memory discipline, and validation accuracy (MAE / PSNR).

## Workloads

| Model | Architecture | Params | Activations | Loss | Optimizer & Schedule | Batch × Epochs |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **SkyNet** | `6 → 16 → 16 → 3` | 435 | `SiLU` + `Sigmoid` | `L1Loss` | `AdamW(lr=1.2e-2, wd=5e-3)` + Cosine | `4096 × 60` |
| **CloudNet** | `6 → 12 → 12 → 3` | 279 | `SiLU` + `Sigmoid` | Weighted `SmoothL1(β=0.015)` | `AdamW(lr=4e-3, wd=1e-5)` + Cosine | `1024 × 120` |
| **TerrainNet** | `12 → 24 → 24 → 3` | 987 | `SiLU` | `Huber(δ=0.15)` | `AdamW(lr=4e-3, wd=1e-4)` + Cosine | `2048 × 180` |

## Pre-`G2.7` Baseline vs. PyTorch CPU (`G2.6`)

| Model | BloodSpark (`1T`) | PyTorch (`1T`) | PyTorch (Default MT) | vs PT `1T` | Blood Val MAE / PSNR | PT Val MAE / PSNR | Heap Allocs / Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SkyNet** | _pending `S2.6.2`_ | — | — | — | — | — | `0` |
| **CloudNet** | _pending `S2.6.2`_ | — | — | — | — | — | `0` |
| **TerrainNet** | _pending `S2.6.2`_ | — | — | — | — | — | `0` |

## `G2.7` Performance Progression (Before → After)

| Model | `G2.6` Baseline | After `S2.7.1` (AVX2 `exp`/`silu`) | After `S2.7.2` (4× elemwise/bias) | After `S2.7.3` (GEMM `nt`/`tn` + BLIS) | Total Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **SkyNet** | — | — | — | — | — |
| **CloudNet** | — | — | — | — | — |
| **TerrainNet** | — | — | — | — | — |

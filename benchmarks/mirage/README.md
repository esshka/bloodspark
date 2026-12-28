# BloodSpark — Mirage MLP Retraining Benchmarks

> **Goal:** Rigorous, reproducible end-to-end macro-benchmark retraining the three Mirage neural shader MLPs (`SkyNet`, `CloudNet`, `TerrainNet`) in pure BloodSpark (`needs { std.sys.Fs }`, `0` heap allocs/step) vs. PyTorch CPU.
> **One-shot runner:** `benchmarks/.venv/bin/python benchmarks/mirage/run.py --tag <label>` (enforces exact-weight lockstep parity `< 1e-5` before recording any timing).

## Workloads

| Model | Architecture | Params | Activations | Loss | Optimizer & Schedule | Batch × Epochs |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **SkyNet** | `6 → 16 → 16 → 3` | 435 | `SiLU` + `Sigmoid` | `L1Loss` | `AdamW(lr=1.2e-2, wd=5e-3)` + Cosine | `4096 × 60` |
| **CloudNet** | `6 → 12 → 12 → 3` | 279 | `SiLU` + `Sigmoid` | Weighted `SmoothL1(β=0.015)` | `AdamW(lr=4e-3, wd=1e-5)` + Cosine | `1024 × 120` |
| **TerrainNet** | `12 → 24 → 24 → 3` | 987 | `SiLU` | `Huber(δ=0.15)` | `AdamW(lr=4e-3, wd=1e-4)` + Cosine | `2048 × 180` |

## Latest Verified Run (`g2.7-perf` · `9c9d02a` · 2026-12-28 06:09 UTC)

| Model | BloodSpark (`1T`) | PyTorch (`1T`) | PyTorch (`16T`) | vs PT `1T` | vs PT `16T` | 10-Step Weight Diff | Blood Val Metric | PT Val Metric | Allocs/Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SkyNet** | 20.72 s (`345.3 ms/ep`) | 16.44 s (`274.0 ms/ep`) | 34.70 s (`578.4 ms/ep`) | 0.79× | **1.68×** | `7.45e-08` ✅ | `0.02414` / `28.52 dB` | `0.03243` / `26.33 dB` | `0` ✅ |
| **CloudNet** | 9.23 s (`76.9 ms/ep`) | 9.60 s (`80.0 ms/ep`) | 15.21 s (`126.7 ms/ep`) | **1.04×** | **1.65×** | `5.96e-08` ✅ | `0.00461` / `42.20 dB` | `0.00463` / `42.14 dB` | `0` ✅ |
| **TerrainNet** | 7.72 s (`42.9 ms/ep`) | 7.54 s (`41.9 ms/ep`) | 12.12 s (`67.3 ms/ep`) | 0.98× | **1.57×** | `4.47e-08` ✅ | `0.2538` / `0.4779 logRMSE` | `0.2538` / `0.4776 logRMSE` | `0` ✅ |

## Longitudinal Progression History

| Tag | Commit | SkyNet (`1T`) | CloudNet (`1T`) | TerrainNet (`1T`) | Avg Speedup vs Baseline |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `g2.6-baseline` | `f0b9bfe+dirty` | 35.67 s | 11.05 s | 13.60 s | 1.00× (baseline) |
| `g2.7-perf` | `9c9d02a` | 20.72 s (-41.9% ✅) | 9.23 s (-16.5% ✅) | 7.72 s (-43.2% ✅) | **1.56×** |


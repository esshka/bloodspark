# BloodSpark — 4-Way Benchmarks

> **Blood-max 1-to-1 flags (strict IEEE-754, `1T`):** Blood `0.0.23` (`BLOOD_CPU=native --opt 3 --lto full`) · C (`clang -O3 -march=native -flto=full -ffp-contract=off`) · Rust (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`) · `NumPy` & `PyTorch CPU`
> **Host:** `x86_64` Linux · **Log:** [results.jsonl](./benchmarks/results.jsonl) · **Run:** `benchmarks/.venv/bin/python benchmarks/run.py`

## Scoreboard

| Op (`Shape`) | Blood | C | Rust | NumPy | PyTorch | vs C / PT | Diff | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `G0.2` `arena_step_50` (`50x256 f32`) | `22.67 µs` | `16.22 µs` | `17.31 µs` | `226.23 µs` | `431.38 µs` | `0.72×` / `19.0×` | `1.3e-13` ✅ | [g0_2_pillars.blood](./benchmarks/blood/g0_2_pillars.blood) |
| `G0.2` `dot_f64_256` (`256 f64`) | `0.29 µs` | `0.25 µs` | `0.25 µs` | `0.62 µs` | `1.40 µs` | `0.85×` / `4.8×` | `5.7e-14` ✅ | [g0_2_pillars.blood](./benchmarks/blood/g0_2_pillars.blood) |
| `G0.2` `poly_gradcheck_250` (`250 f64`) | `2.43 µs` | `2.12 µs` | `2.23 µs` | `14.31 µs` | `30.34 µs` | `0.87×` / `12.5×` | `0.0e+00` ✅ | [g0_2_pillars.blood](./benchmarks/blood/g0_2_pillars.blood) |
| `G1.1` `transpose_contig_512` (`512x512 f32`) | `476.94 µs` | `491.39 µs` | `404.65 µs` | `452.92 µs` | `249.39 µs` | `1.03×` / `0.5×` | `0.0e+00` ✅ | [g1_1_contiguous.blood](./benchmarks/blood/g1_1_contiguous.blood) |
| `G1.1` `slice_contig_512` (`256x512 f32`) | `21.58 µs` | `21.35 µs` | `23.23 µs` | `20.39 µs` | `22.32 µs` | `0.99×` / `1.0×` | `0.0e+00` ✅ | [g1_1_contiguous.blood](./benchmarks/blood/g1_1_contiguous.blood) |
| `G1.1` `bcast_contig_512` (`512x512 f32`) | `33.63 µs` | `42.05 µs` | `42.77 µs` | `38.76 µs` | `32.69 µs` | `1.25×` / `1.0×` | `0.0e+00` ✅ | [g1_1_contiguous.blood](./benchmarks/blood/g1_1_contiguous.blood) |
| `G1.2` `add_contig_262k` (`512x512 f32`) | `117.41 µs` | `80.40 µs` | `74.69 µs` | `90.72 µs` | `75.03 µs` | `0.68×` / `0.6×` | `0.0e+00` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `add_bias_512` (`512x512 + 512 f32`) | `89.47 µs` | `52.37 µs` | `57.28 µs` | `73.19 µs` | `37.12 µs` | `0.59×` / `0.4×` | `0.0e+00` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `exp_262k` (`512x512 f32`) | `1.621 ms` | `747.90 µs` | `689.58 µs` | `355.33 µs` | `91.11 µs` | `0.46×` / `0.1×` | `5.8e-08` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `sum_axis0_512` (`512x512 -> 512 f32`) | `27.85 µs` | `33.71 µs` | `27.95 µs` | `66.84 µs` | `25.22 µs` | `1.21×` / `0.9×` | `7.3e-05` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `relu_262k` (`512x512 f32`) | `48.62 µs` | `52.27 µs` | `54.45 µs` | `83.01 µs` | `41.84 µs` | `1.08×` / `0.9×` | `0.0e+00` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `softmax_512` (`512x512 f32`) | `1.836 ms` | `1.632 ms` | `1.635 ms` | `635.71 µs` | `330.42 µs` | `0.89×` / `0.2×` | `3.9e-09` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `matmul_64` (`64x64 f32`) | `13.99 µs` | `53.43 µs` | `40.66 µs` | `12.96 µs` | `12.11 µs` | `3.82×` / `0.9×` | `6.1e-08` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `matmul_256` (`256x256 f32`) | `1.060 ms` | `3.618 ms` | `3.274 ms` | `602.31 µs` | `526.60 µs` | `3.41×` / `0.5×` | `6.4e-08` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G1.2` `matmul_512` (`512x512 f32`) | `8.731 ms` | `33.548 ms` | `26.672 ms` | `4.086 ms` | `4.187 ms` | `3.84×` / `0.5×` | `1.0e-07` ✅ | [g1_2_ops.blood](./benchmarks/blood/g1_2_ops.blood) |
| `G2.1` `mlp_bwd_b32_h64` (`32x64->64->16`) | `66.70 µs` | `90.22 µs` | `92.07 µs` | `53.28 µs` | `92.81 µs` | `1.35×` / `1.4×` | `9.8e-07` ✅ | [g2_1_autograd.blood](./benchmarks/blood/g2_1_autograd.blood) |
| `G2.1` `mlp_bwd_b64_h128` (`64x128->128->32`) | `360.52 µs` | `556.06 µs` | `584.94 µs` | `141.07 µs` | `178.05 µs` | `1.54×` / `0.5×` | `9.1e-07` ✅ | [g2_1_autograd.blood](./benchmarks/blood/g2_1_autograd.blood) |
| `G2.3` `mlp_train_b32_h64` (`32x64->64->16`) | `84.24 µs` | `125.06 µs` | `106.71 µs` | `86.29 µs` | `288.86 µs` | `1.48×` / `3.4×` | `1.1e-10` ✅ | [g2_3_train.blood](./benchmarks/blood/g2_3_train.blood) |
| `G2.3` `mlp_train_b64_h128` (`64x128->128->32`) | `391.60 µs` | `572.37 µs` | `563.10 µs` | `228.72 µs` | `404.98 µs` | `1.46×` / `1.0×` | `2.7e-10` ✅ | [g2_3_train.blood](./benchmarks/blood/g2_3_train.blood) |

> **Ratios (`vs C / PT`):** `rival_time / blood_time` (`> 1×` = Blood faster, `< 1×` = rival faster).

## Run Log

- `2026-12-26 08:39 UTC` · `G0.2/poly_gradcheck_250` (`250 f64`, compute/L1, 1T): Blood `2.83 µs`, C `1.76 µs`, Rust `2.65 µs`, NumPy `14.13 µs`, PyTorch `29.99 µs` (diff `0.0e+00`)
- `2026-12-26 08:41 UTC` · `G0.2/arena_step_50` (`50x256 f32`, memory/arena, 1T): Blood `22.67 µs`, C `16.22 µs`, Rust `17.31 µs`, NumPy `226.23 µs`, PyTorch `431.38 µs` (diff `1.3e-13`)
- `2026-12-26 08:41 UTC` · `G0.2/dot_f64_256` (`256 f64`, dispatch/L1, 1T): Blood `0.29 µs`, C `0.25 µs`, Rust `0.25 µs`, NumPy `0.62 µs`, PyTorch `1.40 µs` (diff `5.7e-14`)
- `2026-12-26 08:41 UTC` · `G0.2/poly_gradcheck_250` (`250 f64`, compute/L1, 1T): Blood `2.43 µs`, C `2.12 µs`, Rust `2.23 µs`, NumPy `14.31 µs`, PyTorch `30.34 µs` (diff `0.0e+00`)
- `2026-12-27 06:43 UTC` · `G1.1/transpose_contig_512` (`512x512 f32`, memory/strided, 1T): Blood `476.94 µs`, C `491.39 µs`, Rust `404.65 µs`, NumPy `452.92 µs`, PyTorch `249.39 µs` (diff `0.0e+00`)
- `2026-12-27 06:43 UTC` · `G1.1/slice_contig_512` (`256x512 f32`, memory/unit-stride, 1T): Blood `21.58 µs`, C `21.35 µs`, Rust `23.23 µs`, NumPy `20.39 µs`, PyTorch `22.32 µs` (diff `0.0e+00`)
- `2026-12-27 06:43 UTC` · `G1.1/bcast_contig_512` (`512x512 f32`, memory/splat, 1T): Blood `33.63 µs`, C `42.05 µs`, Rust `42.77 µs`, NumPy `38.76 µs`, PyTorch `32.69 µs` (diff `0.0e+00`)
- `2026-12-27 12:48 UTC` · `G1.2/add_contig_262k` (`512x512 f32`, memory/elemwise, 1T): Blood `117.41 µs`, C `80.40 µs`, Rust `74.69 µs`, NumPy `90.72 µs`, PyTorch `75.03 µs` (diff `0.0e+00`)
- `2026-12-27 12:48 UTC` · `G1.2/add_bias_512` (`512x512 + 512 f32`, memory/broadcast, 1T): Blood `89.47 µs`, C `52.37 µs`, Rust `57.28 µs`, NumPy `73.19 µs`, PyTorch `37.12 µs` (diff `0.0e+00`)
- `2026-12-27 12:48 UTC` · `G1.2/exp_262k` (`512x512 f32`, compute/transcendental, 1T): Blood `1.621 ms`, C `747.90 µs`, Rust `689.58 µs`, NumPy `355.33 µs`, PyTorch `91.11 µs` (diff `5.8e-08`)
- `2026-12-27 12:48 UTC` · `G1.2/sum_axis0_512` (`512x512 -> 512 f32`, memory/reduce-col, 1T): Blood `27.85 µs`, C `33.71 µs`, Rust `27.95 µs`, NumPy `66.84 µs`, PyTorch `25.22 µs` (diff `7.3e-05`)
- `2026-12-27 12:48 UTC` · `G1.2/relu_262k` (`512x512 f32`, memory/activation, 1T): Blood `48.62 µs`, C `52.27 µs`, Rust `54.45 µs`, NumPy `83.01 µs`, PyTorch `41.84 µs` (diff `0.0e+00`)
- `2026-12-27 12:48 UTC` · `G1.2/softmax_512` (`512x512 f32`, compute/softmax, 1T): Blood `1.836 ms`, C `1.632 ms`, Rust `1.635 ms`, NumPy `635.71 µs`, PyTorch `330.42 µs` (diff `3.9e-09`)
- `2026-12-27 12:48 UTC` · `G1.2/matmul_64` (`64x64 f32`, compute/gemm-L1, 1T): Blood `13.99 µs`, C `53.43 µs`, Rust `40.66 µs`, NumPy `12.96 µs`, PyTorch `12.11 µs` (diff `6.1e-08`)
- `2026-12-27 12:48 UTC` · `G1.2/matmul_256` (`256x256 f32`, compute/gemm-L2, 1T): Blood `1.060 ms`, C `3.618 ms`, Rust `3.274 ms`, NumPy `602.31 µs`, PyTorch `526.60 µs` (diff `6.4e-08`)
- `2026-12-27 12:48 UTC` · `G1.2/matmul_512` (`512x512 f32`, compute/gemm-L3, 1T): Blood `8.731 ms`, C `33.548 ms`, Rust `26.672 ms`, NumPy `4.086 ms`, PyTorch `4.187 ms` (diff `1.0e-07`)
- `2026-12-27 13:35 UTC` · `G2.1/mlp_bwd_b32_h64` (`32x64->64->16`, L1/L2, 1T): Blood `66.70 µs`, C `90.22 µs`, Rust `92.07 µs`, NumPy `53.28 µs`, PyTorch `92.81 µs` (diff `9.8e-07`)
- `2026-12-27 13:35 UTC` · `G2.1/mlp_bwd_b64_h128` (`64x128->128->32`, L2, 1T): Blood `360.52 µs`, C `556.06 µs`, Rust `584.94 µs`, NumPy `141.07 µs`, PyTorch `178.05 µs` (diff `9.1e-07`)
- `2026-12-27 13:58 UTC` · `G2.3/mlp_train_b32_h64` (`32x64->64->16`, L1/L2, 1T): Blood `84.24 µs`, C `125.06 µs`, Rust `106.71 µs`, NumPy `86.29 µs`, PyTorch `288.86 µs` (diff `1.1e-10`)
- `2026-12-27 13:58 UTC` · `G2.3/mlp_train_b64_h128` (`64x128->128->32`, L2, 1T): Blood `391.60 µs`, C `572.37 µs`, Rust `563.10 µs`, NumPy `228.72 µs`, PyTorch `404.98 µs` (diff `2.7e-10`)

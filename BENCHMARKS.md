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

> **Ratios (`vs C / PT`):** `rival_time / blood_time` (`> 1×` = Blood faster, `< 1×` = rival faster).

## Run Log

- `2026-12-26 08:31 UTC` · `G0.2/arena_step_50` (`50x256 f32`, memory/arena, 1T): Blood `19.90 µs`, C `35.77 µs`, Rust `19.61 µs`, NumPy `225.29 µs`, PyTorch `414.25 µs` (diff `1.3e-13`)
- `2026-12-26 08:31 UTC` · `G0.2/dot_f64_256` (`256 f64`, dispatch/L1, 1T): Blood `0.32 µs`, C `0.54 µs`, Rust `0.29 µs`, NumPy `0.62 µs`, PyTorch `1.28 µs` (diff `5.7e-14`)
- `2026-12-26 08:31 UTC` · `G0.2/poly_gradcheck_250` (`250 f64`, compute/L1, 1T): Blood `2.30 µs`, C `1.87 µs`, Rust `2.12 µs`, NumPy `14.20 µs`, PyTorch `29.35 µs` (diff `0.0e+00`)
- `2026-12-26 08:39 UTC` · `G0.2/arena_step_50` (`50x256 f32`, memory/arena, 1T): Blood `29.43 µs`, C `44.11 µs`, Rust `31.91 µs`, NumPy `232.58 µs`, PyTorch `425.25 µs` (diff `1.3e-13`)
- `2026-12-26 08:39 UTC` · `G0.2/dot_f64_256` (`256 f64`, dispatch/L1, 1T): Blood `0.37 µs`, C `0.54 µs`, Rust `0.39 µs`, NumPy `0.63 µs`, PyTorch `1.30 µs` (diff `5.7e-14`)
- `2026-12-26 08:39 UTC` · `G0.2/poly_gradcheck_250` (`250 f64`, compute/L1, 1T): Blood `2.83 µs`, C `1.76 µs`, Rust `2.65 µs`, NumPy `14.13 µs`, PyTorch `29.99 µs` (diff `0.0e+00`)
- `2026-12-26 08:41 UTC` · `G0.2/arena_step_50` (`50x256 f32`, memory/arena, 1T): Blood `22.67 µs`, C `16.22 µs`, Rust `17.31 µs`, NumPy `226.23 µs`, PyTorch `431.38 µs` (diff `1.3e-13`)
- `2026-12-26 08:41 UTC` · `G0.2/dot_f64_256` (`256 f64`, dispatch/L1, 1T): Blood `0.29 µs`, C `0.25 µs`, Rust `0.25 µs`, NumPy `0.62 µs`, PyTorch `1.40 µs` (diff `5.7e-14`)
- `2026-12-26 08:41 UTC` · `G0.2/poly_gradcheck_250` (`250 f64`, compute/L1, 1T): Blood `2.43 µs`, C `2.12 µs`, Rust `2.23 µs`, NumPy `14.31 µs`, PyTorch `30.34 µs` (diff `0.0e+00`)
- `2026-12-27 06:43 UTC` · `G1.1/transpose_contig_512` (`512x512 f32`, memory/strided, 1T): Blood `476.94 µs`, C `491.39 µs`, Rust `404.65 µs`, NumPy `452.92 µs`, PyTorch `249.39 µs` (diff `0.0e+00`)
- `2026-12-27 06:43 UTC` · `G1.1/slice_contig_512` (`256x512 f32`, memory/unit-stride, 1T): Blood `21.58 µs`, C `21.35 µs`, Rust `23.23 µs`, NumPy `20.39 µs`, PyTorch `22.32 µs` (diff `0.0e+00`)
- `2026-12-27 06:43 UTC` · `G1.1/bcast_contig_512` (`512x512 f32`, memory/splat, 1T): Blood `33.63 µs`, C `42.05 µs`, Rust `42.77 µs`, NumPy `38.76 µs`, PyTorch `32.69 µs` (diff `0.0e+00`)

# BloodSpark — Continuous 4-Way Benchmarks

> **Languages (all at max optimization):** Blood `0.0.23` (`BLOOD_CPU=native blood build --opt 3`) · C (`clang -O3 -march=native`) · Rust (`rustc -C opt-level=3 -C target-cpu=native`) · Python (`NumPy` + `PyTorch CPU` in `benchmarks/.venv`)
> **Raw log:** [benchmarks/results.jsonl](./benchmarks/results.jsonl) · **Runner:** `benchmarks/.venv/bin/python benchmarks/run.py`

## Latest Scoreboard

| Gate / Op | Shape | Regime | Threads | Blood | C (`-O3`) | Rust (`-O3`) | NumPy | PyTorch CPU | vs C | vs PyTorch | Parity (`max_diff`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *(pending first run in `G0.3`)* | — | — | — | — | — | — | — | — | — | — | — |

## Optimization History

*(Appended automatically by `benchmarks/run.py` as we evolve from naive → tiled → SIMD → multi-threaded.)*

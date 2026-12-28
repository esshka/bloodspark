# BloodSpark Roadmap & Honest Limitations

BloodSpark `v0.1.0` is an early, focused, single-threaded CPU tensor & MLP library written from scratch in pure Blood. It proves that Blood's arena memory model (`@budget(max_heap_allocs: 0)`), explicit effects, and AVX2 SIMD can match or beat mature frameworks on small-to-medium CPU MLPs — **not** that it replaces PyTorch today.

This document states clearly what `v0.1.0` implements, what it **cannot** do yet, where PyTorch and Rust `candle` beat BloodSpark right now, and how we plan to close each gap.

---

## 1. What `v0.1.0` Can Do Today

| Area | Implemented in `v0.1.0` |
| :--- | :--- |
| **Tensors & Storage** | Unified N-D strided `Tensor` (`f32`, `f64`), generational arena `StoragePool` (`pool_mark`/`pool_reset`), zero-copy `transpose`, `permute`, `slice`, `broadcast_to`, `view`, `unsqueeze`, `squeeze`, `contiguous` |
| **Math Ops** | Binary (`add`, `sub`, `mul`, `div` with N-D broadcast), unary (`neg`, `exp`, `log`, `abs`, `tanh`, `sigmoid`, `relu`, `silu`), scalar ops, reductions (`sum`, `mean`, `max`, `argmax_axis`), `softmax`, `log_softmax`, 1D/2D/batched N-D `matmul` |
| **Autograd** | Reverse-mode `Tape` + `GradStore` with `O(leaves)` weight-tying dedup, full VJPs for all ops above, `f64` central finite-difference grad-checker |
| **Layers & Losses** | `Linear` (biased, bias-free, tape-free `linear_eval`), `mse_loss`, `l1_loss`, `huber_loss`, `smooth_l1_loss`, fused N-D `cross_entropy_indices` |
| **Optimizers & I/O** | Multi-parameter `Sgd` (with momentum) & decoupled `AdamW` (`*_step_tape`), deterministic `SeededRandom`, atomic SHA-256 `BSPK` v1 checkpoints |

---

## 2. What BloodSpark Cannot Do Yet (vs. PyTorch)

- **No vision or sequence layers:** No `Conv2d`, `Conv1d`, `MaxPool2d`, `AvgPool2d`, `BatchNorm`, `LayerNorm`, `RMSNorm`, `Embedding`, `Dropout`, `RotaryEmbedding`, or Scaled Dot-Product Attention.
- **No dynamic indexing / shape-combining ops:** No `cat`, `stack`, `chunk`, `split`, `gather`, `scatter`, `index_select`, `where`, or boolean masking.
- **Missing math ops:** No `gelu`, `pow`, `sqrt`, `rsqrt`, `sin`/`cos` autograd, `clamp`, `triu`/`tril`, or `einsum`.
- **Single-threaded CPU only (`f32`/`f64`):** No multi-threaded CPU execution, no GPU backend (CUDA / Metal / Vulkan / WGSL), and no low-precision dtypes (`f16`, `bf16`, `int8`, `bool`).
- **No model-ecosystem interop:** No `safetensors`, ONNX, or GGUF loader/exporter yet (only BloodSpark's native `BSPK` v1 format).
- **No graph compiler / kernel fusion:** Eager execution only (aside from hand-fused `cross_entropy_indices` and `mse_loss`).

---

## 3. Where PyTorch & `candle` Beat BloodSpark Today (and Why)

We track every benchmarked op where BloodSpark is **not `#1`** alongside its exact measured gap and root cause (see [BENCHMARKS.md](./BENCHMARKS.md)):

| Op (`1T`) | BloodSpark | Fastest Rival | Root Cause | Planned Fix |
| :--- | ---: | ---: | :--- | :--- |
| `exp_262k` (`512×512`) | `513.7 µs` | PyTorch **`93.6 µs`** | PyTorch uses SLEEF AVX2 with in-register `f32x8 <-> i32x8` bitcast; BloodSpark currently rounds through a stack `[u8; 32]` buffer | Upstream Blood `std.simd` in-register bitcast & `ldexp` |
| `softmax_512` (`512×512`) | `627.8 µs` | PyTorch **`341.8 µs`** | Dominated by `exp` bitcast overhead above (already beats C, Rust, NumPy, `candle`) | Same `std.simd` bitcast unlocks `~2×` faster softmax |
| `transpose_contig_512` | `476.9 µs` | PyTorch **`249.4 µs`** | Generic strided copy causes L1 cache-line thrashing on 512×512 transpose | 2D cache-blocked tiled transpose fast-path (`16×16` tiles) |
| `add_contig_262k` | `101.9 µs` | C **`66.5 µs`** / PT **`73.5 µs`** | Shared-slab mutable slice aliasing / bounds checks inside `StoragePool` | Disjoint slab slice borrows (upstream `std.slice.split_at_mut`) |
| `matmul_512` (`512×512`) | `4,455 µs` | `candle` **`4,039 µs`** / PT **`4,250 µs`** | `6×16` FMA packs `B` into L1 (`8 KB`) but does not pack `A` panels or prefetch yet | Full BLIS `A`+`B` panel packing + software prefetch (`5–10%` gap) |
| `mlp_bwd_b64_h128` (`f64`) | `311.7 µs` | NumPy **`141.5 µs`** | Zero-copy `NT`/`TN` GEMM is implemented for `f32` only; `f64` backward still transposes | Port zero-copy `NT`/`TN` GEMM to `f64` + 1-pass `vjp_softmax` |
| Large matrices (`≥ 1024`) | `1T` only | Multi-core MKL / BLAS | Single-threaded CPU backend | Parallel `Backend` via Blood `PoolTasks` + `pkg/gpu` |

---

## 4. How We Plan to Fix It (Post-`v0.1` Milestones)

### `v0.2` — Performance Closure & Vision (`Conv2d` + CIFAR-10)
- **CPU kernel upgrades:** Full BLIS `A`-panel packing + `f64` zero-copy `NT`/`TN` GEMM, 2D tiled `transpose`, fused `Linear` GEMM+bias epilogue, 1-pass `vjp_softmax`, `2×` unrolled `AdamW`.
- **Core ops & vision layers:** `cat`, `stack`, `pad`, `im2col`/direct `Conv2d`, `MaxPool2d`, `BatchNorm2d`, `Dropout`, and a pure-Blood **CIFAR-10 CNN** proof.
- **Upstream Blood contributions:** Submit clean issues/PRs to `anomalyco/blood` for `f32x8 <-> i32x8` in-register bitcast, `std.slice.split_at_mut`, and `Vec.resize_uninit`.

### `v0.3` — Transformers & Model Interop
- **Sequence primitives:** `Embedding`, `LayerNorm` / `RMSNorm`, `GELU`, causal masking, and Scaled Dot-Product Attention (with Flash-style tiled CPU attention).
- **Proof:** Small pure-Blood GPT-style character/BPE language model trained & sampled with `0` heap allocs/step.
- **Interop:** Native `safetensors` reader/writer (zero-copy `mmap` where supported) so BloodSpark can load Hugging Face weights directly.

### `v0.4` — Multi-Core CPU, GPU Backend & Low Precision
- **Multi-threaded CPU backend:** Plug into Blood's `PoolTasks` behind the existing `Backend` seam for parallel GEMM, batched ops, and large-batch training.
- **GPU backend:** Explore Blood's first-party `pkg/gpu` (WGSL/Metal/Vulkan host primitives) behind the same `Tensor` / `Backend` boundary.
- **Low-precision dtypes:** `f16` / `bf16` storage & mixed-precision training, plus `int8` inference quantization.

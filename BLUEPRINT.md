# BloodSpark — Blueprint (`v0.1` + Post-`v0.1` Horizon)

Interactive pan/zoom view: [BLUEPRINT.html](./BLUEPRINT.html)

> **Legend:** 🟢 `locked` · 🟡 `active` · ⚪ `pending` · 🟣 dashed `-.->` `parked` (post-`v0.1` `?` expansions & milestone signposts)
> **Test Tags (`AGENTS.md`):** `T1` Compile/PL · `T2` Golden Oracle · `T3` `pkg/verify` Property/Grad-Check · `T4` Seam & Regression

```mermaid
flowchart LR
  %% ===== Styles =====
  classDef locked fill:#1b4332,stroke:#52b788,color:#d8f3dc,stroke-width:2px;
  classDef active fill:#5c3d00,stroke:#ffb703,color:#fff3b0,stroke-width:2px;
  classDef pending fill:#2b2d42,stroke:#8d99ae,color:#edf2f4,stroke-width:1.5px;
  classDef parked fill:#2d1e40,stroke:#b388eb,color:#ede7f6,stroke-width:1.5px,stroke-dasharray: 5 5;

  %% ===== ARC 0: Blood Onboarding, Pillars Lab & Feasibility =====
  A0["Arc 0: Blood Onboarding, Pillars Lab & Feasibility"]

  A0 --> G0_1["G0.1: Toolchain & Docs"]
  G0_1 --> S0_1_1["S0.1.1: Verify Linux prereqs (AVX2, glibc, Clang 16+) & install Blood"]
  G0_1 --> S0_1_2["S0.1.2: Pull blood guide + official SKILL.md & verify hello/test CLI"]
  G0_1 --> S0_1_3["S0.1.3: [Test] Seam + Regression (T1 toolchain smoke)"]

  A0 --> G0_2["G0.2: [Learn] Blood Pillars Lab"]
  G0_2 --> S0_2_1["S0.2.1: [Learn] Ownership without lifetimes + Arena allocation/drop"]
  G0_2 --> S0_2_2["S0.2.2: [Learn] Typed effects (needs Rng, needs Fs, fails)"]
  G0_2 --> S0_2_3["S0.2.3: [Learn] Refinement types + pkg/verify property checks"]
  G0_2 --> S0_2_4["S0.2.4: [Test] Seam + Regression (T1/T3 lab verification)"]

  A0 --> G0_3["G0.3: [Bench] MatMul Feasibility Go/No-Go"]
  G0_3 --> S0_3_1["S0.3.1: [Bench] Tight f32 MatMul (--opt 3 --lto full) vs. C/Rust/NumPy/PyTorch"]
  G0_3 --> S0_3_2["S0.3.2: [Test] Seam + Regression (T2 parity + Go/No-Go receipt)"]

  %% ===== ARC 1: Core N-D Tensor Engine =====
  A1["Arc 1: Core N-D Tensor Engine (v0.1)"]
  A1 --> G1_0["G1.0: [Learn] Strided Tensor Internals Primer (conceptual)"]
  A1 --> G1_1["G1.1: Unified N-D Strided Tensor & Storage Seam (f32 + f64, zero-copy views)"]
  G1_1 --> S1_1_1["S1.1.1: Layout core (contiguous shape, strides, flat_index)"]
  G1_1 --> S1_1_2["S1.1.2: Layout zero-copy views (transpose, slice, broadcast_to, view)"]
  G1_1 --> S1_1_3["S1.1.3: Flat-slab StoragePool (f32/f64) + Tensor constructors"]
  G1_1 --> S1_1_4["S1.1.4: Tensor views + contiguous()/reshape() materialization"]
  S1_1_4 -.-> U1_1_4["Upgrade: Direct-slab tensor_randn (zero temp Vec via pool_alloc_uninit)"]
  S1_1_4 -.-> U1_1_4b["Upgrade: 2D cache-blocked tiled transpose fast-path in contiguous() (beat PT 249us)"]
  S1_1_4 -.-> U1_1_4c["Upgrade: SIMD/memcpy bulk copy & splat in contiguous() (beat NP 20.4us / PT 32.7us)"]
  G1_1 --> S1_1_4b["S1.1.4b: [Bench] 4-way contiguous() (512x512 transpose/slice/bcast + pool reset)"]
  G1_1 --> S1_1_5["S1.1.5: [Test] Seam + Regression (T1-T4 NumPy parity + pkg/verify)"]
  A1 --> G1_2["G1.2: CPU Backend & Core Ops (elemwise, reductions, activations, tiled matmul)"]
  G1_2 --> S1_2_1["S1.2.1: Backend seam + Binary elemwise (add/sub/mul/div) + N-D broadcast + [Bench]"]
  S1_2_1 -.-> U1_2_1["Upgrade: Noalias/split-slab SIMD add & bias-add (beat Rust 74.7us / PT 37.1us)"]
  G1_2 --> S1_2_2["S1.2.2: Unary & scalar ops (neg/abs/sqrt/exp/log/add_s/mul_s) + [Bench]"]
  S1_2_2 -.-> U1_2_2["Upgrade: 8-wide SIMD polynomial exp/ln (beat PT SLEEF 91.1us, blocked on UPR3)"]
  G1_2 --> S1_2_3["S1.2.3: Reductions (sum/mean/max: full + axis + keepdim) + [Bench]"]
  S1_2_3 -.-> U1_2_3["Upgrade: SIMD sum_axis0 tuning (beat PT 25.2us; already beats C 1.21x, NP 2.40x)"]
  G1_2 --> S1_2_4["S1.2.4: Activations & stable softmax (relu/sigmoid/tanh/silu/softmax/log_softmax) + [Bench]"]
  S1_2_4 -.-> U1_2_4["Upgrade: SIMD softmax via SIMD exp + relu unroll (beat PT 330us / 41.8us)"]
  G1_2 --> S1_2_5["S1.2.5: MatMul (2D + batched N-D GEMM with std.simd f32x8/f64x4 FMA) + [Bench]"]
  S1_2_5 -.-> U1_2_5["Upgrade: BLIS B-panel packing + 6x16 FMA micro-kernel (close 2.1x gap to PT MKL 4.19ms)"]
  G1_2 --> S1_2_6["S1.2.6: [Test] Seam + Regression (T1-T4 2-layer MLP forward, 0-alloc, PyTorch parity)"]
  A1 --> G1_3["G1.3: [Test] NumPy Parity & pkg/verify Stress Suite (T1-T4)"]
  G1_3 --> S1_3_1["S1.3.1: [Test] PyTorch/NumPy Differential Golden Parity Suite (f32 + f64, N-D views + ops)"]
  G1_3 --> S1_3_2["S1.3.2: [Test] pkg/verify Stress & Adversarial Edge-Case Suite (250-trial laws + 100-step 0-alloc)"]
  G1_3 --> S1_3_3["S1.3.3: [Test] Arc 1 Closing Regression & Lock (check + lint + test --release)"]

  %% ===== ARC 2: Arena Reverse-Mode Autograd, nn, optim & io =====
  A2["Arc 2: Arena Autograd, nn, optim & io (v0.1)"]
  A2 --> G2_0["G2.0: [Learn] Reverse-Mode Autograd & Arena Tape Architecture Primer"]
  A2 --> G2_1["G2.1: Arena-Scoped Wengert Tape & Core VJPs (O(1) drop) + [Bench]"]
  G2_1 --> S2_1_1["S2.1.1: Arena Wengert Tape, Var, GradStore, sum_to_shape & Elemwise/Unary VJPs"]
  G2_1 --> S2_1_2["S2.1.2: Reduction (sum/mean/max) & Activation/Softmax VJPs"]
  S2_1_2 -.-> U2_1_2["Upgrade: Zero-copy stride-0 broadcast dout fast-path in direct-slab VJPs (relu/sigmoid/tanh/silu/abs)"]
  G2_1 --> S2_1_3["S2.1.3: MatMul (2D/N-D) & View VJPs + [Bench] 4-way Autograd"]
  S2_1_3 -.-> U2_1_3["Upgrade: Zero-copy transposed GEMM in vjp_matmul + BLIS packing (beat NP 53us / PT MKL 178us)"]
  G2_1 --> S2_1_4["S2.1.4: [Test] Seam + Regression (T1-T4 0-alloc MLP autograd & parity)"]
  A2 --> G2_2["G2.2: [Test] pkg/verify Differential Grad-Checker (f64 finite-diff, T3)"]
  G2_2 --> S2_2_1["S2.2.1: Reusable f64 Central Finite-Diff Grad-Checker + All-28-VJP pkg/verify Suite"]
  G2_2 --> S2_2_2["S2.2.2: [Test] G2.2 Closing Seam, Mutant-VJP Catch & Regression (T1-T4)"]
  A2 --> G2_3["G2.3: Minimal nn, Losses & Optimizers (Linear, MSE/CE, SGD/AdamW, needs Rng) + [Bench]"]
  G2_3 --> S2_3_1["S2.3.1: Losses (mse_loss, cross_entropy_loss, cross_entropy_indices)"]
  S2_3_1 -.-> U2_3_1["Upgrade: Fused gather-NLL cross_entropy_indices & fused mse_loss (avoid O(B*C) one-hot slab)"]
  G2_3 --> S2_3_2["S2.3.2: nn.Linear + Kaiming Uniform Init (needs Random) & LinearVars"]
  S2_3_2 -.-> U2_3_2["Upgrade: Fused Linear GEMM+bias epilogue & strict linear_from_tensors shape validation"]
  G2_3 --> S2_3_3["S2.3.3: Optimizers (in-place SIMD SGD + AdamW) + [Bench] 4-way Train Step"]
  S2_3_3 -.-> U2_3_3["Upgrade: Multi-param 2x-unrolled AdamW + wd==0 fast-path (beat NumPy 228us on B64 H128)"]
  G2_3 --> S2_3_4["S2.3.4: [Test] Seam + Regression (T1-T4 0-alloc 30-step MLP train & convergence)"]
  A2 --> G2_4["G2.4: Checkpoint io (needs Fs) + Arc 2 Closing Seam & Regression (T1-T4)"]
  G2_4 --> S2_4_1["S2.4.1: Binary Checkpoint io (BSPK v1, SHA-256 checksum, needs Fs, atomic write)"]
  S2_4_1 -.-> U2_4_1["Upgrade: Bulk byte-slice memcpy & Fs.mmap_ro zero-copy checkpoint reader"]
  G2_4 --> S2_4_2["S2.4.2: [Test] Arc 2 Closing Seam (Train->Save->Load->Resume bit-exact + T1-T4 Regression)"]

  %% ===== ARC 2.5: Pre-Launch Hardening & High-ROI Performance Sprint (Path A) =====
  A2_5["Arc 2.5: Pre-Launch Hardening & High-ROI Perf Sprint (Path A)"]
  A2_5 --> G2_5["G2.5: Correctness Traps, Arc 1<->2 Symmetry & Public API UX"]
  G2_5 --> S2_5_1["S2.5.1: Fix 3 Core Traps (tape_param leaf dedup, stateful SeededRandom, validated Linear + optional bias + linear_eval)"]
  G2_5 --> S2_5_2["S2.5.2: Arc 1<->2 Symmetry (var_permute, var_slice, argmax_axis, 1D matmul, N-D cross_entropy_indices)"]
  S2_5_2 -.-> U2_5_2["Upgrade: AVX2 8-wide index-tracking SIMD argmax for large-vocab C>=1024 logits"]
  G2_5 --> S2_5_3["S2.5.3: Unified Public Surface (lib.blood exports + multi-param Optimizer step/checkpoint helpers)"]
  G2_5 --> S2_5_4["S2.5.4: [Test] G2.5 Seam + Regression (T1-T4 weight-tied model + slice/permute gradcheck + eval)"]
  A2_5 --> G2_6["G2.6: [Bench] Top-3 High-ROI Performance Upgrades"]
  G2_6 --> S2_6_1["S2.6.1: [Bench] Pure-Blood AVX2 f32x8 exp + Fast softmax/log_softmax/sigmoid/silu (closes U1_2_2, U1_2_4)"]
  G2_6 --> S2_6_2["S2.6.2: [Bench] 4x Register-Unrolled Elemwise/Bias-Add + Fused Gather-NLL CE (closes U1_2_1, U2_3_1)"]
  G2_6 --> S2_6_3["S2.6.3: [Bench] Zero-Copy Transposed GEMM (nt/tn) + BLIS B-Panel Packing (closes U1_2_5, U2_1_3)"]
  G2_6 --> S2_6_4["S2.6.4: [Test] G2.6 Seam, Parity & Full 4-Way Scoreboard Refresh (T1-T4)"]
  G2_6 -.-> M_MIRAGE["📍 Milestone: Ready for Arc 3 MNIST Proofs & Soft Early Pre-Launch"]

  %% ===== ARC 3: End-to-End Proofs, Benchmarks & v0.1 Ship =====
  A3["Arc 3: End-to-End ML Proofs, Benchmarks & v0.1 Ship"]
  A3 --> G3_1["G3.1: Pure-Blood End-to-End ML Proofs (Regression + MNIST Classifier)"]
  A3 --> G3_2["G3.2: [Bench] Honest Benchmark Suite (vs. NumPy, PyTorch CPU, Rust candle)"]
  A3 --> G3_3["G3.3: [Deploy] v0.1 Release (README, MIT, public flip, awesome-blood PR)"]

  %% ===== ARC 4: Post-v0.1 Expansion Horizon (Parked / TBD) =====
  A4["Arc 4: [?] Post-v0.1 Expansion Horizon (TBD)"]
  A4 -.-> G4_1["G4.1: [?] Compute & Hardware (SIMD AVX2/NEON, Multi-thread CPU, GPU Vulkan/WebGPU/CUDA)"]
  A4 -.-> G4_2["G4.2: [?] Dtypes & Quantization (f16, bf16, i32/u8 indexing, int8/int4 quantized ops)"]
  A4 -.-> G4_3["G4.3: [?] Ops & Autograd Depth (einsum, cat/stack/pad, fancy indexing, linalg/FFT, higher-order grads)"]
  A4 -.-> G4_4["G4.4: [?] Modern DL Stack (Conv2d/Pool, LayerNorm/RMSNorm, Dropout, Embedding, Attention/Transformers)"]
  A4 -.-> G4_5["G4.5: [?] Graph, Compiler & Ecosystem (Lazy graph/fusion, static refinement shapes, DataLoader, safetensors/GGUF/ONNX)"]

  %% ===== UPGRADE: BLOOD PRs (Upstream anomalyco/blood Ideas) =====
  UPR["Upgrade: Blood PRs (Upstream anomalyco/blood)"]
  UPR -.-> UPR1["PR: std.slice.split_at_mut (zero-copy disjoint RO/RW borrows on single bump slab)"]
  UPR -.-> UPR2["PR: Vec.resize_uninit / extend_zeroed (avoid zero-fill push loop before overwrite)"]
  UPR -.-> UPR3["PR: std.simd f32x8<->i32x8 bitcast & ldexp (unblocks pure-Blood 8-wide SIMD exp/tanh)"]
  UPR -.-> UPR4["PR: Optimize std.f32.exp scalar polynomial (currently 1.62ms vs glibc expf 0.75ms)"]
  UPR -.-> UPR5["PR: Two-phase mut borrows for nested calls (var_relu(mut pool, mut tape, var_add(mut pool, mut tape, a, b)?))"]
  UPR -.-> UPR6["PR: Effect-polymorphic higher-order fn params (generic gradcheck(f) over arbitrary fails rows)"]
  UPR -.-> UPR7["PR: Named fails-row aliases (type TrainError = fails { ... }) to cut 16-variant fails boilerplate"]
  UPR -.-> UPR8["PR: std.f64.powi integer power helper & generic float/SIMD traits (avoid f32/f64 duplication)"]
  UPR -.-> UPR9["PR: errdefer (or catch { e => cleanup(); fail e }) for 1-line Arena rollback on any failure"]

  %% ===== Status Classes =====
  class A0,G0_1,S0_1_1,S0_1_2,S0_1_3,G0_2,S0_2_1,S0_2_2,S0_2_3,S0_2_4,G0_3,S0_3_1,S0_3_2,A1,G1_0,S1_1_1,S1_1_2,S1_1_3,S1_1_4,S1_1_4b,S1_1_5,G1_1,S1_2_1,S1_2_2,S1_2_3,S1_2_4,S1_2_5,S1_2_6,G1_2,S1_3_1,S1_3_2,S1_3_3,G1_3,G2_0,S2_1_1,S2_1_2,S2_1_3,S2_1_4,G2_1,S2_2_1,S2_2_2,G2_2,S2_3_1,S2_3_2,S2_3_3,S2_3_4,G2_3,S2_4_1,S2_4_2,G2_4,A2 locked;
  class S2_5_1,S2_5_2 locked;
  class A2_5,G2_5,S2_5_3 active;
  class S2_5_4,G2_6,S2_6_1,S2_6_2,S2_6_3,S2_6_4,A3,G3_1,G3_2,G3_3 pending;
  class U1_1_4,U1_1_4b,U1_1_4c,U1_2_1,U1_2_2,U1_2_3,U1_2_4,U1_2_5,U2_1_2,U2_1_3,U2_3_1,U2_3_2,U2_3_3,U2_4_1,U2_5_2,M_MIRAGE,A4,G4_1,G4_2,G4_3,G4_4,G4_5,UPR,UPR1,UPR2,UPR3,UPR4,UPR5,UPR6,UPR7,UPR8,UPR9 parked;
```

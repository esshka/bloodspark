# BloodSpark — Blueprint (`v0.1` + Post-`v0.1` Horizon)

Interactive pan/zoom view: [BLUEPRINT.html](./BLUEPRINT.html)

> **Legend:** `locked` (green) · `active` (amber) · `pending` (gray) · `blocked` (red) · `parked` (purple dashed) · `milestone` (cyan pill)
> **Test Tags (`AGENTS.md`):** `T1` Compile/PL · `T2` Golden Oracle · `T3` `pkg/verify` Property/Grad-Check · `T4` Seam & Regression

```mermaid
flowchart LR
  %% ===== Styles =====
  classDef locked fill:#1b4332,stroke:#52b788,color:#d8f3dc,stroke-width:2px;
  classDef active fill:#5c3d00,stroke:#ffb703,color:#fff3b0,stroke-width:2px;
  classDef pending fill:#2b2d42,stroke:#8d99ae,color:#edf2f4,stroke-width:1.5px;
  classDef blocked fill:#4a1d24,stroke:#e5686d,color:#ffe3e3,stroke-width:2px;
  classDef parked fill:#2d1e40,stroke:#b388eb,color:#ede7f6,stroke-width:1.5px,stroke-dasharray: 5 5;
  classDef milestone fill:#0c2d3e,stroke:#38bdf8,color:#e0f2fe,stroke-width:2.5px;

  %% ===== Arc 0: Blood Onboarding & Feasibility =====
  A0["Arc 0: Blood Onboarding & Feasibility"]
  A0 --> G0_1["G0.1: Toolchain & Docs"]
  G0_1 --> S0_1_1["S0.1.1: Linux prereqs & install Blood"]
  G0_1 --> S0_1_2["S0.1.2: Blood guide, SKILL.md & CLI check"]
  G0_1 --> S0_1_3["S0.1.3: [Test] Toolchain smoke (T1)"]

  A0 --> G0_2["G0.2: [Learn] Blood Pillars Lab"]
  G0_2 --> S0_2_1["S0.2.1: [Learn] Ownership & arena drop"]
  G0_2 --> S0_2_2["S0.2.2: [Learn] Typed effects (Rng, Fs, fails)"]
  G0_2 --> S0_2_3["S0.2.3: [Learn] Refinements & pkg/verify"]
  G0_2 --> S0_2_4["S0.2.4: [Test] Lab verification (T1/T3)"]

  A0 --> G0_3["G0.3: [Bench] MatMul Go/No-Go"]
  G0_3 --> S0_3_1["S0.3.1: [Bench] f32 MatMul vs C/Rust/NP/PT"]
  G0_3 --> S0_3_2["S0.3.2: [Test] Parity & Go/No-Go receipt (T2)"]

  %% ===== Arc 1: Core N-D Tensor Engine =====
  A1["Arc 1: Core N-D Tensor Engine (v0.1)"]
  A1 --> G1_0["G1.0: [Learn] Strided Tensor Internals Primer"]

  A1 --> G1_1["G1.1: Strided Tensor & StoragePool (f32/f64)"]
  G1_1 --> S1_1_1["S1.1.1: Layout core (shape, strides, index)"]
  G1_1 --> S1_1_2["S1.1.2: Zero-copy views (transpose, slice, bcast)"]
  G1_1 --> S1_1_3["S1.1.3: Flat-slab StoragePool & constructors"]
  G1_1 --> S1_1_4["S1.1.4: Tensor views & contiguous()/reshape()"]
  S1_1_4 -.-> U1_1_4["Upgrade: Direct-slab tensor_randn"]
  UPR2["Blood PR: Vec.resize_uninit / extend_zeroed"] -.->|unblocks| U1_1_4
  S1_1_4 -.-> U1_1_4b["Upgrade: Cache-blocked 2D tiled transpose"]
  S1_1_4 -.-> U1_1_4c["Upgrade: SIMD/memcpy bulk copy & splat"]
  G1_1 --> S1_1_4b["S1.1.4b: [Bench] 4-way contiguous() & pool reset"]
  G1_1 --> S1_1_5["S1.1.5: [Test] Seam & NumPy parity (T1-T4)"]

  A1 --> G1_2["G1.2: CPU Backend & Core Ops"]
  G1_2 --> S1_2_1["S1.2.1: Binary elemwise + N-D broadcast + [Bench]"]
  S1_2_1 -.-> U1_2_1["Upgrade: 4x unrolled / split-slab SIMD add/bias"]
  S1_2_1 -.-> UPR1["Blood PR: std.slice.split_at_mut"]
  G1_2 --> S1_2_2["S1.2.2: Unary & scalar ops + [Bench]"]
  S1_2_2 -.-> U1_2_2["Upgrade: 8-wide AVX2 f32x8 polynomial exp"]
  S1_2_2 -.-> UPR3["Blood PR: f32x8<->i32x8 in-reg bitcast & ldexp"]
  S1_2_2 -.-> UPR4["Blood PR: Optimize std.f32.exp scalar poly"]
  G1_2 --> S1_2_3["S1.2.3: Reductions (sum/mean/max) + [Bench]"]
  S1_2_3 -.-> U1_2_3["Upgrade: SIMD sum_axis0 tuning"]
  G1_2 --> S1_2_4["S1.2.4: Activations & stable softmax + [Bench]"]
  S1_2_4 -.-> U1_2_4["Upgrade: SIMD softmax & relu unroll"]
  U1_2_2 --> U1_2_4
  G1_2 --> S1_2_5["S1.2.5: 2D + batched N-D GEMM (SIMD) + [Bench]"]
  S1_2_5 -.-> U1_2_5["Upgrade: BLIS B-panel packing + 6x16 FMA"]
  G1_2 --> S1_2_6["S1.2.6: [Test] 2-layer MLP forward parity (T1-T4)"]

  A1 --> G1_3["G1.3: [Test] Parity & pkg/verify Stress Suite"]
  G1_3 --> S1_3_1["S1.3.1: [Test] PT/NP differential golden suite"]
  G1_3 --> S1_3_2["S1.3.2: [Test] pkg/verify 250-trial & 0-alloc stress"]
  G1_3 --> S1_3_3["S1.3.3: [Test] Arc 1 closing regression & lock"]
  G1_3 --> MS1(["MS1: Arc 1 Milestone + Sweep"])

  %% ===== Arc 2: Arena Autograd, nn, optim, io & Hardening =====
  A2["Arc 2: Arena Autograd, nn, optim & Hardening (v0.1)"]
  A2 --> G2_0["G2.0: [Learn] Reverse-Mode Autograd Primer"]

  A2 --> G2_1["G2.1: Arena Wengert Tape & VJPs + [Bench]"]
  G2_1 --> S2_1_1["S2.1.1: Wengert Tape, GradStore & elemwise VJPs"]
  S2_1_1 -.-> UPR5["Blood PR: Two-phase mut borrows for nested calls"]
  G2_1 --> S2_1_2["S2.1.2: Reduction, activation & softmax VJPs"]
  S2_1_2 -.-> U2_1_2["Upgrade: Fused 1-pass SIMD softmax/log_softmax VJP"]
  G2_1 --> S2_1_3["S2.1.3: Batched MatMul & zero-copy view VJPs"]
  S2_1_3 -.-> U2_1_3["Upgrade: Zero-copy transposed GEMM (nt/tn) in VJP"]
  G2_1 --> S2_1_4["S2.1.4: [Bench] + [Test] 2-layer MLP fwd+bwd (T1-T4)"]

  A2 --> G2_2["G2.2: [Test] f64 Finite-Diff Grad-Checker (T3)"]
  G2_2 --> S2_2_1["S2.2.1: Reusable f64 central finite-diff harness"]
  S2_2_1 -.-> UPR6["Blood PR: Effect-polymorphic fn params"]
  S2_2_1 -.-> UPR7["Blood PR: Named fails-row aliases"]
  G2_2 --> S2_2_2["S2.2.2: [Test] Exhaustive 29-op pkg/verify grad-checks"]

  A2 --> G2_3["G2.3: nn, Losses & SGD/AdamW (needs Rng) + [Bench]"]
  G2_3 --> S2_3_1["S2.3.1: MSE & Cross-Entropy losses"]
  S2_3_1 -.-> U2_3_1["Upgrade: Fused gather-NLL CE & 1-pass MSE"]
  G2_3 --> S2_3_2["S2.3.2: nn.Linear + Kaiming Uniform (needs Rng)"]
  S2_3_2 -.-> U2_3_2["Upgrade: Fused Linear GEMM + bias epilogue"]
  G2_3 --> S2_3_3["S2.3.3: In-place SIMD SGD & AdamW + [Bench]"]
  S2_3_3 -.-> U2_3_3["Upgrade: 2x-unrolled AdamW + wd==0 fast-path"]
  S2_3_3 -.-> UPR8["Blood PR: std.f64.powi & generic float/SIMD traits"]
  G2_3 --> S2_3_4["S2.3.4: [Test] 0-alloc 30-step MLP train seam (T1-T4)"]

  A2 --> G2_4["G2.4: Checkpoint io (needs Fs) & Arc 2 Regression"]
  G2_4 --> S2_4_1["S2.4.1: Binary BSPK v1 + SHA-256 + atomic Fs"]
  S2_4_1 -.-> U2_4_1["Upgrade: Bulk byte-slice memcpy & Fs.mmap_ro"]
  S2_4_1 -.-> UPR9["Blood PR: errdefer / wildcard fail rethrow"]
  G2_4 --> S2_4_2["S2.4.2: [Test] Train->Save->Load->Resume bit-exact"]
  G2_4 --> MS2(["MS2: Arc 2 Milestone + Sweep"])

  A2 --> G2_5["G2.5: Correctness Traps, Symmetry & Public UX"]
  G2_5 --> S2_5_1["S2.5.1: Leaf dedup, SeededRandom & no-bias/eval Linear"]
  G2_5 --> S2_5_2["S2.5.2: var_permute, var_slice, argmax, 1D matmul & CE"]
  S2_5_2 -.-> U2_5_2["Upgrade: AVX2 8-wide index-tracking argmax (C>=1024)"]
  G2_5 --> S2_5_3["S2.5.3: Flat lib.blood surface & multi-param AdamW/Sgd"]
  S2_5_3 -.-> UPR10["Blood PR: pub use re-exports & type aliases"]
  G2_5 --> S2_5_4["S2.5.4: [Test] G2.5 weight-tied seq + flat-API seam"]

  A2 --> G2_6["G2.6: [Bench] Mirage MLP Retrain Baseline"]
  G2_6 --> S2_6_1["S2.6.1: L1/Huber losses & Mirage BSPK data export"]
  G2_6 --> S2_6_2["S2.6.2: [Bench] SkyNet/CloudNet/TerrainNet vs PyTorch"]
  G2_6 --> S2_6_3["S2.6.3: [Test] Mirage checkpoint & parity seam (T1-T4)"]

  A2 --> G2_7["G2.7: [Bench] Top-3 High-ROI Performance Upgrades"]
  G2_7 --> S2_7_1["S2.7.1: [Bench] AVX2 f32x8 exp + fast softmax/silu"]
  G2_7 --> S2_7_2["S2.7.2: [Bench] 4x unrolled elemwise/bias + fused CE"]
  G2_7 --> S2_7_3["S2.7.3: [Bench] Zero-copy GEMM (nt/tn) + BLIS B-pack"]
  G2_7 --> S2_7_4["S2.7.4: [Test] G2.7 parity, Mirage re-bench & scoreboard"]
  G2_7 --> MS3(["MS3: Pre-Launch Perf Milestone + Sweep"])

  %% ===== Arc 3: End-to-End Proofs, Benchmarks & v0.1 Ship =====
  A3["Arc 3: End-to-End Proofs & v0.1 Ship"]
  A3 --> G3_1["G3.1: Pure-Blood Regression & MNIST Proofs"]
  G3_1 --> S3_1_1["S3.1.1: Pure-Blood regression proof (linear + nonlinear)"]
  G3_1 --> S3_1_2["S3.1.2: Pure-Blood MNIST MLP training, save & eval"]
  G3_1 --> S3_1_3["S3.1.3: [Test] G3.1 seam, deterministic replay & regression"]
  A3 --> G3_2["G3.2: [Bench] Suite vs NumPy, PyTorch, candle"]
  G3_2 --> S3_2_1["S3.2.1: [Bench] Rust candle harness & 5-way micro/MLP"]
  G3_2 --> S3_2_2["S3.2.2: [Bench] 4-way MNIST (Blood/PT/candle/NumPy)"]
  G3_2 --> S3_2_3["S3.2.3: [Test] Final BENCHMARKS.md & repro gate"]
  A3 --> G3_3["G3.3: [Deploy] v0.1 Release (README, MIT, public)"]
  G3_3 --> S3_3_1["S3.3.1: bloodspark-maintenance skill & verify_release.sh"]
  G3_3 --> S3_3_2["S3.3.2: Public README, AGENTS, LICENSE, CI & repo hygiene"]
  G3_3 --> S3_3_3["S3.3.3: [Deploy] GitHub repo, v0.1.0 tag, release & issues"]
  G3_3 --> MS4(["MS4: v0.1 Release Milestone + Sweep"])
  G3_3 -.-> N1["Next?: Conv2d & CIFAR-10 CNN"]
  G3_3 -.-> N2["Next?: Small Transformer (LayerNorm + Attention)"]
  G3_3 -.-> N3["Next?: Multi-thread CPU & GPU backend"]
  G3_3 -.-> N4["Next?: f16/bf16 & int8 quantization"]
  G3_3 -.-> N5["Next?: Lazy graph fusion & safetensors/GGUF"]

  %% ===== Status Classes =====
  class A0,G0_1,S0_1_1,S0_1_2,S0_1_3,G0_2,S0_2_1,S0_2_2,S0_2_3,S0_2_4,G0_3,S0_3_1,S0_3_2,A1,G1_0,S1_1_1,S1_1_2,S1_1_3,S1_1_4,S1_1_4b,S1_1_5,G1_1,S1_2_1,S1_2_2,S1_2_3,S1_2_4,S1_2_5,S1_2_6,G1_2,S1_3_1,S1_3_2,S1_3_3,G1_3,MS1,G2_0,G2_1,S2_1_1,S2_1_2,S2_1_3,S2_1_4,G2_2,S2_2_1,S2_2_2,G2_3,S2_3_1,S2_3_2,S2_3_3,S2_3_4,G2_4,S2_4_1,S2_4_2,MS2,G2_5,S2_5_1,S2_5_2,S2_5_3,S2_5_4,G2_6,S2_6_1,S2_6_2,S2_6_3,S2_7_1,S2_7_2,S2_7_3,S2_7_4,G2_7,A2,MS3,U2_3_1,S3_1_1,S3_1_2,S3_1_3,G3_1,S3_2_1,S3_2_2,S3_2_3,G3_2,S3_3_1 locked;
  class A3,G3_3,S3_3_2 active;
  class S3_3_3 pending;
  class MS4 milestone;
  class U1_1_4 blocked;
  class U1_1_4b,U1_1_4c,U1_2_1,U1_2_2,U1_2_3,U1_2_4,U1_2_5,U2_1_2,U2_1_3,U2_3_2,U2_3_3,U2_4_1,U2_5_2,UPR1,UPR2,UPR3,UPR4,UPR5,UPR6,UPR7,UPR8,UPR9,UPR10,N1,N2,N3,N4,N5 parked;
```

## Parked Upgrades & Benchmark Targets

| Node | Status | Target / Context | Scheduled / Blocker |
| :--- | :--- | :--- | :--- |
| `U1_2_2` | `partial -> UPR3` | 8-wide `f32x8` poly `exp` cut `1,621 -> 512.85 µs` (`3.16×`, beats C/Rust); closing to PyTorch `92.6 µs` awaits in-reg bitcast | `UPR3` |
| `U1_2_4` | `partial -> UPR3` | `4×` `relu` hit `38.24 µs` (🏆 #1); SIMD `softmax` cut `1,836 -> 627.8 µs` (`2.93×`, beats C/Rust/NumPy), remaining gap to PT `341.8 µs` is `exp` bitcast (`UPR3`) | `UPR3` |
| `U1_2_1` | `partial -> UPR1` | `4×` unrolled `add_contig_262k` (`94.2 µs` vs `candle` `86.1 µs`, C `66.5 µs`, PT `73.5 µs`); remaining gap suspected shared-slab aliasing/bounds checks (`UPR1`) or 1 MB cache-set conflict | `UPR1` |
| `U2_3_1` | `locked (S2.7.2)` | Fused gather-NLL `cross_entropy_indices` (0 one-hot slab, 1 tape node, 0-exp bwd) & 1-pass SIMD `mse_loss` (`mlp_train_b32_h64` `84.24 -> 80.14 µs` 🏆 #1) | `S2.7.2` |
| `U1_2_5` | `deferred (post-v0.1)` | `6×16` FMA + L1 `B`-pack cut `matmul_512` `8,575 -> 4,455 µs` (`1.92×`, within 5% of PT MKL `4,250 µs` and `9–13%` of `candle` `gemm`: `10.27` vs `8.89 µs` on `64`, `567` vs `513 µs` on `256`, `4,524` vs `4,039 µs` on `512`); closing gap needs `A`-panel packing + prefetch | `Arc 4` |
| `U2_1_3` | `deferred (post-v0.1)` | Zero-copy `f32` `NT`/`TN` made `mlp_train_b32_h64` (`36.86 µs` 🏆 #1) & `mlp_train_b64_h128` (`176.87 µs` 🏆 #1); `mlp_bwd_b64_h128` (`311.7 µs` vs NP `141.5 µs`) still needs `f64` `NT`/`TN` + `U2_1_2` | `Arc 4` |
| `U1_1_4` | `blocked (post-v0.1)` | Direct-slab `tensor_randn` (zero temp `Vec` via `pool_alloc_uninit`) | `UPR2` (`Vec.resize_uninit`) |
| `U1_1_4b` | `deferred (post-v0.1)` | 2D cache-blocked tiled transpose fast-path in `contiguous()` — beat PyTorch `249 µs` | `Arc 4` |
| `U1_1_4c` | `deferred (post-v0.1)` | SIMD/memcpy bulk copy & splat in `contiguous()` — beat NumPy `20.4 µs` / PyTorch `32.7 µs` | `Arc 4` |
| `U1_2_3` | `deferred (post-v0.1)` | SIMD `sum_axis0` tuning — beat PyTorch `25.2 µs` (already beats C `1.21×`, NumPy `2.40×`) | `Arc 4` |
| `U2_1_2` | `deferred (post-v0.1)` | Fused 1-pass SIMD `vjp_softmax` / `vjp_log_softmax` (`dy - sum(dy) * p`, 0 temp slab allocs) | `Arc 4` |
| `U2_3_2` | `deferred (post-v0.1)` | Fused `Linear` GEMM + bias epilogue (removes 1 `M×N` pass per Linear layer) | `Arc 4` |
| `U2_3_3` | `deferred (post-v0.1)` | `2×`-unrolled `AdamW` kernel + `weight_decay == 0.0` fast-path | `Arc 4` |
| `U2_4_1` | `deferred (post-v0.1)` | Bulk byte-slice memcpy & `Fs.mmap_ro` zero-copy `BSPK` checkpoint reader | `Arc 4` |
| `U2_5_2` | `deferred (post-v0.1)` | AVX2 8-wide index-tracking SIMD `argmax_axis` for large-vocab (`C >= 1024`) logits | `Arc 4` |

## Upstream Blood PRs (`anomalyco/blood`)

| Node | Discovered In | Proposal |
| :--- | :--- | :--- |
| `UPR1` | `S1.2.1` | `std.slice.split_at_mut` for disjoint `StoragePool` slab borrows |
| `UPR2` | `S1.1.4` | `Vec.resize_uninit` / `extend_zeroed` (unblocks `U1_1_4`) |
| `UPR3` | `S1.2.2` | `std.simd` `f32x8 <-> i32x8` in-register bitcast & `ldexp` |
| `UPR4` | `S1.2.2` | Optimize `std.f32.exp` scalar polynomial |
| `UPR5` | `S2.1.1` | Two-phase `mut` borrows for nested call arguments |
| `UPR6` | `S2.2.1` | Effect-polymorphic higher-order `fn` parameters |
| `UPR7` | `S2.2.1` | Named `fails`-row aliases |
| `UPR8` | `S2.3.3` | `std.f64.powi` & generic float/SIMD traits |
| `UPR9` | `S2.4.1` | `errdefer` / wildcard `fail` rethrow for 1-line Arena rollback |
| `UPR10` | `S2.5.3` | `pub use` namespace re-exports & unconstrained `type Foo = Bar` aliases |

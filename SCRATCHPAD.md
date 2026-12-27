# BloodSpark — Scratchpad

## Mission & Identity
- **Name:** `bloodspark` — a standalone, general-purpose pure-Blood (`anomalyco/blood`) **Tensor + Arena-Scoped Reverse-Mode Autograd & Deep Learning library** (in the `Torch` → `PyTorch` → `Burn` → `Candle` → `bloodspark` lineage).
- **Why now:** Wide-open ecosystem white space on `hashgraph-online/awesome-blood` (zero tensor, ndarray, or autograd libraries as of Dec 2026) + genuine Blood-native PL advantages:
  - **Arena-scoped reverse-mode autograd tape:** $O(1)$ drop per training step, zero GC/refcount overhead.
  - **Refinement-typed invariants + `pkg/verify` differential grad-checks:** Automatic property/fuzz verification of analytic backward passes against finite differences.
  - **Explicit typed effects (`needs Rng`, `needs Fs`, `fails`):** Compiler-enforced pure tensor math, deterministic seeded training, zero-mock checkpoint tests.
  - **Honest reproducible benchmarks:** Blood vs. NumPy, PyTorch, and Rust (`candle`), disclosing both wins and losses.
- **Not a Mirage sub-project:** This repo and chat are 100% about building `bloodspark` as a real, general-purpose ML library that goes far beyond small MLPs. Mirage is only a single milestone marker on the blueprint indicating the point where `bloodspark` is capable enough to test an external MLP workload if/when desired.

## Scoping & Design Philosophy (Dec 26, 2026)
- **Tight `v0.1` first, "infinite scope" mapped on `BLUEPRINT.md`:** Lock a real, end-to-end `v0.1` CPU-first library with clean seams (`Storage`/`DType`, `Backend`), while parking post-`v0.1` expansions as `?` / `Upgrade` tracks on `BLUEPRINT.md` so the natural next step is always visible.
- **First time building an ML library at this scale:** Discuss tradeoffs from first principles before locking decisions, and bake explicit **`[Learn]` Primer Slices** into `BLUEPRINT.md` before building each major subsystem.
- **Proposed `v0.1` architecture (under discussion):**
  - **Dtypes:** Extensible `Storage`/`DType` seam (`f32` default + `f64` for high-precision finite-difference grad-checks in `v0.1`; `f16`/`bf16`/`i32`/`int4` parked as `?` upgrades).
  - **Rank generality:** Unified N-D strided `Tensor` (`data + shape + strides + offset`) with 2D refinement/helper ergonomics on top rather than a separate duplicate `Matrix2D` class.
  - **Arc 0 mandatory first:** Install `anomalyco/blood`, run hands-on Pillars Lab, and run a MatMul Go/No-Go feasibility benchmark (`--opt=2` vs. NumPy) before building the library.

## Testing Strategy (4-Layer Pyramid, Dec 26, 2026)
1. **Compile-time & Blood PL guarantees:** Ownership/`Arena` discipline, explicit `needs Rng` / `needs Fs` / `fails` effects (pure math enforced by compiler), and refinement-type shape/rank invariants.
2. **Deterministic golden oracle tests:** Fixed-seed NumPy/PyTorch reference vectors (forward outputs + backward gradients) checked to tight tolerance (`1e-5` `f32`, `1e-12` `f64`), plus 100% deterministic seeded runs via `needs Rng`.
3. **Self-proving `pkg/verify` property & differential grad-checking:** Finite-difference gradient checks in `f64` against analytic VJPs + algebraic/layout invariants (`transpose(transpose(x)) == x`, non-contiguous views, stride-0 broadcasts, scalar edge cases).
4. **Gate seam & end-to-end regression tests:** Real wired modules (no mocks) — forward → `Arena` tape → backward → optimizer step → `needs Fs` checkpoint save/reload, plus full repo regression before locking any Gate.

## Blueprint & Repo Rule Preferences (Dec 26, 2026)
- **Post-`v0.1` horizon on `BLUEPRINT.md`:** Group everything intentionally deferred beyond `v0.1` into one clean parked `Arc 4: [?] Post-v0.1 Expansion Horizon` (purple dashed nodes, 5 expansion buckets) to unpack into full Arcs after `v0.1` locks—keeps `v0.1` Arcs 0–3 uncluttered.
- **`T1–T4` Testing Pyramid in `AGENTS.md`:** Codify the 4-layer testing pyramid (`T1` Compile/PL, `T2` Golden Oracle, `T3` `pkg/verify` Property/Grad-Check, `T4` Seam & Regression) directly in `bloodspark/AGENTS.md` as repo-wide rules; apply `T1–T3` inside each feature Slice (TDD) and run a closing `[Test] Seam + Regression (T1–T4)` Slice at the end of every Gate.

## AGENTS.md Framing Feedback (Dec 26, 2026)
- **Broad, timeless identity:** Don't describe `bloodspark` in `AGENTS.md` as a narrow `v0.1` "N-D Tensor + Arena-Scoped Autograd" widget—frame it as a **general-purpose pure-Blood Machine Learning & Tensor Computing framework** (the full long-term vision).
- **Architecture seams in `AGENTS.md`:** Discussing keeping the load-bearing seams (`Storage`, unified N-D `Tensor`, `Backend`) in `AGENTS.md` as timeless anti-footgun guardrails (not `v0.1`-scoped notes), while keeping `v0.1` task scope strictly in `BLUEPRINT.md`.

## Gate 0.1 Execution (Dec 26, 2026)
- **Prereqs verified:** `x86_64`, `avx2` + `bmi2` (`x86-64-v3`), `glibc 2.44`, `clang 23.1.5`.
- **Toolchain installed:** `blood 0.0.23` (`#304e45c1`, store vintage `#ce5d0f30`) at `~/.blood/bin/blood`; official skill bundled at `~/.blood/toolchains/v0.0.23/share/skill/SKILL.md`.
- **Package scaffolded:** `package.blood`, `lib.blood`, `.gitignore`, `.gitattributes`; `AGENTS.md` updated with timeless framing + exact Blood CLI commands.
- **Global rule updated:** `/home/gl00m/.omp/agent/RULES.md` `FILES` footer now links `BLUEPRINT.md` instead of `BLUEPRINT.html`.
- **Status:** `G0.1` (`S0.1.1`–`S0.1.3`) **LOCKED** (0 bugs/glitches; `check`, `lint`, `test`, `test --release` all green in `2.66s`).
- **Next chat entry point:** **`A0 → G0.2 → S0.2.1`** (`[Learn] Ownership without lifetimes + Arena allocation/drop`).

## Learning Context (Dec 26, 2026)
- **Anchor from PyTorch/ML first:** User has solid ML/tensor/PyTorch intuition, and is learning systems-level memory concepts (ownership, read/mut borrows, `move`, `view`, lifetimes/origins, `Arena` allocation) from first principles in `G0.2`. Always ground systems concepts in Python/PyTorch contrasts before writing Blood code.
- **High-level control & interview-ready clarity:** Never just summarize "tests passed with output X"—explicitly walk through *what* each test/experiment actually does (inputs, logic, what it proves, and why we chose it) so the user keeps full architectural control and can explain every piece cleanly.

## Gate 0.2 Execution (Dec 26, 2026)
- **`S0.2.1` LOCKED (`lab/pillars_ownership_tests.blood`):** Verified read/mut borrows, `move`, lifetime-free `[f32]` views (`@budget(max_heap_allocs: 0, max_buffer_copies: 0)`), 50-step `provide { std.mem.Arena }` scratch-buffer loop (`heap_allocs=0, heap_bytes=0, buffer_copies=0`), and 3 negative compile-time checks (`live_view`, `view_escapes`, `region_escape_return`). Also noted `std.arena.Arena<Id, T>` as a candidate for Arc 2 Wengert tape storage.
- **`S0.2.2` LOCKED (`lab/pillars_effects_tests.blood`):** Verified `fails { ShapeMismatch }`, scoped `SeededRandom(seed)` via `needs { std.sys.Random }` (bit-identical runs), `needs { std.sys.Fs }` binary `f32` checkpoint round-trip, and negative compile checks (`service_wiring`, `unhandled_failure`).
- **`S0.2.3` LOCKED (`lab/pillars_verify_tests.blood` + `benchmarks/`):** Verified `type Dim = u64 where self >= 1` (compile-time `contract_violation_static` on `0`), `requires`/`ensures`, `pkg/verify` 200-trial commutativity + 250-trial `f64` differential grad-check (`max_err=2.44e-7`, buggy mutant caught). Stood up self-contained `benchmarks/.venv` (`numpy 2.5.5`, `torch 2.16.0+cpu`), compact `BENCHMARKS.md` with clickable `Source` column, and 1-to-1 Blood-max flags (`--opt 3 --lto full` / `-flto=full -ffp-contract=off` / `-C lto=fat`): Blood `0.72×–0.87×` of C/Rust, `4.8×–19.0×` faster than PyTorch CPU (`1T`).
- **`S0.2.4` & `G0.2` LOCKED (`lab/pillars_seam_tests.blood`):** Wired all 3 pillars end-to-end (`Dim` + `needs Random` + `Arena` 0-alloc train + `needs Fs` round-trip + 50-trial `pkg/verify` determinism/loss-drop). Full finish gate (`blood check && blood lint && blood test --release`): 11/11 passed, 0 lint findings. Entering **`G0.3` (`[Bench] MatMul Feasibility Go/No-Go`)**.

## Gate 0.3 Feasibility Findings (Dec 26, 2026)
- **Feasibility GO proved (`S0.3.1`):** 32×32 tiled `ikj` `f32` GEMM in Blood (`--opt 3 --lto full`) beat safe Rust on all 3 sizes (`64×64`: `335 µs` vs `340 µs`; `256×256`: `13.31 ms` vs `16.03 ms`; `512×512`: `107.05 ms` vs `128.18 ms` — `1.20×` faster than Rust!), with exact `0.0e+00` parity vs C/Rust. Verified Blood `0.0.23` ships `std.simd.f32x8.{load_slice,store_slice,splat,fma}` (`@intrinsic("simd_fma")`) for our real Arc 1 `Backend` micro-kernel.
- **User call:** Removed throwaway `G0.3` MatMul rows/files from `BENCHMARKS.md` & `benchmarks/` so the MatMul benchmark rows wait for our real `bloodspark` implementation in Arc 1 (`G1.2`).
- **Status:** **`G0.3` & Arc 0 LOCKED.** Entering **Arc 1 → `G1.0`** (Tensor Internals Primer & Micro-Op Yardstick).

## Outreach Discussion (Dec 26, 2026)
- User asked whether it's worth reaching out to someone on the Anomaly / Blood / OpenCode team now vs. later.

## Continuous 4-Way Benchmarking (Locked Rule, Dec 26, 2026)
- **Locked in `AGENTS.md`:** Dedicated `benchmarks/` suite (`blood/`, `c/`, `rust/`, `python/`, `results.jsonl`, `run.py`) with a **self-contained `benchmarks/.venv`** (NumPy + PyTorch CPU, zero cross-repo venv coupling), running **max optimization on every language** (`Blood --opt 2`/`--opt 3`, `clang -O3 -march=native`, `rustc -C opt-level=3 -C target-cpu=native`, full-speed `NumPy`/`PyTorch CPU`).
- **Subagent delegation:** Spawn fast worker subagents (Helium) to port C/Rust/Python equivalents and run `benchmarks/run.py` sequentially to update `BENCHMARKS.md`, keeping main Blood development unblocked.
- **Footer rule:** Always link `BENCHMARKS.md` in the `FILES` footer alongside `BLUEPRINT.md` and `SCRATCHPAD.md`.

## AGENTS.md & Golden Benchmark Baseline Refinements (Dec 26, 2026)
- **`AGENTS.md` cleanup requested:** Remove `jkindrix/blood` mention and "Thesis & angle" fluff; keep only `anomalyco/blood` and crisp operational rules; scope architecture seams explicitly under a `## v0.1` heading so future versions (`v0.1.5`, `v0.2`) add their own sections cleanly.
- **Golden benchmark baseline:** Standardize on single max-opt flags per language (`BLOOD_CPU=native blood build --opt 3`, `clang -O3 -march=native` without `-ffast-math`, `rustc -C opt-level=3 -C target-cpu=native`, full-speed `NumPy` + `PyTorch CPU`)—never sandbagging rivals (e.g. never C `-O1` vs Blood `--opt 3`).

## PyTorch-Under-the-Hood → Blood-Native Design Protocol (Locked, Dec 26, 2026)
- **Locked in `AGENTS.md`:** Before implementing any PyTorch-equivalent primitive or op, explicitly walk through: (1) what PyTorch's version does (semantics + edge cases), (2) how PyTorch implements it under the hood (Python/ATen/c10 internals, `TensorImpl`/`StorageImpl` refcounting, dispatch, BLAS/SIMD), and (3) Blood-native design—how we replicate it *or beat it* by leaning into Blood's strengths (`Arena`, ownership, refinement types, `needs`/`fails`, `std.simd`) and designing around Blood quirks.
- **Scope phasing confirmed:** Keep `v0.1` disciplined and CPU-first through the Mirage MLP milestone; after hitting that milestone, expand aggressively across Arc 4 to beat PyTorch across the board (SIMD/MT/GPU, fusion, dtypes, full DL stack).
- **`G1.0` sliced:** `S1.0.1` (`[Learn]` Strided Tensor Internals Primer & Layout Lab) → `S1.0.2` (`[Bench]` Arc 1 Micro-Op Yardstick) → `S1.0.3` (`[Test]` Seam + Regression T1–T4).

## Gate 1.0 Reset (Dec 26, 2026)
- **User call:** Rolled back `S1.0.1` and `S1.0.2` cleanly to restart `G1.0` from its first slice after a break—slowing down so every concept and Blood-native choice is crystal clear before moving forward.
- **Explanation preference:** Always explain what each PyTorch operation does in plain English first (don't assume familiarity with less-common ops like `narrow`, `expand`, `view` vs `reshape`, etc.), then how PyTorch implements it and how BloodSpark does it.
- **Path chosen (1b):** Skipped throwaway `G1.0` lab and separate `G1.0` micro-op yardstick; locked `G1.0` as a completed conceptual primer and moving straight into **`G1.1`** (building the real `Tensor` + `Layout` + `Storage` library one function at a time, benchmarking real ops directly as we build them in `G1.2`).

## Gate 1.1 Design & Execution (Dec 26, 2026)
- **3-Stage Per-Function Protocol locked in `AGENTS.md`:** Every ported function must be fully understood by the user and engineered via 3 stages: (1) plain-English PyTorch semantics + under-the-hood source/internals + clean 1:1 Blood port & measurement; (2) Blood-native upgrades (`Arena`/`StoragePool`, zero-copy borrows, `needs`/`fails`, refinements, `std.simd`); (3) algorithmic/hybrid upgrades (size-dispatched fast-paths, fusion, newer/better techniques PyTorch may overlook).
- **Storage ownership LOCKED (Option A — `StoragePool` + `StorageId` via `needs`):** `StoragePool` is the single owner of raw buffers; `Tensor` holds `{ id, dtype, layout }` for true zero-copy shared views (`x` + `x.T` + autograd tape) with 0 refcounts, 0 heap allocs per view, and $O(1)$ `mark()`/`reset_to(mark)` step cleanup.
- **`S1.1.1` LOCKED (`src/layout.blood`):** Stack-inline `Layout` (`MAX_RANK = 8`, non-`Copy` pointer-borrow), `layout_contiguous`, `layout_flat_index`, `compute_contiguous`, `@budget(max_heap_allocs: 0)` verified, 0 lint findings. Moving to **`S1.1.2`** (`Layout` zero-copy views).
- **`S1.1.2` LOCKED (`src/layout.blood`):** Complete 8-op zero-copy `Layout` view API (`transpose`, `slice`, `broadcast_to`, `view`, `permute`, `unsqueeze`, `squeeze`, `has_zero_stride`), verified against independent PyTorch `2.16.0` golden oracle (including 4-op chained view + 24/24 exhaustive bijection), 200-trial `pkg/verify` laws, `@budget(max_heap_allocs: 0)`, 0 lint findings. Moving to **`S1.1.3`** (`StoragePool` seam + `Tensor` constructors).
- **`G1.1` sliced (5 bite-sized slices):** `S1.1.1` Layout core → `S1.1.2` Layout zero-copy views → `S1.1.3` `StoragePool` + `Tensor` constructors → `S1.1.4` `Tensor` views + `contiguous()`/`reshape()` → `S1.1.5` `[Test]` Seam + Regression (`T1–T4`).
- **`S1.1.3` LOCKED (`src/storage.blood`, `src/tensor.blood`):** Flat-slab generational `StoragePool` (owned struct passed explicitly — 0 mutexes, 0 atomics, 0 refcounts, direct zero-copy `[f32]`/`[f64]` slab slices, $O(1)$ `mark()`/`reset()` verified at 0 heap allocs across 50 steps via `@budget`, generational epoch catches stale handles even after slot reuse) + `Tensor` constructors (`zeros`, `ones`, `full`, `from_slice`, `randn` via `needs { std.sys.Random }`). Parked `U1.1.4` (`Direct-slab tensor_randn` via `pool_alloc_uninit` / `pool_slice_mut`) on `S1.1.4`. Moving to **`S1.1.4`** (`Tensor` zero-copy views + `contiguous()`/`reshape()`).
- **`S1.1.4` LOCKED (`src/storage.blood`, `src/tensor.blood`):** 7 zero-copy `Tensor` views (no `StoragePool` arg), `tensor_data_f32`/`f64` (offset-respecting contiguous slice), `tensor_contiguous` (zero-copy fast-path even when `offset > 0`; direct slab materializer with `reserve()` + 3 inner-loop fast-paths + division-free outer odometer), `tensor_reshape` (validates before alloc). Verified against PyTorch golden oracle + `@budget(max_heap_allocs: 0)` over 25 warmed cycles + 0 lint findings.
- **`S1.1.4b` LOCKED (`benchmarks/*/g1_1_contiguous.*`, `workspace.blood`, `BENCHMARKS.md`):** 4-way `512x512` `contiguous()` benchmark (all `max_abs_diff = 0.0e+00`):
  - `slice_contig_512` (unit-stride): Blood `21.58 µs` vs C `21.35 µs` (`0.99×`), PyTorch `22.32 µs` (`1.03×`).
  - `bcast_contig_512` (splat): Blood `33.63 µs` vs C `42.05 µs` (`1.25×`), PyTorch `32.69 µs` (`0.97×`).
  - `transpose_contig_512` (strided): Blood `476.94 µs` vs C `491.39 µs` (`1.03×`), PyTorch `249.39 µs` (`0.52×`) — L1 cache-set conflict on power-of-2 stride 512 (`2048 B`), where PyTorch uses cache-blocked 2D tiling. Parked **`U1.1.4b`** (`2D cache-blocked tiled transpose fast-path`) on `BLUEPRINT.md`.
- **Rules updated in `AGENTS.md`:** Auto-run 4-way benchmarks via `sonic`/Helium by default on every concrete memory-bandwidth/compute op Slice. **Chassis-first + preliminary `Upgrade` logging:** wherever Blood is not strictly faster than C, Rust, NumPy, or PyTorch, immediately park a preliminary `Upgrade` node on `BLUEPRINT.md` (with the rival time/gap) and keep pushing toward the milestone without scope creep—review and prioritize all parked `Upgrade` nodes together at milestone replans. Parked **`U1.1.4c`** (`SIMD/memcpy bulk copy & splat in contiguous()`) alongside `U1.1.4` and `U1.1.4b`.
- **`S1.1.5` & GATE 1.1 (`G1.1`) LOCKED (`src/g1_1_seam_tests.blood`):** Full `T1–T4` verification passed (`24/24` tests in `--release`, `ok: check`, `0 lint findings`, 200-trial `pkg/verify` random 3D `f32`/`f64` view/contiguous/reshape laws, `@budget(max_heap_allocs: 0)` 30-step multi-pool seam). Graduated Gate 1.1 takeaways to KG hub `[[AI-CS/dev/BloodSpark]]`. Ready to start **`G1.2`** in a fresh chat.

## Gate 1.2 Planning (Dec 27, 2026)
- **New `AGENTS.md` + `BLUEPRINT.md` rule (`Upgrade: Blood PRs`):** Whenever we hit a weird workaround, language/compiler/stdlib perf bottleneck, or Blood capability limitation/blocker, immediately park it under a dedicated `Upgrade: Blood PRs` section in `BLUEPRINT.md`'s Mermaid tree to track concrete upstream PRs/additions we can contribute to `anomalyco/blood`.
- **Open discussion (not changing `BLUEPRINT.md` yet):**
  - **Differentiation bar:** BloodSpark shouldn't only beat PyTorch because Blood is compiled vs. Python—it needs genuine BloodSpark-level advantages (zero-GC arena autograd beating C++/Rust refcounting, compiler-enforced effects/verification, and real pure-Blood SIMD/BLIS cache-packed kernels & vectorized math).
  - **Tracking parked upgrades (LOCKED):** Keep using parked `Upgrade` nodes on `BLUEPRINT.md` (including `Upgrade: Blood PRs`) through `Arc 2` to avoid premature overhead. Reorganize/triage all parked upgrades at the **Arc 2 milestone** (and evaluate GitHub Issues/Milestones there).

## Gate 1.2 Execution & Lock (Dec 27, 2026)
- **Foundation (`src/layout.blood`, `src/storage.blood`):** Added `layout_from_shape_arr`, `layout_broadcast_shapes`, `layout_broadcast_to_layout`, `layout_reduce_axis`, `SlabSpan`, `pool_resolve_{f32,f64}`, `pool_alloc_{f32,f64}`, and exposed `pub f32_slab`/`pub f64_slab` so CPU backend kernels run directly on the bump slab with 0 copies and 0 heap allocations.
- **Core Ops (`src/ops_{elemwise,unary,reduce,activation,matmul}.blood`) + Seam (`src/g1_2_seam_tests.blood`):**
  - `S1.2.1` (`ops_elemwise.blood`): `add/sub/mul/div` (`f32`/`f64`) with 4-tier SIMD + N-D broadcast dispatch.
  - `S1.2.2` (`ops_unary.blood`): `neg/abs/sqrt/exp/log` + `add_scalar`/`mul_scalar` (`f32`/`f64`).
  - `S1.2.3` (`ops_reduce.blood`): full & axis `sum/mean/max` with `keepdim` (`f32`/`f64`), 4x-unrolled vertical SIMD outer-axis accumulation.
  - `S1.2.4` (`ops_activation.blood`): `relu/sigmoid/tanh/silu` + numerically stable max-shifted `softmax`/`log_softmax` (`f32`/`f64`).
  - `S1.2.5` (`ops_matmul.blood`): 2D + batched N-D `matmul` (`f32`/`f64`) with cache-blocked `4×16` `std.simd.f32x8` & `4×8` `std.simd.f64x4` FMA micro-kernels.
  - `S1.2.6` (`g1_2_seam_tests.blood`): `T1–T4` 2-layer MLP forward seam (`f32` + `f64`, `@budget(max_heap_allocs: 0)` across 25 warmed steps), deterministic golden oracle, and 100-trial `pkg/verify` cross-op laws.
- **Finish Gate & 4-Way Benchmarks (`benchmarks/run.py g1_2`, `1T`, all `max_abs_diff <= 7.26e-5` ✅):**
  - `blood check && blood lint && blood test --release`: `ok: check`, `0 lint findings`, **`51/51 passed`**.
  - **Headline Wins:**
    - `matmul_64`: Blood `13.99 µs` (**`3.82×` faster than C**, **`2.91×` faster than Rust**, within `1.9 µs` of PyTorch MKL `12.11 µs`!).
    - `matmul_256`: Blood `1.060 ms` (**`3.41×` faster than C**, **`3.09×` faster than Rust**).
    - `matmul_512`: Blood `8.731 ms` (**`3.84×` faster than C**, **`3.05×` faster than Rust**, `12.3×` faster than our G0.3 baseline, only `2.09×` behind PyTorch MKL `4.187 ms`!).
    - `sum_axis0_512`: Blood `27.85 µs` (**beats C `1.21×`, beats Rust, `2.40×` faster than NumPy**, close to PT `25.22 µs`).
    - `relu_262k`: Blood `48.62 µs` (**beats C `1.08×`, beats Rust `1.12×`, `1.71×` faster than NumPy**).
  - **Parked `Upgrade` nodes & `Upgrade: Blood PRs`:** Parked `U1.2.1`–`U1.2.5` and upstream Blood PRs `UPR1` (`std.slice.split_at_mut` for `noalias` single-slab SIMD codegen), `UPR2` (`Vec.resize_uninit`), `UPR3` (`std.simd` `f32x8<->i32x8` bitcast/`ldexp` for pure-Blood SIMD `exp`), `UPR4` (`std.f32.exp` scalar speed vs glibc `expf`).
- **Status:** **GATE 1.2 (`G1.2`) LOCKED.** Ready for **`G1.3`** (`[Test] NumPy Parity & pkg/verify Stress Suite`) or **`Arc 2`**!

## Gate 1.3 & Arc 1 Lock (Dec 27, 2026)
- **`S1.3.1` (`src/g1_3_parity_tests.blood`):** Verified 4 complex multi-op N-D pipelines against independent PyTorch `2.16.0` golden vectors (`f64` `1e-12`, `f32` `1e-5`): 4D chained view + broadcast `add` + `silu` + `sum_axis` + `softmax`/`log_softmax`, batched 3D `matmul` + transpose + bias + `tanh` + `mean_axis`/`max_axis`, strided step-2 unary transcendental chain, and extreme logits (`±1000` `softmax`/`log_softmax`, `±100` `sigmoid`).
- **Real bug caught & fixed (`src/ops_activation.blood`):** `Case 4` caught catastrophic floating-point cancellation in `f32` `log_softmax` at `±1000` logits (`x - (row_max + ln(sum))` lost ~10 bits of mantissa). Fixed all 4 `log_softmax` kernels to compute `(x - row_max) - ln(sum)` (full 24-bit `f32` precision, permanently guarded by `S1.3.1` Case 4).
- **`S1.3.2` (`src/g1_3_stress_tests.blood`):** 250-trial `pkg/verify` stride-invariance & algebraic stress (`contiguous(op(A_view, B_view)) == op(contiguous(A_view), contiguous(B_view))`, shift-invariant `log_softmax`, `sigmoid`/`tanh` identities, Frobenius inner product `sum(A*B) ≈ trace(A.T @ B)`), 100-step multi-pool `@budget(max_heap_allocs: 0)` stress, and 10-error adversarial error matrix.
- **`S1.3.3` & ARC 1 LOCKED:** `blood check` (`ok`), `blood lint` (`0 lint findings`), `blood test --release` (**`58/58 passed`, 0 failed**). Next up: **Arc 2 (`G2.0`: Reverse-Mode Autograd Primer & Tape Yardstick)**.

## Arc 2 Planning & Gate 2.0 Lock (Dec 27, 2026)
- **Arc 2 5-Gate Layout APPROVED:** `G2.0` (`[Learn]` Autograd & Arena Tape Primer) → `G2.1` (Arena Wengert Tape & Core VJPs + `[Bench]`) → `G2.2` (`[Test]` `pkg/verify` Differential Grad-Checker `f64`) → `G2.3` (`nn`, Losses & Optimizers + `[Bench]`) → `G2.4` (Checkpoint `io` `needs Fs` + Arc 2 Closing Seam & Regression) → Post-Arc-2 Upgrade & Blood PR Triage.
- **`G2.0` LOCKED:** Approved single `StoragePool` + `step_mark` separation, explicit `Tape` passed to `var_*` differentiable ops, and immutable-first `GradStore` (`tape_backward` + zero-alloc reusable `tape_backward_into`).
- **`G2.1` Sliced:** `S2.1.1` (Tape, Var, GradStore, `sum_to_shape`, elemwise & unary/scalar VJPs) → `S2.1.2` (Reductions & Activation/Softmax VJPs) → `S2.1.3` (MatMul 2D/N-D & View VJPs + 4-way `[Bench]`) → `S2.1.4` (`[Test]` Seam + Regression `T1–T4`).
- **`S2.1.1`–`S2.1.3` Built & Verified (awaiting user lock):**
  - `S2.1.1` (`src/autograd.blood`): Arena Wengert `Tape`, `Var`, `GradStore` (`tape_backward` + reusable zero-alloc `tape_backward_into`), `sum_to_shape`, zero-copy stride-0 `broadcast_scalar_to_layout`, binary elemwise + unary + scalar + full `sum` VJPs. Passed PyTorch `f64` (`<1e-12`) & `f32` (`<1e-5`) golden oracle, 20-step `@budget(max_heap_allocs: 0)` loop, and 40-trial `pkg/verify` finite-diff check.
  - `S2.1.2` (`src/autograd_reduce_act.blood`): 11 forward ops + 11 VJPs (`mean`, `max` tie-splitting, `sum_axis`, `mean_axis`, `max_axis` tie-splitting, `relu`, `sigmoid`, `tanh`, `silu`, `softmax`, `log_softmax`). Passed PyTorch `f64`/`f32` golden oracle + tie-splitting checks.
  - `S2.1.3` (`src/autograd_matmul_view.blood` + 4-way `[Bench]`): `matmul` (2D & batched N-D with batch un-broadcasting) + `transpose`, `reshape` (0-alloc), `broadcast_to`, `unsqueeze`, `squeeze` VJPs. Passed PyTorch `f64`/`f32` golden oracle (`65/65` total release tests green, `0` lint findings).
  - **4-Way Autograd Benchmark (`benchmarks/run.py g2_1`, `1T`, `max_diff <= 9.77e-7` ✅):**
    - `mlp_bwd_b32_h64` (`32x64->64->16`): **Blood `66.70 µs`** (**`1.39×` faster than PyTorch `92.81 µs`**, **`1.35×` faster than hand-written C `90.22 µs`**, **`1.38×` faster than Rust `92.07 µs`**; NumPy `53.28 µs`).
    - `mlp_bwd_b64_h128` (`64x128->128->32`): **Blood `360.52 µs`** (**`1.54×` faster than C `556.06 µs`**, **`1.62×` faster than Rust `584.94 µs`**; NumPy `141.07 µs`, PyTorch MKL `178.05 µs`).
    - Parked `U2_1_3`: Zero-copy transposed GEMM in `vjp_matmul` + BLIS packing to close gap to NumPy/PyTorch MKL on larger shapes.
- **`S2.1.1`–`S2.1.3` LOCKED; `S2.1.4` + `G2.2` (`S2.2.1`–`S2.2.2`) + `AutogradCritic` Audit Built & Verified (awaiting user lock):**
  - **`AutogradCritic` Adversarial Review Caught & Fixed 4 Real Edge-Case Bugs:**
    1. `sum_to_shape` (`src/autograd.blood`): fixed `1 -> 0` empty-dim broadcast (`cur.layout.shape[ax] != 1` instead of `> 1`).
    2. `.Div` VJP (`src/autograd.blood`): rewrote `-(dout * a) / (b * b)` as `-(dout / b) * (a / b)` to prevent premature `b * b` overflow in `f32`/`f64`.
    3. `abs_vjp_{f32,f64}` (`src/autograd.blood`): preserve `NaN` inputs instead of silently zeroing them (matches PyTorch `sign(NaN) = NaN`).
    4. `vjp_mean_axis` (`src/autograd_reduce_act.blood`): added explicit `axis >= x.layout.rank` bounds check before indexing `x.layout.shape[axis]`.
  - **`S2.1.4` (`src/g2_1_seam_tests.blood`):** `T1–T4` Gate 2.1 closing seam — 25-step `@budget(max_heap_allocs: 0)` 2-layer SiLU + LogSoftmax MLP forward+backward+`pool_reset` (`f32` + `f64`, bit-exact weights), PyTorch golden oracle (`loss = 0.6455684595779055`, `< 1e-12` `f64` / `< 1e-5` `f32`), 50-trial `pkg/verify` linearity/chain-rule/isolation laws, and typed error guards (`NonScalarBackward`, `InvalidNodeId`, `MissingGrad`).
  - **`G2.2` (`src/gradcheck.blood`, `S2.2.1` + `S2.2.2`):** Reusable `f64` central finite-difference differential grad-checker (`GradCheckConfig`, `GradCheckReport`, `compare_analytic_vs_numeric`, `gradcheck_unary_f64`, `gradcheck_binary_f64`) proving **all 29 Arc 2 VJPs** across 125+ random `pkg/verify` trials (broadcasts, non-contiguous views, 2D/3D batched matmul, reductions, activations, softmax/log_softmax) + mutant-VJP catch proof (`1e-3` perturbation pinned to exact `worst_index`).
  - **Release Gate:** `blood check` (`ok`), `blood lint` (`0 lint findings`), `blood test --release` (**`75/75 passed`**, 0 failed).
  - **Parked `Upgrade` & `Upgrade: Blood PRs` logged from `G2.1`–`G2.2`:**
    - `U2_1_2`: Zero-copy stride-0 broadcast `dout` fast-path in direct-slab VJPs (`relu`/`sigmoid`/`tanh`/`silu`/`abs`) to avoid `O(numel)` slab copies after `sum`/`mean`.
    - `U2_1_3`: Zero-copy transposed GEMM in `vjp_matmul` + BLIS packing (beat NumPy `53.28 µs` / PyTorch MKL `178.05 µs`).
    - `UPR5` (`anomalyco/blood`): Two-phase `mut` borrows for nested call arguments (allows `var_relu(mut pool, mut tape, var_add(mut pool, mut tape, a, b)?)` without `live_view` errors).
    - `UPR6` (`anomalyco/blood`): Effect-polymorphic higher-order `fn` parameters (allows generic `gradcheck(f)` over arbitrary user `fails` rows instead of op-enum dispatch).

## Gate 2.1 & 2.2 Locked + Gate 2.3 Build & 4-Way Benchmark (Dec 27, 2026)
- **`G2.1` & `G2.2` LOCKED** and graduated to KG hub `[[AI-CS/dev/BloodSpark]]` (`71d401a`).
- **`G2.3` (`S2.3.1`–`S2.3.4`) Built, Critic-Audited & Benchmarked (awaiting user lock):**
  - `S2.3.1` (`src/losses.blood`): `mse_loss`, `cross_entropy_loss` (soft targets, strict shape match), `cross_entropy_indices` (0-heap-alloc slab one-hot, empty-batch guard). PyTorch `f64`/`f32` golden parity + shift-invariance `pkg/verify`.
  - `S2.3.2` (`src/nn.blood`): `Linear`, `LinearVars`, direct-to-slab Kaiming Uniform `linear_init_{f32,f64}` via `needs { std.sys.Random }`, `linear_from_tensors`, `linear_bind`, `linear_forward`.
  - `S2.3.3` (`src/optim.blood`): Zero-alloc in-place SIMD (`f32x8`/`f64x4`) `SGD` (momentum + weight decay) & `AdamW` (decoupled weight decay, `pow_u64` bias correction, hoisted `inv_sqrt_bc2`). Exact 3-step PyTorch `f64`/`f32` golden parity + 20-step `@budget(max_heap_allocs: 0)`.
  - `S2.3.4` (`src/g2_3_seam_tests.blood`): `T1–T4` seam — 30-step `@budget(max_heap_allocs: 0)` full 2-layer MLP training loop (`f32` + `f64`), 3-step PyTorch golden MLP+CE+AdamW parity, 150-step nonlinear XOR `4/4` (100%) convergence in pure Blood, and 100-step SGD+MSE regression convergence.
  - **`G23Critic` Audit Caught & Fixed:** `cross_entropy_loss` silent wrong-axis broadcast on mismatched shapes, `cross_entropy_indices` empty-batch mutation before fail, and `sgd_step_param`/`adamw_step_param` shape (not just `numel`) validation.
  - **4-Way Full Training Step Benchmark (`benchmarks/run.py g2_3`, `1T`, `max_diff <= 2.74e-10` ✅):**
    - `mlp_train_b32_h64` (`32x64->64->16`): **BloodSpark `84.24 µs` — #1 FASTEST OVERALL!** (**`3.43×` faster than PyTorch `288.86 µs`**, **`1.48×` faster than C `125.06 µs`**, **`1.27×` faster than Rust `106.71 µs`**, **beats NumPy `86.29 µs` (`1.02×`)**).
    - `mlp_train_b64_h128` (`64x128->128->32`): **BloodSpark `391.60 µs`** (**beats PyTorch `404.98 µs` (`1.03×`)**, **`1.46×` faster than C `572.37 µs`**, **`1.44×` faster than Rust `563.10 µs`**; NumPy `228.72 µs`).
  - **Parked `Upgrade` & `Upgrade: Blood PRs` logged:** `U2_3_1` (fused gather-NLL CE & MSE), `U2_3_2` (fused Linear GEMM+bias & strict `linear_from_tensors`), `U2_3_3` (multi-param 2x-unrolled AdamW + `wd==0` fast-path), `UPR7` (named `fails`-row aliases), `UPR8` (`std.f64.powi` + generic float/SIMD traits).
- **`G2.3` LOCKED** (2026-12-27): Graduating to KG hub and moving directly into **`G2.4`** (`S2.4.1`: Binary Checkpoint `io` via `needs { std.sys.Fs }` with `BSPK` v1 + SHA-256 checksum + atomic write; `S2.4.2`: Arc 2 Closing Seam — Train → Save → Load → Resume bit-exact parity + full `T1–T4` repo regression).
- **Post-Arc-2 Milestone Direction (User Note):** Once `G2.4` locks (completing all of Arc 2), pause for a milestone review: triage parked `Upgrade` + `Upgrade: Blood PRs` nodes, and evaluate running a **soft early pre-launch** of BloodSpark.
- **`G2.4` & ARC 2 LOCKED (`S2.4.1`–`S2.4.2`, 2026-12-27):** `blood check` (`ok`), `blood lint` (`0 lint findings`), `blood test --release` (**`97/97 passed`, 0 failed**). Ready for Post-Arc-2 Milestone Triage (14 parked `Upgrade` nodes + 9 `Upgrade: Blood PRs` + soft early pre-launch planning).
  - `S2.4.1` (`src/io.blood`): Self-describing little-endian `BSPK` v1 binary checkpoint format with 32-byte SHA-256 integrity trailer (`std.crypto.sha256`), strict effect separation (pure `encode_checkpoint`/`decode_checkpoint` with immutable `pool` on encode + zero-mutation strided view streaming; `save_checkpoint`/`load_checkpoint` with explicit `needs { std.sys.Fs }` + crash-safe `Fs.write_atomic`), strong Arena rollback on mid-decode failure (`pool_reset(mark)`), anti-OOM DoS pre-allocation guard (`meta_count*12 + tensor_count*6 <= remaining`), and validated `Linear` / `AdamWParamState` / `SgdParamState` helpers. Tested across `MemFs`, real `TempDir`, bit-exact IEEE-754 specials (`-0.0`, subnormals, `±inf`, `NaN`), 0-D scalars, empty tensors, non-contiguous views, 7 adversarial corruption/DoS cases, and 60-trial `pkg/verify` fuzzing.
  - `S2.4.2` (`src/g2_4_seam_tests.blood`): Arc 2 closing `T1–T4` seam — `Train(5) -> Save -> Fresh Pool -> Load -> Resume(5)` **bit-for-bit identical** (`0.0` diff, exact IEEE-754 bits) to uninterrupted `Train(10)` for `AdamW f32` and `SGD+momentum f64`, 25-step `@budget(max_heap_allocs: 0)` resumed training after reload, and end-to-end XOR train (`150` steps) → atomic disk save → fresh inference-only pool → `4/4` (100%) bit-exact predictions.
  - **Parked `Upgrade` & `Upgrade: Blood PRs` logged:** `U2_4_1` (bulk byte-slice memcpy & `Fs.mmap_ro` zero-copy checkpoint reader), `UPR9` (`errdefer` for 1-line Arena rollback on any failure).

## Post-Arc-2 Technical Audit & Path A Selection (Dec 27, 2026)
- **Full Consulting Audit Findings:**
  1. **3 Semantic Footguns Found:** (a) `tape_param` unconditionally pushed a new `.Leaf` node per call, silently splitting gradients on weight-tied / multi-bind layers (`linear_bind` called twice in RNNs/autoencoders); (b) test-only `SeededRandom` used stateless `std.rand.stream_bytes(seed, n)`, returning identical weights across multiple `linear_init_*` calls inside one `provide` block; (c) `linear_from_tensors` lacked shape/rank/dtype validation (`linear_from_tensors_checked`), `Linear` lacked `bias=False` (`has_bias`), and inference lacked a tape-free `linear_eval`.
  2. **Arc 1 ↔ Arc 2 & UX Gaps:** Missing `var_permute` & `var_slice` VJPs, `tensor_argmax` / `tensor_argmax_axis`, 1D vector `matmul`, N-D `[..., C]` `cross_entropy_indices`, flat `lib.blood` public surface, and multi-param optimizer stepping.
  3. **2 Major Perf Unblocks Discovered in Blood `0.0.23` `std.sig`:**
     - `U1_2_2` (8-wide AVX2 `f32x8` `exp`/`softmax`) is **NOT blocked** on `UPR3`: `f32x8.to_i32(f32x8.fma(n, 2^23, 127*2^23))` + stack `[u8; 32]` `i32x8.store`/`f32x8.load` compiles under LLVM SROA to an in-register bitcast!
     - `U1_2_1` (single-slab aliasing in `add`/`add_bias`) can be unblocked today via `4×` register unrolling (`4` loads before `4` stores) without waiting for `UPR1` (`split_at_mut`).
- **Decision — Path A Approved (`Arc 2.5`):**
  - **`G2.5` (Correctness Traps, Symmetry & Public UX):** `S2.5.1` (3 Core Traps) → `S2.5.2` (`var_permute`/`var_slice`, `argmax_axis`, 1D `matmul`, N-D `cross_entropy_indices`) → `S2.5.3` (`lib.blood` flat surface + multi-param optimizer helpers) → `S2.5.4` (`[Test]` Seam + Regression).
  - **`G2.6` (`[Bench]` Top-3 High-ROI Perf Sprint):** `S2.6.1` (AVX2 `f32x8` `exp` + fast `softmax`) → `S2.6.2` (`4×` unrolled elemwise/bias-add + fused gather-NLL CE) → `S2.6.3` (zero-copy transposed GEMM `nt`/`tn` + BLIS B-panel packing) → `S2.6.4` (`[Test]` Seam & Scoreboard Refresh).
- **`S2.5.1` LOCKED** (user authorized one-pass `G2.5` completion):
  - **Trap 1 fixed (`src/autograd.blood`):** Added `O(active_leaves)` `.Leaf` parameter deduplication (`Tape.leaf_nodes` + `leaf_used`, cleared in `O(1)` by `tape_reset`, preserving `@budget(max_heap_allocs: 0)`). Repeated `tape_param` / `linear_bind` calls on the same `(StorageId, DType, Layout)` now merge onto one `.Leaf` node (`leaf_used = 1`, `max_fd_err = 9.26e-11` on 2-step weight-tied `Linear`), while distinct slice views of the same slab stay separate leaves.
  - **Trap 2 fixed (`src/rng.blood`):** Shipped public stateful `bloodspark.rng.SeededRandom(seed)` (`std.sys.Random` layer with inline stack `Atomic<u64>` counter + SplitMix64 `(seed, draw_idx)` sub-seeding). Consecutive layers inside one `provide` block get `256/256` distinct weights while fresh reruns with the same seed reproduce all tensors bit-for-bit.
  - **Trap 3 fixed (`src/nn.blood` + `src/io.blood`):** Hardened `linear_from_tensors` with `InvalidLinearShape` / `InvalidFeatureDim` / `DtypeMismatch` checks (catches untransposed `[out, in]` weights), added bias-free `linear_init_no_bias_{f32,f64}` & `linear_from_weight` (`has_bias: false` using a zero-alloc `gen: 0` poison sentinel + `io.blood` checkpoint support), and added tape-free `linear_eval` (verified bit-exact on 3D `[2, 2, 3]` sequence inputs).
- **`S2.5.2` LOCKED (Arc 1 ↔ Arc 2 Symmetry):**
  - **Argmax reductions (`src/ops_reduce.blood`):** Added `tensor_argmax`, zero-alloc `tensor_argmax_axis_into` (`@budget(max_heap_allocs: 0)`), and `tensor_argmax_axis` matching PyTorch `torch.argmax` (first-index tie-breaking, first-NaN dominance, logical C-order traversal on non-contiguous transposed/sliced/broadcast views without copying). Parked `U2_5_2` (8-wide index-tracking SIMD argmax for large-vocab `C >= 1024` logits).
  - **Full 1D `matmul` + VJPs (`src/ops_matmul.blood` + `src/autograd_matmul_view.blood`):** Added `1D @ 1D -> 0-D` (`4×`-unrolled `f32x8`/`f64x4` FMA dot product + zero-copy strided 1D dot), `[..., M, K] @ [K] -> [..., M]`, and `[K] @ [..., K, N] -> [..., N]` + full reverse-mode `vjp_matmul_a`/`vjp_matmul_b` with zero new `fails` variants.
  - **`var_permute` & `var_slice` VJPs (`src/autograd.blood` + `src/autograd_matmul_view.blood`):** Zero-copy `var_permute` packs `inv_order` in base-256 into `TapeNode.axis0` (`0` heap allocs) with zero-copy `vjp_permute`; `var_slice` (`step >= 1`) uses SIMD `(outer, orig_dim, slice_len, inner)` block scatter in `vjp_slice` (`max_ps_err = 0.0`, `max_fd = 3.82e-10`).
  - **N-D `cross_entropy_indices` (`src/losses.blood`):** Generalized from 2D-only `[B, C]` to arbitrary `rank >= 1` `[..., C]` (1D `[C]`, 2D `[B, C]`, 3D `[B, T, C]` sequence LM logits, etc.) with `< 1e-12` PyTorch parity and `@budget(max_heap_allocs: 0)`.
- **`S2.5.3` LOCKED (Unified Public Surface & Multi-Param Optimizers):**
  - **Multi-param `AdamW` & `Sgd` (`src/optim.blood` + `src/autograd.blood` + `src/io.blood`):** Added `AdamW`/`Sgd` registries (`adamw_add_param`/`adamw_add_linear`, `sgd_add_param`/`sgd_add_linear` auto-handling `has_bias: false`), zero-alloc `adamw_step_tape`/`sgd_step_tape` resolving active leaf gradients via `tape_find_leaf` (skipping unused params with no gradient like PyTorch `opt.step()`), and zero-waste checkpoint helpers (`checkpoint_add_adamw`/`sgd`, `checkpoint_restore_adamw_linear`/`sgd_linear`).
  - **Flat `bloodspark.*` root surface (`lib.blood`):** Exposed storage, tensor constructors/views/ops, autograd `var_*` ops, `nn.Linear`, losses, multi-param optimizers, and checkpoint I/O directly on `namespace bloodspark`. Logged `UPR10` (`pub use` re-exports & unconstrained `type Foo = Bar` aliases in Blood `0.0.23`).
- **`S2.5.4` & `G2.5` LOCKED (2026-12-27):** `blood check` (`ok`), `blood lint` (`0 lint findings`), `blood test --release` (**`109/109 passed`, 0 failed**), `benchmarks/blood` `blood check` (`ok`).
  - `src/g2_5_seam_tests.blood`: Wired weight-tied 2-step bias-free `Linear` (`linear_bind` called twice -> `tape.leaf_used == 4`, not `5`), `SeededRandom(2026)`, `var_permute([1, 0, 2])`, `var_slice(step=2)`, `3D @ 1D` `var_matmul`, 3D `[B, T, C]` `cross_entropy_indices`, multi-param `adamw_step_tape`, `MemFs` `save_checkpoint`/`load_checkpoint` + `checkpoint_restore_adamw_*` (bit-exact resumed step 27: `0` bit diffs), and tape-free `linear_eval` + `argmax_axis` purely via the root `bloodspark.*` API (`T1` 25-step `@budget(max_heap_allocs: 0)` `1.258 -> 0.158`, `T2` 2-step PyTorch `f64 < 1e-12` & `f32 < 1e-5` golden parity, `T3` 20-trial `pkg/verify` central finite-diff gradcheck `< 1e-7`).
  - Next up: **`G2.6 → S2.6.1`** (`[Bench]` Pure-Blood AVX2 `f32x8` `exp` + fast `softmax`/`log_softmax`/`sigmoid`/`silu`).

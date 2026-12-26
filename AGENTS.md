# BloodSpark — Project Rules

- **Thesis & angle:** Standalone, general-purpose pure-Blood (`anomalyco/blood`) Machine Learning & Tensor Computing library built around Blood's PL strengths: zero-GC `Arena`-managed memory, refinement-typed invariants + `pkg/verify` differential verification, explicit `needs`/`fails` effects, and honest reproducible benchmarks (vs. C, Rust, NumPy, PyTorch).
- **Stack & commands:** Blood `0.0.23` (`~/.blood/bin/blood`, skill at `~/.blood/toolchains/v0.0.23/share/skill/SKILL.md`). Inner loop: `blood test`; finish gate: `blood check && blood lint && blood test --release`; benchmarks: `BLOOD_CPU=native blood build --opt 3`. Python (`NumPy`/`PyTorch`) is for golden test oracles and benchmarks only—never a runtime dependency.
- **4-Layer Testing Pyramid (`T1–T4`):**
  - `T1` **Compile / PL:** Ownership & `Arena` scoping, explicit `needs`/`fails` effects, refinement-type invariants.
  - `T2` **Golden Oracle:** Deterministic NumPy/PyTorch forward + backward vectors (`1e-5` `f32`, `1e-12` `f64`) + bit-identical seeded `needs Rng` runs.
  - `T3` **`pkg/verify` Self-Proving:** `f64` finite-difference grad-checks + algebraic/stride/broadcast property fuzzing.
  - `T4` **Seam & Regression:** Real wired modules end-to-end (no mocks) + full repo regression before locking any Gate.
  - Apply `T1–T3` locally inside each Slice (TDD); close every Gate with `[Test] Seam + Regression (T1–T4)`.
- **Continuous 4-way benchmarking (`benchmarks/` + `BENCHMARKS.md`):** Self-contained `benchmarks/.venv` (`NumPy` + `PyTorch CPU`). Always run max optimization on every language: `BLOOD_CPU=native blood build --opt 3`, `clang -O3 -march=native`, `rustc -C opt-level=3 -C target-cpu=native`, and full-speed `NumPy`/`PyTorch CPU` (logging regime, threads, and `max_abs_diff` parity). Delegate C/Rust/Python ports and sequential `benchmarks/run.py` runs to fast worker subagents (Helium).
- **Footer rule:** Always include `[BENCHMARKS.md](file:///home/gl00m/dev-gl00m/bloodspark/BENCHMARKS.md)` in the `FILES` footer alongside `BLUEPRINT.md` and `SCRATCHPAD.md`.
- **Knowledge Graph hub:** `[[AI-CS/dev/BloodSpark|BloodSpark]]` (`/home/gl00m/dev-gl00m/gl00m-agent-brain/AI-CS/dev/BloodSpark.md`).

## v0.1
- **Unified N-D strided `Tensor`:** One N-D `shape`/`strides`/`offset` representation (2D helpers on top, no duplicate `Matrix2D` class).
- **Typed `Storage` seam:** Keep scalar storage behind a `Storage` boundary (`f32`/`f64` in `v0.1`; other dtypes plug in without rewriting `Tensor`).
- **Compute `Backend` seam:** Keep compute behind a `Backend` boundary so SIMD, multi-threading, and GPU backends plug in cleanly.

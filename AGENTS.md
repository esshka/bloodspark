# BloodSpark — Project Rules

- **Thesis & angle:** Standalone, general-purpose pure-Blood (`anomalyco/blood`, **not** `jkindrix/blood`) Machine Learning & Tensor Computing library. Built around Blood's PL superpowers: zero-GC `Arena`-managed memory, refinement-typed invariants + `pkg/verify` differential verification, explicit `needs`/`fails` effects, and honest reproducible benchmarks (vs. NumPy, PyTorch, Rust `candle`).
- **Stack & commands:** Blood `0.0.23` (`~/.blood/bin/blood`, official skill at `~/.blood/toolchains/v0.0.23/share/skill/SKILL.md`). Inner loop: `blood test`; finish gate: `blood check && blood lint && blood test --release`; benchmarks: `blood bench` / `blood build --opt 2`. Python (NumPy/PyTorch) is strictly for golden test oracles and benchmark harnesses—never a runtime dependency.
- **Timeless architecture seams (anti-footgun guardrails):**
  - **Unified N-D strided `Tensor`:** One N-D `shape`/`strides`/`offset` tensor representation; keep 2D as refinement/helper ergonomics on top rather than a separate duplicate `Matrix2D` class.
  - **Typed `Storage` seam:** Never hardcode a single scalar type directly into `Tensor`—keep scalar storage behind a clean `Storage` boundary so dtypes (`f32`, `f64`, `f16`, `bf16`, `i32`, `int8`/`int4`) plug in without rewriting tensor logic.
  - **Compute `Backend` seam:** Never bury raw CPU loops directly inside `Tensor` or autograd—keep compute behind a `Backend` boundary so SIMD, multi-threading, and GPU backends plug in cleanly.
- **4-Layer Testing Pyramid (`T1–T4`):**
  - `T1` **Compile / PL:** Ownership & `Arena` scoping (zero leaked tapes/dangling views), explicit `needs Rng` / `needs Fs` / `fails` effects (pure math enforced by compiler), refinement-type invariants.
  - `T2` **Golden Oracle:** Deterministic NumPy/PyTorch forward + backward reference vectors (`1e-5` `f32`, `1e-12` `f64`) + bit-identical seeded `needs Rng` runs.
  - `T3` **`pkg/verify` Self-Proving:** `f64` finite-difference grad-checks against analytic VJPs + algebraic/stride/broadcast property fuzzing.
  - `T4` **Seam & Regression:** Real wired modules end-to-end (no mocks) + full repo regression before locking any Gate.
  - Apply `T1–T3` locally inside each feature Slice (TDD); close every Gate with a `[Test] Seam + Regression (T1–T4)` Slice.
- **Continuous 4-way benchmarking (`benchmarks/` + `BENCHMARKS.md`):** Keep a dedicated `benchmarks/` suite (`blood/`, `c/`, `rust/`, `python/`, `results.jsonl`, `run.py`) with a self-contained `benchmarks/.venv` (NumPy + PyTorch CPU) comparing **Blood (`--opt 2`/`--opt 3`)**, **C (`clang -O3 -march=native`)**, **Rust (`rustc -C opt-level=3 -C target-cpu=native`)**, and **Python (`NumPy` / `PyTorch CPU`)** at max optimization across small/medium/large shapes (logging regime, threads, `max_abs_diff` parity, and honest wins/losses). Delegate C/Rust/Python ports and sequential `benchmarks/run.py` updates to fast worker subagents (Helium) so main Blood work stays unblocked.
- **Footer rule:** Always include `[BENCHMARKS.md](file:///home/gl00m/dev-gl00m/bloodspark/BENCHMARKS.md)` in the `FILES` status footer alongside `BLUEPRINT.md` and `SCRATCHPAD.md`.
- **Knowledge Graph hub:** `[[AI-CS/dev/BloodSpark|BloodSpark]]` (`/home/gl00m/dev-gl00m/gl00m-agent-brain/AI-CS/dev/BloodSpark.md`).

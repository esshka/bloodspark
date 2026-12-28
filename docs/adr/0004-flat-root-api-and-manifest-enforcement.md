# 0004: Flat `bloodspark.*` Root API with Manifest and Golden-File Enforcement

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Blood `0.0.23` intentionally omits `use` / `pub use` imports. Without a unified root surface, downstream callers would have to memorize internal sub-namespaces (`bloodspark.storage.*`, `bloodspark.tensor.*`, `bloodspark.ops.reduce.*`, etc.), and internal refactors could silently break or drop public entrypoints.

## Decision

Expose a flat root public API in `lib.blood` and mechanically lock it on every `blood test` run:

- **Flat root forwarding surface:** `lib.blood` re-exports every public function directly under `bloodspark.*` as thin, zero-overhead forwarding wrappers over internal modules under `src/`.
- **Typed API manifest:** Every `pub fn` in `lib.blood` must be registered in `tests/invariants/manifest.blood` (`api_manifest()`), specifying its `Category`, `test_file`, `Tier`, and `diff` flag.
- **Automated invariants:** `tests/invariants/api_manifest_tests.blood` enforces on every `blood test`:
  1. Forward/reverse completeness between `lib.blood` and `api_manifest()`.
  2. Zero duplicate manifest entries.
  3. Autograd symmetry (`diff: true` requires a matching `var_<name>` entry).
  4. Proof of wiring (`test_file` exists and calls the public export through `bloodspark.*`).
  5. Zero `.InternalUnit` public-wrapper coverage gaps.
- **Golden API snapshot:** `tests/invariants/api.golden` tracks the exported API surface so accidental public signature removals or drifts are caught immediately in review and CI.

## Consequences

- **Easier:** Ergonomic single-namespace consumption (`bloodspark.*`), guaranteed test wiring for every public export, and mechanical protection against accidental API breakage.
- **Harder:** Adding, renaming, or removing a `pub fn` in `lib.blood` requires updating `tests/invariants/manifest.blood`, its referenced test file, and `tests/invariants/api.golden` in the same change.
- **Constraint:** Never merge a new `pub fn` in `lib.blood` without its manifest entry and public-surface test.

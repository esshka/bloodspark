# 0003: IEEE-754 `NaN` Propagation with Strict Typed Errors on Invalid Reductions

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

When implementing numerical reductions and elementwise kernels, two distinct failure modes arise:

1. **Data-dependent IEEE-754 values:** A tensor already contains `NaN` (e.g., from overflow or invalid input). Silently dropping `NaN` (as some hardware `max` instructions do) diverges from PyTorch and masks numerical corruption.
2. **Domain/shape errors:** A caller asks for `mean` or `mean_axis` on an empty tensor (`numel == 0`), or reduces a 0-D tensor along `axis = 0`. Returning silent `NaN` or special-casing 0-D dimensions hides caller bugs.

## Decision

Separate IEEE-754 value propagation from structural/domain errors:

- **Propagate `NaN` in value ops:** Value operations (`exp`, `relu`, `max`, `max_axis`) propagate IEEE-754 `NaN` to match PyTorch. In `src/ops/reduce.blood`, scalar and SIMD max kernels (`max_nan_f32`, `max_nan_f64`, `simd_max_nan_f32x8`, `simd_max_nan_f64x4`) explicitly preserve `NaN` operands.
- **Return typed errors for invalid reductions:** Operations without a well-defined result fail with explicit typed error structs (`fails { ... }`) rather than returning silent `NaN` or special-casing 0-D shapes:
  - Empty `mean` / `mean_axis` / `max` / `max_axis` fail with `bloodspark.ops.reduce.EmptyReduction { numel }`.
  - Reducing a 0-D tensor along `axis = 0` fails with `bloodspark.layout.AxisOutOfBounds`.
- **Zero silent catch-all arms:** Errors propagate with `?` and are enforced by `blood lint` (`lint[silent_catch]` must stay at `0`).

## Consequences

- **Easier:** Value ops match PyTorch/NumPy `NaN` semantics, while empty reductions and out-of-bounds axes are caught immediately at the API boundary with structured errors.
- **Harder:** Callers must handle typed failure sets on reduction APIs instead of assuming every call returns a tensor.
- **Tradeoff:** Intentional divergence from PyTorch on empty `mean` (typed `EmptyReduction` instead of `NaN`) and 0-D `axis = 0` (typed `AxisOutOfBounds`) is documented and tested explicitly.

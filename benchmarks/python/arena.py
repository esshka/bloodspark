"""Arena & Scalar Baseline Benchmark (Python: NumPy + PyTorch CPU, 1T)."""

import json
import time
import numpy as np
import torch

torch.set_num_threads(1)


def median_ns(samples: list[int]) -> int:
    samples.sort()
    return samples[len(samples) // 2]


def bench(fn, samples_n: int, inner: int) -> tuple[float, float]:
    # Warmup
    out = fn()
    ts: list[int] = []
    for _ in range(samples_n):
        t0 = time.perf_counter_ns()
        for _ in range(inner):
            out = fn()
        ts.append(time.perf_counter_ns() - t0)
    med_us = median_ns(ts) / (inner * 1000.0)
    return med_us, float(out)


# --- NumPy workloads ---
def np_arena_step_50() -> float:
    weights = np.ones(256, dtype=np.float32)
    loss = np.float32(0.0)
    for _ in range(50):
        scratch = np.float32(2.0) * weights
        loss = np.sum(weights * weights, dtype=np.float32)
        weights = weights - np.float32(0.1) * scratch
    return float(loss)


def np_dot_f64_256(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def np_poly_gradcheck_250() -> float:
    h = 1e-6
    x = -10.0 + (np.arange(250, dtype=np.float64) * 20.0) / 249.0
    analytic = 3.0 * x * x - 2.0
    xp = x + h
    xm = x - h
    numeric = ((xp * xp * xp - 2.0 * xp) - (xm * xm * xm - 2.0 * xm)) / (2.0 * h)
    return float(np.max(np.abs(analytic - numeric)))


# --- PyTorch CPU workloads ---
def pt_arena_step_50() -> float:
    weights = torch.ones(256, dtype=torch.float32)
    loss = torch.tensor(0.0, dtype=torch.float32)
    for _ in range(50):
        scratch = 2.0 * weights
        loss = torch.sum(weights * weights)
        weights = weights - 0.1 * scratch
    return float(loss.item())


def pt_dot_f64_256(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b).item())


def pt_poly_gradcheck_250() -> float:
    h = 1e-6
    x = -10.0 + (torch.arange(250, dtype=torch.float64) * 20.0) / 249.0
    analytic = 3.0 * x * x - 2.0
    xp = x + h
    xm = x - h
    numeric = ((xp * xp * xp - 2.0 * xp) - (xm * xm * xm - 2.0 * xm)) / (2.0 * h)
    return float(torch.max(torch.abs(analytic - numeric)).item())


def main() -> None:
    samples_n = 21
    inner_arena = 20
    inner_dot = 500
    inner_grad = 100

    k_np = np.arange(256, dtype=np.float64)
    a_np = (k_np + 1.0) * 0.01
    b_np = (256.0 - k_np) * 0.01

    k_pt = torch.arange(256, dtype=torch.float64)
    a_pt = (k_pt + 1.0) * 0.01
    b_pt = (256.0 - k_pt) * 0.01

    results = [
        ("numpy", "arena_step_50", *bench(np_arena_step_50, samples_n, inner_arena)),
        ("numpy", "dot_f64_256", *bench(lambda: np_dot_f64_256(a_np, b_np), samples_n, inner_dot)),
        ("numpy", "poly_gradcheck_250", *bench(np_poly_gradcheck_250, samples_n, inner_grad)),
        ("pytorch", "arena_step_50", *bench(pt_arena_step_50, samples_n, inner_arena)),
        ("pytorch", "dot_f64_256", *bench(lambda: pt_dot_f64_256(a_pt, b_pt), samples_n, inner_dot)),
        ("pytorch", "poly_gradcheck_250", *bench(pt_poly_gradcheck_250, samples_n, inner_grad)),
    ]

    for engine, op, median_us, checksum in results:
        print(
            json.dumps(
                {
                    "engine": engine,
                    "op": op,
                    "median_us": median_us,
                    "checksum": checksum,
                }
            )
        )


if __name__ == "__main__":
    main()

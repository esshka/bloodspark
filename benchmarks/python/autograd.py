"""Reverse-Mode Autograd Benchmark (Python: NumPy manual bwd + PyTorch CPU autograd, 1T)."""

import json
import time
import numpy as np
import torch

torch.set_num_threads(1)


def median_ns(samples: list[int]) -> int:
    samples.sort()
    return samples[len(samples) // 2]


def checksum_flat(arr: np.ndarray) -> float:
    flat = arr.ravel().astype(np.float64, copy=False)
    w = ((np.arange(flat.size, dtype=np.int64) % 17) + 1).astype(np.float64)
    return float(np.sum(flat * w) / flat.size)


def make_f32(
    shape: tuple[int, ...],
    mul: int,
    add: int,
    mod: int,
    shift: float,
    scale: float,
) -> np.ndarray:
    total = 1
    for dim in shape:
        total *= dim
    idx = np.arange(total, dtype=np.int64)
    arr = (((idx * mul + add) % mod).astype(np.float32) - np.float32(shift)) * np.float32(scale)
    return arr.reshape(shape)


def bench(fn, checksum: float, samples_n: int, inner: int) -> tuple[float, float]:
    # Warmup
    _ = fn()
    ts: list[int] = []
    for _ in range(samples_n):
        t0 = time.perf_counter_ns()
        for _ in range(inner):
            _ = fn()
        ts.append(time.perf_counter_ns() - t0)
    med_us = median_ns(ts) / (inner * 1000.0)
    return med_us, checksum


def run_mlp_case(
    op: str,
    b: int,
    d_in: int,
    h: int,
    d_out: int,
    samples_n: int,
    inner: int,
) -> list[tuple[str, str, float, float]]:
    x_np = make_f32((b, d_in), 31, 7, 1024, 512.0, 0.002)
    w1_np = make_f32((d_in, h), 17, 11, 1024, 512.0, 0.002)
    b1_np = make_f32((h,), 13, 3, 256, 128.0, 0.005)
    w2_np = make_f32((h, d_out), 23, 5, 1024, 512.0, 0.002)
    b2_np = make_f32((d_out,), 19, 1, 256, 128.0, 0.005)

    zero_f32 = np.float32(0.0)
    scale_f32 = np.float32(2.0) / np.float32(b * d_out)

    def np_step():
        z1 = x_np @ w1_np + b1_np
        h1 = np.maximum(z1, zero_f32)
        logits = h1 @ w2_np + b2_np
        loss = np.mean(logits * logits)

        d_logits = logits * scale_f32
        dw2 = h1.T @ d_logits
        db2 = np.sum(d_logits, axis=0)
        dh1 = d_logits @ w2_np.T
        dz1 = np.where(z1 > zero_f32, dh1, zero_f32)
        dw1 = x_np.T @ dz1
        db1 = np.sum(dz1, axis=0)
        return loss, dw1, db1, dw2, db2

    _, dw1_np, db1_np, dw2_np, db2_np = np_step()
    chk_np = (
        checksum_flat(dw1_np)
        + checksum_flat(db1_np)
        + checksum_flat(dw2_np)
        + checksum_flat(db2_np)
    )

    x_pt = torch.from_numpy(x_np.copy())
    w1_pt = torch.from_numpy(w1_np.copy()).requires_grad_(True)
    b1_pt = torch.from_numpy(b1_np.copy()).requires_grad_(True)
    w2_pt = torch.from_numpy(w2_np.copy()).requires_grad_(True)
    b2_pt = torch.from_numpy(b2_np.copy()).requires_grad_(True)

    def pt_step():
        w1_pt.grad = None
        b1_pt.grad = None
        w2_pt.grad = None
        b2_pt.grad = None
        z1 = x_pt @ w1_pt + b1_pt
        h1 = torch.relu(z1)
        logits = h1 @ w2_pt + b2_pt
        loss = (logits * logits).mean()
        loss.backward()
        return loss

    _ = pt_step()
    chk_pt = (
        checksum_flat(w1_pt.grad.detach().contiguous().numpy())
        + checksum_flat(b1_pt.grad.detach().contiguous().numpy())
        + checksum_flat(w2_pt.grad.detach().contiguous().numpy())
        + checksum_flat(b2_pt.grad.detach().contiguous().numpy())
    )

    return [
        ("numpy", op, *bench(np_step, chk_np, samples_n, inner)),
        ("pytorch", op, *bench(pt_step, chk_pt, samples_n, inner)),
    ]


def main() -> None:
    cases = [
        ("mlp_bwd_b32_h64", 32, 64, 64, 16, 25, 20),
        ("mlp_bwd_b64_h128", 64, 128, 128, 32, 25, 5),
    ]

    results: list[tuple[str, str, float, float]] = []
    for op, b, d_in, h, d_out, samples_n, inner in cases:
        results.extend(run_mlp_case(op, b, d_in, h, d_out, samples_n, inner))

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

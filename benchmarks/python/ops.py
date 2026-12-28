"""Core Tensor Ops & GEMM Benchmark (Python: NumPy + PyTorch CPU, 1T)."""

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


def np_softmax_axis1(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=1, keepdims=True)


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


def main() -> None:
    a512_np = make_f32((512, 512), 31, 7, 1024, 512.0, 0.001)
    b512_np = make_f32((512, 512), 17, 11, 1024, 512.0, 0.001)
    bias512_np = make_f32((512,), 13, 3, 256, 128.0, 0.01)
    a64_np = make_f32((64, 64), 31, 7, 1024, 512.0, 0.002)
    b64_np = make_f32((64, 64), 17, 11, 1024, 512.0, 0.002)
    a256_np = make_f32((256, 256), 31, 7, 1024, 512.0, 0.001)
    b256_np = make_f32((256, 256), 17, 11, 1024, 512.0, 0.001)

    a512_pt = torch.from_numpy(a512_np.copy())
    b512_pt = torch.from_numpy(b512_np.copy())
    bias512_pt = torch.from_numpy(bias512_np.copy())
    a64_pt = torch.from_numpy(a64_np.copy())
    b64_pt = torch.from_numpy(b64_np.copy())
    a256_pt = torch.from_numpy(a256_np.copy())
    b256_pt = torch.from_numpy(b256_np.copy())

    zero_f32 = np.float32(0.0)

    ops = [
        (
            "add_contig_262k",
            21,
            40,
            lambda: a512_np + b512_np,
            lambda: a512_pt + b512_pt,
        ),
        (
            "add_bias_512",
            21,
            40,
            lambda: a512_np + bias512_np,
            lambda: a512_pt + bias512_pt,
        ),
        (
            "exp_262k",
            21,
            10,
            lambda: np.exp(a512_np),
            lambda: torch.exp(a512_pt),
        ),
        (
            "sum_axis0_512",
            21,
            40,
            lambda: a512_np.sum(axis=0),
            lambda: a512_pt.sum(dim=0),
        ),
        (
            "relu_262k",
            21,
            40,
            lambda: np.maximum(a512_np, zero_f32),
            lambda: torch.relu(a512_pt),
        ),
        (
            "softmax_512",
            21,
            8,
            lambda: np_softmax_axis1(a512_np),
            lambda: torch.softmax(a512_pt, dim=1),
        ),
        (
            "matmul_64",
            21,
            40,
            lambda: a64_np @ b64_np,
            lambda: a64_pt @ b64_pt,
        ),
        (
            "matmul_256",
            15,
            5,
            lambda: a256_np @ b256_np,
            lambda: a256_pt @ b256_pt,
        ),
        (
            "matmul_512",
            9,
            2,
            lambda: a512_np @ b512_np,
            lambda: a512_pt @ b512_pt,
        ),
    ]

    results = []
    for op, samples_n, inner, np_fn, pt_fn in ops:
        chk_np = checksum_flat(np_fn())
        chk_pt = checksum_flat(pt_fn().contiguous().numpy())
        results.append(("numpy", op, *bench(np_fn, chk_np, samples_n, inner)))
        results.append(("pytorch", op, *bench(pt_fn, chk_pt, samples_n, inner)))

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

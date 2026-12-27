"""G1.1 Contiguous / Strided Materialization Benchmark (Python: NumPy + PyTorch CPU, 1T)."""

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
    return float(np.sum(flat * w))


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
    n = 512
    total = n * n
    samples_n = 21
    inner_tr = 15
    inner_sl = 40
    inner_bc = 40

    idx_mat = np.arange(total, dtype=np.int64)
    mat_np = (((idx_mat * 31 + 7) % 1024).astype(np.float32) - np.float32(512.0)) * np.float32(0.001)
    mat_np = mat_np.reshape(n, n)

    idx_col = np.arange(n, dtype=np.int64)
    col_np = (((idx_col * 13 + 3) % 256).astype(np.float32) - np.float32(128.0)) * np.float32(0.01)
    col_np = col_np.reshape(n, 1)

    mat_pt = torch.from_numpy(mat_np.copy())
    col_pt = torch.from_numpy(col_np.copy())

    # Pre-compute checksums once outside timed loops
    chk_np_tr = checksum_flat(np.ascontiguousarray(mat_np.T))
    chk_np_sl = checksum_flat(np.ascontiguousarray(mat_np[0::2, :]))
    chk_np_bc = checksum_flat(np.ascontiguousarray(np.broadcast_to(col_np, (n, n))))

    chk_pt_tr = checksum_flat(mat_pt.T.contiguous().numpy())
    chk_pt_sl = checksum_flat(mat_pt[0::2, :].contiguous().numpy())
    chk_pt_bc = checksum_flat(col_pt.expand(n, n).contiguous().numpy())

    results = [
        ("numpy", "transpose_contig_512", *bench(lambda: np.ascontiguousarray(mat_np.T), chk_np_tr, samples_n, inner_tr)),
        ("numpy", "slice_contig_512", *bench(lambda: np.ascontiguousarray(mat_np[0::2, :]), chk_np_sl, samples_n, inner_sl)),
        ("numpy", "bcast_contig_512", *bench(lambda: np.ascontiguousarray(np.broadcast_to(col_np, (n, n))), chk_np_bc, samples_n, inner_bc)),
        ("pytorch", "transpose_contig_512", *bench(lambda: mat_pt.T.contiguous(), chk_pt_tr, samples_n, inner_tr)),
        ("pytorch", "slice_contig_512", *bench(lambda: mat_pt[0::2, :].contiguous(), chk_pt_sl, samples_n, inner_sl)),
        ("pytorch", "bcast_contig_512", *bench(lambda: col_pt.expand(n, n).contiguous(), chk_pt_bc, samples_n, inner_bc)),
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

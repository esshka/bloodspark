"""Full 2-Layer MLP Training Step Benchmark (Python: NumPy manual + PyTorch CPU autograd+AdamW, 1T)."""

import json
import math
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


def run_mlp_train_case(
    op: str,
    b: int,
    d_in: int,
    h: int,
    d_out: int,
    samples_n: int,
    inner: int,
) -> list[tuple[str, str, float, float]]:
    x_init = make_f32((b, d_in), 31, 7, 1024, 512.0, 0.002)
    w1_init = make_f32((d_in, h), 17, 11, 1024, 512.0, 0.002)
    b1_init = make_f32((h,), 13, 3, 256, 128.0, 0.005)
    w2_init = make_f32((h, d_out), 23, 5, 1024, 512.0, 0.002)
    b2_init = make_f32((d_out,), 19, 1, 256, 128.0, 0.005)
    y_init = make_f32((b, d_out), 29, 9, 512, 256.0, 0.004)

    # --- NumPy (manual fwd + MSE + bwd + decoupled AdamW) ---
    x_np = x_init.copy()
    y_np = y_init.copy()
    w1_np = w1_init.copy()
    b1_np = b1_init.copy()
    w2_np = w2_init.copy()
    b2_np = b2_init.copy()

    m_w1 = np.zeros_like(w1_np)
    v_w1 = np.zeros_like(w1_np)
    m_b1 = np.zeros_like(b1_np)
    v_b1 = np.zeros_like(b1_np)
    m_w2 = np.zeros_like(w2_np)
    v_w2 = np.zeros_like(w2_np)
    m_b2 = np.zeros_like(b2_np)
    v_b2 = np.zeros_like(b2_np)

    zero_f32 = np.float32(0.0)
    scale_f32 = np.float32(2.0) / np.float32(b * d_out)
    lr = 0.001
    beta1 = 0.9
    beta2 = 0.999
    eps = np.float32(1e-8)
    weight_decay = 0.01
    beta1_f32 = np.float32(beta1)
    beta2_f32 = np.float32(beta2)
    one_minus_b1 = np.float32(1.0 - beta1)
    one_minus_b2 = np.float32(1.0 - beta2)
    decay_f32 = np.float32(1.0 - lr * weight_decay)
    np_step_count = [0]

    def adamw_np(param: np.ndarray, grad: np.ndarray, m: np.ndarray, v: np.ndarray,
                 step_size: np.float32, inv_bc2_sqrt: np.float32) -> None:
        m *= beta1_f32
        m += one_minus_b1 * grad
        v *= beta2_f32
        v += one_minus_b2 * (grad * grad)
        param *= decay_f32
        denom = np.sqrt(v) * inv_bc2_sqrt + eps
        param -= step_size * (m / denom)

    def np_step():
        z1 = x_np @ w1_np + b1_np
        h1 = np.maximum(z1, zero_f32)
        logits = h1 @ w2_np + b2_np
        diff = logits - y_np
        loss = np.mean(diff * diff)

        d_logits = diff * scale_f32
        dw2 = h1.T @ d_logits
        db2 = np.sum(d_logits, axis=0)
        dh1 = d_logits @ w2_np.T
        dz1 = np.where(z1 > zero_f32, dh1, zero_f32)
        dw1 = x_np.T @ dz1
        db1 = np.sum(dz1, axis=0)

        np_step_count[0] += 1
        t = np_step_count[0]
        bc1 = 1.0 - (beta1 ** t)
        bc2 = 1.0 - (beta2 ** t)
        step_size = np.float32(lr / bc1)
        inv_bc2_sqrt = np.float32(1.0 / math.sqrt(bc2))

        adamw_np(w1_np, dw1, m_w1, v_w1, step_size, inv_bc2_sqrt)
        adamw_np(b1_np, db1, m_b1, v_b1, step_size, inv_bc2_sqrt)
        adamw_np(w2_np, dw2, m_w2, v_w2, step_size, inv_bc2_sqrt)
        adamw_np(b2_np, db2, m_b2, v_b2, step_size, inv_bc2_sqrt)
        return loss

    # Step 1 parity checksum from deterministic initial weights & zero m/v
    _ = np_step()
    chk_np = (
        checksum_flat(w1_np)
        + checksum_flat(b1_np)
        + checksum_flat(w2_np)
        + checksum_flat(b2_np)
    )

    # --- PyTorch CPU (autograd + torch.optim.AdamW) ---
    x_pt = torch.from_numpy(x_init.copy())
    y_pt = torch.from_numpy(y_init.copy())
    w1_pt = torch.from_numpy(w1_init.copy()).requires_grad_(True)
    b1_pt = torch.from_numpy(b1_init.copy()).requires_grad_(True)
    w2_pt = torch.from_numpy(w2_init.copy()).requires_grad_(True)
    b2_pt = torch.from_numpy(b2_init.copy()).requires_grad_(True)

    opt = torch.optim.AdamW(
        [w1_pt, b1_pt, w2_pt, b2_pt],
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )

    def pt_step():
        opt.zero_grad(set_to_none=True)
        z1 = x_pt @ w1_pt + b1_pt
        h1 = torch.relu(z1)
        logits = h1 @ w2_pt + b2_pt
        diff = logits - y_pt
        loss = (diff * diff).mean()
        loss.backward()
        opt.step()
        return loss

    # Step 1 parity checksum from deterministic initial weights & zero m/v
    _ = pt_step()
    chk_pt = (
        checksum_flat(w1_pt.detach().contiguous().numpy())
        + checksum_flat(b1_pt.detach().contiguous().numpy())
        + checksum_flat(w2_pt.detach().contiguous().numpy())
        + checksum_flat(b2_pt.detach().contiguous().numpy())
    )

    return [
        ("numpy", op, *bench(np_step, chk_np, samples_n, inner)),
        ("pytorch", op, *bench(pt_step, chk_pt, samples_n, inner)),
    ]


def main() -> None:
    cases = [
        ("mlp_train_b32_h64", 32, 64, 64, 16, 25, 20),
        ("mlp_train_b64_h128", 64, 128, 128, 32, 25, 5),
    ]

    results: list[tuple[str, str, float, float]] = []
    for op, b, d_in, h, d_out, samples_n, inner in cases:
        results.extend(run_mlp_train_case(op, b, d_in, h, d_out, samples_n, inner))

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

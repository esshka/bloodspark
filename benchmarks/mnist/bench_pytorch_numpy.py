"""G3.2 / S3.2.2: PyTorch CPU (1T & default) + NumPy (1T) 5-epoch MNIST 784->128->10 Benchmark."""

import json
import math
import os
import struct
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_idx_images(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return (data.reshape(count, rows * cols).astype(np.float32)) * np.float32(1.0 / 255.0)


def load_idx_labels(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        assert magic == 2049
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)


def run_pytorch(data_dir: str, epochs: int, threads: int, label: str) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(42)

    train_x = torch.from_numpy(load_idx_images(f"{data_dir}/train-images-idx3-ubyte"))
    train_y = torch.from_numpy(load_idx_labels(f"{data_dir}/train-labels-idx1-ubyte"))
    test_x = torch.from_numpy(load_idx_images(f"{data_dir}/t10k-images-idx3-ubyte"))
    test_y = torch.from_numpy(load_idx_labels(f"{data_dir}/t10k-labels-idx1-ubyte"))

    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    n_train = train_x.shape[0]
    batch_size = 64
    gen = torch.Generator().manual_seed(42)

    t0 = time.perf_counter()
    correct = 0
    for _ in range(epochs):
        perm = torch.randperm(n_train, generator=gen)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            bx = train_x[idx]
            by = train_y[idx]
            opt.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
            loss.backward()
            opt.step()

        with torch.no_grad():
            preds = model(test_x).argmax(dim=1)
            correct = int((preds == test_y).sum().item())

    elapsed_s = time.perf_counter() - t0
    total = int(test_y.shape[0])
    return {
        "engine": label,
        "threads": f"{threads}T",
        "epochs": epochs,
        "elapsed_s": round(elapsed_s, 6),
        "ms_per_epoch": round(elapsed_s * 1000.0 / epochs, 3),
        "test_acc_pct": round(100.0 * correct / total, 2),
        "correct": correct,
        "total": total,
    }


def run_numpy(data_dir: str, epochs: int) -> dict:
    rng = np.random.default_rng(42)
    train_x = load_idx_images(f"{data_dir}/train-images-idx3-ubyte")
    train_y = load_idx_labels(f"{data_dir}/train-labels-idx1-ubyte")
    test_x = load_idx_images(f"{data_dir}/t10k-images-idx3-ubyte")
    test_y = load_idx_labels(f"{data_dir}/t10k-labels-idx1-ubyte")

    w1 = (rng.standard_normal((784, 128)) / math.sqrt(784)).astype(np.float32)
    b1 = np.zeros(128, dtype=np.float32)
    w2 = (rng.standard_normal((128, 10)) / math.sqrt(128)).astype(np.float32)
    b2 = np.zeros(10, dtype=np.float32)

    params = [w1, b1, w2, b2]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]

    lr = 1e-3
    wd = 1e-4
    beta1 = np.float32(0.9)
    beta2 = np.float32(0.999)
    one_m_b1 = np.float32(1.0 - 0.9)
    one_m_b2 = np.float32(1.0 - 0.999)
    eps = np.float32(1e-8)
    decay = np.float32(1.0 - lr * wd)
    zero = np.float32(0.0)

    n_train = train_x.shape[0]
    batch_size = 64
    step = 0

    t0 = time.perf_counter()
    correct = 0
    for _ in range(epochs):
        perm = rng.permutation(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            bx = train_x[idx]
            by = train_y[idx]
            bs = bx.shape[0]

            # Forward
            z1 = bx @ w1 + b1
            h1 = np.maximum(z1, zero)
            logits = h1 @ w2 + b2

            # Softmax + cross-entropy gradient
            l_max = logits.max(axis=1, keepdims=True)
            ex = np.exp(logits - l_max)
            probs = ex / ex.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(bs), by] -= np.float32(1.0)
            dlogits *= np.float32(1.0 / bs)

            # Backward
            dw2 = h1.T @ dlogits
            db2 = dlogits.sum(axis=0)
            dh1 = dlogits @ w2.T
            dz1 = dh1 * (z1 > zero)
            dw1 = bx.T @ dz1
            db1 = dz1.sum(axis=0)

            # Decoupled AdamW
            step += 1
            bc1 = 1.0 - (0.9 ** step)
            bc2 = 1.0 - (0.999 ** step)
            step_size = np.float32(lr / bc1)
            inv_bc2_sqrt = np.float32(1.0 / math.sqrt(bc2))

            for p, g, m, v in zip(params, (dw1, db1, dw2, db2), ms, vs):
                m *= beta1
                m += one_m_b1 * g
                v *= beta2
                v += one_m_b2 * (g * g)
                p *= decay
                p -= step_size * m / (np.sqrt(v) * inv_bc2_sqrt + eps)

        # Eval on 10k test set
        h1_te = np.maximum(test_x @ w1 + b1, zero)
        preds = (h1_te @ w2 + b2).argmax(axis=1)
        correct = int((preds == test_y).sum())

    elapsed_s = time.perf_counter() - t0
    total = int(test_y.shape[0])
    return {
        "engine": "numpy",
        "threads": "1T",
        "epochs": epochs,
        "elapsed_s": round(elapsed_s, 6),
        "ms_per_epoch": round(elapsed_s * 1000.0 / epochs, 3),
        "test_acc_pct": round(100.0 * correct / total, 2),
        "correct": correct,
        "total": total,
    }


def main() -> None:
    mode = sys.argv[1]
    data_dir = sys.argv[2] if len(sys.argv) > 2 else "data/mnist"
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 5

    if mode == "pytorch_1t":
        res = run_pytorch(data_dir, epochs, 1, "pytorch_1t")
    elif mode == "pytorch_default":
        res = run_pytorch(data_dir, epochs, torch.get_num_threads(), "pytorch_default")
    elif mode == "numpy":
        res = run_numpy(data_dir, epochs)
    else:
        raise SystemExit(f"unknown mode: {mode}")

    print(json.dumps(res))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""1:1 PyTorch oracle & baseline benchmark for Mirage v1 (SkyNet, CloudNet, TerrainNet).

The Mirage v1 `SkyNet`, `CloudNet`, and `TerrainNet` architectures are frozen
inline below so BloodSpark's benchmark is 100% self-contained and isolated from
live edits in `../mirage`. Shares bit-identical initial weights (`*_init.bspk`)
with BloodSpark and supports:
  - Lockstep exact-weight verification (`verify_model`, unshuffled N steps)
  - Full training benchmark (`train_model`, matched initial weights)
"""
from __future__ import annotations

import argparse
import hashlib
import math
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

BLOODSPARK_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BLOODSPARK_ROOT / "data" / "mirage"

TERRAIN_OUTDOOR_COLS = (3, 4, 5, 8, 9, 11)
TERRAIN_MAX_IRRAD = 4.0


class SkyNet(nn.Module):
    """Frozen Mirage v1 SkyNet: 6 -> 16 -> 16 -> 3 SiLU + Sigmoid MLP (435 params)."""

    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CloudNet(nn.Module):
    """Frozen Mirage v1 CloudNet: 6 -> 12 -> 12 -> 3 SiLU + Sigmoid MLP (279 params)."""

    def __init__(self, hidden: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gate_outdoor_features_torch(x: torch.Tensor) -> torch.Tensor:
    sky = x[:, 7:8]
    t = torch.clamp(sky / 0.05, 0.0, 1.0)
    sky_gate = t * t * (3.0 - 2.0 * t)
    out = x.clone()
    out[:, list(TERRAIN_OUTDOOR_COLS)] = out[:, list(TERRAIN_OUTDOOR_COLS)] * sky_gate
    return out


class TerrainNet(nn.Module):
    """Frozen Mirage v1 TerrainNet: 12 -> 24 -> 24 -> 3 SiLU + 4*sigmoid^2 MLP (987 params)."""

    def __init__(self, h1: int = 24, h2: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(12, h1),
            nn.SiLU(),
            nn.Linear(h1, h2),
            nn.SiLU(),
            nn.Linear(h2, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xg = gate_outdoor_features_torch(x)
        u = torch.sigmoid(self.net(xg))
        return TERRAIN_MAX_IRRAD * (u * u)

MODEL_KEYS = ("skynet", "cloudnet", "terrainnet")
MODEL_DISPLAY = {
    "skynet": "SkyNet",
    "cloudnet": "CloudNet",
    "terrainnet": "TerrainNet",
}


def read_bspk(path: Path) -> dict[str, np.ndarray]:
    """Read a BloodSpark BSPK v1 + SHA-256 file into NumPy arrays."""
    raw = path.read_bytes()
    assert raw[:4] == b"BSPK", f"bad magic in {path}"
    payload, digest = raw[:-32], raw[-32:]
    assert hashlib.sha256(payload).digest() == digest, f"SHA-256 mismatch in {path}"
    ver, n_meta, n_tensors = struct.unpack_from("<III", payload, 4)
    assert ver == 1
    off = 16
    for _ in range(n_meta):
        (klen,) = struct.unpack_from("<I", payload, off)
        off += 4 + klen + 8
    out: dict[str, np.ndarray] = {}
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<I", payload, off)
        off += 4
        name = payload[off : off + nlen].decode("utf-8")
        off += nlen
        dtype_tag, rank = struct.unpack_from("<BB", payload, off)
        off += 2
        shape = struct.unpack_from(f"<{rank}Q", payload, off)
        off += 8 * rank
        numel = 1
        for d in shape:
            numel *= d
        if dtype_tag == 0:
            nbytes = numel * 4
            arr = np.frombuffer(payload, dtype="<f4", count=numel, offset=off).reshape(shape).copy()
        else:
            nbytes = numel * 8
            arr = np.frombuffer(payload, dtype="<f8", count=numel, offset=off).reshape(shape).copy()
        off += nbytes
        out[name] = arr
    return out


def write_bspk(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Write NumPy arrays to a BloodSpark BSPK v1 + SHA-256 file."""
    chunks: list[bytes] = [struct.pack("<4sIII", b"BSPK", 1, 0, len(tensors))]
    for name, arr in tensors.items():
        name_b = name.encode("utf-8")
        if arr.dtype == np.float32:
            dtype_tag = 0
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif arr.dtype == np.float64:
            dtype_tag = 1
            raw = np.ascontiguousarray(arr, dtype="<f8").tobytes()
        else:
            raise ValueError(f"unsupported dtype {arr.dtype} for {name}")
        chunks.append(struct.pack("<I", len(name_b)))
        chunks.append(name_b)
        chunks.append(struct.pack("<BB", dtype_tag, arr.ndim))
        chunks.append(struct.pack(f"<{arr.ndim}Q", *arr.shape))
        chunks.append(raw)
    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).digest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload + digest)
    tmp.replace(path)




def _get_linear_layers(model: nn.Module) -> list[nn.Linear]:
    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    assert len(layers) == 3, f"expected 3 Linear layers, got {len(layers)}"
    return layers


def dump_mlp_weights(model: nn.Module) -> dict[str, np.ndarray]:
    """Export PyTorch 3-layer MLP weights in BloodSpark layout (`[in, out]` weight, `[out]` bias)."""
    out: dict[str, np.ndarray] = {}
    for idx, layer in enumerate(_get_linear_layers(model), start=1):
        out[f"l{idx}.weight"] = np.ascontiguousarray(layer.weight.detach().cpu().numpy().T, dtype=np.float32)
        out[f"l{idx}.bias"] = np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype=np.float32)
    return out


def load_mlp_weights(model: nn.Module, path: Path) -> None:
    """Load BloodSpark `*_init.bspk` weights into a PyTorch 3-layer MLP (bit-identical)."""
    tensors = read_bspk(path)
    with torch.no_grad():
        for idx, layer in enumerate(_get_linear_layers(model), start=1):
            w = torch.from_numpy(np.ascontiguousarray(tensors[f"l{idx}.weight"].T, dtype=np.float32))
            b = torch.from_numpy(np.ascontiguousarray(tensors[f"l{idx}.bias"], dtype=np.float32))
            layer.weight.copy_(w)
            layer.bias.copy_(b)


def ensure_init_weights(data_dir: Path = DATA_DIR, force: bool = False) -> None:
    """Create deterministic PyTorch seed=42 initial checkpoints for all 3 Mirage v1 models."""
    specs = [
        ("skynet", lambda: SkyNet(hidden=16)),
        ("cloudnet", lambda: CloudNet(hidden=12)),
        ("terrainnet", lambda: TerrainNet(h1=24, h2=24)),
    ]
    for key, ctor in specs:
        out_path = data_dir / f"{key}_init.bspk"
        if out_path.exists() and not force:
            continue
        torch.manual_seed(42)
        model = ctor()
        write_bspk(out_path, dump_mlp_weights(model))


def psnr_from_mse(mse: float) -> float:
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def _build_model_and_data(model_key: str, data_dir: Path = DATA_DIR):
    if model_key == "skynet":
        d = read_bspk(data_dir / "skynet.bspk")
        model = SkyNet(hidden=16)
        load_mlp_weights(model, data_dir / "skynet_init.bspk")
        return model, d
    if model_key == "cloudnet":
        d = read_bspk(data_dir / "cloudnet.bspk")
        model = CloudNet(hidden=12)
        load_mlp_weights(model, data_dir / "cloudnet_init.bspk")
        return model, d
    if model_key == "terrainnet":
        d = read_bspk(data_dir / "terrainnet.bspk")
        model = TerrainNet(h1=24, h2=24)
        load_mlp_weights(model, data_dir / "terrainnet_init.bspk")
        return model, d
    raise ValueError(f"unknown model: {model_key}")


def verify_model(model_key: str, steps: int = 10, data_dir: Path = DATA_DIR) -> tuple[float, dict[str, np.ndarray]]:
    """Run `steps` unshuffled steps from `*_init.bspk` and return `(last_loss, updated_weights)`."""
    torch.set_num_threads(1)
    model, d = _build_model_and_data(model_key, data_dir)
    model.train()
    tx, ty = torch.from_numpy(d["X_train"]), torch.from_numpy(d["Y_train"])
    n_train = tx.shape[0]
    last_loss = 0.0

    if model_key == "skynet":
        bs = 4096
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-2, weight_decay=5e-3)
        loss_fn = nn.L1Loss()
        off = 0
        for _ in range(steps):
            if off >= n_train:
                off = 0
            end = min(off + bs, n_train)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(tx[off:end]), ty[off:end])
            last_loss = float(loss.item())
            loss.backward()
            opt.step()
            off += bs
    elif model_key == "cloudnet":
        bs = 1024
        tw = torch.from_numpy(d["W_train"])
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-5)
        smooth_l1 = nn.SmoothL1Loss(beta=0.015, reduction="none")
        off = 0
        for _ in range(steps):
            if off >= n_train:
                off = 0
            end = min(off + bs, n_train)
            opt.zero_grad(set_to_none=True)
            pred = model(tx[off:end])
            by = ty[off:end]
            bw = tw[off:end]
            loss = ((0.5 * smooth_l1(pred, by) + 0.5 * (pred - by) ** 2) * bw).mean()
            last_loss = float(loss.item())
            loss.backward()
            opt.step()
            off += bs
    elif model_key == "terrainnet":
        bs = 2048
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        huber = nn.HuberLoss(delta=0.15)
        off = 0
        for _ in range(steps):
            if off >= n_train:
                off = 0
            end = min(off + bs, n_train)
            opt.zero_grad(set_to_none=True)
            pred = model(tx[off:end])
            tgt = ty[off:end]
            lp = torch.log1p(4.0 * pred)
            lt = torch.log1p(4.0 * tgt)
            loss = huber(lp, lt) + 0.15 * torch.mean((pred - tgt) ** 2)
            last_loss = float(loss.item())
            loss.backward()
            opt.step()
            off += bs

    return last_loss, dump_mlp_weights(model)


def train_model(model_key: str, data_dir: Path = DATA_DIR) -> dict:
    """Run full PyTorch training from `*_init.bspk` and return timing + validation metrics."""
    model, d = _build_model_and_data(model_key, data_dir)
    torch.manual_seed(42)
    tx, ty = torch.from_numpy(d["X_train"]), torch.from_numpy(d["Y_train"])
    vx, vy = torch.from_numpy(d["X_val"]), torch.from_numpy(d["Y_val"])
    n_train = tx.shape[0]

    if model_key == "skynet":
        epochs, batch_size = 60, 4096
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-2, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
        loss_fn = nn.L1Loss()
        t0 = time.perf_counter()
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_train)
            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(tx[idx]), ty[idx])
                loss.backward()
                opt.step()
            sched.step()
        elapsed = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            vp = model(vx)
            v_mae = float(torch.mean(torch.abs(vp - vy)).item())
            v_psnr = psnr_from_mse(float(torch.mean((vp - vy) ** 2).item()))
        return {
            "name": "SkyNet",
            "elapsed_s": elapsed,
            "ms_per_epoch": elapsed * 1000.0 / epochs,
            "samples_per_s": (n_train * epochs) / elapsed,
            "val_mae": v_mae,
            "val_metric2": v_psnr,
            "metric2_name": "val_psnr_db",
        }

    if model_key == "cloudnet":
        epochs, batch_size = 120, 1024
        tw = torch.from_numpy(d["W_train"])
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        smooth_l1 = nn.SmoothL1Loss(beta=0.015, reduction="none")
        t0 = time.perf_counter()
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_train)
            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                bx, by, bw = tx[idx], ty[idx], tw[idx]
                pred = model(bx)
                loss = ((0.5 * smooth_l1(pred, by) + 0.5 * (pred - by) ** 2) * bw).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        elapsed = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            vp = model(vx)
            v_mae = float(torch.mean(torch.abs(vp - vy)).item())
            v_psnr = psnr_from_mse(float(torch.mean((vp - vy) ** 2).item()))
        return {
            "name": "CloudNet",
            "elapsed_s": elapsed,
            "ms_per_epoch": elapsed * 1000.0 / epochs,
            "samples_per_s": (n_train * epochs) / elapsed,
            "val_mae": v_mae,
            "val_metric2": v_psnr,
            "metric2_name": "val_psnr_db",
        }

    if model_key == "terrainnet":
        epochs, batch_size = 180, 2048
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        huber = nn.HuberLoss(delta=0.15)
        t0 = time.perf_counter()
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n_train)
            for i in range(0, n_train, batch_size):
                idx = perm[i : i + batch_size]
                opt.zero_grad(set_to_none=True)
                pred = model(tx[idx])
                tgt = ty[idx]
                lp = torch.log1p(4.0 * pred)
                lt = torch.log1p(4.0 * tgt)
                loss = huber(lp, lt) + 0.15 * torch.mean((pred - tgt) ** 2)
                loss.backward()
                opt.step()
            sched.step()
        elapsed = time.perf_counter() - t0
        model.eval()
        with torch.no_grad():
            vp = model(vx)
            v_mae = float(torch.mean(torch.abs(vp - vy)).item())
            v_log_rmse = float(torch.sqrt(torch.mean((torch.log1p(4.0 * vp) - torch.log1p(4.0 * vy)) ** 2)).item())
        return {
            "name": "TerrainNet",
            "elapsed_s": elapsed,
            "ms_per_epoch": elapsed * 1000.0 / epochs,
            "samples_per_s": (n_train * epochs) / elapsed,
            "val_mae": v_mae,
            "val_metric2": v_log_rmse,
            "metric2_name": "val_log_rmse",
        }

    raise ValueError(f"unknown model: {model_key}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="1", choices=["1", "default"])
    ap.add_argument("--model", default="all", choices=["all", *MODEL_KEYS])
    args = ap.parse_args()
    ensure_init_weights()
    if args.threads == "1":
        torch.set_num_threads(1)
    n_threads = torch.get_num_threads()
    print(f"=== PyTorch Mirage Benchmark (threads={n_threads}) ===")
    models = MODEL_KEYS if args.model == "all" else (args.model,)
    for m in models:
        r = train_model(m)
        extra = (
            f"val_psnr={r['val_metric2']:.2f} dB"
            if r["metric2_name"] == "val_psnr_db"
            else f"val_log_rmse={r['val_metric2']:.5f}"
        )
        print(
            f"{r['name']:10s} | total={r['elapsed_s']:6.2f} s | "
            f"{r['ms_per_epoch']:6.2f} ms/ep | {r['samples_per_s']:10.0f} samp/s | "
            f"val_mae={r['val_mae']:.5f} | {extra}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

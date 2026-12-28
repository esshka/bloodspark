#!/usr/bin/env python3
"""Dataset exporter packing neural-shader coordinate MLP datasets into BloodSpark BSPK v1 files.

Outputs (under gitignored `data/neural_shaders/`):
  - `skynet.bspk`     (X_train, Y_train, X_val, Y_val, X_test, Y_test)
  - `cloudnet.bspk`   (X_train, Y_train, W_train, X_val, Y_val, X_test, Y_test)
  - `terrainnet.bspk` (X_train, Y_train, X_val, Y_val, X_test, Y_test)

Run with:
  benchmarks/.venv/bin/python benchmarks/neural_shaders/export_data.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np

BLOODSPARK_ROOT = Path(__file__).resolve().parent.parent.parent
MIRAGE_ROOT = BLOODSPARK_ROOT.parent / "mirage"
OUT_DIR = BLOODSPARK_ROOT / "data" / "mirage"


def write_bspk(path: Path, tensors: dict[str, np.ndarray], meta: dict[str, int] | None = None) -> None:
    """Write a bit-exact BloodSpark BSPK v1 + SHA-256 binary checkpoint."""
    meta = meta or {}
    buf = bytearray()
    buf += b"BSPK"
    buf += struct.pack("<III", 1, len(meta), len(tensors))
    for k, v in meta.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<I", len(kb))
        buf += kb
        buf += struct.pack("<Q", int(v))
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.float32:
            dtype_tag = 0
            raw = arr.astype("<f4", copy=False).tobytes()
        elif arr.dtype == np.float64:
            dtype_tag = 1
            raw = arr.astype("<f8", copy=False).tobytes()
        else:
            arr = arr.astype("<f4")
            dtype_tag = 0
            raw = arr.tobytes()
        nb = name.encode("utf-8")
        buf += struct.pack("<I", len(nb))
        buf += nb
        buf += struct.pack("<BB", dtype_tag, arr.ndim)
        for dim in arr.shape:
            buf += struct.pack("<Q", int(dim))
        buf += raw
    digest = hashlib.sha256(buf).digest()
    buf += digest
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(buf)
    tmp.replace(path)


def _load_module(script_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    scripts_dir = str(script_path.parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec.loader.exec_module(mod)
    return mod


def export_skynet() -> None:
    mod = _load_module(MIRAGE_ROOT / "scripts" / "train_skynet.py", "mirage_train_skynet")
    np.random.seed(42)
    tx, ty, vx, vy, test_x, test_y, _, _ = mod.load_corpus(
        MIRAGE_ROOT / "data" / "gate1_mirage",
        MIRAGE_ROOT / "data" / "gate1_photon",
        max_per_frame=18000,
    )
    out = OUT_DIR / "skynet.bspk"
    write_bspk(
        out,
        {
            "X_train": tx.astype(np.float32),
            "Y_train": ty.astype(np.float32),
            "X_val": vx.astype(np.float32),
            "Y_val": vy.astype(np.float32),
            "X_test": test_x.astype(np.float32),
            "Y_test": test_y.astype(np.float32),
        },
        meta={"seed": 42, "in_dim": 6, "out_dim": 3},
    )
    print(f"skynet.bspk     | train={tx.shape} val={vx.shape} test={test_x.shape} | {out.stat().st_size / 1024:.1f} KB")


def export_cloudnet() -> None:
    mod = _load_module(MIRAGE_ROOT / "scripts" / "train_cloudnet.py", "mirage_train_cloudnet")
    tr_x, tr_y, tr_w = mod.sample_stratified(100_000, seed=42)
    va_x, va_y, _ = mod.sample_stratified(15_000, seed=1337)
    te_x, te_y, _ = mod.sample_stratified(20_000, seed=9999)
    out = OUT_DIR / "cloudnet.bspk"
    write_bspk(
        out,
        {
            "X_train": tr_x.astype(np.float32),
            "Y_train": tr_y.astype(np.float32),
            "W_train": tr_w.reshape(-1, 1).astype(np.float32),
            "X_val": va_x.astype(np.float32),
            "Y_val": va_y.astype(np.float32),
            "X_test": te_x.astype(np.float32),
            "Y_test": te_y.astype(np.float32),
        },
        meta={"seed": 42, "in_dim": 6, "out_dim": 3},
    )
    print(f"cloudnet.bspk   | train={tr_x.shape} val={va_x.shape} test={te_x.shape} | {out.stat().st_size / 1024:.1f} KB")


def export_terrainnet() -> None:
    d = np.load(MIRAGE_ROOT / "data" / "gate5_terrain_dataset.npz", allow_pickle=True)
    out = OUT_DIR / "terrainnet.bspk"
    write_bspk(
        out,
        {
            "X_train": d["X_train"].astype(np.float32),
            "Y_train": d["Y_train"].astype(np.float32),
            "X_val": d["X_val"].astype(np.float32),
            "Y_val": d["Y_val"].astype(np.float32),
            "X_test": d["X_test"].astype(np.float32),
            "Y_test": d["Y_test"].astype(np.float32),
        },
        meta={"seed": 42, "in_dim": 12, "out_dim": 3},
    )
    print(
        f"terrainnet.bspk | train={d['X_train'].shape} val={d['X_val'].shape} "
        f"test={d['X_test'].shape} | {out.stat().st_size / 1024:.1f} KB"
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_skynet()
    export_cloudnet()
    export_terrainnet()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

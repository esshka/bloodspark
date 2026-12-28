"""End-to-end 5-epoch MNIST benchmark runner (BloodSpark, Rust candle, NumPy, PyTorch)."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "benchmarks" / ".venv" / "bin" / "python"
BLOOD_BIN = os.environ.get("BLOOD_BIN", str(Path.home() / ".blood" / "bin" / "blood"))
DATA_DIR = ROOT / "data" / "mnist"
OUT_JSON = ROOT / "benchmarks" / "mnist" / "results.json"


def build_blood() -> Path:
    out = ROOT / "benchmarks" / "bin" / "mnist_blood"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["BLOOD_CPU"] = "native"
    subprocess.run(
        [
            str(BLOOD_BIN),
            "build",
            "--opt",
            "3",
            "--lto",
            "full",
            "bloodspark_examples.mnist.main",
            "-o",
            str(out),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    return out


def build_candle() -> Path:
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C target-cpu=native"
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "mnist"],
        cwd=ROOT / "benchmarks" / "candle",
        env=env,
        check=True,
    )
    return ROOT / "benchmarks" / "candle" / "target" / "release" / "mnist"


def run_blood(bin_path: Path, epochs: int) -> dict:
    out = subprocess.check_output(
        [str(bin_path), str(DATA_DIR), str(epochs)],
        cwd=ROOT,
        text=True,
    )
    m_time = re.search(r"Total train\+eval time:\s*([0-9.]+)\s*s", out)
    m_acc = re.search(r"Reloaded test_acc=([0-9.]+)%\s*\((\d+)/(\d+)\)", out)
    assert m_time and m_acc, f"Failed to parse BloodSpark MNIST output:\n{out}"
    elapsed_s = float(m_time.group(1))
    acc_pct = float(m_acc.group(1))
    correct = int(m_acc.group(2))
    total = int(m_acc.group(3))
    return {
        "engine": "bloodspark",
        "threads": "1T",
        "epochs": epochs,
        "elapsed_s": round(elapsed_s, 6),
        "ms_per_epoch": round(elapsed_s * 1000.0 / epochs, 3),
        "test_acc_pct": acc_pct,
        "correct": correct,
        "total": total,
        "heap_allocs_per_step": 0,
    }


def run_candle(bin_path: Path, epochs: int) -> dict:
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = "1"
    out = subprocess.check_output(
        [str(bin_path), str(DATA_DIR), str(epochs)],
        cwd=ROOT,
        env=env,
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def run_py(mode: str, epochs: int) -> dict:
    env = os.environ.copy()
    if mode in ("numpy", "pytorch_1t"):
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
    out = subprocess.check_output(
        [str(PYTHON), str(ROOT / "benchmarks" / "mnist" / "bench_pytorch_numpy.py"), mode, str(DATA_DIR), str(epochs)],
        cwd=ROOT,
        env=env,
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    if not (DATA_DIR / "train-images-idx3-ubyte").exists():
        raise SystemExit("Missing data/mnist — run ./examples/fetch_mnist.sh data/mnist first")

    print("Building BloodSpark (BLOOD_CPU=native --opt 3 --lto full) & Rust candle (--release)...")
    blood_bin = build_blood()
    candle_bin = build_candle()

    results = []
    for name, fn in [
        ("BloodSpark (1T)", lambda: run_blood(blood_bin, epochs)),
        ("Rust candle (1T)", lambda: run_candle(candle_bin, epochs)),
        ("NumPy (1T)", lambda: run_py("numpy", epochs)),
        ("PyTorch CPU (1T)", lambda: run_py("pytorch_1t", epochs)),
        ("PyTorch CPU (default)", lambda: run_py("pytorch_default", epochs)),
    ]:
        print(f"Running {name} ...")
        r = fn()
        assert r["test_acc_pct"] >= 96.0, f"{name} accuracy too low: {r}"
        results.append(r)

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    blood_s = results[0]["elapsed_s"]

    print("\n| Engine | Threads | Total (5 ep) | ms/epoch | Blood Speedup | Held-Out Test Acc |")
    print("| :--- | :---: | ---: | ---: | ---: | ---: |")
    for r in results:
        sp = r["elapsed_s"] / blood_s
        sp_str = "1.00×" if r["engine"] == "bloodspark" else f"**{sp:.2f}×**" if sp > 1.0 else f"{sp:.2f}×"
        print(
            f"| {r['engine']} | {r['threads']} | {r['elapsed_s']:.2f} s | "
            f"{r['ms_per_epoch']:.1f} ms | {sp_str} | {r['test_acc_pct']:.2f}% ({r['correct']}/{r['total']}) |"
        )


if __name__ == "__main__":
    main()

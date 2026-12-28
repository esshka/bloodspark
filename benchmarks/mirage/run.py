#!/usr/bin/env python3
"""One-shot rigorous Mirage macro-benchmark CLI for BloodSpark.

Enforces a 3-stage pipeline on every run:
  Stage 1 — Hard Lockstep Parity Gate (unshuffled N steps from bit-identical
            `*_init.bspk` weights; diffs every weight/bias tensor element-by-element
            and aborts immediately if `max_abs_diff > tol`).
  Stage 2 — Full Training Timing Run (auto-rebuilds `mirage_bench` with
            `BLOOD_CPU=native blood build --opt 3 --lto full`, takes median over
            `--runs N`, and optionally refreshes PyTorch `1T` + `16T` baselines).
  Stage 3 — Longitudinal History & Scoreboard (`benchmarks/mirage/results.json`
            + auto-rendered `MIRAGE_BENCHMARKS.md` with deltas vs. baseline & prev).

Usage:
  benchmarks/.venv/bin/python benchmarks/mirage/run.py --verify-only
  benchmarks/.venv/bin/python benchmarks/mirage/run.py --tag g2.6-baseline --with-pytorch
  benchmarks/.venv/bin/python benchmarks/mirage/run.py --tag after-s2.7.1 --runs 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
BLOODSPARK_ROOT = SCRIPT_DIR.parent.parent
DATA_DIR = BLOODSPARK_ROOT / "data" / "mirage"
BIN_PATH = BLOODSPARK_ROOT / "benchmarks" / "bin" / "mirage_bench"
RESULTS_PATH = SCRIPT_DIR / "results.json"
MARKDOWN_PATH = BLOODSPARK_ROOT / "benchmarks" / "mirage" / "README.md"

sys.path.insert(0, str(SCRIPT_DIR))
import bench_pytorch as bp  # noqa: E402


def git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BLOODSPARK_ROOT,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "diff", "--quiet"],
            cwd=BLOODSPARK_ROOT,
        )
        return f"{out}+dirty" if dirty != 0 else out
    except Exception:
        return "unknown"


def build_blood_bench() -> None:
    blood_bin = Path.home() / ".blood" / "bin" / "blood"
    env = os.environ.copy()
    env["BLOOD_CPU"] = "native"
    cmd = [
        str(blood_bin),
        "build",
        "--opt",
        "3",
        "--lto",
        "full",
        "mirage_bench.main",
        "-o",
        str(BIN_PATH),
    ]
    print(f"[build] BLOOD_CPU=native {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=SCRIPT_DIR, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise SystemExit(f"Blood build failed with exit code {res.returncode}")
    print(f"[build] ok -> {BIN_PATH.relative_to(BLOODSPARK_ROOT)}")


def parse_kv_line(prefix: str, stdout: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for line in stdout.splitlines():
        if not line.startswith(prefix + "|"):
            continue
        parts = line.split("|")
        model_name = parts[1]
        kv: dict[str, str] = {}
        for item in parts[2:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        out[model_name.lower()] = kv
    return out


def run_verify_gate(models: tuple[str, ...], steps: int, tol: float) -> dict[str, dict]:
    print(f"\n=== Stage 1: Exact-Weight Lockstep Parity Gate ({steps} steps, tol={tol:.1e}) ===")
    cmd = [str(BIN_PATH), "verify", "all" if len(models) == 3 else models[0], str(DATA_DIR), str(steps)]
    res = subprocess.run(cmd, cwd=BLOODSPARK_ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr, file=sys.stderr)
        raise SystemExit(f"Blood verify failed with exit code {res.returncode}")

    blood_verify = parse_kv_line("VERIFY", res.stdout)
    report: dict[str, dict] = {}
    all_ok = True

    for m in models:
        pt_loss, pt_weights = bp.verify_model(m, steps=steps, data_dir=DATA_DIR)
        bl_weights = bp.read_bspk(DATA_DIR / f"{m}_blood_verify.bspk")
        bl_loss = float(blood_verify[m]["last_loss"])
        loss_diff = abs(bl_loss - pt_loss)

        per_tensor: dict[str, float] = {}
        max_w_diff = 0.0
        worst_tensor = ""
        for k, pt_arr in pt_weights.items():
            bl_arr = bl_weights[k]
            assert pt_arr.shape == bl_arr.shape, f"{m}.{k} shape mismatch: {bl_arr.shape} vs {pt_arr.shape}"
            diff = float(np.max(np.abs(bl_arr.astype(np.float64) - pt_arr.astype(np.float64))))
            per_tensor[k] = diff
            if diff > max_w_diff:
                max_w_diff = diff
                worst_tensor = k

        passed = (max_w_diff <= tol) and (loss_diff <= tol)
        all_ok = all_ok and passed
        status = "PASS" if passed else "FAIL"
        print(
            f"  {bp.MODEL_DISPLAY[m]:10s} | {status:4s} | "
            f"loss_blood={bl_loss:.6f} vs pt={pt_loss:.6f} (diff={loss_diff:.2e}) | "
            f"max_weight_diff={max_w_diff:.2e} ({worst_tensor})"
        )
        if not passed:
            for k, d in per_tensor.items():
                mark = " <-- DIVERGED" if d > tol else ""
                print(f"      {k:10s}: max_abs_diff = {d:.3e}{mark}")

        report[m] = {
            "passed": passed,
            "steps": steps,
            "loss_blood": bl_loss,
            "loss_pytorch": pt_loss,
            "loss_diff": loss_diff,
            "max_weight_diff": max_w_diff,
            "worst_tensor": worst_tensor,
            "per_tensor_diff": per_tensor,
        }

    if not all_ok:
        raise SystemExit("\n[ABORT] Stage 1 exact-weight parity gate FAILED. Fix math divergence before benchmarking.")
    print("[gate] All models passed exact-weight lockstep parity.\n")
    return report


def run_blood_train(models: tuple[str, ...], runs: int) -> dict[str, dict]:
    print(f"=== Stage 2a: BloodSpark Full Training (1T, 0 heap allocs/step, runs={runs}) ===")
    per_model_runs: dict[str, list[dict]] = {m: [] for m in models}
    arg_model = "all" if len(models) == 3 else models[0]
    for r_idx in range(runs):
        cmd = [str(BIN_PATH), "train", arg_model, str(DATA_DIR)]
        res = subprocess.run(cmd, cwd=BLOODSPARK_ROOT, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            raise SystemExit(f"Blood train failed on run {r_idx + 1}")
        parsed = parse_kv_line("TRAIN", res.stdout)
        for m in models:
            kv = parsed[m]
            rec = {
                "elapsed_s": float(kv["elapsed_s"]),
                "ms_per_epoch": float(kv["ms_per_ep"]),
                "samples_per_s": float(kv["samp_per_s"]),
                "val_mae": float(kv["val_mae"]),
                "val_metric2": float(kv["val_metric2"]),
                "allocs": int(kv["allocs"]),
            }
            per_model_runs[m].append(rec)
            print(
                f"  [run {r_idx + 1}/{runs}] {bp.MODEL_DISPLAY[m]:10s} | "
                f"{rec['elapsed_s']:6.2f} s | {rec['ms_per_epoch']:6.2f} ms/ep | "
                f"val_mae={rec['val_mae']:.5f} | metric2={rec['val_metric2']:.4f}"
            )

    summary: dict[str, dict] = {}
    for m in models:
        times = [r["elapsed_s"] for r in per_model_runs[m]]
        med_s = statistics.median(times)
        # Pick the run closest to the median for consistent paired fields
        best = min(per_model_runs[m], key=lambda r: abs(r["elapsed_s"] - med_s))
        summary[m] = {
            **best,
            "elapsed_s": med_s,
            "all_runs_s": times,
        }
    return summary


def run_pytorch_baselines(models: tuple[str, ...]) -> dict[str, dict]:
    out: dict[str, dict] = {"1t": {}, "mt": {}}
    print("\n=== Stage 2b: PyTorch CPU Baselines (1T & Default MT) ===")
    for mode_key, threads_arg in (("1t", "1"), ("mt", "default")):
        if threads_arg == "1":
            torch.set_num_threads(1)
        else:
            torch.set_num_threads(os.cpu_count() or 1)
        n_threads = torch.get_num_threads()
        out[f"{mode_key}_threads"] = n_threads
        print(f"  -- PyTorch threads={n_threads} --")
        for m in models:
            r = bp.train_model(m, data_dir=DATA_DIR)
            out[mode_key][m] = r
            print(
                f"  {r['name']:10s} | {r['elapsed_s']:6.2f} s | "
                f"{r['ms_per_epoch']:6.2f} ms/ep | val_mae={r['val_mae']:.5f} | "
                f"{r['metric2_name']}={r['val_metric2']:.4f}"
            )
    return out


def load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return {"pytorch": None, "history": []}


def save_results(data: dict) -> None:
    RESULTS_PATH.write_text(json.dumps(data, indent=2) + "\n")


def render_markdown(data: dict) -> None:
    pt = data.get("pytorch")
    history = data.get("history", [])
    latest = history[-1] if history else None
    baseline = history[0] if history else None

    lines: list[str] = [
        "# BloodSpark — Mirage MLP Retraining Benchmarks",
        "",
        "> **Goal:** Rigorous, reproducible end-to-end macro-benchmark retraining the three Mirage neural shader MLPs (`SkyNet`, `CloudNet`, `TerrainNet`) in pure BloodSpark (`needs { std.sys.Fs }`, `0` heap allocs/step) vs. PyTorch CPU.",
        "> **One-shot runner:** `benchmarks/.venv/bin/python benchmarks/mirage/run.py --tag <label>` (enforces exact-weight lockstep parity `< 1e-5` before recording any timing).",
        "",
        "## Workloads",
        "",
        "| Model | Architecture | Params | Activations | Loss | Optimizer & Schedule | Batch × Epochs |",
        "| :--- | :--- | ---: | :--- | :--- | :--- | :--- |",
        "| **SkyNet** | `6 → 16 → 16 → 3` | 435 | `SiLU` + `Sigmoid` | `L1Loss` | `AdamW(lr=1.2e-2, wd=5e-3)` + Cosine | `4096 × 60` |",
        "| **CloudNet** | `6 → 12 → 12 → 3` | 279 | `SiLU` + `Sigmoid` | Weighted `SmoothL1(β=0.015)` | `AdamW(lr=4e-3, wd=1e-5)` + Cosine | `1024 × 120` |",
        "| **TerrainNet** | `12 → 24 → 24 → 3` | 987 | `SiLU` | `Huber(δ=0.15)` | `AdamW(lr=4e-3, wd=1e-4)` + Cosine | `2048 × 180` |",
        "",
    ]

    if latest and pt:
        mt_t = pt.get("mt_threads", "MT")
        lines += [
            f"## Latest Verified Run (`{latest['tag']}` · `{latest['git_sha']}` · {latest['timestamp']})",
            "",
            "| Model | BloodSpark (`1T`) | PyTorch (`1T`) | PyTorch (`" + str(mt_t) + "T`) | vs PT `1T` | vs PT `" + str(mt_t) + "T` | 10-Step Weight Diff | Blood Val Metric | PT Val Metric | Allocs/Step |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in bp.MODEL_KEYS:
            if m not in latest["blood"]:
                continue
            b = latest["blood"][m]
            p1 = pt["1t"].get(m)
            pm = pt["mt"].get(m)
            v = latest["verify"].get(m, {})
            wdiff = f"`{v['max_weight_diff']:.2e}` ✅" if v.get("passed") else "FAIL ❌"
            if p1 and pm:
                vs1 = f"**{p1['elapsed_s'] / b['elapsed_s']:.2f}×**" if b["elapsed_s"] <= p1["elapsed_s"] else f"{p1['elapsed_s'] / b['elapsed_s']:.2f}×"
                vsm = f"**{pm['elapsed_s'] / b['elapsed_s']:.2f}×**" if b["elapsed_s"] <= pm["elapsed_s"] else f"{pm['elapsed_s'] / b['elapsed_s']:.2f}×"
                p1_str = f"{p1['elapsed_s']:.2f} s (`{p1['ms_per_epoch']:.1f} ms/ep`)"
                pm_str = f"{pm['elapsed_s']:.2f} s (`{pm['ms_per_epoch']:.1f} ms/ep`)"
                if m == "terrainnet":
                    b_val = f"`{b['val_mae']:.4f}` / `{b['val_metric2']:.4f} logRMSE`"
                    p_val = f"`{p1['val_mae']:.4f}` / `{p1['val_metric2']:.4f} logRMSE`"
                else:
                    b_val = f"`{b['val_mae']:.5f}` / `{b['val_metric2']:.2f} dB`"
                    p_val = f"`{p1['val_mae']:.5f}` / `{p1['val_metric2']:.2f} dB`"
            else:
                vs1 = vsm = p1_str = pm_str = p_val = "—"
                b_val = f"`{b['val_mae']:.5f}` / `{b['val_metric2']:.3f}`"
            b_str = f"{b['elapsed_s']:.2f} s (`{b['ms_per_epoch']:.1f} ms/ep`)"
            lines.append(
                f"| **{bp.MODEL_DISPLAY[m]}** | {b_str} | {p1_str} | {pm_str} | {vs1} | {vsm} | {wdiff} | {b_val} | {p_val} | `{b['allocs']}` ✅ |"
            )
        lines.append("")

    if history:
        lines += [
            "## Longitudinal Progression History",
            "",
            "| Tag | Commit | SkyNet (`1T`) | CloudNet (`1T`) | TerrainNet (`1T`) | Avg Speedup vs Baseline |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for idx, entry in enumerate(history):
            prev = history[idx - 1] if idx > 0 else None
            cells = []
            speedups = []
            for m in bp.MODEL_KEYS:
                if m not in entry["blood"]:
                    cells.append("—")
                    continue
                cur = entry["blood"][m]["elapsed_s"]
                if baseline and m in baseline["blood"] and idx > 0:
                    base_s = baseline["blood"][m]["elapsed_s"]
                    speedups.append(base_s / cur)
                    pct = (cur - prev["blood"][m]["elapsed_s"]) / prev["blood"][m]["elapsed_s"] * 100.0 if (prev and m in prev["blood"]) else 0.0
                    flag = " ⚠️" if pct > 3.0 else (" ✅" if pct < -3.0 else "")
                    cells.append(f"{cur:.2f} s ({pct:+.1f}%{flag})")
                else:
                    cells.append(f"{cur:.2f} s")
            avg_sp = f"**{statistics.mean(speedups):.2f}×**" if speedups else "1.00× (baseline)"
            lines.append(f"| `{entry['tag']}` | `{entry['git_sha']}` | {cells[0]} | {cells[1]} | {cells[2]} | {avg_sp} |")
        lines.append("")

    MARKDOWN_PATH.write_text("\n".join(lines) + "\n")
    print(f"[render] updated {MARKDOWN_PATH.relative_to(BLOODSPARK_ROOT)}")


def main() -> int:
    ap = argparse.ArgumentParser(description="BloodSpark rigorous Mirage macro-benchmark CLI")
    ap.add_argument("--tag", default="dev", help="Milestone/slice tag for longitudinal history (e.g. g2.6-baseline)")
    ap.add_argument("--model", default="all", choices=["all", *bp.MODEL_KEYS])
    ap.add_argument("--runs", type=int, default=1, help="Number of BloodSpark training runs (median taken)")
    ap.add_argument("--verify-steps", type=int, default=10, help="Number of lockstep steps in Stage 1 parity gate")
    ap.add_argument("--tol", type=float, default=1e-5, help="Max abs weight/loss diff allowed in Stage 1")
    ap.add_argument("--verify-only", action="store_true", help="Run only build + Stage 1 parity gate")
    ap.add_argument("--with-pytorch", action="store_true", help="Re-run PyTorch 1T & MT baselines")
    ap.add_argument("--no-record", action="store_true", help="Do not append to results.json / MIRAGE_BENCHMARKS.md")
    args = ap.parse_args()

    models = bp.MODEL_KEYS if args.model == "all" else (args.model,)
    bp.ensure_init_weights(DATA_DIR)
    build_blood_bench()
    verify_report = run_verify_gate(models, steps=args.verify_steps, tol=args.tol)

    if args.verify_only:
        return 0

    blood_summary = run_blood_train(models, runs=args.runs)
    data = load_results()
    if args.with_pytorch or data.get("pytorch") is None:
        data["pytorch"] = run_pytorch_baselines(bp.MODEL_KEYS)

    if not args.no_record:
        entry = {
            "tag": args.tag,
            "git_sha": git_sha(),
            "timestamp": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "runs": args.runs,
            "verify": verify_report,
            "blood": blood_summary,
        }
        # Replace existing entry if same tag, else append
        hist = data.get("history", [])
        replaced = False
        for i, h in enumerate(hist):
            if h.get("tag") == args.tag:
                hist[i] = entry
                replaced = True
                break
        if not replaced:
            hist.append(entry)
        data["history"] = hist
        save_results(data)
        render_markdown(data)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

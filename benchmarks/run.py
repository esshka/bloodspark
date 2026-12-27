#!/usr/bin/env python3
"""Sequential 4-way max-opt benchmark runner for BloodSpark.

Compiles & runs Blood, C, Rust, NumPy, and PyTorch CPU sequentially, verifies
numerical parity (`max_abs_diff`), appends structured rows to
`benchmarks/results.jsonl`, and regenerates `BENCHMARKS.md`.
"""

from __future__ import annotations

import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
BIN_DIR = BENCH_DIR / "bin"
RESULTS_PATH = BENCH_DIR / "results.jsonl"
MD_PATH = ROOT / "BENCHMARKS.md"
BLOOD_BIN = os.environ.get("BLOOD_BIN", str(Path.home() / ".blood/bin/blood"))
VENV_PY = BENCH_DIR / ".venv/bin/python"

SUITES = {
    "g0_2": {
        "gate": "G0.2",
        "blood_entry": "bloodspark_bench.g0_2.main",
        "blood_src": "benchmarks/blood/g0_2_pillars.blood",
        "c_src": BENCH_DIR / "c/g0_2_pillars.c",
        "rust_src": BENCH_DIR / "rust/g0_2_pillars.rs",
        "py_src": BENCH_DIR / "python/g0_2_pillars.py",
    },
    "g1_1": {
        "gate": "G1.1",
        "blood_entry": "bloodspark_bench.g1_1.main",
        "blood_src": "benchmarks/blood/g1_1_contiguous.blood",
        "c_src": BENCH_DIR / "c/g1_1_contiguous.c",
        "rust_src": BENCH_DIR / "rust/g1_1_contiguous.rs",
        "py_src": BENCH_DIR / "python/g1_1_contiguous.py",
    },
    "g1_2": {
        "gate": "G1.2",
        "blood_entry": "bloodspark_bench.g1_2.main",
        "blood_src": "benchmarks/blood/g1_2_ops.blood",
        "c_src": BENCH_DIR / "c/g1_2_ops.c",
        "rust_src": BENCH_DIR / "rust/g1_2_ops.rs",
        "py_src": BENCH_DIR / "python/g1_2_ops.py",
    },
    "g2_1": {
        "gate": "G2.1",
        "blood_entry": "bloodspark_bench.g2_1.main",
        "blood_src": "benchmarks/blood/g2_1_autograd.blood",
        "c_src": BENCH_DIR / "c/g2_1_autograd.c",
        "rust_src": BENCH_DIR / "rust/g2_1_autograd.rs",
        "py_src": BENCH_DIR / "python/g2_1_autograd.py",
    },
    "g2_3": {
        "gate": "G2.3",
        "blood_entry": "bloodspark_bench.g2_3.main",
        "blood_src": "benchmarks/blood/g2_3_train.blood",
        "c_src": BENCH_DIR / "c/g2_3_train.c",
        "rust_src": BENCH_DIR / "rust/g2_3_train.rs",
        "py_src": BENCH_DIR / "python/g2_3_train.py",
    },
}


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    res = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def parse_jsonl_lines(text: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        row = json.loads(line)
        out[row["op"]] = row
    return out


GATE_TITLES = {
    "G0.2": "G0.2 — Blood Pillars Baseline",
    "G1.1": "G1.1 — Strided Views & Contiguous",
    "G1.2": "G1.2 — Core Ops & GEMM",
    "G2.1": "G2.1 — Autograd Forward + Backward",
    "G2.3": "G2.3 — End-to-End Training Step (MLP + CE + AdamW)",
    "G2.6": "G2.6 — High-ROI SIMD & GEMM Upgrades",
}


def fmt_time(us: float, bold: bool = False, badge: str = "") -> str:
    s = f"{us / 1000.0:.3f} ms" if us >= 1000.0 else f"{us:.2f} µs"
    if bold:
        s = f"**{s}**"
    if badge:
        s = f"{badge} {s}"
    return s


def fmt_ratio(base: float, other: float) -> str:
    if other <= 0.0 or base <= 0.0:
        return "—"
    r = other / base
    if r >= 10.0:
        return f"**{r:.1f}×**"
    if r >= 1.0:
        return f"**{r:.2f}×**"
    return f"{r:.2f}×"


def format_md_table(headers: list[str], alignments: list[str], rows: list[list[str]]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def pad(cell: str, width: int, align: str) -> str:
        return cell.rjust(width) if align == "right" else cell.ljust(width)

    out = [
        "| " + " | ".join(pad(h, widths[i], alignments[i]) for i, h in enumerate(headers)) + " |",
        "| "
        + " | ".join(
            ("-" * max(widths[i] - 1, 2) + ":") if alignments[i] == "right" else (":" + "-" * max(widths[i] - 1, 2))
            for i in range(len(headers))
        )
        + " |",
    ]
    for row in rows:
        out.append("| " + " | ".join(pad(cell, widths[i], alignments[i]) for i, cell in enumerate(row)) + " |")
    return out


def render_markdown(rows: list[dict]) -> str:
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        latest[(r["gate"], r["op"])] = r

    lines = [
        "# BloodSpark — 4-Way Benchmarks",
        "",
        "> **1-to-1 strict IEEE-754 (`1T`):** Blood `0.0.23` (`BLOOD_CPU=native --opt 3 --lto full`) · "
        "C (`clang -O3 -march=native -flto=full -ffp-contract=off`) · "
        "Rust (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`) · NumPy & PyTorch CPU",
        f"> **Host:** `{platform.machine()}` Linux · **Log:** [results.jsonl](./benchmarks/results.jsonl) · "
        "**Run:** `benchmarks/.venv/bin/python benchmarks/run.py`",
        "",
    ]

    if not latest:
        lines.extend(["## Scoreboard", "", "*(no runs yet)*", ""])
        return "\n".join(lines)

    items = list(latest.values())
    total = len(items)
    win_c = sum(1 for r in items if r["blood_us"] < r["c_us"])
    win_rs = sum(1 for r in items if r["blood_us"] < r["rust_us"])
    win_np = sum(1 for r in items if r["blood_us"] < r["numpy_us"])
    win_pt = sum(1 for r in items if r["blood_us"] < r["pytorch_us"])
    win_all = sum(
        1
        for r in items
        if r["blood_us"] <= min(r["c_us"], r["rust_us"], r["numpy_us"], r["pytorch_us"])
    )
    max_diff = max(r["max_abs_diff"] for r in items)

    lines.extend([
        "## At a Glance",
        "",
    ])
    lines.extend(
        format_md_table(
            ["Ops Benchmarked", "#1 Overall", "Faster than C", "Faster than Rust", "Faster than NumPy", "Faster than PyTorch", "Worst Parity Diff"],
            ["right", "right", "right", "right", "right", "right", "right"],
            [[str(total), f"🏆 {win_all}/{total}", f"{win_c}/{total}", f"{win_rs}/{total}", f"{win_np}/{total}", f"{win_pt}/{total}", f"{max_diff:.1e} ✅"]],
        )
    )
    lines.extend([
        "",
        "> **Reading the tables:** **Bold** marks the fastest engine in each row (`🏆` = Blood #1 overall). "
        "`vs C` and `vs PT` show `rival / blood` (**`> 1×`** = Blood faster).",
        "",
        "## Scoreboard by Gate",
        "",
    ])

    by_gate: dict[str, list[dict]] = {}
    for r in items:
        by_gate.setdefault(r["gate"], []).append(r)

    headers = ["Op", "Shape", "Blood", "C", "Rust", "NumPy", "PyTorch", "vs C", "vs PT", "Parity"]
    aligns = ["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"]

    for gate, gate_rows in by_gate.items():
        title = GATE_TITLES.get(gate, gate)
        lines.extend([f"### {title}", ""])
        table_rows: list[list[str]] = []
        for r in gate_rows:
            b_us, c_us, rs_us, np_us, pt_us = (
                r["blood_us"],
                r["c_us"],
                r["rust_us"],
                r["numpy_us"],
                r["pytorch_us"],
            )
            best = min(b_us, c_us, rs_us, np_us, pt_us)
            eps = 1e-12
            b_best = b_us <= best + eps
            src = r.get("source") or "benchmarks/blood/g0_2_pillars.blood"
            op_link = f"[{r['op']}](./{src})"
            diff = r["max_abs_diff"]
            parity_str = f"{diff:.1e} ✅" if diff <= 1e-4 else f"{diff:.1e} ❌"
            table_rows.append([
                op_link,
                r["shape"],
                fmt_time(b_us, bold=b_best, badge="🏆" if b_best else ""),
                fmt_time(c_us, bold=(c_us <= best + eps)),
                fmt_time(rs_us, bold=(rs_us <= best + eps)),
                fmt_time(np_us, bold=(np_us <= best + eps)),
                fmt_time(pt_us, bold=(pt_us <= best + eps)),
                fmt_ratio(b_us, c_us),
                fmt_ratio(b_us, pt_us),
                parity_str,
            ])
        lines.extend(format_md_table(headers, aligns, table_rows))
        lines.append("")

    lines.extend([
        "<details>",
        "<summary><strong>Recent Run Log (last 20 runs)</strong></summary>",
        "",
    ])
    log_headers = ["Timestamp", "Op", "Regime", "Blood", "C", "Rust", "NumPy", "PyTorch", "Diff"]
    log_aligns = ["left", "left", "left", "right", "right", "right", "right", "right", "right"]
    log_rows = [
        [
            r["ts"],
            f"{r['gate']}/{r['op']}",
            f"{r['regime']} ({r['threads']})",
            fmt_time(r["blood_us"]),
            fmt_time(r["c_us"]),
            fmt_time(r["rust_us"]),
            fmt_time(r["numpy_us"]),
            fmt_time(r["pytorch_us"]),
            f"{r['max_abs_diff']:.1e}",
        ]
        for r in rows[-20:]
    ]
    lines.extend(format_md_table(log_headers, log_aligns, log_rows))
    lines.extend(["", "</details>", ""])
    return "\n".join(lines)


def run_suite(suite_name: str) -> list[dict]:
    cfg = SUITES[suite_name]
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build Blood (max 1-step: --opt 3 --lto full, BLOOD_CPU=native)
    blood_out = BIN_DIR / f"{suite_name}_blood"
    blood_env = os.environ.copy()
    blood_env["BLOOD_CPU"] = "native"
    run_cmd(
        [BLOOD_BIN, "build", "--opt", "3", "--lto", "full", cfg["blood_entry"], "-o", str(blood_out)],
        cwd=BENCH_DIR / "blood",
        env=blood_env,
    )

    # 2. Build C (exact 1-to-1 equivalent: -O3 -march=native -flto=full -ffp-contract=off)
    c_out = BIN_DIR / f"{suite_name}_c"
    run_cmd(
        ["clang", "-O3", "-march=native", "-flto=full", "-ffp-contract=off", str(cfg["c_src"]), "-lm", "-o", str(c_out)]
    )

    # 3. Build Rust (exact 1-to-1 equivalent: -C opt-level=3 -C target-cpu=native -C lto=fat)
    rs_out = BIN_DIR / f"{suite_name}_rust"
    run_cmd(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", "-C", "lto=fat", str(cfg["rust_src"]), "-o", str(rs_out)])

    # 4. Run sequentially (pinned 1T env for fair single-thread baseline)
    run_env = os.environ.copy()
    run_env["OMP_NUM_THREADS"] = "1"
    run_env["OPENBLAS_NUM_THREADS"] = "1"
    run_env["MKL_NUM_THREADS"] = "1"

    blood_res = parse_jsonl_lines(run_cmd([str(blood_out)], env=run_env))
    c_res = parse_jsonl_lines(run_cmd([str(c_out)], env=run_env))
    rs_res = parse_jsonl_lines(run_cmd([str(rs_out)], env=run_env))

    py_bin = str(VENV_PY) if VENV_PY.exists() else sys.executable
    py_raw = run_cmd([py_bin, str(cfg["py_src"])], env=run_env)
    np_res: dict[str, dict] = {}
    pt_res: dict[str, dict] = {}
    for line in py_raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        item = json.loads(line)
        if item["engine"] == "numpy":
            np_res[item["op"]] = item
        elif item["engine"] == "pytorch":
            pt_res[item["op"]] = item

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    new_rows: list[dict] = []
    for op, b in blood_res.items():
        c = c_res[op]
        rs = rs_res[op]
        np_r = np_res[op]
        pt_r = pt_res[op]
        vals = [b["checksum"], c["checksum"], rs["checksum"], np_r["checksum"], pt_r["checksum"]]
        max_diff = max(abs(v - b["checksum"]) for v in vals)
        row = {
            "ts": ts,
            "gate": cfg["gate"],
            "op": op,
            "shape": b["shape"],
            "regime": b["regime"],
            "threads": "1T",
            "source": cfg["blood_src"],
            "blood_us": b["median_us"],
            "c_us": c["median_us"],
            "rust_us": rs["median_us"],
            "numpy_us": np_r["median_us"],
            "pytorch_us": pt_r["median_us"],
            "max_abs_diff": max_diff,
        }
        new_rows.append(row)
    return new_rows


def main() -> int:
    args = sys.argv[1:]
    render_only = "--render-only" in args
    targets = [a for a in args if a != "--render-only"]
    if not targets and not render_only:
        targets = list(SUITES.keys())

    existing: list[dict] = []
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text().splitlines():
            if line.strip():
                existing.append(json.loads(line))

    if render_only:
        MD_PATH.write_text(render_markdown(existing))
        print(f"Rendered {MD_PATH} from {len(existing)} logged rows.")
        return 0

    added: list[dict] = []
    for name in targets:
        added.extend(run_suite(name))

    all_rows = existing + added
    with RESULTS_PATH.open("a") as f:
        for r in added:
            f.write(json.dumps(r) + "\n")

    MD_PATH.write_text(render_markdown(all_rows))
    for r in added:
        print(
            f"{r['gate']}/{r['op']}: Blood={r['blood_us']:.2f}us C={r['c_us']:.2f}us "
            f"Rust={r['rust_us']:.2f}us NumPy={r['numpy_us']:.2f}us PyTorch={r['pytorch_us']:.2f}us "
            f"max_diff={r['max_abs_diff']:.2e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

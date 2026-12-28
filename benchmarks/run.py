#!/usr/bin/env python3
"""Sequential 5-way strict-IEEE-754 benchmark runner for BloodSpark.

Compiles & runs Blood, C, Rust, NumPy, and PyTorch CPU sequentially (1T),
verifies numerical parity (`max_abs_diff`), appends structured rows to
`benchmarks/results.jsonl`, and updates the micro-benchmark section inside
`benchmarks/README.md`.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
BIN_DIR = BENCH_DIR / "bin"
RESULTS_PATH = BENCH_DIR / "results.jsonl"
MD_PATH = BENCH_DIR / "README.md"
BLOOD_BIN = os.environ.get("BLOOD_BIN", str(Path.home() / ".blood/bin/blood"))
VENV_PY = BENCH_DIR / ".venv/bin/python"

START_MARKER = "<!-- MICRO_BENCHMARKS_START -->"
END_MARKER = "<!-- MICRO_BENCHMARKS_END -->"

SUITES = {
    "arena": {
        "title": "Arena & Scalar Baselines",
        "blood_entry": "bloodspark_bench.arena.main",
        "blood_src": "blood/arena.blood",
        "c_src": BENCH_DIR / "c/arena.c",
        "rust_src": BENCH_DIR / "rust/arena.rs",
        "py_src": BENCH_DIR / "python/arena.py",
    },
    "views": {
        "title": "Strided Views & Contiguous Copy",
        "blood_entry": "bloodspark_bench.views.main",
        "blood_src": "blood/views.blood",
        "c_src": BENCH_DIR / "c/views.c",
        "rust_src": BENCH_DIR / "rust/views.rs",
        "py_src": BENCH_DIR / "python/views.py",
    },
    "ops": {
        "title": "Core Tensor Ops & MatMul",
        "blood_entry": "bloodspark_bench.ops.main",
        "blood_src": "blood/ops.blood",
        "c_src": BENCH_DIR / "c/ops.c",
        "rust_src": BENCH_DIR / "rust/ops.rs",
        "py_src": BENCH_DIR / "python/ops.py",
    },
    "autograd": {
        "title": "Reverse-Mode Autograd (Forward + Backward)",
        "blood_entry": "bloodspark_bench.autograd.main",
        "blood_src": "blood/autograd.blood",
        "c_src": BENCH_DIR / "c/autograd.c",
        "rust_src": BENCH_DIR / "rust/autograd.rs",
        "py_src": BENCH_DIR / "python/autograd.py",
    },
    "mlp_step": {
        "title": "2-Layer MLP Training Step (Forward + Loss + Backward + AdamW)",
        "blood_entry": "bloodspark_bench.mlp_step.main",
        "blood_src": "blood/mlp_step.blood",
        "c_src": BENCH_DIR / "c/mlp_step.c",
        "rust_src": BENCH_DIR / "rust/mlp_step.rs",
        "py_src": BENCH_DIR / "python/mlp_step.py",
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


def fmt_time(us: float, bold: bool = False) -> str:
    s = f"{us:,.2f} µs"
    return f"**{s}**" if bold else s


def fmt_ratio(base: float, other: float) -> str:
    if other <= 0.0 or base <= 0.0:
        return "—"
    r = other / base
    if r >= 10.0:
        return f"**{r:.1f}x**"
    if r >= 1.0:
        return f"**{r:.2f}x**"
    return f"{r:.2f}x"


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


def render_micro_section(rows: list[dict]) -> str:
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        suite = r.get("suite") or r.get("gate", "ops")
        latest[(suite, r["op"])] = r

    if not latest:
        return "*(no micro-benchmark runs recorded yet)*"

    by_suite: dict[str, list[dict]] = {}
    for (suite, _), r in latest.items():
        by_suite.setdefault(suite, []).append(r)

    headers = ["Op", "Shape", "Blood", "C", "Rust", "NumPy", "PyTorch", "vs C", "vs PT", "Max Diff"]
    aligns = ["left", "left", "right", "right", "right", "right", "right", "right", "right", "right"]

    lines: list[str] = [
        "Bold marks the fastest single-threaded (`1T`) engine in each row. `vs C` and `vs PT` report `rival / blood` (`> 1x` means BloodSpark is faster).",
        "",
    ]

    for suite in SUITES:
        suite_rows = by_suite.get(suite)
        if not suite_rows:
            continue
        lines.extend([f"### {SUITES[suite]['title']}", ""])
        table_rows: list[list[str]] = []
        for r in suite_rows:
            b_us, c_us, rs_us, np_us, pt_us = (
                r["blood_us"],
                r["c_us"],
                r["rust_us"],
                r["numpy_us"],
                r["pytorch_us"],
            )
            best = min(b_us, c_us, rs_us, np_us, pt_us)
            eps = 1e-12
            src = r.get("source") or SUITES[suite]["blood_src"]
            if src.startswith("benchmarks/"):
                src = src[len("benchmarks/"):]
            op_link = f"[`{r['op']}`](./{src})"
            table_rows.append([
                op_link,
                f"`{r['shape']}`",
                fmt_time(b_us, bold=(b_us <= best + eps)),
                fmt_time(c_us, bold=(c_us <= best + eps)),
                fmt_time(rs_us, bold=(rs_us <= best + eps)),
                fmt_time(np_us, bold=(np_us <= best + eps)),
                fmt_time(pt_us, bold=(pt_us <= best + eps)),
                fmt_ratio(b_us, c_us),
                fmt_ratio(b_us, pt_us),
                f"`{r['max_abs_diff']:.1e}`",
            ])
        lines.extend(format_md_table(headers, aligns, table_rows))
        lines.append("")

    return "\n".join(lines).rstrip()


def update_markdown(rows: list[dict]) -> None:
    section = f"{START_MARKER}\n\n{render_micro_section(rows)}\n\n{END_MARKER}"
    if MD_PATH.exists():
        text = MD_PATH.read_text()
        if START_MARKER in text and END_MARKER in text:
            head, _, rest = text.partition(START_MARKER)
            _, _, tail = rest.partition(END_MARKER)
            MD_PATH.write_text(head + section + tail)
            return
    MD_PATH.write_text("# Benchmarks\n\n" + section + "\n")


def run_suite(suite_name: str) -> list[dict]:
    cfg = SUITES[suite_name]
    BIN_DIR.mkdir(parents=True, exist_ok=True)

    blood_out = BIN_DIR / f"{suite_name}_blood"
    blood_env = os.environ.copy()
    blood_env["BLOOD_CPU"] = "native"
    run_cmd(
        [BLOOD_BIN, "build", "--opt", "3", "--lto", "full", cfg["blood_entry"], "-o", str(blood_out)],
        cwd=BENCH_DIR / "blood",
        env=blood_env,
    )

    c_out = BIN_DIR / f"{suite_name}_c"
    run_cmd(
        ["clang", "-O3", "-march=native", "-flto=full", "-ffp-contract=off", str(cfg["c_src"]), "-lm", "-o", str(c_out)]
    )

    rs_out = BIN_DIR / f"{suite_name}_rust"
    run_cmd(["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", "-C", "lto=fat", str(cfg["rust_src"]), "-o", str(rs_out)])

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
            "suite": suite_name,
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
    targets: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--render-only":
            i += 1
            continue
        if a in ("--suite", "--gate") and i + 1 < len(args):
            targets.append(args[i + 1])
            i += 2
            continue
        targets.append(a)
        i += 1

    if not targets and not render_only:
        targets = list(SUITES.keys())

    for t in targets:
        if t not in SUITES:
            raise SystemExit(f"Unknown suite '{t}'. Available suites: {', '.join(SUITES)}")

    existing: list[dict] = []
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text().splitlines():
            if line.strip():
                existing.append(json.loads(line))

    if render_only:
        update_markdown(existing)
        print(f"Rendered {MD_PATH} from {len(existing)} logged rows.")
        return 0

    added: list[dict] = []
    for name in targets:
        added.extend(run_suite(name))

    all_rows = existing + added
    with RESULTS_PATH.open("a") as f:
        for r in added:
            f.write(json.dumps(r) + "\n")

    update_markdown(all_rows)
    for r in added:
        print(
            f"{r['suite']}/{r['op']}: Blood={r['blood_us']:.2f}us C={r['c_us']:.2f}us "
            f"Rust={r['rust_us']:.2f}us NumPy={r['numpy_us']:.2f}us PyTorch={r['pytorch_us']:.2f}us "
            f"max_diff={r['max_abs_diff']:.2e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

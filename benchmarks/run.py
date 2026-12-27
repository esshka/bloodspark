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


def fmt_time(us: float) -> str:
    if us >= 1000.0:
        return f"`{us / 1000.0:.3f} ms`"
    return f"`{us:.2f} µs`"


def fmt_ratio(base: float, other: float) -> str:
    if other <= 0.0 or base <= 0.0:
        return "—"
    r = other / base
    return f"`{r:.2f}×`"


def render_markdown(rows: list[dict]) -> str:
    latest: dict[tuple[str, str], dict] = {}
    for r in rows:
        latest[(r["gate"], r["op"])] = r

    lines = [
        "# BloodSpark — 4-Way Benchmarks",
        "",
        "> **Blood-max 1-to-1 flags (strict IEEE-754, `1T`):** Blood `0.0.23` (`BLOOD_CPU=native --opt 3 --lto full`) · C (`clang -O3 -march=native -flto=full -ffp-contract=off`) · Rust (`rustc -C opt-level=3 -C target-cpu=native -C lto=fat`) · `NumPy` & `PyTorch CPU`",
        f"> **Host:** `{platform.machine()}` Linux · **Log:** [results.jsonl](./benchmarks/results.jsonl) · **Run:** `benchmarks/.venv/bin/python benchmarks/run.py`",
        "",
        "## Scoreboard",
        "",
        "| Op (`Shape`) | Blood | C | Rust | NumPy | PyTorch | vs C / PT | Diff | Source |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    if not latest:
        lines.append("| *(no runs yet)* | — | — | — | — | — | — | — | — |")
    else:
        for (_, _), r in latest.items():
            b_us = r["blood_us"]
            c_us = r["c_us"]
            rs_us = r["rust_us"]
            np_us = r["numpy_us"]
            pt_us = r["pytorch_us"]
            diff = r["max_abs_diff"]
            parity_str = f"`{diff:.1e}` ✅" if diff <= 1e-4 else f"`{diff:.1e}` ❌"
            vs_c = f"{c_us / b_us:.2f}×" if b_us > 0 else "—"
            vs_pt = f"{pt_us / b_us:.1f}×" if b_us > 0 else "—"
            src = r.get("source") or "benchmarks/blood/g0_2_pillars.blood"
            src_name = Path(src).name
            lines.append(
                f"| `{r['gate']}` `{r['op']}` (`{r['shape']}`) | "
                f"{fmt_time(b_us)} | {fmt_time(c_us)} | {fmt_time(rs_us)} | "
                f"{fmt_time(np_us)} | {fmt_time(pt_us)} | "
                f"`{vs_c}` / `{vs_pt}` | {parity_str} | [{src_name}](./{src}) |"
            )

    lines.extend([
        "",
        "> **Ratios (`vs C / PT`):** `rival_time / blood_time` (`> 1×` = Blood faster, `< 1×` = rival faster).",
        "",
        "## Run Log",
        "",
    ])
    for r in rows[-20:]:
        lines.append(
            f"- `{r['ts']}` · `{r['gate']}/{r['op']}` (`{r['shape']}`, {r['regime']}, {r['threads']}): "
            f"Blood {fmt_time(r['blood_us'])}, C {fmt_time(r['c_us'])}, Rust {fmt_time(r['rust_us'])}, "
            f"NumPy {fmt_time(r['numpy_us'])}, PyTorch {fmt_time(r['pytorch_us'])} (diff `{r['max_abs_diff']:.1e}`)"
        )
    lines.append("")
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
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(SUITES.keys())
    existing: list[dict] = []
    if RESULTS_PATH.exists():
        for line in RESULTS_PATH.read_text().splitlines():
            if line.strip():
                existing.append(json.loads(line))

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

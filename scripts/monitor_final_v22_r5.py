#!/usr/bin/env python3
"""Live terminal monitor for the FINAL v2.2 R5 dual-GPU tmux campaign."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _gpu_status() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        return out.strip()
    except Exception as exc:
        return f"nvidia-smi unavailable: {exc}"


def _tail_line(path: Path) -> str:
    if not path.is_file():
        return "(no log yet)"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return lines[-1] if lines else "(empty)"


def render_dashboard(run_dir: Path) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    free_gib = shutil.disk_usage(str(run_dir if run_dir.exists() else Path.cwd())).free / (1024**3)
    stage_file = run_dir / "logs" / "active_wave.txt"
    active_wave = stage_file.read_text(encoding="utf-8").strip() if stage_file.is_file() else "init"

    q1_cnt = _count_jsonl(run_dir / "contract_3090.jsonl") + _count_jsonl(run_dir / "contract_a4000.jsonl")
    br_cnt = _count_jsonl(run_dir / "bridge_3090.jsonl") + _count_jsonl(run_dir / "bridge_a4000.jsonl")
    q2_cnt = _count_jsonl(run_dir / "parity.jsonl")

    f1f2_done = len(list((run_dir / "f1_f2_parts").glob("*.done"))) if (run_dir / "f1_f2_parts").is_dir() else 0
    f3_traj = 0
    if (run_dir / "f3_traj13k.jsonl.gz").is_file():
        import gzip
        with gzip.open(run_dir / "f3_traj13k.jsonl.gz", "rt", encoding="utf-8") as f:
            f3_traj = sum(1 for l in f if l.strip())
    f3_3k = len(list((run_dir / "f3_parts").glob("*.a1_3k.parquet"))) if (run_dir / "f3_parts").is_dir() else 0
    f3_13c = len(list((run_dir / "f3_parts").glob("*.a1_13k_c.parquet"))) if (run_dir / "f3_parts").is_dir() else 0
    f3_13a = len(list((run_dir / "f3_parts").glob("*.a1b_a.parquet"))) if (run_dir / "f3_parts").is_dir() else 0

    a2m_vids = 0
    if (run_dir / "a2m_msd.parquet").is_file():
        try:
            import pandas as pd
            a2m_vids = int(pd.read_parquet(run_dir / "a2m_msd.parquet", columns=["sample_id"])["sample_id"].nunique())
        except Exception:
            pass
    b3_cnt = _count_jsonl(run_dir / "f4_b3_profile.jsonl")
    b2_cnt = _count_jsonl(run_dir / "f4_b2_tree.jsonl")

    gate_str = "pending"
    if (run_dir / "wave0_gate.json").is_file():
        g = json.loads((run_dir / "wave0_gate.json").read_text(encoding="utf-8"))
        gate_str = "PASS" if g.get("passed") else "FAIL"

    # Weighted completed GPU cases vs 1,859
    done_cases = q1_cnt + br_cnt + q2_cnt + f1f2_done * 37 + f3_traj + f3_3k * 4 + f3_13c * 10 + f3_13a * 4 + a2m_vids * 5 + b3_cnt + b2_cnt
    pct = 100.0 * done_cases / 1859.0
    complete_flag = " [COMPLETE]" if (run_dir / ".r5_complete").is_file() else ""

    lines = [
        f"=== FINAL v2.2 R5 Monitor ({now}){complete_flag} ===",
        f"Active wave: {active_wave} | Wave 0 gate: {gate_str} | Free disk: {free_gib:.2f} GiB",
        f"Progress (cases): ~{done_cases} / 1859 ({pct:.1f}%)",
        "",
        f"  Wave 0  : Q1={q1_cnt}/36 | Bridge={br_cnt}/18 | Q2={q2_cnt}/20",
        f"  Wave 1a : F1+F2={f1f2_done}/25 vid (925 ca) | F3 Traj={f3_traj}/50 3K={f3_3k}/25 13C={f3_13c}/25 A1b={f3_13a}/25 (500 ca)",
        f"  Wave 1b : A2-M={a2m_vids}/10 vid (50 ca)",
        f"  Wave 2  : F4-B3={b3_cnt}/210 | F4-B2={b2_cnt}/100 (310 ca, 3090 excl)",
        "",
        "GPUs (idx, name, util%, mem_used/tot MiB, tempC, powerW):",
        _gpu_status(),
        "",
        f"GPU0 last: {_tail_line(run_dir / 'logs' / 'gpu0.log')[:140]}",
        f"GPU1 last: {_tail_line(run_dir / 'logs' / 'gpu1.log')[:140]}",
        f"Orch last: {_tail_line(run_dir / 'logs' / 'orchestrator.log')[:140]}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/final_v22_r5"))
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    while True:
        if not args.once:
            os.system("clear")
        print(render_dashboard(run_dir), flush=True)
        if args.once:
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

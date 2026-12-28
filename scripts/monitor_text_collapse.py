"""Live terminal monitor for the Option 1 Text vs Visual collapse tmux campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import pandas as pd


def _gpu_status() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        lines = []
        for raw in out.strip().splitlines():
            idx, name, util, mem_u, mem_t = [x.strip() for x in raw.split(",")]
            lines.append(f"  GPU{idx} {name}: util={util}% mem={mem_u}/{mem_t} MiB")
        return "\n".join(lines)
    except Exception as exc:
        return f"  GPU status error: {exc}"


def _queue_counts(qdir: Path) -> str:
    parts = []
    for sub in ("pending", "running", "done", "failed"):
        p = qdir / sub
        n = len([x for x in p.iterdir() if x.is_file()]) if p.is_dir() else 0
        parts.append(f"{sub}={n}")
    return " ".join(parts)


def _parquet_summary(raw_dir: Path) -> str:
    if not raw_dir.is_dir():
        return "  (no raw parquets yet)"
    files = sorted(raw_dir.glob("*.parquet"))
    if not files:
        return "  (no raw parquets yet)"
    lines = []
    for f in files:
        try:
            df = pd.read_parquet(f, columns=["sample_id", "length", "accepted_prefix"])
            n_pairs = len(df.drop_duplicates(["sample_id", "length"]))
            tau_m = float(df["accepted_prefix"].mean()) if not df.empty else float("nan")
            lines.append(f"  {f.name:42s} pairs={n_pairs:4d} rows={len(df):6d} mean_tau={tau_m:.3f}")
        except Exception:
            lines.append(f"  {f.name:42s} (writing...)")
    return "\n".join(lines[-16:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    while True:
        wave = (run_dir / "logs" / "active_wave.txt")
        wave_s = wave.read_text(encoding="utf-8").strip() if wave.is_file() else "starting"
        done_flag = (run_dir / ".campaign_complete").is_file()
        print("\033[2J\033[H", end="")
        print(f"=== Text Collapse Campaign Monitor ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")
        print(f"Run dir : {run_dir}")
        print(f"Wave    : {wave_s}  |  Complete: {done_flag}")
        print(f"Queue   : {_queue_counts(run_dir / 'queue')}")
        print("GPUs:")
        print(_gpu_status())
        print("Parquets (latest 16):")
        print(_parquet_summary(run_dir / "raw"))
        sum_log = run_dir / "logs" / "summary.log"
        if sum_log.is_file():
            tail = sum_log.read_text(encoding="utf-8").splitlines()[-8:]
            print("Recent summary.log:")
            for line in tail:
                print(f"  {line}")
        if done_flag:
            print("\nALL WAVES COMPLETE. Exiting monitor.")
            return 0
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())

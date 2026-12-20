#!/usr/bin/env python3
"""Live terminal monitor for the Visual x Text cross-retention tmux campaign."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time


def _count_dir(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(1 for p in path.iterdir() if p.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=10)
    args = parser.parse_args()

    qdir = args.run_dir / "queue"
    log_dir = args.run_dir / "logs"

    while True:
        os.system("clear")
        free_gib = shutil.disk_usage(str(args.run_dir)).free / (1024**3)
        print(f"=== Visual x Text Cross-Retention Monitor | {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
        print(f"Run dir: {args.run_dir} | Free disk: {free_gib:.2f} GiB")
        print(
            f"Queue: pending={_count_dir(qdir / 'pending')} "
            f"running={_count_dir(qdir / 'running')} "
            f"done={_count_dir(qdir / 'done')} "
            f"failed={_count_dir(qdir / 'failed')}"
        )
        running_items = sorted(p.name for p in (qdir / "running").glob("*")) if (qdir / "running").is_dir() else []
        if running_items:
            print("Running:", ", ".join(running_items))
        print("\n--- GPUs ---")
        subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
            check=False,
        )
        summary_log = log_dir / "summary.log"
        if summary_log.is_file():
            print("\n--- Recent Summary ---")
            lines = summary_log.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in lines[-10:]:
                print(line)
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())

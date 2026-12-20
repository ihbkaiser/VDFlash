"""Live terminal monitor for FINAL v2.2 R6 tmux session."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import time


def _count_glob(path: Path, pat: str) -> int:
    return len(list(path.glob(pat))) if path.is_dir() else 0


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for ln in f if ln.strip())


def _gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        return out
    except Exception as exc:
        return f"nvidia-smi error: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("results/final_v22_r6"))
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()
    rdir = args.run_dir.resolve()
    while True:
        wave_f = rdir / "logs" / "active_wave.txt"
        wave = wave_f.read_text(encoding="utf-8").strip() if wave_f.is_file() else "init"
        f12_done = _count_glob(rdir / "f1_f2_parts", "*.done")
        f3_done = _count_glob(rdir / "f3_parts", "*.done")
        s1_lines = _count_lines(rdir / "stream1_mcq.jsonl")
        e6_lines = _count_lines(rdir / "e6_stream2_profile.jsonl")
        free_g = shutil.disk_usage(rdir).free / (1024**3)
        print(
            f"\n[{time.strftime('%H:%M:%S')}] WAVE={wave} | free={free_g:.1f}GiB | "
            f"F1+F2={f12_done}/100 | F3={f3_done}/100 | Stream1={s1_lines}/400 | E6_S2={e6_lines}/160",
            flush=True,
        )
        print(_gpu_summary(), flush=True)
        if (rdir / ".r6_complete").is_file():
            print("=== R6 COMPLETE ===", flush=True)
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

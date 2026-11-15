"""Exercise the shell launcher's cache-before-train control flow without a GPU."""

import os
from pathlib import Path
import shutil
import subprocess
import pytest


@pytest.mark.parametrize("smoke", [True, False])
def test_launcher_caches_teacher_before_training(tmp_path, smoke):
    repo = Path(__file__).resolve().parents[1]
    workspace = tmp_path / "workspace"
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "configs").mkdir()
    shutil.copyfile(repo / "scripts/run_visual10_selfdistill_b200.sh",
                    workspace / "scripts/run_visual10_selfdistill_b200.sh")
    python = workspace / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$FAKE_CALLS"\n', encoding="utf-8")
    python.chmod(0o755)
    raw = workspace / "data/dflash-posttraining/raw"
    raw.mkdir(parents=True)
    (raw / "input").touch()
    checkpoint = workspace / "checkpoints/phase2-dflash/qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    processed = workspace / "data/dflash-posttraining/processed"
    if smoke:
        processed = processed / "smoke"
    (processed / "manifests").mkdir(parents=True)
    (processed / "manifests/train.jsonl").touch()
    (processed / "responses").mkdir()
    for split in ("train", "validation", "test"):
        (processed / f"responses/{split}.jsonl").touch()
        (processed / f"responses/{split}.jsonl.meta.json").write_text('{"status": "complete"}')
    calls = workspace / "calls.txt"
    env = {**os.environ, "FAKE_CALLS": str(calls), "NUM_GPUS": "2"}
    for name in ("DATA_ROOT", "RAW_DATA_ROOT", "PREPARED_DATA_ROOT", "FEATURES_DIR",
                 "TEACHER_FEATURES_DIR", "CHECKPOINTS_ROOT", "PYTHON_BIN"):
        env.pop(name, None)
    result = subprocess.run(
        ["bash", str(workspace / "scripts/run_visual10_selfdistill_b200.sh"),
         "--smoke-only" if smoke else "--no-smoke", "--skip-download"],
        cwd=workspace, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    commands = calls.read_text().splitlines()
    target = next(i for i, c in enumerate(commands) if "cache_visual10_selfdistill_features" in c)
    teacher = next(i for i, c in enumerate(commands) if "cache_visual10_teacher" in c)
    train = next(i for i, c in enumerate(commands) if "specforge.cli train" in c)
    assert target < teacher < train
    assert "--nproc_per_node=2" in commands[target]
    assert "--nproc_per_node=2" in commands[teacher]
    config_name = "run_visual10_smoke.yaml" if smoke else "run_visual10_full.yaml"
    config = (workspace / "configs" / config_name).read_text()
    assert "dflash_offline_teacher: true" in config
    assert str(processed / "teacher_features/train") in config
    if not smoke:
        evaluation = next(c for c in commands if "evaluate_visual10_selfdistill" in c)
        assert "production-visual10-latest" in evaluation

"""Tests for the Qwen2.5-VL LLaVA training launcher."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT_DIR / "train_qwen25vl_dflash_llava_68k.sh"


class LlavaLauncherTest(unittest.TestCase):
    def _run_capture(self, skip_preflight: str) -> subprocess.CompletedProcess[str]:
        with tempfile.TemporaryDirectory() as directory:
            artifact_root = Path(directory)
            (artifact_root / "manifest.jsonl").touch()
            env = {
                **os.environ,
                "ARTIFACT_ROOT": str(artifact_root),
                "IMAGE_ROOT": str(artifact_root / "images"),
                "PYTHON_BIN": "/bin/echo",
                "SKIP_PREFLIGHT": skip_preflight,
                "TARGET_MODEL_PATH": str(artifact_root / "target"),
            }
            return subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "capture"],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

    def test_skip_preflight_goes_directly_to_capture(self):
        result = self._run_capture("1")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Skipping LLaVA preflight", result.stdout)
        self.assertNotIn("preflight_llava_caption.py", result.stdout)
        self.assertIn("prepare_llava_caption_hidden_states.py", result.stdout)
        self.assertIn("--sglang-mem-fraction-static 0.4", result.stdout)
        self.assertIn("--batch-size 16", result.stdout)
        self.assertIn("--num-preprocess-workers 8", result.stdout)
        self.assertIn("--num-io-threads 8", result.stdout)

    def test_preflight_runs_by_default(self):
        result = self._run_capture("0")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("preflight_llava_caption.py", result.stdout)
        self.assertIn("--capture-batch-size 16", result.stdout)
        self.assertIn("prepare_llava_caption_hidden_states.py", result.stdout)

    def test_capture_resume_uses_metadata_only_cache_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_root = Path(directory)
            (artifact_root / "manifest.jsonl").touch()
            row_dir = artifact_root / "hidden_states" / "rows_0-2000"
            row_dir.mkdir(parents=True)
            (row_dir / "data_0.ckpt").write_bytes(b"partial record")
            env = {
                **os.environ,
                "ARTIFACT_ROOT": str(artifact_root),
                "IMAGE_ROOT": str(artifact_root / "images"),
                "PYTHON_BIN": "/bin/echo",
                "SKIP_PREFLIGHT": "1",
                "TARGET_MODEL_PATH": str(artifact_root / "target"),
            }

            result = subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "capture", "--resume"],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("validate_hidden_state_cache.py", result.stdout)
        self.assertIn("--metadata-only", result.stdout)

    def test_capture_without_resume_rejects_existing_cache_before_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_root = Path(directory)
            (artifact_root / "manifest.jsonl").touch()
            row_dir = artifact_root / "hidden_states" / "rows_0-2000"
            row_dir.mkdir(parents=True)
            (row_dir / "data_0.ckpt").write_bytes(b"existing cache")
            result = subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "capture"],
                env={
                    **os.environ,
                    "ARTIFACT_ROOT": str(artifact_root),
                    "IMAGE_ROOT": str(artifact_root / "images"),
                    "PYTHON_BIN": "/bin/echo",
                    "SKIP_PREFLIGHT": "1",
                    "TARGET_MODEL_PATH": str(artifact_root / "target"),
                },
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pass --resume", result.stderr)
        self.assertNotIn("validate_hidden_state_cache.py", result.stdout)

    def test_7b_capture_uses_7b_draft_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_root = Path(directory)
            (artifact_root / "manifest.jsonl").touch()
            env = {
                **os.environ,
                "ARTIFACT_ROOT": str(artifact_root),
                "IMAGE_ROOT": str(artifact_root / "images"),
                "PYTHON_BIN": "/bin/echo",
                "SKIP_PREFLIGHT": "1",
                "SPECFORGE_MODEL_SIZE": "7b",
                "TARGET_MODEL_PATH": str(artifact_root / "target-7b"),
            }

            result = subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "capture"],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("configs/qwen2.5-vl-7b-dflash.json", result.stdout)
        self.assertNotIn("configs/qwen2.5-vl-3b-dflash.json", result.stdout)

    def test_explicit_sparrow_config_is_used_without_materializing_legacy_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.jsonl").touch()
            stub = root / "python_stub.sh"
            real_python = sys.executable
            stub.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${1:-}\" == *'/Dflash_sparrow/validate_config.py' ]]; then\n"
                f"  exec '{real_python}' \"$@\"\n"
                "fi\n"
                "exec /bin/echo \"$@\"\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            config = (
                Path(__file__).resolve().parents[3]
                / "Dflash_sparrow"
                / "configs"
                / "qwen2.5-vl-7b-sparrow-v2.json"
            )
            env = {
                **os.environ,
                "ARTIFACT_ROOT": str(root),
                "IMAGE_ROOT": str(root / "images"),
                "PYTHON_BIN": str(stub),
                "SKIP_PREFLIGHT": "1",
                "SPECFORGE_MODEL_SIZE": "7b",
                "TARGET_MODEL_PATH": str(root / "target-7b"),
            }

            result = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "--phase",
                    "capture",
                    "--draft-config",
                    str(config),
                ],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(str(config), result.stdout)
        self.assertIn("sparrow-v2-d3", result.stdout)
        self.assertFalse((root / "draft_config_phase2.json").exists())

    def test_sparrow_train_reuses_or_creates_payload_integrity_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.jsonl").touch()
            (root / "hidden_states").mkdir()
            phase1 = root / "phase1.ckpt"
            phase1.touch()
            real_python = sys.executable
            stub = root / "python_stub.sh"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${1:-}\" == *'/Dflash_sparrow/validate_config.py' ]]; then\n"
                f"  exec '{real_python}' \"$@\"\n"
                "fi\n"
                "exec /bin/echo \"$@\"\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            config = (
                Path(__file__).resolve().parents[3]
                / "Dflash_sparrow"
                / "configs"
                / "qwen2.5-vl-7b-sparrow-v2.json"
            )
            env = {
                **os.environ,
                "ARTIFACT_ROOT": str(root),
                "OUTPUT_ROOT": str(root / "outputs"),
                "PHASE1_CHECKPOINT": str(phase1),
                "PYTHON_BIN": str(stub),
                "SPECFORGE_MODEL_SIZE": "7b",
                "SPECFORGE_USE_LIGER": "0",
                "TARGET_MODEL_PATH": str(root / "target"),
            }

            result = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "--phase",
                    "train",
                    "--draft-config",
                    str(config),
                    "--gpus",
                    "2",
                ],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("validate_hidden_state_cache.py", result.stdout)
        self.assertIn("--require-complete --reuse-payload-integrity", result.stdout)
        self.assertIn("--expected-records 68000", result.stdout)

    def test_shared_b1_train_requires_payload_integrity_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.jsonl").touch()
            (root / "hidden_states").mkdir()
            phase1 = root / "phase1.ckpt"
            phase1.touch()
            real_python = sys.executable
            stub = root / "python_stub.sh"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${1:-}\" == *'/scripts/resolve_dflash_config.py' ]]; then\n"
                f"  exec '{real_python}' \"$@\"\n"
                "fi\n"
                "exec /bin/echo \"$@\"\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            result = subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "train", "--gpus", "2"],
                env={
                    **os.environ,
                    "ARTIFACT_ROOT": str(root),
                    "OUTPUT_ROOT": str(root / "outputs"),
                    "PHASE1_CHECKPOINT": str(phase1),
                    "PYTHON_BIN": str(stub),
                    "SPECFORGE_MODEL_SIZE": "7b",
                    "SPECFORGE_USE_LIGER": "0",
                    "TARGET_MODEL_PATH": str(root / "target"),
                },
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("validate_hidden_state_cache.py", result.stdout)
        self.assertIn("--require-complete --reuse-payload-integrity", result.stdout)
        self.assertIn("--expected-records 68000", result.stdout)

    def test_phase_all_validates_capture_payload_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.jsonl").touch()
            phase1 = root / "phase1.ckpt"
            phase1.touch()
            real_python = sys.executable
            stub = root / "python_stub.sh"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${1:-}\" == *'/Dflash_sparrow/validate_config.py' ]]; then\n"
                f"  exec '{real_python}' \"$@\"\n"
                "fi\n"
                "exec /bin/echo \"$@\"\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            config = (
                Path(__file__).resolve().parents[3]
                / "Dflash_sparrow"
                / "configs"
                / "qwen2.5-vl-7b-sparrow-e2.json"
            )
            result = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "--phase",
                    "all",
                    "--draft-config",
                    str(config),
                    "--gpus",
                    "2",
                ],
                env={
                    **os.environ,
                    "ARTIFACT_ROOT": str(root),
                    "OUTPUT_ROOT": str(root / "outputs"),
                    "IMAGE_ROOT": str(root / "images"),
                    "SOURCE_JSONL": str(root / "captions.jsonl"),
                    "PHASE1_CHECKPOINT": str(phase1),
                    "PYTHON_BIN": str(stub),
                    "SKIP_PREFLIGHT": "1",
                    "SPECFORGE_MODEL_SIZE": "7b",
                    "SPECFORGE_USE_LIGER": "0",
                    "TARGET_MODEL_PATH": str(root / "target"),
                },
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        validations = [
            line
            for line in result.stdout.splitlines()
            if "validate_hidden_state_cache.py" in line
        ]
        self.assertEqual(len(validations), 2, result.stdout)
        self.assertIn("--require-complete", validations[0])
        self.assertNotIn("--reuse-payload-integrity", validations[0])
        self.assertIn("--require-complete --reuse-payload-integrity", validations[1])
        manifest_commands = [
            line
            for line in result.stdout.splitlines()
            if "prepare_llava_caption_manifest.py" in line
        ]
        self.assertEqual(len(manifest_commands), 1, result.stdout)
        self.assertIn("--prompt-profile sparrow_phase2", manifest_commands[0])

    def test_explicit_sparrow_config_rejects_conflicting_legacy_overrides(self):
        config = (
            Path(__file__).resolve().parents[3]
            / "Dflash_sparrow"
            / "configs"
            / "qwen2.5-vl-7b-sparrow-v2.json"
        )
        result = subprocess.run(
            [
                "bash",
                str(LAUNCHER),
                "--phase",
                "capture",
                "--draft-config",
                str(config),
            ],
            env={
                **os.environ,
                "PYTHON_BIN": "/bin/echo",
                "SPECFORGE_MODEL_SIZE": "7b",
                "SPECFORGE_DFLASH_DEPTH": "5",
                "SKIP_PREFLIGHT": "1",
            },
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("cannot be combined", result.stderr)

    def test_explicit_sparrow_variants_append_unique_ids_even_with_shared_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_root = root / "outputs"
            results = {}
            for variant in ("v1", "v2", "e1", "e2"):
                artifact_root = root / variant
                artifact_root.mkdir()
                (artifact_root / "manifest.jsonl").touch()
                stub = root / f"python_{variant}.sh"
                real_python = sys.executable
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    "if [[ \"${1:-}\" == *'/Dflash_sparrow/validate_config.py' ]]; then\n"
                    f"  exec '{real_python}' \"$@\"\n"
                    "fi\n"
                    "exec /bin/echo \"$@\"\n",
                    encoding="utf-8",
                )
                stub.chmod(0o755)
                config = (
                    Path(__file__).resolve().parents[3]
                    / "Dflash_sparrow"
                    / "configs"
                    / f"qwen2.5-vl-7b-sparrow-{variant}.json"
                )
                env = {
                    **os.environ,
                    "ARTIFACT_ROOT": str(artifact_root),
                    "OUTPUT_ROOT": str(output_root),
                    "IMAGE_ROOT": str(root / "images"),
                    "PYTHON_BIN": str(stub),
                    "SKIP_PREFLIGHT": "1",
                    "SPECFORGE_MODEL_SIZE": "7b",
                    "SPECFORGE_RUN_SUFFIX": "-sparrow7b-high-only-d3",
                    "TARGET_MODEL_PATH": str(root / "target-7b"),
                }
                results[variant] = subprocess.run(
                    [
                        "bash",
                        str(LAUNCHER),
                        "--phase",
                        "capture",
                        "--draft-config",
                        str(config),
                    ],
                    env=env,
                    check=False,
                    capture_output=True,
                    text=True,
                )

        for variant, result in results.items():
            with self.subTest(variant=variant):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    f"run_id=qwen25vl-7b-dflash-llava68k-sparrow7b-high-only-d3-sparrow-{variant}-d3",
                    result.stdout,
                )
                self.assertIn("--require-complete", result.stdout)

    def test_train_refuses_to_overwrite_existing_latest_without_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_id = "qwen25vl-3b-dflash-llava68k"
            latest = root / "outputs" / run_id / f"{run_id}-latest"
            latest.parent.mkdir(parents=True)
            latest.touch()
            result = subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "train"],
                env={
                    **os.environ,
                    "ARTIFACT_ROOT": str(root / "artifacts"),
                    "OUTPUT_ROOT": str(root / "outputs"),
                    "PYTHON_BIN": "/bin/echo",
                },
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already has a checkpoint", result.stderr)

    def test_sparrow_infer_runs_full_and_visual_cut(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact_root = root / "artifacts"
            artifact_root.mkdir()
            (artifact_root / "manifest.jsonl").touch()
            config = (
                Path(__file__).resolve().parents[3]
                / "Dflash_sparrow"
                / "configs"
                / "qwen2.5-vl-7b-sparrow-v2.json"
            )
            real_python = sys.executable
            stub = root / "python_stub.sh"
            stub.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${1:-}\" == *'/Dflash_sparrow/validate_config.py' ]]; then\n"
                f"  exec '{real_python}' \"$@\"\n"
                "fi\n"
                "exec /bin/echo \"$@\"\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            result = subprocess.run(
                [
                    "bash",
                    str(LAUNCHER),
                    "--phase",
                    "infer",
                    "--draft-config",
                    str(config),
                ],
                env={
                    **os.environ,
                    "ARTIFACT_ROOT": str(artifact_root),
                    "IMAGE_ROOT": str(root / "images"),
                    "PYTHON_BIN": str(stub),
                    "SPECFORGE_MODEL_SIZE": "7b",
                    "TARGET_MODEL_PATH": str(root / "target-7b"),
                },
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        inference_commands = [
            line for line in result.stdout.splitlines()
            if "infer_qwen25vl_dflash.py" in line
        ]
        self.assertEqual(len(inference_commands), 2)
        self.assertIn("--visual-retention 1.0", inference_commands[0])
        self.assertIn("--visual-retention 0.0", inference_commands[1])

    def test_invalid_skip_preflight_value_is_rejected(self):
        result = self._run_capture("yes")

        self.assertEqual(result.returncode, 2)
        self.assertIn("SKIP_PREFLIGHT must be 0 or 1", result.stderr)

    def test_two_gpu_training_profile_is_forwarded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.jsonl").touch()
            (root / "hidden_states").mkdir()
            phase1 = root / "phase1"
            phase1.touch()
            env = {
                **os.environ,
                "ARTIFACT_ROOT": str(root),
                "OUTPUT_ROOT": str(root / "outputs"),
                "PHASE1_CHECKPOINT": str(phase1),
                "PYTHON_BIN": "/bin/echo",
                "SPECFORGE_ATTENTION_BACKEND": "flex_attention",
                "SPECFORGE_DATALOADER_WORKERS": "12",
                "SPECFORGE_FSDP_SHARDING": "NO_SHARD",
                "SPECFORGE_GLOBAL_BATCH_SIZE": "64",
                "SPECFORGE_MICRO_BATCH_SIZE": "16",
                "SPECFORGE_OBJECTIVE_CHUNK_BLOCKS": "256",
                "SPECFORGE_USE_LIGER": "0",
                "TARGET_MODEL_PATH": str(root / "target"),
            }

            result = subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "train", "--gpus", "2"],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("micro/rank=16 accumulation=2 global_batch=64", result.stdout)
        self.assertIn("model.use_liger_kernel=false", result.stdout)
        self.assertIn("data.dataloader_num_workers=12", result.stdout)
        self.assertIn("training.fsdp_sharding=NO_SHARD", result.stdout)
        self.assertIn("training.attention_backend=flex_attention", result.stdout)
        self.assertIn("training.objective_chunk_blocks=256", result.stdout)

    def test_7b_training_uses_separate_run_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.jsonl").touch()
            (root / "hidden_states").mkdir()
            phase1 = root / "phase1-7b"
            phase1.touch()
            env = {
                **os.environ,
                "ARTIFACT_ROOT": str(root),
                "OUTPUT_ROOT": str(root / "outputs"),
                "PHASE1_CHECKPOINT": str(phase1),
                "PYTHON_BIN": "/bin/echo",
                "SPECFORGE_GLOBAL_BATCH_SIZE": "64",
                "SPECFORGE_MICRO_BATCH_SIZE": "16",
                "SPECFORGE_MODEL_SIZE": "7b",
                "SPECFORGE_USE_LIGER": "0",
                "TARGET_MODEL_PATH": str(root / "target-7b"),
            }

            result = subprocess.run(
                ["bash", str(LAUNCHER), "--phase", "train", "--gpus", "2"],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("configs/qwen2.5-vl-7b-dflash.json", result.stdout)
        self.assertIn("run_id=qwen25vl-7b-dflash-llava68k", result.stdout)
        self.assertIn("[train:7b]", result.stdout)


if __name__ == "__main__":
    unittest.main()

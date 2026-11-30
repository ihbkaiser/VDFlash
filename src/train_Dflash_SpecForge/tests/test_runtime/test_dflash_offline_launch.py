# coding=utf-8
"""DFlash offline capability through the canonical strategy-neutral trainer."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from specforge.algorithms.builtin import builtin_algorithm_registry

CUDA = torch.cuda.is_available()
ALGORITHM = builtin_algorithm_registry().resolve("dflash")


class TestMixedDFlashOfflineAdapters(unittest.TestCase):
    def test_modality_cache_roots_validate_metadata_without_scanning_payloads(self):
        from specforge.hidden_state import RAW10_FEATURE_LAYOUT
        from specforge.launch import _validate_modality_cache_roots_once

        metadata_calls = []
        files_by_root = {}
        validated_file_snapshots = {}

        def fake_metadata_validator(feature_root, **kwargs):
            metadata_calls.append((feature_root, kwargs))
            validated_file_snapshots[feature_root] = kwargs["feature_files"]
            return {
                "feature_layout": RAW10_FEATURE_LAYOUT,
                "capture_layer_ids": list(range(10)),
                "hidden_size": 8,
                "cache_fingerprint": f"fingerprint:{feature_root}",
            }

        def fake_file_list(feature_root):
            files_by_root[feature_root] = files_by_root.get(feature_root, 0) + 1
            return [
                f"{feature_root}/rows_0-2000/data_{index}.ckpt"
                for index in range(70)
            ]

        def fake_gather(output, value):
            output[:] = [value, value]

        with (
            patch(
                "specforge.hidden_state.validate_modality_hidden_state_cache",
                side_effect=fake_metadata_validator,
            ),
            patch(
                "specforge.runtime.data_plane.offline_reader.list_feature_files",
                side_effect=fake_file_list,
            ),
            patch(
                "specforge.runtime.data_plane.feature_store.load_feature_file",
                return_value={"feature": torch.ones(1)},
            ) as load_record,
            patch(
                "specforge.runtime.data_plane.feature_store.validate_feature_file_envelope"
            ) as check_crc,
            patch(
                "specforge.hidden_state.validate_raw10_hidden_state_record"
            ) as check_schema,
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.all_gather_object", side_effect=fake_gather) as gather,
        ):
            metadata, canonical_roots, feature_files = _validate_modality_cache_roots_once(
                ["train-cache", "./train-cache", "eval-cache"],
                visual_target_layer_ids=[0, 1, 2, 3, 4],
                text_target_layer_ids=[5, 6, 7, 8, 9],
                hidden_size=8,
                expected_phase="phase2",
                expected_target_model=None,
                expected_target_model_revision=None,
            )

        self.assertEqual(
            set(metadata), {"train-cache", "./train-cache", "eval-cache"}
        )
        self.assertEqual(
            canonical_roots,
            {
                "train-cache": os.path.realpath("train-cache"),
                "./train-cache": os.path.realpath("./train-cache"),
                "eval-cache": os.path.realpath("eval-cache"),
            },
        )
        self.assertEqual(
            feature_files["train-cache"],
            validated_file_snapshots[canonical_roots["train-cache"]],
        )
        self.assertEqual(
            feature_files["./train-cache"],
            validated_file_snapshots[canonical_roots["./train-cache"]],
        )
        self.assertEqual(
            feature_files["eval-cache"],
            validated_file_snapshots[canonical_roots["eval-cache"]],
        )
        self.assertEqual(
            [kwargs["validate_raw10_records"] for _, kwargs in metadata_calls],
            [False, False],
        )
        self.assertEqual(
            [kwargs["validate_feature_integrity"] for _, kwargs in metadata_calls],
            [False, False],
        )
        self.assertEqual(len(files_by_root), 2)
        self.assertEqual(sum(files_by_root.values()), 2)
        self.assertEqual(
            {root: len(files) for root, files in validated_file_snapshots.items()},
            {root: 70 for root in files_by_root},
        )
        load_record.assert_not_called()
        check_crc.assert_not_called()
        check_schema.assert_not_called()
        # One metadata/listing exchange covers both cache roots.
        self.assertEqual(gather.call_count, 1)

    def test_modality_cache_listing_must_match_across_ranks_before_return(self):
        from specforge.hidden_state import RAW10_FEATURE_LAYOUT
        from specforge.launch import _validate_modality_cache_roots_once

        def fake_metadata_validator(feature_root, **_kwargs):
            return {
                "feature_layout": RAW10_FEATURE_LAYOUT,
                "capture_layer_ids": list(range(10)),
                "hidden_size": 8,
                "cache_fingerprint": "shared-cache",
            }

        def fake_gather(output, value):
            if not isinstance(value, dict):
                output[:] = [value, value]
                return
            peer = dict(value)
            peer_signature = list(peer["listing_signature"])
            root_index, root_path, count, digest, fingerprint = peer_signature[0]
            peer_signature[0] = (
                root_index,
                root_path,
                count + 1,
                digest,
                fingerprint,
            )
            peer["listing_signature"] = tuple(peer_signature)
            output[:] = [value, peer]

        with (
            patch(
                "specforge.hidden_state.validate_modality_hidden_state_cache",
                side_effect=fake_metadata_validator,
            ),
            patch(
                "specforge.runtime.data_plane.offline_reader.list_feature_files",
                return_value=["cache/rows_0-2000/data_0.ckpt"],
            ),
            patch(
                "specforge.runtime.data_plane.feature_store.load_feature_file"
            ) as load_record,
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.all_gather_object", side_effect=fake_gather) as gather,
        ):
            with self.assertRaisesRegex(RuntimeError, "different ordered cache roots or feature-file listings"):
                _validate_modality_cache_roots_once(
                    ["cache"],
                    visual_target_layer_ids=[0, 1, 2, 3, 4],
                    text_target_layer_ids=[5, 6, 7, 8, 9],
                    hidden_size=8,
                    expected_phase="phase2",
                    expected_target_model=None,
                    expected_target_model_revision=None,
                )

        self.assertEqual(gather.call_count, 1)
        load_record.assert_not_called()

    def test_cache_path_resolution_errors_are_gathered_before_ranks_exit(self):
        from specforge.launch import _validate_modality_cache_roots_once

        def fake_gather(output, value):
            output[:] = [value, value]

        with (
            patch("pathlib.Path.resolve", side_effect=OSError("mount lookup failed")),
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.all_gather_object", side_effect=fake_gather) as gather,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "offline cache metadata validation failed: OSError: mount lookup failed",
            ):
                _validate_modality_cache_roots_once(
                    ["cache"],
                    visual_target_layer_ids=[0, 1, 2, 3, 4],
                    text_target_layer_ids=[5, 6, 7, 8, 9],
                    hidden_size=8,
                    expected_phase="phase2",
                    expected_target_model=None,
                    expected_target_model_revision=None,
                )

        self.assertEqual(gather.call_count, 1)

    def test_offline_runtime_expands_sparrow_cache_aliases_for_train_and_eval_readers(self):
        import json

        from specforge.hidden_state import (
            build_raw10_hidden_state_metadata,
            write_hidden_state_metadata,
        )
        from specforge.launch import build_offline_runtime

        with tempfile.TemporaryDirectory() as workdir:
            cache_alias = "~/cache"
            canonical_cache = os.path.join(workdir, "cache")
            os.makedirs(canonical_cache)
            metadata = build_raw10_hidden_state_metadata(
                capture_layer_ids=list(range(10)),
                hidden_size=8,
                phase="phase2",
                manifest_sha256="manifest",
            )
            write_hidden_state_metadata(canonical_cache, metadata)
            row_dir = os.path.join(canonical_cache, "rows_0-2000")
            os.makedirs(row_dir)
            torch.save(
                {
                    "input_ids": torch.arange(4, dtype=torch.int32),
                    "loss_mask": torch.tensor([0, 0, 1, 1], dtype=torch.float32),
                    "position_ids": torch.arange(12, dtype=torch.int32).reshape(3, 4),
                    "hidden_states": torch.zeros(4, 80, dtype=torch.bfloat16),
                    "visual_token_mask": torch.tensor([False, True, False, True]),
                },
                os.path.join(row_dir, "data_0.ckpt"),
            )
            with open(
                os.path.join(canonical_cache, "capture_complete.json"),
                "w",
                encoding="utf-8",
            ) as marker_file:
                json.dump(
                    {
                        "manifest_sha256": "manifest",
                        "record_count": 1,
                        "cache_fingerprint": metadata["cache_fingerprint"],
                    },
                    marker_file,
                )
            draft = SimpleNamespace(
                target_layer_ids=list(range(5, 10)),
                config=SimpleNamespace(
                    hidden_size=8,
                    dflash_config={
                        "conditioning_type": "modality_specific",
                        "visual_target_layer_ids": list(range(5)),
                        "text_target_layer_ids": list(range(5, 10)),
                    },
                ),
            )
            with (
                patch.dict(os.environ, {"HOME": workdir}),
                patch("specforge.launch._offline_io", return_value=(None, None)),
                patch("specforge.launch._assemble_trainer", side_effect=lambda **kwargs: kwargs),
            ):
                from specforge.runtime.data_plane.feature_store import (
                    validate_feature_file_envelope,
                )

                late_file = os.path.join(row_dir, "data_1.ckpt")

                def create_file_after_snapshot(path):
                    validate_feature_file_envelope(path)
                    if not os.path.exists(late_file):
                        torch.save(
                            {
                                "input_ids": torch.arange(4, dtype=torch.int32),
                                "loss_mask": torch.tensor([0, 0, 1, 1], dtype=torch.float32),
                                "position_ids": torch.arange(12, dtype=torch.int32).reshape(3, 4),
                                "hidden_states": torch.zeros(4, 80, dtype=torch.bfloat16),
                                "visual_token_mask": torch.tensor([False, True, False, True]),
                            },
                            late_file,
                        )

                with patch(
                    "specforge.runtime.data_plane.feature_store.validate_feature_file_envelope",
                    side_effect=create_file_after_snapshot,
                ):
                    result = build_offline_runtime(
                        algorithm=ALGORITHM,
                        modality="qwen2_5_vl",
                        hidden_states_path=cache_alias,
                        eval_hidden_states_path=cache_alias,
                        hidden_state_phase="phase2",
                        draft_model=draft,
                        target_head=None,
                        optimizer_factory=None,
                        run_id="tilde-cache",
                        output_dir=os.path.join(workdir, "out"),
                    )

            expected_uri = f"file://{canonical_cache}/rows_0-2000/data_0.ckpt"
            self.assertEqual(
                [ref.feature_store_uri for ref in result["ref_source"]["refs"]],
                [expected_uri],
            )
            eval_loader = result["eval_data_factory"]()
            self.assertEqual(
                [ref.feature_store_uri for ref in eval_loader._refs],
                [expected_uri],
            )

    def test_offline_io_loads_and_collates_modality_specific_cache_fields(self):
        from specforge.launch import _offline_io

        collator, normalize = _offline_io(
            ALGORITHM,
            "qwen2_5_vl",
            5,
            ttt_length=7,
            use_usp_preprocess=False,
            modality_specific=True,
            feature_dim=10,
        )
        sample = normalize(
            {
                "input_ids": torch.arange(4, dtype=torch.int32),
                "loss_mask": torch.tensor([0, 0, 1, 1], dtype=torch.float32),
                "hidden_states": torch.zeros(4, 10),
                "position_ids": torch.arange(12, dtype=torch.int32).reshape(3, 4),
                "visual_token_mask": torch.tensor([False, True, False, True]),
            }
        )

        batch = collator([sample])

        self.assertEqual(tuple(batch["hidden_states"].shape), (1, 4, 10))
        self.assertTrue(torch.equal(batch["visual_token_mask"], torch.tensor([[False, True, False, True]])))

    def test_offline_io_repackages_raw10_to_selected_five_layers(self):
        from specforge.launch import _offline_io

        capture_ids = list(range(10))
        visual_ids = [0, 1, 2, 3, 4]
        text_ids = [5, 6, 7, 8, 9]
        collator, normalize = _offline_io(
            ALGORITHM,
            "qwen2_5_vl",
            4,
            ttt_length=7,
            use_usp_preprocess=False,
            modality_specific=True,
            feature_dim=10,
            capture_layer_ids=capture_ids,
            visual_target_layer_ids=visual_ids,
            text_target_layer_ids=text_ids,
        )
        raw_hidden = torch.cat(
            [
                torch.full((4, 2), float(layer_id), dtype=torch.bfloat16)
                for layer_id in capture_ids
            ],
            dim=-1,
        )
        sample = normalize(
            {
                "input_ids": torch.arange(4, dtype=torch.int32),
                "loss_mask": torch.tensor([0, 1, 1, 0], dtype=torch.float32),
                "hidden_states": raw_hidden,
                "position_ids": torch.arange(12, dtype=torch.int32).reshape(3, 4),
                "visual_token_mask": torch.tensor([False, True, False, True]),
            }
        )

        batch = collator([sample])
        self.assertEqual(tuple(batch["hidden_states"].shape), (1, 4, 10))
        self.assertTrue(torch.equal(batch["hidden_states"][0, 0], torch.tensor([5, 5, 6, 6, 7, 7, 8, 8, 9, 9.])))
        self.assertTrue(torch.equal(batch["hidden_states"][0, 1], torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4.])))

    def test_offline_runtime_rejects_mixed_cache_without_completion_marker(self):
        from specforge.hidden_state import (
            build_modality_hidden_state_metadata,
            write_hidden_state_metadata,
        )
        from specforge.launch import build_offline_runtime

        visual_ids = [9, 11, 13, 15, 17]
        text_ids = [18, 20, 22, 24, 26]
        with tempfile.TemporaryDirectory() as workdir:
            feature_root = os.path.join(workdir, "features")
            os.makedirs(feature_root)
            write_hidden_state_metadata(
                feature_root,
                build_modality_hidden_state_metadata(
                    visual_target_layer_ids=visual_ids,
                    text_target_layer_ids=text_ids,
                    hidden_size=8,
                    phase="phase2",
                    manifest_sha256="manifest-a",
                ),
            )
            draft = SimpleNamespace(
                target_layer_ids=text_ids,
                config=SimpleNamespace(
                    hidden_size=8,
                    dflash_config={
                        "conditioning_type": "modality_specific",
                        "visual_target_layer_ids": visual_ids,
                        "text_target_layer_ids": text_ids,
                    },
                ),
            )

            with self.assertRaisesRegex(ValueError, "capture_complete.json is missing"):
                build_offline_runtime(
                    algorithm=ALGORITHM,
                    modality="qwen2_5_vl",
                    hidden_states_path=feature_root,
                    hidden_state_phase="phase2",
                    draft_model=draft,
                    target_head=None,
                    optimizer_factory=None,
                    run_id="incomplete-cache",
                    output_dir=os.path.join(workdir, "output"),
                )

    def test_offline_runtime_validates_mixed_cache_when_phase_is_unspecified(self):
        from specforge.hidden_state import (
            build_modality_hidden_state_metadata,
            write_hidden_state_metadata,
        )
        from specforge.launch import build_offline_runtime

        visual_ids = [9, 11, 13, 15, 17]
        text_ids = [18, 20, 22, 24, 26]
        with tempfile.TemporaryDirectory() as workdir:
            feature_root = os.path.join(workdir, "features")
            os.makedirs(feature_root)
            write_hidden_state_metadata(
                feature_root,
                build_modality_hidden_state_metadata(
                    visual_target_layer_ids=visual_ids,
                    text_target_layer_ids=text_ids,
                    hidden_size=8,
                    phase="phase2",
                    manifest_sha256="manifest-a",
                ),
            )
            draft = SimpleNamespace(
                target_layer_ids=text_ids,
                config=SimpleNamespace(
                    hidden_size=8,
                    dflash_config={
                        "conditioning_type": "modality_specific",
                        "visual_target_layer_ids": visual_ids,
                        "text_target_layer_ids": text_ids,
                    },
                ),
            )

            with patch(
                "specforge.launch._offline_io",
                side_effect=AssertionError("cache validation was bypassed"),
            ):
                with self.assertRaisesRegex(ValueError, "capture_complete.json is missing"):
                    build_offline_runtime(
                        algorithm=ALGORITHM,
                        modality="qwen2_5_vl",
                        hidden_states_path=feature_root,
                        draft_model=draft,
                        target_head=None,
                        optimizer_factory=None,
                        run_id="phase-unspecified-cache",
                        output_dir=os.path.join(workdir, "output"),
                    )


@unittest.skipUnless(CUDA, "DFlash offline launcher requires CUDA")
class TestDFlashOfflineLaunch(unittest.TestCase):
    def test_dflash_trains_from_precomputed_features(self):
        from tests.test_runtime import _fixtures as fx

        fx.build_single_rank_distributed(port="29567")

        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        from specforge.launch import build_offline_runtime
        from specforge.optimizer import BF16Optimizer

        hidden, sequence_length = 64, 32
        workdir = tempfile.mkdtemp(prefix="dflash_offline_")
        feature_dir = fx.write_offline_files_dflash(
            os.path.join(workdir, "features"),
            n=4,
            seq=sequence_length,
            hidden=hidden,
        )
        model, width, _target_dir, _layers = fx.build_dflash(
            workdir,
            hidden=hidden,
            block_size=4,
            num_anchors=8,
            attention_backend="sdpa",
        )
        self.assertEqual(width, hidden)

        def optimizer_factory(module):
            return BF16Optimizer(
                module,
                lr=1e-3,
                max_grad_norm=0.5,
                warmup_ratio=0.0,
                total_steps=2,
            )

        trainer = build_offline_runtime(
            algorithm=ALGORITHM,
            hidden_states_path=feature_dir,
            draft_model=model,
            target_head=None,
            optimizer_factory=optimizer_factory,
            run_id="dflash-offline",
            output_dir=os.path.join(workdir, "out"),
            max_len=sequence_length,
            batch_size=1,
            num_epochs=1,
            max_steps=2,
        )

        module = trainer.core.strategy.trainable_module()
        self.assertIsInstance(module, FSDP)
        self.assertEqual(trainer.fit(), 2)
        self.assertTrue(all(torch.isfinite(p).all() for p in module.parameters()))


if __name__ == "__main__":
    unittest.main(verbosity=2)

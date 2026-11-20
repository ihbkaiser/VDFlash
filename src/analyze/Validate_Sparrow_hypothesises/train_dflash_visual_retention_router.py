"""Train and evaluate the five-level DFlash visual-retention router."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.infer.adaptive_visual_retention import (
    RETENTION_LEVELS,
    AdaptiveVisualRetentionClassifier,
    build_router_side_features,
    save_router_checkpoint,
)


def _level_key(value: float) -> str:
    return str(float(value))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_cost_profiles(path: Path) -> dict[int, dict[float, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("cost profile JSON must contain non-empty 'profiles'")
    parsed: dict[int, dict[float, float]] = {}
    for bucket, values in profiles.items():
        try:
            bucket_int = int(bucket)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid visual-token cost bucket: {bucket!r}") from exc
        if bucket_int <= 0 or not isinstance(values, dict):
            raise ValueError(f"invalid cost profile for visual-token bucket {bucket}")
        costs = {float(key): float(value) for key, value in values.items()}
        if set(costs) != set(RETENTION_LEVELS):
            raise ValueError(
                f"cost profile {bucket} must define levels {list(RETENTION_LEVELS)}"
            )
        if any(not math.isfinite(value) or value < 0 for value in costs.values()):
            raise ValueError(f"cost profile {bucket} contains an invalid cost")
        parsed[bucket_int] = costs
    return parsed


def _costs_for_record(
    record: dict[str, Any], profiles: dict[int, dict[float, float]]
) -> dict[float, float]:
    bucket_value = record.get("visual_token_bucket")
    if bucket_value is None:
        bucket_value = record.get("visual_token_count")
    if bucket_value is None:
        raise ValueError("replay record has neither a visual-token bucket nor count")
    bucket = int(bucket_value)
    nearest = min(profiles, key=lambda candidate: (abs(candidate - bucket), candidate))
    return profiles[nearest]


def score_retention_levels(
    accepted_prefix_by_retention: dict[str, Any],
    costs_ms: dict[float, float],
    *,
    token_cost_per_ms: float,
) -> tuple[int, list[float]]:
    """Return utility-maximizing class; ties prefer lower measured cost."""
    prefixes = [int(accepted_prefix_by_retention[_level_key(level)]) for level in RETENTION_LEVELS]
    if any(value < 0 for value in prefixes):
        raise ValueError("accepted-prefix lengths must be non-negative")
    if token_cost_per_ms < 0 or not math.isfinite(token_cost_per_ms):
        raise ValueError("token_cost_per_ms must be finite and non-negative")
    baseline_cost = min(costs_ms.values())
    utilities = [
        prefix - token_cost_per_ms * (costs_ms[level] - baseline_cost)
        for level, prefix in zip(RETENTION_LEVELS, prefixes, strict=True)
    ]
    best = max(utilities)
    candidates = [index for index, value in enumerate(utilities) if abs(value - best) <= 1e-9]
    winner = min(candidates, key=lambda index: (costs_ms[RETENTION_LEVELS[index]], RETENTION_LEVELS[index]))
    return winner, utilities


def _load_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format_version") != 1 or not isinstance(payload.get("records"), list):
            raise ValueError(f"unsupported retention replay shard: {path}")
        for item in payload["records"]:
            record = dict(item)
            record["source_shard"] = str(path)
            features = torch.as_tensor(record.get("target_features"), dtype=torch.float32)
            if features.ndim != 1 or not features.numel() or not bool(torch.isfinite(features).all()):
                raise ValueError(f"invalid target features in replay shard {path}")
            record["target_features"] = features
            side = record.get("side_features")
            if side is None:
                side = build_router_side_features(
                    visual_token_count=int(record["visual_token_count"]),
                    answer_position=int(record["answer_position"]),
                    recent_prefix_lengths=record["recent_prefix_lengths"],
                )[0]
            side = torch.as_tensor(side, dtype=torch.float32)
            if side.shape != (5,) or not bool(torch.isfinite(side).all()):
                raise ValueError(f"invalid side features in replay shard {path}")
            record["side_features"] = side
            if not record.get("video_id"):
                raise ValueError(f"replay record has no video_id in {path}")
            if not isinstance(record.get("accepted_prefix_by_retention"), dict):
                raise ValueError(f"replay record has no retention prefixes in {path}")
            records.append(record)
    if not records:
        raise ValueError("no adaptive-retention replay records were loaded")
    feature_sizes = {int(row["target_features"].numel()) for row in records}
    if len(feature_sizes) != 1:
        raise ValueError(f"replay shards have mixed target feature sizes: {sorted(feature_sizes)}")
    return records


def _validate_model_provenance(records: Sequence[dict[str, Any]]) -> dict[str, str | None]:
    fields = (
        "checkpoint_inventory_sha256",
        "target_model_inventory_sha256",
        "draft_config_sha256",
        "target_model_revision",
    )
    provenance: dict[str, str | None] = {}
    for field in fields:
        values = [record.get(field) for record in records]
        present = {str(value) for value in values if value not in (None, "")}
        if present and (len(present) != 1 or any(value in (None, "") for value in values)):
            raise ValueError(f"replay shards contain mixed or missing {field} provenance")
        provenance[field] = next(iter(present)) if present else None
    return provenance


def split_videos(
    video_ids: Sequence[str], *, seed: int, train_fraction: float = 0.6, val_fraction: float = 0.2
) -> dict[str, list[str]]:
    unique = sorted(set(str(value) for value in video_ids))
    if len(unique) < 3:
        raise ValueError("at least three distinct videos are required for train/val/test")
    shuffled = list(unique)
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, round(len(shuffled) * (1.0 - train_fraction - val_fraction)))
    val_count = max(1, round(len(shuffled) * val_fraction))
    while test_count + val_count >= len(shuffled):
        if test_count >= val_count:
            test_count -= 1
        else:
            val_count -= 1
    return {
        "train": shuffled[: len(shuffled) - test_count - val_count],
        "validation": shuffled[len(shuffled) - test_count - val_count : len(shuffled) - test_count],
        "test": shuffled[len(shuffled) - test_count :],
    }


def _video_balanced_loss_weights(video_ids: Sequence[str]) -> torch.Tensor:
    counts = Counter(str(value) for value in video_ids)
    weights = torch.tensor([1.0 / counts[str(value)] for value in video_ids], dtype=torch.float32)
    return weights / weights.mean().clamp_min(1e-12)


def _evaluate_model(
    model: AdaptiveVisualRetentionClassifier,
    records: list[dict[str, Any]],
    indices: list[int],
    profiles: dict[int, dict[float, float]],
    *,
    token_cost_per_ms: float,
    device: torch.device,
) -> tuple[float, list[int]]:
    model.eval()
    if not indices:
        return float("inf"), []
    feature_batch = torch.stack([records[index]["target_features"] for index in indices]).to(device)
    side_batch = torch.stack([records[index]["side_features"] for index in indices]).to(device)
    labels = [
        score_retention_levels(
            records[index]["accepted_prefix_by_retention"],
            _costs_for_record(records[index], profiles),
            token_cost_per_ms=token_cost_per_ms,
        )[0]
        for index in indices
    ]
    label_tensor = torch.tensor(labels, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(feature_batch, side_batch)
        loss = float(nn.functional.cross_entropy(logits, label_tensor).item())
        predictions = logits.argmax(dim=-1).detach().cpu().tolist()
    return loss, [int(value) for value in predictions]


def _aggregate_utility(
    records: list[dict[str, Any]],
    indices: list[int],
    actions: Sequence[int] | None,
    profiles: dict[int, dict[float, float]],
    *,
    token_cost_per_ms: float,
    random_rates: dict[int, list[float]] | None = None,
) -> tuple[float, dict[str, float], dict[str, float]]:
    per_video: dict[str, list[float]] = defaultdict(list)
    per_bucket: dict[int, list[float]] = defaultdict(list)
    for local_index, record_index in enumerate(indices):
        record = records[record_index]
        _, utilities = score_retention_levels(
            record["accepted_prefix_by_retention"],
            _costs_for_record(record, profiles),
            token_cost_per_ms=token_cost_per_ms,
        )
        if random_rates is not None:
            rates = random_rates[int(record["visual_token_bucket"])]
            value = sum(rate * utility for rate, utility in zip(rates, utilities, strict=True))
        else:
            assert actions is not None
            value = utilities[actions[local_index]]
        per_video[str(record["video_id"])].append(value)
        per_bucket[int(record["visual_token_bucket"])].append(value)
    video_means = {key: sum(values) / len(values) for key, values in per_video.items()}
    bucket_means = {str(key): sum(values) / len(values) for key, values in per_bucket.items()}
    overall = sum(video_means.values()) / max(1, len(video_means))
    return overall, bucket_means, video_means


def _bootstrap_mean_ci(
    values: Sequence[float], *, seed: int, repetitions: int = 2000
) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    draws = sorted(
        sum(rng.choices(list(values), k=len(values))) / len(values)
        for _ in range(repetitions)
    )
    return [draws[int(0.025 * (repetitions - 1))], draws[int(0.975 * (repetitions - 1))]]


def _train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    replay_paths: list[Path] = []
    for value in args.replay:
        path = Path(value).expanduser().resolve(strict=True)
        replay_paths.extend(sorted(path.glob("*.adaptive.pt")) if path.is_dir() else [path])
    if not replay_paths:
        raise ValueError("--replay paths did not resolve to any replay shards")
    cost_path = Path(args.cost_profile_json).expanduser().resolve(strict=True)
    profiles = _load_cost_profiles(cost_path)
    records = _load_records(replay_paths)
    model_provenance = _validate_model_provenance(records)
    feature_size = int(records[0]["target_features"].numel())
    split = split_videos([str(row["video_id"]) for row in records], seed=args.seed)
    split_indices = {
        name: [index for index, row in enumerate(records) if str(row["video_id"]) in set(video_ids)]
        for name, video_ids in split.items()
    }
    device = torch.device(args.device)
    model = AdaptiveVisualRetentionClassifier(
        target_feature_size=feature_size,
        hidden_size=args.hidden_size,
    ).to(device)
    train_indices = split_indices["train"]
    train_features = torch.stack([records[index]["target_features"] for index in train_indices])
    train_side = torch.stack([records[index]["side_features"] for index in train_indices])
    train_labels = torch.tensor(
        [
            score_retention_levels(
                records[index]["accepted_prefix_by_retention"],
                _costs_for_record(records[index], profiles),
                token_cost_per_ms=args.token_cost_per_ms,
            )[0]
            for index in train_indices
        ],
        dtype=torch.long,
    )
    train_video_ids = [str(records[index]["video_id"]) for index in train_indices]
    train_weights = _video_balanced_loss_weights(train_video_ids)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(train_features, train_side, train_labels, train_weights),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(args.epochs):
        model.train()
        for features, side, labels, weights in loader:
            features = features.to(device)
            side = side.to(device)
            labels = labels.to(device)
            weights = weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, side)
            loss = (nn.functional.cross_entropy(logits, labels, reduction="none") * weights).mean()
            loss.backward()
            optimizer.step()
        val_loss, _ = _evaluate_model(
            model,
            records,
            split_indices["validation"],
            profiles,
            token_cost_per_ms=args.token_cost_per_ms,
            device=device,
        )
        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("router training did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    model.to(device).eval()

    validation_indices = split_indices["validation"]
    _, validation_predictions = _evaluate_model(
        model,
        records,
        validation_indices,
        profiles,
        token_cost_per_ms=args.token_cost_per_ms,
        device=device,
    )
    validation_buckets = sorted(
        {int(records[index]["visual_token_bucket"]) for index in validation_indices}
    )
    static_actions: dict[int, int] = {}
    for bucket in validation_buckets:
        bucket_indices = [
            index
            for index in validation_indices
            if int(records[index]["visual_token_bucket"]) == bucket
        ]
        totals = [0.0] * len(RETENTION_LEVELS)
        for record_index in bucket_indices:
            _, utilities = score_retention_levels(
                records[record_index]["accepted_prefix_by_retention"],
                _costs_for_record(records[record_index], profiles),
                token_cost_per_ms=args.token_cost_per_ms,
            )
            for class_index, value in enumerate(utilities):
                totals[class_index] += value
        static_actions[bucket] = max(
            range(len(RETENTION_LEVELS)),
            key=lambda class_index: (totals[class_index] / len(bucket_indices), -class_index),
        )

    test_indices = split_indices["test"]
    _, test_predictions = _evaluate_model(
        model,
        records,
        test_indices,
        profiles,
        token_cost_per_ms=args.token_cost_per_ms,
        device=device,
    )
    test_buckets = sorted(
        {int(records[index]["visual_token_bucket"]) for index in test_indices}
    )
    for bucket in test_buckets:
        if bucket not in static_actions:
            val_candidates = sorted(validation_buckets)
            nearest = min(val_candidates, key=lambda value: (abs(value - bucket), value))
            static_actions[bucket] = static_actions[nearest]
    test_rates: dict[int, list[float]] = {}
    for bucket in test_buckets:
        bucket_actions = [
            prediction
            for index, prediction in zip(test_indices, test_predictions, strict=True)
            if int(records[index]["visual_token_bucket"]) == bucket
        ]
        counts = Counter(bucket_actions)
        total = max(1, len(bucket_actions))
        test_rates[bucket] = [counts[index] / total for index in range(len(RETENTION_LEVELS))]

    classifier_utility, classifier_by_bucket, classifier_by_video = _aggregate_utility(
        records,
        test_indices,
        test_predictions,
        profiles,
        token_cost_per_ms=args.token_cost_per_ms,
    )
    static_predictions = [
        static_actions[int(records[index]["visual_token_bucket"])] for index in test_indices
    ]
    static_utility, static_by_bucket, static_by_video = _aggregate_utility(
        records,
        test_indices,
        static_predictions,
        profiles,
        token_cost_per_ms=args.token_cost_per_ms,
    )
    random_utility, random_by_bucket, random_by_video = _aggregate_utility(
        records,
        test_indices,
        None,
        profiles,
        token_cost_per_ms=args.token_cost_per_ms,
        random_rates=test_rates,
    )
    label_frequencies = {
        _level_key(level): int(sum(prediction == index for prediction in test_predictions))
        for index, level in enumerate(RETENTION_LEVELS)
    }
    classifier_static_differences = [
        classifier_by_video[video_id] - static_by_video[video_id]
        for video_id in sorted(classifier_by_video)
        if video_id in static_by_video
    ]
    classifier_random_differences = [
        classifier_by_video[video_id] - random_by_video[video_id]
        for video_id in sorted(classifier_by_video)
        if video_id in random_by_video
    ]
    metadata = {
        "training_script": "train_dflash_visual_retention_router.py",
        "seed": int(args.seed),
        "best_epoch": int(best_epoch),
        "best_validation_cross_entropy": float(best_val_loss),
        "token_cost_per_ms": float(args.token_cost_per_ms),
        "cost_profile_sha256": _sha256(cost_path),
        "cost_profile_json": str(cost_path),
        "replay_shards": [str(path) for path in replay_paths],
        "split_video_ids": split,
        "retention_levels": list(RETENTION_LEVELS),
        "model_provenance": model_provenance,
    }
    output_path = Path(args.output).expanduser().resolve()
    save_router_checkpoint(output_path, model.cpu(), metadata=metadata)
    report = {
        "feature_size": feature_size,
        "record_count": len(records),
        "video_count": len(set(str(row["video_id"]) for row in records)),
        "split_video_counts": {name: len(values) for name, values in split.items()},
        "split_record_counts": {name: len(values) for name, values in split_indices.items()},
        "best_epoch": best_epoch,
        "best_validation_cross_entropy": best_val_loss,
        "static_retention_by_visual_bucket": {
            str(bucket): RETENTION_LEVELS[class_index]
            for bucket, class_index in static_actions.items()
        },
        "test_policy_selection_counts": label_frequencies,
        "test_policy_selection_rates_by_visual_bucket": {
            str(bucket): {
                _level_key(level): float(test_rates[bucket][class_index])
                for class_index, level in enumerate(RETENTION_LEVELS)
            }
            for bucket in test_buckets
        },
        "test_mean_utility_video_balanced": {
            "classifier": classifier_utility,
            "static_validation_selected": static_utility,
            "matched_rate_random_expected": random_utility,
        },
        "test_mean_utility_by_visual_bucket": {
            "classifier": classifier_by_bucket,
            "static_validation_selected": static_by_bucket,
            "matched_rate_random_expected": random_by_bucket,
        },
        "test_classifier_utility_difference_ci95_video_bootstrap": {
            "vs_static_validation_selected": _bootstrap_mean_ci(
                classifier_static_differences, seed=args.seed + 101
            ),
            "vs_matched_rate_random_expected": _bootstrap_mean_ci(
                classifier_random_differences, seed=args.seed + 211
            ),
        },
        "checkpoint": str(output_path),
        "metadata": metadata,
    }
    report_path = output_path.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        type=Path,
        nargs="+",
        required=True,
        help="one or more .adaptive.pt shards or directories containing them",
    )
    parser.add_argument("--cost-profile-json", type=Path, required=True)
    parser.add_argument("--token-cost-per-ms", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = _train(args)
    print(
        json.dumps(
            {
                "checkpoint": report["checkpoint"],
                "report": str(Path(report["checkpoint"]).with_suffix(".report.json")),
                "record_count": report["record_count"],
                "test_mean_utility_video_balanced": report[
                    "test_mean_utility_video_balanced"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

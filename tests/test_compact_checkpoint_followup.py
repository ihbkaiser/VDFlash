import csv
import gzip
import json
import time

from scripts.plan_checkpoint_followup import job_complete, job_signature


def write_receipt(job, output, sources):
    output.mkdir(parents=True, exist_ok=True)
    (output / ".job.lock").touch()
    receipt = {
        "job_id": job["job_id"],
        "phase": job["phase"],
        "job_signature": job_signature(job),
        "sample_count": len(job["sample_ids"]),
        "case_count": len(job["sample_ids"]) * len(job["arms"]),
        "component": job["component"],
        "checkpoints": sorted({model for model, _ in job["arms"]}),
        "sources": [str(path) for path in sources],
    }
    (output / "audit_receipt.json").write_text(json.dumps(receipt))


def test_compact_timing_keeps_aggregate_and_completion_receipt(tmp_path):
    from scripts.compact_checkpoint_followup import compact_completed_job

    job = dict(job_id="p1-001", phase=1, runner="paired_timing", component="deployment",
               sample_ids=["sample-1"], arms=[["Balanced", "Ret10"]])
    output = tmp_path / "p1-001"
    summary = output / "summary.json"
    samples = output / "samples.jsonl"
    summary.parent.mkdir(parents=True)
    summary.write_text('{"num_completed": 1}')
    samples.write_text('{"sample_id":"sample-1","target_prediction_text":"long raw output"}\n')
    write_receipt(job, output, [summary, samples])

    result = compact_completed_job(job, output)

    assert result["removed_bytes"] > 0
    assert summary.is_file()
    assert not samples.exists()
    assert job_complete(job, output)
    receipt = json.loads((output / "audit_receipt.json").read_text())
    assert receipt["sources"] == [str(summary)]
    assert receipt["compaction"]["profile"] == "summary_only"
    receipt_contents = (output / "audit_receipt.json").read_bytes()
    time.sleep(0.01)
    repeated = compact_completed_job(job, output)
    assert repeated["removed_files"] == 0
    assert (output / "audit_receipt.json").read_bytes() == receipt_contents


def test_compact_attention_preserves_iter_position_aggregate(tmp_path):
    from scripts.compact_checkpoint_followup import compact_completed_job

    job = dict(job_id="p2-005", phase=2, runner="attention", component="attention",
               sample_ids=["sample-1"], arms=[["Balanced", "Ret50"]])
    output = tmp_path / "p2-005"
    analysis = output / "analysis"
    tasks = output / "tasks" / "run" / "attention"
    analysis.mkdir(parents=True)
    tasks.mkdir(parents=True)
    audit = analysis / "audit_and_summary.json"
    case_summary = analysis / "case_attention_summary.csv"
    audit.write_text('{"rows_valid": 2}')
    case_summary.write_text("row_id,visual_mass\nrow-1,0.5\n")
    (tasks / "attention_000001.pt.zst").write_bytes(b"raw-shard")
    forward = analysis / "attention_forward_summaries.jsonl.gz"
    records = []
    for sample, values in (("sample-1", (0.2, 0.4)), ("sample-2", (0.6, 0.8))):
        records.append({
            "row_id": sample,
            "checkpoint_name": "balanced",
            "sample_id": sample,
            "target_visual_tokens": 400,
            "visual_condition": "retained_50",
            "layer_index": 3,
            "round_index": 2,
            "answer_position_start": 4,
            "head_count": 2,
            "query_count": 1,
            "key_count": 10,
            "valid_query_head_rows": 2,
            "region_key_counts": {"visual": 2, "question_text": 1},
            "region_mass_by_head": [[values[0], 1 - values[0]], [values[1], 1 - values[1]]],
            "region_density_by_head": [[values[0] / 2, 1 - values[0]], [values[1] / 2, 1 - values[1]]],
            "region_mass_by_query_head": [[[values[0], 1 - values[0]], [values[1], 1 - values[1]]]],
            "entropy_by_head": [1.0, 3.0],
            "normalized_entropy_by_head": [0.2, 0.6],
        })
    with gzip.open(forward, "wt") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    write_receipt(job, output, [audit, case_summary])

    result = compact_completed_job(job, output)

    compact = analysis / "attention_round_position_summary.csv"
    with compact.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["n_forward_records"] == "2"
    assert float(rows[0]["mean_mass_visual_by_head"]) == 0.5
    assert not forward.exists()
    assert not tasks.exists()
    assert audit.is_file() and case_summary.is_file()
    assert result["removed_bytes"] > 0
    assert job_complete(job, output)


def test_compact_replay_keeps_aggregate_tables(tmp_path):
    from scripts.compact_checkpoint_followup import compact_completed_job

    job = dict(job_id="p4-055", phase=4, runner="replay_pair", component="replay_pair",
               sample_ids=["sample-1"], arms=[["DSpark", "Full/Cut"]])
    output = tmp_path / "p4-055"
    analysis = output / "analysis"
    pairs = output / "pairs"
    analysis.mkdir(parents=True)
    pairs.mkdir()
    summary = analysis / "summary.json"
    sample_means = analysis / "sample_means.csv"
    slot_risk = analysis / "slot_risk_by_sample.csv"
    summary.write_text('{"tau": 1.5}')
    sample_means.write_text("sample_id,mean\nsample-1,1.5\n")
    slot_risk.write_text("sample_id,slot,accepted\nsample-1,1,1\n")
    raw_pair = pairs / "sample-1.jsonl.gz"
    raw_pair.write_bytes(b"raw-pair")
    write_receipt(job, output, [summary, sample_means, slot_risk])

    compact_completed_job(job, output)

    assert not pairs.exists()
    assert summary.is_file() and sample_means.is_file() and slot_risk.is_file()
    assert job_complete(job, output)

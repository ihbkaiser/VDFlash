import csv
import gzip
import hashlib
import json
import subprocess
import sys


def _write_json(path, value):
    path.write_text(json.dumps(value))


def test_attention_recovery_validates_before_pruning(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    tasks = tmp_path / "tasks/v400"
    tasks.mkdir(parents=True)
    cases = analysis / "case_attention_summary.csv"
    tokens = [1, 2, 3]
    digest = hashlib.sha256(b"".join(v.to_bytes(8, "big") for v in tokens)).hexdigest()
    key = dict(row_id="case", checkpoint_name="balanced", sample_id="video",
               target_visual_tokens=400, visual_condition="full", status="ok")
    with cases.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, [*key])
        writer.writeheader()
        writer.writerow(key)
    _write_json(tmp_path / "run_config.json", dict(run_id="job", conditions=["full"]))
    _write_json(tmp_path / "audit_receipt.json", dict(
        job_id="job", component="attention", sample_count=1, case_count=1, sources=[str(cases)],
    ))
    (tmp_path / ".job.lock").touch()
    _write_json(tasks / "cases.jsonl", dict(
        **key, visual_positions_original=[2], visual_positions=[2], actual_visual_tokens=1,
        draft_context_visual_tokens=1, target_input_fingerprint="input", prompt_input_ids_sha256="prompt",
        target_output_hash=digest, speculative_output_hash=digest, target_output_ids=tokens,
        speculative_output_ids=tokens, acceptance_rounds=[], attention_capture={"record_count": 2},
    ))
    forward = analysis / "attention_forward_summaries.jsonl.gz"
    record = dict(**key, layer_index=0, head_count=1, query_count=1, key_count=1,
                  valid_query_head_rows=1, region_key_counts={"visual": 1, "answer_hint": 0},
                  region_mass_by_head=[[1, 0]], region_density_by_head=[[1, 0]])

    def write_forwards(positions):
        with gzip.open(forward, "wt") as stream:
            for i, position in enumerate(positions):
                stream.write(json.dumps(dict(**record, round_index=i, answer_position_start=position)) + "\n")

    command = [sys.executable, "-m", "scripts.checkpoint_recovery_mechanisms",
               "--job-dir", str(tmp_path), "--prune"]
    write_forwards([0])
    failed = subprocess.run(command, capture_output=True, text=True)
    assert failed.returncode != 0
    assert "Forward record count" in failed.stderr
    assert forward.is_file()
    assert (tasks / "cases.jsonl").is_file()
    sidecar = analysis / "mechanism_evidence.json.gz"
    assert not sidecar.exists()

    write_forwards([0, 2])
    subprocess.run(command, check=True)
    with gzip.open(sidecar, "rt") as stream:
        evidence = json.load(stream)
    assert evidence["cases"][0]["target_output_sha256"] == digest
    assert evidence["cases"][0]["retained_visual_positions_sha256"] == (
        "038966de9f6b9a901b20b4c6ca8b2a46009feebe031babc842d43690c0bc222b"
    )
    progress = [row for row in evidence["attention"] if row["axis"] == "normalized_output_third"]
    assert [row["index"] for row in progress] == [1, 3]
    assert all(row["regions"]["answer_hint"]["density"] is None for row in progress)
    receipt = json.loads((tmp_path / "audit_receipt.json").read_text())
    assert receipt["compaction"]["preserved_source_sha256"][str(sidecar)] == hashlib.sha256(
        sidecar.read_bytes()
    ).hexdigest()
    assert not forward.exists()
    subprocess.run(command, check=True)

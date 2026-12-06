import pytest

from scripts.plan_checkpoint_followup import build_jobs, select_records


def case(sample, arm, checkpoint="Balanced", component="sweep"):
    return dict(checkpoint=checkpoint, sample_id=sample, arm=arm, component=component,
                dataset="vdc", budget=13000)


def test_jobs_keep_exact_arms_and_share_ar_only_for_identical_case_blocks():
    rows = [case("a", "Ret10"), case("b", "Ret10"), case("a", "Full", "Self-Distill")]
    jobs = build_jobs(rows, rows)
    assert [(j["sample_ids"], len(j["arms"])) for j in jobs] == [(["a"], 2), (["b"], 1)]
    assert all(j["phase"] == 1 and j["runner"] == "paired_timing" for j in jobs)


def test_duplicate_and_missing_ids_fail():
    row = case("a", "Ret10")
    with pytest.raises(ValueError, match="Duplicate"):
        build_jobs([row, row], [])
    with pytest.raises(ValueError, match="missing"):
        select_records([{"sample_id": "a"}], ["b"])


def test_non_timing_work_does_not_use_paired_runner():
    rows = [case("a", "Ret75", component="attention"),
            case("a", "Full/Cut", component="replay_pair"), case("a", "Full", "DSpark")]
    assert {j["runner"] for j in build_jobs(rows, [])} == {"attention", "replay_pair", "dspark"}


def test_command_preserves_backend_ids_and_heldout_token_cap(tmp_path):
    from scripts.plan_checkpoint_followup import timing_command

    row = dict(case("a", "Ret10", component="heldout"), dataset="mvbench", budget=0)
    job, = build_jobs([row], [])
    config = dict(manifests={"mvbench": "manifest.jsonl"}, target_config="target.json",
                  dataset_roots={"mvbench": "videos"},
                  models={"Balanced": {"config": "draft.json", "checkpoint": "draft.pt"}})
    args = timing_command(job, config, tmp_path, "cuda:1")
    assert args[-2:] == ["--sample-ids", "a"]
    assert args[args.index("--max-new-tokens") + 1] == "64"
    assert args[args.index("--dataset-root") + 1] == "videos"
    assert "balanced_Ret10:balanced:.10:temporal_spatial" in args


def test_mechanism_jobs_are_isolated_by_checkpoint():
    rows = [case("a", "Ret75", component="attention"),
            case("a", "Ret50", "E2", "attention")]
    jobs = build_jobs(rows, [])
    assert len(jobs) == 2
    assert all(len({model for model, _ in job["arms"]}) == 1 for job in jobs)


def test_zero_is_explicit_in_paired_command(tmp_path):
    from scripts.plan_checkpoint_followup import timing_command

    job, = build_jobs([case("a", "Zero", component="zero")], [])
    config = dict(manifests={"vdc": "manifest.jsonl"}, target_config="target.json",
                  calibration="calibration.jsonl",
                  models={"Balanced": {"config": "draft.json", "checkpoint": "draft.pt"}})
    args = timing_command(job, config, tmp_path, "cuda:0")
    assert "balanced_Zero:balanced:zero:temporal_spatial" in args


def test_audit_rejects_duplicate_or_missing_cases():
    from scripts.audit_checkpoint_followup import check_exact

    with pytest.raises(ValueError, match="missing"):
        check_exact([("a", "Full"), ("a", "Full")], {("a", "Full"), ("a", "Cut")})


def test_attention_command_writes_exact_cohort_and_selector(tmp_path):
    import json
    from scripts.plan_checkpoint_followup import mechanism_command

    target = tmp_path / "target"
    target.mkdir()
    target_cfg = tmp_path / "target.json"
    target_cfg.write_text(json.dumps({"target_model": str(target)}))
    draft = tmp_path / "draft.pt"
    draft.touch()
    rows = [case("a", "Ret75", component="attention")]
    job, = build_jobs(rows, [])
    config = dict(target_config=str(target_cfg), manifests={"vdc": "manifest.jsonl"},
                  calibration="calibration.jsonl", video_root="videos",
                  models={"Balanced": {"config": str(target_cfg), "checkpoint": str(draft)}})
    output = tmp_path / "run"
    command = mechanism_command(job, config, output, "cuda:0")
    assert command[-2:] == ["--conditions", "retained_75"]
    assert command[command.index("--visual-selector") + 1] == "temporal_spatial"
    assert json.loads((output / "cohort.json").read_text())["sample_ids"] == ["a"]
    with pytest.raises(ValueError, match="changed"):
        mechanism_command(dict(job, sample_ids=["b"]), config, output, "cuda:0")


def test_smoke_receipt_cannot_mark_full_job_complete(tmp_path):
    import json
    from scripts.plan_checkpoint_followup import job_complete, job_signature, output_for_job

    job, = build_jobs([case("a", "Ret10"), case("b", "Ret10")], [])
    smoke_dir, smoke = output_for_job(tmp_path, job, 1)
    assert smoke_dir.name.endswith("-smoke-1")
    smoke_dir.mkdir()
    source = smoke_dir / "samples.jsonl"
    source.touch()
    (smoke_dir / "audit_receipt.json").write_text(json.dumps(
        {"job_signature": job_signature(smoke), "case_count": 1, "sources": [str(source)]}))
    assert job_complete(smoke, smoke_dir)
    assert not job_complete(job, smoke_dir)
    source.unlink()
    assert not job_complete(smoke, smoke_dir)


def test_device_assignment_keeps_long_timing_on_primary():
    from scripts.plan_checkpoint_followup import phase_device

    assert phase_device({"phase": 2, "budget": 13000, "runner": "paired_timing"},
                        "cuda:0", "cuda:1") == "cuda:0"
    assert phase_device({"phase": 2, "budget": 13000, "runner": "replay_pair"},
                        "cuda:0", "cuda:1") == "cuda:1"
    assert phase_device({"phase": 4, "budget": 400, "runner": "attention"},
                        "cuda:0", "cuda:1") == "cuda:1"
    assert phase_device({"phase": 4, "budget": 13000, "runner": "dspark"},
                        "cuda:0", "cuda:1") == "cuda:1"
    assert phase_device({"phase": 4, "budget": 25000, "runner": "dspark"},
                        "cuda:0", "cuda:1") == "cuda:0"


def test_report_uses_only_full_audit_receipts(tmp_path):
    from scripts.audit_checkpoint_followup import write_report
    from scripts.plan_checkpoint_followup import output_for_job

    jobs = build_jobs([case("a", "Full"), case("b", "Full")], [])
    out, _ = output_for_job(tmp_path, jobs[0], 1)
    out.mkdir()
    (out / "audit_receipt.json").write_text('{"case_count": 1}')
    destination = tmp_path / "report.md"
    write_report(jobs, tmp_path, destination)
    assert "Đã nghiệm thu 0/2" in destination.read_text()


def test_replay_risk_set_excludes_censored_slots():
    from scripts.audit_checkpoint_followup import replay_block_counts

    assert replay_block_counts([True, False, True]) == [(1, 1, 0), (1, 0, 1), (0, 0, 0)]
    assert replay_block_counts([True]) == [(1, 1, 0)]


def test_phase_dispatches_only_selected_jobs_on_assigned_devices(tmp_path, monkeypatch):
    import json
    import sys
    from scripts import plan_checkpoint_followup as followup

    pending = [case("a", "Ret10", component="deployment"),
               dict(case("b", "Ret10"), budget=400),
               case("c", "Full", checkpoint="DSpark")]
    gaps = tmp_path / "gaps.jsonl"
    gaps.write_text("".join(json.dumps(row) + "\n" for row in pending))
    priority = tmp_path / "priority.jsonl"
    priority.write_text("".join(json.dumps(row) + "\n" for row in pending[:2]))
    model = tmp_path / "model"
    model.touch()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"models": {"Balanced": {"config": str(model), "checkpoint": str(model)}}}))
    output = tmp_path / "results"
    calls = []

    def fake_execute(job, config, path, device, **kwargs):
        calls.append((job["budget"], device))

    monkeypatch.setattr(followup, "execute_job", fake_execute)
    monkeypatch.setattr(sys, "argv", ["plan", "--gaps", str(gaps), "--priority", str(priority),
                                     "--config", str(config), "--output-root", str(output),
                                     "--run-phase", "1", "--secondary-device", "cuda:1"])
    followup.main()
    assert set(calls) == {(13000, "cuda:0"), (400, "cuda:1")}
    assert (output / "phase-1-inputs.json").is_file()

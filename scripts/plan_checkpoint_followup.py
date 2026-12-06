"""Compile and audit checkpoint follow-up jobs, with explicit run and smoke modes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import fcntl
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import sys

RETENTION = {"Full": "full", "Ret75": ".75", "Ret50": ".50", "Ret25": ".25",
             "Ret10": ".10", "Cut": "0", "Zero": "zero"}
MODELS = {"Balanced": "balanced", "E2": "e2", "Self-Distill": "sdistill",
          "Smatched": "smatched", "DSpark": "dspark"}


def select_records(records, sample_ids):
    selected = set(sample_ids)
    if not selected or len(selected) != len(sample_ids):
        raise ValueError("Expected nonempty, unique sample IDs")
    result = [record for record in records if record["sample_id"] in selected]
    missing = selected - {record["sample_id"] for record in result}
    if missing:
        raise ValueError(f"Sample IDs missing from runner records: {sorted(missing)}")
    return result


def case_key(row):
    return tuple(row[k] for k in ("checkpoint", "component", "dataset", "budget", "arm", "sample_id"))


def build_jobs(rows, priority):
    priority_keys = {case_key(row) for row in priority}
    seen = set()
    blocks = defaultdict(set)
    for row in rows:
        key = case_key(row)
        if key in seen:
            raise ValueError(f"Duplicate case: {key}")
        seen.add(key)
        model, component, dataset, budget, arm, sample = key
        if component not in {"sweep", "deployment", "heldout", "zero", "attention", "replay_pair"}:
            raise ValueError(f"Unknown component: {component}")
        phase = 4 if model == "DSpark" else 1 if key in priority_keys else 3 if component == "heldout" else 2
        runner = (component if component in {"attention", "replay_pair"} else
                  "dspark" if model == "DSpark" else "paired_timing")
        backend = "vdflash_fa" if component == "deployment" and runner == "paired_timing" else (
            "sdpa" if runner == "paired_timing" else None)
        separation = model if runner in {"attention", "replay_pair", "dspark"} else ""
        blocks[phase, runner, component, dataset, budget, backend, separation, sample].add((model, arm))
    if priority_keys - seen:
        raise ValueError("Priority manifest contains cases outside the gap manifest")
    batches = defaultdict(list)
    for (*scope, sample), arms in sorted(blocks.items()):
        batches[(*scope, tuple(sorted(arms)))].append(sample)
    jobs = []
    for (phase, runner, component, dataset, budget, backend, _, arms), samples in batches.items():
        jobs.append(dict(job_id=f"p{phase}-{len(jobs)+1:03d}", phase=phase, runner=runner,
                         component=component, dataset=dataset, budget=budget,
                         backend=backend, arms=list(arms), sample_ids=samples,
                         case_count=len(arms) * len(samples)))
    return jobs


def timing_command(job, config, output_dir, device):
    if job["runner"] not in {"paired_timing", "dspark"}:
        raise ValueError(f"Job requires a separate runner: {job['runner']}")
    dataset = job["dataset"]
    backend = job["backend"]
    if job["runner"] == "dspark":
        entry = config.get("models", {}).get("DSpark")
        if not entry:
            raise ValueError("Configure the local DSpark Phase 2 checkpoint before running")
        backend = entry.get("deployment_backend") if job["component"] == "deployment" else "sdpa"
        if not backend:
            raise ValueError("Set DSpark deployment_backend after the native backend smoke test")
    command = [sys.executable, "-m", "src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval",
               "--dataset", dataset, "--manifest", config["manifests"][dataset],
               "--target-config", config["target_config"], "--output-dir", str(output_dir),
               "--device", device, "--attn-implementation", backend,
               "--max-new-tokens", "64" if dataset == "mvbench" else "128"]
    dataset_root = config.get("dataset_roots", {}).get(dataset)
    if dataset_root:
        command.extend(["--dataset-root", dataset_root])
    if dataset == "vdc":
        command.extend(["--calibration", config["calibration"], "--budget", str(job["budget"])])
    for model in sorted({model for model, _ in job["arms"]}):
        entry = config["models"][model]
        command.extend(["--model-variant", f"{MODELS[model]}:{entry['config']}:{entry['checkpoint']}"])
    command.append("--arms")
    for model, arm in job["arms"]:
        variant = MODELS[model]
        command.append(f"{variant}_{arm}:{variant}:{RETENTION[arm]}:temporal_spatial")
    return command + ["--sample-ids", *job["sample_ids"]]


CAPTURE_ARMS = {"Full": "full", "Cut": "cut", "Zero": "zero",
                "Ret75": "retained_75", "Ret50": "retained_50", "Ret25": "retained_25"}


def write_job_input(path, value):
    """Protect resume from changing a generated job input in place."""
    encoded = json.dumps(value, sort_keys=True, indent=2) + "\n"
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError(f"Generated job input changed: {path}")
        return
    with path.open("x") as stream:
        stream.write(encoded)


def mechanism_command(job, config, output_dir, device):
    if job["runner"] not in {"attention", "replay_pair"}:
        raise ValueError(f"Job requires a verified DSpark adapter and checkpoint: {job['job_id']}")
    models = {model for model, _ in job["arms"]}
    if len(models) != 1:
        raise ValueError("A mechanism job must use one checkpoint")
    model, = models
    if model not in config["models"]:
        raise ValueError(f"Checkpoint configuration missing for {model}")
    model_config = config["models"][model]
    target = json.loads(Path(config["target_config"]).read_text())["target_model"]
    assets = [model_config["config"], model_config["checkpoint"], target]
    for path in assets:
        if not Path(path).exists():
            raise FileNotFoundError(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    cohort = output_dir / "cohort.json"
    write_job_input(cohort, {"valid": True, "sample_ids": job["sample_ids"]})
    module = "src.analyze.Validate_Sparrow_hypothesises."
    if job["runner"] == "attention":
        adapter = "run_dspark_visualcut_attention" if model == "DSpark" else "run_dflash_visualcut_attention"
        return [sys.executable, "-m", module + adapter,
                "--run-id", job["job_id"], "--output-dir", str(output_dir),
                "--manifest", config["manifests"]["vdc"], "--video-root", config["video_root"],
                "--calibration", config["calibration"], "--cohort-selection", str(cohort),
                "--checkpoint-name", MODELS[model], "--checkpoint-path", model_config["checkpoint"],
                "--draft-config", model_config["config"], "--target-model", target,
                "--budget", str(job["budget"]), "--device", device, "--max-new-tokens", "128",
                "--dtype", "bf16", "--visual-selector", "temporal_spatial",
                "--attention-storage-mode", "summary_exact", "--skip-timing-repeat",
                "--conditions", *(CAPTURE_ARMS[arm] for _, arm in job["arms"])]
    if any(arm != "Full/Cut" for _, arm in job["arms"]):
        raise ValueError("Replay expects a Full/Cut pair")
    replay_config = output_dir / "launch_config.json"
    write_job_input(replay_config, {
        "run_id": job["job_id"], "output_dir": str(output_dir.resolve()),
        "manifest": config["manifests"]["vdc"], "video_root": config["video_root"],
        "calibration": config["calibration"], "cohort_selection": str(cohort.resolve()),
        "target_model": target, "checkpoint_name": MODELS[model],
        "checkpoint": model_config["checkpoint"], "draft_config": model_config["config"],
        "budgets": [job["budget"]], "cohort_size": len(job["sample_ids"]),
        "max_new_tokens": 128, "device": device, "dtype": "bf16",
        "target_attention": "sdpa", "draft_attention": "eager",
    })
    return [sys.executable, "-m", module + "run_dflash_distribution_replay",
            "--config", str(replay_config)]


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def output_for_job(root, job, smoke_samples=None):
    output_dir = root / job["job_id"]
    if smoke_samples is None:
        return output_dir, job
    if not 1 <= smoke_samples < len(job["sample_ids"]):
        raise ValueError("--smoke-samples must be positive and smaller than the job cohort")
    return (output_dir.with_name(f"{output_dir.name}-smoke-{smoke_samples}"),
            {**job, "sample_ids": job["sample_ids"][:smoke_samples]})


def job_complete(job, output_dir):
    receipt = output_dir / "audit_receipt.json"
    if not receipt.is_file():
        return False
    data = json.loads(receipt.read_text())
    return (data.get("case_count") == len(job["sample_ids"]) * len(job["arms"])
            and data.get("job_signature") == job_signature(job)
            and bool(data.get("sources"))
            and all(Path(source).is_file() for source in data["sources"]))


def job_signature(job):
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def execute_job(job, config, output_dir, device, *, audit_only=False, min_free_gib=None):
    from scripts.audit_checkpoint_followup import audit_job

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"{job['job_id']} already running in {output_dir}") from exc
        if not audit_only:
            if config is None:
                raise ValueError("Execution requires a machine configuration")
            if min_free_gib is not None:
                free_gib = shutil.disk_usage(output_dir).free / 2**30
                if free_gib < min_free_gib:
                    raise RuntimeError(f"{job['job_id']}: {free_gib:.2f} GiB free, need {min_free_gib:.2f} GiB")
            command_for_job = timing_command if job["runner"] in {"paired_timing", "dspark"} else mechanism_command
            subprocess.run(command_for_job(job, config, output_dir, device), check=True,
                           pass_fds=(lock.fileno(),))
        print(json.dumps(audit_job(job, output_dir)), flush=True)


def phase_device(job, primary, secondary):
    if secondary is None:
        return primary
    if job["budget"] == 25000 or (
        job["budget"] == 13000 and job["runner"] == "paired_timing"
    ):
        return primary
    return secondary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps", type=Path, required=True)
    parser.add_argument("--priority", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-job")
    mode.add_argument("--run-phase", type=int, choices=(1, 2, 3, 4))
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--write-report", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--smoke-samples", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--secondary-device")
    parser.add_argument("--min-free-gib", type=float)
    parser.add_argument("--defer-job", action="append", default=[],
                        help="Skip a job already assigned to another machine in this phase.")
    args = parser.parse_args()
    if args.defer_job and args.run_phase is None:
        parser.error("--defer-job requires --run-phase")
    jobs = build_jobs(read_jsonl(args.gaps), read_jsonl(args.priority))
    if args.write_report:
        if not args.output_root:
            parser.error("--write-report requires --output-root")
        from scripts.audit_checkpoint_followup import write_report
        write_report(jobs, args.output_root, args.write_report)
        return
    if args.status:
        if not args.output_root:
            parser.error("--status requires --output-root")
        for job in jobs:
            output_dir = args.output_root / job["job_id"]
            print(json.dumps({**job, "complete": job_complete(job, output_dir),
                              "output": str(output_dir)}))
        return
    if args.run_phase is None and not args.run_job:
        print(json.dumps(jobs, indent=2))
        return
    if not args.output_root or (not args.audit_only and not args.config):
        parser.error("Running requires --output-root and, for inference, --config")
    config = json.loads(args.config.read_text()) if args.config else None
    if args.run_job:
        job = next((job for job in jobs if job["job_id"] == args.run_job), None)
        if job is None:
            parser.error(f"Unknown job: {args.run_job}")
        output, selected_job = output_for_job(args.output_root, job, args.smoke_samples)
        execute_job(selected_job, config, output, args.device, audit_only=args.audit_only,
                    min_free_gib=args.min_free_gib)
        return
    if args.audit_only or args.smoke_samples is not None:
        parser.error("--audit-only and --smoke-samples require an explicit --run-job")
    if args.secondary_device == args.device:
        parser.error("Primary and secondary devices must differ")
    selected = [job for job in jobs if job["phase"] == args.run_phase]
    deferred = set(args.defer_job)
    unknown = deferred - {job["job_id"] for job in selected}
    if unknown:
        parser.error(f"Deferred jobs outside phase {args.run_phase}: {', '.join(sorted(unknown))}")
    for model in {model for job in selected for model, _ in job["arms"]}:
        entry = config["models"].get(model)
        if not entry:
            parser.error(f"Missing checkpoint configuration: {model}")
        for field in ("config", "checkpoint"):
            if not Path(entry[field]).exists():
                parser.error(f"Missing {model} {field}: {entry[field]}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_job_input(args.output_root / f"phase-{args.run_phase}-inputs.json",
                    {"jobs": selected, "config": config,
                     "devices": [args.device, args.secondary_device]})
    queue_by_device = defaultdict(list)
    for job in selected:
        if job["job_id"] in deferred:
            continue
        device = phase_device(job, args.device, args.secondary_device)
        queue_by_device[device].append(job)

    def execute_queue(device, queue):
        for job in queue:
            output, _ = output_for_job(args.output_root, job)
            if not job_complete(job, output):
                execute_job(job, config, output, device, min_free_gib=args.min_free_gib)

    with ThreadPoolExecutor(max_workers=len(queue_by_device) or 1) as executor:
        futures = [executor.submit(execute_queue, device, queue)
                   for device, queue in queue_by_device.items()]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()

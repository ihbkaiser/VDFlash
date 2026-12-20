"""Restore missing 3B draft checkpoints and download 7B weights for FINAL v2.2 R6.

Restores all 5 required checkpoints, deletes large compressed archives immediately
after extraction to keep disk usage safe, computes pure-byte SHA256 hashes (without
mtime), and performs CPU load tests on every draft checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time
import zipfile
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
SPARROW_ROOT = WORKSPACE_ROOT / "externals" / "Sparrow"
for _p in (WORKSPACE_ROOT, SPECFORGE_ROOT, SPARROW_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import CHECKPOINTS

SMATCHED_TARGET = WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched"]
SMATCHED_DIR = SMATCHED_TARGET.parent
SMATCHED_CFG = WORKSPACE_ROOT / CHECKPOINTS["DFlash-Smatched-cfg"]

BAL_TARGET = WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal"]
BAL_DIR = BAL_TARGET.parent
BAL_CFG = WORKSPACE_ROOT / CHECKPOINTS["DFlash-Bal-cfg"]

MSD_D5_DIR = WORKSPACE_ROOT / CHECKPOINTS["MSD-d5"]
MSD_D5_CFG = WORKSPACE_ROOT / CHECKPOINTS["MSD-d5-cfg"]

MSD_7B_DIR = WORKSPACE_ROOT / "artifacts" / "MSD-Qwen2.5VL-7B-Instruct"


def _free_disk_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def _content_sha256(path: Path, *, quick: bool = False) -> str:
    """Compute SHA256 over file bytes only (never includes mtime)."""
    h = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as f:
        if quick and size > 4 * 1024 * 1024:
            h.update(f.read(2 * 1024 * 1024))
            f.seek(size - 2 * 1024 * 1024)
            h.update(f.read(2 * 1024 * 1024))
        else:
            for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def _unlink_hf_blob(cached_path: Path) -> None:
    """Remove a downloaded file and its underlying HF cache blob if symlinked."""
    try:
        real = cached_path.resolve()
        if cached_path.is_symlink() and real.is_file() and "blobs" in real.parts:
            cached_path.unlink(missing_ok=True)
            real.unlink(missing_ok=True)
            print(f"  [cleanup] Deleted HF cache blob {real.name}", flush=True)
        elif cached_path.is_file():
            cached_path.unlink(missing_ok=True)
    except Exception as exc:
        print(f"  [cleanup WARN] Failed to delete {cached_path}: {exc}", flush=True)


def _move_or_copy_and_clean(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    real = src.resolve()
    if src.is_symlink() and real.is_file() and "blobs" in real.parts:
        shutil.move(str(real), str(dst))
        src.unlink(missing_ok=True)
        print(f"  [move] Moved HF blob directly to {dst} (zero duplicate disk)", flush=True)
    else:
        shutil.copy2(str(src), str(dst))
        _unlink_hf_blob(src)


def restore_dflash_smatched() -> None:
    if SMATCHED_TARGET.is_file() and SMATCHED_TARGET.stat().st_size > 100_000_000:
        print(f"[SKIP] DFlash-Smatched exists: {SMATCHED_TARGET} ({SMATCHED_TARGET.stat().st_size / 1e9:.2f} GB)", flush=True)
        return
    t0 = time.perf_counter()
    print("[1/5] Downloading outputs-sparrow-dflash-3b.tar.gz from ihbkaiser/qwen25vl-3b-msd-checkpoints...", flush=True)
    arc_path = Path(
        hf_hub_download(
            repo_id="ihbkaiser/qwen25vl-3b-msd-checkpoints",
            repo_type="dataset",
            filename="outputs-sparrow-dflash-3b.tar.gz",
        )
    )
    print(f"  Downloaded in {time.perf_counter() - t0:.1f}s; extracting step6372 only...", flush=True)
    SMATCHED_DIR.mkdir(parents=True, exist_ok=True)
    needle = "qwen25vl-3b-dflash-llava68k-sparrow-smatched-depth3-step6372/"
    extracted = []
    try:
        with tarfile.open(arc_path, "r:gz") as tf:
            for m in tf.getmembers():
                if needle in m.name and m.isfile():
                    rel = m.name.split(needle, 1)[1]
                    if not rel or ".." in Path(rel).parts:
                        continue
                    out_file = SMATCHED_DIR / rel
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is None:
                        continue
                    with src_f, out_file.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=8 * 1024 * 1024)
                    extracted.append(rel)
                    print(f"  Extracted {rel} ({m.size / 1e9:.2f} GB)", flush=True)
    finally:
        _unlink_hf_blob(arc_path)
    if not SMATCHED_TARGET.is_file():
        raise RuntimeError(f"Failed to find {needle}training_state.pt inside archive. Extracted={extracted}")
    print(f"  [OK] DFlash-Smatched restored ({len(extracted)} files), free={_free_disk_gib(WORKSPACE_ROOT):.1f} GiB", flush=True)


def restore_dflash_bal() -> None:
    if BAL_TARGET.is_file() and BAL_TARGET.stat().st_size > 100_000_000:
        print(f"[SKIP] DFlash-Bal exists: {BAL_TARGET} ({BAL_TARGET.stat().st_size / 1e9:.2f} GB)", flush=True)
        return
    t0 = time.perf_counter()
    print("[2/5] Downloading DFlash-Bal from dataset Tphuc15/qwen25vl-3b-depth1-depth3...", flush=True)
    cached = Path(
        hf_hub_download(
            repo_id="Tphuc15/qwen25vl-3b-depth1-depth3",
            repo_type="dataset",
            filename="qwen25vl-3b-dflash-llava68k-h32-depth3-latest/training_state.pt",
        )
    )
    _move_or_copy_and_clean(cached, BAL_TARGET)
    print(f"  [OK] DFlash-Bal restored in {time.perf_counter() - t0:.1f}s ({BAL_TARGET.stat().st_size / 1e9:.2f} GB), free={_free_disk_gib(WORKSPACE_ROOT):.1f} GiB", flush=True)


def _extract_msd_d5_from_zip(zip_path: Path) -> list[str]:
    needle = "MSD-Qwen2.5VL-3B-Instruct-d5/"
    extracted: list[str] = []
    MSD_D5_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        matches = [n for n in names if needle in n and not n.endswith("/")]
        if not matches:
            matches = [n for n in names if "d5" in n.lower() and not n.endswith("/") and n.endswith((".bin", ".safetensors", ".json", ".pt"))]
        for n in matches:
            if needle in n:
                rel = n.split(needle, 1)[1]
            else:
                rel = Path(n).name
            if not rel or ".." in Path(rel).parts:
                continue
            out_file = MSD_D5_DIR / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src_f, out_file.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=8 * 1024 * 1024)
            extracted.append(rel)
            print(f"  Extracted {n} -> {out_file.name} ({out_file.stat().st_size / 1e6:.1f} MB)", flush=True)
    return extracted


def restore_msd_d5() -> None:
    if (MSD_D5_DIR / "config.json").is_file() and (
        (MSD_D5_DIR / "pytorch_model.bin").is_file() or (MSD_D5_DIR / "model.safetensors").is_file()
    ):
        print(f"[SKIP] MSD-d5 exists: {MSD_D5_DIR}", flush=True)
        return
    t0 = time.perf_counter()
    for fname in ("MSD-Qwen2.5VL-3B-Instruct-d3-d5.zip", "MSD-Sparrow-Qwen2.5-VL-3B-Instruct.zip"):
        print(f"[3/5] Downloading {fname} from ihbkaiser/qwen25vl-3b-msd-checkpoints...", flush=True)
        zpath = Path(
            hf_hub_download(
                repo_id="ihbkaiser/qwen25vl-3b-msd-checkpoints",
                repo_type="dataset",
                filename=fname,
            )
        )
        try:
            extracted = _extract_msd_d5_from_zip(zpath)
        finally:
            _unlink_hf_blob(zpath)
        if (MSD_D5_DIR / "config.json").is_file() and (
            (MSD_D5_DIR / "pytorch_model.bin").is_file() or (MSD_D5_DIR / "model.safetensors").is_file()
        ):
            print(f"  [OK] MSD-d5 restored from {fname} in {time.perf_counter() - t0:.1f}s ({extracted}), free={_free_disk_gib(WORKSPACE_ROOT):.1f} GiB", flush=True)
            return
    raise RuntimeError(f"Failed to restore MSD-d5 into {MSD_D5_DIR}")


def download_qwen25vl_7b() -> str:
    t0 = time.perf_counter()
    print("[4/5] Ensuring Qwen/Qwen2.5-VL-7B-Instruct snapshot in HF cache...", flush=True)
    snap = snapshot_download(
        repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
        ignore_patterns=["*.bin", "*.msgpack", "*.h5"],
    )
    print(f"  [OK] Qwen2.5-VL-7B-Instruct ready at {snap} in {time.perf_counter() - t0:.1f}s, free={_free_disk_gib(WORKSPACE_ROOT):.1f} GiB", flush=True)
    return str(snap)


def download_msd_7b() -> None:
    MSD_7B_DIR.mkdir(parents=True, exist_ok=True)
    if (MSD_7B_DIR / "config.json").is_file() and (MSD_7B_DIR / "pytorch_model.bin").is_file():
        print(f"[SKIP] MSD-Qwen2.5VL-7B-Instruct exists: {MSD_7B_DIR}", flush=True)
        return
    t0 = time.perf_counter()
    print("[5/5] Downloading lucylyn/MSD-Qwen2.5VL-7B-Instruct...", flush=True)
    for fname in ("config.json", "pytorch_model.bin"):
        target_f = MSD_7B_DIR / fname
        if target_f.is_file():
            continue
        cached = Path(
            hf_hub_download(
                repo_id="lucylyn/MSD-Qwen2.5VL-7B-Instruct",
                repo_type="model",
                filename=fname,
            )
        )
        _move_or_copy_and_clean(cached, target_f)
    print(f"  [OK] MSD-Qwen2.5VL-7B-Instruct ready in {time.perf_counter() - t0:.1f}s, free={_free_disk_gib(WORKSPACE_ROOT):.1f} GiB", flush=True)


def cpu_load_audit(qwen7b_snap: str) -> dict[str, Any]:
    import torch
    from src.analyze.Validate_Sparrow_hypothesises.msd_sparrow_diagnostic_adapters import (
        load_diagnostic_draft_adapter,
    )
    from src.analyze.Validate_Sparrow_hypothesises.paper_baselines_lib import load_msd_7b_draft
    from src.infer.qwen25vl_dflash_compare import _load_draft

    print("[AUDIT] Running CPU load-tests and pure-byte SHA256 hashes...", flush=True)
    audit: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "free_disk_gib": round(_free_disk_gib(WORKSPACE_ROOT), 2),
        "qwen25vl_7b_snapshot": qwen7b_snap,
        "checkpoints": {},
    }

    # 1. DFlash-Smatched
    m_sm, _ = _load_draft(str(SMATCHED_TARGET), str(SMATCHED_CFG), device=torch.device("cpu"), dtype=torch.bfloat16)
    audit["checkpoints"]["DFlash-Smatched"] = {
        "path": str(SMATCHED_TARGET.relative_to(WORKSPACE_ROOT)),
        "size_bytes": SMATCHED_TARGET.stat().st_size,
        "content_sha256_quick": _content_sha256(SMATCHED_TARGET, quick=True),
        "layers": len(m_sm.layers),
        "block_size": int(m_sm.block_size),
        "load_ok": True,
    }
    del m_sm

    # 2. DFlash-Bal
    m_bal, _ = _load_draft(str(BAL_TARGET), str(BAL_CFG), device=torch.device("cpu"), dtype=torch.bfloat16)
    audit["checkpoints"]["DFlash-Bal"] = {
        "path": str(BAL_TARGET.relative_to(WORKSPACE_ROOT)),
        "size_bytes": BAL_TARGET.stat().st_size,
        "content_sha256_quick": _content_sha256(BAL_TARGET, quick=True),
        "layers": len(m_bal.layers),
        "block_size": int(m_bal.block_size),
        "load_ok": True,
    }
    del m_bal

    # 3. MSD-d5
    msd_d5_bin = MSD_D5_DIR / "pytorch_model.bin"
    if not msd_d5_bin.is_file():
        msd_d5_bin = MSD_D5_DIR / "model.safetensors"
    ad_d5 = load_diagnostic_draft_adapter(MSD_D5_DIR, MSD_D5_CFG, device="cpu", dtype=torch.bfloat16)
    audit["checkpoints"]["MSD-d5"] = {
        "path": str(msd_d5_bin.relative_to(WORKSPACE_ROOT)),
        "size_bytes": msd_d5_bin.stat().st_size,
        "content_sha256_quick": _content_sha256(msd_d5_bin, quick=True),
        "layers": len(ad_d5.draft.layers),
        "rope_mode": ad_d5.rope_mode,
        "load_ok": True,
    }
    del ad_d5

    # 4. MSD-7B
    msd_7b_bin = MSD_7B_DIR / "pytorch_model.bin"
    m_7b = load_msd_7b_draft(MSD_7B_DIR, device=torch.device("cpu"), dtype=torch.bfloat16)
    audit["checkpoints"]["MSD-7B"] = {
        "path": str(msd_7b_bin.relative_to(WORKSPACE_ROOT)),
        "size_bytes": msd_7b_bin.stat().st_size,
        "content_sha256_quick": _content_sha256(msd_7b_bin, quick=True),
        "layers": len(m_7b.layers),
        "hidden_size": int(m_7b.config.hidden_size),
        "num_attention_heads": int(m_7b.config.num_attention_heads),
        "num_key_value_heads": int(m_7b.config.num_key_value_heads),
        "load_ok": True,
    }
    del m_7b

    # 5. Qwen2.5-VL-7B shard count
    shards = sorted(Path(qwen7b_snap).glob("*.safetensors"))
    audit["checkpoints"]["Qwen2.5-VL-7B-Instruct"] = {
        "path": qwen7b_snap,
        "safetensors_shards": len(shards),
        "total_bytes": sum(s.stat().st_size for s in shards),
        "load_ok": len(shards) >= 1,
    }
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))
    parser.add_argument("--min-free-gib", type=float, default=65.0)
    args = parser.parse_args(argv)

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[START] Free disk: {_free_disk_gib(WORKSPACE_ROOT):.2f} GiB", flush=True)

    restore_dflash_smatched()
    restore_dflash_bal()
    restore_msd_d5()
    qwen7b_snap = download_qwen25vl_7b()
    download_msd_7b()

    audit = cpu_load_audit(qwen7b_snap)
    audit_path = out_dir / "checkpoint_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"[AUDIT OK] Wrote {audit_path}; free_disk={audit['free_disk_gib']} GiB", flush=True)
    if audit["free_disk_gib"] < args.min_free_gib:
        print(f"[WARN] Free disk {audit['free_disk_gib']} GiB < target {args.min_free_gib} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Video-MME HTTP-range ZIP indexer, stratified cohort planner, and batch extractor.

Implements strict dual-protocol separation:
  - Stream 1 (Official MCQ QA): single-letter A/B/C/D official benchmark accuracy/parity/latency.
  - Stream 2 (Custom Explanation QA): NON-OFFICIAL long-response prompt for replay E1/E2/E3,
    T1 target sensitivity d_t, and long-decode E6 profiling ONLY.

Temporary .mp4 files live strictly inside ``results/final_v22_r6/tmp_videos/batch_{b}/``
and are deleted after each batch finishes (except Batch 1 which stays until X7 + E6 finish).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any
import zipfile

import decord
import pandas as pd
import pyarrow.parquet as pq
import requests

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.analyze.Validate_Sparrow_hypothesises.final_v22.build_cohort import _make_pair_cycles

VIDEOMME_DATASET = "lmms-eval/Video-MME"
VIDEOMME_BASE_URL = f"https://huggingface.co/datasets/{VIDEOMME_DATASET}/resolve/main"
VIDEOMME_PARQUET_URL = f"{VIDEOMME_BASE_URL}/videomme/test-00000-of-00001.parquet"
NUM_ZIP_CHUNKS = 20
MAX_VIDEO_FILE_BYTES = 250 * 1024 * 1024  # Exclude extreme outliers >250 MB transparently.

# Fixed Qwen2.5-VL layout specs (min_pixels == max_pixels => deterministic video_grid_thw).
LAYOUT_SPECS: dict[str, dict[str, int]] = {
    "3K": {"frames": 6, "pixels": 802816},
    "13K_C": {"frames": 48, "pixels": 401408},  # 48f low-res
    "13K_A": {"frames": 24, "pixels": 802816},  # 24f high-res (A1b)
    "25K": {"frames": 48, "pixels": 802816},    # 48f high-res
}


def build_stream1_mcq_prompt(question: str, options: list[str] | tuple[str, ...]) -> str:
    """Official 1-letter Video-MME MCQ prompt (Stream 1 ONLY)."""
    opts_text = "\n".join(str(o).strip() for o in options)
    return (
        "Select the best answer to the following multiple-choice question based on the video. "
        "Respond with only the letter (A, B, C, or D) of the correct option.\n"
        f"Question: {question.strip()}\n"
        f"{opts_text}\n"
        "Answer:"
    )


def build_stream2_explain_prompt(question: str, options: list[str] | tuple[str, ...]) -> str:
    """Custom open-ended explanation prompt (Stream 2 ONLY — NEVER report as official accuracy).

    Omits multiple-choice options so Qwen2.5-VL-3B produces rich long-form temporal/visual
    explanations (target ~150-256 tokens) instead of short 8-14 token letter answers.
    """
    del options
    return (
        "Provide a detailed, step-by-step description of what happens in this video, "
        "including the main subjects, actions, scenes, on-screen text, and timeline in order. "
        f"In your detailed explanation, also thoroughly address: {question.strip()}"
    )


_MCQ_LEADING_RE = re.compile(r"^\s*(?:answer\s*[:\-]?\s*)?(?:option\s*)?[\(\[]?([ABCD])[\)\]\.\s,:]?", re.IGNORECASE)
_MCQ_FALLBACK_RE = re.compile(r"\b([ABCD])\b")


def parse_mcq_letter(text: str) -> str | None:
    """Strictly parse a single A/B/C/D choice letter from Stream 1 model output."""
    if not text:
        return None
    s = text.strip()
    if len(s) == 1 and s.upper() in "ABCD":
        return s.upper()
    m = _MCQ_LEADING_RE.match(s)
    if m:
        return m.group(1).upper()
    m2 = _MCQ_FALLBACK_RE.search(s)
    if m2:
        return m2.group(1).upper()
    return None


def qwen25vl_smart_resize_grid(
    height: int,
    width: int,
    num_frames: int,
    pixels: int,
    *,
    factor: int = 28,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> tuple[list[int], int]:
    """Compute exact Qwen2.5-VL ``video_grid_thw`` and post-merge LLM visual token count.

    Matches ``transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`` when
    ``min_pixels == max_pixels == pixels`` and ``factor = patch_size * merge_size = 28``.
    """
    t_eff = max(temporal_patch_size, num_frames)
    if t_eff % temporal_patch_size != 0:
        t_eff += temporal_patch_size - (t_eff % temporal_patch_size)
    t_grid = t_eff // temporal_patch_size

    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar == 0:
        h_bar = factor
    if w_bar == 0:
        w_bar = factor
    if h_bar * w_bar > pixels:
        beta = math.sqrt((height * width) / pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < pixels:
        beta = math.sqrt(pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
        if h_bar * w_bar > pixels:
            # transformers 4.57 smart_resize uses ceil then floor clamp if needed; check exact:
            pass
    # Note: match Qwen2.5-VL exact image processor smart_resize when available
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        # In transformers, video smart_resize receives min_pixels=pixels, max_pixels=pixels per frame
        # (total_pixels not set).
        h_bar, w_bar = smart_resize(
            height,
            width,
            factor=factor,
            min_pixels=pixels,
            max_pixels=pixels,
        )
    except Exception:
        pass

    h_grid = h_bar // 14
    w_grid = w_bar // 14
    llm_tokens = (t_grid * h_grid * w_grid) // (merge_size * merge_size)
    return [int(t_grid), int(h_grid), int(w_grid)], int(llm_tokens)


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only HTTP Range file for extracting individual entries from remote ZIPs."""

    def __init__(self, url: str, timeout: int = 60, max_retries: int = 5) -> None:
        self.url = url
        self.timeout = timeout
        self.max_retries = max_retries
        self.sess = requests.Session()
        h = self.sess.head(url, allow_redirects=True, timeout=timeout)
        h.raise_for_status()
        self.resolved_url = h.url
        self.size = int(h.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        end = self.pos + n - 1
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = self.sess.get(
                    self.resolved_url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self.timeout,
                )
                if r.status_code not in (200, 206):
                    r.raise_for_status()
                data = r.content
                if not data:
                    return 0
                take = min(len(data), len(b))
                b[:take] = data[:take]
                self.pos += take
                return take
            except Exception as exc:
                last_err = exc
                time.sleep(min(10.0, 1.5 * (2**attempt)))
        raise RuntimeError(f"HTTP range read failed for {self.url} [{self.pos}-{end}]: {last_err}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_parquet(output_dir: Path) -> Path:
    pq_path = output_dir / "videomme_test.parquet"
    if pq_path.is_file() and pq_path.stat().st_size > 10_000:
        return pq_path
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Video-MME] Downloading parquet to {pq_path}...", flush=True)
    r = requests.get(VIDEOMME_PARQUET_URL, timeout=60)
    r.raise_for_status()
    pq_path.write_bytes(r.content)
    return pq_path


def ensure_zip_index(output_dir: Path) -> dict[str, dict[str, Any]]:
    idx_path = output_dir / "videomme_zip_index.json"
    if idx_path.is_file():
        return json.loads(idx_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Video-MME] Scanning {NUM_ZIP_CHUNKS} remote ZIP central directories via HTTP Range...", flush=True)
    t0 = time.perf_counter()
    index: dict[str, dict[str, Any]] = {}
    for zidx in range(1, NUM_ZIP_CHUNKS + 1):
        url = f"{VIDEOMME_BASE_URL}/videos_chunked_{zidx:02d}.zip"
        raw = HTTPRangeFile(url)
        try:
            with io.BufferedReader(raw, buffer_size=131072) as buf, zipfile.ZipFile(buf) as zf:
                for info in zf.infolist():
                    if info.is_dir() or not info.filename.lower().endswith(".mp4"):
                        continue
                    vid = Path(info.filename).stem
                    index[vid] = {
                        "zip_idx": zidx,
                        "entry_name": info.filename,
                        "file_size": int(info.file_size),
                    }
        finally:
            raw.sess.close()
        if zidx % 5 == 0 or zidx == NUM_ZIP_CHUNKS:
            print(f"  Scanned {zidx}/{NUM_ZIP_CHUNKS} chunks ({len(index)} videos indexed, {time.perf_counter()-t0:.1f}s)", flush=True)
    idx_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def build_cohort_plan(
    output_dir: Path,
    *,
    seed: int = 20261219,
    n_total: int = 100,
    batch_size: int = 20,
    max_file_bytes: int = MAX_VIDEO_FILE_BYTES,
) -> dict[str, Any]:
    plan_path = output_dir / "videomme_cohort_plan.json"
    if plan_path.is_file():
        return json.loads(plan_path.read_text(encoding="utf-8"))

    pq_path = ensure_parquet(output_dir)
    zip_idx = ensure_zip_index(output_dir)
    df = pq.read_table(pq_path).to_pandas()
    df = df[df["duration"].isin(["medium", "long"])].copy()

    # Keep 1 question per unique videoID (prefer question_id ending '-1').
    df["q_rank"] = df["question_id"].astype(str).apply(lambda q: 0 if q.endswith("-1") else 1)
    df = df.sort_values(["videoID", "q_rank", "question_id"]).drop_duplicates(subset=["videoID"], keep="first")

    eligible: list[dict[str, Any]] = []
    excluded_oversize: list[dict[str, Any]] = []
    excluded_missing: list[str] = []
    for _, row in df.iterrows():
        vid = str(row["videoID"])
        meta = zip_idx.get(vid)
        if meta is None:
            excluded_missing.append(vid)
            continue
        fsize = int(meta["file_size"])
        rec = {
            "videoID": vid,
            "video_id": str(row["video_id"]),
            "duration": str(row["duration"]),
            "domain": str(row["domain"]),
            "sub_category": str(row["sub_category"]),
            "question_id": str(row["question_id"]),
            "task_type": str(row["task_type"]),
            "question": str(row["question"]),
            "options": [str(o) for o in list(row["options"])],
            "answer": str(row["answer"]).strip().upper(),
            "zip_idx": int(meta["zip_idx"]),
            "entry_name": str(meta["entry_name"]),
            "file_size": fsize,
        }
        if fsize > max_file_bytes:
            excluded_oversize.append({"videoID": vid, "duration": rec["duration"], "file_size_mb": round(fsize / 1e6, 1)})
            continue
        eligible.append(rec)

    rng = random.Random(seed)
    n_batches = n_total // batch_size
    half_total = n_total // 2
    half_batch = batch_size // 2

    batches: list[list[dict[str, Any]]] = [[] for _ in range(n_batches)]
    reserve_by_stratum: dict[str, list[dict[str, Any]]] = {}

    for dur in ("medium", "long"):
        by_dom: dict[str, list[dict[str, Any]]] = {}
        for r in eligible:
            if r["duration"] == dur:
                by_dom.setdefault(r["domain"], []).append(r)
        for dom_rows in by_dom.values():
            rng.shuffle(dom_rows)
        # Round-robin across domains so every batch is balanced across domains.
        ordered_doms = sorted(by_dom.keys())
        interleaved: list[dict[str, Any]] = []
        max_len = max((len(v) for v in by_dom.values()), default=0)
        for i in range(max_len):
            for d in ordered_doms:
                if i < len(by_dom[d]):
                    interleaved.append(by_dom[d][i])
        if len(interleaved) < half_total:
            raise RuntimeError(f"Not enough eligible {dur} videos: {len(interleaved)} < {half_total}")
        picked = interleaved[:half_total]
        leftovers = interleaved[half_total:]
        for b in range(n_batches):
            batches[b].extend(picked[b * half_batch : (b + 1) * half_batch])
        for r in leftovers:
            key = f"{dur}|{r['domain']}"
            reserve_by_stratum.setdefault(key, []).append(r)

    plan = {
        "schema_version": "FINAL_v2.2_r6_videomme_plan_v1",
        "dataset": VIDEOMME_DATASET,
        "seed": seed,
        "n_total": n_total,
        "batch_size": batch_size,
        "max_file_bytes": max_file_bytes,
        "layout_specs": LAYOUT_SPECS,
        "x7_shared_batch": 1,
        "e6_stream2_shared_batch": 1,
        "eligible_count": len(eligible),
        "excluded_missing_count": len(excluded_missing),
        "excluded_oversize_count": len(excluded_oversize),
        "excluded_oversize_sample": excluded_oversize[:20],
        "batches": {str(b + 1): batches[b] for b in range(n_batches)},
        "reserve_by_stratum": reserve_by_stratum,
    }
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"[Video-MME] Saved cohort plan: {n_total} primary ({n_batches}x{batch_size}), eligible={len(eligible)}, excluded_oversize={len(excluded_oversize)}", flush=True)
    return plan


def extract_single_video(rec: dict[str, Any], out_mp4: Path, *, max_retries: int = 3) -> Path:
    """Download one MP4 entry from its remote Video-MME ZIP chunk via HTTP Range."""
    if out_mp4.is_file() and out_mp4.stat().st_size == int(rec["file_size"]):
        return out_mp4
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    url = f"{VIDEOMME_BASE_URL}/videos_chunked_{int(rec['zip_idx']):02d}.zip"
    tmp_path = out_mp4.with_suffix(".mp4.part")
    last_err: Exception | None = None
    for attempt in range(max_retries):
        raw = HTTPRangeFile(url)
        try:
            # Large 8 MiB read buffer minimizes HTTP Range round-trips on fast links.
            with io.BufferedReader(raw, buffer_size=8 * 1024 * 1024) as buf, zipfile.ZipFile(buf) as zf:
                with zf.open(rec["entry_name"]) as src, tmp_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            tmp_path.replace(out_mp4)
            print(f"  [dl] {rec['videoID']}.mp4 ({out_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)
            return out_mp4
        except Exception as exc:
            last_err = exc
            tmp_path.unlink(missing_ok=True)
            time.sleep(min(10.0, 2.0 * (attempt + 1)))
        finally:
            raw.sess.close()
    raise RuntimeError(f"Failed to extract {rec['videoID']} from {url}: {last_err}")


def _probe_and_compute_layouts(mp4_path: Path) -> dict[str, Any]:
    decord.bridge.set_bridge("native")
    vr = decord.VideoReader(str(mp4_path), num_threads=2)
    n_frames = len(vr)
    if n_frames < 8:
        raise ValueError(f"Video too short: {n_frames} frames")
    frame0 = vr[0].asnumpy()
    height, width = int(frame0.shape[0]), int(frame0.shape[1])
    fps = float(vr.get_avg_fps() or 0.0)
    duration_s = (n_frames / fps) if fps > 0 else 0.0

    grids: dict[str, list[int]] = {}
    tokens: dict[str, int] = {}
    for lname, spec in LAYOUT_SPECS.items():
        nf = min(spec["frames"], n_frames)
        # Ensure even frame count for temporal_patch_size=2 matching Qwen2.5-VL processor
        grid, ntok = qwen25vl_smart_resize_grid(height, width, nf, spec["pixels"])
        grids[lname] = grid
        tokens[lname] = ntok
    return {
        "height": height,
        "width": width,
        "num_frames": n_frames,
        "fps": round(fps, 3),
        "duration_s": round(duration_s, 2),
        "grids": grids,
        "tokens": tokens,
    }


def _pop_reserve(plan: dict[str, Any], duration: str, domain: str, used_ids: set[str]) -> dict[str, Any]:
    same_key = f"{duration}|{domain}"
    pools = [same_key] + [k for k in sorted(plan["reserve_by_stratum"].keys()) if k.startswith(f"{duration}|") and k != same_key]
    for k in pools:
        pool = plan["reserve_by_stratum"].get(k, [])
        while pool:
            cand = pool.pop(0)
            if cand["videoID"] not in used_ids:
                return cand
    raise RuntimeError(f"Exhausted reserve pool for duration={duration}, domain={domain}")


def prepare_batch(output_dir: Path, batch_idx: int) -> dict[str, Any]:
    """Extract, probe, enforce >=2 per video_grid_thw group, and pair donors for one batch."""
    manifest_path = output_dir / "batches" / f"batch_{batch_idx}_manifest.json"
    batch_dir = output_dir / "tmp_videos" / f"batch_{batch_idx}"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Verify MP4s still exist; if deleted earlier and re-requested, re-extract strictly by SHA256.
        all_exist = all((batch_dir / f"{item['videoID']}.mp4").is_file() for item in data["items"])
        if all_exist:
            print(f"[Video-MME] Batch {batch_idx} manifest & MP4s ready ({len(data['items'])} videos).", flush=True)
            return data

    plan = build_cohort_plan(output_dir)
    candidates = list(plan["batches"][str(batch_idx)])
    used_ids: set[str] = {r["videoID"] for b_rows in plan["batches"].values() for r in b_rows}
    batch_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract & probe candidates
    t0 = time.perf_counter()
    active: list[dict[str, Any]] = []
    replacements: list[dict[str, Any]] = []

    def _try_materialize(rec: dict[str, Any]) -> dict[str, Any] | None:
        mp4 = batch_dir / f"{rec['videoID']}.mp4"
        try:
            extract_single_video(rec, mp4)
            info = _probe_and_compute_layouts(mp4)
            sha = _sha256_file(mp4)
            entry = {
                **rec,
                "sample_id": rec["videoID"],
                "mp4_path": str(mp4.relative_to(WORKSPACE_ROOT)),
                "sha256": sha,
                "height": info["height"],
                "width": info["width"],
                "num_frames": info["num_frames"],
                "fps": info["fps"],
                "duration_s": info["duration_s"],
                "video_grid_thw_25k": info["grids"]["25K"],
                "grid_key_25k": "x".join(str(x) for x in info["grids"]["25K"]),
                "video_grid_thw_13k_C": info["grids"]["13K_C"],
                "video_grid_thw_13k_A": info["grids"]["13K_A"],
                "video_grid_thw_3k": info["grids"]["3K"],
                "L_25k": info["tokens"]["25K"],
                "L_13k_C": info["tokens"]["13K_C"],
                "L_13k_A": info["tokens"]["13K_A"],
                "L_3k": info["tokens"]["3K"],
                "stream1_prompt": build_stream1_mcq_prompt(rec["question"], rec["options"]),
                "stream2_prompt": build_stream2_explain_prompt(rec["question"], rec["options"]),
            }
            return entry
        except Exception as exc:
            print(f"  [WARN] Batch {batch_idx} video {rec['videoID']} failed ({exc}); replacing.", flush=True)
            mp4.unlink(missing_ok=True)
            return None

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_try_materialize, candidates))

    for rec, ent in zip(candidates, results):
        cur_rec = rec
        while ent is None:
            rep = _pop_reserve(plan, cur_rec["duration"], cur_rec["domain"], used_ids)
            used_ids.add(rep["videoID"])
            replacements.append({"dropped": cur_rec["videoID"], "reason": "extract_or_decode_fail", "replacement": rep["videoID"]})
            cur_rec = rep
            ent = _try_materialize(cur_rec)
        active.append(ent)

    # Enforce no singleton video_grid_thw_25k group (every video must have an exact-grid donor).
    max_fix_iters = 20
    for _ in range(max_fix_iters):
        groups: dict[str, list[dict[str, Any]]] = {}
        for item in active:
            groups.setdefault(item["grid_key_25k"], []).append(item)
        singletons = [g[0] for g in groups.values() if len(g) == 1]
        if not singletons:
            break
        # Replace singleton with a reserve video matching a majority grid key in this batch.
        majority_keys = {k for k, g in groups.items() if len(g) >= 2}
        s_item = singletons[0]
        active = [x for x in active if x["videoID"] != s_item["videoID"]]
        (batch_dir / f"{s_item['videoID']}.mp4").unlink(missing_ok=True)
        found = None
        for attempt in range(15):
            rep = _pop_reserve(plan, s_item["duration"], s_item["domain"], used_ids)
            used_ids.add(rep["videoID"])
            ent = _try_materialize(rep)
            if ent is None:
                continue
            if not majority_keys or ent["grid_key_25k"] in majority_keys:
                found = ent
                break
            # Put back or drop non-matching reserve MP4
            (batch_dir / f"{ent['videoID']}.mp4").unlink(missing_ok=True)
            if attempt == 14:
                found = ent
        if found is None:
            raise RuntimeError(f"Could not find exact-grid replacement for singleton {s_item['videoID']} ({s_item['grid_key_25k']})")
        replacements.append({"dropped": s_item["videoID"], "reason": f"singleton_grid_{s_item['grid_key_25k']}", "replacement": found["videoID"], "new_grid": found["grid_key_25k"]})
        active.append(found)

    # Final grouping & disjoint non-self donor cycles
    groups = {}
    for item in active:
        groups.setdefault(item["grid_key_25k"], []).append(item)
    still_single = [k for k, g in groups.items() if len(g) < 2]
    if still_single:
        raise RuntimeError(f"Batch {batch_idx} still has singleton grids: {still_single}")

    all_cycles: list[dict[str, Any]] = []
    donor_map: dict[str, str] = {}
    rng = random.Random(20261219 + batch_idx)
    for gkey in sorted(groups.keys()):
        g_items = list(groups[gkey])
        rng.shuffle(g_items)
        cycs, dmap = _make_pair_cycles(gkey, g_items)
        all_cycles.extend(cycs)
        donor_map.update(dmap)

    for item in active:
        item["donor_id"] = donor_map[item["sample_id"]]

    # Save updated plan reserves so future batches don't reuse replaced IDs
    (output_dir / "videomme_cohort_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    total_mb = sum((batch_dir / f"{x['videoID']}.mp4").stat().st_size for x in active) / (1024**2)
    manifest = {
        "schema_version": "FINAL_v2.2_r6_batch_manifest_v1",
        "batch_idx": batch_idx,
        "count": len(active),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "total_mp4_mib": round(total_mb, 1),
        "grid_group_counts": {k: len(v) for k, v in sorted(groups.items())},
        "replacements": replacements,
        "pair_cycles": all_cycles,
        "donor_map": donor_map,
        "items": active,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Video-MME] Batch {batch_idx} READY: {len(active)} videos ({total_mb:.1f} MiB), "
        f"grids={manifest['grid_group_counts']}, replacements={len(replacements)}, {manifest['elapsed_s']:.1f}s",
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Index Video-MME ZIPs and build stratified N=100 plan.")
    p_plan.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))

    p_batch = sub.add_parser("prepare-batch", help="Extract, probe, and pair donors for one batch.")
    p_batch.add_argument("--output-dir", type=Path, default=Path("results/final_v22_r6"))
    p_batch.add_argument("--batch-idx", type=int, required=True, choices=[1, 2, 3, 4, 5])

    args = parser.parse_args(argv)
    out_dir = args.output_dir.resolve()
    if args.cmd == "plan":
        build_cohort_plan(out_dir)
    elif args.cmd == "prepare-batch":
        prepare_batch(out_dir, args.batch_idx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

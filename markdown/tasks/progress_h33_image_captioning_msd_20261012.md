# Progress Log: H3.3 MSD Image Captioning Report

## Session: 2026-10-12

### Phase 1: Evidence audit
- **Status:** complete
- Actions taken:
  - Read repository workflow notes and inspected the experiment runner, manifest, and result artifact.
  - Verified 50 unique samples and complete pairing at both retention levels.
  - Confirmed role statistics are empty/zero in the saved result rows.
  - Recomputed paired acceptance-length and runtime differences with 50,000 bootstrap resamples over paired images.
  - Inspected two image/reference/output triplets; manifest image paths are available and both references match the visible scenes, while model outputs describe different content.
  - Confirmed accepted-prefix values range from zero to five per round; no content-role positions are saved.
- Files created/modified:
  - `markdown/tasks/task_plan_h33_image_captioning_msd_20261012.md`
  - `markdown/tasks/findings_h33_image_captioning_msd_20261012.md`
  - `markdown/tasks/progress_h33_image_captioning_msd_20261012.md`

## Data Checks
| Check | Result |
|-------|--------|
| Manifest size / unique IDs | 50 / 50 |
| Result rows | 100 |
| Condition coverage | 50 at 100%; 50 at 0% |
| Missing or duplicate sample-condition pairs | 0 / 0 |
| S/V/O/F role-token totals | All zero; not interpretable as zero acceptance |
| Mean paired acceptance delta (0% minus 100%) | +0.1734 tokens/round; bootstrap 95% interval [+0.0852, +0.2623] |
| Mean paired runtime delta (0% minus 100%) | -0.0423s; bootstrap 95% interval [-0.0587, -0.0263] |
| Rounds with acceptance count >=4 | 17.2% at 100%; 21.2% at 0% |

## Errors
None.

### Phase 2: Report design and writing
- **Status:** complete
- Actions taken:
  - Drafted a Vietnamese report with explicit verdicts for local semantics, global acceptance, and coherence.
  - Included paired bootstrap results, accepted-round distribution, runtime caveat, artifact integrity, and two visual spot-checks.
- Files created/modified:
  - `results/6_10_26/bao_cao_h33_msd_image_captioning_svo_20261012.md`

### Phase 3: Verification
- **Status:** complete
- Actions taken:
  - Recomputed paired effect and bootstrap interval from raw JSONL and compared them with report values.
  - Verified all 50 image paths, full sample-condition coverage, zero role denominators, all required sections, and five local Markdown links.
  - No tests were run; this task produced and audited a report, not a code change.
- Verification result: report audit passed; no missing links.
- Delivered report path: `results/6_10_26/bao_cao_h33_msd_image_captioning_svo_20261012.md`.

### Phase 5: Two-case reject-position audit
- **Status:** complete for the saved-artifact audit; exact rejected-token identity remains unavailable
- Actions taken:
  - Identified the two paired outputs that differ: `coco_183939` and `coco_406732`.
  - Traced the zero role counts to a schema mismatch: runner expects `position_records`, runtime emits accepted-position lists and a fallback position.
  - Reconstructed round-to-answer token indices with the correct target-root offset. Identified one definite `k=0` rejection at each `coco_183939` condition and one at `coco_406732` 0%; `k=5` rounds are full-path bonuses, while `k=1..4` remains ambiguous without candidate path lengths.
  - Approximate whitespace mapping places the two `coco_183939` replacement tokens near `in` and the `coco_406732` 0% replacement near `pot`. The candidate proposal IDs/text are not in the artifact, so these labels describe target fallback surface text, not the rejected draft token.
  - Inspected both images. The `coco_183939` outputs describe a boat despite an image of a dog leaping in a park; the `coco_406732` outputs describe tea despite an image of a giraffe.
  - Confirmed rerun is unavailable in this environment: NVIDIA driver is inaccessible and the default base-model/tokenizer snapshot is not cached.
  - Added a round-level CSV and an appendix to the report with definite rejects, bonus rounds, ambiguous rounds, the off-by-one in the helper, and the rerun limitation.
- Artifacts: `results/6_10_26/reject_position_audit_two_samples_20261012.csv`; appendix in `results/6_10_26/bao_cao_h33_msd_image_captioning_svo_20261012.md`.

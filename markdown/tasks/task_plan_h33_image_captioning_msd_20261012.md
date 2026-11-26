# Task Plan: H3.3 MSD Image Captioning Report

## Goal
Write a detailed, evidence-based report assessing what the existing 50-image MSD SVO captioning run can and cannot establish about Hypothesis 3.3.

## Next Step
Deliver the verified main report and two-case reject-position audit to the user, noting the unresolved token-level mapping.

## Current Phase
Phase 4: Verification and delivery

## Phases

### Phase 1: Evidence audit
- [x] Identify source script, manifest, raw results, and workflow interpretation rules.
- [x] Recompute coverage, paired metrics, bootstrap uncertainty, and output checks.
- [x] Record measurement gaps that constrain H3.3 claims.
- **Status:** complete

### Phase 2: Report design
- [x] Structure report around H3.3, local semantics, global throughput, and limits.
- [x] Separate measured findings from untested mechanism claims.
- [x] Include provenance and output/image spot checks.
- **Status:** complete

### Phase 3: Write report
- [ ] Create a detailed Markdown report under `markdown/`.
- [x] Create a detailed Markdown report under `results/6_10_26/`.
- [x] Include reproducible data paths, formulas, and cautious interpretation.
- **Status:** complete

### Phase 4: Verification and delivery
- [x] Check report values against raw-result recomputation.
- [x] Check Markdown links and referenced files.
- [x] Summarize conclusion and report location to the user.
- **Status:** complete

### Phase 5: Two-case reject-position audit
- [x] Recover answer-token indices and accepted proposal ranges from saved traces.
- [x] Distinguish confirmed zero-accept rejects, full-depth bonuses, and ambiguous rounds.
- [x] Add the per-case findings, approximate surface alignment, and limitations to the report and CSV.
- [x] Check whether a targeted rerun is available; exact token-level rerun is unavailable because the NVIDIA driver and base model/tokenizer are absent locally.
- **Status:** complete for the saved-artifact audit; lexical identity of rejected draft proposals remains unobserved.

## Key Questions
1. Is the 0% vs 100% paired acceptance-length difference present, and how uncertain is it?
2. Do saved artifacts permit testing per-token S/V/O acceptance and sentence coherence?
3. Does this single-sentence caption setup test the stated between-sentence coherence mechanism?

## Decisions Made
| Decision | Rationale |
|----------|-----------|
| Treat the existing JSONL as a pilot comparison, not a completed semantic evaluation. | The artifact has 50 complete pairs and acceptance-length metrics, but S/V/O role counts are all zero and no caption-quality metric is saved. |
| Use paired sample-level uncertainty for retention differences. | Each image has both retention conditions, so pairing controls image-level variation. |
| Do not claim a causal coherence mechanism from aggregate acceptance length alone. | No coherence score or per-token semantic acceptance trace is present. |

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| None | — | — |

# Progress

- Completed the experiment design before implementation; the user then explicitly requested code.
- Added a draft-only free-running decoder with target-feature refresh and no verification/rejection, plus a prompt-tail primary path and a two-condition target-seed pilot control.
- Added Full/75/50/25/Cut hidden-row retention, protocol/checkpoint fingerprints, resumable JSONL journals, blinded text-only coherence judging, a token-length-matched analysis, human review export, paired video-level summaries, and coverage metrics.
- Added a separate verified speculative acceptance phase with exact target-greedy output-parity checks and tau metrics.
- Added an optional teacher-forced sensitivity assay that compares per-position draft proposals across retention levels on identical full-visual target-greedy prefixes.
- Added separate blind video-grounding/relevance review and analysis outputs for coherence, verified acceptance, proposal sensitivity, human calibration, and a combined report.
- No model inference, GPU study, or test suite has been run in this implementation pass.
- AST parsing and both CLI `--help` paths pass in `.venv`.
- Next: run the planned two-sample/128-token pilot and estimate cost before any main study.

## GPU execution readiness check — 2026-10-14

- Re-ran 60 focused tests and actual preflight: pass. Local target, draft checkpoint, videos and two GPUs are available. CUDA is visible outside the sandbox.
- Ran the actual all-phase launcher on one VDC video, 32 output tokens, five retention levels, 16-token matched prefixes and the default 160-token judge budget.
- Generate and sensitivity: 5/5 status=ok each. Acceptance: 5/5 target parity mismatches, first token difference at position 3. Both judge phases: 8/8 TypeError from unstructured string content in the processor chat template.
- Analyze correctly reports rollout_generation_complete=true and rollout_study_ready=false, with acceptance mismatches excluded.
- Full experiment smoke remains red. Fix judge content formatting and diagnose target-greedy parity before the planned pilot. Evidence: results/dflash_free_running_smoke_20261014_1x32/readiness.md.

## Blocker fixes and GPU verification — 2026-10-14

- Added a regression test for Qwen processor chat-template content. It failed first because the runner passed a plain string, then passed after converting to typed text content.
- Acceptance parity root cause: with BF16 + SDPA, block verification and one-token target decoding differed at a near-tie (token 11 vs 15789; equal scores in block verification, 0.125 gap in one-token decoding). Eager attention exceeded available GPU memory on the 4,363-token prompt. FP16 on the same sample produced exact target parity for the 8-token diagnostic.
- Set this runner's default dtype to FP16 and added a regression test for the default. The dtype remains in the protocol fingerprint; do not combine precisions in one study.
- Re-ran all phases on one video, five retention settings, 32 generated tokens and 16-token matched prefixes in `results/dflash_free_running_smoke_20261014_fp16_1x32/`.
- Smoke result: generate 5/5 `ok`; sensitivity 5/5 `ok`; acceptance 5/5 `ok` with 0 parity mismatches; full judge 4/4 `ok`; matched-prefix judge 4/4 `ok`; analyzer reports `rollout_study_ready=true`.
- Focused regression command passed: 62 tests. The smoke validates runtime only; proceed with the planned cohort and human calibration before drawing scientific conclusions.

# Findings: H3.3 MSD Image Captioning

## Requirements
- Produce a detailed report evaluating the supplied Hypothesis 3.3 against the existing MSD image-captioning SVO experiment.
- Preserve the distinction between accepted-token length, answer accuracy, local semantic accuracy, and coherence.
- State evidence gaps explicitly; do not overstate unsupported mechanisms.

## Research Findings
- Follow-up question from user: inspect rejected positions for the two output-different cases, `coco_183939` and `coco_406732`, across 100% and 0% draft visual retention.
- Instrumentation schema diagnosis: `acceptance_round_record()` returns `accepted_proposal_positions` and `fallback_position`; the runner loops over `position_records`, a field that does not exist. This explains the zero S/V/O denominators without meaning acceptance was zero.
- The retained round traces and decoded outputs may permit position reconstruction, but first the exact tokenizer and the number of proposals on the selected candidate path must be verified. A target bonus token after a fully accepted path is not a rejected draft proposal; the diagnostic must distinguish it from a rejection.
- For the two output-different cases, `acceptance_trace` permits exact 0-based answer-token position accounting if each round contributes one target root plus its accepted proposals. With `depth=4`, EAGLE can accept at most five proposals: `k=0` confirms a rejection; `k=5` is a full-path bonus; `k=1..4` is ambiguous without the selected leaf path length.
- Confirmed minimum rejects: `coco_183939` at R7 in both conditions (replacement positions 25 at 100%, 24 at 0%); `coco_406732` at R6 only at 0% (replacement position 17). Approximate whitespace alignment puts the first two near `in` and the last near `pot`; rejected proposal IDs/text are absent.
- `acceptance_round_record()` is off by one for vendored EAGLE semantics: the answer root at `s` is target-selected; accepted draft proposals occupy `s+1..s+k`, and the next target token is at `s+k+1`. The runner reads nonexistent `position_records` while runtime returns `accepted_proposal_positions` and `fallback_position`, and then does not serialize the trace.
- The 100% `coco_183939` caption adds `floating` and R3 accepts one more proposal than 0%; this is an exploratory association only, since tokenizer IDs are absent and the boat caption conflicts with the dog image.
- No exact rerun was possible locally: `nvidia-smi` cannot connect to a driver, and the default Qwen2-VL-7B base snapshot/tokenizer is absent. The MSD adapter checkpoint alone is cached.
- Runner: `scripts/run_image_captioning_msd_svo.py`.
- Manifest: `dataset/image_captioning_svo_50.jsonl`; 50 COCO-derived samples, each with a one-concise-sentence prompt, reference caption, and S/V/O fields.
- Raw output: `results/image_captioning_msd_svo/msd_image_captioning_svo_50.jsonl`.
- Existing artifact has 100 rows: 50 at 100% retention and 50 at 0%, one row for every sample-condition pair, no duplicate or missing pairs.
- All 50 samples have subject, verb, and object fields. Every prompt is `Describe this image in one concise sentence.`
- Paired acceptance-length result (0% minus 100%): mean `+0.1734` tokens/round; median `+0.1111`; 29 positive, 8 negative, and 13 tied sample pairs. A 50,000-resample paired percentile bootstrap (seed `20261012`) gives a 95% interval `[+0.0852, +0.2623]`.
- Condition means (SD): `accepted_prefix_tokens` 2.3593 (0.4961) at 100% vs 2.5326 (0.4546) at 0%. Adding the repository's one target bonus gives effective tokens/round 3.3593 vs 3.5326; the paired delta remains `+0.1734`.
- Paired end-to-end time (0% minus 100%): `-0.0423s` mean, bootstrap 95% interval `[-0.0587, -0.0263]`; this is a batch-one timing comparison and is not the hypothesis's coherence metric.
- Stored per-round accepted-prefix counts range from 0 to 5. Counts `>=4` occur in 74/430 rounds (17.2%) at 100% retention and 86/406 (21.2%) at 0%; count `5` occurs in 54/430 (12.6%) and 61/406 (15.0%). These are descriptive round frequencies, not content-word or coherence measurements; the hypothesis does not define its “long chain” threshold.
- Acceptance-length values agree with the arithmetic mean of each stored `acceptance_trace`; no missing or duplicate pairs were found.
- All rows have zero recorded role-token totals for S/V/O/F. The runner reads `acceptance_by_position` but does not serialize that field; role statistics therefore cannot be audited from the saved file.
- The runtime compares a full-context target against a draft context compacted at the selected retention. Thus acceptance length measures draft/target alignment, not caption accuracy.
- The runner saves no caption-quality score or coherence score. Prompt asks for one concise sentence, so cross-sentence coherence is not observed.
- 48 of 50 paired outputs are text-identical; this is output-consistency evidence, not caption correctness. One output is visibly cut off without terminal punctuation.
- Result rows do not store model/checkpoint IDs, model hashes, target-output hashes, or status/error fields.
- All 50 manifest image paths exist in the current environment. Two manually inspected image/reference/output triplets show semantic mismatch despite correct image-reference pairing: COCO 277912 visibly contains a skateboarder and matches its reference, while both model outputs describe an abstract painting; COCO 406732 visibly contains a giraffe and matches its reference, while the outputs describe a tea box (the 0% output is truncated).
- The runner evaluates retention in a fixed order (`100%` then `0%`) for every sample. This can confound batch-one runtime comparisons with warm-up/cache/order effects; no run seed or randomization metadata is stored.
- The S/V/O classifier uses substring membership (`token_text in phrase`) rather than tokenizer-aware word/span alignment. Its current zero-denominator output is already unusable; this implementation would also need correction and validation before interpreting role-specific rates in a future run.

## Technical Decisions
| Decision | Rationale |
|----------|-----------|
| Analyze paired deltas (0% minus 100%) as primary contrast. | Both conditions exist for each of the 50 samples. |
| Interpret `accepted_prefix_tokens` as proposal acceptance length, not accuracy. | Repository workflow notes explicitly distinguish acceptance/alignment from answer accuracy. |
| Treat the local S/V/O claim as untested with current saved records. | Position-level accepted target tokens and valid S/V/O role totals are absent. |
| Report the bootstrap interval as descriptive uncertainty, not confirmatory proof. | The comparison is a 50-sample pilot without a prespecified inferential protocol or independent replication. |
| Report only definite rejects from zero-accept rounds, and classify intermediate counts as ambiguous. | Candidate leaf/path lengths are not stored, so an accepted prefix shorter than five can be either a reject or a fully accepted short branch. |

## Issues Encountered
| Issue | Resolution |
|-------|------------|
| S/V/O role statistics are zero in every result row. | Document as an instrumentation/data-capture limitation; do not infer zero semantic acceptance. |

## Resources
- `WORKFLOW_NOTES.md`
- `scripts/run_image_captioning_msd_svo.py`
- `dataset/image_captioning_svo_50.jsonl`
- `results/image_captioning_msd_svo/msd_image_captioning_svo_50.jsonl`

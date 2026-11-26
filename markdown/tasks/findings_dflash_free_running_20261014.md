# Findings

- InstrumentedDFlashDecoder currently accepts only a matched proposal prefix and inserts target anchors. It cannot be used unchanged to measure a complete raw drafter output.
- Its target hook captures only selected layers and supports split target/draft devices; reuse these boundaries.
- For a draft-only initial token, use the last prompt token as an anchor and extract target features only for preceding prompt positions. Subsequent blocks reuse the last draft token as anchor.
- A feature refresh consumes the previous anchor plus all new draft tokens except the next anchor, preserving the trained context-before-anchor contract.
- Cut context must retain original multimodal rotary positions. Recompute draft context without draft KV caching consistently across all retention conditions.
- GPU 0 is an RTX 3090 (24 GB); GPU 1 is an RTX A4000 (16 GB). The local target and LLaVA depth3 checkpoint loaded successfully in the one-video smoke run.
- The worktree already contains numerous user changes; do not stage, reset, or overwrite them.
- The user first requested a plan-only pass, then explicitly authorized implementation. New code is isolated in `src/infer/dflash_free_running.py` and `src/analyze/Validate_Sparrow_hypothesises/`.
- CUDA is hidden in the sandbox. An authorized offline GPU smoke run completed all experiment phases outside it.
- DFlash proposal IDs are chosen by applying the shared target LM head to draft hidden states. Target forward logits do not select/reject proposals in the prompt-tail rollout; a separate pilot seed control intentionally uses one target-greedy token and excludes it from the coherence text.
- The teacher-forced sensitivity assay uses one full-visual target-greedy prefix across retention levels. Proposal changes are a sensitivity proxy, not proof of semantic visual necessity.
- The judge processor failure came from passing `content` as a string; Qwen2.5-VL expects a typed content list such as `[{"type":"text","text":...}]`.
- The BF16 + SDPA acceptance mismatch was caused by a near tie that depended on block versus one-token forward shape: at the first divergence, block verification scored token IDs 11 and 15789 equally, while one-token target decoding separated them by 0.125. The same video in FP16 matched target-greedy exactly for all five retention settings.
- The runner now defaults to FP16; precision is fingerprinted in the protocol and must remain fixed within a study. FP16 parity is verified for the smoke sample, not guaranteed for every cohort item; strict per-row parity checking still applies.
- One-video FP16 smoke output is in `results/dflash_free_running_smoke_20261014_fp16_1x32/`: 5/5 rollout, sensitivity and acceptance rows succeeded, 5/5 acceptance rows matched target greedy, and 8/8 judge rows parsed successfully.
- The focused regression suites pass 62 tests. The one-video smoke is only runtime evidence, not a scientific result.

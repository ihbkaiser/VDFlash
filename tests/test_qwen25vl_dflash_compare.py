import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import src.infer.qwen25vl_dflash_compare as dflash_compare
from src.infer.qwen25vl_dflash_compare import (
    InstrumentedDFlashDecoder,
    PreparedVideoPrompt,
    SpeculativeDecodeResult,
    _checkpoint_result,
    _compute_position_ids,
    _capture_target_hidden_states,
    _eos_token_ids,
    _extract_context_feature,
    _print_report,
    _target_greedy,
    build_parser,
    build_mvbench_prompt,
    build_visual_hidden_ablation,
    capture_dflash_attention,
    run_comparison,
    load_manifest_sample,
    resolve_video_path,
    score_caption,
    score_mvbench_prediction,
    summarize_dflash_attention,
    validate_report_success,
)
from src.infer.adaptive_visual_retention import AdaptiveVisualRetentionClassifier
from src.infer.verify_attention_selectors import (
    causal_mean_attention,
    reduce_attention_scores,
    select_top_context_indices,
)


class _CaptureLayer(nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.offset = float(offset)

    def forward(self, hidden_states):
        return (hidden_states + self.offset,)


class _CaptureTarget:
    def __init__(self, layer_count=4):
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(
                layers=nn.ModuleList([_CaptureLayer(index) for index in range(layer_count)])
            )
        )


def test_capture_target_hidden_states_keeps_only_requested_layers_and_removes_hooks():
    target = _CaptureTarget()
    hidden = torch.zeros(1, 2, 3)

    with _capture_target_hidden_states(
        target,
        [1, 3],
        device=torch.device("cpu"),
    ) as captured:
        for layer in target.model.language_model.layers:
            hidden = layer(hidden)[0]

        assert list(captured) == [1, 3]
        assert torch.equal(captured[1], torch.full_like(hidden, 1.0))
        assert torch.equal(captured[3], torch.full_like(hidden, 6.0))

    assert all(not layer._forward_hooks for layer in target.model.language_model.layers)


def test_modality_specific_target_capture_packs_distinct_layer_lists():
    layers = nn.ModuleList([_CaptureLayer(index) for index in range(4)])

    class MixedTarget:
        config = SimpleNamespace(image_token_id=7, video_token_id=8)

        def __init__(self):
            self.model = SimpleNamespace(
                language_model=SimpleNamespace(layers=layers)
            )

        def __call__(self, input_ids, **kwargs):
            del kwargs
            hidden = torch.zeros((input_ids.shape[0], input_ids.shape[1], 2))
            for layer in layers:
                hidden = layer(hidden)[0]
            return SimpleNamespace(
                logits=torch.zeros((input_ids.shape[0], input_ids.shape[1], 4)),
                past_key_values=None,
            )

    draft = SimpleNamespace(
        conditioning_type="modality_specific",
        target_layer_ids=[2, 3],
        text_target_layer_ids=[2, 3],
        visual_target_layer_ids=[0, 1],
    )
    decoder = InstrumentedDFlashDecoder(
        MixedTarget(), draft, device=torch.device("cpu")
    )
    input_ids = torch.tensor([[7, 2, 8]])

    _output, context = decoder._target_forward_with_context(
        {"input_ids": input_ids}
    )

    expected = torch.tensor(
        [[[0.0, 0.0, 1.0, 1.0], [3.0, 3.0, 6.0, 6.0], [0.0, 0.0, 1.0, 1.0]]]
    )
    assert torch.equal(context, expected)
    assert torch.equal(
        decoder._last_context_visual_mask,
        torch.tensor([[True, False, True]]),
    )


def test_instrumented_decode_forwards_modality_mask_to_draft():
    layers = nn.ModuleList([_CaptureLayer(index) for index in range(4)])

    class MixedDecodeTarget(_Target):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(image_token_id=7, video_token_id=8)
            self.model = SimpleNamespace(
                language_model=SimpleNamespace(layers=layers)
            )

        def __call__(self, input_ids, past_key_values=None, **kwargs):
            attention_mask = kwargs.get("attention_mask")
            self.calls.append(
                {
                    "has_video": "pixel_values_videos" in kwargs,
                    "attention_mask": attention_mask.detach().clone()
                    if torch.is_tensor(attention_mask)
                    else None,
                }
            )
            hidden = self.embed_tokens(input_ids)
            for layer in layers:
                hidden = layer(hidden)[0]
            cache = past_key_values or _Cache()
            return SimpleNamespace(
                logits=self.lm_head(self.embed_tokens(input_ids)),
                past_key_values=_Cache(cache.get_seq_length() + input_ids.shape[1]),
            )

    class MaskRecordingDraft(_Draft):
        conditioning_type = "modality_specific"
        target_layer_ids = [2, 3]
        visual_target_layer_ids = [0, 1]
        text_target_layer_ids = [2, 3]

        def __init__(self):
            self.visual_masks = []

        def __call__(self, target_hidden, noise_embedding, visual_token_mask, **kwargs):
            self.visual_masks.append(visual_token_mask.detach().cpu().clone())
            return super().__call__(target_hidden, noise_embedding, **kwargs)

    target = MixedDecodeTarget()
    draft = MaskRecordingDraft()
    decoder = InstrumentedDFlashDecoder(target, draft, device=torch.device("cpu"))
    input_ids = torch.tensor([[1, 7, 2]])

    decoder.decode(
        input_ids=input_ids,
        position_ids=torch.arange(input_ids.shape[1]).view(1, -1),
        target_kwargs={"attention_mask": torch.ones_like(input_ids)},
        max_new_tokens=4,
        stop_token_ids=[],
    )

    assert draft.visual_masks
    assert torch.equal(
        draft.visual_masks[0], torch.tensor([[False, True, False]])
    )
    assert all(not bool(mask.any()) for mask in draft.visual_masks[1:])


def test_extract_context_feature_moves_selected_layers_to_requested_device():
    hidden_states = (
        torch.zeros(1, 2, 3),
        torch.ones(1, 2, 3),
        torch.full((1, 2, 3), 2.0),
    )

    selected = _extract_context_feature(
        hidden_states,
        [0, 1],
        device=torch.device("cpu"),
    )

    assert selected.device == torch.device("cpu")
    assert selected.shape == (1, 2, 6)
    assert torch.equal(selected[..., :3], hidden_states[1])
    assert torch.equal(selected[..., 3:], hidden_states[2])


def test_causal_mean_attention_masks_future_keys_and_normalizes_prefix():
    query = torch.tensor([[[[1.0], [1.0]]]])
    key = torch.tensor([[[[0.0], [0.0], [0.0], [20.0]]]])

    attention = causal_mean_attention(
        query,
        key,
        past_length=1,
        query_count=2,
    )

    assert attention.shape == (1, 2, 3)
    assert torch.allclose(attention.sum(dim=-1), torch.ones(1, 2))
    assert torch.equal(attention[0, 0, 2:], torch.zeros(1))


def test_selector_reductions_and_top_context_indices():
    layer18 = torch.tensor(
        [[[0.05, 0.80, 0.03, 0.04, 0.03, 0.02, 0.02, 0.01],
          [0.10, 0.05, 0.05, 0.65, 0.05, 0.04, 0.03, 0.03],
          [0.02, 0.03, 0.85, 0.03, 0.02, 0.02, 0.01, 0.02]]]
    )
    layer35 = torch.tensor(
        [[[0.01, 0.01, 0.01, 0.02, 0.03, 0.04, 0.08, 0.80]]]
    )

    m0 = reduce_attention_scores("M0", layer18, layer35)
    m1 = reduce_attention_scores("M1", layer18, layer35)
    m2 = reduce_attention_scores("M2", layer18, layer35, pool_kernel=3)
    m3 = reduce_attention_scores("M3", layer18, layer35, pool_kernel=3)
    m5 = reduce_attention_scores("M5", layer18, layer35)

    assert int(m0.argmax(dim=-1).item()) == 2
    assert int(m1.argmax(dim=-1).item()) == 2
    assert int(m5.argmax(dim=-1).item()) == 7
    assert not torch.equal(m2, m3)
    selected = select_top_context_indices(m1[0], budget=2)
    assert selected.tolist() == [1, 2]
    assert select_top_context_indices(m1[0], budget=20).tolist() == list(range(8))


def test_visual_hidden_ablation_masks_only_selected_layers_and_visual_positions():
    target = SimpleNamespace(
        config=SimpleNamespace(
            video_token_id=99,
            image_token_id=None,
            video_token_index=None,
            image_token_index=None,
        )
    )
    input_ids = torch.tensor([[10, 99, 20, 99, 30]])
    hidden = torch.arange(30, dtype=torch.float32).reshape(1, 5, 6)

    transform, metadata = build_visual_hidden_ablation(
        input_ids,
        target,
        selected_layer_ids=[1, 9, 17],
        removed_layer_ids=[1, 17],
    )
    transformed = transform(hidden)

    assert metadata["visual_position_count"] == 2
    assert metadata["removed_layer_ids"] == [1, 17]
    assert torch.equal(transformed[:, [0, 2, 4]], hidden[:, [0, 2, 4]])
    assert torch.equal(transformed[:, [1, 3], 2:4], hidden[:, [1, 3], 2:4])
    assert torch.equal(transformed[:, [1, 3], 0:2], torch.zeros(1, 2, 2))
    assert torch.equal(transformed[:, [1, 3], 4:6], torch.zeros(1, 2, 2))


def test_visual_hidden_ablation_cut_removes_visual_positions_from_context():
    target = SimpleNamespace(
        config=SimpleNamespace(
            video_token_id=99,
            image_token_id=None,
            video_token_index=None,
            image_token_index=None,
        )
    )
    input_ids = torch.tensor([[10, 99, 20, 99, 30]])
    hidden = torch.arange(30, dtype=torch.float32).reshape(1, 5, 6)

    transform, metadata = build_visual_hidden_ablation(
        input_ids,
        target,
        selected_layer_ids=[1, 9, 17],
        removed_layer_ids=[1, 9, 17],
        mode="cut",
    )
    transformed = transform(hidden)

    assert transformed.shape == (1, 3, 6)
    assert torch.equal(transformed, hidden[:, [0, 2, 4]])
    assert metadata["mode"] == "cut"
    assert metadata["visual_position_count"] == 2
    assert metadata["result_sequence_length"] == 3


def test_visual_hidden_ablation_cut_requires_all_selected_layers():
    target = SimpleNamespace(config=SimpleNamespace(video_token_id=99))

    with pytest.raises(ValueError, match="all selected layer IDs"):
        build_visual_hidden_ablation(
            torch.tensor([[10, 99, 20]]),
            target,
            selected_layer_ids=[1, 9, 17],
            removed_layer_ids=[9],
            mode="cut",
        )


def test_parser_accepts_visual_ablation_layer_ids():
    args = build_parser().parse_args(
        ["--visual-ablation-layers", "1", "17"]
    )

    assert args.visual_ablation_layers == [1, 17]


def test_parser_accepts_visual_ablation_mode():
    args = build_parser().parse_args(
        ["--visual-ablation-layers", "1", "9", "17", "--visual-ablation-mode", "cut"]
    )

    assert args.visual_ablation_mode == "cut"


def test_parser_defaults_to_memory_bounded_video_reader():
    args = build_parser().parse_args([])

    assert args.video_reader == "decord"


def test_build_mvbench_prompt_includes_ordered_option_letters():
    record = {
        "question": "What color is the object?",
        "candidates": ["red", "blue", "green"],
    }

    assert build_mvbench_prompt(record) == (
        "Question:What color is the object?\n"
        "Option:\n"
        "(A) red\n"
        "(B) blue\n"
        "(C) green\n"
        "Only give the best option.\n"
    )


def test_score_mvbench_prediction_requires_the_correct_option_letter():
    record = {
        "candidates": ["red", "blue", "green"],
        "answer": "blue",
    }

    assert score_mvbench_prediction(record, "(B)") == {
        "correct": True,
        "target_option": "B",
        "predicted_option": "B",
    }
    assert score_mvbench_prediction(record, "green") == {
        "correct": False,
        "target_option": "B",
        "predicted_option": None,
    }


def _text_metrics():
    return {
        "exact_match": 1.0,
        "bleu1": 1.0,
        "bleu2": 1.0,
        "bleu3": 1.0,
        "bleu4": 1.0,
        "bleu": 1.0,
        "rouge_l": 1.0,
        "coverage": 1.0,
        "unigram_precision": 1.0,
        "unigram_recall": 1.0,
        "unigram_f1": 1.0,
    }


def _timing():
    return {
        "prefill_s": 0.1,
        "draft_s": 0.1,
        "verify_s": 0.1,
        "decode_s": 0.3,
        "end_to_end_s": 1.2,
        "tokens_per_second": 4.0,
        "checkpoint_load_s": 0.2,
        "target_prefill_s": 0.2,
        "target_decode_s": 0.8,
        "target_greedy_s": 1.0,
        "speedup_vs_target": 0.83,
    }


def _acceptance():
    return {
        "tau": 2.0,
        "tau_proposal": 1.0,
        "tau_effective": 2.0,
    }


def _speedup():
    return {"esr": 1.2, "dsr": 1.3}


def test_load_manifest_sample_and_resolve_vdc_video():
    manifest = Path("dataset/VideoDetailCaption/test.jsonl")

    sample = load_manifest_sample(manifest, 0)
    video = resolve_video_path(sample, Path("dataset/VideoDetailCaption"))

    assert sample["video_name"] == "v_AwgGYaV1lT0"
    assert video.name == "v_AwgGYaV1lT0.mp4"
    assert video.is_file()


def test_load_manifest_sample_rejects_out_of_range_index(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"id": "only"}) + "\n", encoding="utf-8")

    with pytest.raises(IndexError, match="sample-index 1"):
        load_manifest_sample(manifest, 1)


def test_score_caption_reports_perfect_and_partial_overlap():
    perfect = score_caption("A man chops wood.", "A man chops wood.")
    partial = score_caption("A woman runs outside.", "A man chops wood.")

    assert perfect["exact_match"] == 1.0
    assert perfect["rouge_l"] == 1.0
    assert perfect["unigram_f1"] == 1.0
    assert 0.0 <= partial["bleu"] <= 1.0
    assert 0.0 <= partial["rouge_l"] <= 1.0
    assert 0.0 <= partial["coverage"] <= 1.0


def test_validate_report_success_requires_both_lossless_results():
    report = {
        "target_baseline": {"prediction": "target answer"},
        "checkpoints": [
            {
                "status": "ok",
                "prediction": "target answer",
                "outputs_match": True,
                "text_metrics": _text_metrics(),
                "timing": _timing(),
                "acceptance": _acceptance(),
                "speedup": _speedup(),
            },
            {
                "status": "ok",
                "prediction": "target answer",
                "outputs_match": True,
                "text_metrics": _text_metrics(),
                "timing": {**_timing(), "end_to_end_s": 1.1, "tokens_per_second": 4.2},
                "acceptance": _acceptance(),
                "speedup": _speedup(),
            },
        ],
    }

    assert validate_report_success(report) is True

    report["checkpoints"][1]["outputs_match"] = False
    assert validate_report_success(report) is False


def test_validate_report_rejects_missing_prediction():
    report = {
        "target_baseline": {"prediction": "target answer"},
        "checkpoints": [
            {
                "status": "ok",
                "prediction": "",
                "outputs_match": True,
                "text_metrics": _text_metrics(),
                "timing": _timing(),
                "acceptance": _acceptance(),
                "speedup": _speedup(),
            },
            {
                "status": "ok",
                "prediction": "target answer",
                "outputs_match": True,
                "text_metrics": _text_metrics(),
                "timing": {**_timing(), "end_to_end_s": 1.1, "tokens_per_second": 4.2},
                "acceptance": _acceptance(),
                "speedup": _speedup(),
            },
        ],
    }

    assert validate_report_success(report) is False


def test_validate_report_rejects_invalid_metric_or_timing():
    report = {
        "target_baseline": {"prediction": "target answer"},
        "checkpoints": [
            {
                "status": "ok",
                "prediction": "target answer",
                "outputs_match": True,
                "text_metrics": {**_text_metrics(), "bleu": 1.5},
                "timing": _timing(),
                "acceptance": _acceptance(),
                "speedup": _speedup(),
            },
            {
                "status": "ok",
                "prediction": "target answer",
                "outputs_match": True,
                "text_metrics": _text_metrics(),
                "timing": {**_timing(), "verify_s": -0.1},
                "acceptance": _acceptance(),
                "speedup": _speedup(),
            },
        ],
    }

    assert validate_report_success(report) is False


def test_speculative_result_reports_tau_on_full_non_terminal_rounds():
    result = SpeculativeDecodeResult(
        output_ids=torch.zeros(1, 20, dtype=torch.long),
        num_input_tokens=10,
        acceptance_rounds=[
            {
                "matched_proposals": 5,
                "effective_emitted_tokens": 6,
                "is_partial_block": False,
                "is_terminal": False,
            },
            {
                "matched_proposals": 7,
                "effective_emitted_tokens": 8,
                "is_partial_block": False,
                "is_terminal": False,
            },
            {
                "matched_proposals": 3,
                "effective_emitted_tokens": 4,
                "is_partial_block": False,
                "is_terminal": True,
            },
            {
                "matched_proposals": 2,
                "effective_emitted_tokens": 3,
                "is_partial_block": True,
                "is_terminal": True,
            },
        ],
    )

    metrics = result.as_dict()

    assert metrics["tau_proposal"] == pytest.approx(6.0)
    assert metrics["tau_effective"] == pytest.approx(7.0)
    assert metrics["tau"] == pytest.approx(7.0)


def test_checkpoint_speedups_separate_esr_and_dsr_without_load_or_data_time():
    target_ids = torch.tensor([[1, 2, 3, 4, 5]])
    speculative = SpeculativeDecodeResult(
        output_ids=target_ids.clone(),
        num_input_tokens=3,
        acceptance_rounds=[],
        prefill_s=1.0,
        draft_s=1.0,
        verify_s=3.0,
        decode_s=4.0,
        end_to_end_s=5.0,
    )

    result = _checkpoint_result(
        label="checkpoint",
        checkpoint="checkpoint",
        reference="4 5",
        target_ids=target_ids,
        speculative=speculative,
        processor=_Processor(),
        target_timing={
            "prefill_s": 2.0,
            "decode_s": 8.0,
            "end_to_end_s": 10.0,
        },
        load_s=99.0,
    )

    assert result["speedup"]["esr"] == pytest.approx(2.0)
    assert result["speedup"]["dsr"] == pytest.approx(2.0)
    assert result["timing"]["checkpoint_load_s"] == pytest.approx(99.0)


def test_compute_position_ids_uses_qwen_three_axis_rope_api():
    class RopeModel:
        def get_rope_index(self, **kwargs):
            length = kwargs["input_ids"].shape[1]
            positions = torch.arange(length).view(1, 1, -1).expand(3, 1, -1)
            return positions, torch.zeros(1, 1, dtype=torch.long)

    target = SimpleNamespace(model=RopeModel())
    inputs = {
        "input_ids": torch.tensor([[10, 11, 12]]),
        "video_grid_thw": torch.tensor([[1, 2, 2]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
    }

    positions = _compute_position_ids(target, inputs)

    assert positions.shape == (3, 1, 3)
    assert positions[0, 0].tolist() == [0, 1, 2]


def test_eos_token_ids_accepts_scalar_and_list_values():
    processor = SimpleNamespace(
        tokenizer=SimpleNamespace(eos_token_id=[63, 64], im_end_id=65)
    )
    target = SimpleNamespace(
        generation_config=SimpleNamespace(eos_token_id=[64, 66])
    )

    assert _eos_token_ids(processor, target) == [63, 64, 65, 66]


def test_target_greedy_uses_cached_one_token_forwards_and_reports_split_timing():
    class CachedTarget(_Target):
        def __init__(self):
            super().__init__()
            self.forward_lengths = []
            self.cache_positions = []
            self.position_shapes = []

        def __call__(self, input_ids, cache_position=None, position_ids=None, **kwargs):
            self.forward_lengths.append(int(input_ids.shape[1]))
            self.cache_positions.append(
                None if cache_position is None else cache_position.detach().cpu().tolist()
            )
            self.position_shapes.append(
                None if position_ids is None else tuple(position_ids.shape)
            )
            return super().__call__(
                input_ids,
                cache_position=cache_position,
                position_ids=position_ids,
                **kwargs,
            )

        def generate(self, **kwargs):
            del kwargs
            raise AssertionError("target.generate must not be used for the baseline")

    target = CachedTarget()
    prompt = PreparedVideoPrompt(
        record={"video_name": "sample"},
        video_path=Path("sample.mp4"),
        inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
        },
        position_ids=torch.arange(3).view(1, 1, 3).expand(3, 1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        frame_counts=(8,),
        video_grid_thw=((1, 2, 2),),
    )

    output, timing = _target_greedy(
        target,
        prompt,
        max_new_tokens=3,
        stop_token_ids=[],
        device=torch.device("cpu"),
    )

    assert output[0].tolist() == [1, 2, 3, 4, 5, 6]
    assert target.forward_lengths == [3, 1, 1]
    assert target.cache_positions == [[0, 1, 2], [3], [4]]
    assert target.position_shapes == [(3, 1, 3), (3, 1, 1), (3, 1, 1)]
    assert timing["num_output_tokens"] == 3
    assert timing["prefill_s"] >= 0.0
    assert timing["decode_s"] >= 0.0
    assert timing["end_to_end_s"] >= timing["prefill_s"]


class _Cache:
    def __init__(self, length=0):
        self.length = length

    def get_seq_length(self):
        return self.length

    def crop(self, length):
        self.length = max(0, self.length + int(length)) if int(length) < 0 else int(length)


class _Embedding(nn.Module):
    def __init__(self, hidden_size=8):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(64, hidden_size))
        self.hidden_size = hidden_size

    def forward(self, input_ids):
        values = input_ids.to(dtype=torch.float32).unsqueeze(-1)
        return values.expand(*input_ids.shape, self.hidden_size)


class _Head(nn.Module):
    def __init__(self, vocab_size=64):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(vocab_size, 8))
        self.vocab_size = vocab_size

    def forward(self, hidden_states):
        next_ids = (hidden_states[..., 0].long() + 1) % self.vocab_size
        logits = torch.full(
            (*hidden_states.shape[:-1], self.vocab_size), -100.0,
            device=hidden_states.device,
        )
        return logits.scatter(-1, next_ids.unsqueeze(-1), 100.0)


class _Target:
    def __init__(self):
        self.anchor = nn.Parameter(torch.zeros(()))
        self.embed_tokens = _Embedding()
        self.lm_head = _Head()
        self.calls = []

    def parameters(self):
        return iter((self.anchor,))

    def get_input_embeddings(self):
        return self.embed_tokens

    def generate(self, input_ids, max_new_tokens, **kwargs):
        del kwargs
        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            generated = torch.cat(
                [generated, (generated[:, -1:] + 1) % self.lm_head.vocab_size], dim=1
            )
        return generated

    def __call__(self, input_ids, past_key_values=None, output_hidden_states=False, **kwargs):
        attention_mask = kwargs.get("attention_mask")
        self.calls.append(
            {
                "has_video": "pixel_values_videos" in kwargs,
                "attention_mask": attention_mask.detach().clone()
                if torch.is_tensor(attention_mask)
                else None,
            }
        )
        cache = past_key_values or _Cache()
        hidden = self.embed_tokens(input_ids)
        output_cache = _Cache(cache.get_seq_length() + input_ids.shape[1])
        return SimpleNamespace(
            logits=self.lm_head(hidden),
            hidden_states=(hidden, hidden) if output_hidden_states else None,
            past_key_values=output_cache,
        )


class _Draft:
    block_size = 4
    mask_token_id = 0
    target_layer_ids = [0]

    def __call__(self, target_hidden, noise_embedding, **kwargs):
        del kwargs
        base = target_hidden[:, -1:, :1] + 1
        offsets = torch.arange(
            noise_embedding.shape[1], device=noise_embedding.device,
            dtype=noise_embedding.dtype,
        ).view(1, -1, 1)
        hidden = noise_embedding.clone()
        hidden[..., :1] = base + offsets - 1
        return hidden

    def _sample_draft_tokens(self, target, draft_hidden, block_output_ids):
        del block_output_ids
        return target.lm_head(draft_hidden[:, -self.block_size + 1 :, :]).argmax(-1)


class _Tokenizer:
    eos_token_id = 63
    im_end_id = None

    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return " ".join(str(token_id) for token_id in token_ids)


class _Processor:
    tokenizer = _Tokenizer()


def test_instrumented_decoder_accepts_stub_block_and_forwards_video_once():
    target = _Target()
    draft = _Draft()
    decoder = InstrumentedDFlashDecoder(
        target,
        draft,
        device=torch.device("cpu"),
        token_decoder=lambda token_ids: "|".join(str(token_id) for token_id in token_ids),
    )
    input_ids = torch.tensor([[1, 2, 3]])
    positions = torch.arange(input_ids.shape[1]).view(1, -1)

    result = decoder.decode(
        input_ids=input_ids,
        position_ids=positions,
        target_kwargs={
            "pixel_values_videos": torch.ones(1),
            "video_grid_thw": torch.ones(1, 3),
            "attention_mask": torch.ones_like(input_ids),
        },
        max_new_tokens=5,
        stop_token_ids=[],
    )

    assert result.output_ids[0, input_ids.shape[1] :].tolist() == [4, 5, 6, 7, 8]
    assert result.acceptance_rounds
    assert result.acceptance_rounds[0]["matched_proposals"] == 3
    assert result.acceptance_rounds[0]["proposal_positions"] == [1, 2, 3]
    assert result.acceptance_rounds[0]["accepted_proposal_positions"] == [1, 2, 3]
    assert result.acceptance_rounds[0]["block_text"]
    assert result.acceptance_rounds[0]["draft_proposal_text"]
    assert result.acceptance_rounds[0]["block_token_ids"]
    assert result.acceptance_rounds[0]["draft_proposal_token_ids"]
    assert result.target_forward_calls >= 2
    assert target.calls[0]["has_video"] is True
    assert all(call["has_video"] is False for call in target.calls[1:])
    assert target.calls[1]["attention_mask"].shape == (1, input_ids.shape[1] + draft.block_size)
    assert target.calls[2]["attention_mask"].shape == (
        1,
        input_ids.shape[1] + result.acceptance_rounds[0]["effective_emitted_tokens"] + draft.block_size,
    )
    assert torch.all(target.calls[1]["attention_mask"] == 1)


def test_adaptive_router_filters_only_dflash_context_and_reports_each_decision():
    class RoutedDraft(_Draft):
        def __init__(self):
            self.layers = [SimpleNamespace(self_attn=SimpleNamespace())]
            self.seen_context_indices = []

        def __call__(self, target_hidden, noise_embedding, **kwargs):
            self.seen_context_indices.append(
                self.layers[0].self_attn.context_keep_indices.detach().cpu().tolist()
            )
            return super().__call__(target_hidden, noise_embedding, **kwargs)

    target = _Target()
    target.config = SimpleNamespace(video_token_id=2)
    draft = RoutedDraft()
    router = AdaptiveVisualRetentionClassifier(target_feature_size=8, hidden_size=4)
    with torch.no_grad():
        for parameter in router.parameters():
            parameter.zero_()
        router.classifier[-1].bias[0] = 10.0

    decoder = InstrumentedDFlashDecoder(target, draft, device=torch.device("cpu"))
    result = decoder.decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        max_new_tokens=5,
        stop_token_ids=[],
        adaptive_visual_router=router,
        adaptive_visual_positions=[1],
    )

    assert result.acceptance_rounds
    selection = result.acceptance_rounds[0]["context_selection"]
    assert selection["method"] == "adaptive_visual_retention"
    assert selection["retention_class"] == 0
    assert selection["retention_fraction"] == 0.0
    assert selection["visual_tokens_retained"] == 0
    assert draft.seen_context_indices[0] == [0, 2]
    assert target.calls[0]["has_video"] is True
    assert all(call["has_video"] is False for call in target.calls[1:])


def test_static_retention_can_verify_sequentially_for_cost_profiling(monkeypatch):
    class ShapeSensitiveTarget(_Target):
        def __call__(self, input_ids, **kwargs):
            output = super().__call__(input_ids, **kwargs)
            if "pixel_values_videos" not in kwargs and input_ids.shape[1] > 1:
                output.logits = torch.roll(output.logits, shifts=1, dims=-1)
            return output

    monkeypatch.setattr(dflash_compare, "_new_cache", lambda: _Cache())
    decoder = InstrumentedDFlashDecoder(ShapeSensitiveTarget(), _Draft(), device=torch.device("cpu"))
    result = decoder.decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        max_new_tokens=5,
        stop_token_ids=[],
        static_visual_retention=0.0,
        adaptive_visual_positions=[1],
        sequential_target_verify=True,
    )
    assert result.output_ids[0, 3:].tolist() == [4, 5, 6, 7, 8]
    assert result.target_forward_calls == 1 + len(result.acceptance_rounds) * _Draft.block_size


def test_static_retention_profile_parser_accepts_sequential_verification():
    from src.infer.qwen25vl_verify_attention_context import build_parser

    args = build_parser().parse_args(["--static-retention-sweep", "--sequential-target-verify"])
    assert args.sequential_target_verify is True


def test_sequential_verification_stops_after_first_rejected_proposal(monkeypatch):
    class RejectingDraft(_Draft):
        def _sample_draft_tokens(self, target, draft_hidden, block_output_ids):
            return torch.zeros((1, self.block_size - 1), dtype=torch.long)

    monkeypatch.setattr(dflash_compare, "_new_cache", lambda: _Cache())
    result = InstrumentedDFlashDecoder(
        _Target(), RejectingDraft(), device=torch.device("cpu")
    ).decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        max_new_tokens=5,
        stop_token_ids=[],
        static_visual_retention=0.0,
        adaptive_visual_positions=[1],
        sequential_target_verify=True,
    )
    assert result.output_ids[0, 3:].tolist() == [4, 5, 6, 7, 8]
    assert result.target_forward_calls == 1 + len(result.acceptance_rounds)


def test_retention_replay_emits_all_five_prefixes_without_changing_target_trajectory(monkeypatch):
    class ShapeSensitiveTarget(_Target):
        def __call__(self, input_ids, **kwargs):
            output = super().__call__(input_ids, **kwargs)
            if "pixel_values_videos" not in kwargs and input_ids.shape[1] > 1:
                output.logits = torch.roll(output.logits, shifts=1, dims=-1)
            return output

    class ReplayDraft(_Draft):
        def __call__(self, target_hidden, noise_embedding, **kwargs):
            past = kwargs.get("past_key_values")
            if kwargs.get("use_cache") and past is not None:
                past.crop(
                    past.get_seq_length()
                    + target_hidden.shape[1]
                    + noise_embedding.shape[1]
                )
            return super().__call__(target_hidden, noise_embedding, **kwargs)

        def _compute_draft_logits(self, target, draft_hidden, block_output_ids):
            del block_output_ids
            return target.lm_head(draft_hidden[:, -self.block_size + 1 :, :])

    target = ShapeSensitiveTarget()
    target.config = SimpleNamespace(video_token_id=2)
    records = []
    paired_count = 0

    def collect_pair(full_logits, cut_logits, target_ids, _metadata):
        nonlocal paired_count
        paired_count += len(target_ids)
        assert full_logits.shape == cut_logits.shape

    def collect_retention(features, side_features, metadata):
        records.append((features, side_features, metadata))

    target_ids = [4, 5, 6, 7, 8]
    monkeypatch.setattr(dflash_compare, "_new_cache", lambda: _Cache())
    result = InstrumentedDFlashDecoder(
        target,
        ReplayDraft(),
        device=torch.device("cpu"),
    ).decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        max_new_tokens=5,
        stop_token_ids=[],
        distribution_cut_keep_mask=torch.tensor([True, False, True]),
        distribution_target_ids=target_ids,
        distribution_sink=collect_pair,
        retention_replay_sink=collect_retention,
        retention_replay_metadata={"sample_id": "sample", "video_id": "video"},
        adaptive_visual_positions=[1],
    )

    assert result.output_ids[0, 3:].tolist() == target_ids
    assert paired_count > 0
    assert records
    for features, side, metadata in records:
        assert features.shape == (8,)
        assert side.shape == (5,)
        assert metadata["sample_id"] == "sample"
        assert metadata["proposal_count"] > 0
        assert set(metadata["accepted_prefix_by_retention"]) == {
            "0.0",
            "0.1",
            "0.25",
            "0.5",
            "1.0",
        }


def test_static_retention_records_per_round_cost_components():
    class RoutedDraft(_Draft):
        def __init__(self):
            self.layers = [SimpleNamespace(self_attn=SimpleNamespace())]
            self.seen_context_indices = []

        def __call__(self, target_hidden, noise_embedding, **kwargs):
            selected = self.layers[0].self_attn.context_keep_indices
            self.seen_context_indices.append(selected.detach().cpu().tolist())
            return super().__call__(target_hidden, noise_embedding, **kwargs)

    draft = RoutedDraft()
    result = InstrumentedDFlashDecoder(
        _Target(), draft, device=torch.device("cpu")
    ).decode(
        input_ids=torch.tensor([[1, 2, 3, 4]]),
        position_ids=torch.arange(4).view(1, 4),
        target_kwargs=None,
        max_new_tokens=3,
        stop_token_ids=[],
        adaptive_visual_positions=[1, 2],
        static_visual_retention=0.5,
    )

    selection = result.acceptance_rounds[0]["context_selection"]
    assert selection["method"] == "static_visual_retention"
    assert selection["retention_fraction"] == 0.5
    assert selection["visual_tokens_retained"] == 1
    assert len(draft.seen_context_indices[0]) == 3
    assert result.acceptance_rounds[0]["draft_s"] >= 0
    assert result.acceptance_rounds[0]["selection_s"] >= 0


def test_qwen25vl_speculative_decode_matches_greedy_on_cpu_with_bf16_eager(request):
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
        Qwen2_5_VLConfig,
        Qwen2_5_VLTextConfig,
        Qwen2_5_VLVisionConfig,
    )
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        Qwen2_5_VLForConditionalGeneration,
    )

    previous_num_threads = torch.get_num_threads()
    previous_rng_state = torch.random.get_rng_state()
    request.addfinalizer(lambda: torch.set_num_threads(previous_num_threads))
    request.addfinalizer(lambda: torch.random.set_rng_state(previous_rng_state))
    torch.set_num_threads(1)
    torch.manual_seed(31)

    class FixedDraft:
        target_layer_ids = [0]
        block_size = 4
        mask_token_id = 127
        layers = []

        def __call__(self, target_hidden, noise_embedding, **kwargs):
            del target_hidden, kwargs
            return torch.zeros_like(noise_embedding)

        def _sample_draft_tokens(self, target, draft_hidden, block_output_ids):
            del target, block_output_ids
            return torch.tensor([[17, 18, 19]], device=draft_hidden.device).expand(
                draft_hidden.shape[0], -1
            )

    for attention in ("eager",):
        text_config = Qwen2_5_VLTextConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=1024,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
        )
        vision_config = Qwen2_5_VLVisionConfig(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=1,
            out_hidden_size=32,
            fullatt_block_indexes=[],
        )
        config = Qwen2_5_VLConfig(
            text_config=text_config.to_dict(),
            vision_config=vision_config.to_dict(),
            image_token_id=125,
            video_token_id=126,
            vision_start_token_id=123,
            vision_end_token_id=124,
            attn_implementation=attention,
        )
        target = Qwen2_5_VLForConditionalGeneration(config).to(dtype=torch.bfloat16).eval()

        prompt_length = 420
        input_ids = torch.randint(1, 120, (1, prompt_length))
        input_ids[:, 8:408] = 126
        attention_mask = torch.ones_like(input_ids)
        position_ids = torch.arange(prompt_length).view(1, 1, -1).expand(3, 1, -1).clone()
        for index in range(400):
            row, column = divmod(index, 20)
            position_ids[0, 0, 8 + index] = 8
            position_ids[1, 0, 8 + index] = row
            position_ids[2, 0, 8 + index] = column
        position_ids[:, 0, 408:] = torch.arange(20, 32).view(1, -1).expand(3, -1)

        prompt = PreparedVideoPrompt(
            record={},
            video_path=Path("."),
            inputs={"input_ids": input_ids, "attention_mask": attention_mask},
            position_ids=position_ids,
            target_kwargs={"attention_mask": attention_mask},
            frame_counts=(),
            video_grid_thw=(),
        )
        greedy, _ = _target_greedy(
            target,
            prompt,
            max_new_tokens=40,
            stop_token_ids=[],
            device=torch.device("cpu"),
        )
        speculative = InstrumentedDFlashDecoder(
            target, FixedDraft(), device=torch.device("cpu")
        ).decode(
            input_ids=input_ids,
            position_ids=position_ids,
            target_kwargs={"attention_mask": attention_mask},
            max_new_tokens=40,
            stop_token_ids=[],
        )

        assert speculative.output_ids[0, prompt_length :].tolist() == greedy[
            0, prompt_length :
        ].tolist()


def test_instrumented_decoder_accepts_explicit_draft_device():
    target = _Target()
    draft = _Draft()

    decoder = InstrumentedDFlashDecoder(
        target,
        draft,
        device=torch.device("cpu"),
        draft_device=torch.device("meta"),
    )

    assert decoder.device == torch.device("cpu")
    assert decoder.draft_device == torch.device("meta")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dflash_target_forward_moves_video_grid_metadata_to_cpu():
    class RecordingTarget:
        def __call__(self, **kwargs):
            return kwargs["video_grid_thw"].device.type

    decoder = InstrumentedDFlashDecoder(
        RecordingTarget(), SimpleNamespace(), device=torch.device("cuda")
    )
    observed_device = decoder._target_forward(
        {"video_grid_thw": torch.tensor([[2, 28, 28]], device="cuda")}
    )

    assert observed_device == "cpu"


def test_instrumented_decoder_applies_prefill_hidden_transform_only_to_dflash_context():
    target = _Target()
    class RecordingDraft(_Draft):
        def __init__(self):
            self.seen = []

        def __call__(self, *args, **kwargs):
            self.seen.append(kwargs["target_hidden"].clone())
            return super().__call__(*args, **kwargs)

    draft = RecordingDraft()
    decoder = InstrumentedDFlashDecoder(target, draft, device=torch.device("cpu"))

    result = decoder.decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs=None,
        max_new_tokens=5,
        stop_token_ids=[],
        prefill_target_hidden_transform=lambda hidden: hidden.masked_fill(
            torch.tensor([[[False], [True], [False]]]), 0
        ),
    )

    assert result.num_output_tokens == 5
    assert draft.seen
    assert draft.seen[0][0, 1, 1].item() == 0


def test_instrumented_decoder_accepts_shorter_prefill_hidden_context():
    target = _Target()

    class RecordingDraft(_Draft):
        def __init__(self):
            self.seen_lengths = []

        def __call__(self, *args, **kwargs):
            self.seen_lengths.append(int(kwargs["target_hidden"].shape[1]))
            return super().__call__(*args, **kwargs)

    draft = RecordingDraft()
    decoder = InstrumentedDFlashDecoder(target, draft, device=torch.device("cpu"))

    result = decoder.decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, -1),
        target_kwargs=None,
        max_new_tokens=1,
        stop_token_ids=[],
        prefill_target_hidden_transform=lambda hidden: hidden[:, 1:, :],
    )

    assert result.num_output_tokens == 1
    assert draft.seen_lengths == [2]


def test_instrumented_decoder_rebuilds_positions_for_cut_context():
    target = _Target()

    class RecordingDraft(_Draft):
        def __init__(self):
            self.seen = []

        def __call__(self, *args, **kwargs):
            self.seen.append(
                (
                    int(kwargs["target_hidden"].shape[1]),
                    int(kwargs["position_ids"].shape[-1]),
                    kwargs["past_key_values"],
                )
            )
            return super().__call__(*args, **kwargs)

    draft = RecordingDraft()
    decoder = InstrumentedDFlashDecoder(target, draft, device=torch.device("cpu"))

    result = decoder.decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, -1),
        target_kwargs=None,
        max_new_tokens=5,
        stop_token_ids=[],
        prefill_target_hidden_transform=lambda hidden: hidden[:, [0, 2], :],
        prefill_target_context_keep_mask=torch.tensor([True, False, True]),
    )

    assert result.num_output_tokens == 5
    assert draft.seen
    assert draft.seen[0][0] == 2
    assert draft.seen[0][1] == 2 + draft.block_size
    assert draft.seen[0][2] is None


def test_instrumented_decoder_compacts_raw_prefill_hidden_for_cut_context():
    target = _Target()

    class RecordingDraft(_Draft):
        def __init__(self):
            self.seen_lengths = []

        def __call__(self, *args, **kwargs):
            self.seen_lengths.append(int(kwargs["target_hidden"].shape[1]))
            return super().__call__(*args, **kwargs)

    draft = RecordingDraft()
    decoder = InstrumentedDFlashDecoder(target, draft, device=torch.device("cpu"))

    decoder.decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, -1),
        target_kwargs=None,
        max_new_tokens=1,
        stop_token_ids=[],
        prefill_target_context_keep_mask=torch.tensor([True, False, True]),
    )

    assert draft.seen_lengths == [2]


def test_instrumented_decoder_trims_at_stop_token_after_full_budget():
    target = _Target()
    draft = _Draft()
    decoder = InstrumentedDFlashDecoder(target, draft, device=torch.device("cpu"))
    input_ids = torch.tensor([[1, 2, 3]])

    result = decoder.decode(
        input_ids=input_ids,
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs=None,
        max_new_tokens=5,
        stop_token_ids=[8],
    )

    assert result.output_ids[0, input_ids.shape[1] :].tolist() == [4, 5, 6, 7, 8]
    assert result.num_output_tokens == 5


def test_dflash_attention_capture_separates_target_context_from_noise():
    class Attention(nn.Module):
        def forward(self, hidden_states):
            del hidden_states
            weights = torch.tensor([[[[0.1, 0.2, 0.3, 0.4]]]])
            return torch.zeros(1, 1, 1), weights

    layer = SimpleNamespace(self_attn=Attention())
    draft = SimpleNamespace(layers=[layer])

    with capture_dflash_attention(draft) as records:
        layer.self_attn(torch.ones(1, 1, 1))

    assert len(records) == 1
    assert records[0]["layer_index"] == 0
    assert records[0]["context_length"] == 3
    summary = summarize_dflash_attention(records[0]["weights"], context_length=3)
    assert summary["attention_source"] == "dflash_context"
    assert summary["context_length"] == 3
    assert summary["query_length"] == 1
    assert summary["context_attention_mass"] == pytest.approx(0.6)
    assert summary["noise_attention_mass"] == pytest.approx(0.4)


def test_run_comparison_records_mismatch_and_continues_to_second_checkpoint(
    monkeypatch, tmp_path
):
    import src.infer.qwen25vl_dflash_compare as runner

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "video_name": "sample",
                "question": "Describe the video.",
                "answer": "4 5 6 7 8",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    target = _Target()
    prompt = PreparedVideoPrompt(
        record={"video_name": "sample"},
        video_path=tmp_path / "sample.mp4",
        inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
        },
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        frame_counts=(8,),
        video_grid_thw=((1, 2, 2),),
    )
    monkeypatch.setattr(
        runner, "_load_target", lambda *args, **kwargs: (_Processor(), target, 0.1)
    )
    monkeypatch.setattr(runner, "prepare_video_prompt", lambda *args, **kwargs: prompt)

    drafts = iter([SimpleNamespace(match=False), SimpleNamespace(match=True)])

    def fake_load_draft(*args, **kwargs):
        return next(drafts), 0.2

    class FakeDecoder:
        def __init__(self, target_model, draft_model, *, device, token_decoder=None):
            del target_model, device, token_decoder
            self.draft = draft_model

        def decode(self, *, input_ids, **kwargs):
            del kwargs
            suffix = [4, 5, 6, 7, 8] if self.draft.match else [9, 9, 9, 9, 9]
            output_ids = torch.tensor([input_ids[0].tolist() + suffix])
            return SpeculativeDecodeResult(
                output_ids=output_ids,
                num_input_tokens=input_ids.shape[1],
                target_forward_calls=2,
                prefill_s=0.1,
                draft_s=0.1,
                verify_s=0.1,
                decode_s=0.2,
                end_to_end_s=0.2,
            )

    monkeypatch.setattr(runner, "_load_draft", fake_load_draft)
    monkeypatch.setattr(runner, "InstrumentedDFlashDecoder", FakeDecoder)
    args = build_parser().parse_args(
        [
            "--manifest",
            str(manifest),
            "--video-root",
            str(tmp_path),
            "--checkpoint",
            "first",
            "--checkpoint",
            "second",
            "--device",
            "cpu",
            "--dtype",
            "no",
            "--max-new-tokens",
            "5",
        ]
    )

    report = run_comparison(args)

    assert report["success"] is False
    assert [item["status"] for item in report["checkpoints"]] == ["mismatch", "ok"]
    assert report["checkpoints"][1]["outputs_match"] is True


def test_run_comparison_builds_two_checkpoint_report(monkeypatch, tmp_path, capsys):
    import src.infer.qwen25vl_dflash_compare as runner

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "video_name": "sample",
                "question": "Describe the video.",
                "answer": "4 5 6 7 8",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    target = _Target()
    target.config = SimpleNamespace(video_token_id=2)
    prompt = PreparedVideoPrompt(
        record={"video_name": "sample"},
        video_path=tmp_path / "sample.mp4",
        inputs={
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
        },
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        frame_counts=(8,),
        video_grid_thw=((1, 2, 2),),
    )
    monkeypatch.setattr(runner, "_load_target", lambda *args, **kwargs: (_Processor(), target, 0.1))
    monkeypatch.setattr(runner, "prepare_video_prompt", lambda *args, **kwargs: prompt)
    monkeypatch.setattr(runner, "_load_draft", lambda *args, **kwargs: (_Draft(), 0.2))

    args = build_parser().parse_args(
        [
            "--manifest", str(manifest),
            "--video-root", str(tmp_path),
            "--checkpoint", "llava",
            "--checkpoint", "sharegpt",
            "--device", "cpu",
            "--dtype", "no",
            "--max-new-tokens", "5",
            "--visual-ablation-layers", "0",
        ]
    )
    report = run_comparison(args)

    assert report["success"] is True
    assert len(report["checkpoints"]) == 2
    assert all(item["outputs_match"] for item in report["checkpoints"])
    assert all(item["prediction"] == "4 5 6 7 8" for item in report["checkpoints"])
    assert report["visual_ablation"]["enabled"] is True
    assert report["visual_ablation"]["requested_layer_ids"] == [0]
    assert all(
        item["visual_ablation"]["visual_position_count"] == 1
        for item in report["checkpoints"]
    )

    _print_report(report)
    printed = capsys.readouterr().out
    assert "target metrics:" in printed
    assert "rouge_l=1.000" in printed
    assert "bleu=1.000" in printed


def test_run_all_comparisons_persists_every_sample_and_counts_mismatches(
    monkeypatch, tmp_path
):
    import src.infer.qwen25vl_dflash_compare as runner

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps({"video_name": f"sample-{index}"}) for index in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "batch"
    calls = []

    def fake_run_comparison(args):
        calls.append(args.sample_index)
        return {
            "sample_index": args.sample_index,
            "sample_id": f"sample-{args.sample_index}",
            "success": args.sample_index == 0,
        }

    monkeypatch.setattr(runner, "run_comparison", fake_run_comparison)
    args = SimpleNamespace(
        manifest=manifest,
        output_dir=output_dir,
        resume=False,
    )

    summary = runner.run_all_comparisons(args)

    assert calls == [0, 1, 2]
    assert summary["total_samples"] == 3
    assert summary["completed_samples"] == 3
    assert summary["lossless_samples"] == 1
    assert summary["mismatch_samples"] == 2
    assert summary["runtime_errors"] == 0
    assert len(list(output_dir.glob("sample_*.json"))) == 3
    assert (output_dir / "summary.json").is_file()


def test_run_all_comparisons_collects_inference_resources_after_each_sample(
    monkeypatch, tmp_path
):
    import src.infer.qwen25vl_dflash_compare as runner

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(json.dumps({"video_name": f"sample-{index}"}) for index in range(3))
        + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "batch"
    collect_calls = []

    def fake_run_comparison(args):
        return {"sample_index": args.sample_index, "success": True}

    monkeypatch.setattr(runner, "run_comparison", fake_run_comparison)
    monkeypatch.setattr(runner.gc, "collect", lambda: collect_calls.append(True))
    args = SimpleNamespace(manifest=manifest, output_dir=output_dir, resume=False)

    runner.run_all_comparisons(args)

    assert len(collect_calls) == 3


def test_build_batch_statistics_reports_numeric_aggregates_and_lossless_rate():
    import src.infer.qwen25vl_dflash_compare as runner

    reports = [
        {
            "run_status": "completed",
            "target_baseline": {
                "text_metrics": {"rouge_l": 0.2},
                "timing": {"end_to_end_s": 2.0},
            },
            "checkpoints": [
                {
                    "label": "draft-a",
                    "status": "ok",
                    "outputs_match": True,
                    "text_metrics": {"rouge_l": 0.4},
                    "timing": {"end_to_end_s": 1.0},
                    "acceptance": {"tau": 2.0},
                    "speedup": {"esr": 2.0},
                }
            ],
        },
        {
            "run_status": "completed",
            "target_baseline": {
                "text_metrics": {"rouge_l": 0.6},
                "timing": {"end_to_end_s": 4.0},
            },
            "checkpoints": [
                {
                    "label": "draft-a",
                    "status": "mismatch",
                    "outputs_match": False,
                    "text_metrics": {"rouge_l": 0.8},
                    "timing": {"end_to_end_s": 2.0},
                    "acceptance": {"tau": 1.0},
                    "speedup": {"esr": 1.0},
                }
            ],
        },
    ]

    statistics = runner.build_batch_statistics(reports)
    target = statistics["groups"]["target_baseline"]
    draft = statistics["groups"]["draft-a"]

    assert target["sample_count"] == 2
    assert target["metrics"]["text_metrics.rouge_l"]["n"] == 2
    assert target["metrics"]["text_metrics.rouge_l"]["mean"] == pytest.approx(0.4)
    assert draft["sample_count"] == 2
    assert draft["lossless_count"] == 1
    assert draft["lossless_rate"] == pytest.approx(0.5)
    assert draft["metrics"]["acceptance.tau"]["mean"] == pytest.approx(1.5)


def test_write_vdc50_report_includes_run_configuration_and_metric_table(tmp_path):
    import src.infer.qwen25vl_dflash_compare as runner

    summary = {
        "manifest": "/data/test.jsonl",
        "total_samples": 2,
        "completed_samples": 2,
        "lossless_samples": 1,
        "mismatch_samples": 1,
        "runtime_errors": 0,
        "run_completed": True,
        "statistics": {
            "completed_reports": 2,
            "groups": {
                "draft-a": {
                    "sample_count": 2,
                    "lossless_count": 1,
                    "lossless_rate": 0.5,
                    "metrics": {
                        "acceptance.tau": {
                            "n": 2,
                            "mean": 1.5,
                            "std": 0.5,
                            "min": 1.0,
                            "max": 2.0,
                            "spread": 1.0,
                            "bootstrap_ci95": [1.0, 2.0],
                        }
                    },
                }
            },
        },
    }
    reports = [
        {
            "target_model": "Qwen/Qwen2.5-VL-3B-Instruct",
            "draft_config": "draft.json",
            "device": "cuda:1",
            "dtype": "torch.bfloat16",
            "preprocessing": {
                "num_frames": 8,
                "video_min_pixels": 50176,
                "video_max_pixels": 50176,
                "max_new_tokens": 256,
            },
            "checkpoints": [{"label": "draft-a"}],
        }
    ]

    runner.write_vdc50_report(tmp_path, summary, reports)
    report = (tmp_path / "VDC50_REPORT.md").read_text(encoding="utf-8")

    assert "Qwen2.5-VL-3B-Instruct" in report
    assert "num_frames: `8`" in report
    assert "draft-a" in report
    assert "acceptance.tau" in report


def test_visual_ablation_layer_ids_uses_visual_layers_for_modality_specific():
    import src.infer.qwen25vl_dflash_compare as runner

    standard_draft = SimpleNamespace(
        conditioning_type=None,
        target_layer_ids=[1, 9, 17, 25, 33],
    )
    modality_specific_draft = SimpleNamespace(
        conditioning_type="modality_specific",
        target_layer_ids=[26, 28, 30, 32, 34],
        visual_target_layer_ids=[13, 15, 17, 19, 21],
    )

    assert runner._visual_ablation_layer_ids(standard_draft) == [1, 9, 17, 25, 33]
    assert runner._visual_ablation_layer_ids(modality_specific_draft) == [13, 15, 17, 19, 21]


def test_distribution_capture_without_retention_sink_matches_single_token_verify(monkeypatch):
    class ShapeSensitiveTarget(_Target):
        def __call__(self, input_ids, **kwargs):
            output = super().__call__(input_ids, **kwargs)
            if "pixel_values_videos" not in kwargs and input_ids.shape[1] > 1:
                output.logits = torch.roll(output.logits, shifts=1, dims=-1)
            return output

    class ReplayDraft(_Draft):
        def __call__(self, target_hidden, noise_embedding, **kwargs):
            past = kwargs.get("past_key_values")
            if kwargs.get("use_cache") and past is not None:
                past.crop(
                    past.get_seq_length()
                    + target_hidden.shape[1]
                    + noise_embedding.shape[1]
                )
            return super().__call__(target_hidden, noise_embedding, **kwargs)

        def _compute_draft_logits(self, target, draft_hidden, block_output_ids):
            del block_output_ids
            return target.lm_head(draft_hidden[:, -self.block_size + 1 :, :])

    target = ShapeSensitiveTarget()
    target.config = SimpleNamespace(video_token_id=2)
    paired_count = 0

    def collect_pair(full_logits, cut_logits, target_ids, _metadata):
        nonlocal paired_count
        paired_count += len(target_ids)
        assert full_logits.shape == cut_logits.shape

    target_ids = [4, 5, 6, 7, 8]
    monkeypatch.setattr(dflash_compare, "_new_cache", lambda: _Cache())
    result = InstrumentedDFlashDecoder(
        target,
        ReplayDraft(),
        device=torch.device("cpu"),
    ).decode(
        input_ids=torch.tensor([[1, 2, 3]]),
        position_ids=torch.arange(3).view(1, 3),
        target_kwargs={"pixel_values_videos": torch.ones(1)},
        max_new_tokens=5,
        stop_token_ids=[],
        distribution_cut_keep_mask=torch.tensor([True, False, True]),
        distribution_target_ids=target_ids,
        distribution_sink=collect_pair,
    )

    assert result.output_ids[0, 3:].tolist() == target_ids
    assert paired_count > 0

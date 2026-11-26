"""Group B Light-Training pipeline (cache -> train LT2 & LT1 -> eval on held-out VDC50).

Trains on 250 disjoint local videos (100 VideoChair + 150 MVBench, zero overlap
with VDC50) with target-only CE supervision (no F0 KL pull) and early-slot
weighting (loss_decay_gamma=3.0):
  - lt2_target_ce_early: pure target_ce, retention=0.1, temporal_spatial, gamma=3.0
  - lt1_2step_denoise: target_ce + random clean prefix reveal m in {0,1,2,3}
    so 2-step block refinement has zero train-inference mismatch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import torch
import torch.nn as nn

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
SPECFORGE_ROOT = WORKSPACE_ROOT / "src" / "train_Dflash_SpecForge"
for _root in (WORKSPACE_ROOT, SPECFORGE_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from specforge.algorithms.common.dflash_family_model import create_dflash_sdpa_mask
from specforge.algorithms.common.dflash_self_distill import (
    OnlineDFlashSelfDistillModel,
    build_visual_context_keep_mask,
)
from specforge.core.chunking import checkpointed_chunk_reduce
from specforge.modeling.auto import AutoDraftModel
from specforge.modeling.draft.dflash import extract_context_feature
from specforge.training.model_loading import (
    load_draft_config_source,
    warm_start_draft_model,
)
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_training_free_ideas import (
    _run_ddtree_variant,
    _run_linear_variant,
)
from src.analyze.Validate_Sparrow_hypothesises.run_visual10_paired_eval import (
    _first_divergence,
    build_records_for_dataset,
)
from src.train_VLM.cache_visual10_selfdistill_features import (
    _atomic_json,
    _load_target_config,
)
from src.train_VLM.evaluate_visual10_selfdistill import (
    _prepare_inputs,
    _stop_token_ids,
    _sync,
)
from src.train_VLM.fa_backend import apply_attn_implementation
from src.train_VLM.target import Qwen25VLTargetAdapter


CAPTION_PROMPT = (
    "Please provide a detailed description of the video, focusing on the "
    "main subjects, their actions, and the background scenes."
)


def build_disjoint_train_manifest(limit_total: int = 250) -> list[dict[str, Any]]:
    """Collect 250 disjoint videos (100 VideoChair + 150 unique MVBench)."""
    items: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    vc_rows = [
        json.loads(line)
        for line in Path("dataset/VideoChair/test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in vc_rows:
        vp = Path("dataset/VideoChair") / str(row["local_video_path"])
        if vp.exists() and str(vp) not in seen_paths:
            seen_paths.add(str(vp))
            items.append(
                {
                    "id": f"vc_{row['video_name']}",
                    "video_path": str(vp.resolve()),
                    "nframes": 16 if len(items) % 2 == 0 else 32,
                    "min_pixels": 200704,
                    "max_pixels": 200704,
                    "prompt": CAPTION_PROMPT,
                }
            )

    mv_rows = [
        json.loads(line)
        for line in Path("results/infer/mvbench100_manifest_20260823/selected.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    for row in mv_rows:
        if len(items) >= limit_total:
            break
        vp = Path(row["video_path"])
        if not vp.exists():
            vp = Path("dataset/MVBench") / str(row.get("video_relpath") or row["video"])
        if vp.exists() and str(vp.resolve()) not in seen_paths:
            seen_paths.add(str(vp.resolve()))
            items.append(
                {
                    "id": f"mv_{row['sample_id'].replace(':', '_')}",
                    "video_path": str(vp.resolve()),
                    "nframes": 16 if len(items) % 2 == 0 else 32,
                    "min_pixels": 200704,
                    "max_pixels": 200704,
                    "prompt": CAPTION_PROMPT,
                }
            )
    return items[:limit_total]


def cmd_cache(args: argparse.Namespace) -> int:
    items = build_disjoint_train_manifest(args.limit)
    shard_items = [
        it for idx, it in enumerate(items) if idx % args.num_shards == args.shard_index
    ]
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    target_config = _load_target_config(args.target_config)
    device = torch.device(args.device)
    adapter = Qwen25VLTargetAdapter.from_pretrained(
        target_config, device=device, dtype=torch.bfloat16
    )
    adapter.freeze()
    stop_ids = _stop_token_ids(adapter.processor.tokenizer)
    draft_cfg = load_draft_config_source(str(args.draft_config.resolve()))
    target_layer_ids = list(draft_cfg.dflash_config["target_layer_ids"])

    print(
        f"[cache shard {args.shard_index}/{args.num_shards} device={args.device}] "
        f"items={len(shard_items)}",
        flush=True,
    )
    for idx, item in enumerate(shard_items, 1):
        out_pt = args.cache_dir / f"{item['id']}.pt"
        if out_pt.exists():
            continue
        t0 = time.perf_counter()
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": item["video_path"],
                        "nframes": item["nframes"],
                        "min_pixels": item["min_pixels"],
                        "max_pixels": item["max_pixels"],
                    },
                    {"type": "text", "text": item["prompt"]},
                ],
            }
        ]
        inputs, _ = adapter.prepare_messages(messages)
        prompt_ids = inputs["input_ids"]
        prompt_len = int(prompt_ids.shape[1])
        media = {
            k: v
            for k, v in inputs.items()
            if k not in {"input_ids", "attention_mask", "position_ids"}
        }
        with torch.inference_mode():
            gen = adapter.model.generate(
                input_ids=prompt_ids,
                attention_mask=inputs.get("attention_mask", torch.ones_like(prompt_ids)),
                **media,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                use_cache=True,
                **({"eos_token_id": stop_ids} if stop_ids else {}),
            )
            resp_len = int(gen.shape[1]) - prompt_len
            if resp_len < 16:
                continue
            full_attn = torch.ones_like(gen)
            full_inputs = {"input_ids": gen, "attention_mask": full_attn, **media}
            pos_ids = adapter._compute_position_ids(full_inputs)
            out = adapter.model(
                input_ids=gen,
                attention_mask=full_attn,
                position_ids=pos_ids,
                **media,
                use_cache=False,
                output_hidden_states=True,
            )
            hidden = extract_context_feature(out.hidden_states, target_layer_ids)
            del out
        loss_mask = torch.zeros_like(gen, dtype=torch.float32)
        loss_mask[:, prompt_len:] = 1.0
        payload = {
            "id": item["id"],
            "input_ids": gen.cpu(),
            "position_ids": pos_ids.cpu(),
            "hidden_states": hidden.cpu(),
            "loss_mask": loss_mask.cpu(),
            "prompt_len": prompt_len,
            "resp_len": resp_len,
        }
        tmp = out_pt.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out_pt)
        print(
            f"[{idx}/{len(shard_items)}] {item['id']} seq={gen.shape[1]} "
            f"resp={resp_len} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    return 0


class PrefixConditionedSelfDistillModel(OnlineDFlashSelfDistillModel):
    """LT1: random prefix-token reveal m in {0,1,2,3} inside draft noise blocks."""

    def forward(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        **kwargs,
    ):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        anchors, block_keep_mask = self._sample_anchor_positions(
            seq_len, loss_mask, device
        )
        student_context_mask = build_visual_context_keep_mask(
            input_ids,
            position_ids,
            visual_token_ids=self.visual_token_ids,
            retention=self.visual_retention,
            selector=self.visual_selector,
        )

        # Sample reveal prefix m per block: 45% m=0, 25% m=1, 15% m=2, 15% m=3
        n_blocks = anchors.shape[1]
        probs = torch.tensor([0.45, 0.25, 0.15, 0.15], device=device)
        reveal_m = torch.multinomial(
            probs, batch_size * n_blocks, replacement=True
        ).view(batch_size, n_blocks)

        bs = self.block_size
        offsets = torch.arange(bs, device=device).view(1, 1, bs)
        label_indices = anchors.unsqueeze(-1) + offsets
        valid_labels = label_indices < seq_len
        safe_indices = label_indices.clamp(max=seq_len - 1)
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_indices
        )

        # Build custom noise embeddings revealing offsets <= reveal_m
        reveal_mask = offsets <= reveal_m.unsqueeze(-1)
        noise_ids = torch.where(
            reveal_mask & block_keep_mask.unsqueeze(-1) & valid_labels,
            target_ids,
            torch.full_like(target_ids, self.mask_token_id),
        ).view(batch_size, n_blocks * bs)
        noise_embedding = self.embed_tokens(noise_ids)

        if position_ids is None:
            context_position_ids = (
                torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
            )
        elif position_ids.ndim == 2:
            context_position_ids = position_ids.to(device=device, dtype=torch.long)
        elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
            context_position_ids = position_ids.to(device=device, dtype=torch.long)
        elif position_ids.ndim == 3 and position_ids.shape[1] == 3:
            context_position_ids = position_ids.transpose(0, 1).to(
                device=device, dtype=torch.long
            )
        else:
            raise ValueError(f"Unsupported position_ids shape {tuple(position_ids.shape)}")

        target_context_positions = self._create_position_ids(anchors, context_position_ids)
        full_attn_mask = create_dflash_sdpa_mask(
            anchor_positions=anchors,
            block_keep_mask=block_keep_mask,
            S=seq_len,
            block_size=bs,
            device=device,
            context_keep_mask=student_context_mask,
        )
        sliding_window = self.draft_model.sliding_window
        dflash_attn_mask = full_attn_mask
        if sliding_window is not None:
            dflash_attn_mask = {
                "full_attention": full_attn_mask,
                "sliding_attention": create_dflash_sdpa_mask(
                    anchor_positions=anchors,
                    block_keep_mask=block_keep_mask,
                    S=seq_len,
                    block_size=bs,
                    device=device,
                    sliding_window=sliding_window,
                    context_keep_mask=student_context_mask,
                ),
            }

        draft_hidden = self.draft_model(
            position_ids=torch.cat([context_position_ids, target_context_positions], dim=-1),
            noise_embedding=noise_embedding,
            target_hidden=hidden_states,
            attention_mask=dflash_attn_mask,
            use_cache=False,
        )
        student_output = draft_hidden[:, -(n_blocks * bs) :, :]
        student_hidden = student_output.reshape(batch_size, n_blocks, bs, -1)

        weight_mask = (
            block_keep_mask.unsqueeze(-1).expand(-1, -1, bs).float()
            * valid_labels.float()
            * (offsets > reveal_m.unsqueeze(-1)).float()
        )
        supervised = torch.gather(
            loss_mask.unsqueeze(1).expand(-1, n_blocks, -1), 2, safe_indices
        )
        weight_mask = weight_mask * supervised

        (
            ce_num,
            _kd,
            _gkd,
            _g,
            weight_den,
            student_correct,
            *_rest,
        ) = checkpointed_chunk_reduce(
            self._target_ce_chunk_terms,
            None,
            student_hidden,
            target_ids,
            weight_mask,
            chunk_size=self.objective_chunk_blocks,
            dim=1,
        )
        denom = weight_den.clamp_min(1.0)
        loss = ce_num / denom
        acc = student_correct / denom
        return loss, acc, {"ce_loss": float(loss.detach().item())}


def cmd_train(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    pt_files = sorted(args.cache_dir.glob("*.pt"))
    if not pt_files:
        raise ValueError(f"No cached .pt files in {args.cache_dir}")

    target_config = _load_target_config(args.target_config)
    adapter = Qwen25VLTargetAdapter.from_pretrained(
        target_config, device=torch.device("cpu"), dtype=torch.bfloat16
    )
    visual_ids = sorted(set().union(*adapter.visual_token_ids))
    lm_head = (
        adapter.model.lm_head
        if hasattr(adapter.model, "lm_head")
        else adapter.model.get_output_embeddings()
    ).to(device=device, dtype=torch.bfloat16)
    embed_tokens = adapter.model.get_input_embeddings().to(device=device, dtype=torch.bfloat16)
    lm_head.requires_grad_(False)
    embed_tokens.requires_grad_(False)
    del adapter

    draft_cfg = load_draft_config_source(str(args.draft_config.resolve()))
    draft_cfg._attn_implementation = "sdpa"
    draft = AutoDraftModel.from_config(draft_cfg, torch_dtype=torch.bfloat16)
    warm_start_draft_model(
        draft,
        str(args.init_checkpoint.resolve()),
        draft_config=draft_cfg,
        strategy="dflash",
        warm_start_mode="strict",
    )
    draft.to(device=device, dtype=torch.bfloat16)

    common_kwargs = dict(
        draft_model=draft,
        target_lm_head=lm_head,
        target_embed_tokens=embed_tokens,
        mask_token_id=int(draft.mask_token_id),
        block_size=int(draft.block_size),
        attention_backend="sdpa",
        num_anchors=128,
        loss_decay_gamma=args.loss_decay_gamma,
        objective_chunk_blocks=2,
        loss_type="dflash",
        visual_token_ids=visual_ids,
        visual_retention=0.1,
        visual_selector="temporal_spatial",
        recipe="target_ce",
        teacher_draft_model=nn.Identity(),
        offline_teacher=False,
    )
    if args.recipe == "lt2_target_ce_early":
        trainer_model: OnlineDFlashSelfDistillModel = OnlineDFlashSelfDistillModel(**common_kwargs)
    elif args.recipe == "lt1_2step_denoise":
        trainer_model = PrefixConditionedSelfDistillModel(**common_kwargs)
    else:
        raise ValueError(f"Unsupported recipe {args.recipe!r}")
    trainer_model.to(device=device)
    trainer_model.train()

    trainable_params = [p for p in draft.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(pt_files) / args.accum_steps)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    global_step = 0
    history = []
    print(
        f"[train {args.recipe}] samples={len(pt_files)} epochs={args.epochs} "
        f"accum={args.accum_steps} total_steps~={total_steps} lr={args.lr}",
        flush=True,
    )

    t_start = time.perf_counter()
    for ep in range(args.epochs):
        order = list(pt_files)
        random.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        ep_acc = 0.0
        micro = 0
        for idx, pt_path in enumerate(order, 1):
            sample = torch.load(pt_path, map_location="cpu", weights_only=False)
            input_ids = sample["input_ids"].to(device)
            pos_ids = sample["position_ids"].to(device)
            hidden = sample["hidden_states"].to(device)
            loss_mask = sample["loss_mask"].to(device)

            loss, acc, _m = trainer_model(
                input_ids=input_ids,
                hidden_states=hidden,
                loss_mask=loss_mask,
                position_ids=pos_ids,
            )
            (loss / args.accum_steps).backward()
            ep_loss += float(loss.detach().item())
            ep_acc += float(acc.detach().item())
            micro += 1
            if micro % args.accum_steps == 0 or idx == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 20 == 0 or idx == len(order):
                    print(
                        f"  ep={ep+1}/{args.epochs} step={global_step}/{total_steps} "
                        f"loss={ep_loss/idx:.4f} acc={ep_acc/idx:.4f} "
                        f"elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )
        history.append(
            {
                "epoch": ep + 1,
                "global_step": global_step,
                "loss": ep_loss / len(order),
                "acc": ep_acc / len(order),
            }
        )

    ckpt_path = args.output_dir / "training_state.pt"
    target_layer_ids = list(draft_cfg.dflash_config["target_layer_ids"])
    torch.save(
        {
            "draft_state_dict": {k: v.detach().cpu() for k, v in draft.state_dict().items()},
            "strategy": "dflash",
            "dflash_target_layer_ids": target_layer_ids,
            "dflash_hidden_state_metadata": {
                "target_layer_ids": target_layer_ids,
                "schema_version": 1,
            },
            "recipe": args.recipe,
            "global_step": global_step,
            "epochs": args.epochs,
            "lr": args.lr,
            "loss_decay_gamma": args.loss_decay_gamma,
            "train_samples": len(pt_files),
            "history": history,
        },
        ckpt_path,
    )
    _atomic_json(args.output_dir / "train_summary.json", {"history": history, "global_step": global_step})
    print(f"Saved {ckpt_path}", flush=True)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    records = build_records_for_dataset(
        dataset="vdc",
        manifest=args.manifest,
        calibration=args.calibration,
        budget=args.budget,
        limit=args.limit,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_jsonl = args.output_dir / "samples.jsonl"
    completed = set()
    if samples_jsonl.exists():
        for line in samples_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                completed.add(str(json.loads(line)["id"]))

    target_config = _load_target_config(args.target_config)
    device = torch.device(args.device)
    dtype = torch.bfloat16
    adapter = Qwen25VLTargetAdapter.from_pretrained(target_config, device=device, dtype=dtype)
    adapter.freeze()
    attn_impl = apply_attn_implementation(adapter.model, args.attn_implementation)
    visual_ids = sorted(set().union(*adapter.visual_token_ids))
    stop_ids = _stop_token_ids(adapter.processor.tokenizer)

    draft_cfg = load_draft_config_source(str(args.draft_config.resolve()))
    draft_cfg._attn_implementation = attn_impl

    def load_draft(ckpt: Path) -> torch.nn.Module:
        m = AutoDraftModel.from_config(draft_cfg, torch_dtype=dtype)
        warm_start_draft_model(
            m, str(ckpt.resolve()), draft_config=draft_cfg, strategy="dflash", warm_start_mode="strict"
        )
        m = m.to(device=device, dtype=dtype).eval()
        apply_attn_implementation(m, attn_impl)
        return m

    drafts = {
        "base": load_draft(args.base_distill_checkpoint),
        "lt2": load_draft(args.lt2_checkpoint),
        "lt1": load_draft(args.lt1_checkpoint),
    }

    def eval_one(rec: dict[str, Any], max_toks: int) -> dict[str, Any]:
        input_ids, attention_mask, position_ids, media = _prepare_inputs(adapter, rec)
        prompt_len = int(input_ids.shape[1])
        with torch.inference_mode():
            _sync(device)
            t0 = time.perf_counter()
            ar_out = adapter.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **media,
                max_new_tokens=max_toks,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                use_cache=True,
                **({"eos_token_id": stop_ids} if stop_ids else {}),
            )
            _sync(device)
            ar_s = time.perf_counter() - t0
            ar_ids = [int(x) for x in ar_out[0, prompt_len:].tolist()]

            common_base = dict(
                target=adapter.model, input_ids=input_ids, position_ids=position_ids,
                media=media, visual_ids=visual_ids, stop_ids=stop_ids, max_new_tokens=max_toks, device=device,
            )
            res = {
                "Base_16": _run_linear_variant(**common_base, draft=drafts["base"], mode="base", verify_horizon=15),
                "LT2_16": _run_linear_variant(**common_base, draft=drafts["lt2"], mode="base", verify_horizon=15),
                "LT2_trunc6": _run_linear_variant(**common_base, draft=drafts["lt2"], mode="base", verify_horizon=5),
                "LT2_ddtree_n8": _run_ddtree_variant(**common_base, draft=drafts["lt2"], tree_budget=8),
                "LT1_refine_16": _run_linear_variant(**common_base, draft=drafts["lt1"], mode="refine", verify_horizon=15, refine_conf_threshold=0.65, refine_max_lock=3),
                "LT1_refine_trunc6": _run_linear_variant(**common_base, draft=drafts["lt1"], mode="refine", verify_horizon=5, refine_conf_threshold=0.65, refine_max_lock=3),
            }
        arms_out = {}
        for name, r in res.items():
            o_ids = r.pop("output_ids")
            parity = o_ids == ar_ids
            arms_out[name] = {
                **r,
                "parity": parity,
                "first_divergence_pos": None if parity else _first_divergence(ar_ids, o_ids),
                "output_tokens": len(o_ids),
            }
        return {
            "id": rec["id"],
            "sample_id": rec["sample_id"],
            "visual_budget": args.budget,
            "target_generate_time_s": ar_s,
            "target_output_tokens": len(ar_ids),
            "arms": arms_out,
        }

    eval_one(records[0], min(args.max_new_tokens, 16))
    remaining = [r for r in records if str(r["id"]) not in completed]
    print(f"[Group B eval budget={args.budget} device={args.device}] total={len(records)} rem={len(remaining)}", flush=True)
    with samples_jsonl.open("a", encoding="utf-8") as w:
        for idx, rec in enumerate(remaining, 1):
            t0 = time.perf_counter()
            row = eval_one(rec, args.max_new_tokens)
            w.write(json.dumps(row, ensure_ascii=False) + "\n")
            w.flush()
            s = " ".join(f"{k}:{v['tau_effective']:.2f}/{v['total_time_s']:.2f}s" for k, v in row["arms"].items())
            print(f"[{idx}/{len(remaining)}] {rec['id']} AR={row['target_generate_time_s']:.2f}s {s} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("cache")
    p_c.add_argument("--target-config", type=Path, required=True)
    p_c.add_argument("--draft-config", type=Path, required=True)
    p_c.add_argument("--cache-dir", type=Path, required=True)
    p_c.add_argument("--limit", type=int, default=250)
    p_c.add_argument("--max-new-tokens", type=int, default=160)
    p_c.add_argument("--shard-index", type=int, default=0)
    p_c.add_argument("--num-shards", type=int, default=1)
    p_c.add_argument("--device", default="cuda:0")

    p_t = sub.add_parser("train")
    p_t.add_argument("--recipe", choices=("lt2_target_ce_early", "lt1_2step_denoise"), required=True)
    p_t.add_argument("--target-config", type=Path, required=True)
    p_t.add_argument("--draft-config", type=Path, required=True)
    p_t.add_argument("--init-checkpoint", type=Path, required=True)
    p_t.add_argument("--cache-dir", type=Path, required=True)
    p_t.add_argument("--output-dir", type=Path, required=True)
    p_t.add_argument("--epochs", type=int, default=4)
    p_t.add_argument("--accum-steps", type=int, default=4)
    p_t.add_argument("--lr", type=float, default=3e-5)
    p_t.add_argument("--loss-decay-gamma", type=float, default=3.0)
    p_t.add_argument("--seed", type=int, default=20261122)
    p_t.add_argument("--device", default="cuda:0")

    p_e = sub.add_parser("eval")
    p_e.add_argument("--budget", type=int, required=True)
    p_e.add_argument("--limit", type=int, default=25)
    p_e.add_argument("--target-config", type=Path, required=True)
    p_e.add_argument("--draft-config", type=Path, required=True)
    p_e.add_argument("--base-distill-checkpoint", type=Path, required=True)
    p_e.add_argument("--lt2-checkpoint", type=Path, required=True)
    p_e.add_argument("--lt1-checkpoint", type=Path, required=True)
    p_e.add_argument("--manifest", type=Path, default=Path("dataset/VideoDetailCaption/test.jsonl"))
    p_e.add_argument("--calibration", type=Path, default=Path("results/adaptive_retention_collection_20261120/calibration/calibration.jsonl"))
    p_e.add_argument("--device", default="cuda:0")
    p_e.add_argument("--max-new-tokens", type=int, default=128)
    p_e.add_argument("--attn-implementation", choices=("sdpa", "vdflash_fa", "flash_attention_2"), default="sdpa")
    p_e.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "cache":
        return cmd_cache(args)
    if args.cmd == "train":
        return cmd_train(args)
    return cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())

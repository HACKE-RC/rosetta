"""Rejection-Sampling Fine-Tuning (RFT / Test-Filtered Offline SFT) baseline on Tinker Inkling-2-Mini:free."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from decomp_verify.reward import RewardConfig, TaskSpec, score_group
from train.prompts import build_cleanup_messages
from train.task_io import load_jsonl, row_to_task_spec
from train.tinker_utils import (
    BASE_HF_ID,
    FREE_MODEL_ID,
    build_inkling_prompt,
    decode_inkling_response,
    ensure_tinker_key,
    sample_batch_resilient,
)
from train.train_rl import run_dev_eval


def _score_worker(resps: list[str], task: TaskSpec, seed: int, cfg: RewardConfig):
    return score_group(resps, task, step_seed=seed, cfg=cfg, split="train")


def main() -> None:
    ap = argparse.ArgumentParser(description="Rejection-Sampling SFT (RFT) baseline on Tinker")
    ap.add_argument("--run_name", type=str, default="rft_sft_baseline")
    ap.add_argument("--train_jsonl", type=str, default="/home/rc/decomp-rl/datasets_built/train_rl.jsonl")
    ap.add_argument("--dev_jsonl", type=str, default="/home/rc/decomp-rl/datasets_built/dev_rl.jsonl")
    ap.add_argument("--out_dir", type=str, default="/home/rc/decomp-rl/runs")
    ap.add_argument("--n_prompts", type=int, default=200)
    ap.add_argument("--k_samples", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ensure_tinker_key()
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(args.train_jsonl)
    dev_rows = load_jsonl(args.dev_jsonl)
    rng = random.Random(args.seed)
    rng.shuffle(train_rows)

    train_items = []
    for r in train_rows:
        ts = row_to_task_spec(r)
        if ts is not None:
            train_items.append((r, ts))
        if len(train_items) >= args.n_prompts:
            break

    dev_items = [(r, ts) for r in dev_rows[:64] if (ts := row_to_task_spec(r)) is not None]

    tokenizer = get_tokenizer(BASE_HF_ID)
    renderer = TmlV0Renderer(tokenizer)
    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(base_model=FREE_MODEL_ID, rank=32).result()
    base_sampler = tc.save_weights_and_get_sampling_client(record_stability_info=False).result()

    cfg = RewardConfig(n_fuzz_inputs=12, n_fresh_inputs=12)
    sp = types.SamplingParams(max_tokens=800, temperature=0.9, stop=renderer.get_stop_sequences())

    # Stage 1: Rejection sampling (keep highest-reward verified clean examples)
    print(f"[{args.run_name}] Sampling k={args.k_samples} across {len(train_items)} prompts...")
    accepted: list[tuple[list[dict[str, str]], str, float]] = []
    pool = ProcessPoolExecutor(max_workers=4)
    try:
        for i in range(0, len(train_items), 16):
            chunk = train_items[i : i + 16]
            msgs_c = []
            prompts_c = []
            for row, task in chunk:
                msgs = build_cleanup_messages(
                    row["ghidra_pseudo"],
                    target_signature=row.get("sig_proto") or task.signature.c_prototype(task.func_name),
                    extra_deps=row.get("extra_deps", ""),
                    rodata=row.get("rodata"),
                )
                msgs_c.append(msgs)
                prompts_c.append(build_inkling_prompt(renderer, msgs, effort=args.effort, direct_mode=True))

            resps_c = sample_batch_resilient(
                base_sampler, prompts_c, num_samples=args.k_samples, sampling_params=sp, max_inflight=16, timeout_s=90.0
            )
            vfuts = []
            for sr, msgs, (_, task) in zip(resps_c, msgs_c, chunk):
                if sr is None:
                    continue
                txts = [decode_inkling_response(renderer, tokenizer, s.tokens, direct_mode=True) for s in sr.sequences]
                vfuts.append((pool.submit(_score_worker, txts, task, args.seed + i, cfg), msgs, txts))

            for vf, msgs, txts in vfuts:
                rbs = vf.result()
                best_idx = max(range(len(rbs)), key=lambda j: rbs[j].total_reward)
                best_rb = rbs[best_idx]
                if best_rb.compiled and best_rb.all_match and best_rb.n_inventions == 0 and best_rb.total_reward >= 0.85:
                    accepted.append((msgs, txts[best_idx], best_rb.total_reward))
        print(f"[{args.run_name}] Accepted {len(accepted)}/{len(train_items)} verified clean trajectories for RFT")

        # Stage 2: Supervised Fine-Tuning (cross_entropy) on verified accepted completions
        datums: list[types.Datum] = []
        for msgs, ans, _ in accepted:
            full_msgs = [*msgs, {"role": "assistant", "content": ans}]
            model_input, weights = renderer.build_supervised_example(full_msgs, effort=args.effort)
            # Standard next-token shift
            tokens = model_input.to_ints()
            if len(tokens) < 4:
                continue
            inp = types.ModelInput.from_ints(tokens[:-1])
            tgt = tokens[1:]
            w = weights[1:].tolist() if hasattr(weights, "tolist") else list(weights)[1:]
            import torch
            from tinker.types.tensor_data import TensorData
            datums.append(
                types.Datum(
                    model_input=inp,
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_torch(torch.tensor(tgt)),
                        "weights": TensorData.from_torch(torch.tensor(w, dtype=torch.float32)),
                    },
                )
            )

        adam = types.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8)
        step = 0
        for ep in range(args.epochs):
            rng.shuffle(datums)
            for b in range(0, len(datums), args.batch_size):
                batch = datums[b : b + args.batch_size]
                if not batch:
                    continue
                step += 1
                fb = tc.forward_backward(batch, loss_fn="cross_entropy").result()
                tc.optim_step(adam).result()
                print(f"[{args.run_name}] ep={ep+1} step={step} n={len(batch)} metrics={fb.metrics}")

        sv = tc.save_weights_for_sampler(name=f"{args.run_name}_final", ttl_seconds=None).result()
        eval_sc = tc.save_weights_and_get_sampling_client(record_stability_info=False).result()
        dev_m = run_dev_eval(eval_sc, renderer, tokenizer, dev_items, pool, effort=args.effort, direct_mode=True, max_tokens=800, eval_cfg=cfg)
        summary = {
            "accepted": len(accepted),
            "n_prompts": len(train_items),
            "sft_steps": step,
            "sampler_path": sv.path,
            **dev_m,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[{args.run_name}] COMPLETE:", json.dumps(summary, indent=2))
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

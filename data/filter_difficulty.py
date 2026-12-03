"""Difficulty filter for GRPO: probes base Inkling-2-Mini (pass@4) and removes zero-variance degenerate tasks."""

from __future__ import annotations

import argparse
import json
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
    get_sampling_client,
    sample_batch_resilient,
)


def _score_worker(resps: list[str], task: TaskSpec, seed: int, cfg: RewardConfig):
    return score_group(resps, task, step_seed=seed, cfg=cfg, split="train")


def main() -> None:
    ap = argparse.ArgumentParser(description="Filter RL training pool for non-degenerate GRPO learning signal")
    ap.add_argument("--in_jsonl", type=str, default="/home/rc/decomp-rl/datasets_built/train_rl.jsonl")
    ap.add_argument("--out_jsonl", type=str, default="/home/rc/decomp-rl/datasets_built/train_rl_filtered.jsonl")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--max_tasks", type=int, default=800)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ensure_tinker_key()
    rows = load_jsonl(args.in_jsonl)
    if args.max_tasks > 0 and len(rows) > args.max_tasks:
        # Stratified subsample keeping ALL crash_parity and balanced exebench/zerocontam
        cp = [r for r in rows if r.get("source_slice") == "crash_parity"]
        other = [r for r in rows if r.get("source_slice") != "crash_parity"]
        import random
        random.Random(42).shuffle(other)
        rows = cp + other[: max(0, args.max_tasks - len(cp))]

    items = [(r, ts) for r in rows if (ts := row_to_task_spec(r)) is not None]
    print(f"Probing difficulty (k={args.k}) on {len(items)} tasks...")

    tokenizer = get_tokenizer(BASE_HF_ID)
    renderer = TmlV0Renderer(tokenizer)
    sc = tinker.ServiceClient()
    sampler = get_sampling_client(sc, base_model=FREE_MODEL_ID)
    sp = types.SamplingParams(max_tokens=800, temperature=1.0, stop=renderer.get_stop_sequences())
    cfg = RewardConfig(n_fuzz_inputs=10, n_fresh_inputs=10)

    kept: list[dict[str, Any]] = []
    stats = {"total": len(items), "all_easy_perfect": 0, "all_zero_impossible": 0, "kept_non_degenerate": 0, "kept_crash_parity": 0}
    t0 = time.perf_counter()

    pool = ProcessPoolExecutor(max_workers=args.workers)
    try:
        for start in range(0, len(items), 16):
            chunk = items[start : start + 16]
            prompts_c = []
            for row, task in chunk:
                msgs = build_cleanup_messages(
                    row["ghidra_pseudo"],
                    target_signature=row.get("sig_proto") or task.signature.c_prototype(task.func_name),
                    extra_deps=row.get("extra_deps", ""),
                    rodata=row.get("rodata"),
                )
                prompts_c.append(build_inkling_prompt(renderer, msgs, effort=args.effort, direct_mode=True))

            resps_c = sample_batch_resilient(
                sampler, prompts_c, num_samples=args.k, sampling_params=sp, max_inflight=16, timeout_s=90.0
            )
            vfuts = []
            for sr, (row, task) in zip(resps_c, chunk):
                if sr is None:
                    continue
                txts = [decode_inkling_response(renderer, tokenizer, s.tokens, direct_mode=True) for s in sr.sequences]
                vfuts.append((pool.submit(_score_worker, txts, task, 777 + start, cfg), row))

            for vf, row in vfuts:
                rbs = vf.result()
                rews = [r.total_reward for r in rbs]
                matches = [1 if r.all_match else 0 for r in rbs]
                spread = max(rews) - min(rews)
                mean_r = sum(rews) / len(rews)
                pass_rate = sum(matches) / len(matches)

                row_out = dict(row)
                row_out["base_pass_rate"] = round(pass_rate, 3)
                row_out["base_mean_reward"] = round(mean_r, 4)
                row_out["base_reward_spread"] = round(spread, 4)

                # Keep tasks with genuine learning signal:
                #   1. Either 0 < pass_rate < 1, OR
                #   2. Reward spread >= 0.04 (meaningful readability/invention/crash-parity variance!), OR
                #   3. Always keep crash_parity tasks with mean_r < 0.96 (high value!)
                is_cp = row.get("source_slice") == "crash_parity"
                if (0.0 < pass_rate < 1.0) or (spread >= 0.04 and mean_r < 0.97) or (is_cp and mean_r < 0.96):
                    kept.append(row_out)
                    stats["kept_non_degenerate"] += 1
                    if is_cp:
                        stats["kept_crash_parity"] += 1
                elif mean_r >= 0.95:
                    stats["all_easy_perfect"] += 1
                else:
                    stats["all_zero_impossible"] += 1

            if (start // 16) % 5 == 0:
                print(f"  probed {min(start+16, len(items))}/{len(items)} | kept={len(kept)} | elapsed={time.perf_counter()-t0:.1f}s")
    finally:
        pool.shutdown(wait=False)

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    stats["wall_s"] = round(time.perf_counter() - t0, 1)
    (out_p.parent / "difficulty_filter_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("DIFFICULTY FILTER COMPLETE:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

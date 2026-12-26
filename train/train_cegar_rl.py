"""Joint Turn-1 + Turn-2 Binary-Oracle CEGAR-RL Trainer (Unit-Test-Free Multi-Turn GSPO on Tinker).

Key v2 innovation over pure Turn-2 specialization:
- Interleaves Turn-1 cleanup GSPO groups with Turn-2 Binary-Oracle CEGAR repair GSPO groups in EVERY step,
  eliminating Turn-1 catastrophic drift while training strong repair of compiler errors, ASan/UBSan faults,
  Crash Absence, and differential-fuzzing counterexamples!
- Tracks strict held-out Dev 1-turn AND 2-turn CEGAR metrics every --eval_every steps and saves best checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from decomp_verify.reward import (
    RewardBreakdown,
    RewardConfig,
    TaskSpec,
    score_candidate,
    score_candidate_nosig_binary_only,
    score_group,
)
from train.prompts import build_cegar_repair_messages, build_cleanup_messages
from train.task_io import load_jsonl, row_to_task_spec
from train.tinker_utils import (
    BASE_HF_ID,
    DEFAULT_PAID_MODEL_ID,
    FREE_MODEL_ID,
    build_inkling_prompt,
    create_paid_training_client,
    decode_inkling_response,
    decode_inkling_with_meta,
    ensure_tinker_key,
    sample_batch_resilient,
)
from train.train_rl import (
    PromptMixConfig,
    PromptMixMeta,
    _compute_ref_logprobs_batch,
    apply_kl_anchor_to_datums,
    build_mixed_cleanup_messages,
    run_dev_eval,
    run_dev_eval_suite,
    with_sampled_provenance,
)

def _score_one_worker(resp: str, task: TaskSpec, seed: int, cfg: RewardConfig) -> RewardBreakdown:
    return score_candidate(resp, task, step_seed=seed, cfg=cfg, split="train")


def _probe_t1_worker(
    resp: str,
    task: TaskSpec,
    seed: int,
    cfg: RewardConfig,
    drop_sig: bool = False,
) -> RewardBreakdown:
    """Generate authentic binary-only Turn-1 CEGAR diagnostic feedback.

    - Signature-guided (`drop_sig=False`): 48-input blind binary-dictionary probe (`split="cegar_probe"`).
    - Zero-signature (`drop_sig=True`): 100% leak-free `score_candidate_nosig_binary_only(...)`.
    """
    if drop_sig:
        return score_candidate_nosig_binary_only(resp, task, step_seed=seed, cfg=cfg)
    return score_candidate(resp, task, step_seed=seed, cfg=cfg, split="cegar_probe")


def _score_group_worker(
    resps: list[str],
    task: TaskSpec,
    seed: int,
    cfg: RewardConfig,
    enforce_same_tu_sig: Optional[bool] = None,
) -> list[RewardBreakdown]:
    if enforce_same_tu_sig is not None and enforce_same_tu_sig != cfg.enforce_same_tu_sig:
        cfg = replace(cfg, enforce_same_tu_sig=enforce_same_tu_sig)
    return score_group(resps, task, step_seed=seed, cfg=cfg, split="train")


def _make_gspo_datums(
    prompt: types.ModelInput,
    toks_g: list[list[int]],
    lps_g: list[list[float]],
    sids_g: list[str],
    advs: list[float],
    loss_fn: str,
) -> list[types.Datum]:
    out: list[types.Datum] = []
    if max(abs(a) for a in advs) < 1e-6:
        return out
    for toks, lps, adv, sid in zip(toks_g, lps_g, advs, sids_g):
        if len(toks) < 2:
            continue
        ob_len = prompt.length - 1
        mi = prompt.append(types.EncodedTextChunk(tokens=toks[:-1]))
        tgt = [0] * ob_len + toks
        plp = [0.0] * ob_len + lps
        padv = [0.0] * ob_len + [adv] * (mi.length - ob_len)
        loss_fn_inputs: dict[str, Any] = {
            "target_tokens": TensorData.from_torch(torch.tensor(tgt)),
            "logprobs": TensorData.from_torch(torch.tensor(plp, dtype=torch.float32)),
            "advantages": TensorData.from_torch(torch.tensor(padv, dtype=torch.float32)),
        }
        if loss_fn == "gspo":
            ratio_mask = [0.0] * ob_len + [1.0] * len(toks)
            loss_fn_inputs["sequence_ratio_mask"] = TensorData.from_torch(
                torch.tensor(ratio_mask, dtype=torch.float32)
            )
        d = types.Datum(model_input=mi, loss_fn_inputs=loss_fn_inputs)
        if loss_fn == "stable_reinforce":
            d = with_sampled_provenance(d, prompt.length, len(toks), sid)
        out.append(d)
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Joint Turn-1 + Turn-2 Binary-Oracle CEGAR-RL trainer")
    ap.add_argument("--run_name", type=str, default="cegar_rl_v2_joint")
    ap.add_argument("--train_jsonl", type=str, default=str(repo_root / "datasets_built/train_rl_v2.jsonl"))
    ap.add_argument("--dev_jsonl", type=str, default=str(repo_root / "datasets_built/dev_rl.jsonl"))
    ap.add_argument(
        "--init_checkpoint",
        "--warm_start_state",
        dest="init_checkpoint",
        type=str,
        default="",
        help="Optional Tinker state checkpoint to warm-start from",
    )
    ap.add_argument("--model_id", type=str, default=DEFAULT_PAID_MODEL_ID)
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--thinking_mode", action="store_true")
    ap.add_argument("--v9_fidelity", action="store_true")
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs"))
    ap.add_argument("--loss_fn", type=str, default="gspo", choices=["gspo", "stable_reinforce"])
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--cosine_lr", action="store_true")
    ap.add_argument("--t1_batch_size", type=int, default=8, help="Interleaved Turn-1 GSPO prompts per step (0=pure Turn-2)")
    ap.add_argument("--batch_size", type=int, default=10, help="Turn-2 CEGAR repair prompts per step")
    ap.add_argument("--group_size", type=int, default=6)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--max_tokens", type=int, default=800, help="Max generation tokens for Turn-1 and dev eval")
    ap.add_argument("--cegar_max_tokens", type=int, default=None, help="Max generation tokens for Turn-2 CEGAR repair (defaults to --max_tokens)")
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_subset", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=123)
    # v3 mixed-prompt & zero-signature training flags (defaults preserve exact v2 behavior)
    ap.add_argument("--nosig_prob", type=float, default=0.0, help="Per-task probability of zero-signature mode (uses binary-only nosig probe + enforce_same_tu_sig=True)")
    ap.add_argument("--rodata_drop_prob", type=float, default=0.0, help="Per-task probability of omitting .rodata constants from the prompt")
    ap.add_argument("--param_regs_prob", type=float, default=1.0, help="Per-task probability of including ABI param_regs when present")
    ap.add_argument("--asm_prob", type=float, default=0.0, help="Per-task probability of including stripped disassembly snippet when present")
    ap.add_argument("--hf_dialect_prob", type=float, default=0.0, help="Per-task probability of HF decompile-eval Ghidra dialect augmentation")
    ap.add_argument("--firmware_mode_prob", type=float, default=0.0, help="Per-task probability of firmware-mode prompt")
    ap.add_argument("--firmware_dev_jsonl", type=str, default="", help="Optional held-out firmware dev JSONL for combined selection")
    ap.add_argument("--firmware_batch_frac", type=float, default=0.0, help="Guaranteed fraction of firmware tasks in Turn-1 and CEGAR mining batches")
    ap.add_argument("--kl_coef", type=float, default=0.02, help="Frozen KL anchor weight to initial weights")
    ap.add_argument("--truncation_penalty", type=float, default=0.20, help="Reward penalty when thinking does not finish cleanly")
    ap.add_argument("--dev_nosig_eval", action="store_true", help="Also evaluate dev split in zero-signature mode (enforce_same_tu_sig=True) and track combined score")
    ap.add_argument("--save_best_state", action="store_true", help="Save Tinker optimizer/weights state alongside best sampler checkpoint")
    args = ap.parse_args()
    ensure_tinker_key()
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    train_rows = load_jsonl(args.train_jsonl)
    dev_rows = load_jsonl(args.dev_jsonl)
    train_items: list[tuple[dict[str, Any], TaskSpec]] = []
    for r in train_rows:
        ts = row_to_task_spec(r)
        if ts is not None:
            if not ts.rodata and r.get("rodata"):
                ts.rodata = dict(r["rodata"])
            train_items.append((r, ts))
    dev_items: list[tuple[dict[str, Any], TaskSpec]] = []
    for r in dev_rows[: args.eval_subset]:
        ts = row_to_task_spec(r)
        if ts is not None:
            if not ts.rodata and r.get("rodata"):
                ts.rodata = dict(r["rodata"])
            dev_items.append((r, ts))
    fw_dev_items: list[tuple[dict[str, Any], TaskSpec]] = []
    if args.firmware_dev_jsonl and Path(args.firmware_dev_jsonl).exists():
        for r in load_jsonl(args.firmware_dev_jsonl)[: args.eval_subset]:
            ts = row_to_task_spec(r)
            if ts is not None:
                if not ts.rodata and r.get("rodata"):
                    ts.rodata = dict(r["rodata"])
                fw_dev_items.append((r, ts))
    fw_train_items = [
        x for x in train_items
        if str(x[0].get("source_slice") or "").startswith("firmware_v9") or bool(x[0].get("mock_impl_c"))
    ]
    non_fw_train_items = [
        x for x in train_items
        if not (str(x[0].get("source_slice") or "").startswith("firmware_v9") or bool(x[0].get("mock_impl_c")))
    ]
    print(f"[{args.run_name}] Loaded {len(train_items)} train ({len(fw_train_items)} fw), {len(dev_items)} dev, {len(fw_dev_items)} fw_dev", flush=True)

    def _sample_stratified(k_n: int) -> list[tuple[dict[str, Any], TaskSpec]]:
        if args.firmware_batch_frac > 0.0 and fw_train_items and non_fw_train_items:
            n_fw = min(len(fw_train_items), max(1, int(round(k_n * args.firmware_batch_frac))))
            n_st = min(len(non_fw_train_items), max(0, k_n - n_fw))
            out = rng.sample(fw_train_items, k=n_fw) + rng.sample(non_fw_train_items, k=n_st)
            rng.shuffle(out)
            return out
        return rng.sample(train_items, k=min(k_n, len(train_items)))

    mix_cfg = PromptMixConfig(
        nosig_prob=args.nosig_prob,
        rodata_drop_prob=args.rodata_drop_prob,
        param_regs_prob=args.param_regs_prob,
        asm_prob=args.asm_prob,
        hf_dialect_prob=args.hf_dialect_prob,
        firmware_mode_prob=args.firmware_mode_prob,
    )
    dev_include_pregs = args.param_regs_prob > 0.0
    dev_include_asm = args.asm_prob > 0.0
    cegar_max_tokens = (
        args.cegar_max_tokens
        if (args.cegar_max_tokens is not None and args.cegar_max_tokens > 0)
        else args.max_tokens
    )

    tok_hf = "thinkingmachines/Inkling-2-Small" if "Inkling-2-Small" in args.model_id else BASE_HF_ID
    tokenizer = get_tokenizer(tok_hf)
    renderer = TmlV0Renderer(tokenizer)
    sc = tinker.ServiceClient()
    tc = create_paid_training_client(
        sc,
        model_id=args.model_id,
        init_checkpoint=args.init_checkpoint,
        lora_rank=args.lora_rank,
    )
    direct_mode = not args.thinking_mode

    sp_probe = types.SamplingParams(max_tokens=args.max_tokens, temperature=0.85, stop=renderer.get_stop_sequences())
    sp_t1_grp = types.SamplingParams(max_tokens=args.max_tokens, temperature=0.85 if args.thinking_mode else 1.0, stop=renderer.get_stop_sequences())
    sp_t2_grp = types.SamplingParams(max_tokens=cegar_max_tokens, temperature=0.85 if args.thinking_mode else 1.0, stop=renderer.get_stop_sequences())
    cfg = RewardConfig(
        n_fuzz_inputs=14,
        n_fresh_inputs=14,
        use_fidelity_gate=args.v9_fidelity,
        callee_drop_hard_fail=args.v9_fidelity,
        exact_match_bonus=0.18 if args.v9_fidelity else 0.0,
        behaviour_weight=0.55 if args.v9_fidelity else 0.70,
        readability_weight=0.17 if args.v9_fidelity else 0.20,
        asan_normal_crash_penalty=0.15 if args.v9_fidelity else 0.0,
        strict_artifact_decay=args.v9_fidelity,
        graded_same_tu_sig=args.v9_fidelity,
    )
    strict_eval_cfg = RewardConfig(
        n_fuzz_inputs=16,
        n_fresh_inputs=16,
        use_fidelity_gate=args.v9_fidelity,
        callee_drop_hard_fail=args.v9_fidelity,
        exact_match_bonus=0.18 if args.v9_fidelity else 0.0,
        behaviour_weight=0.55 if args.v9_fidelity else 0.70,
        readability_weight=0.17 if args.v9_fidelity else 0.20,
        asan_normal_crash_penalty=0.15 if args.v9_fidelity else 0.0,
        strict_artifact_decay=args.v9_fidelity,
    )
    rng = random.Random(args.seed)
    metrics_path = run_dir / "metrics.jsonl"
    ckpts_path = run_dir / "checkpoints.json"
    ckpts_log: list[dict[str, Any]] = []
    best_dev_score = -1.0
    best_sampler_path = ""
    ref_kl_client: Any = None
    if args.kl_coef > 0.0:
        ref_kl_client = tc.save_weights_and_get_sampling_client(record_stability_info=False).result()
        print(f"[{args.run_name}] Using initial weights as frozen KL anchor (kl_coef={args.kl_coef})", flush=True)

    pool = ProcessPoolExecutor(max_workers=args.workers)
    try:
        for step in range(1, args.max_steps + 1):
            t0 = time.perf_counter()
            sampler = tc.save_weights_and_get_sampling_client(
                record_stability_info=(args.loss_fn == "stable_reinforce")
            ).result()
            datums: list[types.Datum] = []
            t1_grp_rewards: list[float] = []
            t1_grp_metas: list[PromptMixMeta] = []

            # A. Interleaved Turn-1 GSPO groups (prevents Turn-1 drift while keeping high readability & match!)
            # A + B1: Build Turn-1 GSPO prompts AND CEGAR mining prompts and fire BOTH waves in parallel!
            t1_batch = _sample_stratified(args.t1_batch_size) if args.t1_batch_size > 0 else []
            t1_g_prompts = []
            for row, task in t1_batch:
                msgs, meta = build_mixed_cleanup_messages(
                    row, task, mix_cfg, seed=args.seed, step=step, tag="t1"
                )
                t1_grp_metas.append(meta)
                t1_g_prompts.append(build_inkling_prompt(renderer, msgs, effort=args.effort, direct_mode=direct_mode))

            cand_batch = _sample_stratified(args.batch_size * 3)
            t1_msgs = []
            t1_prompts = []
            t1_metas: list[PromptMixMeta] = []
            for row, task in cand_batch:
                msgs, meta = build_mixed_cleanup_messages(
                    row, task, mix_cfg, seed=args.seed, step=step, tag="cegar"
                )
                t1_msgs.append(msgs)
                t1_metas.append(meta)
                t1_prompts.append(build_inkling_prompt(renderer, msgs, effort=args.effort, direct_mode=direct_mode))

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as wave_ex:
                f_t1g = (
                    wave_ex.submit(
                        sample_batch_resilient,
                        sampler, t1_g_prompts,
                        num_samples=args.group_size, sampling_params=sp_t1_grp,
                        max_inflight=24, timeout_s=300.0 if args.thinking_mode else 120.0,
                    )
                    if t1_g_prompts else None
                )
                f_mine = wave_ex.submit(
                    sample_batch_resilient,
                    sampler, t1_prompts,
                    num_samples=1, sampling_params=sp_probe,
                    max_inflight=32, timeout_s=300.0 if args.thinking_mode else 90.0,
                )
                t1_resps = f_mine.result()
                t1_vfuts = []
                for sr, msgs, (_, task), meta in zip(t1_resps, t1_msgs, cand_batch, t1_metas):
                    if sr is None or not sr.sequences:
                        continue
                    txt1, fin1, _, _ = decode_inkling_with_meta(
                        renderer, tokenizer, sr.sequences[0].tokens, direct_mode=direct_mode
                    )
                    if not fin1:
                        continue
                    t1_vfuts.append(
                        (
                            pool.submit(_probe_t1_worker, txt1, task, args.seed * 1000 + step, cfg, meta.drop_sig),
                            msgs,
                            txt1,
                            task,
                            meta,
                        )
                    )
                t1_g_resps = f_t1g.result() if f_t1g is not None else []

            t1_g_jobs = []
            for sr, p1, (_, task), meta in zip(t1_g_resps, t1_g_prompts, t1_batch, t1_grp_metas):
                if sr is None:
                    continue
                toks_g = [s.tokens for s in sr.sequences]
                lps_g = [s.logprobs or [0.0] * len(s.tokens) for s in sr.sequences]
                sids_g = [s.sequence_id for s in sr.sequences]
                dec_meta = [decode_inkling_with_meta(renderer, tokenizer, s.tokens, direct_mode=direct_mode) for s in sr.sequences]
                txts_g = [x[0] for x in dec_meta]
                fins_g = [x[1] for x in dec_meta]
                t1_g_jobs.append(
                    (
                        pool.submit(_score_group_worker, txts_g, task, args.seed * 2000 + step, cfg, meta.drop_sig),
                        p1, toks_g, lps_g, sids_g, fins_g,
                    )
                )

            repair_targets: list[tuple[list[dict[str, str]], str, RewardBreakdown, TaskSpec, PromptMixMeta]] = []
            t1_rewards: list[float] = []
            for vf, msgs, txt1, task, meta in t1_vfuts:
                rb1 = vf.result()
                t1_rewards.append(rb1.total_reward)
                if (not rb1.all_match) and rb1.counterexample_desc and len(repair_targets) < args.batch_size:
                    repair_targets.append((msgs, txt1, rb1, task, meta))

            t2_prompts = [
                build_inkling_prompt(
                    renderer,
                    build_cegar_repair_messages(msgs, txt1, rb1.counterexample_desc),
                    effort=args.effort,
                    direct_mode=direct_mode,
                )
                for msgs, txt1, rb1, _, _ in repair_targets
            ]
            t2_resps = (
                sample_batch_resilient(
                    sampler, t2_prompts, num_samples=args.group_size, sampling_params=sp_t2_grp,
                    max_inflight=24, timeout_s=300.0 if args.thinking_mode else 120.0,
                )
                if t2_prompts
                else []
            )

            # Harvest Turn-1 GSPO jobs (already ran on CPU while Turn-2 was sampling on Tinker!)
            for vf, p1, toks_g, lps_g, sids_g, fins_g in t1_g_jobs:
                rbs1 = vf.result()
                rews = [
                    r.total_reward - (args.truncation_penalty if (not fin and args.thinking_mode) else 0.0)
                    for r, fin in zip(rbs1, fins_g)
                ]
                t1_grp_rewards.extend(rews)
                mr = sum(rews) / len(rews)
                advs = [r - mr for r in rews]
                datums.extend(_make_gspo_datums(p1, toks_g, lps_g, sids_g, advs, args.loss_fn))
            t2_jobs = []
            for sr, p2, (_, _, rb1, task, meta) in zip(t2_resps, t2_prompts, repair_targets):
                if sr is None:
                    continue
                toks_g = [s.tokens for s in sr.sequences]
                lps_g = [s.logprobs or [0.0] * len(s.tokens) for s in sr.sequences]
                sids_g = [s.sequence_id for s in sr.sequences]
                dec_meta = [decode_inkling_with_meta(renderer, tokenizer, s.tokens, direct_mode=direct_mode) for s in sr.sequences]
                txts_g = [x[0] for x in dec_meta]
                fins_g = [x[1] for x in dec_meta]
                t2_jobs.append(
                    (
                        pool.submit(_score_group_worker, txts_g, task, args.seed * 1000 + step, cfg, meta.drop_sig),
                        p2, toks_g, lps_g, sids_g, fins_g, rb1, meta,
                    )
                )

            t2_rewards: list[float] = []
            t2_fixed = 0
            t2_total = 0
            t2_nosig_fixed = 0
            t2_nosig_total = 0
            t2_sig_fixed = 0
            t2_sig_total = 0
            for vf, p2, toks_g, lps_g, sids_g, fins_g, rb1, meta in t2_jobs:
                rbs2 = vf.result()
                shaped = []
                for rb2, fin2 in zip(rbs2, fins_g):
                    pen = args.truncation_penalty if (not fin2 and args.thinking_mode) else 0.0
                    delta = rb2.total_reward - rb1.total_reward
                    shaped.append(rb2.total_reward + 0.35 * delta - pen)
                    t2_rewards.append(rb2.total_reward)
                    t2_total += 1
                    if rb2.all_match:
                        t2_fixed += 1
                    if meta.drop_sig:
                        t2_nosig_total += 1
                        if rb2.all_match:
                            t2_nosig_fixed += 1
                    else:
                        t2_sig_total += 1
                        if rb2.all_match:
                            t2_sig_fixed += 1
                mean_s = sum(shaped) / len(shaped)
                advs = [x - mean_s for x in shaped]
                datums.extend(_make_gspo_datums(p2, toks_g, lps_g, sids_g, advs, args.loss_fn))

            cur_lr = args.lr
            if args.cosine_lr and args.max_steps > 1:
                prog = (step - 1) / max(args.max_steps - 1, 1)
                cur_lr = args.lr * (0.2 + 0.4 * (1.0 + math.cos(math.pi * prog)))
            adam = types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8)

            if ref_kl_client is not None and datums:
                ref_lps = _compute_ref_logprobs_batch(ref_kl_client, datums, max_inflight=64)
                apply_kl_anchor_to_datums(datums, ref_lps, kl_coef=args.kl_coef)

            if datums:
                tc.forward_backward(datums, loss_fn=args.loss_fn).result()
                tc.optim_step(adam).result()
            rec: dict[str, Any] = {
                "step": step,
                "lr": round(cur_lr, 8),
                "t1_grp_reward": round(sum(t1_grp_rewards) / max(len(t1_grp_rewards), 1), 4),
                "t1_probe_reward": round(sum(t1_rewards) / max(len(t1_rewards), 1), 4),
                "n_repair_targets": len(repair_targets),
                "n_repair_targets_nosig": sum(1 for _, _, _, _, m in repair_targets if m.drop_sig),
                "t2_mean_reward": round(sum(t2_rewards) / max(len(t2_rewards), 1), 4),
                "t2_recovery_rate": round(t2_fixed / max(t2_total, 1), 4),
                "n_datums": len(datums),
                "step_s": round(time.perf_counter() - t0, 1),
            }
            if t1_grp_metas:
                rec["t1_grp_nosig_frac"] = round(sum(1 for m in t1_grp_metas if m.drop_sig) / len(t1_grp_metas), 3)
            if t2_nosig_total > 0:
                rec["t2_nosig_recovery_rate"] = round(t2_nosig_fixed / t2_nosig_total, 4)
            if t2_sig_total > 0 and t2_nosig_total > 0:
                rec["t2_sig_recovery_rate"] = round(t2_sig_fixed / t2_sig_total, 4)

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
                eval_sc = tc.save_weights_and_get_sampling_client(record_stability_info=False).result()
                dev_m, dev_score = run_dev_eval_suite(
                    eval_sc,
                    renderer,
                    tokenizer,
                    dev_items,
                    pool,
                    effort=args.effort,
                    direct_mode=direct_mode,
                    max_tokens=args.max_tokens,
                    eval_cfg=strict_eval_cfg,
                    dev_nosig_eval=args.dev_nosig_eval,
                    firmware_dev_items=fw_dev_items or None,
                    include_param_regs=dev_include_pregs,
                    include_asm=dev_include_asm,
                )
                rec.update(dev_m)
                if dev_score > best_dev_score:
                    best_dev_score = dev_score
                    sv_b = tc.save_weights_for_sampler(name=f"{args.run_name}_best_s{step:04d}", ttl_seconds=None).result()
                    best_sampler_path = sv_b.path
                    st_b_path = ""
                    if args.save_best_state:
                        st_b_path = tc.save_state(name=f"{args.run_name}_best_state_s{step:04d}", ttl_seconds=604800).result().path
                    ckpt_entry: dict[str, Any] = {
                        "step": step,
                        "kind": "best_sampler",
                        "path": sv_b.path,
                        "state_path": st_b_path,
                        "dev_reward": dev_m["dev/reward"],
                        "dev_all_match": dev_m["dev/all_match_rate"],
                        "selection_score": dev_score,
                    }
                    if "dev_nosig/reward" in dev_m:
                        ckpt_entry["dev_nosig_reward"] = dev_m["dev_nosig/reward"]
                        ckpt_entry["dev_nosig_all_match"] = dev_m["dev_nosig/all_match_rate"]
                    if "dev_fw/reward" in dev_m:
                        ckpt_entry["dev_fw_reward"] = dev_m["dev_fw/reward"]
                        ckpt_entry["dev_fw_all_match"] = dev_m["dev_fw/all_match_rate"]
                        ckpt_entry["dev_fw_phantom_bug_rate"] = dev_m["dev_fw/phantom_bug_rate"]
                    ckpts_log.append(ckpt_entry)
                    ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")
                    print(f"  [NEW BEST @ step {step}] score={dev_score:.4f} path={sv_b.path}", flush=True)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(f"[{args.run_name}] step {step:02d}/{args.max_steps} | {json.dumps(rec)}", flush=True)

        sv = tc.save_weights_for_sampler(name=f"{args.run_name}_final", ttl_seconds=None).result()
        st = tc.save_state(name=f"{args.run_name}_final_state", ttl_seconds=604800).result()
        ckpts_log.append({"step": args.max_steps, "kind": "final", "path": sv.path, "state_path": st.path, "best_sampler_path": best_sampler_path})
        ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")
        print(f"[{args.run_name}] DONE! final={sv.path} best={best_sampler_path} state={st.path}")
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

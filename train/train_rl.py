"""Tinker RLVR / GRPO trainer for Behaviour-Verified Decompiler Cleanup (Inkling-2-Mini:free).

Features:
- Supports stable_reinforce (with provenance spans), gspo (sequence-level MoE-safe ratios), cispo, importance_sampling
- Pipelined async Tinker sampling overlapped with 4-core ProcessPoolExecutor verification in /dev/shm
- Optional curriculum (O0/O1 -> O0..O3)
- Periodic Adversarial Differential Fuzzing (hard-negative counterexample mining into corpus_train)
- Periodic Held-Out Dev Oracle evaluation (live train-vs-eval reward-hacking gap tracking)
- Full CLI toggles for all ablations (readability, sanitizers, fresh seeds, anti-invention, crash parity, effort)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional

import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook import renderers
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from decomp_verify.harness import (
    OUTCOME_OK,
    compile_and_run_single,
    generate_seeded_inputs,
    outputs_match,
)
from decomp_verify.r2i import compute_r2i
from decomp_verify.reward import RewardBreakdown, RewardConfig, TaskSpec, score_candidate, score_group
from decomp_verify.signatures import extract_c_code
from train.prompts import apply_ghidra_dialect_augmentation, build_cleanup_messages
from train.task_io import load_jsonl, row_to_task_spec
from train.tinker_utils import (
    BASE_HF_ID,
    FREE_MODEL_ID,
    build_inkling_prompt,
    decode_inkling_response,
    ensure_tinker_key,
    sample_batch_resilient,
)


def with_sampled_provenance(
    datum: types.Datum, prompt_length: int, num_sampled: int, sequence_id: str
) -> types.Datum:
    """Attach sequence provenance required by Tinker's stable_reinforce loss."""
    return datum.with_provenance(
        model_input=[
            types.PromptProvenanceSpan(sequence_id=sequence_id, length=prompt_length),
            types.SampledProvenanceSpan(sequence_id=sequence_id, length=num_sampled - 1),
        ],
        loss_fn_inputs=[
            types.PromptProvenanceSpan(sequence_id=sequence_id, length=prompt_length - 1),
            types.SampledProvenanceSpan(sequence_id=sequence_id, length=num_sampled),
        ],
    )


@dataclass(frozen=True)
class PromptMixConfig:
    """v3 mixed-prompt view sampling probabilities (all defaults reproduce v2 behavior)."""
    nosig_prob: float = 0.0
    rodata_drop_prob: float = 0.0
    param_regs_prob: float = 1.0
    asm_prob: float = 0.0
    hf_dialect_prob: float = 0.0


@dataclass(frozen=True)
class PromptMixMeta:
    drop_sig: bool
    drop_rodata: bool
    include_param_regs: bool
    include_asm: bool
    apply_hf_dialect: bool


def build_mixed_cleanup_messages(
    row: dict[str, Any],
    task: TaskSpec,
    mix_cfg: PromptMixConfig,
    *,
    seed: int,
    step: int,
    tag: str = "train",
) -> tuple[list[dict[str, str]], PromptMixMeta]:
    """Deterministically build v3 cleanup messages per (seed, step, tag, task_id).

    Because the Bernoulli draws depend solely on `(seed, step, tag, task_id)`, all `G`
    rollouts in a GSPO group share the exact same prompt and reward signature policy.
    """
    digest = hashlib.sha256(f"{seed}:{step}:{tag}:{task.task_id}".encode("utf-8")).digest()
    task_rng = random.Random(int.from_bytes(digest[:8], "big"))

    drop_sig = task_rng.random() < mix_cfg.nosig_prob
    drop_rodata = task_rng.random() < mix_cfg.rodata_drop_prob
    include_param_regs = task_rng.random() < mix_cfg.param_regs_prob
    include_asm = task_rng.random() < mix_cfg.asm_prob
    apply_hf_dialect = task_rng.random() < mix_cfg.hf_dialect_prob

    func_name = row.get("func_name") or task.func_name
    ghidra_pseudo = row["ghidra_pseudo"]
    if apply_hf_dialect:
        ghidra_pseudo = apply_ghidra_dialect_augmentation(ghidra_pseudo, func_name, task_rng)

    target_sig = None if drop_sig else (row.get("sig_proto") or task.signature.c_prototype(task.func_name))
    target_func_name = func_name if drop_sig else None
    rodata = None if drop_rodata else row.get("rodata")
    param_regs = row.get("param_regs") if include_param_regs else None
    asm_snippet = (row.get("asm") or row.get("asm_snippet")) if include_asm else None

    msgs = build_cleanup_messages(
        ghidra_pseudo,
        target_signature=target_sig,
        extra_deps=row.get("extra_deps", ""),
        rodata=rodata,
        stack_layout=row.get("stack_layout"),
        arch=row.get("arch"),
        asm_snippet=asm_snippet,
        param_regs=param_regs,
        target_func_name=target_func_name,
    )
    meta = PromptMixMeta(
        drop_sig=drop_sig,
        drop_rodata=drop_rodata,
        include_param_regs=include_param_regs,
        include_asm=include_asm,
        apply_hf_dialect=apply_hf_dialect,
    )
    return msgs, meta


def _score_group_worker(
    responses: list[str],
    task: TaskSpec,
    step_seed: int,
    cfg: RewardConfig,
    enforce_same_tu_sig: Optional[bool] = None,
) -> list[RewardBreakdown]:
    if enforce_same_tu_sig is not None and enforce_same_tu_sig != cfg.enforce_same_tu_sig:
        cfg = replace(cfg, enforce_same_tu_sig=enforce_same_tu_sig)
    return score_group(responses, task, step_seed=step_seed, cfg=cfg, split="train")


def _score_eval_worker(
    response: str,
    task: TaskSpec,
    step_seed: int,
    cfg: RewardConfig,
    enforce_same_tu_sig: Optional[bool] = None,
) -> tuple[RewardBreakdown, float]:
    if enforce_same_tu_sig is not None and enforce_same_tu_sig != cfg.enforce_same_tu_sig:
        cfg = replace(cfg, enforce_same_tu_sig=enforce_same_tu_sig)
    rb = score_candidate(response, task, step_seed=step_seed, cfg=cfg, split="eval")
    cand_code = extract_c_code(response, target_name=task.func_name)
    r2i_val = compute_r2i(cand_code).r2i if rb.compiled else 0.0
    return rb, r2i_val


def _adv_diff_fuzz_worker(
    cand_code: str,
    task: TaskSpec,
    round_seed: int,
) -> list[bytes]:
    """Mine fresh differential counterexamples where ref succeeds and cand diverges/crashes."""
    probe = generate_seeded_inputs(round_seed, n_inputs=48, include_boundaries=False)
    ref_r = compile_and_run_single(task.ref_code, task.signature, probe, extra_deps=task.extra_deps, sanitizers=True)
    if not ref_r.compiled or ref_r.outputs is None:
        return []
    cand_r = compile_and_run_single(cand_code, task.signature, probe, extra_deps=task.extra_deps, sanitizers=True)
    if not cand_r.compiled or cand_r.outputs is None:
        return []
    counterexamples: list[bytes] = []
    for inp, ro, co in zip(probe, ref_r.outputs, cand_r.outputs):
        if ro.outcome == OUTCOME_OK and not outputs_match(ro, co, crash_parity=False):
            counterexamples.append(inp)
            if len(counterexamples) >= 4:
                break
    return counterexamples


def run_dev_eval(
    sampling_client: Any,
    renderer: TmlV0Renderer,
    tokenizer: Any,
    dev_items: list[tuple[dict[str, Any], TaskSpec]],
    pool: ProcessPoolExecutor,
    *,
    effort: float,
    direct_mode: bool,
    max_tokens: int,
    eval_cfg: RewardConfig,
    seed: int = 9999,
    no_signature: bool = False,
    include_param_regs: bool = True,
    include_asm: bool = False,
    metric_prefix: str = "dev",
) -> dict[str, float]:
    """Greedy evaluation on strictly held-out dev split using disjoint corpus_eval + fresh eval seeds."""
    sampling_params = types.SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        stop=renderer.get_stop_sequences(),
    )
    prompts_dev = []
    for row, task in dev_items:
        func_name = row.get("func_name") or task.func_name
        target_sig = None if no_signature else (row.get("sig_proto") or task.signature.c_prototype(task.func_name))
        target_func_name = func_name if no_signature else None
        msgs = build_cleanup_messages(
            row["ghidra_pseudo"],
            target_signature=target_sig,
            extra_deps=row.get("extra_deps", ""),
            rodata=row.get("rodata"),
            stack_layout=row.get("stack_layout"),
            arch=row.get("arch"),
            asm_snippet=(row.get("asm") or row.get("asm_snippet")) if include_asm else None,
            param_regs=row.get("param_regs") if include_param_regs else None,
            target_func_name=target_func_name,
        )
        prompts_dev.append(build_inkling_prompt(renderer, msgs, effort=effort, direct_mode=direct_mode))

    resps_dev = sample_batch_resilient(
        sampling_client,
        prompts_dev,
        num_samples=1,
        sampling_params=sampling_params,
        max_inflight=16 if direct_mode else 8,
        timeout_s=90.0 if direct_mode else 240.0,
    )

    enforce_sig = True if no_signature else eval_cfg.enforce_same_tu_sig
    score_futs: list[Future] = []
    for sr, (_, task) in zip(resps_dev, dev_items):
        txt = decode_inkling_response(renderer, tokenizer, sr.sequences[0].tokens, direct_mode=direct_mode) if sr else ""
        score_futs.append(pool.submit(_score_eval_worker, txt, task, seed, eval_cfg, enforce_sig))

    rbs: list[RewardBreakdown] = []
    r2is: list[float] = []
    for sf in score_futs:
        rb, r2i_v = sf.result()
        rbs.append(rb)
        r2is.append(r2i_v)

    n = max(len(rbs), 1)
    compiled = [r for r in rbs if r.compiled]
    cp_tasks = [r for r in rbs if r.n_crash_cases > 0]
    pfx = metric_prefix
    return {
        f"{pfx}/n": len(rbs),
        f"{pfx}/reward": round(sum(r.total_reward for r in rbs) / n, 4),
        f"{pfx}/compile_rate": round(len(compiled) / n, 4),
        f"{pfx}/all_match_rate": round(sum(1 for r in rbs if r.all_match) / n, 4),
        f"{pfx}/mean_pass_rate": round(sum(r.pass_rate for r in rbs) / n, 4),
        f"{pfx}/mean_readability_gain": round(sum(r.readability_gain for r in compiled) / max(len(compiled), 1), 4),
        f"{pfx}/mean_r2i": round(sum(r2is) / max(len(compiled), 1), 2),
        f"{pfx}/mean_inventions": round(sum(r.n_inventions for r in compiled) / max(len(compiled), 1), 3),
        f"{pfx}/asan_crash_rate": round(sum(1 for r in compiled if r.n_cand_crashes > 0) / max(len(compiled), 1), 4),
        f"{pfx}/forbidden_rate": round(sum(1 for r in rbs if r.forbidden_reason is not None) / n, 4),
        f"{pfx}/crash_parity_rate": round(sum(r.crash_parity_rate for r in cp_tasks) / max(len(cp_tasks), 1), 4) if cp_tasks else 1.0,
    }


def run_dev_eval_suite(
    sampling_client: Any,
    renderer: TmlV0Renderer,
    tokenizer: Any,
    dev_items: list[tuple[dict[str, Any], TaskSpec]],
    pool: ProcessPoolExecutor,
    *,
    effort: float,
    direct_mode: bool,
    max_tokens: int,
    eval_cfg: RewardConfig,
    dev_nosig_eval: bool = False,
    include_param_regs: bool = True,
    include_asm: bool = False,
    seed: int = 9999,
) -> tuple[dict[str, float], float]:
    """Run signature-guided dev eval and (optionally) zero-signature dev eval with enforce_same_tu_sig=True."""
    dev_m = run_dev_eval(
        sampling_client,
        renderer,
        tokenizer,
        dev_items,
        pool,
        effort=effort,
        direct_mode=direct_mode,
        max_tokens=max_tokens,
        eval_cfg=eval_cfg,
        seed=seed,
        no_signature=False,
        include_param_regs=include_param_regs,
        include_asm=include_asm,
        metric_prefix="dev",
    )
    if not dev_nosig_eval:
        return dev_m, dev_m["dev/reward"]

    dev_nosig_m = run_dev_eval(
        sampling_client,
        renderer,
        tokenizer,
        dev_items,
        pool,
        effort=effort,
        direct_mode=direct_mode,
        max_tokens=max_tokens,
        eval_cfg=replace(eval_cfg, enforce_same_tu_sig=True),
        seed=seed,
        no_signature=True,
        include_param_regs=include_param_regs,
        include_asm=include_asm,
        metric_prefix="dev_nosig",
    )
    merged = {**dev_m, **dev_nosig_m}
    combined = round(0.5 * (dev_m["dev/reward"] + dev_nosig_m["dev_nosig/reward"]), 4)
    merged["dev/combined_reward"] = combined
    return merged, combined


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Tinker GRPO/StableReinforce RL trainer for decompiler cleanup")
    ap.add_argument("--run_name", type=str, required=True)
    ap.add_argument("--train_jsonl", type=str, default=str(repo_root / "datasets_built/train_rl.jsonl"))
    ap.add_argument("--dev_jsonl", type=str, default=str(repo_root / "datasets_built/dev_rl.jsonl"))
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs"))
    ap.add_argument("--model_id", type=str, default=FREE_MODEL_ID)
    ap.add_argument(
        "--init_checkpoint",
        "--warm_start_state",
        dest="init_checkpoint",
        type=str,
        default="",
        help="Optional Tinker state_path to warm-start from",
    )
    ap.add_argument("--loss_fn", type=str, default="stable_reinforce", choices=["stable_reinforce", "gspo", "cispo", "importance_sampling"])
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=100)
    ap.add_argument("--max_tokens", type=int, default=800)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--thinking_mode", action="store_true", help="Allow thinking tokens instead of direct-text prefill")
    ap.add_argument("--curriculum", action="store_true", help="O0/O1 for first 35%% of steps, then all O0..O3")
    ap.add_argument("--adv_fuzz_every", type=int, default=0, help="Run adversarial diff-fuzz mining every N steps (0=off)")
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--eval_subset", type=int, default=64)
    ap.add_argument("--save_every", type=int, default=25)
    ap.add_argument("--no_save_state", action="store_true", help="Skip saving 4.4GB optimizer state checkpoint at end (saves quota for ablations)")
    ap.add_argument("--cosine_lr", action="store_true", help="Cosine decay lr from --lr down to 0.2*lr over max_steps")
    ap.add_argument("--min_lr_ratio", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    # v3 mixed-prompt & zero-signature training flags (defaults preserve exact v2 behavior)
    ap.add_argument("--nosig_prob", type=float, default=0.0, help="Per-task probability of zero-signature mode (sets enforce_same_tu_sig=True)")
    ap.add_argument("--rodata_drop_prob", type=float, default=0.0, help="Per-task probability of omitting .rodata constants from the prompt")
    ap.add_argument("--param_regs_prob", type=float, default=1.0, help="Per-task probability of including ABI param_regs when present")
    ap.add_argument("--asm_prob", type=float, default=0.0, help="Per-task probability of including stripped disassembly snippet when present")
    ap.add_argument("--hf_dialect_prob", type=float, default=0.0, help="Per-task probability of HF decompile-eval Ghidra dialect augmentation")
    ap.add_argument("--dev_nosig_eval", action="store_true", help="Also evaluate dev split in zero-signature mode (enforce_same_tu_sig=True) and track combined score")
    # v4 Zero-Shot Thinking RL flags (defaults preserve exact v2/v3 behavior)
    ap.add_argument("--hard_boost", action="store_true", help="Upweight hard tasks (O2/O3, heap, 2D/out-ptr, Ghidra bitops, crash_parity, floats) 2x in sampling")
    ap.add_argument("--think_len_penalty", type=float, default=0.0, help="Gentle length tie-breaker deducted ONLY from passing thinking rollouts exceeding 2200 tokens (e.g. 0.06)")
    # Ablation switches
    ap.add_argument("--no_readability", action="store_true")
    ap.add_argument("--no_sanitizers", action="store_true")
    ap.add_argument("--no_fresh_seeds", action="store_true")
    ap.add_argument("--no_inventions", action="store_true")
    ap.add_argument("--no_crash_parity", action="store_true")
    args = ap.parse_args()

    ensure_tinker_key()
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    print(f"[{args.run_name}] Loading train={args.train_jsonl}, dev={args.dev_jsonl}")
    train_rows = load_jsonl(args.train_jsonl)
    dev_rows = load_jsonl(args.dev_jsonl)

    train_items: list[tuple[dict[str, Any], TaskSpec]] = []
    for r in train_rows:
        if args.no_crash_parity and r.get("source_slice") == "crash_parity":
            # Keep the functions as normal functions with crash_inputs stripped for ablation
            r = dict(r, crash_inputs_hex=[])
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

    print(f"[{args.run_name}] Loaded {len(train_items)} train tasks, {len(dev_items)} dev tasks")

    mix_cfg = PromptMixConfig(
        nosig_prob=args.nosig_prob,
        rodata_drop_prob=args.rodata_drop_prob,
        param_regs_prob=args.param_regs_prob,
        asm_prob=args.asm_prob,
        hf_dialect_prob=args.hf_dialect_prob,
    )
    dev_include_pregs = args.param_regs_prob > 0.0
    dev_include_asm = args.asm_prob > 0.0

    reward_cfg = RewardConfig(
        use_sanitizers=not args.no_sanitizers,
        use_fresh_seeds=not args.no_fresh_seeds,
        use_readability_term=not args.no_readability,
        use_invention_penalty=not args.no_inventions,
        n_fuzz_inputs=12,
        n_fresh_inputs=12 if not args.no_fresh_seeds else 0,
    )
    # Dev eval ALWAYS uses the FULL strict oracle (sanitizers ON + fresh seeds ON + inventions ON) so ablations are fairly audited!
    strict_eval_cfg = RewardConfig(
        use_sanitizers=True,
        use_fresh_seeds=True,
        use_readability_term=True,
        use_invention_penalty=True,
        n_fuzz_inputs=16,
        n_fresh_inputs=16,
    )

    tokenizer = get_tokenizer(BASE_HF_ID)
    renderer = TmlV0Renderer(tokenizer)

    service_client = tinker.ServiceClient()
    if args.init_checkpoint:
        print(f"[{args.run_name}] Initializing from checkpoint {args.init_checkpoint}")
        training_client = service_client.create_training_client_from_state(args.init_checkpoint).result()
    else:
        training_client = service_client.create_lora_training_client(
            base_model=args.model_id, rank=args.lora_rank
        ).result()

    adam_params = types.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, eps=1e-8)
    sampling_params = types.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stop=renderer.get_stop_sequences(),
    )

    rng = random.Random(args.seed)
    metrics_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.jsonl"
    ckpts_path = run_dir / "checkpoints.json"
    ckpts_log: list[dict[str, Any]] = []
    best_dev_score = -1.0
    best_sampler_path = ""

    direct_mode = not args.thinking_mode
    pool = ProcessPoolExecutor(max_workers=args.workers)
    try:
        # Step 0 baseline dev eval
        sampling_client = training_client.save_weights_and_get_sampling_client(
            record_stability_info=(args.loss_fn == "stable_reinforce")
        ).result()
        dev_m0, _ = run_dev_eval_suite(
            sampling_client,
            renderer,
            tokenizer,
            dev_items,
            pool,
            effort=args.effort,
            direct_mode=direct_mode,
            max_tokens=args.max_tokens,
            eval_cfg=strict_eval_cfg,
            dev_nosig_eval=args.dev_nosig_eval,
            include_param_regs=dev_include_pregs,
            include_asm=dev_include_asm,
        )
        print(f"[{args.run_name}] Step 0 dev: {json.dumps(dev_m0)}")
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": 0, **dev_m0}) + "\n")

        def _is_hard_task(item: tuple[dict[str, Any], TaskSpec]) -> bool:
            r, ts = item
            gh = r.get("ghidra_pseudo", "") or ""
            sp = r.get("sig_proto", "") or ""
            return (
                r.get("opt") in ("O2", "O3")
                or r.get("source_slice") in ("crash_parity", "realworld_cve", "v2_arm64_core", "train_struct", "train_rich_abi", "arm64_slice", "struct_slice", "rich_abi_slice")
                or any(k in gh for k in ("malloc", "calloc", "realloc", "CONCAT", "SUB", "ZEXT", "SEXT"))
                or "**" in sp
                or "float" in sp
                or "double" in sp
            )

        easy_pool = [it for it in train_items if it[0].get("opt") in ("O0", "O1")]
        full_pool = list(train_items)
        if args.hard_boost:
            hard_items = [it for it in train_items if _is_hard_task(it)]
            full_pool = train_items + hard_items
            print(f"[{args.run_name}] --hard_boost enabled: {len(hard_items)}/{len(train_items)} hard tasks upweighted 2x (pool={len(full_pool)})")
        curriculum_switch = int(args.max_steps * 0.35) if args.curriculum else 0

        for step in range(1, args.max_steps + 1):
            t_step = time.perf_counter()
            active_pool = easy_pool if (args.curriculum and step <= curriculum_switch and len(easy_pool) >= args.batch_size) else full_pool
            batch = rng.sample(active_pool, k=min(args.batch_size, len(active_pool)))

            if step > 1:
                sampling_client = training_client.save_weights_and_get_sampling_client(
                    record_stability_info=(args.loss_fn == "stable_reinforce")
                ).result()

            # 1. Sample batch with bounded concurrency (max_inflight=8), timeout & automatic retry
            t_samp0 = time.perf_counter()
            prompts_batch: list[types.ModelInput] = []
            metas_batch: list[PromptMixMeta] = []
            for row, task in batch:
                msgs, meta = build_mixed_cleanup_messages(
                    row, task, mix_cfg, seed=args.seed, step=step, tag="train"
                )
                metas_batch.append(meta)
                prompts_batch.append(build_inkling_prompt(renderer, msgs, effort=args.effort, direct_mode=direct_mode))

            resps_batch = sample_batch_resilient(
                sampling_client,
                prompts_batch,
                num_samples=args.group_size,
                sampling_params=sampling_params,
                max_inflight=8 if direct_mode else 4,
                timeout_s=120.0 if direct_mode else 240.0,
            )

            # 2. Dispatch verification across ProcessPoolExecutor (with per-task enforce_same_tu_sig=meta.drop_sig!)
            verify_jobs: list[tuple[Future, types.ModelInput, list[list[int]], list[list[float]], list[str], list[str], dict[str, Any], TaskSpec, PromptMixMeta]] = []
            for sr, prompt, (row, task), meta in zip(resps_batch, prompts_batch, batch, metas_batch):
                if sr is None:
                    continue
                toks_g: list[list[int]] = []
                lps_g: list[list[float]] = []
                sids_g: list[str] = []
                txts_g: list[str] = []
                for seq in sr.sequences:
                    toks_g.append(seq.tokens)
                    lps_g.append(seq.logprobs or [0.0] * len(seq.tokens))
                    sids_g.append(seq.sequence_id)
                    txts_g.append(decode_inkling_response(renderer, tokenizer, seq.tokens, direct_mode=direct_mode))
                v_fut = pool.submit(
                    _score_group_worker,
                    txts_g,
                    task,
                    args.seed * 10000 + step,
                    reward_cfg,
                    meta.drop_sig,
                )
                verify_jobs.append((v_fut, prompt, toks_g, lps_g, sids_g, txts_g, row, task, meta))
            sample_s = time.perf_counter() - t_samp0

            # 3. Gather verified rewards & build GRPO datums (skip degenerate zero-variance groups!)
            datums_D: list[types.Datum] = []
            all_rbs: list[RewardBreakdown] = []
            sig_rbs: list[RewardBreakdown] = []
            nosig_rbs: list[RewardBreakdown] = []
            degenerate_groups = 0
            total_gen_tokens = 0
            adv_candidates: list[tuple[str, TaskSpec]] = []

            for v_fut, prompt, toks_g, lps_g, sids_g, txts_g, row, task, meta in verify_jobs:
                rbs: list[RewardBreakdown] = v_fut.result()
                all_rbs.extend(rbs)
                if meta.drop_sig:
                    nosig_rbs.extend(rbs)
                else:
                    sig_rbs.extend(rbs)
                rewards_g = []
                for r, tok_seq in zip(rbs, toks_g):
                    rew = r.total_reward
                    if (not direct_mode) and args.think_len_penalty > 0.0 and r.all_match and len(tok_seq) > 2200:
                        excess = min(1.0, (len(tok_seq) - 2200) / max(args.max_tokens - 2200, 1000))
                        rew = max(0.0, rew - args.think_len_penalty * excess)
                    rewards_g.append(rew)
                mean_r = sum(rewards_g) / len(rewards_g)
                advantages_g = [r - mean_r for r in rewards_g]
                total_gen_tokens += sum(len(t) for t in toks_g)

                # Collect passing candidates for periodic adversarial diff-fuzz mining
                for txt, rb in zip(txts_g, rbs):
                    if rb.all_match and rb.compiled and len(adv_candidates) < 8:
                        adv_candidates.append((extract_c_code(txt, target_name=task.func_name), task))
                        break

                # Skip degenerate groups (all identical rewards => zero gradient!)
                if max(abs(a) for a in advantages_g) < 1e-6:
                    degenerate_groups += 1
                    continue

                for sampled_tokens, logprobs, advantage, seq_id in zip(toks_g, lps_g, advantages_g, sids_g):
                    if len(sampled_tokens) < 2:
                        continue
                    ob_len = prompt.length - 1
                    model_input = prompt.append(types.EncodedTextChunk(tokens=sampled_tokens[:-1]))
                    target_tokens = [0] * ob_len + sampled_tokens
                    padded_logprobs = [0.0] * ob_len + logprobs
                    padded_advantages = [0.0] * ob_len + [advantage] * (model_input.length - ob_len)
                    loss_fn_inputs: dict[str, Any] = {
                        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
                        "logprobs": TensorData.from_torch(torch.tensor(padded_logprobs, dtype=torch.float32)),
                        "advantages": TensorData.from_torch(torch.tensor(padded_advantages, dtype=torch.float32)),
                    }
                    if args.loss_fn == "gspo":
                        ratio_mask = [0.0] * ob_len + [1.0] * len(sampled_tokens)
                        loss_fn_inputs["sequence_ratio_mask"] = TensorData.from_torch(
                            torch.tensor(ratio_mask, dtype=torch.float32)
                        )
                    datum = types.Datum(model_input=model_input, loss_fn_inputs=loss_fn_inputs)
                    if args.loss_fn == "stable_reinforce":
                        datum = with_sampled_provenance(datum, prompt.length, len(sampled_tokens), seq_id)
                    datums_D.append(datum)

            # 4. Tinker backward + optimizer step (optional cosine LR schedule)
            t_opt0 = time.perf_counter()
            optim_metrics: dict[str, float] = {}
            cur_lr = args.lr
            if args.cosine_lr and args.max_steps > 1:
                prog = (step - 1) / max(args.max_steps - 1, 1)
                cur_lr = args.lr * (args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))
            step_adam = types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8)
            optim_metrics["optim/lr"] = round(cur_lr, 8)
            if datums_D:
                fb_fut = training_client.forward_backward(datums_D, loss_fn=args.loss_fn)
                opt_fut = training_client.optim_step(step_adam)
                fb_res = fb_fut.result()
                opt_res = opt_fut.result()
                if opt_res.metrics:
                    optim_metrics.update({f"optim/{k}": float(v) for k, v in opt_res.metrics.items() if isinstance(v, (int, float))})
                if fb_res.metrics:
                    optim_metrics.update({f"loss/{k}": float(v) for k, v in fb_res.metrics.items() if isinstance(v, (int, float))})
            opt_s = time.perf_counter() - t_opt0

            # 5. Optional Adversarial Differential Fuzzing Round (inject hard counterexamples into corpus_train!)
            adv_found = 0
            if args.adv_fuzz_every > 0 and step % args.adv_fuzz_every == 0 and adv_candidates:
                adv_futs = [
                    (pool.submit(_adv_diff_fuzz_worker, cc, tspec, args.seed * 100000 + step * 31 + idx), tspec)
                    for idx, (cc, tspec) in enumerate(adv_candidates)
                ]
                for af, tspec in adv_futs:
                    ces = af.result()
                    if ces:
                        # Prepend hard counterexamples so they are ALWAYS tested in corpus_train!
                        tspec.corpus_train = ces + tspec.corpus_train[:20]
                        adv_found += len(ces)

            # 6. Aggregate rich telemetry
            n_tot = max(len(all_rbs), 1)
            n_meta = max(len(metas_batch), 1)
            compiled = [r for r in all_rbs if r.compiled]
            cp_rbs = [r for r in all_rbs if r.n_crash_cases > 0]
            step_metrics: dict[str, Any] = {
                "step": step,
                "train/reward": round(sum(r.total_reward for r in all_rbs) / n_tot, 4),
                "train/compile_rate": round(len(compiled) / n_tot, 4),
                "train/all_match_rate": round(sum(1 for r in all_rbs if r.all_match) / n_tot, 4),
                "train/mean_pass_rate": round(sum(r.pass_rate for r in all_rbs) / n_tot, 4),
                "train/readability_gain": round(sum(r.readability_gain for r in compiled) / max(len(compiled), 1), 4),
                "train/mean_inventions": round(sum(r.n_inventions for r in compiled) / max(len(compiled), 1), 3),
                "train/asan_crash_rate": round(sum(1 for r in compiled if r.n_cand_crashes > 0) / max(len(compiled), 1), 4),
                "train/timeout_rate": round(sum(1 for r in compiled if r.n_cand_timeouts > 0) / max(len(compiled), 1), 4),
                "train/forbidden_rate": round(sum(1 for r in all_rbs if r.forbidden_reason is not None) / n_tot, 4),
                "train/mean_length_ratio": round(sum(r.length_ratio for r in all_rbs) / n_tot, 3),
                "train/mean_gen_tokens": round(total_gen_tokens / n_tot, 1),
                "train/degenerate_group_frac": round(degenerate_groups / max(len(batch), 1), 3),
                "train/n_datums": len(datums_D),
                "train/crash_parity_rate": round(sum(r.crash_parity_rate for r in cp_rbs) / max(len(cp_rbs), 1), 4) if cp_rbs else None,
                "train/adv_counterexamples": adv_found,
                "train/nosig_frac": round(sum(1 for m in metas_batch if m.drop_sig) / n_meta, 3),
                "train/rodata_drop_frac": round(sum(1 for m in metas_batch if m.drop_rodata) / n_meta, 3),
                "train/hf_dialect_frac": round(sum(1 for m in metas_batch if m.apply_hf_dialect) / n_meta, 3),
                "time/sample_s": round(sample_s, 2),
                "time/opt_s": round(opt_s, 2),
                "time/step_s": round(time.perf_counter() - t_step, 2),
                **optim_metrics,
            }
            if nosig_rbs:
                step_metrics["train/nosig_reward"] = round(sum(r.total_reward for r in nosig_rbs) / len(nosig_rbs), 4)
                step_metrics["train/nosig_all_match_rate"] = round(sum(1 for r in nosig_rbs if r.all_match) / len(nosig_rbs), 4)
            if sig_rbs and nosig_rbs:
                step_metrics["train/sig_reward"] = round(sum(r.total_reward for r in sig_rbs) / len(sig_rbs), 4)
                step_metrics["train/sig_all_match_rate"] = round(sum(1 for r in sig_rbs if r.all_match) / len(sig_rbs), 4)

            # 7. Periodic qualitative sample audit (read samples every 10 steps!)
            if verify_jobs and (step % 10 == 0 or step == 1):
                sample_rec = {
                    "step": step,
                    "task_id": verify_jobs[0][7].task_id,
                    "drop_sig": verify_jobs[0][8].drop_sig,
                    "ghidra_preview": verify_jobs[0][6]["ghidra_pseudo"][:500],
                    "best_candidate": max(
                        zip(verify_jobs[0][5], verify_jobs[0][0].result()), key=lambda x: x[1].total_reward
                    )[0][:800],
                    "rewards_group": [round(r.total_reward, 3) for r in verify_jobs[0][0].result()],
                }
                with samples_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(sample_rec) + "\n")

            # 8. Periodic held-out dev eval + checkpoint save
            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
                eval_sc = training_client.save_weights_and_get_sampling_client(record_stability_info=False).result()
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
                    include_param_regs=dev_include_pregs,
                    include_asm=dev_include_asm,
                )
                step_metrics.update(dev_m)
                if dev_score > best_dev_score:
                    best_dev_score = dev_score
                    sv = training_client.save_weights_for_sampler(
                        name=f"{args.run_name}_best_s{step:04d}", ttl_seconds=604800 if args.no_save_state else None
                    ).result()
                    best_sampler_path = sv.path
                    ckpt_entry: dict[str, Any] = {
                        "step": step,
                        "kind": "best_sampler",
                        "path": sv.path,
                        "dev_reward": dev_m["dev/reward"],
                        "dev_all_match": dev_m["dev/all_match_rate"],
                        "selection_score": dev_score,
                    }
                    if "dev_nosig/reward" in dev_m:
                        ckpt_entry["dev_nosig_reward"] = dev_m["dev_nosig/reward"]
                        ckpt_entry["dev_nosig_all_match"] = dev_m["dev_nosig/all_match_rate"]
                    ckpts_log.append(ckpt_entry)
                    ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")
                    nosig_note = (
                        f", dev_nosig_reward={dev_m['dev_nosig/reward']:.4f}, dev_nosig_match={dev_m['dev_nosig/all_match_rate']:.4f}"
                        if "dev_nosig/reward" in dev_m
                        else ""
                    )
                    print(
                        f"  [NEW BEST @ step {step}] score={dev_score:.4f}, dev_reward={dev_m['dev/reward']:.4f}, "
                        f"dev_all_match={dev_m['dev/all_match_rate']:.4f}{nosig_note}, path={sv.path}"
                    )

            if args.save_every > 0 and step % args.save_every == 0 and step < args.max_steps:
                sv = training_client.save_weights_for_sampler(
                    name=f"{args.run_name}_s{step:04d}", ttl_seconds=604800
                ).result()
                ckpts_log.append({"step": step, "kind": "periodic_sampler", "path": sv.path})
                ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(step_metrics) + "\n")

            print(
                f"[{args.run_name}] step {step:03d}/{args.max_steps} | "
                f"R={step_metrics['train/reward']:.3f} comp={step_metrics['train/compile_rate']:.2f} "
                f"match={step_metrics['train/all_match_rate']:.2f} read={step_metrics['train/readability_gain']:.2f} "
                f"inv={step_metrics['train/mean_inventions']:.2f} degen={step_metrics['train/degenerate_group_frac']:.2f} "
                f"({step_metrics['time/step_s']:.1f}s)"
                + (
                    f" | DEV R={step_metrics['dev/reward']:.3f} match={step_metrics['dev/all_match_rate']:.2f} R2I={step_metrics['dev/mean_r2i']:.1f}"
                    + (
                        f" | NOSIG R={step_metrics['dev_nosig/reward']:.3f} match={step_metrics['dev_nosig/all_match_rate']:.2f}"
                        if "dev_nosig/reward" in step_metrics
                        else ""
                    )
                    if "dev/reward" in step_metrics
                    else ""
                )
            )

        # Save final sampler checkpoint (+ optional optimizer state checkpoint for Stage-2 warm-start)
        sv_final = training_client.save_weights_for_sampler(
            name=f"{args.run_name}_final", ttl_seconds=604800 if args.no_save_state else None
        ).result()
        st_path = ""
        if not args.no_save_state:
            st_final = training_client.save_state(name=f"{args.run_name}_final_state", ttl_seconds=604800).result()
            st_path = st_final.path
        ckpts_log.append({
            "step": args.max_steps,
            "kind": "final",
            "path": sv_final.path,
            "state_path": st_path,
            "best_sampler_path": best_sampler_path,
        })
        ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")
        print(f"[{args.run_name}] DONE! final={sv_final.path}, state={st_path}, best={best_sampler_path}")
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

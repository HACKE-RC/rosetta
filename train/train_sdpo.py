"""Decomp-SDPO v9: Paid-Tinker Verifier-Guided Source-Privileged Top-K On-Policy Self-Distillation.

Combines SDFT (arXiv:2601.19897) and SDPO (arXiv:2601.20802) for firmware-grade neural decompilation:
1. Student (promoted onto Paid Tinker `thinkingmachines/Inkling-2-Mini:peft:262144`) sees ONLY the
   blind test-time prompt (`train/prompts.py`) and generates on-policy thinking + C rollouts.
2. Local `bwrap` ASan+UBSan+CrashParity+CallTrace+FidelityGate verifier grades every rollout.
3. Frozen self-teacher (`rl_v8_he_sota_s60_best_s0045`) scores every token via `topk_prompt_logprobs` (K=20):
   - Failing / fidelity-violating rollouts (`not (all_match and fidelity_passed)`): teacher sees
     privileged `ref_code` + exact signature + exact verifier/fidelity diagnostic (`weight=fail_weight`).
   - Dirty passing rollouts (`all_match and fidelity_passed` but `readability_gain < 0.80`):
     privileged teacher (`weight=dirty_pass_weight`).
   - Clean passing rollouts: UNPRIVILEGED frozen teacher (exact student prompt, zero forgetting anchor,
     `weight=clean_anchor_weight`).
4. Trains student with Top-K forward-KL `cross_entropy` over `(N, K)` soft targets, jointly monitoring
   `dev_rl_v4.jsonl` AND `dev_firmware_v9.jsonl` so checkpoint selection eliminates APE3 firmware
   hallucinations without any regression on existing benchmarks.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from decomp_verify.reward import RewardBreakdown, RewardConfig, TaskSpec, score_candidate
from train.task_io import load_jsonl, row_to_task_spec
from train.tinker_utils import (
    BASE_HF_ID,
    DEFAULT_PAID_MODEL_ID,
    V8_SOTA_SAMPLER,
    build_inkling_prompt,
    create_paid_training_client,
    decode_inkling_with_meta,
    ensure_tinker_key,
    get_sampling_client,
    sample_batch_resilient,
)
from train.train_rl import (
    PromptMixConfig,
    PromptMixMeta,
    _sample_weighted_indices,
    _select_group_effort,
    build_mixed_cleanup_messages,
    run_dev_eval_suite,
)


def compute_sdpo_v9_task_weight(row: dict[str, Any], *, firmware_focus: bool = True) -> float:
    """Firmware + aarch64 + large-function focused curriculum with standard-benchmark anchor."""
    opt = row.get("opt") or ""
    arch = row.get("arch") or ""
    sl = row.get("source_slice") or ""
    gh = row.get("ghidra_pseudo") or ""
    sp = row.get("sig_proto") or ""
    is_fw = sl.startswith("firmware_v9") or bool(row.get("mock_impl_c"))
    is_arm64 = arch == "aarch64"
    is_cp = sl == "crash_parity"
    is_o23 = opt in ("O2", "O3")

    if firmware_focus:
        if is_fw:
            w = 12.0
            if len(gh) >= 4000:
                w = 18.0
            elif is_arm64:
                w = 14.0
            if row.get("family") in ("stack_struct_alias", "large_firmware_handlers", "strided_struct_arrays", "ptr_scaling_parsers"):
                w *= 1.25
            return w
        if is_arm64 and is_cp:
            return 2.5
        if is_arm64 or is_cp:
            return 1.8
        if len(gh) >= 3000:
            return 2.2
        if is_o23 and ("malloc" in gh or "realloc" in gh or "**" in sp):
            return 1.2
        return 0.4

    # Balanced fallback
    if is_o23 and is_arm64:
        return 4.0
    if is_arm64 or is_cp:
        return 3.0
    return 1.0


def build_privileged_teacher_messages(
    student_msgs: list[dict[str, str]],
    row: dict[str, Any],
    task: TaskSpec,
    *,
    failure_diag: str = "",
    unfinished_thinking: bool = False,
) -> list[dict[str, str]]:
    """Append privileged training-only ground-truth C & verifier diagnostic to teacher prompt.

    NEVER modifies `student_msgs` in place; NEVER used on dev or eval splits.
    """
    teacher_msgs = copy.deepcopy(student_msgs)
    sig_proto = row.get("sig_proto") or task.signature.c_prototype(task.func_name)
    priv_parts = [
        "\n\n---\n[Privileged Reference Demonstration — Training Teacher Context]",
        f"Exact ground-truth ABI prototype:\n```c\n{sig_proto};\n```",
        f"Reference ground-truth C implementation (exact semantics):\n```c\n{task.ref_code.strip()}\n```",
    ]
    if task.crash_inputs:
        priv_parts.append(
            "CRITICAL: This binary intentionally exhibits vulnerability/crash behavior on malformed inputs. "
            "Preserve the exact unguarded semantics of the reference implementation (do NOT invent defensive "
            "null/bounds/div-by-zero guards)."
        )
    if task.mock_impl_c:
        priv_parts.append(
            "CRITICAL: Preserve EVERY external `FUN_*` helper call with exact arguments and call order. "
            "NEVER drop, inline, or substitute `FUN_*` calls with libc functions."
        )
    if unfinished_thinking:
        priv_parts.append(
            "CRITICAL: Your previous attempt exhausted the thinking budget without finishing! "
            "Keep your reasoning concise, structured, and proportional to function size so you always emit "
            "the complete, exact C function well within budget."
        )
    if failure_diag.strip():
        priv_parts.append(
            f"Previous draft failure / fidelity diagnostic to fix:\n{failure_diag.strip()[:700]}"
        )
    priv_parts.append(
        "Now produce clean, idiomatic, self-contained C matching the exact ABI signature, stack offsets, "
        "pointer element scaling, external `FUN_*` call trace, and runtime semantics above (with zero "
        "Ghidra artifacts or ellipsis stubs), with concise, accurate reasoning."
    )
    addon = "\n".join(priv_parts)
    if teacher_msgs and teacher_msgs[-1].get("role") == "user":
        teacher_msgs[-1]["content"] = teacher_msgs[-1]["content"] + addon
    else:
        teacher_msgs.append({"role": "user", "content": addon})
    return teacher_msgs


def build_sdpo_topk_datum(
    student_prompt: types.ModelInput,
    full_tokens: list[int],
    token_mask: list[float],
    teacher_prompt_len: int,
    topk_prompt_logprobs: Optional[list[Optional[list[tuple[int, float]]]]],
    *,
    topk: int = 20,
    rollout_weight: float = 1.0,
    skip_first_n: int = 3,
    vocab_size: Optional[int] = None,
    seq_norm_ref_len: int = 1024,
) -> tuple[Optional[types.Datum], dict[str, float]]:
    """Build Tinker 2D (N, K) cross_entropy Datum from teacher top-K soft next-token targets."""
    if len(full_tokens) < 2 or not topk_prompt_logprobs or rollout_weight <= 0.0:
        return None, {"positions": 0.0, "entropy_sum": 0.0}

    ob_len = student_prompt.length - 1
    mi = student_prompt.append(types.EncodedTextChunk(tokens=full_tokens[:-1]))
    n_len = mi.length

    active_indices = [
        j
        for j, m in enumerate(token_mask)
        if j >= skip_first_n and m > 0.0 and (teacher_prompt_len + j) < len(topk_prompt_logprobs)
    ]
    if not active_indices:
        return None, {"positions": 0.0, "entropy_sum": 0.0}

    len_scale = max(0.35, min(2.0, float(seq_norm_ref_len) / float(max(len(active_indices), 64))))
    eff_weight = float(rollout_weight) * len_scale

    target_tokens_nk = torch.zeros(n_len, topk, dtype=torch.long)
    weights_nk = torch.zeros(n_len, topk, dtype=torch.float32)

    valid_positions = 0
    entropy_sum = 0.0
    for j in active_indices:
        student_pos = ob_len + j
        teacher_pos = teacher_prompt_len + j
        if student_pos >= n_len:
            continue
        entries = topk_prompt_logprobs[teacher_pos]
        if not entries:
            continue
        filtered = [
            (int(tid), float(lp))
            for tid, lp in entries[:topk]
            if vocab_size is None or int(tid) < vocab_size
        ]
        if not filtered:
            continue
        k_act = len(filtered)
        ids = torch.tensor([t for t, _ in filtered], dtype=torch.long)
        lps = torch.tensor([lp for _, lp in filtered], dtype=torch.float32)
        log_probs = lps - torch.logsumexp(lps, dim=0)
        probs = log_probs.exp()

        target_tokens_nk[student_pos, :k_act] = ids
        weights_nk[student_pos, :k_act] = probs * eff_weight
        entropy_sum += float(-(probs * log_probs).sum().item())
        valid_positions += 1

    if valid_positions == 0:
        return None, {"positions": 0.0, "entropy_sum": 0.0}

    datum = types.Datum(
        model_input=mi,
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(target_tokens_nk),
            "weights": TensorData.from_torch(weights_nk),
        },
    )
    return datum, {"positions": float(valid_positions), "entropy_sum": entropy_sum}


def _score_one_sdpo_worker(
    response: str,
    task: TaskSpec,
    step_seed: int,
    cfg: RewardConfig,
    enforce_same_tu_sig: bool,
) -> RewardBreakdown:
    if enforce_same_tu_sig != cfg.enforce_same_tu_sig:
        cfg = replace(cfg, enforce_same_tu_sig=enforce_same_tu_sig)
    return score_candidate(response, task, step_seed=step_seed, cfg=cfg, split="train")


def _fetch_teacher_topk_batch(
    teacher_client: Any,
    teacher_inputs: list[types.ModelInput],
    *,
    topk: int = 20,
    max_inflight: int = 16,
    timeout_s: float = 240.0,
    max_retries: int = 4,
) -> list[Optional[list[Optional[list[tuple[int, float]]]]]]:
    """Fetch top-K prompt logprobs for a batch of teacher-forced sequences with retries."""
    n = len(teacher_inputs)
    if n == 0:
        return []
    out: list[Optional[list[Optional[list[tuple[int, float]]]]]] = [None] * n
    sp = types.SamplingParams(max_tokens=1, temperature=0.0)

    def _one(idx: int) -> None:
        for attempt in range(max_retries):
            try:
                fut = teacher_client.sample(
                    prompt=teacher_inputs[idx],
                    num_samples=1,
                    sampling_params=sp,
                    include_prompt_logprobs=True,
                    topk_prompt_logprobs=topk,
                )
                sr = fut.result(timeout=timeout_s)
                out[idx] = sr.topk_prompt_logprobs
                return
            except Exception as e:
                wait = min(15.0, 2.0 * (attempt + 1))
                print(
                    f"  [teacher_topk_retry] idx={idx} attempt={attempt+1}/{max_retries} "
                    f"err={type(e).__name__}: {str(e)[:120]} (sleep {wait}s)",
                    flush=True,
                )
                time.sleep(wait)

    workers = max(1, min(int(max_inflight), n))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, range(n)))
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Decomp-SDPO v9: Paid-Tinker Privileged Self-Distillation")
    ap.add_argument("--run_name", type=str, required=True)
    ap.add_argument("--train_jsonl", type=str, default=str(repo_root / "datasets_built/train_rl_v9.jsonl"))
    ap.add_argument("--dev_jsonl", type=str, default=str(repo_root / "datasets_built/dev_rl_v4.jsonl"))
    ap.add_argument("--firmware_dev_jsonl", type=str, default=str(repo_root / "datasets_built/dev_firmware_v9.jsonl"))
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs"))
    ap.add_argument("--model_id", type=str, default=DEFAULT_PAID_MODEL_ID)
    ap.add_argument("--init_checkpoint", type=str, default=V8_SOTA_SAMPLER)
    ap.add_argument("--teacher_checkpoint", type=str, default=V8_SOTA_SAMPLER)
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--warmup_steps", type=int, default=3)
    ap.add_argument("--cosine_lr", action="store_true")
    ap.add_argument("--min_lr_ratio", type=float, default=0.15)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--max_steps", type=int, default=30)
    ap.add_argument("--max_tokens", type=int, default=6144)
    ap.add_argument("--bf_max_tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--effort", type=float, default=0.45)
    ap.add_argument("--effort_choices", type=str, default="0.35,0.45,0.55")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--fail_weight", type=float, default=1.0)
    ap.add_argument("--dirty_pass_weight", type=float, default=0.6)
    ap.add_argument("--clean_anchor_weight", type=float, default=0.30)
    ap.add_argument("--max_teacher_ctx", type=int, default=32768)
    ap.add_argument("--skip_first_n", type=int, default=3)
    ap.add_argument("--nosig_prob", type=float, default=0.80)
    ap.add_argument("--rodata_drop_prob", type=float, default=0.05)
    ap.add_argument("--param_regs_prob", type=float, default=0.85)
    ap.add_argument("--asm_prob", type=float, default=0.45)
    ap.add_argument("--hf_dialect_prob", type=float, default=0.15)
    ap.add_argument("--firmware_mode_prob", type=float, default=0.85)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_subset", type=int, default=32)
    ap.add_argument("--dev_nosig_eval", action="store_true")
    ap.add_argument("--save_best_state", action="store_true")
    ap.add_argument("--prune_old_best", action="store_true")
    ap.add_argument("--no_save_state", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_inflight", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2029)
    args = ap.parse_args()

    ensure_tinker_key()
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    print(f"[{args.run_name}] Paid model={args.model_id} | init={args.init_checkpoint} | teacher={args.teacher_checkpoint}", flush=True)
    train_rows = load_jsonl(args.train_jsonl)
    dev_rows = load_jsonl(args.dev_jsonl)
    fw_dev_rows = load_jsonl(args.firmware_dev_jsonl) if args.firmware_dev_jsonl else []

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
    for r in fw_dev_rows[: args.eval_subset]:
        ts = row_to_task_spec(r)
        if ts is not None:
            if not ts.rodata and r.get("rodata"):
                ts.rodata = dict(r["rodata"])
            fw_dev_items.append((r, ts))

    print(f"[{args.run_name}] Loaded train={len(train_items)}, dev={len(dev_items)}, fw_dev={len(fw_dev_items)}", flush=True)

    mix_cfg = PromptMixConfig(
        nosig_prob=args.nosig_prob,
        rodata_drop_prob=args.rodata_drop_prob,
        param_regs_prob=args.param_regs_prob,
        asm_prob=args.asm_prob,
        hf_dialect_prob=args.hf_dialect_prob,
        firmware_mode_prob=args.firmware_mode_prob,
    )
    verify_cfg = RewardConfig(
        compile_bonus=0.10,
        behaviour_weight=0.55,
        exact_match_bonus=0.18,
        readability_weight=0.17,
        crash_parity_weight=0.35,
        asan_normal_crash_penalty=0.18,
        strict_artifact_decay=True,
        graded_same_tu_sig=True,
        use_dict_train_inputs=True,
        n_dict_inputs=10,
        n_fuzz_inputs=18,
        n_fresh_inputs=16,
        use_fidelity_gate=True,
        callee_drop_hard_fail=True,
    )
    strict_eval_cfg = RewardConfig(
        compile_bonus=0.10,
        behaviour_weight=0.55,
        exact_match_bonus=0.18,
        readability_weight=0.17,
        asan_normal_crash_penalty=0.15,
        strict_artifact_decay=True,
        graded_same_tu_sig=False,
        n_fuzz_inputs=16,
        n_fresh_inputs=16,
        use_fidelity_gate=True,
        callee_drop_hard_fail=True,
    )

    tok_hf = "thinkingmachines/Inkling-2-Small" if "Inkling-2-Small" in args.model_id else BASE_HF_ID
    tokenizer = get_tokenizer(tok_hf)
    vocab_size = getattr(tokenizer, "vocab_size", None)
    renderer = TmlV0Renderer(tokenizer)
    close_think_toks = (
        tokenizer.encode("\nI have traced the complete logic. Final clean C function:\n", add_special_tokens=False)
        + [200004]
    )

    sc = tinker.ServiceClient()
    training_client = create_paid_training_client(
        sc,
        model_id=args.model_id,
        init_checkpoint=args.init_checkpoint,
        lora_rank=args.lora_rank,
    )
    print(f"[{args.run_name}] Student training client: {training_client.get_info()}", flush=True)
    if args.teacher_checkpoint:
        teacher_client = get_sampling_client(sc, model_path=args.teacher_checkpoint)
    else:
        teacher_base = args.model_id.split(":peft")[0]
        teacher_client = get_sampling_client(sc, base_model=teacher_base)
    rest_client = tinker.RestClient() if args.prune_old_best else None

    rng = random.Random(args.seed)
    metrics_path = run_dir / "metrics.jsonl"
    ckpts_path = run_dir / "checkpoints.json"
    ckpts_log: list[dict[str, Any]] = []
    best_dev_score = -1.0
    best_sampler_path = ""
    best_state_path = ""
    prev_best_sampler_path = ""
    prev_best_state_path = ""

    effort_choices = [float(x.strip()) for x in args.effort_choices.split(",") if x.strip()]
    sampling_params = types.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stop=renderer.get_stop_sequences(),
    )
    dev_inflight = max(12, args.max_inflight)
    task_weights = [compute_sdpo_v9_task_weight(r, firmware_focus=True) for r, _ in train_items]

    pool = ProcessPoolExecutor(max_workers=args.workers)
    try:
        sampling_client = training_client.save_weights_and_get_sampling_client(record_stability_info=False).result()
        dev_m0, dev_s0 = run_dev_eval_suite(
            sampling_client,
            renderer,
            tokenizer,
            dev_items,
            pool,
            effort=args.effort,
            direct_mode=False,
            max_tokens=args.max_tokens,
            eval_cfg=strict_eval_cfg,
            dev_nosig_eval=args.dev_nosig_eval,
            firmware_dev_items=fw_dev_items or None,
            include_param_regs=(args.param_regs_prob > 0.0),
            include_asm=(args.asm_prob > 0.0),
            budget_forcing=False,
            max_inflight=dev_inflight,
        )
        best_dev_score = dev_s0
        print(f"[{args.run_name}] Step 0 dev: {json.dumps(dev_m0)}", flush=True)
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": 0, **dev_m0}) + "\n")

        for step in range(1, args.max_steps + 1):
            t_step = time.perf_counter()
            batch_idxs = _sample_weighted_indices(task_weights, args.batch_size, rng)
            batch = [train_items[i] for i in batch_idxs]

            if step > 1:
                sampling_client = training_client.save_weights_and_get_sampling_client(
                    record_stability_info=False
                ).result()

            t_samp0 = time.perf_counter()
            student_msgs_b: list[list[dict[str, str]]] = []
            student_prompts_b: list[types.ModelInput] = []
            metas_b: list[PromptMixMeta] = []
            efforts_b: list[float] = []
            for row, task in batch:
                msgs, meta = build_mixed_cleanup_messages(
                    row, task, mix_cfg, seed=args.seed, step=step, tag="sdpo9"
                )
                grp_eff = _select_group_effort(
                    args.effort, effort_choices, seed=args.seed, step=step, task_id=task.task_id
                )
                student_msgs_b.append(msgs)
                metas_b.append(meta)
                efforts_b.append(grp_eff)
                student_prompts_b.append(build_inkling_prompt(renderer, msgs, effort=grp_eff, direct_mode=False))

            resps_b = sample_batch_resilient(
                sampling_client,
                student_prompts_b,
                num_samples=1,
                sampling_params=sampling_params,
                max_inflight=args.max_inflight,
                timeout_s=480.0,
                max_retries=4,
            )

            bf_jobs: list[tuple[int, types.ModelInput, list[int]]] = []
            full_toks_b: list[list[int]] = []
            tok_masks_b: list[list[float]] = []
            txts_b: list[str] = []
            unfinished_b: list[bool] = []
            for b_idx, (sr, prompt) in enumerate(zip(resps_b, student_prompts_b)):
                if sr is None or not sr.sequences:
                    full_toks_b.append([])
                    tok_masks_b.append([])
                    txts_b.append("")
                    unfinished_b.append(True)
                    continue
                t1 = list(sr.sequences[0].tokens)
                txt, fin_ok, _, _ = decode_inkling_with_meta(renderer, tokenizer, t1, direct_mode=False)
                unfinished_b.append(not fin_ok)
                if (not fin_ok) and len(t1) >= 32:
                    # Close thinking only to obtain a teacher-distillable C continuation on 0%-pass large functions
                    # (cue tokens are strictly masked out with 0.0, and unfinished rollouts always get privileged repair!)
                    while t1 and t1[-1] in (200006, 200010):
                        t1.pop()
                    cont_p = prompt.append(types.EncodedTextChunk(tokens=t1 + close_think_toks))
                    bf_jobs.append((b_idx, cont_p, t1))
                full_toks_b.append(t1)
                tok_masks_b.append([1.0] * len(t1))
                txts_b.append(txt)

            bf_used = 0
            if bf_jobs:
                sp_bf = types.SamplingParams(
                    max_tokens=args.bf_max_tokens, temperature=0.0, stop=renderer.get_stop_sequences()
                )
                bf_resps = sample_batch_resilient(
                    sampling_client,
                    [x[1] for x in bf_jobs],
                    num_samples=1,
                    sampling_params=sp_bf,
                    max_inflight=args.max_inflight,
                    timeout_s=300.0,
                    max_retries=4,
                )
                for (b_idx, _, t1), bsr in zip(bf_jobs, bf_resps):
                    if bsr is not None and bsr.sequences:
                        t2 = list(bsr.sequences[0].tokens)
                        full_toks_b[b_idx] = t1 + close_think_toks + t2
                        tok_masks_b[b_idx] = [1.0] * len(t1) + [0.0] * len(close_think_toks) + [1.0] * len(t2)
                        txts_b[b_idx] = tokenizer.decode(t2, skip_special_tokens=True)
                        bf_used += 1
            sample_s = time.perf_counter() - t_samp0

            t_ver0 = time.perf_counter()
            vfuts: list[Future] = []
            for txt, (_, task), meta in zip(txts_b, batch, metas_b):
                vfuts.append(
                    pool.submit(
                        _score_one_sdpo_worker,
                        txt,
                        task,
                        args.seed * 10000 + step,
                        verify_cfg,
                        meta.drop_sig,
                    )
                )
            rbs: list[RewardBreakdown] = [vf.result() for vf in vfuts]
            verify_s = time.perf_counter() - t_ver0

            t_teach0 = time.perf_counter()
            teacher_inputs: list[types.ModelInput] = []
            teacher_prompt_lens: list[int] = []
            rollout_weights: list[float] = []
            valid_indices: list[int] = []
            n_fail_priv = 0
            n_dirty_priv = 0
            n_clean_anchor = 0

            for b_idx, (t_orig_idx, (row, task), s_msgs, s_prompt, toks, tmask, rb, eff, is_unf) in enumerate(
                zip(batch_idxs, batch, student_msgs_b, student_prompts_b, full_toks_b, tok_masks_b, rbs, efforts_b, unfinished_b)
            ):
                if len(toks) < 8:
                    continue
                is_clean_pass = (
                    rb.all_match
                    and rb.sig_ok
                    and rb.fidelity_passed
                    and (not is_unf)
                    and rb.readability_gain >= 0.78
                    and rb.n_cand_crashes == 0
                )
                if is_clean_pass:
                    task_weights[t_orig_idx] = max(0.08, task_weights[t_orig_idx] * 0.25)
                elif (not rb.all_match) or (not rb.fidelity_passed) or is_unf:
                    task_weights[t_orig_idx] = min(24.0, max(6.0, task_weights[t_orig_idx] * 1.15))
                else:
                    task_weights[t_orig_idx] = max(2.0, task_weights[t_orig_idx] * 0.7)

                if is_clean_pass:
                    t_prompt = s_prompt
                    w_r = args.clean_anchor_weight
                    n_clean_anchor += 1
                else:
                    diag = rb.counterexample_desc if (not rb.all_match or not rb.fidelity_passed) else ""
                    t_msgs = build_privileged_teacher_messages(
                        s_msgs, row, task, failure_diag=diag, unfinished_thinking=is_unf
                    )
                    t_prompt = build_inkling_prompt(renderer, t_msgs, effort=eff, direct_mode=False)
                    if (not rb.all_match) or (not rb.fidelity_passed) or is_unf:
                        w_r = args.fail_weight
                        n_fail_priv += 1
                    else:
                        w_r = args.dirty_pass_weight
                        n_dirty_priv += 1

                avail = args.max_teacher_ctx - t_prompt.length
                if avail < 16:
                    continue
                toks_trim = toks[:avail]
                teacher_full = t_prompt.append(types.EncodedTextChunk(tokens=toks_trim))
                teacher_inputs.append(teacher_full)
                teacher_prompt_lens.append(t_prompt.length)
                rollout_weights.append(w_r)
                valid_indices.append(b_idx)

            topk_resps = _fetch_teacher_topk_batch(
                teacher_client,
                teacher_inputs,
                topk=args.topk,
                max_inflight=args.max_inflight,
                timeout_s=240.0,
            )
            teacher_s = time.perf_counter() - t_teach0

            t_opt0 = time.perf_counter()
            datums_d: list[types.Datum] = []
            tot_pos = 0.0
            tot_ent = 0.0
            for b_idx, t_plen, w_r, topk_lps in zip(valid_indices, teacher_prompt_lens, rollout_weights, topk_resps):
                d, st = build_sdpo_topk_datum(
                    student_prompts_b[b_idx],
                    full_toks_b[b_idx],
                    tok_masks_b[b_idx],
                    t_plen,
                    topk_lps,
                    topk=args.topk,
                    rollout_weight=w_r,
                    skip_first_n=args.skip_first_n,
                    vocab_size=vocab_size,
                )
                if d is not None:
                    datums_d.append(d)
                    tot_pos += st["positions"]
                    tot_ent += st["entropy_sum"]

            if args.warmup_steps > 0 and step <= args.warmup_steps:
                cur_lr = args.lr * float(step) / float(args.warmup_steps)
            elif args.cosine_lr and args.max_steps > args.warmup_steps:
                prog = (step - args.warmup_steps) / max(args.max_steps - args.warmup_steps, 1)
                cur_lr = args.lr * (args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))
            else:
                cur_lr = args.lr

            step_adam = types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8)
            optim_metrics: dict[str, float] = {"optim/lr": round(cur_lr, 8)}
            if datums_d:
                fb_fut = training_client.forward_backward(datums_d, loss_fn="cross_entropy")
                opt_fut = training_client.optim_step(step_adam)
                fb_res = fb_fut.result()
                opt_res = opt_fut.result()
                if opt_res.metrics:
                    optim_metrics.update({f"optim/{k}": float(v) for k, v in opt_res.metrics.items() if isinstance(v, (int, float))})
                if fb_res.metrics:
                    optim_metrics.update({f"loss/{k}": float(v) for k, v in fb_res.metrics.items() if isinstance(v, (int, float))})
            opt_s = time.perf_counter() - t_opt0

            n_tot = max(len(rbs), 1)
            compiled = [r for r in rbs if r.compiled]
            step_metrics: dict[str, Any] = {
                "step": step,
                "sdpo/train_reward": round(sum(r.total_reward for r in rbs) / n_tot, 4),
                "sdpo/compile_rate": round(len(compiled) / n_tot, 4),
                "sdpo/all_match_rate": round(sum(1 for r in rbs if r.all_match) / n_tot, 4),
                "sdpo/fidelity_pass_rate": round(sum(1 for r in compiled if r.fidelity_passed) / max(len(compiled), 1), 4),
                "sdpo/unfinished_rate": round(sum(1 for u in unfinished_b if u) / n_tot, 4),
                "sdpo/readability_gain": round(sum(r.readability_gain for r in compiled) / max(len(compiled), 1), 4),
                "sdpo/asan_crash_rate": round(sum(1 for r in compiled if r.n_cand_crashes > 0) / max(len(compiled), 1), 4),
                "sdpo/n_fail_priv": n_fail_priv,
                "sdpo/n_dirty_priv": n_dirty_priv,
                "sdpo/n_clean_anchor": n_clean_anchor,
                "sdpo/n_datums": len(datums_d),
                "sdpo/budget_forced": bf_used,
                "sdpo/mean_gen_tokens": round(sum(len(t) for t in full_toks_b) / n_tot, 1),
                "sdpo/mean_teacher_entropy": round(tot_ent / max(tot_pos, 1.0), 4),
                "time/sample_s": round(sample_s, 1),
                "time/verify_s": round(verify_s, 1),
                "time/teacher_s": round(teacher_s, 1),
                "time/opt_s": round(opt_s, 1),
                "time/step_s": round(time.perf_counter() - t_step, 1),
                **optim_metrics,
            }

            if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
                eval_sc = training_client.save_weights_and_get_sampling_client(record_stability_info=False).result()
                dev_m, dev_score = run_dev_eval_suite(
                    eval_sc,
                    renderer,
                    tokenizer,
                    dev_items,
                    pool,
                    effort=args.effort,
                    direct_mode=False,
                    max_tokens=args.max_tokens,
                    eval_cfg=strict_eval_cfg,
                    dev_nosig_eval=args.dev_nosig_eval,
                    firmware_dev_items=fw_dev_items or None,
                    include_param_regs=(args.param_regs_prob > 0.0),
                    include_asm=(args.asm_prob > 0.0),
                    budget_forcing=False,
                    max_inflight=dev_inflight,
                )
                step_metrics.update(dev_m)
                if dev_score > best_dev_score:
                    best_dev_score = dev_score
                    sv = training_client.save_weights_for_sampler(
                        name=f"{args.run_name}_best_s{step:04d}", ttl_seconds=None
                    ).result()
                    best_sampler_path = sv.path
                    cur_state = ""
                    if args.save_best_state and not args.no_save_state:
                        st_b = training_client.save_state(
                            name=f"{args.run_name}_best_state_s{step:04d}", ttl_seconds=604800
                        ).result()
                        cur_state = st_b.path
                        best_state_path = cur_state
                    if rest_client is not None:
                        for old_p in (prev_best_state_path, prev_best_sampler_path):
                            if old_p and old_p not in (best_sampler_path, cur_state):
                                try:
                                    rest_client.delete_checkpoint_from_tinker_path(old_p).result()
                                except Exception:
                                    pass
                    prev_best_sampler_path = best_sampler_path
                    prev_best_state_path = cur_state
                    ckpts_log.append({
                        "step": step,
                        "kind": "best_sampler",
                        "path": sv.path,
                        "state_path": cur_state,
                        "selection_score": dev_score,
                        "dev_all_match": dev_m.get("dev/all_match_rate"),
                        "dev_nosig_all_match": dev_m.get("dev_nosig/all_match_rate"),
                        "dev_fw_all_match": dev_m.get("dev_fw/all_match_rate"),
                        "dev_fw_phantom_bug_rate": dev_m.get("dev_fw/phantom_bug_rate"),
                        "dev_fw_unfinished_rate": dev_m.get("dev_fw/unfinished_rate"),
                    })
                    ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")
                    print(
                        f"  [NEW BEST @ step {step}] score={dev_score:.4f} | "
                        f"dev={dev_m.get('dev/all_match_rate', 0):.2%} "
                        f"nosig={dev_m.get('dev_nosig/all_match_rate', 0):.2%} "
                        f"fw={dev_m.get('dev_fw/all_match_rate', 0):.2%} "
                        f"(ph={dev_m.get('dev_fw/phantom_bug_rate', 0):.2%}, unf={dev_m.get('dev_fw/unfinished_rate', 0):.2%}) "
                        f"| path={sv.path}",
                        flush=True,
                    )

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(step_metrics) + "\n")

            dev_str = ""
            if "dev/reward" in step_metrics:
                dev_str = (
                    f" | DEV={step_metrics['dev/all_match_rate']:.2f} "
                    f"NOSIG={step_metrics.get('dev_nosig/all_match_rate', 0):.2f} "
                    f"FW={step_metrics.get('dev_fw/all_match_rate', 0):.2f}"
                    f"(ph={step_metrics.get('dev_fw/phantom_bug_rate', 0):.2f},unf={step_metrics.get('dev_fw/unfinished_rate', 0):.2f})"
                )
            print(
                f"[{args.run_name}] step {step:02d}/{args.max_steps} | "
                f"R={step_metrics['sdpo/train_reward']:.3f} comp={step_metrics['sdpo/compile_rate']:.2f} "
                f"match={step_metrics['sdpo/all_match_rate']:.2f} fid={step_metrics['sdpo/fidelity_pass_rate']:.2f} "
                f"unf={step_metrics['sdpo/unfinished_rate']:.2f} tok={step_metrics['sdpo/mean_gen_tokens']:.0f} "
                f"failP={n_fail_priv} anc={n_clean_anchor} ({step_metrics['time/step_s']:.1f}s){dev_str}",
                flush=True,
            )

        sv_final = training_client.save_weights_for_sampler(name=f"{args.run_name}_final", ttl_seconds=None).result()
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
            "best_state_path": best_state_path,
        })
        ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")
        print(f"[{args.run_name}] DONE! final={sv_final.path} state={st_path} best={best_sampler_path} best_state={best_state_path}", flush=True)
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

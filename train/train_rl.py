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
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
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
    get_sampling_client,
    sample_batch_resilient,
)


def build_bf_gspo_datum(
    prompt: types.ModelInput,
    full_tokens: list[int],
    full_logprobs: list[float],
    token_mask: list[float],
    advantage: float,
    *,
    loss_fn: str = "gspo",
    seq_id: str = "",
) -> types.Datum:
    """Build a GSPO/Reinforce Datum with explicit mask over non-sampled cue tokens (e.g., budget-forcing cue)."""
    ob_len = prompt.length - 1
    model_input = prompt.append(types.EncodedTextChunk(tokens=full_tokens[:-1]))
    target_tokens = [0] * ob_len + full_tokens
    padded_logprobs = [0.0] * ob_len + full_logprobs
    padded_advantages = [0.0] * ob_len + [advantage * m for m in token_mask]
    loss_fn_inputs: dict[str, Any] = {
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
        "logprobs": TensorData.from_torch(torch.tensor(padded_logprobs, dtype=torch.float32)),
        "advantages": TensorData.from_torch(torch.tensor(padded_advantages, dtype=torch.float32)),
    }
    if loss_fn == "gspo":
        ratio_mask = [0.0] * ob_len + list(token_mask)
        loss_fn_inputs["sequence_ratio_mask"] = TensorData.from_torch(
            torch.tensor(ratio_mask, dtype=torch.float32)
        )
    datum = types.Datum(model_input=model_input, loss_fn_inputs=loss_fn_inputs)
    if loss_fn == "stable_reinforce":
        datum = with_sampled_provenance(datum, prompt.length, len(full_tokens), seq_id)
    return datum


def compute_concise_bonuses(
    rbs: list[RewardBreakdown],
    toks_g: list[list[int]],
    bf_flags: list[bool],
    concise_bonus: float,
) -> list[float]:
    """Compute group-relative token-efficiency bonus among >=2 clean passing rollouts."""
    bonuses = [0.0] * len(rbs)
    if concise_bonus <= 0.0:
        return bonuses
    pass_idxs = [
        i
        for i, r in enumerate(rbs)
        if r.all_match and r.sig_ok and r.readability_gain >= 0.85 and not bf_flags[i]
    ]
    if len(pass_idxs) < 2:
        return bonuses
    lens = [len(toks_g[i]) for i in pass_idxs]
    lo, hi = min(lens), max(lens)
    if hi <= lo:
        return bonuses
    span = float(hi - lo)
    for i in pass_idxs:
        bonuses[i] = concise_bonus * float(hi - len(toks_g[i])) / span
    return bonuses


def _select_group_effort(
    default_effort: float,
    effort_choices: list[float],
    *,
    seed: int,
    step: int,
    task_id: str,
) -> float:
    if not effort_choices:
        return default_effort
    digest = hashlib.sha256(f"{seed}:{step}:eff:{task_id}".encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(effort_choices)
    return effort_choices[idx]


def _sample_weighted_indices(weights: list[float], k: int, rng: random.Random) -> list[int]:
    """Sample k distinct indices without replacement proportional to positive weights."""
    n = len(weights)
    k = min(k, n)
    if k <= 0:
        return []
    # Efraimidis-Spirakis weighted sampling without replacement
    keyed = []
    for i, w in enumerate(weights):
        if w <= 0.0:
            continue
        u = max(rng.random(), 1e-12)
        score = math.log(u) / w
        keyed.append((score, i))
    keyed.sort(reverse=True)
    return [i for _, i in keyed[:k]]


def compute_initial_task_weight(row: dict[str, Any], is_hard: bool, *, arch_rodata_boost: bool = False) -> float:
    """Compute initial adaptive-sampling weight for a training row."""
    if not arch_rodata_boost:
        return 2.0 if is_hard else 1.0
    is_arm64 = row.get("arch") == "aarch64"
    is_cp = row.get("source_slice") == "crash_parity"
    if is_arm64 and is_cp:
        return 3.5
    if is_arm64 or is_cp:
        return 3.0
    if row.get("source_slice") == "synth_v8_he":
        return 3.0 if is_hard else 2.5
    if bool(row.get("rodata")):
        return 2.5
    return 2.0 if is_hard else 1.0


def scale_seq_normalized_advantages(
    advantages_g: list[float],
    masks_g: list[list[float]],
    *,
    min_scale: float = 0.35,
    max_scale: float = 2.5,
) -> list[float]:
    """Dr. GRPO / Delta-L sequence-length normalization to eliminate token-sum length bias."""
    if not advantages_g:
        return []
    active_lens = [max(sum(1 for m in mask if m > 0.0), 64) for mask in masks_g]
    mean_len = sum(active_lens) / max(len(active_lens), 1)
    out: list[float] = []
    for adv, alen in zip(advantages_g, active_lens):
        factor = max(min_scale, min(max_scale, mean_len / float(alen)))
        out.append(adv * factor)
    return out


def split_groups_into_substeps(
    groups_datums: list[list[types.Datum]], num_substeps: int
) -> list[list[types.Datum]]:
    """Split intact zero-mean prompt groups evenly across `num_substeps` mini-batches."""
    if not groups_datums:
        return []
    n_sub = max(1, min(int(num_substeps), len(groups_datums)))
    buckets: list[list[types.Datum]] = [[] for _ in range(n_sub)]
    for idx, grp in enumerate(groups_datums):
        buckets[idx % n_sub].extend(grp)
    return [b for b in buckets if b]


def apply_kl_anchor_to_datums(
    datums: list[types.Datum],
    ref_logprobs_list: list[Optional[list[Optional[float]]]],
    *,
    kl_coef: float,
    kl_clip: float = 5.0,
) -> dict[str, float]:
    """In-place variance-reduced per-token KL penalty anchoring policy to a frozen reference model.

    Follows Tinker Cookbook `incorporate_kl_penalty`: adds `kl_coef * mask * clamp(avg_kl - diff, -c, c)`
    to each datum's `advantages` where `diff = sampled_lp - ref_lp` on masked completion tokens.
    """
    if kl_coef <= 0.0 or not datums:
        return {}
    diffs_list: list[Optional[torch.Tensor]] = []
    masks_list: list[torch.Tensor] = []
    tot_diff = 0.0
    tot_mask = 0.0

    for d, ref_lps in zip(datums, ref_logprobs_list):
        samp_lp = d.loss_fn_inputs["logprobs"].to_torch().float()
        if "sequence_ratio_mask" in d.loss_fn_inputs:
            mask = d.loss_fn_inputs["sequence_ratio_mask"].to_torch().float()
        else:
            # Non-GSPO fallback: active tokens are where target_tokens != 0
            mask = (d.loss_fn_inputs["target_tokens"].to_torch() != 0).float()
        masks_list.append(mask)
        if not ref_lps or len(ref_lps) < len(samp_lp) + 1:
            diffs_list.append(None)
            continue
        ref_t = torch.tensor(
            [float(x) if x is not None else 0.0 for x in ref_lps[1 : len(samp_lp) + 1]],
            dtype=torch.float32,
        )
        diff = (samp_lp - ref_t) * mask
        diffs_list.append(diff)
        tot_diff += float(diff.sum().item())
        tot_mask += float(mask.sum().item())

    if tot_mask <= 0.0:
        return {}
    avg_kl = tot_diff / tot_mask
    for d, diff, mask in zip(datums, diffs_list, masks_list):
        if diff is None:
            continue
        kl_pen = (kl_coef * mask * torch.clamp(avg_kl - diff, -kl_clip, kl_clip)).float()
        old_adv = d.loss_fn_inputs["advantages"].to_torch().float()
        d.loss_fn_inputs["advantages"] = TensorData.from_torch(old_adv + kl_pen)
    return {"kl/policy_ref": round(avg_kl, 5)}


def _compute_ref_logprobs_batch(
    ref_client: Any,
    datums: list[types.Datum],
    *,
    max_inflight: int = 16,
    timeout_s: float = 120.0,
) -> list[Optional[list[Optional[float]]]]:
    """Fetch reference model logprobs over full sequences in parallel."""
    n = len(datums)
    if n == 0:
        return []
    out: list[Optional[list[Optional[float]]]] = [None] * n

    def _one(idx: int) -> None:
        d = datums[idx]
        last_tok = int(d.loss_fn_inputs["target_tokens"].data[-1])
        full_seq = d.model_input.append_int(last_tok)
        for attempt in range(3):
            try:
                out[idx] = ref_client.compute_logprobs(full_seq).result(timeout=timeout_s)
                return
            except Exception as e:
                if attempt == 2:
                    print(f"  [kl_ref_warn] idx={idx} err={type(e).__name__}: {str(e)[:100]}", flush=True)
                time.sleep(2.0 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=max(1, min(max_inflight, n))) as ex:
        list(ex.map(_one, range(n)))
    return out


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
    budget_forcing: bool = False,
    bf_max_tokens: int = 1600,
    max_inflight: int = 0,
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

    inflight = max_inflight if max_inflight > 0 else (16 if direct_mode else 8)
    timeout_s = 120.0 if direct_mode else (540.0 if max_tokens >= 6000 else 300.0)
    print(f"  [{metric_prefix}] sampling {len(prompts_dev)} prompts (inflight={inflight}, timeout={int(timeout_s)}s)...", flush=True)
    resps_dev = sample_batch_resilient(
        sampling_client,
        prompts_dev,
        num_samples=1,
        sampling_params=sampling_params,
        max_inflight=inflight,
        timeout_s=timeout_s,
        max_retries=4,
    )

    decoded_txts: list[str] = []
    bf_jobs: list[tuple[int, types.ModelInput]] = []
    close_think_toks = (
        tokenizer.encode("\nI have traced the complete logic. Final clean C function:\n", add_special_tokens=False)
        + [200004]
    ) if (budget_forcing and not direct_mode) else []

    for idx_d, sr in enumerate(resps_dev):
        if not sr or not sr.sequences:
            decoded_txts.append("")
            continue
        seq = sr.sequences[0]
        txt = decode_inkling_response(renderer, tokenizer, seq.tokens, direct_mode=direct_mode)
        if budget_forcing and (not direct_mode) and (200004 not in seq.tokens or not txt.strip()) and len(seq.tokens) >= 32:
            toks_clean = list(seq.tokens)
            while toks_clean and toks_clean[-1] in (200006, 200010):
                toks_clean.pop()
            cont_prompt = prompts_dev[idx_d].append(
                types.EncodedTextChunk(tokens=toks_clean + close_think_toks)
            )
            bf_jobs.append((idx_d, cont_prompt))
        decoded_txts.append(txt)

    print(f"  [{metric_prefix}] pass1 done; bf_jobs={len(bf_jobs)}/{len(prompts_dev)}", flush=True)
    if bf_jobs:
        sp_bf = types.SamplingParams(
            max_tokens=bf_max_tokens,
            temperature=0.0,
            stop=renderer.get_stop_sequences(),
        )
        bf_resps = sample_batch_resilient(
            sampling_client,
            [x[1] for x in bf_jobs],
            num_samples=1,
            sampling_params=sp_bf,
            max_inflight=inflight,
            timeout_s=360.0,
            max_retries=4,
        )
        for (idx_d, _), bsr in zip(bf_jobs, bf_resps):
            if bsr is not None and bsr.sequences:
                decoded_txts[idx_d] = tokenizer.decode(bsr.sequences[0].tokens, skip_special_tokens=True)

    enforce_sig = True if no_signature else eval_cfg.enforce_same_tu_sig
    score_futs: list[Future] = []
    for txt, (_, task) in zip(decoded_txts, dev_items):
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
    budget_forcing: bool = False,
    bf_max_tokens: int = 1600,
    max_inflight: int = 0,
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
        budget_forcing=budget_forcing,
        bf_max_tokens=bf_max_tokens,
        max_inflight=max_inflight,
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
        budget_forcing=budget_forcing,
        bf_max_tokens=bf_max_tokens,
        max_inflight=max_inflight,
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
    # v5 RL Environment flags (all default off to preserve exact v1-v4 behavior)
    ap.add_argument("--v5_reward", action="store_true", help="Enable v5 exact-match bonus, strict artifact decay, ASan normal penalty, graded ABI sig, and dict train inputs")
    ap.add_argument("--v5_hard_oracle", action="store_true", help="Stage-2 harder fuzz/boundary/dict oracle (20+20+12 inputs, asan_pen=0.15, crash_parity_weight=0.35)")
    ap.add_argument("--arch_rodata_boost", action="store_true", help="Boost initial adaptive weights for aarch64 (3.0-3.5x), crash_parity (3.0x), and rodata (2.5x) tasks")
    ap.add_argument("--train_budget_forcing", action="store_true", help="Enable single-trajectory budget forcing during training rollouts with masked cue tokens")
    ap.add_argument("--bf_max_tokens", type=int, default=1200, help="Max continuation tokens after budget forcing cue during training")
    ap.add_argument("--bf_penalty", type=float, default=0.04, help="Penalty deducted from budget-forced training rollouts")
    ap.add_argument("--dev_budget_forcing", action="store_true", help="Enable single-trajectory budget forcing during dev evaluation")
    ap.add_argument("--effort_choices", type=str, default="", help="Comma-separated per-group effort choices (e.g. '0.35,0.55')")
    ap.add_argument("--adaptive_sampling", action="store_true", help="Dynamically prioritize Goldilocks tasks and cool down mastered/stuck tasks")
    ap.add_argument("--concise_bonus", type=float, default=0.0, help="Group-relative token-efficiency bonus among >=2 clean passing rollouts")
    ap.add_argument("--min_adv_threshold", type=float, default=1e-6, help="Minimum advantage spread required to include a GSPO group")
    ap.add_argument("--max_inflight", type=int, default=0, help="Concurrent Tinker sampling requests (0=auto: 16 direct / 12 think)")
    ap.add_argument("--save_best_state", action="store_true", help="Save optimizer/LoRA state checkpoint whenever a new best dev checkpoint is found")
    ap.add_argument("--prune_old_best", action="store_true", help="Delete the previous best sampler/state checkpoint from this run whenever a new best is saved (prevents storage quota exhaustion)")
    # v6 Frontier RLVR flags (DAPO dynamic sampling, Dr. GRPO seq-length norm, multi-substep GSPO/CISPO Clip-Higher)
    ap.add_argument("--seq_norm_adv", action="store_true", help="Normalize per-token advantages by sequence active length to remove token-sum length bias")
    ap.add_argument("--dynamic_resample", action="store_true", help="DAPO dynamic sampling top-up wave when active non-degenerate groups < target_active_groups")
    ap.add_argument("--target_active_groups", type=int, default=0, help="Target non-degenerate groups per step for --dynamic_resample (0=auto: 0.75*batch_size)")
    ap.add_argument("--num_substeps", type=int, default=1, help="Number of mini-batch optimizer substeps per sampling iteration (keeps prompt groups intact)")
    ap.add_argument("--clip_low_threshold", type=float, default=0.0, help="Optional loss_fn_config clip_low_threshold (0=use Tinker default)")
    ap.add_argument("--clip_high_threshold", type=float, default=0.0, help="Optional loss_fn_config clip_high_threshold (0=use Tinker default)")
    ap.add_argument("--kl_coef", type=float, default=0.0, help="Per-token KL penalty coefficient anchoring policy to frozen --ref_checkpoint (0=off)")
    ap.add_argument("--ref_checkpoint", type=str, default="", help="Frozen Tinker sampler_weights path for --kl_coef anchoring (defaults to initial weights)")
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

    if args.v5_reward:
        reward_cfg = RewardConfig(
            compile_bonus=0.10,
            behaviour_weight=0.55,
            exact_match_bonus=0.18,
            readability_weight=0.17,
            crash_parity_weight=0.35 if args.v5_hard_oracle else 0.25,
            asan_normal_crash_penalty=0.15 if args.v5_hard_oracle else 0.10,
            strict_artifact_decay=True,
            graded_same_tu_sig=True,
            use_dict_train_inputs=True,
            n_dict_inputs=12 if args.v5_hard_oracle else 8,
            use_sanitizers=not args.no_sanitizers,
            use_fresh_seeds=not args.no_fresh_seeds,
            use_readability_term=not args.no_readability,
            use_invention_penalty=not args.no_inventions,
            n_fuzz_inputs=20 if args.v5_hard_oracle else 12,
            n_fresh_inputs=(20 if args.v5_hard_oracle else 12) if not args.no_fresh_seeds else 0,
        )
        # Keep dev eval strictly graded (graded_same_tu_sig=False) so dev_nosig/all_match remains comparable to v4!
        strict_eval_cfg = RewardConfig(
            compile_bonus=0.10,
            behaviour_weight=0.55,
            exact_match_bonus=0.18,
            readability_weight=0.17,
            asan_normal_crash_penalty=0.10,
            strict_artifact_decay=True,
            graded_same_tu_sig=False,
            use_sanitizers=True,
            use_fresh_seeds=True,
            use_readability_term=True,
            use_invention_penalty=True,
            n_fuzz_inputs=16,
            n_fresh_inputs=16,
        )
    else:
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
    prev_best_sampler_path = ""
    prev_best_state_path = ""
    rest_client = tinker.RestClient() if args.prune_old_best else None
    ref_kl_client = None
    if args.kl_coef > 0.0:
        if args.ref_checkpoint:
            print(f"[{args.run_name}] Loading frozen KL anchor ref={args.ref_checkpoint} (kl_coef={args.kl_coef})")
            ref_kl_client = get_sampling_client(service_client, model_path=args.ref_checkpoint)
        else:
            print(f"[{args.run_name}] Using initial student weights as frozen KL anchor (kl_coef={args.kl_coef})")
            ref_kl_client = training_client.save_weights_and_get_sampling_client(record_stability_info=False).result()

    direct_mode = not args.thinking_mode
    effort_choices = [float(x.strip()) for x in args.effort_choices.split(",") if x.strip()] if args.effort_choices else []
    train_inflight = int(args.max_inflight) if int(args.max_inflight) > 0 else (16 if direct_mode else 4)
    dev_inflight = min(12, max(train_inflight * 2, 8)) if not direct_mode else max(train_inflight, 16)
    bf_inflight = min(12, max(train_inflight * 2, 8))
    train_timeout_s = 120.0 if direct_mode else (540.0 if args.max_tokens >= 6000 else 300.0)
    close_think_toks = (
        tokenizer.encode("\nI have traced the complete logic. Final clean C function:\n", add_special_tokens=False)
        + [200004]
    ) if (args.train_budget_forcing and not direct_mode) else []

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
            budget_forcing=args.dev_budget_forcing,
            max_inflight=dev_inflight,
        )
        print(f"[{args.run_name}] Step 0 dev: {json.dumps(dev_m0)}")
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": 0, **dev_m0}) + "\n")
        # Anchor best_dev_score to Step 0 so monotonically degrading runs never overwrite initial weights as "best"
        best_dev_score = float(dev_m0.get("dev/combined_reward", dev_m0.get("dev/reward", -1.0)))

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
        if args.hard_boost and not args.adaptive_sampling:
            hard_items = [it for it in train_items if _is_hard_task(it)]
            full_pool = train_items + hard_items
            print(f"[{args.run_name}] --hard_boost enabled: {len(hard_items)}/{len(train_items)} hard tasks upweighted 2x (pool={len(full_pool)})")
        task_weights: list[float] = []
        if args.adaptive_sampling:
            for it in train_items:
                r0, _ = it
                is_hard = (
                    _is_hard_task(it)
                    or len(r0.get("ghidra_pseudo", "") or "") > 600
                    or "struct" in (r0.get("extra_deps", "") or "")
                )
                task_weights.append(
                    compute_initial_task_weight(r0, is_hard, arch_rodata_boost=args.arch_rodata_boost)
                )
            print(
                f"[{args.run_name}] --adaptive_sampling enabled over {len(train_items)} tasks"
                + (" (--arch_rodata_boost ON)" if args.arch_rodata_boost else "")
            )
        curriculum_switch = int(args.max_steps * 0.35) if args.curriculum else 0
        loss_fn_config: dict[str, float] | None = None
        if args.clip_low_threshold > 0.0 or args.clip_high_threshold > 0.0:
            loss_fn_config = {}
            if args.clip_low_threshold > 0.0:
                loss_fn_config["clip_low_threshold"] = float(args.clip_low_threshold)
            if args.clip_high_threshold > 0.0:
                loss_fn_config["clip_high_threshold"] = float(args.clip_high_threshold)
            print(f"[{args.run_name}] loss_fn_config={loss_fn_config}")
        target_active = int(args.target_active_groups) if int(args.target_active_groups) > 0 else max(1, int(0.75 * args.batch_size))

        def _run_wave(
            wave_batch: list[tuple[dict[str, Any], TaskSpec]],
            wave_idxs: list[int],
            *,
            step_num: int,
            wave_tag: str,
        ) -> tuple[
            list[tuple[int, Future, types.ModelInput, list[list[int]], list[list[float]], list[list[float]], list[str], list[str], list[bool], dict[str, Any], TaskSpec, PromptMixMeta]],
            list[PromptMixMeta],
            int,
        ]:
            w_prompts: list[types.ModelInput] = []
            w_metas: list[PromptMixMeta] = []
            for row, task in wave_batch:
                msgs, meta = build_mixed_cleanup_messages(
                    row, task, mix_cfg, seed=args.seed, step=step_num, tag=wave_tag
                )
                w_metas.append(meta)
                grp_effort = _select_group_effort(
                    args.effort, effort_choices, seed=args.seed, step=step_num, task_id=f"{wave_tag}:{task.task_id}"
                )
                w_prompts.append(build_inkling_prompt(renderer, msgs, effort=grp_effort, direct_mode=direct_mode))

            w_resps = sample_batch_resilient(
                sampling_client,
                w_prompts,
                num_samples=args.group_size,
                sampling_params=sampling_params,
                max_inflight=train_inflight,
                timeout_s=train_timeout_s,
                max_retries=4,
            )

            bf_jobs: list[tuple[int, int, types.ModelInput, list[int], list[float], str]] = []
            rollout_data: list[tuple[list[list[int]], list[list[float]], list[list[float]], list[str], list[str], list[bool]]] = []
            for b_idx, (sr, prompt) in enumerate(zip(w_resps, w_prompts)):
                if sr is None:
                    rollout_data.append(([], [], [], [], [], []))
                    continue
                toks_g: list[list[int]] = []
                lps_g: list[list[float]] = []
                masks_g: list[list[float]] = []
                sids_g: list[str] = []
                txts_g: list[str] = []
                bf_g: list[bool] = []
                for s_idx, seq in enumerate(sr.sequences):
                    t1 = list(seq.tokens)
                    lp1 = list(seq.logprobs or [0.0] * len(t1))
                    if len(lp1) != len(t1):
                        lp1 = [0.0] * len(t1)
                    txt = decode_inkling_response(renderer, tokenizer, t1, direct_mode=direct_mode)
                    if close_think_toks and (200004 not in t1 or not txt.strip()) and len(t1) >= 32:
                        while t1 and t1[-1] in (200006, 200010):
                            t1.pop()
                            if lp1:
                                lp1.pop()
                        cont_prompt = prompt.append(types.EncodedTextChunk(tokens=t1 + close_think_toks))
                        bf_jobs.append((b_idx, s_idx, cont_prompt, t1, lp1, seq.sequence_id))
                    toks_g.append(t1)
                    lps_g.append(lp1)
                    masks_g.append([1.0] * len(t1))
                    sids_g.append(seq.sequence_id)
                    txts_g.append(txt)
                    bf_g.append(False)
                rollout_data.append((toks_g, lps_g, masks_g, sids_g, txts_g, bf_g))

            w_bf_used = 0
            if bf_jobs:
                sp_bf = types.SamplingParams(
                    max_tokens=args.bf_max_tokens,
                    temperature=0.0,
                    stop=renderer.get_stop_sequences(),
                )
                bf_resps = sample_batch_resilient(
                    sampling_client,
                    [j[2] for j in bf_jobs],
                    num_samples=1,
                    sampling_params=sp_bf,
                    max_inflight=bf_inflight,
                    timeout_s=360.0,
                    max_retries=4,
                )
                for (b_idx, s_idx, _, t1, lp1, _), bsr in zip(bf_jobs, bf_resps):
                    if bsr is not None and bsr.sequences:
                        seq2 = bsr.sequences[0]
                        t2 = list(seq2.tokens)
                        lp2 = list(seq2.logprobs or [0.0] * len(t2))
                        if len(lp2) != len(t2):
                            lp2 = [0.0] * len(t2)
                        toks_g, lps_g, masks_g, _, txts_g, bf_g = rollout_data[b_idx]
                        toks_g[s_idx] = t1 + close_think_toks + t2
                        lps_g[s_idx] = lp1 + [0.0] * len(close_think_toks) + lp2
                        masks_g[s_idx] = [1.0] * len(t1) + [0.0] * len(close_think_toks) + [1.0] * len(t2)
                        txts_g[s_idx] = tokenizer.decode(t2, skip_special_tokens=True)
                        bf_g[s_idx] = True
                        w_bf_used += 1

            w_verify: list[tuple[int, Future, types.ModelInput, list[list[int]], list[list[float]], list[list[float]], list[str], list[str], list[bool], dict[str, Any], TaskSpec, PromptMixMeta]] = []
            for b_idx, (sr, prompt, (row, task), meta) in enumerate(zip(w_resps, w_prompts, wave_batch, w_metas)):
                if sr is None:
                    continue
                toks_g, lps_g, masks_g, sids_g, txts_g, bf_g = rollout_data[b_idx]
                t_orig_idx = wave_idxs[b_idx] if b_idx < len(wave_idxs) else -1
                v_fut = pool.submit(
                    _score_group_worker,
                    txts_g,
                    task,
                    args.seed * 10000 + step_num,
                    reward_cfg,
                    meta.drop_sig,
                )
                w_verify.append((t_orig_idx, v_fut, prompt, toks_g, lps_g, masks_g, sids_g, txts_g, bf_g, row, task, meta))
            return w_verify, w_metas, w_bf_used

        for step in range(1, args.max_steps + 1):
            t_step = time.perf_counter()
            if args.adaptive_sampling and not (args.curriculum and step <= curriculum_switch and len(easy_pool) >= args.batch_size):
                batch_idxs = _sample_weighted_indices(task_weights, args.batch_size, rng)
                batch = [train_items[i] for i in batch_idxs]
            else:
                active_pool = easy_pool if (args.curriculum and step <= curriculum_switch and len(easy_pool) >= args.batch_size) else full_pool
                batch_idxs = []
                batch = rng.sample(active_pool, k=min(args.batch_size, len(active_pool)))

            if step > 1:
                sampling_client = training_client.save_weights_and_get_sampling_client(
                    record_stability_info=(args.loss_fn == "stable_reinforce")
                ).result()

            # 1 & 2. Sample wave 0 and dispatch verification
            t_samp0 = time.perf_counter()
            verify_jobs, metas_batch, bf_used_total = _run_wave(batch, batch_idxs, step_num=step, wave_tag="train")

            # 3. Gather verified rewards & build intact group datums (with optional DAPO dynamic top-up wave!)
            groups_datums: list[list[types.Datum]] = []
            all_rbs: list[RewardBreakdown] = []
            sig_rbs: list[RewardBreakdown] = []
            nosig_rbs: list[RewardBreakdown] = []
            degenerate_groups = 0
            total_gen_tokens = 0
            adv_candidates: list[tuple[str, TaskSpec]] = []

            def _process_verify_jobs(v_jobs: list[Any]) -> None:
                nonlocal degenerate_groups, total_gen_tokens
                for t_orig_idx, v_fut, prompt, toks_g, lps_g, masks_g, sids_g, txts_g, bf_g, row, task, meta in v_jobs:
                    rbs: list[RewardBreakdown] = v_fut.result()
                    all_rbs.extend(rbs)
                    if meta.drop_sig:
                        nosig_rbs.extend(rbs)
                    else:
                        sig_rbs.extend(rbs)
                    concise_bonuses = compute_concise_bonuses(rbs, toks_g, bf_g, args.concise_bonus)
                    rewards_g = []
                    for r, tok_seq, is_bf, c_bon in zip(rbs, toks_g, bf_g, concise_bonuses):
                        rew = r.total_reward
                        if (not direct_mode) and args.think_len_penalty > 0.0 and r.all_match and len(tok_seq) > 2200:
                            excess = min(1.0, (len(tok_seq) - 2200) / max(args.max_tokens - 2200, 1000))
                            rew = max(0.0, rew - args.think_len_penalty * excess)
                        if is_bf and args.bf_penalty > 0.0:
                            rew = max(0.0, rew - args.bf_penalty)
                        if c_bon > 0.0:
                            rew = min(1.0, rew + c_bon)
                        rewards_g.append(rew)
                    mean_r = sum(rewards_g) / len(rewards_g)
                    advantages_g = [r - mean_r for r in rewards_g]
                    total_gen_tokens += sum(len(t) for t in toks_g)

                    # Update adaptive sampling weights (sharper focus when --arch_rodata_boost is active)
                    if args.adaptive_sampling and 0 <= t_orig_idx < len(task_weights):
                        match_rate = sum(1 for r in rbs if r.all_match) / max(len(rbs), 1)
                        spread = max(rewards_g) - min(rewards_g)
                        has_asan_or_ca = any(
                            r.n_cand_crashes > 0 or (r.n_crash_cases > 0 and r.crash_parity_rate < 1.0)
                            for r in rbs
                        )
                        if match_rate == 1.0 and mean_r >= 0.94:
                            if args.arch_rodata_boost:
                                task_weights[t_orig_idx] = max(0.02, task_weights[t_orig_idx] * 0.10)
                            else:
                                task_weights[t_orig_idx] = max(0.08, task_weights[t_orig_idx] * 0.15)
                        elif (0.0 < match_rate < 1.0) or (spread >= 0.12) or (args.arch_rodata_boost and has_asan_or_ca and spread >= 0.05):
                            task_weights[t_orig_idx] = 5.0 if args.arch_rodata_boost else 3.0
                        elif match_rate == 0.0 and spread < 0.05:
                            task_weights[t_orig_idx] = max(0.35 if args.arch_rodata_boost else 0.4, task_weights[t_orig_idx] * 0.7)

                    # Collect passing candidates for periodic adversarial diff-fuzz mining
                    for txt, rb in zip(txts_g, rbs):
                        if rb.all_match and rb.compiled and len(adv_candidates) < 8:
                            adv_candidates.append((extract_c_code(txt, target_name=task.func_name), task))
                            break

                    # Skip degenerate groups (all identical or near-zero spread => noise only!)
                    if max(abs(a) for a in advantages_g) < args.min_adv_threshold:
                        degenerate_groups += 1
                        continue

                    eff_advantages = (
                        scale_seq_normalized_advantages(advantages_g, masks_g)
                        if args.seq_norm_adv
                        else advantages_g
                    )
                    grp_datums: list[types.Datum] = []
                    for sampled_tokens, logprobs, tok_mask, advantage, seq_id in zip(toks_g, lps_g, masks_g, eff_advantages, sids_g):
                        if len(sampled_tokens) < 2:
                            continue
                        grp_datums.append(
                            build_bf_gspo_datum(
                                prompt,
                                sampled_tokens,
                                logprobs,
                                tok_mask,
                                advantage,
                                loss_fn=args.loss_fn,
                                seq_id=seq_id,
                            )
                        )
                    if grp_datums:
                        groups_datums.append(grp_datums)

            _process_verify_jobs(verify_jobs)

            topup_groups = 0
            if args.dynamic_resample and len(groups_datums) < target_active:
                need_n = min(max(8, target_active - len(groups_datums) + 4), 12)
                if args.adaptive_sampling and task_weights:
                    masked_w = [0.0 if i in set(batch_idxs) else w for i, w in enumerate(task_weights)]
                    topup_idxs = _sample_weighted_indices(masked_w, need_n, rng)
                    topup_batch = [train_items[i] for i in topup_idxs]
                else:
                    topup_idxs = []
                    topup_batch = rng.sample(full_pool, k=min(need_n, len(full_pool)))
                if topup_batch:
                    topup_groups = len(topup_batch)
                    tu_verify, tu_metas, tu_bf = _run_wave(topup_batch, topup_idxs, step_num=step, wave_tag="train_topup")
                    metas_batch.extend(tu_metas)
                    bf_used_total += tu_bf
                    verify_jobs.extend(tu_verify)
                    _process_verify_jobs(tu_verify)

            sample_s = time.perf_counter() - t_samp0
            datums_D: list[types.Datum] = [d for grp in groups_datums for d in grp]
            kl_metrics: dict[str, float] = {}
            if ref_kl_client is not None and datums_D:
                ref_lps_D = _compute_ref_logprobs_batch(ref_kl_client, datums_D, max_inflight=max(bf_inflight, 12))
                kl_metrics = apply_kl_anchor_to_datums(datums_D, ref_lps_D, kl_coef=args.kl_coef)

            # 4. Tinker backward + optimizer step (optional cosine LR + multi-substep mini-batch GSPO/CISPO)
            t_opt0 = time.perf_counter()
            optim_metrics: dict[str, float] = dict(kl_metrics)
            cur_lr = args.lr
            if args.cosine_lr and args.max_steps > 1:
                prog = (step - 1) / max(args.max_steps - 1, 1)
                cur_lr = args.lr * (args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))
            step_adam = types.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8)
            optim_metrics["optim/lr"] = round(cur_lr, 8)
            sub_batches = split_groups_into_substeps(groups_datums, args.num_substeps)
            optim_metrics["optim/num_substeps"] = len(sub_batches)
            if sub_batches:
                fb_fut = training_client.forward_backward(
                    sub_batches[0], loss_fn=args.loss_fn, loss_fn_config=loss_fn_config
                )
                opt_fut = training_client.optim_step(step_adam)
                fb_res = None
                opt_res = None
                for sb_i in range(len(sub_batches)):
                    if sb_i + 1 < len(sub_batches):
                        next_fb = training_client.forward_backward(
                            sub_batches[sb_i + 1], loss_fn=args.loss_fn, loss_fn_config=loss_fn_config
                        )
                        next_opt = training_client.optim_step(step_adam)
                    else:
                        next_fb = None
                        next_opt = None
                    fb_res = fb_fut.result()
                    opt_res = opt_fut.result()
                    if next_fb is not None and next_opt is not None:
                        fb_fut = next_fb
                        opt_fut = next_opt
                if opt_res and opt_res.metrics:
                    optim_metrics.update({f"optim/{k}": float(v) for k, v in opt_res.metrics.items() if isinstance(v, (int, float))})
                if fb_res and fb_res.metrics:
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
                "train/degenerate_group_frac": round(degenerate_groups / max(len(metas_batch), 1), 3),
                "train/active_groups": len(groups_datums),
                "train/topup_groups": topup_groups,
                "train/n_datums": len(datums_D),
                "train/crash_parity_rate": round(sum(r.crash_parity_rate for r in cp_rbs) / max(len(cp_rbs), 1), 4) if cp_rbs else None,
                "train/adv_counterexamples": adv_found,
                "train/nosig_frac": round(sum(1 for m in metas_batch if m.drop_sig) / n_meta, 3),
                "train/rodata_drop_frac": round(sum(1 for m in metas_batch if m.drop_rodata) / n_meta, 3),
                "train/hf_dialect_frac": round(sum(1 for m in metas_batch if m.apply_hf_dialect) / n_meta, 3),
                "train/budget_forced": bf_used_total,
                "train/sig_ok_rate": round(sum(1 for r in all_rbs if r.sig_ok) / n_tot, 4),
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
                vj0 = verify_jobs[0]
                sample_rec = {
                    "step": step,
                    "task_id": vj0[10].task_id,
                    "drop_sig": vj0[11].drop_sig,
                    "ghidra_preview": vj0[9]["ghidra_pseudo"][:500],
                    "best_candidate": max(
                        zip(vj0[7], vj0[1].result()), key=lambda x: x[1].total_reward
                    )[0][:800],
                    "rewards_group": [round(r.total_reward, 3) for r in vj0[1].result()],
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
                    budget_forcing=args.dev_budget_forcing,
                    max_inflight=dev_inflight,
                )
                step_metrics.update(dev_m)
                if dev_score > best_dev_score:
                    best_dev_score = dev_score
                    sv = training_client.save_weights_for_sampler(
                        name=f"{args.run_name}_best_s{step:04d}", ttl_seconds=604800 if args.no_save_state else None
                    ).result()
                    best_sampler_path = sv.path
                    best_state_path = ""
                    if args.save_best_state and not args.no_save_state:
                        st_best = training_client.save_state(
                            name=f"{args.run_name}_best_state_s{step:04d}", ttl_seconds=604800
                        ).result()
                        best_state_path = st_best.path
                    if rest_client is not None:
                        for old_p in (prev_best_state_path, prev_best_sampler_path):
                            if old_p and old_p not in (best_sampler_path, best_state_path):
                                try:
                                    rest_client.delete_checkpoint_from_tinker_path(old_p).result()
                                except Exception as _pe:
                                    print(f"  [prune_warn] failed deleting {old_p}: {_pe}", flush=True)
                    prev_best_sampler_path = best_sampler_path
                    prev_best_state_path = best_state_path
                    ckpt_entry: dict[str, Any] = {
                        "step": step,
                        "kind": "best_sampler",
                        "path": sv.path,
                        "state_path": best_state_path,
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

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(step_metrics) + "\n")

            if args.save_every > 0 and step % args.save_every == 0 and step < args.max_steps:
                sv = training_client.save_weights_for_sampler(
                    name=f"{args.run_name}_s{step:04d}", ttl_seconds=604800
                ).result()
                ckpts_log.append({"step": step, "kind": "periodic_sampler", "path": sv.path})
                ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")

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

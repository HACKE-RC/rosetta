"""Tinker Paid RLVR / GSPO trainer for Behaviour-Verified & Firmware-Fidelity Decompiler Cleanup.

v9 Paid-Tinker Upgrades (solving every failure mode from the Tesla APE3 aarch64 audit):
- Native paid Tinker PEFT training (`thinkingmachines/Inkling-2-Mini:peft:262144` or
  `thinkingmachines/Inkling-2-Small:peft:262144`), supporting direct warm-start from any
  prior sampler/state checkpoint (e.g. `rl_v8_he_sota_s60_best_s0045`) via `base_model` promotion.
- Full v5-v8 RLVR stack: KL-anchored GSPO, Dr. GRPO sequence-length normalization, DAPO dynamic
  resample top-up waves, adaptive Goldilocks task sampling, multi-substep updates, 52-input hard oracle.
- v9 Semantic-Fidelity & Anti-Hallucination RL:
  * Integrates `check_semantic_fidelity` (`--v9_fidelity`, `--callee_drop_hard_fail`) into reward.
  * Input-proportional thinking-length calibration (`--scaled_think_penalty`, `--truncation_penalty`):
    penalizes runaway thinking proportional to `target_think = 256 + 1.5 * input_tokens` on BOTH
    passing and failing rollouts, and explicitly penalizes unfinished thinking / truncation so the
    model learns to finish cleanly inside budget instead of looping to 16k tokens!
  * Multi-effort & firmware/large-function curriculum (`--firmware_boost`, `--effort_choices`).
  * Tracks live dev + adversarial firmware dev metrics (`--firmware_dev_jsonl`) so checkpoint selection
    jointly maximizes standard benchmark accuracy AND zero-phantom-bug firmware fidelity!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Optional

import tinker
import torch
from tinker import types
from tinker.types.tensor_data import TensorData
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
    DEFAULT_PAID_MODEL_ID,
    FREE_MODEL_ID,
    build_inkling_prompt,
    create_paid_training_client,
    decode_inkling_response,
    decode_inkling_with_meta,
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
    """Build a GSPO/Reinforce Datum with explicit mask over non-sampled cue tokens."""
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
        if r.all_match and r.sig_ok and r.fidelity_passed and r.readability_gain >= 0.70 and not bf_flags[i]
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


def compute_input_scaled_think_penalty(
    ghidra_chars: int,
    think_tokens: int,
    *,
    finished_cleanly: bool,
    max_tokens: int,
    scaled_think_penalty: float,
    truncation_penalty: float,
) -> float:
    """Compute input-proportional thinking-budget penalty.

    Prevents runaway-thinking loops on BOTH small (<500 B) and large (4–20 KB `main()`)
    functions by anchoring thinking budget to complexity while leaving ample answer room:
      - `< 4 KB`:  `target_think = clamp(320 + 0.65 * chars, 384, 3000)`
      - `>= 4 KB`: `target_think = clamp(2400 + 0.20 * (chars - 4000), 2400, min(max_tokens * 0.45, 4500))`
    so a 12 KB function must finish thinking in <= ~4,000 tokens and leave >= 6–8k tokens
    for emitting the complete C function without truncation or `{ ... }` stubs!
    """
    pen = 0.0
    if not finished_cleanly and truncation_penalty > 0.0:
        pen += truncation_penalty
    if scaled_think_penalty > 0.0 and think_tokens > 0:
        if ghidra_chars >= 4000:
            raw_target = 2400.0 + 0.20 * float(ghidra_chars - 4000)
            cap_target = min(float(max_tokens) * 0.45, 4500.0)
            target_think = min(max(2400.0, raw_target), cap_target)
        else:
            target_think = min(max(384.0, 320.0 + 0.65 * float(ghidra_chars)), min(float(max_tokens) * 0.70, 3200.0))
        if think_tokens > target_think:
            denom = max(float(max_tokens) - target_think, 1024.0)
            excess = min(1.0, (float(think_tokens) - target_think) / denom)
            pen += scaled_think_penalty * excess
    return pen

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
    keyed = []
    for i, w in enumerate(weights):
        if w <= 0.0:
            continue
        u = max(rng.random(), 1e-12)
        score = math.log(u) / w
        keyed.append((score, i))
    keyed.sort(reverse=True)
    return [i for _, i in keyed[:k]]


def compute_initial_task_weight(
    row: dict[str, Any],
    is_hard: bool,
    *,
    arch_rodata_boost: bool = False,
    firmware_boost: bool = False,
) -> float:
    """Compute initial adaptive-sampling weight for a training row."""
    sl = row.get("source_slice") or ""
    gh = row.get("ghidra_pseudo") or ""
    is_arm64 = row.get("arch") in ("aarch64", "arm64")
    is_cp = sl == "crash_parity"
    is_v10 = sl.startswith("firmware_v10")
    is_fw = is_v10 or sl.startswith("firmware_v9") or bool(row.get("mock_impl_c"))

    if firmware_boost:
        if is_v10:
            w = 9.0 if (is_arm64 or len(gh) >= 4000) else 7.5
            if len(gh) >= 8000:
                w = 11.0
            return w
        if is_fw:
            w = 5.5 if (is_arm64 or len(gh) >= 3000) else 4.5
            if len(gh) >= 4000:
                w = 6.5
            return w
        if is_arm64 and len(gh) >= 1500:
            return 3.5
        if is_arm64 and is_cp:
            return 3.0
        if is_arm64 or is_cp:
            return 2.2
        if len(gh) >= 3000:
            return 2.5
        if sl == "synth_v8_he":
            return 1.5
        return 1.2 if is_hard else 0.7

    if not arch_rodata_boost:
        return 2.0 if is_hard else 1.0
    if is_arm64 and is_cp:
        return 3.5
    if is_arm64 or is_cp:
        return 3.0
    if sl == "synth_v8_he":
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
    """In-place variance-reduced per-token KL penalty anchoring policy to a frozen reference model."""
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
    max_inflight: int = 64,
    timeout_s: float = 120.0,
) -> list[Optional[list[Optional[float]]]]:
    """Fetch reference model logprobs over full sequences in 1 high-concurrency wave."""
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
    """Mixed-prompt view sampling probabilities (defaults preserve backward compatibility)."""
    nosig_prob: float = 0.0
    rodata_drop_prob: float = 0.0
    param_regs_prob: float = 1.0
    asm_prob: float = 0.0
    hf_dialect_prob: float = 0.0
    firmware_mode_prob: float = 0.0


@dataclass(frozen=True)
class PromptMixMeta:
    drop_sig: bool
    drop_rodata: bool
    include_param_regs: bool
    include_asm: bool
    apply_hf_dialect: bool
    firmware_mode: bool = False


def build_mixed_cleanup_messages(
    row: dict[str, Any],
    task: TaskSpec,
    mix_cfg: PromptMixConfig,
    *,
    seed: int,
    step: int,
    tag: str = "train",
) -> tuple[list[dict[str, str]], PromptMixMeta]:
    """Deterministically build cleanup messages per (seed, step, tag, task_id)."""
    digest = hashlib.sha256(f"{seed}:{step}:{tag}:{task.task_id}".encode("utf-8")).digest()
    task_rng = random.Random(int.from_bytes(digest[:8], "big"))

    drop_sig = task_rng.random() < mix_cfg.nosig_prob
    drop_rodata = task_rng.random() < mix_cfg.rodata_drop_prob
    include_param_regs = task_rng.random() < mix_cfg.param_regs_prob
    include_asm = task_rng.random() < mix_cfg.asm_prob
    apply_hf_dialect = task_rng.random() < mix_cfg.hf_dialect_prob
    sl_cur = row.get("source_slice") or ""
    is_fw_row = sl_cur.startswith("firmware_v9") or sl_cur.startswith("firmware_v10") or bool(row.get("mock_impl_c"))
    firmware_mode = is_fw_row and (task_rng.random() < max(mix_cfg.firmware_mode_prob, 0.5))
    if not is_fw_row and mix_cfg.firmware_mode_prob > 0.0:
        firmware_mode = task_rng.random() < (mix_cfg.firmware_mode_prob * 0.25)

    func_name = row.get("func_name") or task.func_name
    ghidra_pseudo = row["ghidra_pseudo"]
    if apply_hf_dialect and not is_fw_row:
        ghidra_pseudo = apply_ghidra_dialect_augmentation(ghidra_pseudo, func_name, task_rng)

    # v10 large-function alignment: route >=4KB functions to concise conservative mode in training so
    # training matches production `route_function_policy`!
    conservative_mode = len(ghidra_pseudo) >= 4000 and firmware_mode

    target_sig = None if drop_sig else (row.get("sig_proto") or task.signature.c_prototype(task.func_name))
    target_func_name = func_name if drop_sig else None
    rodata = None if drop_rodata else row.get("rodata")
    param_regs = row.get("param_regs") if include_param_regs else None
    asm_snippet = (row.get("asm") or row.get("asm_snippet")) if include_asm else None
    callee_summaries = row.get("callee_summaries") or None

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
        callee_summaries=callee_summaries,
        firmware_mode=firmware_mode,
        conservative_mode=conservative_mode,
    )
    meta = PromptMixMeta(
        drop_sig=drop_sig,
        drop_rodata=drop_rodata,
        include_param_regs=include_param_regs,
        include_asm=include_asm,
        apply_hf_dialect=apply_hf_dialect and not is_fw_row,
        firmware_mode=firmware_mode,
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
    ref_r = compile_and_run_single(
        task.ref_code,
        task.signature,
        probe,
        extra_deps=task.extra_deps,
        mock_impl_c=task.mock_impl_c,
        sanitizers=True,
    )
    if not ref_r.compiled or ref_r.outputs is None:
        return []
    cand_r = compile_and_run_single(
        cand_code,
        task.signature,
        probe,
        extra_deps=task.extra_deps,
        mock_impl_c=task.mock_impl_c,
        sanitizers=True,
    )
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
    firmware_mode: bool = False,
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
        gh_cur = row["ghidra_pseudo"]
        cons_dev = firmware_mode and len(gh_cur) >= 4000
        eff_dev = effort
        if firmware_mode and not direct_mode:
            if len(gh_cur) >= 10000:
                eff_dev = min(effort, 0.25)
            elif len(gh_cur) >= 4000:
                eff_dev = min(effort, 0.35)
        msgs = build_cleanup_messages(
            gh_cur,
            target_signature=target_sig,
            extra_deps=row.get("extra_deps", ""),
            rodata=row.get("rodata"),
            stack_layout=row.get("stack_layout"),
            arch=row.get("arch"),
            asm_snippet=(row.get("asm") or row.get("asm_snippet")) if include_asm else None,
            param_regs=row.get("param_regs") if include_param_regs else None,
            target_func_name=target_func_name,
            callee_summaries=row.get("callee_summaries") or None,
            firmware_mode=firmware_mode,
            conservative_mode=cons_dev,
        )
        prompts_dev.append(build_inkling_prompt(renderer, msgs, effort=eff_dev, direct_mode=direct_mode))
    inflight = max(max_inflight, 32) if max_inflight > 0 else 32
    timeout_s = 120.0 if direct_mode else (540.0 if max_tokens >= 6000 else 300.0)
    print(f"  [{metric_prefix}] streaming {len(prompts_dev)} prompts (inflight={inflight}, timeout={int(timeout_s)}s)...", flush=True)

    enforce_sig = True if no_signature else eval_cfg.enforce_same_tu_sig
    close_think_toks = (
        tokenizer.encode("\nI have traced the complete logic. Final clean C function:\n", add_special_tokens=False)
        + [200004]
    ) if (budget_forcing and not direct_mode) else []
    sp_bf = types.SamplingParams(
        max_tokens=bf_max_tokens,
        temperature=0.0,
        stop=renderer.get_stop_sequences(),
    )
    decode_lock = threading.Lock()
    unfinished_cnt = 0
    bf_cnt = 0
    total_toks = 0
    score_futs_by_idx: dict[int, Future] = {}

    def _sample_dev_one(idx_d: int) -> tuple[int, str, bool, int, bool]:
        sr = None
        for attempt in range(4):
            try:
                sr = sampling_client.sample(
                    prompt=prompts_dev[idx_d], num_samples=1, sampling_params=sampling_params
                ).result(timeout=timeout_s)
                break
            except Exception as e:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
        if not sr or not sr.sequences:
            return idx_d, "", False, 0, False
        seq = sr.sequences[0]
        n_tok = len(seq.tokens)
        with decode_lock:
            txt, finished_cleanly, _, _ = decode_inkling_with_meta(
                renderer, tokenizer, seq.tokens, direct_mode=direct_mode
            )
        used_bf = False
        if (not finished_cleanly) and close_think_toks and len(seq.tokens) >= 32:
            toks_clean = list(seq.tokens)
            while toks_clean and toks_clean[-1] in (200006, 200010):
                toks_clean.pop()
            cont_prompt = prompts_dev[idx_d].append(
                types.EncodedTextChunk(tokens=toks_clean + close_think_toks)
            )
            used_bf = True
            for attempt in range(3):
                try:
                    bsr = sampling_client.sample(
                        prompt=cont_prompt, num_samples=1, sampling_params=sp_bf
                    ).result(timeout=360.0)
                    if bsr is not None and bsr.sequences:
                        n_tok += len(bsr.sequences[0].tokens)
                        with decode_lock:
                            txt = tokenizer.decode(bsr.sequences[0].tokens, skip_special_tokens=True)
                    break
                except Exception:
                    time.sleep(min(15.0, 2.0 * (attempt + 1)))
        return idx_d, txt, finished_cleanly, n_tok, used_bf

    if prompts_dev:
        with ThreadPoolExecutor(max_workers=max(1, min(inflight, len(prompts_dev)))) as ex:
            futs = [ex.submit(_sample_dev_one, i) for i in range(len(prompts_dev))]
            for fut in as_completed(futs):
                idx_d, txt, fin_ok, n_tok, used_bf = fut.result()
                total_toks += n_tok
                if not fin_ok:
                    unfinished_cnt += 1
                if used_bf:
                    bf_cnt += 1
                _, task = dev_items[idx_d]
                score_futs_by_idx[idx_d] = pool.submit(_score_eval_worker, txt, task, seed, eval_cfg, enforce_sig)

    print(
        f"  [{metric_prefix}] stream done; unfinished={unfinished_cnt}/{len(prompts_dev)}, "
        f"bf_jobs={bf_cnt}, mean_tok={total_toks/max(len(prompts_dev),1):.0f}",
        flush=True,
    )

    rbs: list[RewardBreakdown] = []
    r2is: list[float] = []
    for idx_d in range(len(dev_items)):
        rb, r2i_v = score_futs_by_idx[idx_d].result()
        rbs.append(rb)
        r2is.append(r2i_v)
    n = max(len(rbs), 1)
    compiled = [r for r in rbs if r.compiled]
    cp_tasks = [r for r in rbs if r.n_crash_cases > 0]
    phantom_bugs = [r for r in compiled if not r.all_match]
    pfx = metric_prefix
    return {
        f"{pfx}/n": len(rbs),
        f"{pfx}/reward": round(sum(r.total_reward for r in rbs) / n, 4),
        f"{pfx}/compile_rate": round(len(compiled) / n, 4),
        f"{pfx}/all_match_rate": round(sum(1 for r in rbs if r.all_match) / n, 4),
        f"{pfx}/mean_pass_rate": round(sum(r.pass_rate for r in rbs) / n, 4),
        f"{pfx}/fidelity_pass_rate": round(sum(1 for r in compiled if r.fidelity_passed) / max(len(compiled), 1), 4),
        f"{pfx}/phantom_bug_rate": round(len(phantom_bugs) / max(len(compiled), 1), 4),
        f"{pfx}/unfinished_rate": round(unfinished_cnt / n, 4),
        f"{pfx}/mean_tokens": round(total_toks / n, 1),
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
    firmware_dev_items: Optional[list[tuple[dict[str, Any], TaskSpec]]] = None,
    include_param_regs: bool = True,
    include_asm: bool = False,
    seed: int = 9999,
    budget_forcing: bool = False,
    bf_max_tokens: int = 1600,
    max_inflight: int = 0,
) -> tuple[dict[str, float], float]:
    """Run standard dev, optional zero-sig dev, and optional adversarial firmware dev CONCURRENTLY."""
    specs: list[tuple[str, list[tuple[dict[str, Any], TaskSpec]], RewardConfig, bool, bool, int, bool]] = [
        ("dev", dev_items, eval_cfg, False, False, seed, budget_forcing),
    ]
    if dev_nosig_eval:
        specs.append(("dev_nosig", dev_items, replace(eval_cfg, enforce_same_tu_sig=True), True, False, seed, budget_forcing))
    if firmware_dev_items:
        specs.append((
            "dev_fw",
            firmware_dev_items,
            replace(eval_cfg, enforce_same_tu_sig=True, use_fidelity_gate=True, callee_drop_hard_fail=True),
            True,
            True,
            seed + 17,
            False,  # Strictly measure clean single-pass firmware fidelity without blind BF!
        ))

    results: dict[str, dict[str, float]] = {}
    if len(specs) == 1:
        pfx, items_s, cfg_s, nosig_s, fw_s, seed_s, bf_s = specs[0]
        results[pfx] = run_dev_eval(
            sampling_client, renderer, tokenizer, items_s, pool,
            effort=effort, direct_mode=direct_mode, max_tokens=max_tokens,
            eval_cfg=cfg_s, seed=seed_s, no_signature=nosig_s,
            include_param_regs=include_param_regs, include_asm=include_asm,
            firmware_mode=fw_s, metric_prefix=pfx,
            budget_forcing=bf_s, bf_max_tokens=bf_max_tokens,
            max_inflight=max_inflight,
        )
    else:
        with ThreadPoolExecutor(max_workers=len(specs)) as ex:
            fmap = {
                ex.submit(
                    run_dev_eval,
                    sampling_client, renderer, tokenizer, items_s, pool,
                    effort=effort, direct_mode=direct_mode, max_tokens=max_tokens,
                    eval_cfg=cfg_s, seed=seed_s, no_signature=nosig_s,
                    include_param_regs=include_param_regs, include_asm=include_asm,
                    firmware_mode=fw_s, metric_prefix=pfx,
                    budget_forcing=bf_s, bf_max_tokens=bf_max_tokens,
                    max_inflight=max_inflight,
                ): pfx
                for pfx, items_s, cfg_s, nosig_s, fw_s, seed_s, bf_s in specs
            }
            for fut in as_completed(fmap):
                results[fmap[fut]] = fut.result()

    merged: dict[str, float] = {}
    for pfx in ("dev", "dev_nosig", "dev_fw"):
        if pfx in results:
            merged.update(results[pfx])

    components: list[float] = [results["dev"]["dev/reward"]]
    if "dev_nosig" in results:
        components.append(results["dev_nosig"]["dev_nosig/reward"])

    if "dev_fw" in results:
        base_avg = sum(components) / len(components)
        combined = round(0.50 * base_avg + 0.50 * results["dev_fw"]["dev_fw/reward"], 4)
        merged["dev/combined_reward"] = combined
        return merged, combined

    combined = round(sum(components) / len(components), 4)
    merged["dev/combined_reward"] = combined
    return merged, combined


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Tinker Paid GSPO/RLVR trainer for Rosetta Decompiler Cleanup")
    ap.add_argument("--run_name", type=str, required=True)
    ap.add_argument("--train_jsonl", type=str, default=str(repo_root / "datasets_built/train_rl_v9.jsonl"))
    ap.add_argument("--dev_jsonl", type=str, default=str(repo_root / "datasets_built/dev_rl_v4.jsonl"))
    ap.add_argument("--firmware_dev_jsonl", type=str, default="", help="Optional adversarial firmware dev split for joint selection")
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs"))
    ap.add_argument("--model_id", type=str, default=DEFAULT_PAID_MODEL_ID, help="Paid Tinker model ID (default: Inkling-2-Mini:peft:262144)")
    ap.add_argument(
        "--init_checkpoint",
        "--warm_start_state",
        dest="init_checkpoint",
        type=str,
        default="",
        help="Optional Tinker sampler_weights or state path to warm-start from (promoted onto --model_id)",
    )
    ap.add_argument("--loss_fn", type=str, default="gspo", choices=["stable_reinforce", "gspo", "cispo", "importance_sampling"])
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=60)
    ap.add_argument("--max_tokens", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--effort", type=float, default=0.45)
    ap.add_argument("--thinking_mode", action="store_true", help="Allow thinking tokens instead of direct-text prefill")
    ap.add_argument("--curriculum", action="store_true", help="O0/O1 for first 35%% of steps, then all O0..O3")
    ap.add_argument("--adv_fuzz_every", type=int, default=0, help="Run adversarial diff-fuzz mining every N steps (0=off)")
    ap.add_argument("--eval_every", type=int, default=15)
    ap.add_argument("--eval_subset", type=int, default=48)
    ap.add_argument("--save_every", type=int, default=20)
    ap.add_argument("--no_save_state", action="store_true", help="Skip saving optimizer state checkpoint")
    ap.add_argument("--cosine_lr", action="store_true")
    ap.add_argument("--min_lr_ratio", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    # Prompt mixing
    ap.add_argument("--nosig_prob", type=float, default=0.75)
    ap.add_argument("--rodata_drop_prob", type=float, default=0.10)
    ap.add_argument("--param_regs_prob", type=float, default=0.85)
    ap.add_argument("--asm_prob", type=float, default=0.50)
    ap.add_argument("--hf_dialect_prob", type=float, default=0.20)
    ap.add_argument("--firmware_mode_prob", type=float, default=0.85)
    ap.add_argument("--dev_nosig_eval", action="store_true")
    # Task weighting & length calibration
    ap.add_argument("--hard_boost", action="store_true")
    ap.add_argument("--arch_rodata_boost", action="store_true")
    ap.add_argument("--firmware_boost", action="store_true", help="Heavily prioritize v9 firmware/aarch64/large tasks")
    ap.add_argument("--firmware_batch_frac", type=float, default=0.0, help="Guarantee this fraction of each RL batch comes from firmware_v9 tasks (e.g. 0.50)")
    ap.add_argument("--think_len_penalty", type=float, default=0.0, help="Legacy flat penalty above 2200 tokens")
    ap.add_argument("--scaled_think_penalty", type=float, default=0.12, help="v9 input-proportional overthinking penalty (applied to ALL rollouts)")
    ap.add_argument("--truncation_penalty", type=float, default=0.20, help="v9 penalty for failing to finish thinking cleanly within max_tokens")
    # v5-v9 RLVR reward & environment flags
    ap.add_argument("--v5_reward", action="store_true")
    ap.add_argument("--v5_hard_oracle", action="store_true")
    ap.add_argument("--v9_fidelity", action="store_true", help="Enable v9 static semantic-fidelity gate & callee-drop hard fail in reward")
    ap.add_argument("--callee_drop_hard_fail", action="store_true", help="Hard zero reward when candidate drops any FUN_* callee")
    ap.add_argument("--train_budget_forcing", action="store_true", help="Optional training-time BF (disabled by default in v9 so model learns to finish cleanly!)")
    ap.add_argument("--bf_max_tokens", type=int, default=1600)
    ap.add_argument("--bf_penalty", type=float, default=0.25)
    ap.add_argument("--dev_budget_forcing", action="store_true")
    ap.add_argument("--effort_choices", type=str, default="", help="Comma-separated per-group effort choices (e.g. '0.35,0.55,0.75')")
    ap.add_argument("--adaptive_sampling", action="store_true")
    ap.add_argument("--concise_bonus", type=float, default=0.08)
    ap.add_argument("--min_adv_threshold", type=float, default=1e-6)
    ap.add_argument("--max_inflight", type=int, default=16)
    ap.add_argument("--save_best_state", action="store_true")
    ap.add_argument("--prune_old_best", action="store_true")
    ap.add_argument("--seq_norm_adv", action="store_true")
    ap.add_argument("--dynamic_resample", action="store_true")
    ap.add_argument("--target_active_groups", type=int, default=0)
    ap.add_argument("--num_substeps", type=int, default=1)
    ap.add_argument("--clip_low_threshold", type=float, default=0.0)
    ap.add_argument("--clip_high_threshold", type=float, default=0.0)
    ap.add_argument("--kl_coef", type=float, default=0.03)
    ap.add_argument("--ref_checkpoint", type=str, default="")
    # Ablations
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

    print(f"[{args.run_name}] Paid model={args.model_id} | init={args.init_checkpoint or 'fresh'}")
    print(f"[{args.run_name}] Loading train={args.train_jsonl}, dev={args.dev_jsonl}, fw_dev={args.firmware_dev_jsonl or 'none'}")
    train_rows = load_jsonl(args.train_jsonl)
    dev_rows = load_jsonl(args.dev_jsonl)
    fw_dev_rows = load_jsonl(args.firmware_dev_jsonl) if args.firmware_dev_jsonl else []

    train_items: list[tuple[dict[str, Any], TaskSpec]] = []
    for r in train_rows:
        if args.no_crash_parity and r.get("source_slice") == "crash_parity":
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

    fw_dev_items: list[tuple[dict[str, Any], TaskSpec]] = []
    for r in fw_dev_rows[: args.eval_subset]:
        ts = row_to_task_spec(r)
        if ts is not None:
            if not ts.rodata and r.get("rodata"):
                ts.rodata = dict(r["rodata"])
            fw_dev_items.append((r, ts))

    print(f"[{args.run_name}] Loaded {len(train_items)} train tasks, {len(dev_items)} dev tasks, {len(fw_dev_items)} fw_dev tasks", flush=True)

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

    use_v5 = args.v5_reward or args.v9_fidelity
    if use_v5:
        reward_cfg = RewardConfig(
            compile_bonus=0.10,
            behaviour_weight=0.55,
            exact_match_bonus=0.18,
            readability_weight=0.17,
            crash_parity_weight=0.35 if args.v5_hard_oracle else 0.25,
            asan_normal_crash_penalty=0.18 if args.v9_fidelity else (0.15 if args.v5_hard_oracle else 0.10),
            strict_artifact_decay=True,
            graded_same_tu_sig=True,
            use_dict_train_inputs=True,
            n_dict_inputs=12 if args.v5_hard_oracle else 8,
            use_sanitizers=not args.no_sanitizers,
            use_fresh_seeds=not args.no_fresh_seeds,
            use_readability_term=not args.no_readability,
            use_invention_penalty=not args.no_inventions,
            n_fuzz_inputs=20 if args.v5_hard_oracle else 14,
            n_fresh_inputs=(20 if args.v5_hard_oracle else 14) if not args.no_fresh_seeds else 0,
            use_fidelity_gate=args.v9_fidelity,
            fidelity_penalty_cap=0.50,
            hard_fidelity_zero_readability=True,
            callee_drop_hard_fail=args.callee_drop_hard_fail or args.v9_fidelity,
        )
        strict_eval_cfg = RewardConfig(
            compile_bonus=0.10,
            behaviour_weight=0.55,
            exact_match_bonus=0.18,
            readability_weight=0.17,
            asan_normal_crash_penalty=0.15,
            strict_artifact_decay=True,
            graded_same_tu_sig=False,
            use_sanitizers=True,
            use_fresh_seeds=True,
            use_readability_term=True,
            use_invention_penalty=True,
            n_fuzz_inputs=16,
            n_fresh_inputs=16,
            use_fidelity_gate=args.v9_fidelity,
            callee_drop_hard_fail=args.callee_drop_hard_fail or args.v9_fidelity,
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
        strict_eval_cfg = RewardConfig(
            use_sanitizers=True,
            use_fresh_seeds=True,
            use_readability_term=True,
            use_invention_penalty=True,
            n_fuzz_inputs=16,
            n_fresh_inputs=16,
        )

    tok_hf = "thinkingmachines/Inkling-2-Small" if "Inkling-2-Small" in args.model_id else BASE_HF_ID
    tokenizer = get_tokenizer(tok_hf)
    renderer = TmlV0Renderer(tokenizer)

    service_client = tinker.ServiceClient()
    training_client = create_paid_training_client(
        service_client,
        model_id=args.model_id,
        init_checkpoint=args.init_checkpoint,
        lora_rank=args.lora_rank,
    )
    print(f"[{args.run_name}] Training client ready: {training_client.get_info()}", flush=True)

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
            print(f"[{args.run_name}] Loading frozen KL anchor ref={args.ref_checkpoint} (kl_coef={args.kl_coef})", flush=True)
            ref_kl_client = get_sampling_client(service_client, model_path=args.ref_checkpoint)
        else:
            print(f"[{args.run_name}] Using initial student weights as frozen KL anchor (kl_coef={args.kl_coef})", flush=True)
            ref_kl_client = training_client.save_weights_and_get_sampling_client(record_stability_info=False).result()

    direct_mode = not args.thinking_mode
    effort_choices = [float(x.strip()) for x in args.effort_choices.split(",") if x.strip()] if args.effort_choices else []
    train_inflight = int(args.max_inflight) if int(args.max_inflight) > 0 else (24 if direct_mode else 16)
    dev_inflight = max(train_inflight, 16)
    bf_inflight = max(train_inflight, 16)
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
        dev_m0, best_dev_score = run_dev_eval_suite(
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
            firmware_dev_items=fw_dev_items or None,
            include_param_regs=dev_include_pregs,
            include_asm=dev_include_asm,
            budget_forcing=args.dev_budget_forcing,
            max_inflight=dev_inflight,
        )
        print(f"[{args.run_name}] Step 0 dev: {json.dumps(dev_m0)}", flush=True)
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": 0, **dev_m0}) + "\n")

        def _is_hard_task(item: tuple[dict[str, Any], TaskSpec]) -> bool:
            r, ts = item
            gh = r.get("ghidra_pseudo", "") or ""
            sp = r.get("sig_proto", "") or ""
            sl = r.get("source_slice", "") or ""
            return (
                r.get("opt") in ("O2", "O3")
                or sl.startswith("firmware_v9")
                or sl.startswith("firmware_v10")
                or sl in ("crash_parity", "realworld_cve", "v2_arm64_core", "train_struct", "train_rich_abi", "arm64_slice", "struct_slice", "rich_abi_slice")
                or len(gh) >= 2000
                or any(k in gh for k in ("malloc", "calloc", "realloc", "FUN_", "auStack_", "alloca", "CONCAT", "SUB", "ZEXT", "SEXT", "SBORROW", "SCARRY", "NEON_f"))
                or "**" in sp
                or "float" in sp
                or "double" in sp
            )

        easy_pool = [it for it in train_items if it[0].get("opt") in ("O0", "O1")]
        full_pool = list(train_items)
        if args.hard_boost and not args.adaptive_sampling:
            hard_items = [it for it in train_items if _is_hard_task(it)]
            full_pool = train_items + hard_items
        task_weights: list[float] = []
        if args.adaptive_sampling:
            for it in train_items:
                r0, _ = it
                is_hard = _is_hard_task(it) or "struct" in (r0.get("extra_deps", "") or "")
                task_weights.append(
                    compute_initial_task_weight(
                        r0,
                        is_hard,
                        arch_rodata_boost=args.arch_rodata_boost,
                        firmware_boost=args.firmware_boost,
                    )
                )
            print(
                f"[{args.run_name}] --adaptive_sampling enabled over {len(train_items)} tasks "
                f"(firmware_boost={args.firmware_boost}, arch_rodata_boost={args.arch_rodata_boost}, "
                f"firmware_batch_frac={args.firmware_batch_frac})",
                flush=True,
            )
        fw_item_idxs = [
            i for i, (r0, _) in enumerate(train_items)
            if (r0.get("source_slice") or "").startswith("firmware_v9")
            or (r0.get("source_slice") or "").startswith("firmware_v10")
            or bool(r0.get("mock_impl_c"))
        ]
        non_fw_item_idxs = [i for i in range(len(train_items)) if i not in set(fw_item_idxs)]
        curriculum_switch = int(args.max_steps * 0.35) if args.curriculum else 0
        loss_fn_config: dict[str, float] | None = None
        if args.clip_low_threshold > 0.0 or args.clip_high_threshold > 0.0:
            loss_fn_config = {}
            if args.clip_low_threshold > 0.0:
                loss_fn_config["clip_low_threshold"] = float(args.clip_low_threshold)
            if args.clip_high_threshold > 0.0:
                loss_fn_config["clip_high_threshold"] = float(args.clip_high_threshold)
        target_active = int(args.target_active_groups) if int(args.target_active_groups) > 0 else max(1, int(0.75 * args.batch_size))

        def _run_wave(
            wave_batch: list[tuple[dict[str, Any], TaskSpec]],
            wave_idxs: list[int],
            *,
            step_num: int,
            wave_tag: str,
        ) -> tuple[list[Any], list[PromptMixMeta], int, int]:
            """Stream Tinker group sampling overlapped with immediate local ProcessPoolExecutor verification!"""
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
                # Cap effort on >=4KB functions during training to train concise bounded thinking matching deployment
                gh_len_cur = len(row.get("ghidra_pseudo") or "")
                if gh_len_cur >= 10000:
                    grp_effort = min(grp_effort, 0.25)
                elif gh_len_cur >= 4000:
                    grp_effort = min(grp_effort, 0.35)
                w_prompts.append(build_inkling_prompt(renderer, msgs, effort=grp_effort, direct_mode=direct_mode))
            decode_lock = threading.Lock()
            sp_bf = types.SamplingParams(
                max_tokens=args.bf_max_tokens,
                temperature=0.0,
                stop=renderer.get_stop_sequences(),
            )

            def _sample_group_one(b_idx: int) -> tuple[int, Any, list[list[int]], list[list[float]], list[list[float]], list[str], list[str], list[bool], list[bool], list[int], int, int]:
                prompt = w_prompts[b_idx]
                sr = None
                for attempt in range(4):
                    try:
                        sr = sampling_client.sample(
                            prompt=prompt, num_samples=args.group_size, sampling_params=sampling_params
                        ).result(timeout=train_timeout_s)
                        break
                    except Exception as e:
                        wait = min(15.0, 2.0 * (attempt + 1))
                        print(
                            f"  [tinker_retry] idx={b_idx} attempt={attempt+1}/4 err={type(e).__name__}: {str(e)[:120]} (sleep {wait}s)",
                            flush=True,
                        )
                        time.sleep(wait)
                if sr is None:
                    return b_idx, None, [], [], [], [], [], [], [], [], 0, 0

                toks_g: list[list[int]] = []
                lps_g: list[list[float]] = []
                masks_g: list[list[float]] = []
                sids_g: list[str] = []
                txts_g: list[str] = []
                bf_g: list[bool] = []
                fin_g: list[bool] = []
                think_lens_g: list[int] = []
                n_unfin = 0
                n_bf = 0
                for seq in sr.sequences:
                    t1 = list(seq.tokens)
                    lp1 = list(seq.logprobs or [0.0] * len(t1))
                    if len(lp1) != len(t1):
                        lp1 = [0.0] * len(t1)
                    with decode_lock:
                        txt, finished_cleanly, think_toks, _ = decode_inkling_with_meta(
                            renderer, tokenizer, t1, direct_mode=direct_mode
                        )
                    if not finished_cleanly:
                        n_unfin += 1
                    used_bf = False
                    tok_seq = t1
                    lp_seq = lp1
                    mask_seq = [1.0] * len(t1)
                    if close_think_toks and (not finished_cleanly) and len(t1) >= 32:
                        t1_clean = list(t1)
                        lp1_clean = list(lp1)
                        while t1_clean and t1_clean[-1] in (200006, 200010):
                            t1_clean.pop()
                            if lp1_clean:
                                lp1_clean.pop()
                        cont_prompt = prompt.append(types.EncodedTextChunk(tokens=t1_clean + close_think_toks))
                        for b_att in range(3):
                            try:
                                bsr = sampling_client.sample(
                                    prompt=cont_prompt, num_samples=1, sampling_params=sp_bf
                                ).result(timeout=360.0)
                                if bsr is not None and bsr.sequences:
                                    seq2 = bsr.sequences[0]
                                    t2 = list(seq2.tokens)
                                    lp2 = list(seq2.logprobs or [0.0] * len(t2))
                                    if len(lp2) != len(t2):
                                        lp2 = [0.0] * len(t2)
                                    tok_seq = t1_clean + close_think_toks + t2
                                    lp_seq = lp1_clean + [0.0] * len(close_think_toks) + lp2
                                    mask_seq = [1.0] * len(t1_clean) + [0.0] * len(close_think_toks) + [1.0] * len(t2)
                                    with decode_lock:
                                        txt = tokenizer.decode(t2, skip_special_tokens=True)
                                    used_bf = True
                                    n_bf += 1
                                break
                            except Exception:
                                time.sleep(min(15.0, 2.0 * (b_att + 1)))
                    toks_g.append(tok_seq)
                    lps_g.append(lp_seq)
                    masks_g.append(mask_seq)
                    sids_g.append(seq.sequence_id)
                    txts_g.append(txt)
                    bf_g.append(used_bf)
                    fin_g.append(finished_cleanly)
                    think_lens_g.append(think_toks)
                return b_idx, sr, toks_g, lps_g, masks_g, sids_g, txts_g, bf_g, fin_g, think_lens_g, n_bf, n_unfin

            w_verify_by_idx: dict[int, Any] = {}
            w_bf_used = 0
            w_unfinished = 0
            n_wave = len(wave_batch)
            if n_wave > 0:
                with ThreadPoolExecutor(max_workers=max(1, min(max(train_inflight, n_wave), n_wave))) as ex:
                    sfuts = [ex.submit(_sample_group_one, i) for i in range(n_wave)]
                    for sf in as_completed(sfuts):
                        b_idx, sr, toks_g, lps_g, masks_g, sids_g, txts_g, bf_g, fin_g, think_lens_g, n_bf, n_unfin = sf.result()
                        w_bf_used += n_bf
                        w_unfinished += n_unfin
                        if sr is None:
                            continue
                        row, task = wave_batch[b_idx]
                        meta = w_metas[b_idx]
                        t_orig_idx = wave_idxs[b_idx] if b_idx < len(wave_idxs) else -1
                        # Submit CPU bwrap/clang verification IMMEDIATELY as each prompt returns from Tinker!
                        v_fut = pool.submit(
                            _score_group_worker,
                            txts_g,
                            task,
                            args.seed * 10000 + step_num,
                            reward_cfg,
                            meta.drop_sig,
                        )
                        w_verify_by_idx[b_idx] = (
                            t_orig_idx, v_fut, w_prompts[b_idx], toks_g, lps_g, masks_g,
                            sids_g, txts_g, bf_g, fin_g, think_lens_g, row, task, meta,
                        )

            w_verify = [w_verify_by_idx[i] for i in sorted(w_verify_by_idx.keys())]
            return w_verify, w_metas, w_bf_used, w_unfinished

        for step in range(1, args.max_steps + 1):
            t_step = time.perf_counter()
            if args.adaptive_sampling and not (args.curriculum and step <= curriculum_switch and len(easy_pool) >= args.batch_size):
                if args.firmware_batch_frac > 0.0 and fw_item_idxs and non_fw_item_idxs:
                    n_fw = min(len(fw_item_idxs), max(1, int(round(args.batch_size * args.firmware_batch_frac))))
                    n_std = min(len(non_fw_item_idxs), max(0, args.batch_size - n_fw))
                    fw_w = [task_weights[i] for i in fw_item_idxs]
                    std_w = [task_weights[i] for i in non_fw_item_idxs]
                    picked_fw = [fw_item_idxs[k] for k in _sample_weighted_indices(fw_w, n_fw, rng)]
                    picked_std = [non_fw_item_idxs[k] for k in _sample_weighted_indices(std_w, n_std, rng)]
                    batch_idxs = picked_fw + picked_std
                    rng.shuffle(batch_idxs)
                else:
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

            t_samp0 = time.perf_counter()
            verify_jobs, metas_batch, bf_used_total, unfinished_total = _run_wave(
                batch, batch_idxs, step_num=step, wave_tag="train"
            )

            groups_datums: list[list[types.Datum]] = []
            all_rbs: list[RewardBreakdown] = []
            sig_rbs: list[RewardBreakdown] = []
            nosig_rbs: list[RewardBreakdown] = []
            fw_rbs: list[RewardBreakdown] = []
            degenerate_groups = 0
            total_gen_tokens = 0
            adv_candidates: list[tuple[str, TaskSpec]] = []

            def _process_verify_jobs(v_jobs: list[Any]) -> None:
                nonlocal degenerate_groups, total_gen_tokens
                for t_orig_idx, v_fut, prompt, toks_g, lps_g, masks_g, sids_g, txts_g, bf_g, fin_g, think_lens_g, row, task, meta in v_jobs:
                    rbs: list[RewardBreakdown] = v_fut.result()
                    all_rbs.extend(rbs)
                    if meta.drop_sig:
                        nosig_rbs.extend(rbs)
                    else:
                        sig_rbs.extend(rbs)
                    sl_v = row.get("source_slice") or ""
                    if sl_v.startswith("firmware_v9") or sl_v.startswith("firmware_v10") or bool(row.get("mock_impl_c")):
                        fw_rbs.extend(rbs)
                    concise_bonuses = compute_concise_bonuses(rbs, toks_g, bf_g, args.concise_bonus)
                    gh_chars = len(task.ghidra_code)
                    rewards_g = []
                    for r, tok_seq, is_bf, fin_ok, think_t, c_bon in zip(
                        rbs, toks_g, bf_g, fin_g, think_lens_g, concise_bonuses
                    ):
                        rew = r.total_reward
                        if (not direct_mode) and args.think_len_penalty > 0.0 and r.all_match and len(tok_seq) > 2200:
                            excess = min(1.0, (len(tok_seq) - 2200) / max(args.max_tokens - 2200, 1000))
                            rew = max(0.0, rew - args.think_len_penalty * excess)
                        if not direct_mode:
                            t_pen = compute_input_scaled_think_penalty(
                                gh_chars,
                                think_t,
                                finished_cleanly=fin_ok,
                                max_tokens=args.max_tokens,
                                scaled_think_penalty=args.scaled_think_penalty,
                                truncation_penalty=args.truncation_penalty,
                            )
                            rew = max(-0.20, rew - t_pen)
                        if is_bf and args.bf_penalty > 0.0:
                            rew = max(-0.20, rew - args.bf_penalty)
                        if c_bon > 0.0 and fin_ok:
                            rew = min(1.0, rew + c_bon)
                        rewards_g.append(rew)
                    mean_r = sum(rewards_g) / len(rewards_g)
                    advantages_g = [r - mean_r for r in rewards_g]
                    total_gen_tokens += sum(len(t) for t in toks_g)

                    if args.adaptive_sampling and 0 <= t_orig_idx < len(task_weights):
                        match_rate = sum(1 for r in rbs if r.all_match and r.fidelity_passed) / max(len(rbs), 1)
                        spread = max(rewards_g) - min(rewards_g)
                        has_issue = any(
                            r.n_cand_crashes > 0 or (not r.fidelity_passed) or (r.n_crash_cases > 0 and r.crash_parity_rate < 1.0)
                            for r in rbs
                        )
                        if match_rate == 1.0 and mean_r >= 0.92 and all(fin_g):
                            task_weights[t_orig_idx] = max(0.05, task_weights[t_orig_idx] * 0.15)
                        elif (0.0 < match_rate < 1.0) or (spread >= 0.10) or (has_issue and spread >= 0.05):
                            task_weights[t_orig_idx] = 6.0 if args.firmware_boost else 4.0
                        elif match_rate == 0.0 and spread < 0.05:
                            task_weights[t_orig_idx] = max(0.4, task_weights[t_orig_idx] * 0.75)

                    for txt, rb in zip(txts_g, rbs):
                        if rb.all_match and rb.compiled and len(adv_candidates) < 8:
                            adv_candidates.append((extract_c_code(txt, target_name=task.func_name), task))
                            break

                    if max(abs(a) for a in advantages_g) < args.min_adv_threshold:
                        degenerate_groups += 1
                        continue

                    eff_advantages = (
                        scale_seq_normalized_advantages(advantages_g, masks_g)
                        if args.seq_norm_adv
                        else advantages_g
                    )
                    grp_datums: list[types.Datum] = []
                    for sampled_tokens, logprobs, tok_mask, advantage, seq_id in zip(
                        toks_g, lps_g, masks_g, eff_advantages, sids_g
                    ):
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
                need_n = min(max(6, target_active - len(groups_datums) + 3), 12)
                if args.adaptive_sampling and task_weights:
                    masked_w = [0.0 if i in set(batch_idxs) else w for i, w in enumerate(task_weights)]
                    topup_idxs = _sample_weighted_indices(masked_w, need_n, rng)
                    topup_batch = [train_items[i] for i in topup_idxs]
                else:
                    topup_idxs = []
                    topup_batch = rng.sample(full_pool, k=min(need_n, len(full_pool)))
                if topup_batch:
                    topup_groups = len(topup_batch)
                    tu_verify, tu_metas, tu_bf, tu_unfin = _run_wave(
                        topup_batch, topup_idxs, step_num=step, wave_tag="train_topup"
                    )
                    metas_batch.extend(tu_metas)
                    bf_used_total += tu_bf
                    unfinished_total += tu_unfin
                    verify_jobs.extend(tu_verify)
                    _process_verify_jobs(tu_verify)

            sample_s = time.perf_counter() - t_samp0
            datums_D: list[types.Datum] = [d for grp in groups_datums for d in grp]
            kl_metrics: dict[str, float] = {}
            if ref_kl_client is not None and datums_D:
                ref_lps_D = _compute_ref_logprobs_batch(ref_kl_client, datums_D, max_inflight=max(bf_inflight, 64))
                kl_metrics = apply_kl_anchor_to_datums(datums_D, ref_lps_D, kl_coef=args.kl_coef)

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

            adv_found = 0
            if args.adv_fuzz_every > 0 and step % args.adv_fuzz_every == 0 and adv_candidates:
                adv_futs = [
                    (pool.submit(_adv_diff_fuzz_worker, cc, tspec, args.seed * 100000 + step * 31 + idx), tspec)
                    for idx, (cc, tspec) in enumerate(adv_candidates)
                ]
                for af, tspec in adv_futs:
                    ces = af.result()
                    if ces:
                        tspec.corpus_train = ces + tspec.corpus_train[:20]
                        adv_found += len(ces)

            n_tot = max(len(all_rbs), 1)
            n_meta = max(len(metas_batch), 1)
            compiled = [r for r in all_rbs if r.compiled]
            cp_rbs = [r for r in all_rbs if r.n_crash_cases > 0]
            step_metrics: dict[str, Any] = {
                "step": step,
                "train/reward": round(sum(r.total_reward for r in all_rbs) / n_tot, 4),
                "train/compile_rate": round(len(compiled) / n_tot, 4),
                "train/all_match_rate": round(sum(1 for r in all_rbs if r.all_match) / n_tot, 4),
                "train/fidelity_pass_rate": round(sum(1 for r in compiled if r.fidelity_passed) / max(len(compiled), 1), 4),
                "train/unfinished_rate": round(unfinished_total / n_tot, 4),
                "train/mean_pass_rate": round(sum(r.pass_rate for r in all_rbs) / n_tot, 4),
                "train/readability_gain": round(sum(r.readability_gain for r in compiled) / max(len(compiled), 1), 4),
                "train/mean_inventions": round(sum(r.n_inventions for r in compiled) / max(len(compiled), 1), 3),
                "train/asan_crash_rate": round(sum(1 for r in compiled if r.n_cand_crashes > 0) / max(len(compiled), 1), 4),
                "train/timeout_rate": round(sum(1 for r in compiled if r.n_cand_timeouts > 0) / max(len(compiled), 1), 4),
                "train/forbidden_rate": round(sum(1 for r in all_rbs if r.forbidden_reason is not None) / n_tot, 4),
                "train/mean_gen_tokens": round(total_gen_tokens / n_tot, 1),
                "train/degenerate_group_frac": round(degenerate_groups / max(len(metas_batch), 1), 3),
                "train/active_groups": len(groups_datums),
                "train/topup_groups": topup_groups,
                "train/n_datums": len(datums_D),
                "train/crash_parity_rate": round(sum(r.crash_parity_rate for r in cp_rbs) / max(len(cp_rbs), 1), 4) if cp_rbs else None,
                "train/adv_counterexamples": adv_found,
                "train/nosig_frac": round(sum(1 for m in metas_batch if m.drop_sig) / n_meta, 3),
                "train/budget_forced": bf_used_total,
                "train/sig_ok_rate": round(sum(1 for r in all_rbs if r.sig_ok) / n_tot, 4),
                "time/sample_s": round(sample_s, 2),
                "time/opt_s": round(opt_s, 2),
                "time/step_s": round(time.perf_counter() - t_step, 2),
                **optim_metrics,
            }
            if fw_rbs:
                step_metrics["train/fw_reward"] = round(sum(r.total_reward for r in fw_rbs) / len(fw_rbs), 4)
                step_metrics["train/fw_all_match_rate"] = round(sum(1 for r in fw_rbs if r.all_match) / len(fw_rbs), 4)
                fw_comp = [r for r in fw_rbs if r.compiled]
                step_metrics["train/fw_fidelity_pass"] = round(sum(1 for r in fw_comp if r.fidelity_passed) / max(len(fw_comp), 1), 4)

            if verify_jobs and (step % 10 == 0 or step == 1):
                vj0 = verify_jobs[0]
                sample_rec = {
                    "step": step,
                    "task_id": vj0[12].task_id,
                    "drop_sig": vj0[13].drop_sig,
                    "ghidra_preview": vj0[11]["ghidra_pseudo"][:500],
                    "best_candidate": max(
                        zip(vj0[7], vj0[1].result()), key=lambda x: x[1].total_reward
                    )[0][:800],
                    "rewards_group": [round(r.total_reward, 3) for r in vj0[1].result()],
                }
                with samples_path.open("a", encoding="utf-8") as sf:
                    sf.write(json.dumps(sample_rec) + "\n")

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
                    firmware_dev_items=fw_dev_items or None,
                    include_param_regs=dev_include_pregs,
                    include_asm=dev_include_asm,
                    budget_forcing=args.dev_budget_forcing,
                    max_inflight=dev_inflight,
                )
                step_metrics.update(dev_m)
                if dev_score > best_dev_score:
                    best_dev_score = dev_score
                    sv = training_client.save_weights_for_sampler(
                        name=f"{args.run_name}_best_s{step:04d}", ttl_seconds=None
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
                    if "dev_fw/reward" in dev_m:
                        ckpt_entry["dev_fw_reward"] = dev_m["dev_fw/reward"]
                        ckpt_entry["dev_fw_all_match"] = dev_m["dev_fw/all_match_rate"]
                        ckpt_entry["dev_fw_phantom_bug_rate"] = dev_m["dev_fw/phantom_bug_rate"]
                    ckpts_log.append(ckpt_entry)
                    ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")
                    print(
                        f"  [NEW BEST @ step {step}] score={dev_score:.4f} | "
                        f"dev={dev_m['dev/all_match_rate']:.2%} "
                        + (f"nosig={dev_m['dev_nosig/all_match_rate']:.2%} " if "dev_nosig/all_match_rate" in dev_m else "")
                        + (f"fw={dev_m['dev_fw/all_match_rate']:.2%} phantom={dev_m['dev_fw/phantom_bug_rate']:.2%} " if "dev_fw/all_match_rate" in dev_m else "")
                        + f"| path={sv.path}",
                        flush=True,
                    )

            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(step_metrics) + "\n")

            if args.save_every > 0 and step % args.save_every == 0 and step < args.max_steps:
                sv = training_client.save_weights_for_sampler(
                    name=f"{args.run_name}_s{step:04d}", ttl_seconds=604800
                ).result()
                ckpts_log.append({"step": step, "kind": "periodic_sampler", "path": sv.path})
                ckpts_path.write_text(json.dumps(ckpts_log, indent=2), encoding="utf-8")

            fw_str = (
                f" | fw={step_metrics['train/fw_all_match_rate']:.2f} fid={step_metrics['train/fw_fidelity_pass']:.2f}"
                if "train/fw_all_match_rate" in step_metrics
                else ""
            )
            dev_str = ""
            if "dev/reward" in step_metrics:
                dev_str = f" | DEV={step_metrics['dev/all_match_rate']:.2f}"
                if "dev_nosig/all_match_rate" in step_metrics:
                    dev_str += f" NOSIG={step_metrics['dev_nosig/all_match_rate']:.2f}"
                if "dev_fw/all_match_rate" in step_metrics:
                    dev_str += (
                        f" FW={step_metrics['dev_fw/all_match_rate']:.2f}"
                        f"(ph={step_metrics['dev_fw/phantom_bug_rate']:.2f},unf={step_metrics['dev_fw/unfinished_rate']:.2f})"
                    )
            print(
                f"[{args.run_name}] step {step:03d}/{args.max_steps} | "
                f"R={step_metrics['train/reward']:.3f} comp={step_metrics['train/compile_rate']:.2f} "
                f"match={step_metrics['train/all_match_rate']:.2f} fid={step_metrics['train/fidelity_pass_rate']:.2f} "
                f"unf={step_metrics['train/unfinished_rate']:.2f} tok={step_metrics['train/mean_gen_tokens']:.0f}"
                f"{fw_str}{dev_str} ({step_metrics['time/step_s']:.1f}s)",
                flush=True,
            )

        sv_final = training_client.save_weights_for_sampler(
            name=f"{args.run_name}_final", ttl_seconds=None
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
        print(f"[{args.run_name}] DONE! final={sv_final.path}, state={st_path}, best={best_sampler_path}", flush=True)
    finally:
        pool.shutdown(wait=False)


if __name__ == "__main__":
    main()

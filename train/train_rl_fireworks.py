"""Fireworks Serverless RLVR / GSPO trainer for Behaviour-Verified Decompiler Cleanup.

Built for Fireworks Free Serverless Training (`training_tier="free"`) on GLM 5.3 Flash
(`accounts/fireworks/models/glm-5p3-flash`) and Inkling-2-Small, preserving every
proven Rosetta RLVR mechanism without importing Tinker:
- Native Fireworks built-in GSPO (`GradAccNormalization.NUM_SEQUENCES`, asymmetric clip
  `[1 - gspo_clip_low, 1 + gspo_clip_high]`, `seq_ratio_log_cap=10.0`), plus PPO / CISPO / IS
  (`GradAccNormalization.NUM_LOSS_TOKENS`).
- MoE Router Replay (R3) via compact `RoutingReferences` aligned across both single-pass
  and two-pass budget-forced trajectories.
- Two-pass budget forcing during rollouts (`t1_clean + cue + t2`, cue masked with 0 in
  `response_mask`, `advantages`, `logprobs`, and R3 gaps).
- Full Rosetta v5 / Stage-2 hard-oracle reward shaping, deterministic per-group prompt &
  effort mixing, concise-passing bonus, Dr. GRPO sequence-length advantage normalization,
  DAPO dynamic top-up resampling, and adaptive Efraimidis-Spirakis task sampling.
- Async pipelined sampling (`asyncio` + `asyncio.Semaphore`) overlapped with immediate
  per-group `ProcessPoolExecutor` ASan/UBSan differential verification.
- Warmup + cosine LR schedule, substep gradient accumulation into a single `optim_step`,
  held-out dev / dev_nosig evaluation, <=17-char resumable state checkpoints logged
  immediately to `run_dir/run_info.json` and `run_dir/metrics.jsonl`, and optional
  in-session final benchmark evaluation (`--final_eval_splits`).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import multiprocessing
import os
import random
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from fireworks.training import sdk
from fireworks.training.sdk.routing import RoutingReferences

from eval.eval_suite import (
    BENCH_FILES,
    _build_row_cleanup_messages,
    _eval_one_row_worker,
    summarize_results,
)
from train.fireworks_utils import (
    FireworksServerlessSession,
    ModelSpec,
    SampledTrajectory,
    align_bf_r3_routing,
    align_r3_routing,
    apply_kl_anchor_to_datums_fw,
    build_gspo_datum,
    build_prompt_ids,
    compute_ref_logprobs_forward_async,
    compute_ref_logprobs_sampler_async,
    decode_completion_tokens,
    ensure_fireworks_key,
    load_hf_tokenizer,
    make_bf_close_tokens,
    resolve_model_spec,
    sample_prompt_async,
    sanitize_ckpt_name,
    strip_trailing_stop_tokens,
)
from train.prompts import apply_ghidra_dialect_augmentation, build_cleanup_messages
from train.task_io import load_jsonl, row_to_task_spec
from verifier.harness import (
    OUTCOME_OK,
    compile_and_run_single,
    generate_seeded_inputs,
    outputs_match,
)
from verifier.r2i import compute_r2i
from verifier.reward import (
    RewardBreakdown,
    RewardConfig,
    TaskSpec,
    score_candidate,
    score_group,
)
from verifier.signatures import extract_c_code


# ---------------------------------------------------------------------------
# Pure RLVR / Prompt Mixing / Scheduling / Sampling Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptMixConfig:
    """Mixed-prompt view sampling probabilities (all defaults preserve full-sig view)."""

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
    """Deterministically build cleanup messages per `(seed, step, tag, task_id)`.

    All `G` rollouts in a GSPO group share the exact same prompt view and
    signature-enforcement policy.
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


def select_group_effort(
    default_effort: str,
    effort_choices: Sequence[str],
    *,
    seed: int,
    step: int,
    task_id: str,
) -> str:
    """Deterministically pick a per-group reasoning effort string (e.g. 'low'/'high')."""
    if not effort_choices:
        return default_effort
    digest = hashlib.sha256(f"{seed}:{step}:eff:{task_id}".encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "big") % len(effort_choices)
    return str(effort_choices[idx])


def parse_effort_choices(raw: str, model_spec: ModelSpec) -> list[str]:
    """Parse and validate comma-separated `--effort_choices` against `model_spec.valid_efforts`."""
    if not raw or not raw.strip():
        return []
    out = [x.strip() for x in raw.split(",") if x.strip()]
    invalid = [e for e in out if e not in model_spec.valid_efforts]
    if invalid:
        raise ValueError(
            f"Invalid --effort_choices {invalid} for model '{model_spec.name}'. "
            f"Valid efforts: {model_spec.valid_efforts}"
        )
    return out


def compute_concise_bonuses(
    rbs: Sequence[RewardBreakdown],
    toks_g: Sequence[Sequence[int]],
    bf_flags: Sequence[bool],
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


def scale_seq_normalized_advantages(
    advantages_g: Sequence[float],
    masks_g: Sequence[Sequence[float]],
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
        out.append(float(adv) * factor)
    return out


def split_groups_into_substeps(
    groups_datums: Sequence[Sequence[Any]],
    num_substeps: int,
) -> list[list[Any]]:
    """Split intact zero-mean prompt groups evenly across `num_substeps` mini-batches."""
    if not groups_datums:
        return []
    n_sub = max(1, min(int(num_substeps), len(groups_datums)))
    buckets: list[list[Any]] = [[] for _ in range(n_sub)]
    for idx, grp in enumerate(groups_datums):
        buckets[idx % n_sub].extend(grp)
    return [b for b in buckets if b]


def sample_weighted_indices(weights: Sequence[float], k: int, rng: random.Random) -> list[int]:
    """Sample k distinct indices without replacement via Efraimidis-Spirakis."""
    n = len(weights)
    k = min(k, n)
    if k <= 0:
        return []
    keyed: list[tuple[float, int]] = []
    for i, w in enumerate(weights):
        if w <= 0.0:
            continue
        u = max(rng.random(), 1e-12)
        score = math.log(u) / float(w)
        keyed.append((score, i))
    keyed.sort(reverse=True)
    return [i for _, i in keyed[:k]]


def is_hard_task(row: dict[str, Any], _task: TaskSpec | None = None) -> bool:
    """Identify hard Rosetta training tasks (O2/O3, heap, bitops, ARM64, floats, crash_parity)."""
    gh = row.get("ghidra_pseudo", "") or ""
    sp = row.get("sig_proto", "") or ""
    return (
        row.get("opt") in ("O2", "O3")
        or row.get("source_slice")
        in (
            "crash_parity",
            "realworld_cve",
            "v2_arm64_core",
            "train_struct",
            "train_rich_abi",
            "arm64_slice",
            "struct_slice",
            "rich_abi_slice",
        )
        or any(k in gh for k in ("malloc", "calloc", "realloc", "CONCAT", "SUB", "ZEXT", "SEXT"))
        or "**" in sp
        or "float" in sp
        or "double" in sp
    )


def compute_initial_task_weight(
    row: dict[str, Any],
    is_hard: bool,
    *,
    arch_rodata_boost: bool = False,
) -> float:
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


def update_adaptive_task_weight(
    current_weight: float,
    rbs: Sequence[RewardBreakdown],
    rewards_g: Sequence[float],
    *,
    arch_rodata_boost: bool = False,
) -> float:
    """Online adaptive weight update: cool mastered/stuck tasks, boost Goldilocks tasks."""
    if not rbs or not rewards_g:
        return float(current_weight)
    match_rate = sum(1 for r in rbs if r.all_match) / max(len(rbs), 1)
    mean_r = sum(rewards_g) / max(len(rewards_g), 1)
    spread = max(rewards_g) - min(rewards_g)
    has_asan_or_ca = any(
        r.n_cand_crashes > 0 or (r.n_crash_cases > 0 and r.crash_parity_rate < 1.0)
        for r in rbs
    )
    if match_rate == 1.0 and mean_r >= 0.94:
        if arch_rodata_boost:
            return max(0.02, float(current_weight) * 0.10)
        return max(0.08, float(current_weight) * 0.15)
    if (
        (0.0 < match_rate < 1.0)
        or (spread >= 0.12)
        or (arch_rodata_boost and has_asan_or_ca and spread >= 0.05)
    ):
        return 5.0 if arch_rodata_boost else 3.0
    if match_rate == 0.0 and spread < 0.05:
        return max(0.35 if arch_rodata_boost else 0.4, float(current_weight) * 0.7)
    return float(current_weight)


def compute_cosine_lr(
    step: int,
    max_steps: int,
    base_lr: float,
    *,
    warmup_steps: int = 3,
    min_lr_ratio: float = 0.2,
    use_cosine: bool = True,
) -> float:
    """Compute 1-indexed step learning rate with linear warmup + cosine decay."""
    if base_lr <= 0.0:
        return 0.0
    s = max(1, int(step))
    w = max(0, int(warmup_steps))
    total = max(1, int(max_steps))
    min_ratio = max(0.0, min(1.0, float(min_lr_ratio)))

    if w > 0 and s <= w:
        return base_lr * (float(s) / float(w))
    if not use_cosine:
        return base_lr
    decay_start = max(w, 1)
    if total <= decay_start:
        return base_lr
    prog = min(1.0, max(0.0, float(s - decay_start) / float(total - decay_start)))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def resolve_grad_acc_norm(loss_fn: str) -> sdk.GradAccNormalization:
    """Map loss function to the exact Fireworks server-side gradient normalization."""
    if loss_fn == "gspo":
        return sdk.GradAccNormalization.NUM_SEQUENCES
    if loss_fn in ("ppo", "cispo", "importance_sampling"):
        return sdk.GradAccNormalization.NUM_LOSS_TOKENS
    raise ValueError(f"Unsupported loss_fn '{loss_fn}'")


def build_loss_fn_config(
    loss_fn: str,
    *,
    gspo_clip_low: float = 3e-4,
    gspo_clip_high: float = 4e-4,
    seq_ratio_log_cap: float = 10.0,
    clip_low_threshold: float = 0.0,
    clip_high_threshold: float = 0.0,
) -> dict[str, float] | None:
    """Build Fireworks `loss_fn_config` matching the GSPO cookbook or custom clip overrides."""
    if loss_fn == "gspo":
        lo = float(clip_low_threshold) if clip_low_threshold > 0.0 else (1.0 - float(gspo_clip_low))
        hi = float(clip_high_threshold) if clip_high_threshold > 0.0 else (1.0 + float(gspo_clip_high))
        return {
            "clip_low_threshold": lo,
            "clip_high_threshold": hi,
            "seq_ratio_log_cap": float(seq_ratio_log_cap),
        }
    cfg: dict[str, float] = {}
    if clip_low_threshold > 0.0:
        cfg["clip_low_threshold"] = float(clip_low_threshold)
    if clip_high_threshold > 0.0:
        cfg["clip_high_threshold"] = float(clip_high_threshold)
    return cfg or None


def build_reward_configs(
    *,
    v5_reward: bool,
    v5_hard_oracle: bool,
    no_sanitizers: bool = False,
    no_fresh_seeds: bool = False,
    no_readability: bool = False,
    no_inventions: bool = False,
) -> tuple[RewardConfig, RewardConfig]:
    """Construct `(train_reward_cfg, strict_eval_cfg)` matching Rosetta v4/v5/Stage-2 specs."""
    use_v5 = bool(v5_reward or v5_hard_oracle)
    if use_v5:
        train_cfg = RewardConfig(
            compile_bonus=0.10,
            behaviour_weight=0.55,
            exact_match_bonus=0.18,
            readability_weight=0.17,
            crash_parity_weight=0.35 if v5_hard_oracle else 0.25,
            asan_normal_crash_penalty=0.15 if v5_hard_oracle else 0.10,
            strict_artifact_decay=True,
            graded_same_tu_sig=True,
            use_dict_train_inputs=True,
            n_dict_inputs=12 if v5_hard_oracle else 8,
            use_sanitizers=not no_sanitizers,
            use_fresh_seeds=not no_fresh_seeds,
            use_readability_term=not no_readability,
            use_invention_penalty=not no_inventions,
            n_fuzz_inputs=20 if v5_hard_oracle else 12,
            n_fresh_inputs=(20 if v5_hard_oracle else 12) if not no_fresh_seeds else 0,
        )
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
        return train_cfg, strict_eval_cfg

    train_cfg = RewardConfig(
        use_sanitizers=not no_sanitizers,
        use_fresh_seeds=not no_fresh_seeds,
        use_readability_term=not no_readability,
        use_invention_penalty=not no_inventions,
        n_fuzz_inputs=12,
        n_fresh_inputs=12 if not no_fresh_seeds else 0,
    )
    strict_eval_cfg = RewardConfig(
        use_sanitizers=True,
        use_fresh_seeds=True,
        use_readability_term=True,
        use_invention_penalty=True,
        n_fuzz_inputs=16,
        n_fresh_inputs=16,
    )
    return train_cfg, strict_eval_cfg


def _extract_completion_r3(
    r3: RoutingReferences | None,
    prompt_len: int,
    raw_comp_len: int,
) -> RoutingReferences | None:
    """Extract completion-only `RoutingReferences` slice regardless of prompt-echo convention."""
    if r3 is None or len(r3) == 0 or raw_comp_len <= 0:
        return None
    rlen = len(r3)
    prefix_len = max(0, prompt_len - 1)
    if rlen == raw_comp_len or rlen == raw_comp_len + 1:
        return r3[:raw_comp_len]
    if rlen == prefix_len + raw_comp_len or rlen == prefix_len + raw_comp_len + 1:
        return r3[prefix_len : prefix_len + raw_comp_len]
    if rlen == prompt_len + raw_comp_len:
        return r3[prompt_len : prompt_len + raw_comp_len]
    if rlen >= raw_comp_len:
        return r3[:raw_comp_len]
    return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_run_info(path: Path, info: dict[str, Any]) -> None:
    """Atomically persist `run_info.json` so session/checkpoint paths are never lost."""
    info["updated_at"] = _utc_now_iso()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# ProcessPoolExecutor Worker Functions (top-level for pickling)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Async Pipelined Rollout, Dev Eval & Final Benchmark Eval
# ---------------------------------------------------------------------------


@dataclass
class GroupRolloutJob:
    orig_idx: int
    verify_fut: Future
    prompt_ids: list[int]
    toks_g: list[list[int]]
    lps_g: list[list[float]]
    masks_g: list[list[float]]
    r3_g: list[RoutingReferences | None]
    txts_g: list[str]
    bf_g: list[bool]
    think_closed_g: list[bool]
    row: dict[str, Any]
    task: TaskSpec
    meta: PromptMixMeta


async def sample_wave_and_verify_async(
    sampler: sdk.FiretitanSamplingClient,
    tokenizer: Any,
    model_spec: ModelSpec,
    wave_batch: list[tuple[dict[str, Any], TaskSpec]],
    wave_idxs: list[int],
    pool: ProcessPoolExecutor,
    *,
    mix_cfg: PromptMixConfig,
    reward_cfg: RewardConfig,
    seed: int,
    step_num: int,
    wave_tag: str,
    group_size: int,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    effort_choices: Sequence[str],
    direct_mode: bool,
    use_r3: bool,
    close_think_toks: list[int],
    bf_max_tokens: int,
    max_inflight: int,
    sample_timeout_s: float = 600.0,
    bf_timeout_s: float = 360.0,
) -> tuple[list[GroupRolloutJob], list[PromptMixMeta], int]:
    """Sample all groups concurrently with `asyncio.Semaphore` and dispatch CPU verification immediately."""
    prepared: list[tuple[int, dict[str, Any], TaskSpec, PromptMixMeta, list[int]]] = []
    metas: list[PromptMixMeta] = []
    for b_idx, (row, task) in enumerate(wave_batch):
        msgs, meta = build_mixed_cleanup_messages(
            row, task, mix_cfg, seed=seed, step=step_num, tag=wave_tag
        )
        metas.append(meta)
        grp_effort = select_group_effort(
            reasoning_effort,
            effort_choices,
            seed=seed,
            step=step_num,
            task_id=f"{wave_tag}:{task.task_id}",
        )
        prompt_ids = build_prompt_ids(
            tokenizer,
            msgs,
            model_spec=model_spec,
            reasoning_effort=grp_effort,
            direct_mode=direct_mode,
        )
        prepared.append((b_idx, row, task, meta, prompt_ids))

    # DeploymentSampler fans out `group_size` concurrent HTTP calls per prompt; bound total in-flight completions.
    prompt_inflight = max(1, int(max_inflight) // max(1, int(group_size)))
    sem = asyncio.Semaphore(prompt_inflight)
    bf_sem = asyncio.Semaphore(max(1, int(max_inflight)))
    bf_used_total = 0

    async def _run_bf_one(
        prompt_ids: list[int],
        t1_raw: list[int],
        lp1_raw: list[float],
        r3_t1_raw: RoutingReferences | None,
        *,
        think_closed: bool = False,
        cache_key: str | None = None,
    ) -> tuple[list[int], list[float], list[float], RoutingReferences | None, str, bool]:
        t1_clean = strip_trailing_stop_tokens(t1_raw, model_spec.stop_ids)
        if not t1_clean:
            r3_single = (
                align_r3_routing(r3_t1_raw, len(prompt_ids), len(prompt_ids) + len(t1_raw) - 1, completion_only=True)
                if use_r3
                else None
            )
            return t1_raw, lp1_raw, [1.0] * len(t1_raw), r3_single, "", False

        lp1_clean = lp1_raw[: len(t1_clean)]
        cue_toks = [] if think_closed else close_think_toks
        cont_prompt_ids = prompt_ids + t1_clean + cue_toks
        bf_avail = min(int(bf_max_tokens), model_spec.max_seq_len - len(cont_prompt_ids) - 16)
        if bf_avail < 16:
            r3_single = (
                align_r3_routing(r3_t1_raw, len(prompt_ids), len(prompt_ids) + len(t1_raw) - 1, completion_only=True)
                if use_r3
                else None
            )
            return t1_raw, lp1_raw, [1.0] * len(t1_raw), r3_single, "", False

        async with bf_sem:
            bf_trajs = await sample_prompt_async(
                sampler,
                cont_prompt_ids,
                num_samples=1,
                max_tokens=bf_avail,
                temperature=temperature,
                stop_ids=model_spec.stop_ids,
                max_seq_len=model_spec.max_seq_len,
                use_r3=use_r3,
                http_timeout=bf_timeout_s,
                prompt_cache_key=cache_key,
            )
        if not bf_trajs or not bf_trajs[0].tokens:
            r3_single = (
                align_r3_routing(r3_t1_raw, len(prompt_ids), len(prompt_ids) + len(t1_raw) - 1, completion_only=True)
                if use_r3
                else None
            )
            return t1_raw, lp1_raw, [1.0] * len(t1_raw), r3_single, "", False

        traj2 = bf_trajs[0]
        t2 = list(traj2.tokens)
        lp2 = list(traj2.logprobs) if len(traj2.logprobs) == len(t2) else [0.0] * len(t2)
        full_toks = t1_clean + cue_toks + t2
        full_lps = lp1_clean + [0.0] * len(cue_toks) + lp2
        full_mask = [1.0] * len(t1_clean) + [0.0] * len(cue_toks) + [1.0] * len(t2)
        txt2, _ = decode_completion_tokens(tokenizer, t2, model_spec=model_spec, direct_mode=True)

        r3_bf: RoutingReferences | None = None
        if use_r3:
            r3_t1_comp = _extract_completion_r3(r3_t1_raw, len(prompt_ids), len(t1_raw))
            r3_t2_comp = _extract_completion_r3(traj2.routing_matrices, len(cont_prompt_ids), len(t2))
            r3_bf = align_bf_r3_routing(
                r3_t1_comp,
                len(t1_clean),
                len(cue_toks),
                r3_t2_comp,
                len(t2),
                len(prompt_ids),
            )
        return full_toks, full_lps, full_mask, r3_bf, txt2, True

    async def _sample_and_dispatch_one(
        b_idx: int,
        row: dict[str, Any],
        task: TaskSpec,
        meta: PromptMixMeta,
        prompt_ids: list[int],
    ) -> GroupRolloutJob | None:
        nonlocal bf_used_total
        cache_key = f"{wave_tag}:{step_num}:{task.task_id}"
        avail_max = max(1, min(int(max_tokens), model_spec.max_seq_len - len(prompt_ids) - 16))
        async with sem:
            trajs: list[SampledTrajectory] = await sample_prompt_async(
                sampler,
                prompt_ids,
                num_samples=group_size,
                max_tokens=avail_max,
                temperature=temperature,
                stop_ids=model_spec.stop_ids,
                max_seq_len=model_spec.max_seq_len,
                use_r3=use_r3,
                http_timeout=sample_timeout_s,
                prompt_cache_key=cache_key,
            )
        if not trajs:
            return None

        toks_g: list[list[int]] = []
        lps_g: list[list[float]] = []
        masks_g: list[list[float]] = []
        r3_g: list[RoutingReferences | None] = []
        txts_g: list[str] = []
        bf_g: list[bool] = []
        think_closed_g: list[bool] = []
        bf_indices: list[int] = []
        bf_coros: list[Any] = []

        for s_idx, traj in enumerate(trajs):
            t1 = list(traj.tokens)
            lp1 = list(traj.logprobs) if len(traj.logprobs) == len(t1) else [0.0] * len(t1)
            txt, think_closed = decode_completion_tokens(
                tokenizer, t1, model_spec=model_spec, direct_mode=direct_mode
            )
            think_closed_g.append(think_closed)
            needs_bf = bool(close_think_toks and (not think_closed or not txt.strip()) and len(t1) >= 32)
            if needs_bf:
                bf_indices.append(s_idx)
                bf_coros.append(
                    _run_bf_one(
                        prompt_ids,
                        t1,
                        lp1,
                        traj.routing_matrices,
                        think_closed=think_closed,
                        cache_key=cache_key,
                    )
                )
                toks_g.append(t1)
                lps_g.append(lp1)
                masks_g.append([1.0] * len(t1))
                r3_g.append(None)
                txts_g.append(txt)
                bf_g.append(False)
            else:
                r3_aligned = (
                    align_r3_routing(
                        traj.routing_matrices,
                        len(prompt_ids),
                        len(prompt_ids) + len(t1) - 1,
                        completion_only=True,
                    )
                    if (use_r3 and t1)
                    else None
                )
                toks_g.append(t1)
                lps_g.append(lp1)
                masks_g.append([1.0] * len(t1))
                r3_g.append(r3_aligned)
                txts_g.append(txt)
                bf_g.append(False)

        if bf_coros:
            bf_results = await asyncio.gather(*bf_coros)
            for s_idx, (f_toks, f_lps, f_mask, f_r3, f_txt, used_bf) in zip(bf_indices, bf_results):
                toks_g[s_idx] = f_toks
                lps_g[s_idx] = f_lps
                masks_g[s_idx] = f_mask
                r3_g[s_idx] = f_r3
                if used_bf:
                    txts_g[s_idx] = f_txt
                    bf_g[s_idx] = True
                    bf_used_total += 1

        # Immediately overlap CPU compilation & differential fuzzing while other prompts finish sampling!
        v_fut = pool.submit(
            _score_group_worker,
            txts_g,
            task,
            seed * 10000 + step_num,
            reward_cfg,
            meta.drop_sig,
        )
        t_orig_idx = wave_idxs[b_idx] if b_idx < len(wave_idxs) else -1
        return GroupRolloutJob(
            orig_idx=t_orig_idx,
            verify_fut=v_fut,
            prompt_ids=prompt_ids,
            toks_g=toks_g,
            lps_g=lps_g,
            masks_g=masks_g,
            r3_g=r3_g,
            txts_g=txts_g,
            bf_g=bf_g,
            think_closed_g=think_closed_g,
            row=row,
            task=task,
            meta=meta,
        )

    results = await asyncio.gather(
        *[_sample_and_dispatch_one(*item) for item in prepared]
    )
    jobs = [j for j in results if j is not None]
    return jobs, metas, bf_used_total


def _count_think_tokens(tokens: Sequence[int], think_close_id: int, direct_mode: bool) -> int:
    """Count tokens generated before the last `</think>` delimiter (0 in direct mode)."""
    if direct_mode or not tokens:
        return 0
    for idx in range(len(tokens) - 1, -1, -1):
        if int(tokens[idx]) == int(think_close_id):
            return idx
    return len(tokens)


async def _sample_eval_prompt_one(
    sampler: sdk.FiretitanSamplingClient,
    tokenizer: Any,
    model_spec: ModelSpec,
    prompt_ids: list[int],
    sem: asyncio.Semaphore,
    *,
    max_tokens: int,
    direct_mode: bool,
    close_think_toks: list[int],
    bf_max_tokens: int,
    sample_timeout_s: float,
    bf_timeout_s: float,
) -> tuple[str, int, int, bool, bool]:
    """Greedy-sample a single eval prompt with optional two-pass budget forcing."""
    async with sem:
        trajs = await sample_prompt_async(
            sampler,
            prompt_ids,
            num_samples=1,
            max_tokens=max_tokens,
            temperature=0.0,
            stop_ids=model_spec.stop_ids,
            max_seq_len=model_spec.max_seq_len,
            use_r3=False,
            http_timeout=sample_timeout_s,
        )
    if not trajs or not trajs[0].tokens:
        return "", 0, 0, False, False

    t1 = list(trajs[0].tokens)
    tok_used = len(t1)
    think_toks = _count_think_tokens(t1, model_spec.think_close_id, direct_mode)
    txt, think_closed = decode_completion_tokens(
        tokenizer, t1, model_spec=model_spec, direct_mode=direct_mode
    )
    bf_used = False

    if close_think_toks and (not think_closed or not txt.strip()) and len(t1) >= 32:
        t1_clean = strip_trailing_stop_tokens(t1, model_spec.stop_ids)
        cue_toks = [] if think_closed else close_think_toks
        cont_prompt_ids = prompt_ids + t1_clean + cue_toks
        bf_avail = min(int(bf_max_tokens), model_spec.max_seq_len - len(cont_prompt_ids) - 16)
        if t1_clean and bf_avail >= 16:
            async with sem:
                bf_trajs = await sample_prompt_async(
                    sampler,
                    cont_prompt_ids,
                    num_samples=1,
                    max_tokens=bf_avail,
                    temperature=0.0,
                    stop_ids=model_spec.stop_ids,
                    max_seq_len=model_spec.max_seq_len,
                    use_r3=False,
                    http_timeout=bf_timeout_s,
                )
            if bf_trajs and bf_trajs[0].tokens:
                t2 = list(bf_trajs[0].tokens)
                tok_used += len(t2)
                txt, _ = decode_completion_tokens(tokenizer, t2, model_spec=model_spec, direct_mode=True)
                bf_used = True

    return txt, tok_used, think_toks, bf_used, think_closed


async def run_dev_eval_async(
    sampler: sdk.FiretitanSamplingClient,
    tokenizer: Any,
    model_spec: ModelSpec,
    dev_items: list[tuple[dict[str, Any], TaskSpec]],
    pool: ProcessPoolExecutor,
    *,
    reasoning_effort: str,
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
    max_inflight: int = 16,
    sample_timeout_s: float = 600.0,
    bf_timeout_s: float = 360.0,
) -> dict[str, float]:
    """Greedy async evaluation on strictly held-out dev split with overlapped CPU verification."""
    prompts_dev: list[list[int]] = []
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
        prompts_dev.append(
            build_prompt_ids(
                tokenizer,
                msgs,
                model_spec=model_spec,
                reasoning_effort=reasoning_effort,
                direct_mode=direct_mode,
            )
        )

    close_think_toks = (
        make_bf_close_tokens(tokenizer, model_spec) if (budget_forcing and not direct_mode) else []
    )
    sem = asyncio.Semaphore(max(1, int(max_inflight)))
    enforce_sig = True if no_signature else eval_cfg.enforce_same_tu_sig
    print(
        f"  [{metric_prefix}] sampling {len(prompts_dev)} prompts "
        f"(inflight={max_inflight}, effort={reasoning_effort}, direct={direct_mode}, bf={budget_forcing})...",
        flush=True,
    )

    async def _eval_one(idx: int) -> tuple[Future, int, int, bool, bool]:
        txt, tok_used, think_toks, bf_used, think_closed = await _sample_eval_prompt_one(
            sampler,
            tokenizer,
            model_spec,
            prompts_dev[idx],
            sem,
            max_tokens=max_tokens,
            direct_mode=direct_mode,
            close_think_toks=close_think_toks,
            bf_max_tokens=bf_max_tokens,
            sample_timeout_s=sample_timeout_s,
            bf_timeout_s=bf_timeout_s,
        )
        _, task = dev_items[idx]
        sf = pool.submit(_score_eval_worker, txt, task, seed, eval_cfg, enforce_sig)
        return sf, tok_used, think_toks, bf_used, think_closed

    eval_handles = await asyncio.gather(*[_eval_one(i) for i in range(len(dev_items))])

    rbs: list[RewardBreakdown] = []
    r2is: list[float] = []
    tot_tok = 0
    tot_think_tok = 0
    tot_bf = 0
    tot_closed = 0
    for sf, tok_used, think_toks, bf_used, think_closed in eval_handles:
        rb, r2i_v = sf.result()
        rbs.append(rb)
        r2is.append(r2i_v)
        tot_tok += tok_used
        tot_think_tok += think_toks
        tot_bf += int(bf_used)
        tot_closed += int(think_closed)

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
        f"{pfx}/crash_parity_rate": (
            round(sum(r.crash_parity_rate for r in cp_tasks) / max(len(cp_tasks), 1), 4)
            if cp_tasks
            else 1.0
        ),
        f"{pfx}/mean_gen_tokens": round(tot_tok / n, 1),
        f"{pfx}/mean_think_tokens": round(tot_think_tok / n, 1),
        f"{pfx}/budget_forced": tot_bf,
        f"{pfx}/think_closed_rate": round(tot_closed / n, 4),
    }


async def run_dev_eval_suite_async(
    sampler: sdk.FiretitanSamplingClient,
    tokenizer: Any,
    model_spec: ModelSpec,
    dev_items: list[tuple[dict[str, Any], TaskSpec]],
    pool: ProcessPoolExecutor,
    *,
    reasoning_effort: str,
    direct_mode: bool,
    max_tokens: int,
    eval_cfg: RewardConfig,
    dev_nosig_eval: bool = False,
    best_metric: str = "combined",
    include_param_regs: bool = True,
    include_asm: bool = False,
    seed: int = 9999,
    budget_forcing: bool = False,
    bf_max_tokens: int = 1600,
    max_inflight: int = 16,
    sample_timeout_s: float = 600.0,
    bf_timeout_s: float = 360.0,
) -> tuple[dict[str, float], float]:
    """Run signature-guided dev eval + optional zero-signature dev eval and return `(metrics, selection_score)`."""
    dev_m = await run_dev_eval_async(
        sampler,
        tokenizer,
        model_spec,
        dev_items,
        pool,
        reasoning_effort=reasoning_effort,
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
        sample_timeout_s=sample_timeout_s,
        bf_timeout_s=bf_timeout_s,
    )
    if not dev_nosig_eval:
        return dev_m, float(dev_m["dev/reward"])

    dev_nosig_m = await run_dev_eval_async(
        sampler,
        tokenizer,
        model_spec,
        dev_items,
        pool,
        reasoning_effort=reasoning_effort,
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
        sample_timeout_s=sample_timeout_s,
        bf_timeout_s=bf_timeout_s,
    )
    merged = {**dev_m, **dev_nosig_m}
    combined = round(0.5 * (dev_m["dev/reward"] + dev_nosig_m["dev_nosig/reward"]), 4)
    merged["dev/combined_reward"] = combined
    if best_metric == "nosig":
        return merged, float(dev_nosig_m["dev_nosig/reward"])
    if best_metric == "dev":
        return merged, float(dev_m["dev/reward"])
    return merged, combined


async def evaluate_benchmark_split_async(
    split_name: str,
    jsonl_path: Path,
    sampler: sdk.FiretitanSamplingClient,
    tokenizer: Any,
    model_spec: ModelSpec,
    pool: ProcessPoolExecutor,
    *,
    reasoning_effort: str,
    direct_mode: bool,
    max_tokens: int,
    no_signature: bool = False,
    include_param_regs: bool = True,
    include_asm: bool = False,
    budget_forcing: bool = False,
    bf_max_tokens: int = 1600,
    max_rows: int = 0,
    max_inflight: int = 16,
    sample_timeout_s: float = 600.0,
    bf_timeout_s: float = 360.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run in-session Fireworks benchmark evaluation matching `eval/eval_suite.py` metrics."""
    rows = load_jsonl(jsonl_path)
    if max_rows > 0:
        rows = rows[:max_rows]
    t0 = time.perf_counter()
    print(
        f"\n[final_eval:{split_name}] {len(rows)} rows "
        f"(effort={reasoning_effort}, direct={direct_mode}, max_tok={max_tokens}, "
        f"no_sig={no_signature}, bf={budget_forcing}, inflight={max_inflight})",
        flush=True,
    )

    prompts = [
        build_prompt_ids(
            tokenizer,
            _build_row_cleanup_messages(
                r,
                no_signature=no_signature,
                include_param_regs=include_param_regs,
                include_asm=include_asm,
                drop_rodata=False,
            ),
            model_spec=model_spec,
            reasoning_effort=reasoning_effort,
            direct_mode=direct_mode,
        )
        for r in rows
    ]
    close_think_toks = (
        make_bf_close_tokens(tokenizer, model_spec) if (budget_forcing and not direct_mode) else []
    )
    sem = asyncio.Semaphore(max(1, int(max_inflight)))

    async def _one(idx: int) -> tuple[Future, int, bool]:
        txt, tok_used, _think_toks, bf_used, _ = await _sample_eval_prompt_one(
            sampler,
            tokenizer,
            model_spec,
            prompts[idx],
            sem,
            max_tokens=max_tokens,
            direct_mode=direct_mode,
            close_think_toks=close_think_toks,
            bf_max_tokens=bf_max_tokens,
            sample_timeout_s=sample_timeout_s,
            bf_timeout_s=bf_timeout_s,
        )
        vf = pool.submit(_eval_one_row_worker, rows[idx], [txt], is_raw_ghidra=False)
        return vf, tok_used, bf_used

    handles = await asyncio.gather(*[_one(i) for i in range(len(rows))])
    records: list[dict[str, Any]] = []
    tot_tok = 0
    tot_bf = 0
    for vf, tok_used, bf_used in handles:
        records.append(vf.result())
        tot_tok += tok_used
        tot_bf += int(bf_used)

    summary = summarize_results(records, split_name)
    summary["wall_s"] = round(time.perf_counter() - t0, 1)
    summary["no_signature"] = no_signature
    summary["include_param_regs"] = include_param_regs
    summary["include_asm"] = include_asm
    summary["reasoning_effort"] = reasoning_effort
    summary["direct_mode"] = direct_mode
    summary["avg_gen_tokens"] = round(tot_tok / max(len(rows), 1), 1)
    summary["budget_forced_count"] = tot_bf
    print(f"[final_eval:{split_name}] {json.dumps(summary, indent=2)}", flush=True)
    return summary, records


def parse_final_eval_split_spec(raw_spec: str, default_nosig: bool) -> tuple[str, bool]:
    """Parse split spec like `'humaneval_track_b'` or `'humaneval_track_b:nosig'`."""
    s = raw_spec.strip()
    if ":" in s:
        name, mode = s.split(":", 1)
        m = mode.strip().lower()
        if m == "nosig":
            return name.strip(), True
        if m == "sig":
            return name.strip(), False
        raise ValueError(f"Unsupported split suffix ':{mode}' in '{raw_spec}' (use ':sig' or ':nosig')")
    return s, default_nosig


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description="Fireworks Serverless RLVR / GSPO trainer for Rosetta decompiler cleanup"
    )
    ap.add_argument("--run_name", type=str, required=True)
    ap.add_argument("--train_jsonl", type=str, default=str(repo_root / "datasets_built/train_rl_v8.jsonl"))
    ap.add_argument("--dev_jsonl", type=str, default=str(repo_root / "datasets_built/dev_rl_v4.jsonl"))
    ap.add_argument("--ds_dir", type=str, default=str(repo_root / "datasets_built"))
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs"))

    # Fireworks Serverless & LoRA config
    ap.add_argument("--model", type=str, default="glm-5p3-flash", help="Fireworks model name or full path")
    ap.add_argument("--training_tier", type=str, default="free", help="Fireworks Serverless training tier (default: free)")
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--keep_session", action="store_true", help="Do not delete serverless session on exit (debugging only)")

    # Resume / Multi-stage config
    ap.add_argument("--init_state", type=str, default="", help="Resumable Fireworks training state path or checkpoint name")
    ap.add_argument("--resume_optimizer", action="store_true", help="Also restore optimizer state when loading --init_state")
    ap.add_argument("--start_step", type=int, default=0, help="Initial step offset when resuming (loop runs start_step+1..max_steps)")

    # Loss, GSPO & MoE R3 config
    ap.add_argument(
        "--loss_fn",
        type=str,
        default="gspo",
        choices=["gspo", "ppo", "cispo", "importance_sampling"],
    )
    ap.add_argument("--gspo_clip_low", type=float, default=3e-4, help="GSPO lower clip delta: clip_low_threshold = 1 - gspo_clip_low")
    ap.add_argument("--gspo_clip_high", type=float, default=4e-4, help="GSPO upper clip delta: clip_high_threshold = 1 + gspo_clip_high")
    ap.add_argument("--seq_ratio_log_cap", type=float, default=10.0, help="GSPO sequence log-ratio cap")
    ap.add_argument("--clip_low_threshold", type=float, default=0.0, help="Optional explicit clip_low_threshold override")
    ap.add_argument("--clip_high_threshold", type=float, default=0.0, help="Optional explicit clip_high_threshold override")
    ap.add_argument(
        "--use_r3",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable MoE Router Replay (R3) for MoE models (default: True)",
    )
    ap.add_argument("--no_r3", action="store_true", help="Alias for --no-use_r3")
    ap.add_argument("--kl_coef", type=float, default=0.0, help="Frozen-reference KL anchor coefficient added to advantages (0=off)")
    ap.add_argument("--kl_clip", type=float, default=5.0, help="Per-token clip bound on variance-reduced KL penalty")
    ap.add_argument(
        "--kl_ref_mode",
        type=str,
        default="init_snapshot",
        choices=["init_snapshot", "auto", "base_forward", "base_sampler"],
        help="Reference logprob backend for --kl_coef (init_snapshot anchors to the run's own Step-0 checkpoint w-s0000 — 100%% free-tier safe)",
    )
    ap.add_argument("--ref_checkpoint", type=str, default="", help="Optional explicit Fireworks sampler snapshot path for KL reference")

    # Optimization & Schedule
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup_steps", type=int, default=3)
    ap.add_argument("--min_lr_ratio", type=float, default=0.2)
    ap.add_argument(
        "--cosine_lr",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cosine decay LR after warmup down to min_lr_ratio * lr (default: True)",
    )
    ap.add_argument("--num_substeps", type=int, default=1, help="Split intact groups across N forward_backward accumulation substeps before one optim_step")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)

    # Generation, Effort & Budget Forcing
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--eval_max_tokens", type=int, default=0, help="Max tokens for dev eval (0 = use --max_tokens)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--reasoning_effort", type=str, default="low", help="Default reasoning effort (GLM-5.3-Flash: low/high/max)")
    ap.add_argument("--effort_choices", type=str, default="", help="Optional comma-separated per-group effort choices (e.g. 'low,high')")
    ap.add_argument("--direct_mode", action="store_true", help="Disable thinking mode and prefill </think> directly")
    ap.add_argument("--train_budget_forcing", action="store_true", help="Two-pass budget forcing on unclosed <think> rollouts with masked cue + aligned R3")
    ap.add_argument("--dev_budget_forcing", action="store_true", help="Two-pass budget forcing during dev and final benchmark evaluation")
    ap.add_argument("--bf_max_tokens", type=int, default=1200, help="Max continuation tokens after budget-forcing cue")
    ap.add_argument("--bf_penalty", type=float, default=0.10, help="Reward penalty deducted from budget-forced training rollouts")

    # Concurrency & Timeouts
    ap.add_argument("--max_inflight", type=int, default=16, help="Max concurrent async Fireworks sampling requests")
    ap.add_argument(
        "--backend_managed_concurrency",
        action="store_true",
        help="Disable SDK FixedConcurrencyController and rely on backend_managed_concurrency=True",
    )
    ap.add_argument("--verify_workers", "--workers", dest="verify_workers", type=int, default=4, help="ProcessPoolExecutor workers for C verification")
    ap.add_argument("--sample_timeout_s", type=float, default=600.0)
    ap.add_argument("--bf_timeout_s", type=float, default=360.0)
    ap.add_argument("--save_state_timeout_s", type=float, default=300.0)

    # Prompt Mixing
    ap.add_argument("--nosig_prob", type=float, default=0.0, help="Per-group probability of zero-signature mode (enforce_same_tu_sig=True)")
    ap.add_argument("--rodata_drop_prob", type=float, default=0.0, help="Per-group probability of omitting .rodata constants")
    ap.add_argument("--param_regs_prob", type=float, default=1.0, help="Per-group probability of including ABI param_regs")
    ap.add_argument("--asm_prob", type=float, default=0.0, help="Per-group probability of including stripped disassembly snippet")
    ap.add_argument("--hf_dialect_prob", type=float, default=0.0, help="Per-group probability of HF Ghidra dialect augmentation")

    # Rosetta Reward Shaping, DAPO & Adaptive Sampling
    ap.add_argument("--v5_reward", action="store_true", help="Enable Rosetta v5 reward shaping (exact match bonus, strict artifact decay, graded sig, dict inputs)")
    ap.add_argument("--v5_hard_oracle", action="store_true", help="Stage-2 harder oracle (12 dict + 20 fuzz + 20 fresh = 52 inputs, cp_w=0.35, asan_pen=0.15)")
    ap.add_argument("--concise_bonus", type=float, default=0.08, help="Group-relative conciseness bonus among >=2 clean passing rollouts")
    ap.add_argument("--think_len_penalty", type=float, default=0.0, help="Optional length tie-breaker for passing rollouts > --think_len_threshold tokens")
    ap.add_argument("--think_len_threshold", type=int, default=2200, help="Token threshold above which --think_len_penalty ramps linearly to --max_tokens")
    ap.add_argument("--seq_norm_adv", action="store_true", help="Dr. GRPO sequence-length advantage normalization")
    ap.add_argument("--min_adv_threshold", type=float, default=1e-6, help="Minimum |advantage| required to keep a non-degenerate group")
    ap.add_argument("--dynamic_resample", action="store_true", help="DAPO dynamic top-up wave when active groups < target_active_groups")
    ap.add_argument("--target_active_groups", type=int, default=0, help="Target active groups for --dynamic_resample (0 = 0.75 * batch_size)")
    ap.add_argument("--adaptive_sampling", action="store_true", help="Efraimidis-Spirakis adaptive task sampling with online weight cooling/boosting")
    ap.add_argument("--arch_rodata_boost", action="store_true", help="Boost initial adaptive weights for aarch64 (3.0-3.5x), crash_parity (3.0x), and rodata (2.5x)")
    ap.add_argument("--hard_boost", action="store_true", help="Static 2x upweight of hard tasks when --adaptive_sampling is off")
    ap.add_argument("--curriculum", action="store_true", help="O0/O1 tasks for first 35%% of steps, then full O0..O3")
    ap.add_argument("--adv_fuzz_every", type=int, default=0, help="Mine adversarial differential counterexamples into corpus_train every N steps (0=off)")

    # Dev Eval, Checkpointing & In-Session Final Eval
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--eval_subset", type=int, default=64)
    ap.add_argument("--dev_nosig_eval", action="store_true", help="Also run zero-signature dev eval (enforce_same_tu_sig=True)")
    ap.add_argument(
        "--best_metric",
        type=str,
        default="combined",
        choices=["combined", "nosig", "dev"],
        help="Metric for best checkpoint selection when --dev_nosig_eval is set",
    )
    ap.add_argument("--skip_step0_eval", action="store_true", help="Skip initial baseline dev eval before step start_step+1")
    ap.add_argument("--save_state_every", type=int, default=10, help="Save resumable training state every N steps (0=periodic off)")
    ap.add_argument("--final_eval_splits", type=str, default="", help="Comma-separated benchmark splits to evaluate on best checkpoint inside this session")
    ap.add_argument("--final_eval_max_rows", type=int, default=0, help="Optional cap on rows per final eval split (0=full split)")
    ap.add_argument("--final_eval_max_tokens", type=int, default=0, help="Max tokens for final eval (0 = use --eval_max_tokens / --max_tokens)")
    ap.add_argument("--final_eval_nosig", action="store_true", help="Default zero-signature mode for --final_eval_splits")

    # Reward Ablation Switches
    ap.add_argument("--no_readability", action="store_true")
    ap.add_argument("--no_sanitizers", action="store_true")
    ap.add_argument("--no_fresh_seeds", action="store_true")
    ap.add_argument("--no_inventions", action="store_true")
    ap.add_argument("--no_crash_parity", action="store_true")
    return ap


# ---------------------------------------------------------------------------
# Main Training Orchestration
# ---------------------------------------------------------------------------


async def run_training(args: argparse.Namespace) -> None:
    if args.start_step < 0:
        raise ValueError(f"--start_step must be >= 0, got {args.start_step}")
    if args.start_step >= args.max_steps:
        raise ValueError(f"--start_step ({args.start_step}) must be < --max_steps ({args.max_steps})")

    ensure_fireworks_key()
    model_spec = resolve_model_spec(args.model)
    if args.reasoning_effort not in model_spec.valid_efforts:
        raise ValueError(
            f"Invalid --reasoning_effort '{args.reasoning_effort}' for '{model_spec.name}'. "
            f"Valid: {model_spec.valid_efforts}"
        )
    effort_choices = parse_effort_choices(args.effort_choices, model_spec)
    use_r3 = bool(args.use_r3 and not args.no_r3 and model_spec.is_moe)
    direct_mode = bool(args.direct_mode)
    eval_max_tokens = int(args.eval_max_tokens) if int(args.eval_max_tokens) > 0 else int(args.max_tokens)
    final_eval_max_tokens = int(args.final_eval_max_tokens) if int(args.final_eval_max_tokens) > 0 else eval_max_tokens

    grad_acc_norm = resolve_grad_acc_norm(args.loss_fn)
    loss_fn_config = build_loss_fn_config(
        args.loss_fn,
        gspo_clip_low=args.gspo_clip_low,
        gspo_clip_high=args.gspo_clip_high,
        seq_ratio_log_cap=args.seq_ratio_log_cap,
        clip_low_threshold=args.clip_low_threshold,
        clip_high_threshold=args.clip_high_threshold,
    )

    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    run_info_path = run_dir / "run_info.json"
    metrics_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.jsonl"

    print(
        f"[{args.run_name}] Loading train={args.train_jsonl}, dev={args.dev_jsonl} "
        f"(model={model_spec.base_model}, tier={args.training_tier}, loss={args.loss_fn}, "
        f"r3={use_r3}, grad_norm={grad_acc_norm})",
        flush=True,
    )
    train_rows = load_jsonl(args.train_jsonl)
    dev_rows = load_jsonl(args.dev_jsonl)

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

    print(f"[{args.run_name}] Loaded {len(train_items)} train tasks, {len(dev_items)} dev tasks", flush=True)

    mix_cfg = PromptMixConfig(
        nosig_prob=args.nosig_prob,
        rodata_drop_prob=args.rodata_drop_prob,
        param_regs_prob=args.param_regs_prob,
        asm_prob=args.asm_prob,
        hf_dialect_prob=args.hf_dialect_prob,
    )
    dev_include_pregs = args.param_regs_prob > 0.0
    dev_include_asm = args.asm_prob > 0.0

    reward_cfg, strict_eval_cfg = build_reward_configs(
        v5_reward=args.v5_reward,
        v5_hard_oracle=args.v5_hard_oracle,
        no_sanitizers=args.no_sanitizers,
        no_fresh_seeds=args.no_fresh_seeds,
        no_readability=args.no_readability,
        no_inventions=args.no_inventions,
    )

    tokenizer = load_hf_tokenizer(model_spec.hf_tokenizer_id)
    close_think_toks = (
        make_bf_close_tokens(tokenizer, model_spec)
        if (args.train_budget_forcing and not direct_mode)
        else []
    )

    rng = random.Random(args.seed + args.start_step * 997)
    easy_pool = [it for it in train_items if it[0].get("opt") in ("O0", "O1")]
    full_pool = list(train_items)
    if args.hard_boost and not args.adaptive_sampling:
        hard_items = [it for it in train_items if is_hard_task(it[0], it[1])]
        full_pool = train_items + hard_items
        print(
            f"[{args.run_name}] --hard_boost enabled: {len(hard_items)}/{len(train_items)} hard tasks upweighted 2x",
            flush=True,
        )

    task_weights: list[float] = []
    if args.adaptive_sampling:
        for r0, ts0 in train_items:
            hard = (
                is_hard_task(r0, ts0)
                or len(r0.get("ghidra_pseudo", "") or "") > 600
                or "struct" in (r0.get("extra_deps", "") or "")
            )
            task_weights.append(
                compute_initial_task_weight(r0, hard, arch_rodata_boost=args.arch_rodata_boost)
            )
        print(
            f"[{args.run_name}] --adaptive_sampling enabled over {len(train_items)} tasks"
            + (" (--arch_rodata_boost ON)" if args.arch_rodata_boost else ""),
            flush=True,
        )

    curriculum_switch = int(args.max_steps * 0.35) if args.curriculum else 0
    target_active = (
        int(args.target_active_groups)
        if int(args.target_active_groups) > 0
        else max(1, int(0.75 * args.batch_size))
    )

    run_info: dict[str, Any] = {
        "run_name": args.run_name,
        "model": args.model,
        "base_model": model_spec.base_model,
        "hf_tokenizer_id": model_spec.hf_tokenizer_id,
        "training_tier": args.training_tier,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "loss_fn": args.loss_fn,
        "loss_fn_config": loss_fn_config,
        "grad_accumulation_normalization": str(grad_acc_norm),
        "use_r3": use_r3,
        "kl_coef": float(args.kl_coef),
        "kl_ref_mode": args.kl_ref_mode,
        "kl_ref_kind": "",
        "session_id": "",
        "session_name": "",
        "run_id": "",
        "init_state": args.init_state,
        "resume_optimizer": bool(args.resume_optimizer),
        "start_step": args.start_step,
        "max_steps": args.max_steps,
        "best_dev_score": None,
        "best_step": None,
        "best_state": "",
        "best_sampler_snapshot": "",
        "last_state": "",
        "final_state": "",
        "final_sampler_snapshot": "",
        "latest_sampler_snapshot": "",
        "checkpoints": [],
        "final_eval": {},
        "status": "initializing",
        "started_at": _utc_now_iso(),
        "updated_at": _utc_now_iso(),
    }
    write_run_info(run_info_path, run_info)

    pool = ProcessPoolExecutor(
        max_workers=args.verify_workers,
        mp_context=multiprocessing.get_context("spawn"),
    )
    try:
        with FireworksServerlessSession(
            base_model=model_spec.base_model,
            tokenizer=tokenizer,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            training_tier=args.training_tier,
            init_state=args.init_state,
            with_optimizer=args.resume_optimizer,
            keep_session=args.keep_session,
            max_concurrency=args.max_inflight,
            backend_managed_concurrency=args.backend_managed_concurrency,
        ) as session:
            assert session.training_client is not None and session.service is not None
            training_client = session.training_client

            run_info["session_id"] = session.session_id
            run_info["session_name"] = session.session_name
            run_info["run_id"] = session.run_id
            run_info["status"] = "running"
            write_run_info(run_info_path, run_info)
            append_jsonl(
                metrics_path,
                {
                    "event": "session_start",
                    "step": args.start_step,
                    "session_id": session.session_id,
                    "session_name": session.session_name,
                    "run_id": session.run_id,
                    "model": model_spec.base_model,
                    "training_tier": args.training_tier,
                    "loss_fn": args.loss_fn,
                    "use_r3": use_r3,
                    "kl_coef": float(args.kl_coef),
                },
            )

            # Initial sampler publication
            sampler, latest_snap = session.publish_sampler(f"w_s{args.start_step:04d}")
            run_info["latest_sampler_snapshot"] = latest_snap
            run_info["best_sampler_snapshot"] = latest_snap
            write_run_info(run_info_path, run_info)
            sampler_stale = False

            # Optional frozen-reference client for KL anchoring
            ref_kl_client: Any = None
            ref_kl_kind: str = ""
            if float(args.kl_coef) > 0.0:
                ref_kl_client, ref_kl_kind = session.create_reference_client(
                    mode=args.kl_ref_mode,
                    ref_snapshot_path=args.ref_checkpoint,
                    max_concurrency=args.max_inflight,
                )
                run_info["kl_ref_kind"] = ref_kl_kind
                write_run_info(run_info_path, run_info)
                print(
                    f"[{args.run_name}] KL anchor enabled: coef={args.kl_coef}, clip={args.kl_clip}, "
                    f"mode={args.kl_ref_mode}, backend={ref_kl_kind}",
                    flush=True,
                )

            best_dev_score = -1.0
            if not args.skip_step0_eval and dev_items:
                dev_m0, score0 = await run_dev_eval_suite_async(
                    sampler,
                    tokenizer,
                    model_spec,
                    dev_items,
                    pool,
                    reasoning_effort=args.reasoning_effort,
                    direct_mode=direct_mode,
                    max_tokens=eval_max_tokens,
                    eval_cfg=strict_eval_cfg,
                    dev_nosig_eval=args.dev_nosig_eval,
                    best_metric=args.best_metric,
                    include_param_regs=dev_include_pregs,
                    include_asm=dev_include_asm,
                    budget_forcing=args.dev_budget_forcing,
                    bf_max_tokens=args.bf_max_tokens,
                    max_inflight=args.max_inflight,
                    sample_timeout_s=args.sample_timeout_s,
                    bf_timeout_s=args.bf_timeout_s,
                )
                print(f"[{args.run_name}] Step {args.start_step} dev: {json.dumps(dev_m0)}", flush=True)
                best_dev_score = float(score0)
                run_info["best_dev_score"] = best_dev_score
                run_info["best_step"] = args.start_step
                write_run_info(run_info_path, run_info)
                append_jsonl(
                    metrics_path,
                    {
                        "step": args.start_step,
                        "event": "baseline_eval",
                        "session_id": session.session_id,
                        "run_id": session.run_id,
                        "ckpt/sampler_snapshot": latest_snap,
                        **dev_m0,
                    },
                )

            for step in range(args.start_step + 1, args.max_steps + 1):
                t_step = time.perf_counter()

                # Ensure sampler reflects latest weights before rollouts
                if sampler_stale:
                    sampler, latest_snap = session.publish_sampler(f"w_s{step - 1:04d}")
                    run_info["latest_sampler_snapshot"] = latest_snap
                    write_run_info(run_info_path, run_info)
                    sampler_stale = False

                # Sample task batch (adaptive Efraimidis-Spirakis or uniform/curriculum)
                use_easy = args.curriculum and step <= curriculum_switch and len(easy_pool) >= args.batch_size
                if args.adaptive_sampling and not use_easy:
                    batch_idxs = sample_weighted_indices(task_weights, args.batch_size, rng)
                    batch = [train_items[i] for i in batch_idxs]
                else:
                    active_pool = easy_pool if use_easy else full_pool
                    batch_idxs = []
                    batch = rng.sample(active_pool, k=min(args.batch_size, len(active_pool)))

                # 1 & 2. Async pipelined wave-0 sampling + immediate CPU verification dispatch
                t_samp0 = time.perf_counter()
                verify_jobs, metas_batch, bf_used_total = await sample_wave_and_verify_async(
                    sampler,
                    tokenizer,
                    model_spec,
                    batch,
                    batch_idxs,
                    pool,
                    mix_cfg=mix_cfg,
                    reward_cfg=reward_cfg,
                    seed=args.seed,
                    step_num=step,
                    wave_tag="train",
                    group_size=args.group_size,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    reasoning_effort=args.reasoning_effort,
                    effort_choices=effort_choices,
                    direct_mode=direct_mode,
                    use_r3=use_r3,
                    close_think_toks=close_think_toks,
                    bf_max_tokens=args.bf_max_tokens,
                    max_inflight=args.max_inflight,
                    sample_timeout_s=args.sample_timeout_s,
                    bf_timeout_s=args.bf_timeout_s,
                )

                # 3. Collect verified rewards & build GSPO/RL datums (with DAPO top-up wave)
                groups_datums: list[list[sdk.Datum]] = []
                all_rbs: list[RewardBreakdown] = []
                sig_rbs: list[RewardBreakdown] = []
                nosig_rbs: list[RewardBreakdown] = []
                degenerate_groups = 0
                total_gen_tokens = 0
                total_think_tokens = 0
                total_think_closed = 0
                total_rollouts = 0
                r3_attached_datums = 0
                total_built_datums = 0
                adv_candidates: list[tuple[str, TaskSpec]] = []

                def _process_verify_jobs(v_jobs: list[GroupRolloutJob]) -> None:
                    nonlocal degenerate_groups, total_gen_tokens, total_think_tokens, total_think_closed, total_rollouts
                    nonlocal r3_attached_datums, total_built_datums
                    for job in v_jobs:
                        rbs: list[RewardBreakdown] = job.verify_fut.result()
                        if not rbs:
                            degenerate_groups += 1
                            continue
                        all_rbs.extend(rbs)
                        if job.meta.drop_sig:
                            nosig_rbs.extend(rbs)
                        else:
                            sig_rbs.extend(rbs)

                        concise_bonuses = compute_concise_bonuses(
                            rbs, job.toks_g, job.bf_g, args.concise_bonus
                        )
                        rewards_g: list[float] = []
                        for r, tok_seq, is_bf, c_bon in zip(rbs, job.toks_g, job.bf_g, concise_bonuses):
                            rew = r.total_reward
                            think_thr = max(256, int(args.think_len_threshold))
                            if (
                                (not direct_mode)
                                and args.think_len_penalty > 0.0
                                and r.all_match
                                and len(tok_seq) > think_thr
                            ):
                                excess = min(
                                    1.0, (len(tok_seq) - think_thr) / max(args.max_tokens - think_thr, 1000)
                                )
                                rew = max(0.0, rew - args.think_len_penalty * excess)
                            if is_bf and args.bf_penalty > 0.0:
                                rew = max(0.0, rew - args.bf_penalty)
                            if c_bon > 0.0:
                                rew = min(1.0, rew + c_bon)
                            rewards_g.append(rew)

                        mean_r = sum(rewards_g) / len(rewards_g)
                        advantages_g = [r - mean_r for r in rewards_g]
                        total_gen_tokens += sum(len(t) for t in job.toks_g)
                        total_think_tokens += sum(
                            _count_think_tokens(t, model_spec.think_close_id, direct_mode) for t in job.toks_g
                        )
                        total_think_closed += sum(1 for c in job.think_closed_g if c)
                        total_rollouts += len(job.toks_g)

                        # Adaptive sampling weight update
                        if args.adaptive_sampling and 0 <= job.orig_idx < len(task_weights):
                            task_weights[job.orig_idx] = update_adaptive_task_weight(
                                task_weights[job.orig_idx],
                                rbs,
                                rewards_g,
                                arch_rodata_boost=args.arch_rodata_boost,
                            )

                        # Passing candidates for periodic adversarial diff-fuzz mining
                        for txt, rb in zip(job.txts_g, rbs):
                            if rb.all_match and rb.compiled and len(adv_candidates) < 8:
                                adv_candidates.append(
                                    (extract_c_code(txt, target_name=job.task.func_name), job.task)
                                )
                                break

                        # Filter degenerate zero-variance groups
                        if max(abs(a) for a in advantages_g) < args.min_adv_threshold:
                            degenerate_groups += 1
                            continue

                        eff_advantages = (
                            scale_seq_normalized_advantages(advantages_g, job.masks_g)
                            if args.seq_norm_adv
                            else advantages_g
                        )
                        grp_datums: list[sdk.Datum] = []
                        for sampled_tokens, logprobs, tok_mask, r3_ref, advantage in zip(
                            job.toks_g, job.lps_g, job.masks_g, job.r3_g, eff_advantages
                        ):
                            if len(sampled_tokens) < 2:
                                continue
                            expected_mi_len = len(job.prompt_ids) + len(sampled_tokens) - 1
                            has_r3 = r3_ref is not None and len(r3_ref) == expected_mi_len
                            datum = build_gspo_datum(
                                job.prompt_ids,
                                sampled_tokens,
                                logprobs,
                                tok_mask,
                                advantage,
                                routing_refs=r3_ref if has_r3 else None,
                            )
                            grp_datums.append(datum)
                            total_built_datums += 1
                            if has_r3:
                                r3_attached_datums += 1
                        if grp_datums:
                            groups_datums.append(grp_datums)

                _process_verify_jobs(verify_jobs)

                # DAPO dynamic resampling top-up wave if active groups < target_active
                topup_groups = 0
                if args.dynamic_resample and len(groups_datums) < target_active:
                    need_n = min(max(8, target_active - len(groups_datums) + 4), 12)
                    if args.adaptive_sampling and task_weights:
                        used_set = set(batch_idxs)
                        masked_w = [0.0 if i in used_set else w for i, w in enumerate(task_weights)]
                        topup_idxs = sample_weighted_indices(masked_w, need_n, rng)
                        topup_batch = [train_items[i] for i in topup_idxs]
                    else:
                        topup_idxs = []
                        topup_batch = rng.sample(full_pool, k=min(need_n, len(full_pool)))
                    if topup_batch:
                        topup_groups = len(topup_batch)
                        tu_verify, tu_metas, tu_bf = await sample_wave_and_verify_async(
                            sampler,
                            tokenizer,
                            model_spec,
                            topup_batch,
                            topup_idxs,
                            pool,
                            mix_cfg=mix_cfg,
                            reward_cfg=reward_cfg,
                            seed=args.seed,
                            step_num=step,
                            wave_tag="train_topup",
                            group_size=args.group_size,
                            max_tokens=args.max_tokens,
                            temperature=args.temperature,
                            reasoning_effort=args.reasoning_effort,
                            effort_choices=effort_choices,
                            direct_mode=direct_mode,
                            use_r3=use_r3,
                            close_think_toks=close_think_toks,
                            bf_max_tokens=args.bf_max_tokens,
                            max_inflight=args.max_inflight,
                            sample_timeout_s=args.sample_timeout_s,
                            bf_timeout_s=args.bf_timeout_s,
                        )
                        metas_batch.extend(tu_metas)
                        bf_used_total += tu_bf
                        verify_jobs.extend(tu_verify)
                        _process_verify_jobs(tu_verify)

                sample_s = time.perf_counter() - t_samp0
                n_datums = sum(len(g) for g in groups_datums)

                # 3b. Optional frozen-reference KL anchor (applied in-place before substep split)
                kl_metrics: dict[str, Any] = {}
                if ref_kl_client is not None and n_datums > 0 and float(args.kl_coef) > 0.0:
                    t_kl0 = time.perf_counter()
                    flat_datums = [d for grp in groups_datums for d in grp]
                    if ref_kl_kind == "forward":
                        ref_lps_list = await compute_ref_logprobs_forward_async(ref_kl_client, flat_datums)
                    else:
                        ref_lps_list = await compute_ref_logprobs_sampler_async(
                            ref_kl_client,
                            flat_datums,
                            max_inflight=args.max_inflight,
                            http_timeout=min(float(args.sample_timeout_s), 300.0),
                        )
                    kl_metrics = apply_kl_anchor_to_datums_fw(
                        flat_datums,
                        ref_lps_list,
                        kl_coef=float(args.kl_coef),
                        kl_clip=float(args.kl_clip),
                    )
                    kl_metrics["time/kl_ref_s"] = round(time.perf_counter() - t_kl0, 2)

                # 4. Fireworks forward_backward (with optional substep grad accumulation) + single optim_step
                t_opt0 = time.perf_counter()
                cur_lr = compute_cosine_lr(
                    step,
                    args.max_steps,
                    args.lr,
                    warmup_steps=args.warmup_steps,
                    min_lr_ratio=args.min_lr_ratio,
                    use_cosine=args.cosine_lr,
                )
                step_adam = sdk.AdamParams(learning_rate=cur_lr, beta1=0.9, beta2=0.95, eps=1e-8)
                sub_batches = split_groups_into_substeps(groups_datums, args.num_substeps)
                optim_metrics: dict[str, Any] = {
                    "optim/lr": round(cur_lr, 8),
                    "optim/num_substeps": len(sub_batches),
                    "optim/grad_acc_norm": str(grad_acc_norm),
                    **kl_metrics,
                }

                if sub_batches:
                    # Accumulate gradients across intact-group substeps, then apply ONE normalized optim_step.
                    fb_futs = [
                        training_client.forward_backward(
                            sb,
                            loss_fn=args.loss_fn,
                            loss_fn_config=loss_fn_config,
                        )
                        for sb in sub_batches
                    ]
                    opt_fut = training_client.optim_step(
                        step_adam,
                        grad_accumulation_normalization=grad_acc_norm,
                    )
                    fb_results = [f.result() for f in fb_futs]
                    opt_res = opt_fut.result()
                    sampler_stale = True

                    # Aggregate loss & MoE router metrics across substeps
                    loss_accum: dict[str, list[float]] = {}
                    for fbr in fb_results:
                        if fbr and fbr.metrics:
                            for k, v in fbr.metrics.items():
                                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                                    loss_accum.setdefault(k, []).append(float(v))
                    for k, vals in loss_accum.items():
                        optim_metrics[f"loss/{k}"] = round(sum(vals) / len(vals), 6)
                    if opt_res and opt_res.metrics:
                        for k, v in opt_res.metrics.items():
                            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                                optim_metrics[f"optim/{k}"] = round(float(v), 6)
                opt_s = time.perf_counter() - t_opt0

                # 5. Optional Adversarial Differential Fuzzing Round
                adv_found = 0
                if args.adv_fuzz_every > 0 and step % args.adv_fuzz_every == 0 and adv_candidates:
                    adv_futs = [
                        (
                            pool.submit(
                                _adv_diff_fuzz_worker,
                                cc,
                                tspec,
                                args.seed * 100000 + step * 31 + idx,
                            ),
                            tspec,
                        )
                        for idx, (cc, tspec) in enumerate(adv_candidates)
                    ]
                    for af, tspec in adv_futs:
                        ces = af.result()
                        if ces:
                            tspec.corpus_train = ces + tspec.corpus_train[:20]
                            adv_found += len(ces)

                # 6. Aggregate telemetry
                n_tot = max(len(all_rbs), 1)
                n_meta = max(len(metas_batch), 1)
                compiled = [r for r in all_rbs if r.compiled]
                cp_rbs = [r for r in all_rbs if r.n_crash_cases > 0]
                step_metrics: dict[str, Any] = {
                    "step": step,
                    "session_id": session.session_id,
                    "run_id": session.run_id,
                    "train/reward": round(sum(r.total_reward for r in all_rbs) / n_tot, 4),
                    "train/compile_rate": round(len(compiled) / n_tot, 4),
                    "train/all_match_rate": round(sum(1 for r in all_rbs if r.all_match) / n_tot, 4),
                    "train/mean_pass_rate": round(sum(r.pass_rate for r in all_rbs) / n_tot, 4),
                    "train/readability_gain": round(
                        sum(r.readability_gain for r in compiled) / max(len(compiled), 1), 4
                    ),
                    "train/mean_inventions": round(
                        sum(r.n_inventions for r in compiled) / max(len(compiled), 1), 3
                    ),
                    "train/asan_crash_rate": round(
                        sum(1 for r in compiled if r.n_cand_crashes > 0) / max(len(compiled), 1), 4
                    ),
                    "train/timeout_rate": round(
                        sum(1 for r in compiled if r.n_cand_timeouts > 0) / max(len(compiled), 1), 4
                    ),
                    "train/forbidden_rate": round(
                        sum(1 for r in all_rbs if r.forbidden_reason is not None) / n_tot, 4
                    ),
                    "train/mean_length_ratio": round(sum(r.length_ratio for r in all_rbs) / n_tot, 3),
                    "train/mean_gen_tokens": round(total_gen_tokens / max(total_rollouts, 1), 1),
                    "train/mean_think_tokens": round(total_think_tokens / max(total_rollouts, 1), 1),
                    "train/think_closed_rate": round(total_think_closed / max(total_rollouts, 1), 4),
                    "train/r3_aligned_frac": round(
                        r3_attached_datums / max(total_built_datums, 1), 4
                    ),
                    "train/degenerate_group_frac": round(degenerate_groups / n_meta, 3),
                    "train/active_groups": len(groups_datums),
                    "train/topup_groups": topup_groups,
                    "train/n_datums": n_datums,
                    "train/crash_parity_rate": (
                        round(sum(r.crash_parity_rate for r in cp_rbs) / max(len(cp_rbs), 1), 4)
                        if cp_rbs
                        else None
                    ),
                    "train/adv_counterexamples": adv_found,
                    "train/nosig_frac": round(sum(1 for m in metas_batch if m.drop_sig) / n_meta, 3),
                    "train/rodata_drop_frac": round(
                        sum(1 for m in metas_batch if m.drop_rodata) / n_meta, 3
                    ),
                    "train/hf_dialect_frac": round(
                        sum(1 for m in metas_batch if m.apply_hf_dialect) / n_meta, 3
                    ),
                    "train/budget_forced": bf_used_total,
                    "train/sig_ok_rate": round(sum(1 for r in all_rbs if r.sig_ok) / n_tot, 4),
                    "time/sample_s": round(sample_s, 2),
                    "time/opt_s": round(opt_s, 2),
                    "time/step_s": round(time.perf_counter() - t_step, 2),
                    **optim_metrics,
                }
                if nosig_rbs:
                    step_metrics["train/nosig_reward"] = round(
                        sum(r.total_reward for r in nosig_rbs) / len(nosig_rbs), 4
                    )
                    step_metrics["train/nosig_all_match_rate"] = round(
                        sum(1 for r in nosig_rbs if r.all_match) / len(nosig_rbs), 4
                    )
                if sig_rbs and nosig_rbs:
                    step_metrics["train/sig_reward"] = round(
                        sum(r.total_reward for r in sig_rbs) / len(sig_rbs), 4
                    )
                    step_metrics["train/sig_all_match_rate"] = round(
                        sum(1 for r in sig_rbs if r.all_match) / len(sig_rbs), 4
                    )

                # 7. Qualitative sample audit every 10 steps (+ first step)
                if verify_jobs and (step % 10 == 0 or step == args.start_step + 1):
                    vj0 = verify_jobs[0]
                    rbs0 = vj0.verify_fut.result()
                    if rbs0 and vj0.txts_g:
                        best_cand_txt = max(zip(vj0.txts_g, rbs0), key=lambda x: x[1].total_reward)[0]
                        append_jsonl(
                            samples_path,
                            {
                                "step": step,
                                "task_id": vj0.task.task_id,
                                "drop_sig": vj0.meta.drop_sig,
                                "ghidra_preview": vj0.row["ghidra_pseudo"][:500],
                                "best_candidate": best_cand_txt[:800],
                                "rewards_group": [round(r.total_reward, 3) for r in rbs0],
                            },
                        )

                # 8. Periodic held-out dev eval & best checkpoint saving
                if args.eval_every > 0 and dev_items and (step % args.eval_every == 0 or step == args.max_steps):
                    if sampler_stale:
                        sampler, latest_snap = session.publish_sampler(f"w_s{step:04d}")
                        run_info["latest_sampler_snapshot"] = latest_snap
                        write_run_info(run_info_path, run_info)
                        sampler_stale = False

                    dev_m, dev_score = await run_dev_eval_suite_async(
                        sampler,
                        tokenizer,
                        model_spec,
                        dev_items,
                        pool,
                        reasoning_effort=args.reasoning_effort,
                        direct_mode=direct_mode,
                        max_tokens=eval_max_tokens,
                        eval_cfg=strict_eval_cfg,
                        dev_nosig_eval=args.dev_nosig_eval,
                        best_metric=args.best_metric,
                        include_param_regs=dev_include_pregs,
                        include_asm=dev_include_asm,
                        budget_forcing=args.dev_budget_forcing,
                        bf_max_tokens=args.bf_max_tokens,
                        max_inflight=args.max_inflight,
                        sample_timeout_s=args.sample_timeout_s,
                        bf_timeout_s=args.bf_timeout_s,
                    )
                    step_metrics.update(dev_m)
                    step_metrics["dev/selection_score"] = round(dev_score, 4)

                    if dev_score > best_dev_score:
                        best_dev_score = float(dev_score)
                        best_state_path = session.save_training_state(
                            f"st_best_s{step:04d}", timeout=args.save_state_timeout_s
                        )
                        best_snap_saved = training_client.save_weights_for_sampler(
                            sanitize_ckpt_name(f"best_s{step:04d}")
                        ).result()
                        best_snap_path = str(best_snap_saved.path)

                        run_info["best_dev_score"] = best_dev_score
                        run_info["best_step"] = step
                        run_info["best_state"] = best_state_path
                        run_info["best_sampler_snapshot"] = best_snap_path
                        run_info["last_state"] = best_state_path
                        ckpt_rec: dict[str, Any] = {
                            "step": step,
                            "kind": "best",
                            "state_path": best_state_path,
                            "sampler_snapshot": best_snap_path,
                            "selection_score": best_dev_score,
                            "dev_reward": dev_m["dev/reward"],
                            "dev_all_match": dev_m["dev/all_match_rate"],
                        }
                        if "dev_nosig/reward" in dev_m:
                            ckpt_rec["dev_nosig_reward"] = dev_m["dev_nosig/reward"]
                            ckpt_rec["dev_nosig_all_match"] = dev_m["dev_nosig/all_match_rate"]
                        run_info["checkpoints"].append(ckpt_rec)
                        write_run_info(run_info_path, run_info)

                        step_metrics["ckpt/best_state"] = best_state_path
                        step_metrics["ckpt/best_sampler_snapshot"] = best_snap_path
                        nosig_note = (
                            f", dev_nosig_r={dev_m['dev_nosig/reward']:.4f}, "
                            f"dev_nosig_match={dev_m['dev_nosig/all_match_rate']:.4f}"
                            if "dev_nosig/reward" in dev_m
                            else ""
                        )
                        print(
                            f"  [NEW BEST @ step {step}] score={best_dev_score:.4f}, "
                            f"dev_r={dev_m['dev/reward']:.4f}, dev_match={dev_m['dev/all_match_rate']:.4f}"
                            f"{nosig_note} | state={best_state_path} | snap={best_snap_path}",
                            flush=True,
                        )

                # 9. Periodic resumable training state checkpoint
                if args.save_state_every > 0 and step % args.save_state_every == 0 and step < args.max_steps:
                    st_path = session.save_training_state(
                        f"st_s{step:04d}", timeout=args.save_state_timeout_s
                    )
                    run_info["last_state"] = st_path
                    run_info["checkpoints"].append(
                        {"step": step, "kind": "periodic_state", "state_path": st_path}
                    )
                    write_run_info(run_info_path, run_info)
                    step_metrics["ckpt/state_path"] = st_path

                append_jsonl(metrics_path, step_metrics)

                dev_str = ""
                if "dev/reward" in step_metrics:
                    dev_str = (
                        f" | DEV R={step_metrics['dev/reward']:.3f} "
                        f"match={step_metrics['dev/all_match_rate']:.2f} "
                        f"R2I={step_metrics['dev/mean_r2i']:.1f}"
                    )
                    if "dev_nosig/reward" in step_metrics:
                        dev_str += (
                            f" | NOSIG R={step_metrics['dev_nosig/reward']:.3f} "
                            f"match={step_metrics['dev_nosig/all_match_rate']:.2f}"
                        )
                kl_str = f" kl={step_metrics['kl/policy_ref']:.4f}" if "kl/policy_ref" in step_metrics else ""
                print(
                    f"[{args.run_name}] step {step:03d}/{args.max_steps} | "
                    f"R={step_metrics['train/reward']:.3f} comp={step_metrics['train/compile_rate']:.2f} "
                    f"match={step_metrics['train/all_match_rate']:.2f} "
                    f"read={step_metrics['train/readability_gain']:.2f} "
                    f"inv={step_metrics['train/mean_inventions']:.2f} "
                    f"degen={step_metrics['train/degenerate_group_frac']:.2f} "
                    f"think={step_metrics['train/mean_think_tokens']:.0f}/{step_metrics['train/mean_gen_tokens']:.0f} "
                    f"r3={step_metrics['train/r3_aligned_frac']:.2f}{kl_str} "
                    f"lr={cur_lr:.2e} ({step_metrics['time/step_s']:.1f}s){dev_str}",
                    flush=True,
                )

            # 10. Save final sampler snapshot + final resumable state
            _, final_snap = session.publish_sampler("w_final")
            final_state = session.save_training_state("st_final", timeout=args.save_state_timeout_s)
            run_info["final_sampler_snapshot"] = final_snap
            run_info["latest_sampler_snapshot"] = final_snap
            run_info["final_state"] = final_state
            run_info["last_state"] = final_state
            run_info["checkpoints"].append(
                {
                    "step": args.max_steps,
                    "kind": "final",
                    "state_path": final_state,
                    "sampler_snapshot": final_snap,
                }
            )
            write_run_info(run_info_path, run_info)
            append_jsonl(
                metrics_path,
                {
                    "event": "final_checkpoint",
                    "step": args.max_steps,
                    "session_id": session.session_id,
                    "run_id": session.run_id,
                    "ckpt/final_state": final_state,
                    "ckpt/final_sampler_snapshot": final_snap,
                    "ckpt/best_state": run_info["best_state"],
                    "ckpt/best_sampler_snapshot": run_info["best_sampler_snapshot"],
                },
            )

            # 11. Optional in-session final benchmark evaluation on the BEST checkpoint ($0 free!)
            split_specs = [s.strip() for s in args.final_eval_splits.split(",") if s.strip()]
            if split_specs:
                eval_sampler = session.sampler
                assert eval_sampler is not None
                eval_ckpt_desc = final_snap
                best_snap = run_info.get("best_sampler_snapshot", "")
                best_st = run_info.get("best_state", "")
                best_step = run_info.get("best_step")
                temp_best_sampler: sdk.FiretitanSamplingClient | None = None

                if best_step is not None and best_step != args.max_steps and (best_snap or best_st):
                    print(
                        f"[{args.run_name}] Selecting best checkpoint from step {best_step} "
                        f"for in-session final eval...",
                        flush=True,
                    )
                    if best_snap:
                        try:
                            temp_best_sampler = session.create_sampler_for_path(best_snap)
                            eval_sampler = temp_best_sampler
                            eval_ckpt_desc = best_snap
                        except Exception as e:
                            print(
                                f"[{args.run_name}] Direct best snapshot sampler failed ({e}); "
                                f"reloading best_state='{best_st}'...",
                                flush=True,
                            )
                            temp_best_sampler = None
                    if temp_best_sampler is None and best_st:
                        training_client.load_state(best_st).result()
                        eval_sampler, eval_ckpt_desc = session.publish_sampler("best_eval")

                ds_dir = Path(args.ds_dir)
                final_eval_dir = run_dir / "final_eval"
                final_eval_dir.mkdir(parents=True, exist_ok=True)
                all_final_summaries: dict[str, Any] = {
                    "run_name": args.run_name,
                    "checkpoint": eval_ckpt_desc,
                    "best_step": best_step,
                    "best_state": best_st,
                    "splits": {},
                }
                try:
                    for raw_spec in split_specs:
                        sp_name, sp_nosig = parse_final_eval_split_spec(raw_spec, args.final_eval_nosig)
                        if sp_name not in BENCH_FILES:
                            raise ValueError(
                                f"Unknown final eval split '{sp_name}'. Available: {sorted(BENCH_FILES.keys())}"
                            )
                        sp_path = ds_dir / Path(BENCH_FILES[sp_name]).name
                        if not sp_path.exists():
                            print(f"[{args.run_name}] Skipping missing final eval split {sp_path}", flush=True)
                            continue
                        summary, recs = await evaluate_benchmark_split_async(
                            sp_name,
                            sp_path,
                            eval_sampler,
                            tokenizer,
                            model_spec,
                            pool,
                            reasoning_effort=args.reasoning_effort,
                            direct_mode=direct_mode,
                            max_tokens=final_eval_max_tokens,
                            no_signature=sp_nosig,
                            include_param_regs=dev_include_pregs,
                            include_asm=dev_include_asm,
                            budget_forcing=args.dev_budget_forcing,
                            bf_max_tokens=args.bf_max_tokens,
                            max_rows=args.final_eval_max_rows,
                            max_inflight=args.max_inflight,
                            sample_timeout_s=args.sample_timeout_s,
                            bf_timeout_s=args.bf_timeout_s,
                        )
                        rec_key = f"{sp_name}_nosig" if sp_nosig and ":" in raw_spec else sp_name
                        all_final_summaries["splits"][rec_key] = summary
                        run_info["final_eval"][rec_key] = summary
                        with (final_eval_dir / f"{rec_key}_records.jsonl").open("w", encoding="utf-8") as rf:
                            for rec in recs:
                                rf.write(json.dumps(rec) + "\n")
                        (final_eval_dir / "summary.json").write_text(
                            json.dumps(all_final_summaries, indent=2), encoding="utf-8"
                        )
                        write_run_info(run_info_path, run_info)
                        append_jsonl(
                            metrics_path,
                            {
                                "event": "final_eval_split",
                                "step": args.max_steps,
                                "split": rec_key,
                                "checkpoint": eval_ckpt_desc,
                                "summary": summary,
                            },
                        )
                finally:
                    if temp_best_sampler is not None:
                        try:
                            temp_best_sampler.close()
                        except Exception:
                            pass

            run_info["status"] = "completed"
            write_run_info(run_info_path, run_info)
            print(
                f"[{args.run_name}] DONE! final_state={final_state}, final_snap={final_snap}, "
                f"best_state={run_info['best_state']}, best_snap={run_info['best_sampler_snapshot']}",
                flush=True,
            )
    except BaseException as exc:
        run_info["status"] = f"failed:{type(exc).__name__}"
        write_run_info(run_info_path, run_info)
        raise
    finally:
        pool.shutdown(wait=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()

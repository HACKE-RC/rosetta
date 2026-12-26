"""Fireworks Serverless Training & GLM 5.3 Flash utilities for Rosetta.

Supports:
- Free Serverless Training (`training_tier="free"`) for GLM 5.3 Flash
  (`accounts/fireworks/models/glm-5p3-flash`) and Inkling 2 Small
  (`accounts/fireworks/models/inkling-2-small`).
- Exact GLM-5.3-Flash chat template rendering (`reasoning_effort` = low/high/max
  plus direct non-thinking mode), `</think>`-safe decoding, and budget forcing.
- MoE Router Replay (R3) via compact `RoutingReferences` aligned to model inputs.
- Native Fireworks built-in GSPO datum construction (`response_mask` int64).
- Safe session lifecycle management with idempotent `delete_training_session()`
  cleanup so the 1-active-free-run slot is never leaked.
"""

from __future__ import annotations

import asyncio
import atexit
import os
import re
import signal
import time
import urllib.error
import urllib.request
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from fireworks.training import sdk
from fireworks.training.sdk.routing import (
    RoutingReferences,
    concat_routing,
    routing_model_input_kwargs,
)

SERVERLESS_BASE_URL = "https://api.fireworks.ai/training/v1/serverless"
CONTROL_PLANE_URL = "https://api.fireworks.ai/v1"

GLM53_FLASH_MODEL = "accounts/fireworks/models/glm-5p3-flash"
GLM53_FLASH_HF = "zai-org/GLM-5.3-Flash"

INKLING2_SMALL_MODEL = "accounts/fireworks/models/inkling-2-small"
INKLING2_SMALL_HF = "thinkingmachines/Inkling-2-Small"

# Exact verified special token IDs for zai-org/GLM-5.3-Flash
GLM53_EOS_ID = 154820           # <|endoftext|>
GLM53_USER_ID = 154827          # <|user|>
GLM53_OBSERVATION_ID = 154829   # <|observation|>
GLM53_THINK_OPEN_ID = 154841    # <think>
GLM53_THINK_CLOSE_ID = 154842   # </think>
GLM53_STOP_IDS = (GLM53_EOS_ID, GLM53_USER_ID, GLM53_OBSERVATION_ID)
GLM53_STOP_STRS = ("<|endoftext|>", "<|user|>", "<|observation|>")

BF_CLOSE_CUE_TEXT = "\nI have traced the complete logic. Final clean C function:\n"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    base_model: str
    hf_tokenizer_id: str
    max_seq_len: int
    think_close_id: int
    stop_ids: tuple[int, ...]
    stop_strs: tuple[str, ...]
    valid_efforts: tuple[str, ...]
    default_effort: str
    is_moe: bool = True


MODEL_SPECS: dict[str, ModelSpec] = {
    "glm-5p3-flash": ModelSpec(
        name="glm-5p3-flash",
        base_model=GLM53_FLASH_MODEL,
        hf_tokenizer_id=GLM53_FLASH_HF,
        max_seq_len=200064,
        think_close_id=GLM53_THINK_CLOSE_ID,
        stop_ids=GLM53_STOP_IDS,
        stop_strs=GLM53_STOP_STRS,
        valid_efforts=("low", "high", "max"),
        default_effort="low",
        is_moe=True,
    ),
    GLM53_FLASH_MODEL: ModelSpec(
        name="glm-5p3-flash",
        base_model=GLM53_FLASH_MODEL,
        hf_tokenizer_id=GLM53_FLASH_HF,
        max_seq_len=200064,
        think_close_id=GLM53_THINK_CLOSE_ID,
        stop_ids=GLM53_STOP_IDS,
        stop_strs=GLM53_STOP_STRS,
        valid_efforts=("low", "high", "max"),
        default_effort="low",
        is_moe=True,
    ),
    "inkling-2-small": ModelSpec(
        name="inkling-2-small",
        base_model=INKLING2_SMALL_MODEL,
        hf_tokenizer_id=INKLING2_SMALL_HF,
        max_seq_len=262144,
        think_close_id=200004,
        stop_ids=(200006, 200010),
        stop_strs=(),
        valid_efforts=("low", "medium", "high"),
        default_effort="low",
        is_moe=True,
    ),
    INKLING2_SMALL_MODEL: ModelSpec(
        name="inkling-2-small",
        base_model=INKLING2_SMALL_MODEL,
        hf_tokenizer_id=INKLING2_SMALL_HF,
        max_seq_len=262144,
        think_close_id=200004,
        stop_ids=(200006, 200010),
        stop_strs=(),
        valid_efforts=("low", "medium", "high"),
        default_effort="low",
        is_moe=True,
    ),
}


def resolve_model_spec(model_name: str) -> ModelSpec:
    key = model_name.strip()
    if key in MODEL_SPECS:
        return MODEL_SPECS[key]
    raise ValueError(f"Unsupported Fireworks model '{model_name}'. Known: {sorted(MODEL_SPECS.keys())}")


def ensure_fireworks_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY", "").strip()
    if not key:
        raise RuntimeError("FIREWORKS_API_KEY environment variable is not set.")
    return key


def load_hf_tokenizer(hf_tokenizer_id: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(hf_tokenizer_id)


def build_prompt_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    model_spec: ModelSpec,
    reasoning_effort: str = "low",
    direct_mode: bool = False,
) -> list[int]:
    """Render chat messages into exact token IDs matching the model's template."""
    if model_spec.name == "glm-5p3-flash":
        eff = reasoning_effort if reasoning_effort in model_spec.valid_efforts else model_spec.default_effort
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=eff,
        )
        if direct_mode:
            if rendered.endswith("<|assistant|><think>"):
                rendered = rendered[: -len("<think>")] + "</think>"
            elif rendered.endswith("<think>"):
                rendered = rendered[: -len("<think>")] + "</think>"
        return list(tokenizer.encode(rendered, add_special_tokens=False))

    # Generic HF chat template fallback
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return list(tokenizer.encode(rendered, add_special_tokens=False))


def strip_trailing_stop_tokens(tokens: Sequence[int], stop_ids: Sequence[int]) -> list[int]:
    stop_set = set(int(x) for x in stop_ids)
    out = [int(t) for t in tokens]
    while out and out[-1] in stop_set:
        out.pop()
    return out


def decode_completion_tokens(
    tokenizer: Any,
    tokens: Sequence[int],
    *,
    model_spec: ModelSpec,
    direct_mode: bool = False,
) -> tuple[str, bool]:
    """Decode completion tokens into `(visible_content, think_closed)`.

    Strictly separates reasoning tokens before `</think>` from visible answer tokens
    so `extract_c_code` never accidentally parses scratchpad code from `<think>`.
    """
    stop_set = set(model_spec.stop_ids)
    toks = [int(t) for t in tokens]
    if direct_mode:
        clean = [t for t in toks if t not in stop_set]
        return tokenizer.decode(clean, skip_special_tokens=True), True

    close_id = model_spec.think_close_id
    last_close = -1
    for i, t in enumerate(toks):
        if t == close_id:
            last_close = i
    if last_close >= 0:
        content_toks = [t for t in toks[last_close + 1 :] if t not in stop_set]
        return tokenizer.decode(content_toks, skip_special_tokens=True), True

    # Fallback: check string-level </think> only if tokenizer merged it
    raw = tokenizer.decode(toks, skip_special_tokens=False)
    if "</think>" in raw:
        after = raw.rsplit("</think>", 1)[1]
        for s in model_spec.stop_strs:
            after = after.replace(s, "")
        return after.strip(), True
    return "", False


def make_bf_close_tokens(tokenizer: Any, model_spec: ModelSpec, cue_text: str = BF_CLOSE_CUE_TEXT) -> list[int]:
    return list(tokenizer.encode(cue_text, add_special_tokens=False)) + [int(model_spec.think_close_id)]


# ---------------------------------------------------------------------------
# MoE Router Replay (R3) & GSPO Datum Construction
# ---------------------------------------------------------------------------


def reference_gaps(length: int) -> RoutingReferences:
    """Compact empty R3 span for prompt or masked cue positions."""
    return RoutingReferences(
        length, (), ({"input_token_start": 0, "count": length},) if length > 0 else ()
    )


def align_r3_routing(
    routing_matrices: RoutingReferences | None,
    prompt_len: int,
    model_input_len: int,
    *,
    completion_only: bool = True,
) -> RoutingReferences | None:
    """Align sampled R3 routing references to `model_input_len = prompt_len + comp_len - 1`."""
    if routing_matrices is None or len(routing_matrices) == 0:
        return None
    prefix_len = max(0, prompt_len - 1)
    expected_comp = max(0, model_input_len - prefix_len)
    rlen = len(routing_matrices)
    if rlen == model_input_len:
        if completion_only and prefix_len > 0:
            return concat_routing(reference_gaps(prefix_len), routing_matrices[prefix_len:])
        return routing_matrices
    if rlen == expected_comp:
        return concat_routing(reference_gaps(prefix_len), routing_matrices)
    if rlen == expected_comp + 1:
        # Some backends include one extra trailing row; slice to exact completion length.
        return concat_routing(reference_gaps(prefix_len), routing_matrices[:expected_comp])
    if rlen == model_input_len + 1:
        sliced = routing_matrices[:model_input_len]
        if completion_only and prefix_len > 0:
            return concat_routing(reference_gaps(prefix_len), sliced[prefix_len:])
        return sliced
    return None


def align_bf_r3_routing(
    r3_t1: RoutingReferences | None,
    len_t1: int,
    len_cue: int,
    r3_t2: RoutingReferences | None,
    len_t2: int,
    prompt_len: int,
) -> RoutingReferences | None:
    """Align R3 routing references across a two-pass budget-forced completion."""
    if r3_t1 is None and r3_t2 is None:
        return None
    prefix_len = max(0, prompt_len - 1)
    parts: list[RoutingReferences] = [reference_gaps(prefix_len)]

    if r3_t1 is not None and len(r3_t1) >= len_t1:
        parts.append(r3_t1[:len_t1])
    else:
        parts.append(reference_gaps(len_t1))

    if len_cue > 0:
        parts.append(reference_gaps(len_cue))

    if len_t2 > 0:
        if r3_t2 is not None and len(r3_t2) >= len_t2:
            parts.append(r3_t2[:len_t2])
        else:
            parts.append(reference_gaps(len_t2))

    merged = concat_routing(*parts)
    # model_input has length prompt_len + (len_t1 + len_cue + len_t2) - 1 = prefix_len + len_t1 + len_cue + len_t2
    expected_len = prefix_len + len_t1 + len_cue + len_t2
    if len(merged) != expected_len:
        return None
    return merged


def build_gspo_datum(
    prompt_ids: Sequence[int],
    full_tokens: Sequence[int],
    full_logprobs: Sequence[float],
    token_mask: Sequence[float],
    advantage: float,
    *,
    routing_refs: RoutingReferences | None = None,
) -> sdk.Datum:
    """Build a native Fireworks `sdk.Datum` for built-in GSPO / PPO / CISPO / IS.

    Follows Fireworks cookbook `build_policy_datums` contract:
    - `model_input`: `prompt_ids + full_tokens[:-1]` (plus optional R3 `routing_references`)
    - `target_tokens`: int64 `[0]*(len(prompt_ids)-1) + full_tokens`
    - `logprobs`: float32 `[0.0]*(len(prompt_ids)-1) + full_logprobs`
    - `advantages`: float32 `[0.0]*(len(prompt_ids)-1) + [adv*m for m in token_mask]`
    - `response_mask`: int64 `[0]*(len(prompt_ids)-1) + [1 if m > 0.5 else 0 for m in token_mask]`
    """
    prompt_list = [int(t) for t in prompt_ids]
    comp_list = [int(t) for t in full_tokens]
    if not prompt_list or not comp_list:
        raise ValueError("build_gspo_datum requires non-empty prompt_ids and full_tokens")
    if len(full_logprobs) != len(comp_list) or len(token_mask) != len(comp_list):
        raise ValueError(
            f"Length mismatch: comp={len(comp_list)}, lp={len(full_logprobs)}, mask={len(token_mask)}"
        )

    ob_len = len(prompt_list) - 1
    input_ids = prompt_list + comp_list[:-1]
    n_tokens = ob_len + len(comp_list)
    assert len(input_ids) == n_tokens

    r3_kwargs: dict[str, Any] = {}
    if routing_refs is not None:
        if len(routing_refs) == n_tokens:
            r3_kwargs = routing_model_input_kwargs(routing_refs)

    model_input = sdk.ModelInput(
        chunks=[sdk.EncodedTextChunk(tokens=input_ids)],
        **r3_kwargs,
    )

    target_tokens = [0] * ob_len + comp_list
    padded_logprobs = [0.0] * ob_len + [
        float(lp) if m > 0.5 else 0.0 for lp, m in zip(full_logprobs, token_mask)
    ]
    padded_advantages = [0.0] * ob_len + [
        float(advantage) if m > 0.5 else 0.0 for m in token_mask
    ]
    response_mask = [0] * ob_len + [1 if m > 0.5 else 0 for m in token_mask]

    return sdk.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": sdk.TensorData(data=target_tokens, dtype="int64", shape=[n_tokens]),
            "logprobs": sdk.TensorData(data=padded_logprobs, dtype="float32", shape=[n_tokens]),
            "advantages": sdk.TensorData(data=padded_advantages, dtype="float32", shape=[n_tokens]),
            "response_mask": sdk.TensorData(data=response_mask, dtype="int64", shape=[n_tokens]),
        },
    )


# ---------------------------------------------------------------------------
# Checkpoint name hygiene (Serverless promotion limit: <= 17 chars)
# ---------------------------------------------------------------------------


def sanitize_ckpt_name(name: str, max_len: int = 17) -> str:
    """Sanitize a Fireworks checkpoint/snapshot name: lowercase a-z, 0-9, hyphens only, <= 17 chars."""
    clean = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    if not clean or not clean[0].isalnum():
        clean = f"c-{clean}" if clean else "ckpt"
    clean = clean[:max_len].rstrip("-")
    return clean or "ckpt"


# ---------------------------------------------------------------------------
# Concurrency & Reference-Model KL Anchor Helpers
# ---------------------------------------------------------------------------


def build_concurrency_kwargs(
    max_concurrency: int | None = None,
    *,
    backend_managed_concurrency: bool = False,
) -> dict[str, Any]:
    """Build kwargs for `service.create_sampling_client(...)`.

    On Fireworks Serverless, the SDK default `AdaptiveConcurrencyController` starts at
    `initial_window=8` and halves to 4->2->1 on any transient 429/503/timeout (taking 32
    clean responses per +1 recovery). Using `FixedConcurrencyController(max_concurrency)`
    (on a single event loop) or `backend_managed_concurrency=True` prevents serial collapse.
    """
    if backend_managed_concurrency:
        return {"backend_managed_concurrency": True}
    if max_concurrency is not None and int(max_concurrency) > 0:
        return {"concurrency_controller": sdk.FixedConcurrencyController(int(max_concurrency))}
    return {}


async def compute_ref_logprobs_forward_async(
    ref_trainer: sdk.FiretitanTrainingClient,
    datums: Sequence[sdk.Datum],
) -> list[np.ndarray | None]:
    """Compute reference logprobs via batched trainer-side `forward(..., 'cross_entropy')`.

    Returns one float32 array of length `n_tokens` per datum, aligned 1-to-1 with
    `datum.loss_fn_inputs['target_tokens']`, `logprobs`, and `response_mask`.
    """
    if not datums:
        return []
    ref_datums: list[sdk.Datum] = []
    lengths: list[int] = []
    for d in datums:
        tgt = d.loss_fn_inputs["target_tokens"]
        n_tokens = int(tgt.shape[0]) if tgt.shape else len(tgt.data)
        lengths.append(n_tokens)
        ref_datums.append(
            sdk.Datum(
                model_input=sdk.ModelInput(chunks=list(d.model_input.chunks)),
                loss_fn_inputs={
                    "target_tokens": tgt,
                    "weights": sdk.TensorData(
                        data=[0.0] * n_tokens,
                        dtype="float32",
                        shape=[n_tokens],
                    ),
                },
            )
        )
    fwd_fut = await ref_trainer.forward_async(ref_datums, "cross_entropy")
    fwd_out = await fwd_fut.result_async()
    out: list[np.ndarray | None] = []
    for idx, n_tokens in enumerate(lengths):
        if idx >= len(fwd_out.loss_fn_outputs):
            out.append(None)
            continue
        lp_td = fwd_out.loss_fn_outputs[idx].get("logprobs")
        if lp_td is None:
            out.append(None)
            continue
        arr = np.asarray(lp_td.to_numpy(), dtype=np.float32).reshape(-1)
        out.append(arr[:n_tokens] if len(arr) >= n_tokens else None)
    return out


async def compute_ref_logprobs_sampler_async(
    ref_sampler: sdk.FiretitanSamplingClient,
    datums: Sequence[sdk.Datum],
    *,
    max_inflight: int = 16,
    http_timeout: float = 300.0,
) -> list[np.ndarray | None]:
    """Compute reference logprobs via an in-session `$0` reference `FiretitanSamplingClient`.

    Uses `DeploymentSampler.sample_with_prompt_tokens(..., echo=True, logprobs=True, max_tokens=1)`
    on the caller's asyncio event loop (no UserWarning, compatible with `FixedConcurrencyController`
    and both base weights and frozen warm-start snapshots).
    """
    n = len(datums)
    if n == 0:
        return []
    ds = getattr(ref_sampler, "deployment_sampler", None)
    sem = asyncio.Semaphore(max(1, int(max_inflight)))
    out: list[np.ndarray | None] = [None] * n

    async def _one(idx: int) -> None:
        d = datums[idx]
        tgt_arr = np.asarray(d.loss_fn_inputs["target_tokens"].to_numpy(), dtype=np.int64).reshape(-1)
        n_tokens = int(len(tgt_arr))
        if n_tokens <= 0:
            return
        full_tokens = d.model_input.to_ints() + [int(tgt_arr[-1])]
        for attempt in range(2):
            try:
                async with sem:
                    if ds is not None and hasattr(ds, "sample_with_prompt_tokens"):
                        comps = await ds.sample_with_prompt_tokens(
                            full_tokens,
                            n=1,
                            max_tokens=1,
                            temperature=1.0,
                            top_p=1.0,
                            top_k=0,
                            logprobs=True,
                            echo=True,
                            http_timeout=http_timeout,
                        )
                        if comps:
                            raw_lps = comps[0].inference_logprobs
                            if raw_lps is not None and len(raw_lps) >= n_tokens:
                                out[idx] = np.asarray(
                                    [float(x) if x is not None else 0.0 for x in raw_lps[:n_tokens]],
                                    dtype=np.float32,
                                )
                                return
                    else:
                        raw_lps = await ref_sampler.compute_logprobs_async(sdk.ModelInput.from_ints(full_tokens))
                        if raw_lps and len(raw_lps) >= n_tokens + 1:
                            out[idx] = np.asarray(
                                [float(x) if x is not None else 0.0 for x in raw_lps[1 : n_tokens + 1]],
                                dtype=np.float32,
                            )
                            return
            except Exception as e:
                if attempt == 1:
                    print(
                        f"  [kl_ref_warn] idx={idx} err={type(e).__name__}: {str(e)[:120]}",
                        flush=True,
                    )
                else:
                    await asyncio.sleep(2.0)

    await asyncio.gather(*[_one(i) for i in range(n)])
    return out


def apply_kl_anchor_to_datums_fw(
    datums: Sequence[sdk.Datum],
    ref_logprobs_list: Sequence[Any],
    *,
    kl_coef: float,
    kl_clip: float = 5.0,
) -> dict[str, float]:
    """In-place variance-reduced per-token KL penalty anchoring policy to a frozen reference.

    Exact numpy/Fireworks equivalent of `train/train_rl.py:apply_kl_anchor_to_datums`:
    adds `kl_coef * mask * clip(avg_kl - diff, -kl_clip, kl_clip)` to `datum.loss_fn_inputs['advantages']`
    where `diff = sampled_lp - ref_lp` on active `response_mask` tokens.
    Accepts either `n_tokens`-length arrays (from `forward()` or `DeploymentSampler(echo=True)`)
    or `(n_tokens + 1)`-length lists with leading `None` (from `compute_logprobs`).
    """
    if kl_coef <= 0.0 or not datums:
        return {}

    diffs_list: list[np.ndarray | None] = []
    masks_list: list[np.ndarray] = []
    tot_diff = 0.0
    tot_mask = 0.0

    for d, ref_lps in zip(datums, ref_logprobs_list):
        samp_lp = np.asarray(d.loss_fn_inputs["logprobs"].to_numpy(), dtype=np.float32).reshape(-1)
        n_tok = len(samp_lp)
        if "response_mask" in d.loss_fn_inputs:
            mask = np.asarray(d.loss_fn_inputs["response_mask"].to_numpy(), dtype=np.float32).reshape(-1)
        else:
            tgt = np.asarray(d.loss_fn_inputs["target_tokens"].to_numpy(), dtype=np.int64).reshape(-1)
            mask = (tgt != 0).astype(np.float32)
        masks_list.append(mask)

        if ref_lps is None:
            diffs_list.append(None)
            continue
        ref_len = len(ref_lps)
        if ref_len == n_tok:
            ref_slice = ref_lps
        elif ref_len >= n_tok + 1 and (ref_lps[0] is None or not isinstance(ref_lps, np.ndarray)):
            # Leading-None format from `compute_logprobs` (length n_tok + 1)
            ref_slice = ref_lps[1 : n_tok + 1] if ref_lps[0] is None else ref_lps[:n_tok]
        elif ref_len > n_tok:
            ref_slice = ref_lps[:n_tok]
        else:
            diffs_list.append(None)
            continue

        ref_arr = np.asarray(
            [float(x) if x is not None else 0.0 for x in ref_slice],
            dtype=np.float32,
        )
        diff = (samp_lp - ref_arr) * mask
        diffs_list.append(diff)
        tot_diff += float(diff.sum())
        tot_mask += float(mask.sum())

    if tot_mask <= 0.0:
        return {}

    avg_kl = tot_diff / tot_mask
    for d, diff, mask in zip(datums, diffs_list, masks_list):
        if diff is None:
            continue
        kl_pen = (float(kl_coef) * mask * np.clip(avg_kl - diff, -float(kl_clip), float(kl_clip))).astype(np.float32)
        old_adv = np.asarray(d.loss_fn_inputs["advantages"].to_numpy(), dtype=np.float32).reshape(-1)
        new_adv = (old_adv + kl_pen).astype(np.float32)
        d.loss_fn_inputs["advantages"] = sdk.TensorData.from_numpy(new_adv)

    return {"kl/policy_ref": round(avg_kl, 5)}


# ---------------------------------------------------------------------------
# Async Sampling Helpers (with optional MoE R3 Router Replay)
# ---------------------------------------------------------------------------


@dataclass
class SampledTrajectory:
    tokens: list[int]
    logprobs: list[float]
    finish_reason: str = "unknown"
    routing_matrices: RoutingReferences | None = None


async def sample_prompt_async(
    sampler: sdk.FiretitanSamplingClient,
    prompt_ids: list[int],
    *,
    num_samples: int,
    max_tokens: int,
    temperature: float,
    stop_ids: Sequence[int],
    max_seq_len: int | None = None,
    use_r3: bool = False,
    http_timeout: float = 600.0,
    retries: int = 1,
    prompt_cache_key: str | None = None,
) -> list[SampledTrajectory]:
    """Sample `num_samples` trajectories with exact token IDs, logprobs, and optional R3."""
    ds = getattr(sampler, "deployment_sampler", None)
    last_err: Exception | None = None

    for attempt in range(retries):
        try:
            if ds is not None and (use_r3 or hasattr(ds, "sample_with_prompt_tokens")):
                kwargs: dict[str, Any] = {
                    "top_p": 1.0,
                    "top_k": 0,
                    "logprobs": True,
                    "echo": False,
                    "http_timeout": http_timeout,
                }
                if use_r3 and getattr(ds, "r3_store_id", None):
                    kwargs["include_routing_matrix"] = True
                comps = await ds.sample_with_prompt_tokens(
                    prompt_ids,
                    n=num_samples,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    max_seq_len=max_seq_len,
                    stop=list(stop_ids),
                    prompt_cache_key=prompt_cache_key,
                    **kwargs,
                )
                out: list[SampledTrajectory] = []
                for c in comps:
                    comp_toks = list(c.full_tokens[c.prompt_len :])
                    # Prefer sampling_logprobs (exact behavior policy), fallback to inference_logprobs
                    raw_lps = c.sampling_logprobs if c.sampling_logprobs is not None else c.inference_logprobs
                    if raw_lps is None:
                        lps = [0.0] * len(comp_toks)
                    else:
                        if c.logprobs_echoed and len(raw_lps) >= c.prompt_len + len(comp_toks):
                            raw_lps = raw_lps[c.prompt_len : c.prompt_len + len(comp_toks)]
                        lps = [float(x) if x is not None else 0.0 for x in raw_lps[: len(comp_toks)]]
                        if len(lps) < len(comp_toks):
                            lps.extend([0.0] * (len(comp_toks) - len(lps)))
                    out.append(
                        SampledTrajectory(
                            tokens=comp_toks,
                            logprobs=lps,
                            finish_reason=str(c.finish_reason or "unknown"),
                            routing_matrices=c.routing_matrices,
                        )
                    )
                return out

            # Fallback to standard FiretitanSamplingClient.sample_async
            sp = sdk.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=1.0,
                top_k=-1,
                stop=list(stop_ids),
            )
            sr = await sampler.sample_async(
                prompt=sdk.ModelInput.from_ints(prompt_ids),
                num_samples=num_samples,
                sampling_params=sp,
            )
            out = []
            for s in sr.sequences:
                toks = [int(t) for t in s.tokens]
                lps = [float(x) for x in s.logprobs] if s.logprobs else [0.0] * len(toks)
                out.append(
                    SampledTrajectory(
                        tokens=toks,
                        logprobs=lps,
                        finish_reason=str(getattr(s, "stop_reason", "unknown")),
                        routing_matrices=None,
                    )
                )
            return out
        except Exception as e:
            last_err = e
            wait = min(20.0, 2.5 * (attempt + 1))
            print(
                f"  [fw_sample_retry] attempt={attempt+1}/{retries} "
                f"err={type(e).__name__}: {str(e)[:160]} (sleep {wait:.1f}s)",
                flush=True,
            )
            await asyncio.sleep(wait)

    print(f"  [fw_sample_fail] returning empty after {retries} tries: {last_err}", flush=True)
    return []


# ---------------------------------------------------------------------------
# Serverless Session Lifecycle Manager
# ---------------------------------------------------------------------------


def _http_json(method: str, url: str, api_key: str) -> Any:
    req = urllib.request.Request(
        url,
        method=method,
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8", "ignore")
        return json.loads(body) if body.strip() else {}


def get_account_id(api_key: str) -> str:
    data = _http_json("GET", f"{CONTROL_PLANE_URL}/accounts", api_key)
    accts = data.get("accounts") or []
    if not accts:
        raise RuntimeError(f"No Fireworks accounts returned for API key: {data}")
    return str(accts[0]["name"]).split("/")[-1]


def list_training_sessions(api_key: str, account_id: str | None = None) -> list[dict[str, Any]]:
    acct = account_id or get_account_id(api_key)
    data = _http_json("GET", f"{CONTROL_PLANE_URL}/accounts/{acct}/trainingSessions", api_key)
    return list(data.get("trainingSessions") or [])


def delete_training_session_by_name(api_key: str, session_name: str) -> None:
    try:
        _http_json("DELETE", f"{CONTROL_PLANE_URL}/{session_name.lstrip('/')}", api_key)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise


class FireworksServerlessSession:
    """Manages a Fireworks Serverless Training session + LoRA trainer + sampler.

    Guarantees cleanup of the training session on exit (and SIGTERM/SIGINT) unless
    `keep_session=True`, so free-tier 1-active-run slots are never orphaned.
    """

    def __init__(
        self,
        *,
        base_model: str = GLM53_FLASH_MODEL,
        tokenizer: Any,
        rank: int = 32,
        alpha: int = 64,
        training_tier: str = "free",
        init_state: str = "",
        with_optimizer: bool = False,
        keep_session: bool = False,
        max_concurrency: int | None = None,
        backend_managed_concurrency: bool = False,
        api_key: str | None = None,
    ) -> None:
        self.api_key = api_key or ensure_fireworks_key()
        self.base_model = base_model
        self.tokenizer = tokenizer
        self.rank = int(rank)
        self.alpha = int(alpha)
        self.training_tier = training_tier
        self.init_state = init_state.strip()
        self.with_optimizer = bool(with_optimizer)
        self.keep_session = bool(keep_session)
        self.max_concurrency = int(max_concurrency) if max_concurrency is not None and int(max_concurrency) > 0 else None
        self.backend_managed_concurrency = bool(backend_managed_concurrency)

        self.service: sdk.FiretitanServiceClient | None = None
        self.training_client: sdk.FiretitanTrainingClient | None = None
        self.sampler: sdk.FiretitanSamplingClient | None = None
        self._ref_sampler: sdk.FiretitanSamplingClient | None = None
        self.session_id: str = ""
        self.session_name: str = ""
        self.run_id: str = ""
        self.latest_snapshot_path: str = ""
        self._closed = False
        self._prev_sigterm = None
        self._prev_sigint = None

    def start(self) -> FireworksServerlessSession:
        t0 = time.perf_counter()
        if self.training_tier:
            os.environ["FIREWORKS_TRAINING_TIER"] = self.training_tier
        self.service = sdk.FiretitanServiceClient(
            api_key=self.api_key,
            base_url=SERVERLESS_BASE_URL,
        )
        tier_kw: dict[str, Any] = {}
        if self.training_tier:
            tier_kw["training_tier"] = self.training_tier

        if self.init_state:
            # Cross-run serverless checkpoint paths look like `<account>/<run-id>/<ckpt>`
            if "/" in self.init_state:
                if self.with_optimizer:
                    self.training_client = self.service.create_training_client_from_state_with_optimizer(
                        self.init_state
                    )
                else:
                    self.training_client = self.service.create_training_client_from_state(
                        self.init_state
                    )
            else:
                self.training_client = self.service.create_lora_training_client(
                    base_model=self.base_model,
                    rank=self.rank,
                    alpha=self.alpha,
                    **tier_kw,
                )
                if self.with_optimizer:
                    self.training_client.load_state_with_optimizer(self.init_state).result()
                else:
                    self.training_client.load_state(self.init_state).result()
            print(
                f"[fw_session] Loaded state '{self.init_state}' "
                f"(with_opt={self.with_optimizer}) in {time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        else:
            self.training_client = self.service.create_lora_training_client(
                base_model=self.base_model,
                rank=self.rank,
                alpha=self.alpha,
                **tier_kw,
            )

        self.session_id = str(getattr(self.service, "training_session_id", "") or "")
        self.session_name = str(getattr(self.service, "training_session_name", "") or "")
        self.run_id = str(getattr(self.training_client, "run_id", "") or "")
        print(
            f"[fw_session] Started in {time.perf_counter()-t0:.1f}s: "
            f"model={self.base_model} tier={self.training_tier} rank={self.rank} alpha={self.alpha} "
            f"session={self.session_name or self.session_id} run={self.run_id}",
            flush=True,
        )

        atexit.register(self.close)
        try:
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            self._prev_sigint = signal.getsignal(signal.SIGINT)

            def _handle_sig(signum, _frame):
                print(f"\n[fw_session] Caught signal {signum}, cleaning up session...", flush=True)
                self.close()
                raise SystemExit(128 + signum)

            signal.signal(signal.SIGTERM, _handle_sig)
            signal.signal(signal.SIGINT, _handle_sig)
        except Exception:
            pass
        return self

    def create_sampler_for_path(
        self,
        model_path: str,
        *,
        max_concurrency: int | None = None,
    ) -> sdk.FiretitanSamplingClient:
        assert self.service is not None
        conc = self.max_concurrency if max_concurrency is None else max_concurrency
        conc_kw = build_concurrency_kwargs(
            conc,
            backend_managed_concurrency=self.backend_managed_concurrency,
        )
        return self.service.create_sampling_client(
            model_path=model_path,
            tokenizer=self.tokenizer,
            **conc_kw,
        )

    def create_base_sampler(
        self,
        *,
        max_concurrency: int | None = None,
    ) -> sdk.FiretitanSamplingClient:
        assert self.service is not None
        conc = self.max_concurrency if max_concurrency is None else max_concurrency
        conc_kw = build_concurrency_kwargs(
            conc,
            backend_managed_concurrency=self.backend_managed_concurrency,
        )
        return self.service.create_sampling_client(
            base_model=self.base_model,
            tokenizer=self.tokenizer,
            **conc_kw,
        )

    def create_reference_client(
        self,
        *,
        mode: str = "init_snapshot",
        ref_snapshot_path: str = "",
        max_concurrency: int | None = None,
    ) -> tuple[Any, str]:
        """Create an in-session reference client for KL anchoring.

        On `training_tier == "free"`, Fireworks only exempts "Sampling from your run's
        checkpoints" (`.../trainingSessions/<ts>/checkpoints/<ckpt>`). Base-only session
        sampling (`create_base_sampler` -> `.../trainingSessions/<ts>` without `/checkpoints/`)
        can bill per token, so free-tier sessions strictly refuse `base_sampler`/`base_forward`
        and anchor to the run's own initial checkpoint (`w-s0000`, mathematically identical to
        base weights since LoRA B=0 at init).
        """
        assert self.service is not None
        snap = ref_snapshot_path.strip()
        if snap:
            ref = self.create_sampler_for_path(snap, max_concurrency=max_concurrency)
            self._ref_sampler = ref
            return ref, "sampler"

        if self.training_tier == "free":
            if mode in ("base_sampler", "base_forward"):
                raise ValueError(
                    f"Refusing kl_ref_mode='{mode}' on training_tier='free' because non-checkpoint "
                    "sampling is not covered by the free tier. Use mode='init_snapshot' (anchors to "
                    "your free run's own Step-0 checkpoint w-s0000)."
                )
            if not self.latest_snapshot_path:
                raise RuntimeError(
                    "Free-tier KL anchor requires an initial run checkpoint (call publish_sampler first)."
                )
            ref = self.create_sampler_for_path(self.latest_snapshot_path, max_concurrency=max_concurrency)
            self._ref_sampler = ref
            return ref, "sampler"

        if mode in ("auto", "base_forward") and not self.init_state:
            try:
                ref_tc = self.service.create_reference_client(base_model=self.base_model)
                return ref_tc, "forward"
            except Exception as e:
                if mode == "base_forward":
                    raise
                print(
                    f"[fw_session] create_reference_client failed ({type(e).__name__}: {str(e)[:120]}); "
                    f"falling back to in-session base sampler for KL anchor.",
                    flush=True,
                )

        if mode == "base_sampler" or (mode == "auto" and not self.init_state):
            ref = self.create_base_sampler(max_concurrency=max_concurrency)
            self._ref_sampler = ref
            return ref, "sampler"

        if self.latest_snapshot_path:
            ref = self.create_sampler_for_path(self.latest_snapshot_path, max_concurrency=max_concurrency)
            self._ref_sampler = ref
            return ref, "sampler"

        ref = self.create_base_sampler(max_concurrency=max_concurrency)
        self._ref_sampler = ref
        return ref, "sampler"

    def publish_sampler(
        self,
        name: str,
        retries: int = 3,
        *,
        max_concurrency: int | None = None,
    ) -> tuple[sdk.FiretitanSamplingClient, str]:
        assert self.service is not None and self.training_client is not None
        short_name = sanitize_ckpt_name(name)
        t0 = time.perf_counter()
        last_err: Exception | None = None
        saved = None
        for attempt in range(retries):
            try:
                saved = self.training_client.save_weights_for_sampler(short_name).result()
                break
            except Exception as e:
                last_err = e
                if attempt + 1 >= retries:
                    raise
                wait = min(30.0, 5.0 * (attempt + 1))
                print(
                    f"[fw_session] save_weights_for_sampler '{short_name}' retry {attempt+1}/{retries}: "
                    f"{type(e).__name__}: {str(e)[:120]} (sleep {wait:.0f}s)",
                    flush=True,
                )
                time.sleep(wait)
        assert saved is not None, last_err
        snap_path = str(saved.path)
        new_sampler = self.create_sampler_for_path(snap_path, max_concurrency=max_concurrency)
        old_sampler = self.sampler
        self.sampler = new_sampler
        self.latest_snapshot_path = snap_path
        if old_sampler is not None:
            try:
                old_sampler.close()
            except Exception:
                pass
        conc_desc = (
            "backend_managed"
            if self.backend_managed_concurrency
            else f"fixed={self.max_concurrency if max_concurrency is None else max_concurrency}"
            if (self.max_concurrency if max_concurrency is None else max_concurrency)
            else "adaptive"
        )
        print(
            f"[fw_session] Published sampler '{short_name}' -> {snap_path} "
            f"(conc={conc_desc}, {time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        return new_sampler, snap_path

    def save_training_state(self, name: str, timeout: float = 300.0, retries: int = 3) -> str:
        assert self.training_client is not None
        short_name = sanitize_ckpt_name(name)
        t0 = time.perf_counter()
        res = None
        for attempt in range(retries):
            try:
                res = self.training_client.save_state(short_name, timeout=timeout).result()
                break
            except Exception as e:
                if attempt + 1 >= retries:
                    raise
                wait = min(30.0, 5.0 * (attempt + 1))
                print(
                    f"[fw_session] save_state '{short_name}' retry {attempt+1}/{retries}: "
                    f"{type(e).__name__}: {str(e)[:120]} (sleep {wait:.0f}s)",
                    flush=True,
                )
                time.sleep(wait)
        path = str(getattr(res, "path", "") or f"{short_name}")
        print(
            f"[fw_session] Saved training state '{short_name}' -> {path} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        return path

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ref_sampler is not None:
            try:
                self._ref_sampler.close()
            except Exception:
                pass
            self._ref_sampler = None
        if self.sampler is not None:
            try:
                self.sampler.close()
            except Exception:
                pass
            self.sampler = None
        if self.service is not None:
            if not self.keep_session:
                deleted = False
                try:
                    self.service.delete_training_session()
                    deleted = True
                    print(f"[fw_session] Deleted training session {self.session_name or self.session_id}", flush=True)
                except Exception as e:
                    print(f"[fw_session] SDK delete_training_session failed ({e}), trying REST...", flush=True)
                if not deleted and self.session_name:
                    try:
                        delete_training_session_by_name(self.api_key, self.session_name)
                        print(f"[fw_session] Deleted training session via REST: {self.session_name}", flush=True)
                    except Exception as e2:
                        print(f"[fw_session] REST delete failed: {e2}", flush=True)
            try:
                self.service.close()
            except Exception:
                pass
            self.service = None

    def __enter__(self) -> FireworksServerlessSession:
        return self.start()

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

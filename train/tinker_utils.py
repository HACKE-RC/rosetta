"""Resilient Tinker sampling & client helpers with timeouts, retry/backoff, and polite free-tier concurrency."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer

PAID_MINI_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:262144"
PAID_SMALL_MODEL_ID = "thinkingmachines/Inkling-2-Small:peft:262144"
DEFAULT_PAID_MODEL_ID = PAID_MINI_MODEL_ID
FREE_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
BASE_HF_ID = "thinkingmachines/Inkling-2-Mini"
V8_SOTA_SAMPLER = "tinker://d4af99c8-4b02-5a72-b0cb-4183b58439b6:train:0/sampler_weights/rl_v8_he_sota_s60_best_s0045"
V10_SMALL_SOTA_SAMPLER = "tinker://645d0a1a-3c5d-59e2-a965-8b7db5036a4b:train:0/sampler_weights/rosetta_v10_small_fw_sota"
# Native Inkling-2 assistant direct-text prefix (<|message_model|><|content_text|>), skips thinking loop!
INKLING2_DIRECT_TEXT_PREFIX = [200001, 200004]
INKLING2_CONTENT_TEXT_TOKEN = 200004
INKLING2_CONTENT_THINKING_TOKEN = 200008
INKLING2_END_TOKENS = (200006, 200010)

def build_inkling_prompt(
    renderer: TmlV0Renderer,
    messages: list[dict[str, str]],
    *,
    effort: float = 0.0,
    direct_mode: bool = True,
) -> types.ModelInput:
    """Build generation prompt; when direct_mode=True, appends <|message_model|><|content_text|> to prevent thinking loops."""
    prompt = renderer.build_generation_prompt(messages, effort=effort)
    if direct_mode:
        prompt = prompt.append(types.EncodedTextChunk(tokens=INKLING2_DIRECT_TEXT_PREFIX))
    return prompt


def decode_inkling_response(
    renderer: TmlV0Renderer,
    tokenizer: Any,
    tokens: list[int],
    *,
    direct_mode: bool = True,
) -> str:
    """Decode sampled tokens cleanly for either direct_mode or thinking_mode."""
    if direct_mode:
        return tokenizer.decode(tokens, skip_special_tokens=True)
    parsed, _ = renderer.parse_response(tokens)
    return renderers.get_text_content(parsed)


def decode_inkling_with_meta(
    renderer: TmlV0Renderer,
    tokenizer: Any,
    tokens: list[int],
    *,
    direct_mode: bool = True,
) -> tuple[str, bool, int, int]:
    """Decode sampled Inkling-2 tokens with explicit completion metadata.

    Returns:
        (text, finished_thinking_cleanly, think_tokens, answer_tokens)

    In `direct_mode=True`:
        `finished_thinking_cleanly` is always `True`, `think_tokens=0`,
        `answer_tokens` excludes trailing stop/end markers (`200006`, `200010`).
    In `direct_mode=False` (thinking mode):
        `finished_thinking_cleanly` is `True` iff `<|content_text|>` (`200004`) appears in `tokens`
        AND non-empty answer text is produced after it.
    """
    tok_list = list(tokens or [])
    n_total = len(tok_list)
    if direct_mode:
        text = tokenizer.decode(tok_list, skip_special_tokens=True)
        ans_toks = n_total
        while ans_toks > 0 and tok_list[ans_toks - 1] in INKLING2_END_TOKENS:
            ans_toks -= 1
        return text, True, 0, ans_toks

    if INKLING2_CONTENT_TEXT_TOKEN not in tok_list:
        # Thinking never transitioned to <|content_text|>: unfinished thinking trajectory!
        think_toks = n_total
        while think_toks > 0 and tok_list[think_toks - 1] in INKLING2_END_TOKENS:
            think_toks -= 1
        return "", False, think_toks, 0

    split_idx = tok_list.index(INKLING2_CONTENT_TEXT_TOKEN)
    think_toks = split_idx
    ans_slice = tok_list[split_idx + 1 :]
    while ans_slice and ans_slice[-1] in INKLING2_END_TOKENS:
        ans_slice.pop()
    ans_toks = len(ans_slice)
    try:
        parsed, _ = renderer.parse_response(tok_list)
        text = renderers.get_text_content(parsed)
    except Exception:
        text = tokenizer.decode(ans_slice, skip_special_tokens=True)
    if not text and ans_slice:
        text = tokenizer.decode(ans_slice, skip_special_tokens=True)
    finished_cleanly = bool(text.strip())
    return text, finished_cleanly, think_toks, ans_toks


def ensure_tinker_key() -> None:
    if os.environ.get("TINKER_API_KEY"):
        return
    candidates = (
        Path(__file__).resolve().parents[1] / ".tinker.key",
        Path("/home/rc/key.txt"),
    )
    for kp in candidates:
        if kp.exists():
            val = kp.read_text(encoding="utf-8").strip()
            if val:
                os.environ["TINKER_API_KEY"] = val
                return
    cred_path = Path.home() / ".tinker" / "credentials.json"
    if cred_path.exists():
        try:
            data = json.loads(cred_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key_name in ("api_key", "TINKER_API_KEY", "tinker_api_key", "key"):
                    val = str(data.get(key_name) or "").strip()
                    if val:
                        os.environ["TINKER_API_KEY"] = val
                        return
        except Exception:
            pass


def resolve_client(client_or_future: Any) -> Any:
    return client_or_future.result() if hasattr(client_or_future, "result") else client_or_future


def get_sampling_client(sc: tinker.ServiceClient, *, base_model: str = FREE_MODEL_ID, model_path: str = "") -> Any:
    if model_path:
        return resolve_client(sc.create_sampling_client(model_path=model_path))
    return resolve_client(sc.create_sampling_client(base_model=base_model))


def create_paid_training_client(
    service_client: Any,
    *,
    model_id: str = DEFAULT_PAID_MODEL_ID,
    init_checkpoint: str = "",
    lora_rank: int = 32,
) -> Any:
    """Create a Tinker training client on a paid 262k model (optionally promoting an existing state checkpoint)."""
    if init_checkpoint and init_checkpoint.strip():
        return resolve_client(
            service_client.create_training_client_from_state(init_checkpoint.strip(), base_model=model_id)
        )
    return resolve_client(
        service_client.create_lora_training_client(base_model=model_id, rank=lora_rank)
    )


def sample_batch_resilient(
    sampling_client: Any,
    prompts: list[types.ModelInput],
    *,
    num_samples: int,
    sampling_params: types.SamplingParams,
    max_inflight: int = 8,
    timeout_s: float = 90.0,
    max_retries: int = 3,
) -> list[types.SampleResponse | None]:
    """Sample a list of prompts with true sliding-window concurrency, per-request timeout, and automatic retry."""
    client = resolve_client(sampling_client)
    n = len(prompts)
    if n == 0:
        return []
    results: list[types.SampleResponse | None] = [None] * n

    def _run_one(idx: int) -> None:
        for attempt in range(max_retries):
            try:
                fut = client.sample(
                    prompt=prompts[idx], num_samples=num_samples, sampling_params=sampling_params
                )
                results[idx] = fut.result(timeout=timeout_s)
                return
            except Exception as e:
                wait = min(15.0, 2.0 * (attempt + 1))
                print(
                    f"  [tinker_retry] idx={idx} attempt={attempt+1}/{max_retries} err={type(e).__name__}: {str(e)[:120]} (sleep {wait}s)",
                    flush=True,
                )
                time.sleep(wait)
        results[idx] = None

    workers = max(1, min(int(max_inflight), n))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_run_one, range(n)))
    return results

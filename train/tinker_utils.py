"""Resilient Tinker sampling & client helpers with timeouts, retry/backoff, and polite free-tier concurrency."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer

FREE_MODEL_ID = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
BASE_HF_ID = "thinkingmachines/Inkling-2-Mini"
# Native Inkling-2 assistant direct-text prefix (<|message_model|><|content_text|>), skips thinking loop!
INKLING2_DIRECT_TEXT_PREFIX = [200001, 200004]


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


def ensure_tinker_key() -> None:
    if not os.environ.get("TINKER_API_KEY"):
        candidates = (
            Path(__file__).resolve().parents[1] / ".tinker.key",
            Path("/home/rc/key.txt"),
        )
        for kp in candidates:
            if kp.exists():
                val = kp.read_text().strip()
                if val:
                    os.environ["TINKER_API_KEY"] = val
                    return


def resolve_client(client_or_future: Any) -> Any:
    return client_or_future.result() if hasattr(client_or_future, "result") else client_or_future


def get_sampling_client(sc: tinker.ServiceClient, *, base_model: str = FREE_MODEL_ID, model_path: str = "") -> Any:
    if model_path:
        return resolve_client(sc.create_sampling_client(model_path=model_path))
    return resolve_client(sc.create_sampling_client(base_model=base_model))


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

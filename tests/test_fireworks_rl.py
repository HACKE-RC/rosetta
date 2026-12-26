"""Offline unit tests for Fireworks Serverless RLVR / GSPO utilities and trainer.

Zero live Fireworks API calls or network traffic. Covers:
1. `build_prompt_ids` for GLM 5.3 Flash (`low`/`high`/`max`/direct mode) via fake + cached HF tokenizer.
2. `decode_completion_tokens` strict `</think>` isolation (never leaks scratchpad C code).
3. `build_gspo_datum` exact shapes, dtypes, prompt masking, budget-forcing cue masking, and R3 wiring.
4. `align_r3_routing` and `align_bf_r3_routing` exact length & span continuity across single-pass and BF.
5. `sanitize_ckpt_name` <= 17 char guarantee and trainer checkpoint naming hygiene.
6. `train_rl_fireworks` helpers (adaptive weights, concise bonus, seq-norm adv, cosine LR,
   prompt/effort mixing determinism, GSPO/PPO loss configs, v5 hard oracle config, mocked async BF+R3 wave, CLI --help).
"""

from __future__ import annotations

import asyncio
import json
import math
import multiprocessing
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fireworks.training import sdk
from fireworks.training.sdk.routing import RoutingReferences

from train.fireworks_utils import (
    BF_CLOSE_CUE_TEXT,
    FireworksServerlessSession,
    GLM53_EOS_ID,
    GLM53_OBSERVATION_ID,
    GLM53_THINK_CLOSE_ID,
    GLM53_THINK_OPEN_ID,
    GLM53_USER_ID,
    SampledTrajectory,
    align_bf_r3_routing,
    align_r3_routing,
    apply_kl_anchor_to_datums_fw,
    build_concurrency_kwargs,
    build_gspo_datum,
    build_prompt_ids,
    decode_completion_tokens,
    make_bf_close_tokens,
    resolve_model_spec,
    sanitize_ckpt_name,
    strip_trailing_stop_tokens,
)
from train.train_rl_fireworks import (
    PromptMixConfig,
    _count_think_tokens,
    _extract_completion_r3,
    build_arg_parser,
    build_loss_fn_config,
    build_mixed_cleanup_messages,
    build_reward_configs,
    compute_concise_bonuses,
    compute_cosine_lr,
    compute_initial_task_weight,
    is_hard_task,
    parse_effort_choices,
    parse_final_eval_split_spec,
    resolve_grad_acc_norm,
    sample_wave_and_verify_async,
    sample_weighted_indices,
    scale_seq_normalized_advantages,
    select_group_effort,
    split_groups_into_substeps,
    update_adaptive_task_weight,
    write_run_info,
)
from verifier.reward import RewardBreakdown, TaskSpec
from verifier.signatures import extract_c_code, parse_c_signature

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Lightweight Deterministic Fake Tokenizer & Fixtures
# ---------------------------------------------------------------------------


class FakeGLMTokenizer:
    """Deterministic offline tokenizer mirroring GLM-5.3-Flash special token IDs."""

    SPECIALS: dict[str, int] = {
        "<|endoftext|>": GLM53_EOS_ID,
        "<|user|>": GLM53_USER_ID,
        "<|observation|>": GLM53_OBSERVATION_ID,
        "<think>": GLM53_THINK_OPEN_ID,
        "</think>": GLM53_THINK_CLOSE_ID,
    }

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = dict(self.SPECIALS)
        self._id2tok: dict[int, str] = {v: k for k, v in self.SPECIALS.items()}
        self._next_id = 100

    def _intern(self, piece: str) -> int:
        if piece not in self._tok2id:
            tid = self._next_id
            self._next_id += 1
            self._tok2id[piece] = tid
            self._id2tok[tid] = piece
        return self._tok2id[piece]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "low",
    ) -> str:
        assert tokenize is False
        parts = [f"[gMASK]<sop><|system|>Reasoning Effort: {reasoning_effort.capitalize()}"]
        for m in messages:
            parts.append(f"<|{m['role']}|>{m['content']}")
        if add_generation_prompt:
            parts.append("<|assistant|><think>")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        i = 0
        specials = sorted(self.SPECIALS.keys(), key=len, reverse=True)
        buf: list[str] = []

        def _flush() -> None:
            if not buf:
                return
            chunk = "".join(buf)
            buf.clear()
            for word in chunk.split(" "):
                if word:
                    ids.append(self._intern(word))
                    ids.append(self._intern(" "))
            if ids and self._id2tok[ids[-1]] == " " and not chunk.endswith(" "):
                ids.pop()

        while i < len(text):
            matched = False
            for sp in specials:
                if text.startswith(sp, i):
                    _flush()
                    ids.append(self.SPECIALS[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                buf.append(text[i])
                i += 1
        _flush()
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        special_ids = set(self.SPECIALS.values())
        out: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in special_ids:
                continue
            out.append(self._id2tok.get(int(tid), f"<tok:{tid}>"))
        return "".join(out)


def _make_r3_refs(
    n_rows: int,
    *,
    file_path: str = "r3/step0_traj0.parquet",
    store_id: str = "store-test-1",
    row_offset: int = 0,
) -> RoutingReferences:
    return RoutingReferences(
        length=n_rows,
        files=(
            {
                "format": "parquet_v1",
                "path": file_path,
                "store_id": store_id,
                "row_count": row_offset + n_rows + 8,
            },
        ),
        spans=(
            {
                "input_token_start": 0,
                "count": n_rows,
                "file_index": 0,
                "file_row_start": row_offset,
            },
        ),
    )


def _assert_r3_span_continuity(r3: RoutingReferences, expected_len: int) -> None:
    assert len(r3) == expected_len
    pos = 0
    for span in r3.spans:
        assert span["input_token_start"] == pos
        assert span["count"] > 0
        pos += span["count"]
    assert pos == expected_len
    # Must survive strict SDK schema round-trip validation
    roundtripped = RoutingReferences.from_dict(r3.to_dict())
    assert len(roundtripped) == expected_len


def _make_sample_row_and_task() -> tuple[dict[str, Any], TaskSpec]:
    ref_code = (
        "int add_pos(const int *arr, int n) {\n"
        "    int s = 0;\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        if (arr[i] > 0) s += arr[i];\n"
        "    }\n"
        "    return s;\n"
        "}\n"
    )
    ghidra_pseudo = (
        "undefined4 add_pos(long param_1, int param_2)\n"
        "{\n"
        "  int local_10 = 0;\n"
        "  for (int i = 0; i < param_2; i = i + 1) {\n"
        "    if (0 < *(int *)(param_1 + (long)i * 4)) {\n"
        "      local_10 = local_10 + *(int *)(param_1 + (long)i * 4);\n"
        "    }\n"
        "  }\n"
        "  return local_10;\n"
        "}\n"
    )
    sig = parse_c_signature(ref_code, target_name="add_pos")
    assert sig is not None and sig.supported
    row = {
        "task_id": "fw_test_add_pos_O2",
        "func_name": "add_pos",
        "sig_proto": "int add_pos(const int *arr, int n)",
        "ref_code": ref_code,
        "ghidra_pseudo": ghidra_pseudo,
        "extra_deps": "",
        "rodata": {"DAT_00102000": "0"},
        "param_regs": ["param_1 (long) @ RDI:8", "param_2 (int) @ ESI:4"],
        "stack_layout": ["local_10 (4B) @ -0x10"],
        "asm": "00101100: xor eax, eax\n00101102: ret",
        "arch": "x86_64",
        "opt": "O2",
    }
    task = TaskSpec(
        task_id=row["task_id"],
        func_name="add_pos",
        signature=sig,
        ref_code=ref_code,
        ghidra_code=ghidra_pseudo,
        extra_deps="",
        opt_level="O2",
        rodata=dict(row["rodata"]),
    )
    return row, task


# ---------------------------------------------------------------------------
# 1. No-Tinker Isolation & `build_prompt_ids` for GLM 5.3 Flash
# ---------------------------------------------------------------------------


def test_train_rl_fireworks_does_not_import_tinker():
    # Inspect module source AST / imports rather than sys.modules (in case other tests imported tinker)
    src = (REPO_ROOT / "train" / "train_rl_fireworks.py").read_text(encoding="utf-8")
    assert "import tinker" not in src
    assert "from tinker" not in src
    assert "train.tinker_utils" not in src
    assert "train.train_rl" not in src


def test_build_prompt_ids_glm53_efforts_and_direct_mode_fake_tokenizer():
    spec = resolve_model_spec("glm-5p3-flash")
    tok = FakeGLMTokenizer()
    msgs = [
        {"role": "system", "content": "You clean C code."},
        {"role": "user", "content": "Clean add_pos."},
    ]

    ids_low = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="low", direct_mode=False)
    ids_high = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="high", direct_mode=False)
    ids_max = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="max", direct_mode=False)
    ids_invalid = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="bogus", direct_mode=False)
    ids_direct = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="low", direct_mode=True)

    # All thinking prompts end with <think>
    assert ids_low[-1] == GLM53_THINK_OPEN_ID
    assert ids_high[-1] == GLM53_THINK_OPEN_ID
    assert ids_max[-1] == GLM53_THINK_OPEN_ID
    # Different reasoning efforts produce distinct prompt token sequences
    assert ids_low != ids_high
    assert ids_high != ids_max
    assert ids_low != ids_max
    # Invalid effort safely falls back to default_effort ("low")
    assert ids_invalid == ids_low
    # Direct mode replaces trailing <think> with </think>
    assert ids_direct[-1] == GLM53_THINK_CLOSE_ID
    assert ids_direct[:-1] == ids_low[:-1]


def test_build_prompt_ids_glm53_real_cached_tokenizer():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("zai-org/GLM-5.3-Flash", local_files_only=True)
    except Exception:
        pytest.skip("zai-org/GLM-5.3-Flash tokenizer not cached locally")

    spec = resolve_model_spec("glm-5p3-flash")
    msgs = [
        {"role": "system", "content": "Return clean C."},
        {"role": "user", "content": "int f(int x) { return x + 1; }"},
    ]
    ids_low = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="low", direct_mode=False)
    ids_high = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="high", direct_mode=False)
    ids_max = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="max", direct_mode=False)
    ids_direct = build_prompt_ids(tok, msgs, model_spec=spec, reasoning_effort="low", direct_mode=True)

    assert ids_low[-1] == GLM53_THINK_OPEN_ID
    assert ids_high[-1] == GLM53_THINK_OPEN_ID
    assert ids_max[-1] == GLM53_THINK_OPEN_ID
    assert ids_direct[-1] == GLM53_THINK_CLOSE_ID
    assert len({tuple(ids_low), tuple(ids_high), tuple(ids_max)}) == 3
    assert "Reasoning Effort: Low" in tok.decode(ids_low, skip_special_tokens=False)
    assert "Reasoning Effort: High" in tok.decode(ids_high, skip_special_tokens=False)
    assert "Reasoning Effort: Max" in tok.decode(ids_max, skip_special_tokens=False)


# ---------------------------------------------------------------------------
# 2. `decode_completion_tokens` Strict `</think>` Isolation
# ---------------------------------------------------------------------------


def test_decode_completion_tokens_hides_scratchpad_c_and_handles_unclosed_think():
    spec = resolve_model_spec("glm-5p3-flash")
    tok = FakeGLMTokenizer()

    scratchpad_c = "Let me draft a buggy attempt:\n```c\nint add_pos(int *a, int n) { return 999; }\n```\nWait, fix it."
    final_c = "```c\nint add_pos(const int *arr, int n) { return n; }\n```"

    # Case A: Normal closed </think> -> ONLY post-</think> content is returned; scratchpad C is invisible!
    toks_closed = (
        tok.encode(scratchpad_c)
        + [GLM53_THINK_CLOSE_ID]
        + tok.encode(final_c)
        + [GLM53_EOS_ID, GLM53_USER_ID]
    )
    visible, closed = decode_completion_tokens(tok, toks_closed, model_spec=spec, direct_mode=False)
    assert closed is True
    assert "999" not in visible
    assert "return n;" in visible
    assert "<|endoftext|>" not in visible
    assert "<|user|>" not in visible
    extracted = extract_c_code(visible, target_name="add_pos")
    assert "return n;" in extracted and "999" not in extracted

    # Case B: Unclosed <think> (even containing valid fenced C code!) -> MUST return ("", False)!
    toks_unclosed = tok.encode(scratchpad_c) + [GLM53_EOS_ID]
    visible_u, closed_u = decode_completion_tokens(tok, toks_unclosed, model_spec=spec, direct_mode=False)
    assert visible_u == ""
    assert closed_u is False

    # Case C: Multiple </think> tokens -> takes content strictly after the LAST </think>
    toks_multi = (
        tok.encode("thought1")
        + [GLM53_THINK_CLOSE_ID]
        + tok.encode("stale_draft_888")
        + [GLM53_THINK_CLOSE_ID]
        + tok.encode("final_answer_777")
        + [GLM53_OBSERVATION_ID]
    )
    visible_m, closed_m = decode_completion_tokens(tok, toks_multi, model_spec=spec, direct_mode=False)
    assert closed_m is True
    assert "final_answer_777" in visible_m
    assert "stale_draft_888" not in visible_m

    # Case D: Direct mode -> strips stop tokens and always reports closed=True
    toks_direct = tok.encode(final_c) + [GLM53_EOS_ID]
    visible_d, closed_d = decode_completion_tokens(tok, toks_direct, model_spec=spec, direct_mode=True)
    assert closed_d is True
    assert "return n;" in visible_d


def test_strip_trailing_stop_tokens_and_bf_cue():
    spec = resolve_model_spec("glm-5p3-flash")
    tok = FakeGLMTokenizer()
    cleaned = strip_trailing_stop_tokens([10, 11, GLM53_EOS_ID, GLM53_USER_ID], spec.stop_ids)
    assert cleaned == [10, 11]
    cue = make_bf_close_tokens(tok, spec, BF_CLOSE_CUE_TEXT)
    assert cue[-1] == GLM53_THINK_CLOSE_ID
    assert len(cue) > 1


# ---------------------------------------------------------------------------
# 3. `build_gspo_datum` Exact Shapes, Dtypes, Prompt & Cue Masking
# ---------------------------------------------------------------------------


def test_build_gspo_datum_shapes_dtypes_and_bf_cue_masking():
    prompt_ids = [101, 102, 103, 104, 105]  # P = 5 => ob_len = 4
    # t1_clean (3 toks) + cue (2 toks, mask=0) + t2 (2 toks, mask=1) => C = 7
    full_tokens = [201, 202, 203, 900, GLM53_THINK_CLOSE_ID, 301, 302]
    # Intentionally pass non-zero logprobs at cue positions to verify build_gspo_datum zeroes them out!
    full_logprobs = [-0.1, -0.2, -0.3, -9.9, -8.8, -0.4, -0.5]
    token_mask = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    adv = 0.35

    ob_len = len(prompt_ids) - 1
    n_tokens = ob_len + len(full_tokens)  # 4 + 7 = 11

    r3 = align_bf_r3_routing(
        _make_r3_refs(3, file_path="r3/p1.parquet"),
        len_t1=3,
        len_cue=2,
        r3_t2=_make_r3_refs(2, file_path="r3/p2.parquet"),
        len_t2=2,
        prompt_len=len(prompt_ids),
    )
    assert r3 is not None and len(r3) == n_tokens

    datum = build_gspo_datum(
        prompt_ids,
        full_tokens,
        full_logprobs,
        token_mask,
        adv,
        routing_refs=r3,
    )

    # Check model_input exact tokens and attached R3 routing
    mi_tokens = datum.model_input.chunks[0].tokens
    assert mi_tokens == prompt_ids + full_tokens[:-1]
    assert len(mi_tokens) == n_tokens
    assert datum.model_input.routing_references is not None

    # Check exact loss_fn_inputs keys, shapes, and dtypes
    lfi = datum.loss_fn_inputs
    assert set(lfi.keys()) == {"target_tokens", "logprobs", "advantages", "response_mask"}
    assert lfi["target_tokens"].dtype == "int64"
    assert lfi["response_mask"].dtype == "int64"
    assert lfi["logprobs"].dtype == "float32"
    assert lfi["advantages"].dtype == "float32"
    for k in ("target_tokens", "response_mask", "logprobs", "advantages"):
        assert lfi[k].shape == [n_tokens]
        assert len(lfi[k].data) == n_tokens

    # Prompt masking (positions 0..ob_len-1)
    assert lfi["target_tokens"].data[:ob_len] == [0] * ob_len
    assert lfi["target_tokens"].data[ob_len:] == full_tokens
    assert lfi["response_mask"].data[:ob_len] == [0] * ob_len
    assert lfi["logprobs"].data[:ob_len] == [0.0] * ob_len
    assert lfi["advantages"].data[:ob_len] == [0.0] * ob_len

    # Completion & budget-forcing cue masking (mask=0 => response_mask=0, adv=0, logprobs=0)
    assert lfi["response_mask"].data[ob_len:] == [1, 1, 1, 0, 0, 1, 1]
    assert lfi["advantages"].data[ob_len:] == pytest.approx([adv, adv, adv, 0.0, 0.0, adv, adv])
    assert lfi["logprobs"].data[ob_len:] == pytest.approx([-0.1, -0.2, -0.3, 0.0, 0.0, -0.4, -0.5])

    # Error handling on invalid shapes
    with pytest.raises(ValueError):
        build_gspo_datum([], full_tokens, full_logprobs, token_mask, adv)
    with pytest.raises(ValueError):
        build_gspo_datum(prompt_ids, full_tokens, full_logprobs[:-1], token_mask, adv)


# ---------------------------------------------------------------------------
# 4. `align_r3_routing` and `align_bf_r3_routing` Continuity & Length
# ---------------------------------------------------------------------------


def test_align_r3_routing_all_length_conventions():
    prompt_len = 6  # prefix_len = 5
    comp_len = 4
    model_input_len = prompt_len + comp_len - 1  # 9

    # Case 1: completion-only (rlen == comp_len)
    r3_comp = _make_r3_refs(comp_len, file_path="r3/comp.parquet")
    aligned1 = align_r3_routing(r3_comp, prompt_len, model_input_len, completion_only=True)
    assert aligned1 is not None
    _assert_r3_span_continuity(aligned1, model_input_len)
    assert len(aligned1.spans) == 2
    assert aligned1.spans[0].get("file_index") is None and aligned1.spans[0]["count"] == prompt_len - 1
    assert aligned1.spans[1]["file_index"] == 0 and aligned1.spans[1]["count"] == comp_len
    assert aligned1.spans[1]["file_row_start"] == 0

    # Case 2: completion-only + 1 extra trailing row (rlen == comp_len + 1)
    r3_comp_plus1 = _make_r3_refs(comp_len + 1, file_path="r3/comp1.parquet")
    aligned2 = align_r3_routing(r3_comp_plus1, prompt_len, model_input_len, completion_only=True)
    assert aligned2 is not None
    _assert_r3_span_continuity(aligned2, model_input_len)
    assert aligned2.spans[1]["count"] == comp_len

    # Case 3: full model_input_len (rlen == model_input_len)
    r3_full = _make_r3_refs(model_input_len, file_path="r3/full.parquet")
    aligned3_comp = align_r3_routing(r3_full, prompt_len, model_input_len, completion_only=True)
    assert aligned3_comp is not None
    _assert_r3_span_continuity(aligned3_comp, model_input_len)
    assert aligned3_comp.spans[0].get("file_index") is None and aligned3_comp.spans[0]["count"] == prompt_len - 1
    assert aligned3_comp.spans[1]["file_row_start"] == prompt_len - 1
    assert aligned3_comp.spans[1]["count"] == comp_len

    aligned3_all = align_r3_routing(r3_full, prompt_len, model_input_len, completion_only=False)
    assert aligned3_all is not None
    _assert_r3_span_continuity(aligned3_all, model_input_len)
    assert len(aligned3_all.spans) == 1 and aligned3_all.spans[0]["file_index"] == 0

    # Case 4: model_input_len + 1
    r3_full_plus1 = _make_r3_refs(model_input_len + 1, file_path="r3/full1.parquet")
    aligned4 = align_r3_routing(r3_full_plus1, prompt_len, model_input_len, completion_only=True)
    assert aligned4 is not None
    _assert_r3_span_continuity(aligned4, model_input_len)
    assert aligned4.spans[1]["file_row_start"] == prompt_len - 1

    # Case 5: None or incompatible length -> None
    assert align_r3_routing(None, prompt_len, model_input_len) is None
    assert align_r3_routing(_make_r3_refs(2), prompt_len, model_input_len) is None


def test_align_bf_r3_routing_two_pass_continuity_and_partial_gaps():
    prompt_len = 8  # prefix_len = 7
    len_t1 = 5
    len_cue = 3
    len_t2 = 4
    expected_len = (prompt_len - 1) + len_t1 + len_cue + len_t2  # 7 + 5 + 3 + 4 = 19

    # Simulate pass-1 having 1 extra trailing stop-token row that was stripped in t1_clean
    r3_t1 = _make_r3_refs(len_t1 + 1, file_path="r3/pass1.parquet")
    r3_t2 = _make_r3_refs(len_t2, file_path="r3/pass2.parquet", row_offset=10)

    merged = align_bf_r3_routing(r3_t1, len_t1, len_cue, r3_t2, len_t2, prompt_len)
    assert merged is not None
    _assert_r3_span_continuity(merged, expected_len)

    # Expect 4 spans: [prompt gap (7), pass1 file (5), cue gap (3), pass2 file (4)]
    assert len(merged.files) == 2
    assert len(merged.spans) == 4
    s0, s1, s2, s3 = merged.spans
    assert s0.get("file_index") is None and s0["input_token_start"] == 0 and s0["count"] == 7
    assert s1["file_index"] == 0 and s1["input_token_start"] == 7 and s1["count"] == 5 and s1["file_row_start"] == 0
    assert s2.get("file_index") is None and s2["input_token_start"] == 12 and s2["count"] == 3
    assert s3["file_index"] == 1 and s3["input_token_start"] == 15 and s3["count"] == 4 and s3["file_row_start"] == 10

    # Partial availability: pass-1 missing, pass-2 present -> prompt+t1+cue coalesce into single gap!
    partial = align_bf_r3_routing(None, len_t1, len_cue, r3_t2, len_t2, prompt_len)
    assert partial is not None
    _assert_r3_span_continuity(partial, expected_len)
    assert len(partial.spans) == 2
    assert partial.spans[0].get("file_index") is None and partial.spans[0]["count"] == 7 + 5 + 3
    assert partial.spans[1]["file_index"] == 0 and partial.spans[1]["count"] == 4

    # Both None -> returns None
    assert align_bf_r3_routing(None, len_t1, len_cue, None, len_t2, prompt_len) is None

    # Helper `_extract_completion_r3` handles prompt-echoed routing cleanly too
    echoed_r3 = _make_r3_refs(prompt_len - 1 + len_t1, file_path="r3/echoed.parquet")
    sliced = _extract_completion_r3(echoed_r3, prompt_len, len_t1)
    assert sliced is not None and len(sliced) == len_t1
    assert sliced.spans[0]["file_row_start"] == prompt_len - 1


# ---------------------------------------------------------------------------
# 5. `sanitize_ckpt_name` <= 17 Chars Guarantee
# ---------------------------------------------------------------------------


def test_sanitize_ckpt_name_length_and_trainer_patterns():
    assert len(sanitize_ckpt_name("a_very_long_fireworks_checkpoint_name_exceeding_limit")) <= 17
    assert sanitize_ckpt_name("bad/name with:spaces!@#") == "bad-name-with-spa"
    assert sanitize_ckpt_name("///---///") == "ckpt"
    assert sanitize_ckpt_name("") == "ckpt"

    # Every checkpoint name pattern must be lowercase [a-z0-9-], start with alnum, <= 17 chars
    trainer_names = [
        "w-s0000",
        "w-s0010",
        "w-s9999",
        "st-s0010",
        "st-s9999",
        "best-s0010",
        "best-s9999",
        "st-best-s0010",
        "st-best-s9999",
        "st-final",
        "w-final",
        "best-eval",
    ]
    for name in trainer_names:
        assert len(name) <= 17
        assert sanitize_ckpt_name(name) == name
    assert sanitize_ckpt_name("w_s0000") == "w-s0000"


# ---------------------------------------------------------------------------
# 6. `train_rl_fireworks` Helper Functions & CLI
# ---------------------------------------------------------------------------


def test_adaptive_task_weights_initial_online_and_weighted_sampling():
    arm_cp = {"arch": "aarch64", "source_slice": "crash_parity", "rodata": {}}
    arm_plain = {"arch": "aarch64", "source_slice": "synth_algo_v3", "rodata": {}}
    v8_he = {"arch": "x86_64", "source_slice": "synth_v8_he", "rodata": {}}
    rodata_row = {"arch": "x86_64", "source_slice": "zerocontam", "rodata": {"DAT_1": "0x5"}}
    plain_easy = {"arch": "x86_64", "source_slice": "synth_algo_v3", "rodata": {}, "opt": "O0"}

    # Initial weights without boost
    assert compute_initial_task_weight(arm_cp, True, arch_rodata_boost=False) == 2.0
    assert compute_initial_task_weight(plain_easy, False, arch_rodata_boost=False) == 1.0
    assert is_hard_task(arm_cp) is True
    assert is_hard_task(plain_easy) is False

    # Initial weights with --arch_rodata_boost
    assert compute_initial_task_weight(arm_cp, True, arch_rodata_boost=True) == 3.5
    assert compute_initial_task_weight(arm_plain, False, arch_rodata_boost=True) == 3.0
    assert compute_initial_task_weight(v8_he, True, arch_rodata_boost=True) == 3.0
    assert compute_initial_task_weight(v8_he, False, arch_rodata_boost=True) == 2.5
    assert compute_initial_task_weight(rodata_row, False, arch_rodata_boost=True) == 2.5

    # Online weight updates:
    rb_pass = RewardBreakdown(total_reward=0.98, compiled=True, all_match=True)
    rb_fail = RewardBreakdown(total_reward=0.10, compiled=True, all_match=False)
    rb_asan = RewardBreakdown(total_reward=0.20, compiled=True, all_match=False, n_cand_crashes=1)

    # Mastered task cools down sharply
    w_mastered = update_adaptive_task_weight(2.0, [rb_pass, rb_pass], [0.98, 0.96], arch_rodata_boost=False)
    assert w_mastered == pytest.approx(0.30)
    w_mastered_boost = update_adaptive_task_weight(2.0, [rb_pass, rb_pass], [0.98, 0.96], arch_rodata_boost=True)
    assert w_mastered_boost == pytest.approx(0.20)

    # Goldilocks task (mixed pass/fail) boosts to 3.0 (or 5.0 with arch_rodata_boost)
    assert update_adaptive_task_weight(1.0, [rb_pass, rb_fail], [0.98, 0.10], arch_rodata_boost=False) == 3.0
    assert update_adaptive_task_weight(1.0, [rb_pass, rb_fail], [0.98, 0.10], arch_rodata_boost=True) == 5.0

    # ASan crash with small spread >= 0.05 boosts when arch_rodata_boost is active
    assert update_adaptive_task_weight(1.0, [rb_fail, rb_asan], [0.10, 0.18], arch_rodata_boost=True) == 5.0

    # Stuck task (all 0 match, tiny spread) cools gently
    w_stuck = update_adaptive_task_weight(1.0, [rb_fail, rb_fail], [0.10, 0.11], arch_rodata_boost=False)
    assert w_stuck == pytest.approx(0.7)

    # Efraimidis-Spirakis sampling without replacement
    rng = random.Random(123)
    picks = sample_weighted_indices([0.0, 100.0, 1.0, 0.0, 50.0], 2, rng)
    assert len(picks) == 2 and len(set(picks)) == 2
    assert 0 not in picks and 3 not in picks
    # Over many draws, weight 100 should dominate weight 1
    hits_heavy = sum(1 for _ in range(200) if 0 in sample_weighted_indices([100.0, 1.0, 1.0], 1, rng))
    assert hits_heavy > 170


def test_concise_bonus_and_seq_norm_advantages_and_substeps():
    rb_clean = RewardBreakdown(total_reward=0.95, compiled=True, all_match=True, sig_ok=True, readability_gain=0.95)
    rb_dirty = RewardBreakdown(total_reward=0.90, compiled=True, all_match=True, sig_ok=True, readability_gain=0.50)

    bonuses = compute_concise_bonuses(
        [rb_clean, rb_clean, rb_clean, rb_dirty],
        [[1] * 150, [1] * 450, [1] * 100, [1] * 80],
        [False, False, True, False],  # idx=2 is budget-forced => excluded; idx=3 dirty => excluded
        concise_bonus=0.08,
    )
    assert bonuses[0] == pytest.approx(0.08)
    assert bonuses[1] == pytest.approx(0.0)
    assert bonuses[2] == pytest.approx(0.0)
    assert bonuses[3] == pytest.approx(0.0)

    # Fewer than 2 clean non-BF passers -> all zero
    assert compute_concise_bonuses([rb_clean, rb_dirty], [[1] * 100, [1] * 200], [False, False], 0.08) == [0.0, 0.0]

    # Dr. GRPO sequence-length advantage normalization balances gradient magnitude
    advs = [0.4, -0.4]
    masks = [[1.0] * 100, [1.0] * 400]
    scaled = scale_seq_normalized_advantages(advs, masks)
    assert scaled[0] * 100 == pytest.approx(abs(scaled[1]) * 400, rel=1e-5)
    assert scaled[0] > advs[0]
    assert abs(scaled[1]) < abs(advs[1])

    # Substep splitting keeps prompt groups intact
    subs = split_groups_into_substeps([["g1a", "g1b"], ["g2a", "g2b"], ["g3a", "g3b"]], num_substeps=2)
    assert subs == [["g1a", "g1b", "g3a", "g3b"], ["g2a", "g2b"]]


def test_cosine_lr_schedule_with_warmup():
    base = 3e-5
    # Linear warmup over steps 1..3
    assert compute_cosine_lr(1, 20, base, warmup_steps=3, min_lr_ratio=0.2) == pytest.approx(base / 3.0)
    assert compute_cosine_lr(2, 20, base, warmup_steps=3, min_lr_ratio=0.2) == pytest.approx(2.0 * base / 3.0)
    assert compute_cosine_lr(3, 20, base, warmup_steps=3, min_lr_ratio=0.2) == pytest.approx(base)

    # Strictly decreasing cosine decay from step 3 -> step 20 down to 0.2 * base
    lrs = [compute_cosine_lr(s, 20, base, warmup_steps=3, min_lr_ratio=0.2) for s in range(3, 21)]
    for a, b in zip(lrs, lrs[1:]):
        assert a > b
    assert lrs[-1] == pytest.approx(0.2 * base)
    # Clamped beyond max_steps
    assert compute_cosine_lr(25, 20, base, warmup_steps=3, min_lr_ratio=0.2) == pytest.approx(0.2 * base)

    # Zero warmup starts at base_lr on step 1
    assert compute_cosine_lr(1, 10, base, warmup_steps=0, min_lr_ratio=0.2) == pytest.approx(base)
    assert compute_cosine_lr(10, 10, base, warmup_steps=0, min_lr_ratio=0.2) == pytest.approx(0.2 * base)

    # Cosine disabled keeps base_lr after warmup
    assert compute_cosine_lr(15, 20, base, warmup_steps=3, min_lr_ratio=0.2, use_cosine=False) == pytest.approx(base)


def test_prompt_mixing_and_effort_determinism():
    row, task = _make_sample_row_and_task()
    mix_cfg = PromptMixConfig(
        nosig_prob=0.5,
        rodata_drop_prob=0.3,
        param_regs_prob=0.8,
        asm_prob=0.4,
        hf_dialect_prob=0.5,
    )
    m1, meta1 = build_mixed_cleanup_messages(row, task, mix_cfg, seed=42, step=7, tag="train")
    m2, meta2 = build_mixed_cleanup_messages(row, task, mix_cfg, seed=42, step=7, tag="train")
    assert m1 == m2 and meta1 == meta2

    # All-on extreme config
    all_on = PromptMixConfig(1.0, 1.0, 1.0, 1.0, 1.0)
    msgs_on, meta_on = build_mixed_cleanup_messages(row, task, all_on, seed=42, step=1)
    assert meta_on.drop_sig and meta_on.drop_rodata and meta_on.include_param_regs
    assert meta_on.include_asm and meta_on.apply_hf_dialect
    user_txt = msgs_on[1]["content"]
    assert "Target C signature" not in user_txt
    assert "Target function name: add_pos" in user_txt
    assert "Referenced .rodata constants:" not in user_txt
    assert "Disassembly snippet (x86_64)" in user_txt
    assert "int4 add_pos" in user_txt

    # Effort determinism + validation
    spec = resolve_model_spec("glm-5p3-flash")
    effs = parse_effort_choices("low,high", spec)
    assert effs == ["low", "high"]
    e_a = select_group_effort("low", effs, seed=42, step=3, task_id="train:t1")
    e_b = select_group_effort("low", effs, seed=42, step=3, task_id="train:t1")
    assert e_a == e_b and e_a in ("low", "high")
    with pytest.raises(ValueError):
        parse_effort_choices("low,ultra", spec)


def test_loss_fn_config_grad_norm_reward_configs_and_split_spec():
    # GSPO cookbook defaults + NUM_SEQUENCES
    gspo_cfg = build_loss_fn_config("gspo", gspo_clip_low=3e-4, gspo_clip_high=4e-4, seq_ratio_log_cap=10.0)
    assert gspo_cfg == {
        "clip_low_threshold": pytest.approx(1.0 - 3e-4),
        "clip_high_threshold": pytest.approx(1.0 + 4e-4),
        "seq_ratio_log_cap": 10.0,
    }
    assert resolve_grad_acc_norm("gspo") == sdk.GradAccNormalization.NUM_SEQUENCES
    for lf in ("ppo", "cispo", "importance_sampling"):
        assert resolve_grad_acc_norm(lf) == sdk.GradAccNormalization.NUM_LOSS_TOKENS
        assert build_loss_fn_config(lf) is None

    # v5_hard_oracle exact 52 inputs (12 dict + 20 fuzz + 20 fresh)
    train_cfg, eval_cfg = build_reward_configs(v5_reward=True, v5_hard_oracle=True)
    assert train_cfg.use_dict_train_inputs is True
    assert train_cfg.n_dict_inputs == 12
    assert train_cfg.n_fuzz_inputs == 20
    assert train_cfg.n_fresh_inputs == 20
    assert train_cfg.n_dict_inputs + train_cfg.n_fuzz_inputs + train_cfg.n_fresh_inputs == 52
    assert train_cfg.crash_parity_weight == pytest.approx(0.35)
    assert train_cfg.asan_normal_crash_penalty == pytest.approx(0.15)
    assert train_cfg.strict_artifact_decay is True
    assert train_cfg.graded_same_tu_sig is True
    assert eval_cfg.graded_same_tu_sig is False

    # Final eval split spec parsing
    assert parse_final_eval_split_spec("realworld_cve", False) == ("realworld_cve", False)
    assert parse_final_eval_split_spec("humaneval_track_b:nosig", False) == ("humaneval_track_b", True)
    assert parse_final_eval_split_spec("humaneval_track_b:sig", True) == ("humaneval_track_b", False)
    with pytest.raises(ValueError):
        parse_final_eval_split_spec("humaneval_track_b:invalid", False)


def test_atomic_write_run_info(tmp_path: Path):
    p = tmp_path / "run_info.json"
    info = {"run_name": "test_run", "best_state": "acct/run/st_best_s0010"}
    write_run_info(p, info)
    loaded = json.loads(p.read_text(encoding="utf-8"))
    assert loaded["run_name"] == "test_run"
    assert loaded["best_state"] == "acct/run/st_best_s0010"
    assert "updated_at" in loaded
    assert not p.with_suffix(".json.tmp").exists()


def test_mocked_async_wave_with_budget_forcing_and_r3(monkeypatch: pytest.MonkeyPatch):
    """End-to-end offline check of async sampling + 2-pass BF + R3 alignment + datum building."""
    import train.train_rl_fireworks as mod

    tok = FakeGLMTokenizer()
    spec = resolve_model_spec("glm-5p3-flash")
    row, task = _make_sample_row_and_task()
    cue_toks = make_bf_close_tokens(tok, spec)

    good_c = "```c\nint add_pos(const int *arr, int n) { int s = 0; for (int i = 0; i < n; i++) if (arr[i] > 0) s += arr[i]; return s; }\n```"
    bad_c = "```c\nint add_pos(const int *arr, int n) { return 0; }\n```"

    # Build a >=32-token unclosed reasoning sequence for trajectory 1 (triggers budget forcing!)
    unclosed_think = tok.encode(" ".join(f"step{i}" for i in range(40))) + [GLM53_EOS_ID]
    closed_traj_toks = tok.encode("ok") + [GLM53_THINK_CLOSE_ID] + tok.encode(bad_c) + [GLM53_EOS_ID]
    bf_cont_toks = tok.encode(good_c) + [GLM53_EOS_ID]

    calls: list[dict[str, Any]] = []

    async def _fake_sample_prompt_async(
        sampler: Any,
        prompt_ids: list[int],
        *,
        num_samples: int,
        max_tokens: int,
        temperature: float,
        stop_ids: Any,
        max_seq_len: Any = None,
        use_r3: bool = False,
        http_timeout: float = 600.0,
        retries: int = 3,
        prompt_cache_key: str | None = None,
    ) -> list[SampledTrajectory]:
        del sampler, max_tokens, stop_ids, max_seq_len, http_timeout, retries, prompt_cache_key
        calls.append({"num_samples": num_samples, "temperature": temperature, "use_r3": use_r3, "plen": len(prompt_ids)})
        if num_samples == 2:
            # Pass 1: 1 closed failing trajectory + 1 unclosed trajectory triggering budget forcing
            return [
                SampledTrajectory(
                    tokens=list(closed_traj_toks),
                    logprobs=[-0.2] * len(closed_traj_toks),
                    finish_reason="stop",
                    routing_matrices=_make_r3_refs(len(closed_traj_toks), file_path="r3/s0.parquet") if use_r3 else None,
                ),
                SampledTrajectory(
                    tokens=list(unclosed_think),
                    logprobs=[-0.3] * len(unclosed_think),
                    finish_reason="length",
                    routing_matrices=_make_r3_refs(len(unclosed_think), file_path="r3/s1_p1.parquet") if use_r3 else None,
                ),
            ]
        # Pass 2 budget forcing continuation
        return [
            SampledTrajectory(
                tokens=list(bf_cont_toks),
                logprobs=[-0.15] * len(bf_cont_toks),
                finish_reason="stop",
                routing_matrices=_make_r3_refs(len(bf_cont_toks), file_path="r3/s1_p2.parquet") if use_r3 else None,
            )
        ]

    monkeypatch.setattr(mod, "sample_prompt_async", _fake_sample_prompt_async)
    train_cfg, _ = build_reward_configs(v5_reward=True, v5_hard_oracle=False)
    train_cfg = train_cfg.__class__(**{**train_cfg.__dict__, "n_fuzz_inputs": 4, "n_fresh_inputs": 4, "n_dict_inputs": 4})

    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs, metas, bf_used = asyncio.run(
            sample_wave_and_verify_async(
                sampler=None,  # type: ignore[arg-type]
                tokenizer=tok,
                model_spec=spec,
                wave_batch=[(row, task)],
                wave_idxs=[0],
                pool=pool,
                mix_cfg=PromptMixConfig(),
                reward_cfg=train_cfg,
                seed=42,
                step_num=1,
                wave_tag="train",
                group_size=2,
                max_tokens=512,
                temperature=1.0,
                reasoning_effort="low",
                effort_choices=[],
                direct_mode=False,
                use_r3=True,
                close_think_toks=cue_toks,
                bf_max_tokens=256,
                max_inflight=4,
            )
        )
        assert len(jobs) == 1 and len(metas) == 1
        assert bf_used == 1
        assert len(calls) == 2 and all(c["use_r3"] is True for c in calls)

        job = jobs[0]
        assert job.bf_g == [False, True]
        assert job.think_closed_g == [True, False]
        rbs = job.verify_fut.result()
        assert len(rbs) == 2
        assert rbs[0].compiled and not rbs[0].all_match
        assert rbs[1].compiled and rbs[1].all_match

        # Verify both single-pass and budget-forced datums carry exact aligned R3 & cue mask
        t1_clean_len = len(strip_trailing_stop_tokens(unclosed_think, spec.stop_ids))
        assert job.masks_g[1] == [1.0] * t1_clean_len + [0.0] * len(cue_toks) + [1.0] * len(bf_cont_toks)
        for toks, lps, mask, r3_ref, adv in zip(job.toks_g, job.lps_g, job.masks_g, job.r3_g, [-0.4, 0.4]):
            expected_mi = len(job.prompt_ids) + len(toks) - 1
            assert r3_ref is not None
            _assert_r3_span_continuity(r3_ref, expected_mi)
            datum = build_gspo_datum(job.prompt_ids, toks, lps, mask, adv, routing_refs=r3_ref)
            assert datum.model_input.routing_references is not None
            assert datum.loss_fn_inputs["response_mask"].shape == [expected_mi]


def test_cli_arg_parser_defaults_and_help():
    parser = build_arg_parser()
    args = parser.parse_args(["--run_name", "smoke_fw"])
    assert args.model == "glm-5p3-flash"
    assert args.training_tier == "free"
    assert args.lora_rank == 32
    assert args.lora_alpha == 64
    assert args.loss_fn == "gspo"
    assert args.gspo_clip_low == pytest.approx(3e-4)
    assert args.gspo_clip_high == pytest.approx(4e-4)
    assert args.use_r3 is True
    assert args.lr == pytest.approx(3e-5)
    assert args.warmup_steps == 3
    assert args.min_lr_ratio == pytest.approx(0.2)
    assert args.concise_bonus == pytest.approx(0.08)
    assert args.bf_max_tokens == 1200
    assert args.bf_penalty == pytest.approx(0.10)
    assert args.num_substeps == 1
    assert args.eval_subset == 64
    assert args.dev_jsonl.endswith("datasets_built/dev_rl_v4.jsonl")

    # Subprocess --help must exit 0 cleanly with zero API key needed
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "train" / "train_rl_fireworks.py"), "--help"],
        cwd=str(REPO_ROOT),
        env={**dict(PYTHONPATH=str(REPO_ROOT), PATH="/usr/bin:/bin")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--model",
        "--training_tier",
        "--loss_fn",
        "--gspo_clip_low",
        "--gspo_clip_high",
        "--use_r3",
        "--train_budget_forcing",
        "--v5_hard_oracle",
        "--dynamic_resample",
        "--adaptive_sampling",
        "--final_eval_splits",
        "--init_state",
        "--resume_optimizer",
        "--start_step",
        "--kl_coef",
        "--kl_clip",
        "--kl_ref_mode",
        "--ref_checkpoint",
        "--backend_managed_concurrency",
    ):
        assert flag in proc.stdout


def test_concurrency_kwargs_and_session_sampler_wiring():
    kw_fixed = build_concurrency_kwargs(24)
    assert "concurrency_controller" in kw_fixed
    ctrl = kw_fixed["concurrency_controller"]
    assert isinstance(ctrl, sdk.FixedConcurrencyController)
    assert ctrl.window_size == 24

    assert build_concurrency_kwargs(24, backend_managed_concurrency=True) == {
        "backend_managed_concurrency": True
    }
    assert build_concurrency_kwargs(None) == {}

    # Verify FireworksServerlessSession forwards FixedConcurrencyController to create_sampling_client
    captured: list[dict[str, Any]] = []

    class _FakeService:
        def create_sampling_client(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return type("_S", (), {"close": lambda self: None})()

        def create_reference_client(self, **kwargs: Any) -> Any:
            raise RuntimeError("base_only unsupported on tier")

    sess = FireworksServerlessSession(
        tokenizer=FakeGLMTokenizer(),
        max_concurrency=16,
        training_tier="free",
        api_key="test-key-not-real",
    )
    sess.service = _FakeService()  # type: ignore[assignment]
    sess.latest_snapshot_path = "acct/run/w-s0000"
    _ = sess.create_sampler_for_path("acct/run/snap-0")
    assert len(captured) == 1
    assert captured[0]["model_path"] == "acct/run/snap-0"
    assert isinstance(captured[0]["concurrency_controller"], sdk.FixedConcurrencyController)
    assert captured[0]["concurrency_controller"].window_size == 16

    # Free-tier session MUST refuse non-checkpoint base_sampler/base_forward (prevents billing leaks)
    with pytest.raises(ValueError, match="training_tier='free'"):
        sess.create_reference_client(mode="base_sampler")
    with pytest.raises(ValueError, match="training_tier='free'"):
        sess.create_reference_client(mode="base_forward")

    # Free-tier auto / init_snapshot strictly anchors to the run's own Step-0 checkpoint snapshot
    ref_client, kind = sess.create_reference_client(mode="auto")
    assert kind == "sampler"
    assert ref_client is sess._ref_sampler
    assert captured[1]["model_path"] == "acct/run/w-s0000"
    assert captured[1]["concurrency_controller"].window_size == 16

    # Paid tier still allows auto fallback to base_sampler
    sess_paid = FireworksServerlessSession(
        tokenizer=FakeGLMTokenizer(),
        max_concurrency=16,
        training_tier="paid",
        api_key="test-key-not-real",
    )
    sess_paid.service = _FakeService()  # type: ignore[assignment]
    ref_paid, kind_paid = sess_paid.create_reference_client(mode="auto")
    assert kind_paid == "sampler"
    assert ref_paid is sess_paid._ref_sampler
    assert captured[2]["base_model"] == sess_paid.base_model


def test_apply_kl_anchor_to_datums_fw_exact_math_and_masking():
    import numpy as np

    prompt_ids = [10, 11, 12]  # ob_len = 2
    # C = 4 tokens; token 1 is masked out (e.g. BF cue)
    comp_toks = [20, 21, 22, 23]
    samp_lps = [-0.2, -9.0, -1.0, -0.5]
    mask = [1.0, 0.0, 1.0, 1.0]
    d1 = build_gspo_datum(prompt_ids, comp_toks, samp_lps, mask, advantage=0.5)
    d2 = build_gspo_datum(prompt_ids, comp_toks, [-0.4, -8.0, -0.6, -0.2], mask, advantage=-0.5)

    # d1 gets n_tokens-length array (forward()/echo=True format);
    # d2 gets (n_tokens+1)-length list with leading None (compute_logprobs format)
    ref1 = np.array([0.0, 0.0, -0.5, -1.0, -0.5, -0.5], dtype=np.float32)  # diffs on active: [+0.3, -0.5, 0.0]
    ref2 = [None, 0.0, 0.0, -0.2, -1.0, -1.6, -0.2]  # diffs on active: [-0.2, +1.0, 0.0]

    # Expected active diffs: d1=[0.3, -0.5, 0.0], d2=[-0.2, 1.0, 0.0] => sum=0.6, count=6 => avg_kl=0.1
    metrics = apply_kl_anchor_to_datums_fw([d1, d2], [ref1, ref2], kl_coef=0.1, kl_clip=0.4)
    assert metrics["kl/policy_ref"] == pytest.approx(0.1, abs=1e-5)

    adv1 = d1.loss_fn_inputs["advantages"].to_numpy()
    adv2 = d2.loss_fn_inputs["advantages"].to_numpy()
    # Prompt positions (0, 1) and masked cue position (3) MUST remain strictly 0.0
    assert adv1[0] == pytest.approx(0.0)
    assert adv1[1] == pytest.approx(0.0)
    assert adv1[3] == pytest.approx(0.0)
    assert adv2[0] == pytest.approx(0.0)
    assert adv2[1] == pytest.approx(0.0)
    assert adv2[3] == pytest.approx(0.0)

    # d1 active indices [2, 4, 5]: avg_kl - diff = [0.1-0.3=-0.2, 0.1-(-0.5)=+0.6->clip +0.4, 0.1-0.0=+0.1]
    assert adv1[2] == pytest.approx(0.5 + 0.1 * (-0.2), abs=1e-5)
    assert adv1[4] == pytest.approx(0.5 + 0.1 * 0.4, abs=1e-5)
    assert adv1[5] == pytest.approx(0.5 + 0.1 * 0.1, abs=1e-5)
    # d2 active indices [2, 4, 5]: avg_kl - diff = [0.1-(-0.2)=+0.3, 0.1-1.0=-0.9->clip -0.4, 0.1-0.0=+0.1]
    assert adv2[2] == pytest.approx(-0.5 + 0.1 * 0.3, abs=1e-5)
    assert adv2[4] == pytest.approx(-0.5 + 0.1 * (-0.4), abs=1e-5)
    assert adv2[5] == pytest.approx(-0.5 + 0.1 * 0.1, abs=1e-5)


def test_count_think_tokens_and_fixed_controller_single_loop_contention():
    assert _count_think_tokens([1, 2, 3, GLM53_THINK_CLOSE_ID, 4, 5], GLM53_THINK_CLOSE_ID, False) == 3
    assert _count_think_tokens([GLM53_THINK_CLOSE_ID, 4, 5], GLM53_THINK_CLOSE_ID, False) == 0
    assert _count_think_tokens([1, 2, 3, 4], GLM53_THINK_CLOSE_ID, False) == 4
    assert _count_think_tokens([1, 2, GLM53_THINK_CLOSE_ID, 3, GLM53_THINK_CLOSE_ID, 4], GLM53_THINK_CLOSE_ID, False) == 4
    assert _count_think_tokens([1, 2, 3, GLM53_THINK_CLOSE_ID, 4], GLM53_THINK_CLOSE_ID, True) == 0

    # Verify FixedConcurrencyController works cleanly across back-to-back async waves in one loop under contention
    ctrl = sdk.FixedConcurrencyController(2)

    async def _two_waves() -> int:
        active = 0
        peak = 0

        async def _work() -> None:
            nonlocal active, peak
            await ctrl.acquire()
            try:
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
            finally:
                active -= 1
                ctrl.release()

        await asyncio.gather(*[_work() for _ in range(6)])
        await asyncio.gather(*[_work() for _ in range(6)])
        return peak

    assert asyncio.run(_two_waves()) == 2

"""Unit and integration tests for firmware decompilation pipeline, prompts, tinker_utils, and eval_suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_suite import BENCH_FILES, summarize_results
from eval.rosetta_firmware_decompile import (
    FuncEntry,
    build_call_graph,
    decompile_c_file,
    materialize_c_file,
    parse_ghidra_c_file,
    process_path,
    route_function_policy,
    summarize_callee_static,
    topo_sort_bottom_up,
)
from train.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_CONSERVATIVE,
    SYSTEM_PROMPT_FIRMWARE,
    build_cleanup_messages,
)
from train.tinker_utils import (
    DEFAULT_PAID_MODEL_ID,
    FREE_MODEL_ID,
    INKLING2_CONTENT_TEXT_TOKEN,
    INKLING2_CONTENT_THINKING_TOKEN,
    PAID_MINI_MODEL_ID,
    PAID_SMALL_MODEL_ID,
    V8_SOTA_SAMPLER,
    create_paid_training_client,
    decode_inkling_with_meta,
)


# ---------------------------------------------------------------------------
# Sample APE3-style Ghidra C fixture
# ---------------------------------------------------------------------------

APE3_SAMPLE_C = """/* Auto-exported by Ghidra */
#include <stdint.h>

// === _init @ 0x00101000 ===
void _init(void)
{
  (*(code *)PTR___gmon_start___00112000)();
  return;
}

// === FUN_00101de0 @ 0x00101de0 ===
void * FUN_00101de0(void *param_1, ulong param_2)
{
  void *pvVar1;
  pvVar1 = realloc(param_1, (param_2 + 8U) << 5);
  return pvVar1;
}

// === FUN_00101d5c @ 0x00101d5c ===
ulong FUN_00101d5c(char *param_1)
{
  size_t sVar1;
  ulong uVar2;
  sVar1 = strlen(param_1);
  uVar2 = sVar1;
  while ((uVar2 != 0 && ((param_1[uVar2 - 1] == ' ' || (param_1[uVar2 - 1] == '\\n'))))) {
    param_1[uVar2 - 1] = '\\0';
    uVar2 = uVar2 - 1;
  }
  return uVar2 + 1;
}

// === parse_device_config @ 0x00102100 ===
void * parse_device_config(void *param_1, ulong param_2, char *param_3)
{
  ulong uVar1;
  void *pvVar2;
  uVar1 = FUN_00101d5c(param_3);
  pvVar2 = FUN_00101de0(param_1, param_2 + uVar1);
  return pvVar2;
}

// === bad_unfinished_fn @ 0x00102200 ===
int bad_unfinished_fn(int param_1)
{
  return param_1 + 42;
}

// === bad_hallucinated_fn @ 0x00102300 ===
void * bad_hallucinated_fn(void *param_1, ulong param_2)
{
  void *pvVar1;
  pvVar1 = FUN_00101de0(param_1, param_2);
  return pvVar1;
}
"""


# ---------------------------------------------------------------------------
# 1. File Parsing, Materialization, Call Graph & Bottom-Up Topo Sort (w/ Cycles)
# ---------------------------------------------------------------------------

def test_parse_and_materialize_preserves_layout_and_stubs():
    entries = parse_ghidra_c_file(APE3_SAMPLE_C)
    names = [e.name for e in entries]
    assert names == [
        "_init",
        "FUN_00101de0",
        "FUN_00101d5c",
        "parse_device_config",
        "bad_unfinished_fn",
        "bad_hallucinated_fn",
    ]
    assert entries[0].preamble.startswith("/* Auto-exported by Ghidra */")
    assert entries[0].is_stub is True
    assert entries[1].is_stub is False
    assert entries[1].addr == "0x00101de0"

    # Round-trip materialization with empty results preserves all headers, preamble, and bodies
    rebuilt = materialize_c_file(entries, {})
    assert "/* Auto-exported by Ghidra */" in rebuilt
    for e in entries:
        assert e.header_line in rebuilt
        assert e.code.strip() in rebuilt


def test_build_call_graph_and_topo_sort_bottom_up_with_cycles():
    entries = parse_ghidra_c_file(APE3_SAMPLE_C)
    cg = build_call_graph(entries)
    assert set(cg["parse_device_config"]) == {"FUN_00101d5c", "FUN_00101de0"}
    assert cg["FUN_00101de0"] == []
    assert cg["FUN_00101d5c"] == []

    ordered = topo_sort_bottom_up(entries)
    pos = {e.name: i for i, e in enumerate(ordered)}
    assert pos["FUN_00101de0"] < pos["parse_device_config"]
    assert pos["FUN_00101d5c"] < pos["parse_device_config"]
    assert pos["FUN_00101de0"] < pos["bad_hallucinated_fn"]

    # Mutual recursion / cycle test: top -> cyc_a <-> cyc_b -> leaf
    cyclic_c = """
// === top_caller @ 0x100 ===
int top_caller(int x) { return cyc_a(x); }

// === cyc_a @ 0x200 ===
int cyc_a(int x) { if (x <= 0) return leaf_fn(x); return cyc_b(x - 1); }

// === cyc_b @ 0x300 ===
int cyc_b(int x) { return cyc_a(x - 1); }

// === leaf_fn @ 0x400 ===
int leaf_fn(int x) { return x + 1; }
"""
    c_entries = parse_ghidra_c_file(cyclic_c)
    c_ordered = topo_sort_bottom_up(c_entries)
    c_pos = {e.name: i for i, e in enumerate(c_ordered)}
    assert len(c_ordered) == 4
    # Leaf must come strictly before the cycle; cycle must come strictly before top_caller
    assert c_pos["leaf_fn"] < c_pos["cyc_a"]
    assert c_pos["leaf_fn"] < c_pos["cyc_b"]
    assert c_pos["cyc_a"] < c_pos["top_caller"]
    assert c_pos["cyc_b"] < c_pos["top_caller"]


# ---------------------------------------------------------------------------
# 2. Static Callee Summarizer & Size-Based Routing Policy
# ---------------------------------------------------------------------------

def test_summarize_callee_static_patterns():
    entries = {e.name: e for e in parse_ghidra_c_file(APE3_SAMPLE_C)}

    s_realloc = summarize_callee_static("FUN_00101de0", entries["FUN_00101de0"].code)
    assert "FUN_00101de0(param_1, param_2)" in s_realloc
    assert "realloc(" in s_realloc
    assert "(param_2 + 8U) << 5" in s_realloc

    s_trim = summarize_callee_static("FUN_00101d5c", entries["FUN_00101d5c"].code)
    assert "FUN_00101d5c(param_1)" in s_trim
    assert "trailing whitespace" in s_trim
    assert "len + 1" in s_trim

    ioctl_code = """
int FUN_00104000(int param_1, void *param_2)
{
  int iVar1;
  iVar1 = ioctl(param_1, 0xc0585611, param_2);
  return iVar1;
}
"""
    s_ioctl = summarize_callee_static("FUN_00104000", ioctl_code)
    assert "ioctl(param_1, 0xc0585611, param_2)" in s_ioctl


def test_route_function_policy_all_buckets():
    r_small = route_function_policy("x" * 500)
    assert r_small.mode == "thinking"
    assert r_small.effort == pytest.approx(0.35)
    assert r_small.max_tokens == 4096
    assert r_small.direct_mode is False
    assert r_small.conservative_mode is False

    r_med = route_function_policy("x" * 2500)
    assert r_med.mode == "thinking"
    assert r_med.effort == pytest.approx(0.50)
    assert r_med.max_tokens == 6144
    assert r_med.direct_mode is False
    assert r_med.conservative_mode is False

    r_large = route_function_policy("x" * 6000)
    assert r_large.mode == "conservative_thinking"
    assert r_large.effort == pytest.approx(0.35)
    assert r_large.max_tokens == 8192
    assert r_large.direct_mode is False
    assert r_large.conservative_mode is True

    r_xl_default = route_function_policy("x" * 12000)
    assert r_xl_default.mode == "fallback_ghidra"
    assert r_xl_default.max_tokens == 0

    r_xl_opt = route_function_policy("x" * 12000, allow_large_conservative=True)
    assert r_xl_opt.mode == "conservative_direct"
    assert r_xl_opt.direct_mode is True
    assert r_xl_opt.conservative_mode is True


# ---------------------------------------------------------------------------
# 3. Prompt Modes & Callee Summaries (Backward Compatible)
# ---------------------------------------------------------------------------

def test_prompts_firmware_conservative_and_callee_summaries():
    # Base SYSTEM_PROMPT contains new APE3 fidelity invariants
    for phrase in ("FUN_*", "auStack_*", "alloca", "ellipsis"):
        assert phrase in SYSTEM_PROMPT

    # Legacy default call uses SYSTEM_PROMPT and omits callee_summaries section
    m_legacy = build_cleanup_messages("int f(int param_1) { return param_1; }", target_signature="int f(int x)")
    assert m_legacy[0]["content"] == SYSTEM_PROMPT
    assert "Callee summaries" not in m_legacy[1]["content"]

    # Firmware mode uses SYSTEM_PROMPT_FIRMWARE and renders callee summaries section
    summaries = {"FUN_00101de0": "FUN_00101de0(param_1, param_2): returns realloc(param_1, (param_2 + 8U) << 5)"}
    m_fw = build_cleanup_messages(
        "void *g(void *p, ulong n) { return FUN_00101de0(p, n); }",
        callee_summaries=summaries,
        firmware_mode=True,
    )
    assert m_fw[0]["content"] == SYSTEM_PROMPT_FIRMWARE
    assert "ioctl" in m_fw[0]["content"]
    assert "Callee summaries (for context only — STILL call these FUN_* symbols verbatim, do NOT inline or replace them):" in m_fw[1]["content"]
    assert "FUN_00101de0(param_1, param_2): returns realloc" in m_fw[1]["content"]

    # Conservative mode uses SYSTEM_PROMPT_CONSERVATIVE (takes priority even when firmware_mode=True)
    m_cons = build_cleanup_messages(
        "int h(int param_1) { return param_1; }",
        firmware_mode=True,
        conservative_mode=True,
    )
    assert m_cons[0]["content"] == SYSTEM_PROMPT_CONSERVATIVE
    assert "CONSERVATIVE" in m_cons[0]["content"]

    # asm_snippet cap remains 6000 chars
    long_asm = "nop\n" * 3000  # 12000 chars
    m_asm = build_cleanup_messages("int f(void) { return 0; }", asm_snippet=long_asm)
    asm_block = m_asm[1]["content"].split("```asm\n", 1)[1].split("\n```", 1)[0]
    assert len(asm_block) == 6000


# ---------------------------------------------------------------------------
# 4. Tinker Utils: Paid Constants, Training Client Helper, decode_inkling_with_meta
# ---------------------------------------------------------------------------

class _FakeTokenizer:
    def __init__(self, vocab: dict[int, str]):
        self.vocab = vocab

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for t in tokens:
            if skip_special_tokens and t >= 200000:
                continue
            out.append(self.vocab.get(t, ""))
        return "".join(out)


class _FakeRenderer:
    def __init__(self, tok: _FakeTokenizer):
        self.tok = tok

    def parse_response(self, tokens: list[int]) -> tuple[dict[str, Any], str]:
        if INKLING2_CONTENT_TEXT_TOKEN in tokens:
            idx = tokens.index(INKLING2_CONTENT_TEXT_TOKEN)
            txt = self.tok.decode(tokens[idx + 1 :], skip_special_tokens=True)
        else:
            txt = ""
        return {"role": "assistant", "content": txt}, "stop"


def test_decode_inkling_with_meta_all_modes():
    tok = _FakeTokenizer({
        10: "thinking ",
        11: "step",
        20: "```c\n",
        21: "int f(void) { return 1; }\n",
        22: "```",
    })
    ren = _FakeRenderer(tok)

    # 1. Finished thinking cleanly (contains 200004)
    toks_clean = [INKLING2_CONTENT_THINKING_TOKEN, 10, 11, INKLING2_CONTENT_TEXT_TOKEN, 20, 21, 22, 200006, 200010]
    text, finished, t_toks, a_toks = decode_inkling_with_meta(ren, tok, toks_clean, direct_mode=False)
    assert finished is True
    assert "int f(void) { return 1; }" in text
    assert t_toks == 3  # [200008, 10, 11]
    assert a_toks == 3  # [20, 21, 22]

    # 2. Unfinished thinking (NO 200004 token!)
    toks_unfinished = [INKLING2_CONTENT_THINKING_TOKEN, 10, 11, 10, 11]
    text_u, finished_u, t_u, a_u = decode_inkling_with_meta(ren, tok, toks_unfinished, direct_mode=False)
    assert finished_u is False
    assert text_u == ""
    assert t_u == 5
    assert a_u == 0

    # 3. Direct mode (no thinking tokens)
    toks_direct = [20, 21, 22, 200010]
    text_d, finished_d, t_d, a_d = decode_inkling_with_meta(ren, tok, toks_direct, direct_mode=True)
    assert finished_d is True
    assert "int f(void) { return 1; }" in text_d
    assert t_d == 0
    assert a_d == 3


def test_paid_model_constants_and_create_paid_training_client():
    assert PAID_MINI_MODEL_ID == "thinkingmachines/Inkling-2-Mini:peft:262144"
    assert PAID_SMALL_MODEL_ID == "thinkingmachines/Inkling-2-Small:peft:262144"
    assert DEFAULT_PAID_MODEL_ID == PAID_MINI_MODEL_ID
    assert FREE_MODEL_ID == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    assert V8_SOTA_SAMPLER.startswith("tinker://")

    calls: list[tuple[str, Any]] = []

    class _Fut:
        def __init__(self, val: Any):
            self.val = val

        def result(self) -> Any:
            return self.val

    class _FakeServiceClient:
        def create_training_client_from_state(self, path: str, *, base_model: str = "") -> _Fut:
            calls.append(("from_state", (path, base_model)))
            return _Fut("client_from_state")

        def create_lora_training_client(self, *, base_model: str = "", rank: int = 32) -> _Fut:
            calls.append(("lora", (base_model, rank)))
            return _Fut("client_lora")

    sc = _FakeServiceClient()
    c1 = create_paid_training_client(sc, model_id=PAID_SMALL_MODEL_ID, init_checkpoint="tinker://abc/weights/s10")
    assert c1 == "client_from_state"
    assert calls[-1] == ("from_state", ("tinker://abc/weights/s10", PAID_SMALL_MODEL_ID))

    c2 = create_paid_training_client(sc, lora_rank=64)
    assert c2 == "client_lora"
    assert calls[-1] == ("lora", (DEFAULT_PAID_MODEL_ID, 64))


# ---------------------------------------------------------------------------
# 5. End-to-End Mock-Sampler Firmware Decompile Pipeline Test
# ---------------------------------------------------------------------------

def test_firmware_decompile_end_to_end_gate_and_callee_propagation(tmp_path: Path):
    seen_prompts: dict[str, str] = {}

    def mock_sampler(
        messages: list[dict[str, str]],
        effort: float,
        max_tokens: int,
        direct_mode: bool,
    ) -> tuple[str, bool, int, int]:
        del effort, max_tokens, direct_mode
        user_msg = messages[1]["content"]

        # Identify which function is being decompiled from `Target function name:`
        fn_name = ""
        for line in user_msg.splitlines():
            if line.startswith("Target function name:"):
                fn_name = line.split(":", 1)[1].strip().split()[0]
                break
        seen_prompts[fn_name] = user_msg

        if fn_name == "FUN_00101de0":
            return (
                "```c\nvoid *FUN_00101de0(void *buf, size_t count) {\n"
                "    return realloc(buf, (count + 8U) << 5);\n"
                "}\n```",
                True,
                80,
                40,
            )
        if fn_name == "FUN_00101d5c":
            return (
                "```c\nsize_t FUN_00101d5c(char *str) {\n"
                "    size_t len = strlen(str);\n"
                "    while (len != 0 && (str[len - 1] == ' ' || str[len - 1] == '\\n')) {\n"
                "        str[len - 1] = '\\0';\n"
                "        len--;\n"
                "    }\n"
                "    return len + 1;\n"
                "}\n```",
                True,
                90,
                55,
            )
        if fn_name == "parse_device_config":
            # Clean rewrite that preserves both FUN_* calls verbatim
            return (
                "```c\nvoid *parse_device_config(void *buf, size_t base, char *cfg_str) {\n"
                "    size_t trimmed_sz = FUN_00101d5c(cfg_str);\n"
                "    return FUN_00101de0(buf, base + trimmed_sz);\n"
                "}\n```",
                True,
                110,
                60,
            )
        if fn_name == "bad_unfinished_fn":
            # Simulates unfinished thinking (no <|content_text|>) -> MUST fall back to raw Ghidra!
            return ("", False, 4096, 0)
        if fn_name == "bad_hallucinated_fn":
            # Hallucinates by dropping FUN_00101de0 and substituting raw realloc -> MUST be rejected by fidelity gate!
            return (
                "```c\nvoid *bad_hallucinated_fn(void *buf, size_t n) {\n"
                "    return realloc(buf, n * 32);\n"
                "}\n```",
                True,
                70,
                35,
            )
        raise AssertionError(f"Unexpected function sampled: {fn_name}")

    src_file = tmp_path / "ape3_sample.c"
    out_file = tmp_path / "out" / "ape3_sample.c"
    oracle_dir = tmp_path / "ghidra_oracle"
    src_file.write_text(APE3_SAMPLE_C, encoding="utf-8")

    agg = process_path(
        src_file,
        out_file,
        mock_sampler,
        arch="aarch64",
        workers=2,
        keep_ghidra_oracle_dir=oracle_dir,
    )

    assert agg["n_files"] == 1
    assert agg["n_functions"] == 6
    assert agg["n_skipped_stub"] == 1
    assert agg["n_accepted"] == 3
    assert agg["n_fallback"] == 2

    # Check companion manifest & side-by-side Ghidra oracle file
    manifest_file = out_file.with_name(f"{out_file.name}.rosetta_manifest.json")
    assert manifest_file.exists()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    by_fn = {f["name"]: f for f in manifest["functions"]}

    assert by_fn["_init"]["status"] == "skipped_stub"
    assert by_fn["FUN_00101de0"]["status"] == "accepted"
    assert by_fn["FUN_00101d5c"]["status"] == "accepted"
    assert by_fn["parse_device_config"]["status"] == "accepted"
    assert by_fn["bad_unfinished_fn"]["status"] == "fallback_ghidra"
    assert by_fn["bad_unfinished_fn"]["reason"] == "unfinished_thinking"
    assert by_fn["bad_hallucinated_fn"]["status"] == "fallback_ghidra"
    assert by_fn["bad_hallucinated_fn"]["reason"] == "fidelity_gate_rejected"
    assert any("FUN_00101de0" in v for v in by_fn["bad_hallucinated_fn"]["violations"])

    # Verify materialized output file contains clean rewrites for accepted funcs and raw Ghidra for fallbacks
    cleaned_c = out_file.read_text(encoding="utf-8")
    assert "size_t trimmed_sz = FUN_00101d5c(cfg_str);" in cleaned_c  # accepted rewrite
    assert "return param_1 + 42;" in cleaned_c  # unfinished fallback -> raw Ghidra
    assert "pvVar1 = FUN_00101de0(param_1, param_2);" in cleaned_c  # hallucinated fallback -> raw Ghidra
    assert "realloc(buf, n * 32)" not in cleaned_c  # rejected hallucination never materialized!

    # Verify callee summaries from leaf FUN_* functions flowed into caller prompt!
    caller_prompt = seen_prompts["parse_device_config"]
    assert "Callee summaries (for context only" in caller_prompt
    assert "FUN_00101de0(param_1, param_2): returns realloc" in caller_prompt
    assert "FUN_00101d5c(param_1): trims trailing whitespace" in caller_prompt
    assert set(by_fn["parse_device_config"]["used_callee_summaries"]) == {"FUN_00101d5c", "FUN_00101de0"}

    # Verify raw Ghidra oracle mirror matches original input verbatim
    oracle_copy = oracle_dir / "ape3_sample.c"
    assert oracle_copy.exists()
    assert oracle_copy.read_text(encoding="utf-8") == APE3_SAMPLE_C


# ---------------------------------------------------------------------------
# 6. Eval Suite Telemetry & Bench Registry
# ---------------------------------------------------------------------------

def test_eval_suite_firmware_bench_and_summary_metrics():
    assert "firmware_fidelity" in BENCH_FILES
    assert BENCH_FILES["firmware_fidelity"] == "datasets_built/eval_firmware_fidelity.jsonl"

    dummy_records = [
        {
            "task_id": "fw_1",
            "opt": "O2",
            "cwe": "",
            "bf_used": False,
            "fallback_used": False,
            "pass_at_k_ship": False,
            "pass_at_k_fuzz": True,
            "best_fuzz_reward": 1.0,
            "greedy": {
                "ship_compiled": False,
                "ship_passed": False,
                "ship_err": "no_shipped_test",
                "fuzz_applicable": True,
                "fuzz_compiled": True,
                "fuzz_all_match": True,
                "fuzz_pass_rate": 1.0,
                "fuzz_reward": 1.0,
                "asan_crash": False,
                "phantom_bug": False,
                "n_crash_cases": 0,
                "crash_parity_rate": 1.0,
                "crash_absence": False,
                "r2i": 80.0,
                "inventions": 0,
                "inv_fields": 0,
                "inv_types": 0,
                "inv_callees": 0,
                "fidelity_passed": True,
                "fidelity_violations": [],
            },
        },
        {
            "task_id": "fw_2",
            "opt": "O2",
            "cwe": "",
            "bf_used": True,
            "fallback_used": False,
            "pass_at_k_ship": False,
            "pass_at_k_fuzz": False,
            "best_fuzz_reward": 0.1,
            "greedy": {
                "ship_compiled": False,
                "ship_passed": False,
                "ship_err": "no_shipped_test",
                "fuzz_applicable": True,
                "fuzz_compiled": True,
                "fuzz_all_match": False,
                "fuzz_pass_rate": 0.25,
                "fuzz_reward": 0.1,
                "asan_crash": True,
                "phantom_bug": True,
                "n_crash_cases": 0,
                "crash_parity_rate": 1.0,
                "crash_absence": False,
                "r2i": 50.0,
                "inventions": 1,
                "inv_fields": 0,
                "inv_types": 0,
                "inv_callees": 1,
                "fidelity_passed": False,
                "fidelity_violations": ["hard:DROPPED_FUN_CALLEE:FUN_00101de0"],
            },
        },
    ]
    summary = summarize_results(dummy_records, "firmware_fidelity")
    assert summary["budget_forced_rate"] == 50.0
    assert summary["fidelity_pass_rate"] == 50.0
    assert summary["phantom_bug_rate"] == 50.0

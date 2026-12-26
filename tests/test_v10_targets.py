"""Unit tests for Rosetta v10 APE3 targets:
1. IEEE-754 hex-float bit-literal deterministic extraction (`extract_ieee754_bit_hints`) & mismatch gate
2. Invented undefined callee hard-fail (`check_range`)
3. Canary epilogue `goto LAB_epilogue` -> `break` fallthrough detection
4. Size-adaptive v10 routing up to 20 KB (`route_function_policy(..., allow_v10_large_thinking=True)`)
5. Exact SBORROW/SCARRY/CARRY prompt rules & reverse loop index-0 rules
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decomp_verify.fidelity_gate import check_semantic_fidelity
from eval.rosetta_firmware_decompile import route_function_policy
from train.prompts import (
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_CONSERVATIVE,
    SYSTEM_PROMPT_FIRMWARE,
    build_cleanup_messages,
    extract_ieee754_bit_hints,
)


def test_ieee754_hint_extraction_exact_v4l2grab_literal():
    ghidra = """
double func0(long param_1, long param_2) {
  double dVar1;
  dVar1 = (double)NEON_fmadd((double)param_1, 0x412e848000000000, (double)param_2);
  return dVar1;
}
"""
    hints = extract_ieee754_bit_hints(ghidra)
    assert any("0x412e848000000000" in h and "1000000" in h for h in hints), hints
    msgs = build_cleanup_messages(ghidra, firmware_mode=True)
    assert "0x412e848000000000" in msgs[1]["content"]
    assert "1000000" in msgs[1]["content"]


def test_fidelity_gate_catches_guessed_ieee754_float_and_passes_exact():
    ghidra = """
double func0(long param_1, long param_2) {
  return (double)NEON_fmadd((double)param_1, 0x412e848000000000, (double)param_2);
}
"""
    bad_cand = """
double func0(long sec, long usec) {
  return (double)sec * 554020.0 + (double)usec;
}
"""
    good_cand = """
double func0(long sec, long usec) {
  return (double)sec * 1000000.0 + (double)usec;
}
"""
    good_hex_cand = """
#include <stdint.h>
#include <string.h>
double func0(long sec, long usec) {
  uint64_t bits = 0x412e848000000000ULL;
  double scale;
  memcpy(&scale, &bits, sizeof(scale));
  return (double)sec * scale + (double)usec;
}
"""
    rep_bad = check_semantic_fidelity(bad_cand, ghidra)
    assert not rep_bad.passed
    assert any(v.code == "ieee754_const_mismatch" for v in rep_bad.hard_violations)

    rep_good = check_semantic_fidelity(good_cand, ghidra)
    assert rep_good.passed, rep_good.hard_violations

    rep_hex = check_semantic_fidelity(good_hex_cand, ghidra)
    assert rep_hex.passed, rep_hex.hard_violations


def test_fidelity_gate_hard_fails_invented_undefined_callee():
    ghidra = """
int func0(int param_1, int param_2) {
  int iVar1;
  iVar1 = FUN_00101f40(param_1, param_2);
  return iVar1;
}
"""
    bad_cand = """
extern int check_range(int x, int lo, int hi);
int func0(int a, int b) {
  if (!check_range(a, 0, 100)) return -1;
  return FUN_00101f40(a, b);
}
"""
    good_static_cand = """
static int check_range(int x, int lo, int hi) { return x >= lo && x <= hi; }
int func0(int a, int b) {
  if (!check_range(a, 0, 100)) return -1;
  return FUN_00101f40(a, b);
}
"""
    rep_bad = check_semantic_fidelity(bad_cand, ghidra)
    assert not rep_bad.passed
    assert any(v.code == "invented_callee" for v in rep_bad.hard_violations)

    rep_good = check_semantic_fidelity(good_static_cand, ghidra)
    assert rep_good.passed, rep_good.hard_violations


def test_fidelity_gate_flags_canary_goto_to_break_fallthrough():
    ghidra = """
int func0(int param_1, int param_2) {
  int iVar4;
  long local_18;
  local_18 = ___stack_chk_guard;
  iVar4 = param_2;
  while (0 < iVar4) {
    FUN_00101200(param_1, iVar4);
    iVar4 = iVar4 - 1;
    if (iVar4 == 0) goto LAB_00101838;
  }
  close(param_1);
LAB_00101838:
  if (local_18 == ___stack_chk_guard) {
    return 0;
  }
  __stack_chk_fail();
}
"""
    bad_cand = """
int func0(int fd, int remaining) {
  while (remaining > 0) {
    FUN_00101200(fd, remaining);
    remaining--;
    if (remaining == 0) break;
  }
  close(fd);
  return 0;
}
"""
    good_cand = """
int func0(int fd, int remaining) {
  while (remaining > 0) {
    FUN_00101200(fd, remaining);
    remaining--;
    if (remaining == 0) return 0;
  }
  close(fd);
  return 0;
}
"""
    rep_bad = check_semantic_fidelity(bad_cand, ghidra)
    assert any(v.code == "canary_goto_to_break" for v in rep_bad.soft_violations)

    rep_good = check_semantic_fidelity(good_cand, ghidra)
    assert not any(v.code == "canary_goto_to_break" for v in rep_good.soft_violations)


def test_v10_large_function_routing_and_prompt_invariants():
    r_15k = route_function_policy("x" * 15000, allow_v10_large_thinking=True)
    assert r_15k.mode == "conservative_thinking"
    assert r_15k.effort == pytest.approx(0.25)
    assert r_15k.max_tokens == 12288
    assert r_15k.conservative_mode is True

    r_25k = route_function_policy("x" * 25000, allow_v10_large_thinking=True)
    assert r_25k.mode == "fallback_ghidra"

    for prompt in (SYSTEM_PROMPT, SYSTEM_PROMPT_FIRMWARE, SYSTEM_PROMPT_CONSERVATIVE):
        assert "SBORROW" in prompt
        assert "break;" in prompt
        assert "IEEE-754" in prompt

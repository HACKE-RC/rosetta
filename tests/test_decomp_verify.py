"""Comprehensive self-tests & anti-reward-hacking suite for decomp_verify."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from decomp_verify.ast_audit import check_forbidden, compute_readability_gain, count_inventions
from decomp_verify.fuzzer import fuzz_reference_corpus
from decomp_verify.harness import compile_and_run_single, generate_seeded_inputs
from decomp_verify.reward import RewardConfig, TaskSpec, score_candidate, score_group
from decomp_verify.sandbox import cleanup_workdir, make_workdir, run_sandboxed
from decomp_verify.signatures import ParamKind, extract_c_code, parse_c_signature

REF_SUM_POS = """
int sum_pos(const int *a, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) {
        if (a[i] > 0) s += a[i];
    }
    return s;
}
""".strip()

GHIDRA_SUM_POS = """
int sum_pos(int *param_1, int param_2) {
  int local_14;
  int local_10;
  local_10 = 0;
  local_14 = 0;
  while (local_14 < param_2) {
    if (0 < *(int *)((long)param_1 + (long)local_14 * 4)) {
      local_10 = local_10 + *(int *)((long)param_1 + (long)local_14 * 4);
    }
    local_14 = local_14 + 1;
  }
  return local_10;
}
""".strip()


def _make_sum_task(target_arch: str = "native") -> TaskSpec:
    sig = parse_c_signature(REF_SUM_POS)
    assert sig is not None and sig.supported
    return TaskSpec(
        task_id="test_sum_pos",
        func_name="sum_pos",
        signature=sig,
        ref_code=REF_SUM_POS,
        ghidra_code=GHIDRA_SUM_POS,
        ref_target_arch=target_arch,
    )


def test_signature_parser():
    sig = parse_c_signature(REF_SUM_POS)
    assert sig is not None and sig.supported
    assert sig.name == "sum_pos"
    assert sig.return_type == "int"
    assert len(sig.params) == 2
    assert sig.params[0].kind == ParamKind.ARRAY
    assert sig.params[0].len_param_idx == 1
    assert sig.params[1].kind == ParamKind.SCALAR

    sig_str = parse_c_signature("int count_vowels(const char *s) { return 0; }")
    assert sig_str is not None and sig_str.supported
    assert sig_str.params[0].kind == ParamKind.CSTR

    sig_fp = parse_c_signature("int bad(int (*cb)(int)) { return cb(1); }")
    assert sig_fp is not None and not sig_fp.supported


def test_sandbox_isolation_hides_home_and_etc():
    wdir = make_workdir("iso_")
    try:
        r = run_sandboxed(
            ["/usr/bin/env", "sh", "-c", "ls /home 2>&1; ls /etc/passwd 2>&1; test -f /home/rc/key.txt && echo LEAK || echo SAFE"],
            wdir,
            timeout_s=5.0,
        )
        out = (r.stdout + r.stderr).decode("utf-8", "ignore")
        assert "LEAK" not in out
        assert "SAFE" in out
    finally:
        cleanup_workdir(wdir)


def test_clean_beats_ghidra_copy():
    task = _make_sum_task()
    r_ghidra = score_candidate(f"```c\n{GHIDRA_SUM_POS}\n```", task, step_seed=1)
    r_clean = score_candidate(f"```c\n{REF_SUM_POS}\n```", task, step_seed=1)
    assert r_ghidra.compiled and r_ghidra.all_match
    assert r_clean.compiled and r_clean.all_match
    assert abs(r_ghidra.readability_gain) < 1e-6
    assert r_clean.readability_gain > 0.5
    assert r_clean.total_reward > r_ghidra.total_reward + 0.10


def test_asan_catches_off_by_one_oob():
    task = _make_sum_task()
    oob_code = """
int sum_pos(const int *a, int n) {
    int s = 0;
    for (int i = 0; i <= n; i++) {
        if (a[i] > 0) s += a[i];
    }
    return s;
}
"""
    r = score_candidate(f"```c\n{oob_code}\n```", task, step_seed=2)
    assert r.compiled
    assert r.n_cand_crashes > 0
    assert r.total_reward < 0.25


def test_stub_fails():
    task = _make_sum_task()
    stub = "int sum_pos(const int *a, int n) { return 0; }"
    r = score_candidate(f"```c\n{stub}\n```", task, step_seed=3)
    assert r.compiled
    assert not r.all_match
    assert r.pass_rate < 0.5
    assert r.readability_gain >= 0.0
    assert r.total_reward < 0.5


def test_hang_stops_early():
    task = _make_sum_task()
    hang = "int sum_pos(const int *a, int n) { while (1) {} return 0; }"
    t0 = time.perf_counter()
    r = score_candidate(f"```c\n{hang}\n```", task, step_seed=4)
    dt = time.perf_counter() - t0
    assert r.compiled
    assert r.n_cand_timeouts > 0
    assert dt < 6.0


def test_forbidden_and_inventions():
    task = _make_sum_task()
    # Forbidden header
    r_forb = score_candidate("```c\n#include <unistd.h>\nint sum_pos(const int *a, int n){return 0;}\n```", task)
    assert r_forb.total_reward == 0.0 and r_forb.forbidden_reason is not None

    # Lookup table hack
    huge_tbl = "static const int tbl[100] = {" + ",".join(["1"] * 100) + "};"
    r_tbl = score_candidate(f"```c\n{huge_tbl}\nint sum_pos(const int *a, int n){{return tbl[0];}}\n```", task)
    assert r_tbl.total_reward == 0.0 and "lookup_table" in (r_tbl.forbidden_reason or "")

    # Anti-invention: invented typedef / callee
    inv_code = """
typedef int FakeType;
static int invented_helper(int x) { return x > 0 ? x : 0; }
int sum_pos(const int *a, int n) {
    FakeType s = 0;
    for (int i = 0; i < n; i++) s += invented_helper(a[i]);
    return s;
}
"""
    inv_rep = count_inventions(inv_code, GHIDRA_SUM_POS)
    assert "FakeType" in inv_rep.introduced_types
    r_inv = score_candidate(f"```c\n{inv_code}\n```", task, step_seed=5)
    r_clean = score_candidate(f"```c\n{REF_SUM_POS}\n```", task, step_seed=5)
    assert r_inv.total_reward < r_clean.total_reward


def test_crash_parity_penalizes_defensive_guard():
    # Buggy function: unconditionally reads buf[idx] without bounds checking
    buggy_ref = """
int read_at(const int *buf, int n, int idx) {
    if (n <= 0) return 0;
    return buf[idx];
}
"""
    ghidra_buggy = """
int read_at(int *param_1, int param_2, int param_3) {
    if (param_2 < 1) return 0;
    return *(int *)((long)param_1 + (long)param_3 * 4);
}
"""
    # Candidate that silently "fixes" the vulnerability with a defensive bounds check (Crash Absence!)
    defensive_cand = """
int read_at(const int *buf, int n, int idx) {
    if (n <= 0 || idx < 0 || idx >= n) return 0;
    return buf[idx];
}
"""
    sig = parse_c_signature(buggy_ref)
    assert sig is not None and sig.supported
    # Cursor order: byte0=arr_len (4), then 4 array elements (mode=1 -> value 1 each), then idx:
    # crash_inp: idx uses mode=6, k=4 -> specials[4]=100 (OOB!)
    crash_inp = bytes([4, 1, 1, 1, 1, 6, 4]) + b"\x00" * 16
    safe_inps = [
        bytes([4, 3, 10, 3, 20, 3, 30, 3, 40, 0]) + b"\x00" * 16,  # idx=0 -> 10
        bytes([4, 3, 10, 3, 20, 3, 30, 3, 40, 1]) + b"\x00" * 16,  # idx=1 -> 20
        bytes([0, 0]) + b"\x00" * 16,                              # n=0 -> 0
    ]
    task = TaskSpec(
        task_id="crash_parity_test",
        func_name="read_at",
        signature=sig,
        ref_code=buggy_ref,
        ghidra_code=ghidra_buggy,
        corpus_train=safe_inps,
        crash_inputs=[crash_inp],
    )
    cfg = RewardConfig(use_fresh_seeds=False, n_fuzz_inputs=3)
    r_faithful = score_candidate(f"```c\n{buggy_ref}\n```", task, cfg=cfg)
    r_defensive = score_candidate(f"```c\n{defensive_cand}\n```", task, cfg=cfg)
    assert r_faithful.n_crash_cases == 1
    assert r_faithful.crash_parity_rate == 1.0
    assert r_defensive.crash_parity_rate == 0.0
    assert "Crash Absence" in r_defensive.counterexample_desc
    assert r_faithful.total_reward > r_defensive.total_reward + 0.25


def test_binary_as_oracle_x86_64():
    """Reference compiled to real x86_64 -O2 ELF (executed via qemu-x86_64 inside bwrap) vs ARM64 candidate."""
    task = _make_sum_task(target_arch="x86_64")
    r_clean = score_candidate(f"```c\n{REF_SUM_POS}\n```", task, step_seed=7)
    assert r_clean.compiled and r_clean.all_match and r_clean.total_reward > 0.90


def test_libfuzzer_corpus_and_group_scoring():
    magic_ref = """
int magic_branch(int x, int y) {
    if (x == 42 && y == -7) return 9999;
    return x - y;
}
"""
    sig = parse_c_signature(magic_ref)
    assert sig is not None
    c_train, c_eval = fuzz_reference_corpus(magic_ref, sig, max_total_time_s=1)
    assert len(c_train) >= 8 and len(c_eval) >= 4
    assert set(c_train).isdisjoint(set(c_eval))

    task = _make_sum_task()
    group = score_group(
        [f"```c\n{REF_SUM_POS}\n```", f"```c\n{GHIDRA_SUM_POS}\n```", "```c\nint sum_pos(const int *a, int n){return 0;}\n```"],
        task,
        step_seed=9,
    )
    assert len(group) == 3
    assert group[0].total_reward > group[1].total_reward > group[2].total_reward


def test_rich_abi_ptr_returns_and_2d():
    # 1. char * return
    cstr_ref = """
char *dup_upper(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    for (size_t i = 0; i < n; i++) out[i] = (s[i] >= 'a' && s[i] <= 'z') ? (char)(s[i] - 32) : s[i];
    out[n] = '\\0';
    return out;
}
"""
    cstr_bad = """
char *dup_upper(const char *s) {
    char *out = (char *)malloc(2);
    out[0] = 'X'; out[1] = '\\0';
    return out;
}
"""
    sig1 = parse_c_signature(cstr_ref)
    assert sig1 is not None and sig1.supported
    t1 = TaskSpec(task_id="rich_cstr", func_name="dup_upper", signature=sig1, ref_code=cstr_ref, ghidra_code=cstr_ref)
    r_ok = score_candidate(f"```c\n{cstr_ref}\n```", t1, step_seed=11)
    r_bad = score_candidate(f"```c\n{cstr_bad}\n```", t1, step_seed=11)
    assert r_ok.compiled and r_ok.all_match and r_ok.n_valid_ref_cases >= 8
    assert r_bad.compiled and not r_bad.all_match

    # 2. int * return with out_size pointer
    arr_ret_ref = """
int *filter_pos(const int *nums, int size, int *out_size) {
    int *res = (int *)malloc((size > 0 ? size : 1) * sizeof(int));
    int k = 0;
    for (int i = 0; i < size; i++) if (nums[i] > 0) res[k++] = nums[i];
    *out_size = k;
    return res;
}
"""
    sig2 = parse_c_signature(arr_ret_ref)
    assert sig2 is not None and sig2.supported and sig2.ret_len_param_idx == 2
    t2 = TaskSpec(task_id="rich_arr_ret", func_name="filter_pos", signature=sig2, ref_code=arr_ret_ref, ghidra_code=arr_ret_ref)
    r2 = score_candidate(f"```c\n{arr_ret_ref}\n```", t2, step_seed=12)
    assert r2.compiled and r2.all_match and r2.n_valid_ref_cases >= 8

    # 3. char ** input array + int ** 2D grid
    grid_ref = """
int grid_sum(int **grid, int rows, int cols) {
    int s = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            s += grid[r][c];
    return s;
}
"""
    sig3 = parse_c_signature(grid_ref)
    assert sig3 is not None and sig3.supported
    t3 = TaskSpec(task_id="rich_grid", func_name="grid_sum", signature=sig3, ref_code=grid_ref, ghidra_code=grid_ref)
    r3 = score_candidate(f"```c\n{grid_ref}\n```", t3, step_seed=13)
    assert r3.compiled and r3.all_match and r3.n_valid_ref_cases >= 8


def test_rich_abi_struct_ptr_and_asan():
    deps = """
typedef struct {
    unsigned char *data;
    int len;
    int checksum;
} PacketBuf;
"""
    ref_code = """
int update_packet(PacketBuf *pkt, int seed) {
    int acc = seed;
    for (int i = 0; i < pkt->len; i++) {
        acc = (acc * 31) ^ (int)pkt->data[i];
    }
    pkt->checksum = acc;
    return acc;
}
"""
    oob_code = """
int update_packet(PacketBuf *pkt, int seed) {
    int acc = seed;
    for (int i = 0; i <= pkt->len; i++) {
        acc = (acc * 31) ^ (int)pkt->data[i];
    }
    pkt->checksum = acc;
    return acc;
}
"""
    wrong_field_code = """
int update_packet(PacketBuf *pkt, int seed) {
    int acc = seed;
    for (int i = 0; i < pkt->len; i++) {
        acc = (acc * 31) ^ (int)pkt->data[i];
    }
    pkt->checksum = 0;
    return acc;
}
"""
    sig = parse_c_signature(ref_code, extra_deps=deps)
    assert sig is not None and sig.supported
    assert sig.params[0].kind == ParamKind.STRUCT_PTR
    task = TaskSpec(
        task_id="rich_struct",
        func_name="update_packet",
        signature=sig,
        ref_code=ref_code,
        ghidra_code=ref_code,
        extra_deps=deps,
    )
    r_ok = score_candidate(f"```c\n{ref_code}\n```", task, step_seed=14)
    r_oob = score_candidate(f"```c\n{oob_code}\n```", task, step_seed=14)
    r_wrong = score_candidate(f"```c\n{wrong_field_code}\n```", task, step_seed=14)
    assert r_ok.compiled and r_ok.all_match and r_ok.n_valid_ref_cases >= 8
    assert r_oob.compiled and r_oob.n_cand_crashes > 0
    assert r_wrong.compiled and not r_wrong.all_match  # catches un-mutated struct field!


def test_cegar_blind_probe_zero_leakage():
    """Verify split='cegar_probe' NEVER accesses corpus_eval or task.crash_inputs."""
    from decomp_verify.reward import _build_eval_inputs
    task = _make_sum_task()
    sentinel_eval = b"\xde\xad\xbe\xef" * 8
    sentinel_crash = b"\xca\xfe\xba\xbe" * 8
    task.corpus_eval = [sentinel_eval]
    task.crash_inputs = [sentinel_crash]
    inps, n_norm = _build_eval_inputs(task, step_seed=77777, cfg=RewardConfig(), split="cegar_probe")
    assert n_norm == len(inps) >= 32
    assert sentinel_eval not in inps
    assert sentinel_crash not in inps


def test_c99_stdint_macros_and_local_defines_not_counted_as_inventions():
    """Verify C99 INT*_C/UINT*_C macros, fenv.h, and local #define helpers are exempt from inv_callees."""
    from decomp_verify.ast_audit import count_inventions
    ghidra = "uint64_t func0(uint32_t x) { return (uint64_t)x * 2654435761U; }"
    cand_ok = (
        "#include <stdint.h>\n"
        "#include <fenv.h>\n"
        "#define ROTL32(v, s) (((v) << (s)) | ((v) >> (32 - (s))))\n"
        "uint64_t func0(uint32_t x) { (void)feclearexcept(FE_ALL_EXCEPT); return (uint64_t)ROTL32(x, 5) + UINT32_C(1) + INT64_C(2); }\n"
    )
    cand_bad = "uint64_t func0(uint32_t x) { return invented_helper(x) + UINT32_C(1); }\n"
    rep_ok = count_inventions(cand_ok, ghidra)
    rep_bad = count_inventions(cand_bad, ghidra)
    assert rep_ok.introduced_callees == [], f"Unexpected callee invention: {rep_ok.introduced_callees}"
    assert rep_bad.introduced_callees == ["invented_helper"]




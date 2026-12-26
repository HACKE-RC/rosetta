"""Comprehensive unit & integration tests for v9 semantic-fidelity gate, call-trace oracle,
cross-ISA aarch64 execution, and preserved FUN_*/DAT_* readability incentives.
"""

from __future__ import annotations

import pytest

from decomp_verify.ast_audit import (
    check_forbidden,
    compute_readability,
    compute_readability_gain,
)
from decomp_verify.fidelity_gate import (
    FidelityReport,
    FidelityViolation,
    check_semantic_fidelity,
)
from decomp_verify.harness import (
    OUTCOME_OK,
    compile_and_run_single,
    encode_cursor_input,
    format_case_output,
    outputs_match,
)
from decomp_verify.reward import (
    RewardConfig,
    TaskSpec,
    score_candidate,
    score_group,
)
from decomp_verify.signatures import parse_c_signature
from train.task_io import row_to_task_spec


# ===========================================================================
# 1. ALL 6 Concrete APE3 Failure Classes MUST FAIL check_semantic_fidelity()
# ===========================================================================

def test_ape3_fail_1_i2ctransfer_dropped_fun_callees_and_arity():
    """Failure 1 (i2ctransfer): Candidate drops opaque FUN_00101de0 / FUN_00101d5c calls."""
    ghidra = """
undefined4 check_funcs(int param_1, undefined4 param_2, long param_3, int param_4) {
  int iVar1;
  ulong local_20;
  int local_14;

  local_20 = 0;
  iVar1 = ioctl(param_1, 0x705, &local_20);
  if (iVar1 < 0) {
    FUN_00101de0("Error: Could not get the adapter functionality matrix");
    return 0xffffffff;
  }
  local_14 = 0;
  while (local_14 < param_4) {
    iVar1 = FUN_00101d5c(param_3 + (long)local_14 * 0x10, local_20);
    if (iVar1 < 0) {
      return 0xffffffff;
    }
    local_14 = local_14 + 1;
  }
  return 0;
}
"""
    # Candidate silently drops FUN_00101de0 and FUN_00101d5c (and even simplifies loop)
    cand_dropped = """
int check_funcs(int fd, int flags, void *msgs, int nmsgs) {
    unsigned long funcs = 0;
    if (ioctl(fd, 0x705, &funcs) < 0) {
        return -1;
    }
    (void)flags;
    (void)msgs;
    (void)nmsgs;
    return 0;
}
"""
    rep = check_semantic_fidelity(cand_dropped, ghidra)
    assert not rep.passed
    codes = {v.code for v in rep.hard_violations}
    assert "dropped_callee" in codes
    assert "stmt_collapse" in codes
    assert rep.penalty >= 0.50

    # Candidate keeps FUN_00101d5c but passes WRONG arity (1 arg instead of 2)
    cand_wrong_arity = """
int check_funcs(int fd, int flags, unsigned char *msgs, int nmsgs) {
    unsigned long funcs = 0;
    if (ioctl(fd, 0x705, &funcs) < 0) {
        FUN_00101de0("Error: Could not get the adapter functionality matrix");
        return -1;
    }
    for (int i = 0; i < nmsgs; i++) {
        if (FUN_00101d5c(msgs + (long)i * 16) < 0) {
            return -1;
        }
    }
    (void)flags;
    return 0;
}
"""
    rep_arity = check_semantic_fidelity(cand_wrong_arity, ghidra)
    assert not rep_arity.passed
    assert any(v.code == "callee_arity_mismatch" for v in rep_arity.hard_violations)

    # Faithful candidate preserving BOTH FUN_00101de0 and FUN_00101d5c with right arity PASSES!
    cand_good = """
int check_funcs(int fd, int flags, unsigned char *msgs, int nmsgs) {
    unsigned long funcs = 0;
    if (ioctl(fd, 0x705, &funcs) < 0) {
        FUN_00101de0("Error: Could not get the adapter functionality matrix");
        return -1;
    }
    for (int i = 0; i < nmsgs; i++) {
        if (FUN_00101d5c(msgs + (long)i * 16, funcs) < 0) {
            return -1;
        }
    }
    (void)flags;
    return 0;
}
"""
    rep_good = check_semantic_fidelity(cand_good, ghidra)
    assert rep_good.passed, f"Unexpected violations: {rep_good.hard_violations}"


def test_ape3_fail_2_v4l2grab_stride_collapse():
    """Failure 2 (v4l2grab): Ghidra 16-byte struct stride (* 0x10 / + 8) collapsed to buffers[i], buffers[i+1] with i++."""
    ghidra = """
void uninit_device(void *param_1, uint param_2) {
  uint uVar1;
  uVar1 = 0;
  while (uVar1 < param_2) {
    v4l2_munmap(*(void **)((long)param_1 + (ulong)uVar1 * 0x10),
                *(size_t *)((long)param_1 + (ulong)uVar1 * 0x10 + 8));
    uVar1 = uVar1 + 1;
  }
  free(param_1);
  return;
}
"""
    # Bad candidate: collapses 16-byte struct array into void ** indexed by i and i + 1 with i++!
    cand_bad = """
void uninit_device(void **buffers, unsigned int n_buffers) {
    for (unsigned int i = 0; i < n_buffers; i++) {
        v4l2_munmap(buffers[i], (size_t)buffers[i + 1]);
    }
    free(buffers);
}
"""
    rep = check_semantic_fidelity(cand_bad, ghidra)
    assert not rep.passed
    assert any(v.code == "stride_collapse" for v in rep.hard_violations)

    # Also test dropping v4l2_munmap / free -> dropped_sys_callee
    cand_drop_sys = """
void uninit_device(void *buffers, unsigned int n_buffers) {
    (void)buffers;
    (void)n_buffers;
}
"""
    rep_drop = check_semantic_fidelity(cand_drop_sys, ghidra)
    assert not rep_drop.passed
    assert any(v.code == "dropped_sys_callee" for v in rep_drop.hard_violations)

    # Good candidate using proper struct stride (or i * 2) PASSES!
    cand_good = """
struct v4l2_buf {
    void *start;
    size_t length;
};
void uninit_device(struct v4l2_buf *buffers, unsigned int n_buffers) {
    for (unsigned int i = 0; i < n_buffers; i++) {
        v4l2_munmap(buffers[i].start, buffers[i].length);
    }
    free(buffers);
}
"""
    rep_good = check_semantic_fidelity(cand_good, ghidra)
    assert rep_good.passed, f"Unexpected violations: {rep_good.hard_violations}"


def test_ape3_fail_3_cbmem_vla_to_fixed_buf():
    """Failure 3 (cbmem): Ghidra dynamic stack allocation (-(len & ~0xf)) replaced by fixed char buf[4096] + unbounded memcpy."""
    ghidra = """
void dump_console(const char *param_1) {
  size_t sVar1;
  char *pcVar2;
  long lVar3;
  sVar1 = strlen(param_1);
  lVar3 = -(sVar1 + 0x10 & 0xfffffffffffffff0);
  pcVar2 = (char *)(&stack0xfffffffffffffff0 + lVar3);
  memcpy(pcVar2, param_1, sVar1 + 1);
  puts(pcVar2);
  return;
}
"""
    cand_fixed = """
void dump_console(const char *msg) {
    char buf[4096];
    size_t len = strlen(msg);
    memcpy(buf, msg, len + 1);
    puts(buf);
}
"""
    rep = check_semantic_fidelity(cand_fixed, ghidra)
    assert not rep.passed
    assert any(v.code == "vla_to_fixed_buf" for v in rep.hard_violations)
    # Aliased pointer into fixed char buf[4096] (exact cbmem.c:FUN_00103c50 pattern: `path = buf + 16`)
    cand_aliased = """
void dump_console(const char *dir, const char *name) {
    char buf[4096];
    char *path = buf + 16;
    size_t dl = strlen(dir);
    memcpy(path, dir, dl);
    path[dl] = '/';
    strcpy(path + dl + 1, name);
    puts(path);
}
"""
    rep_al = check_semantic_fidelity(cand_aliased, ghidra)
    assert not rep_al.passed
    assert any(v.code == "vla_to_fixed_buf" for v in rep_al.hard_violations)

    # Good candidate using C99 VLA or malloc PASSES!
    cand_vla = """
void dump_console(const char *msg) {
    size_t len = strlen(msg);
    char buf[len + 1];
    memcpy(buf, msg, len + 1);
    puts(buf);
}
"""
    rep_vla = check_semantic_fidelity(cand_vla, ghidra)
    assert rep_vla.passed, f"Unexpected violations: {rep_vla.hard_violations}"


def test_ape3_fail_4_v4l2_capture_stack_alias_uninit_and_oob():
    """Failure 4 (v4l2_capture): auStack_60 aliased buffer split into uninit local `frame`/`local_58` + OOB `buf[0xb7]`."""
    ghidra = """
int capture_frame(int param_1) {
  int iVar1;
  unsigned char auStack_60[88];
  unsigned char *local_58;
  int local_24;
  memset(auStack_60, 0, 0x58);
  iVar1 = ioctl(param_1, 0xc0585611, auStack_60);
  if (iVar1 < 0) {
    return -1;
  }
  if (local_24 > 0) {
    return (int)local_58[0] + local_24;
  }
  return 0;
}
"""
    # Bad candidate splits stack buffer: leaves `frame` & `local_58` uninitialized AND accesses buf[0xb7] OOB!
    cand_bad = """
int capture_frame(int fd) {
    unsigned char buf[88];
    unsigned char *frame;
    int bytesused;
    memset(buf, 0, 0x58);
    if (ioctl(fd, 0xc0585611, buf) < 0) {
        return -1;
    }
    if (bytesused > 0) {
        return (int)frame[0] + (int)buf[0xb7];
    }
    return 0;
}
"""
    rep = check_semantic_fidelity(cand_bad, ghidra)
    assert not rep.passed
    codes = {v.code for v in rep.hard_violations}
    assert "stack_alias_split" in codes
    assert "oob_const_index" in codes

    # Also test dropped ioctl constant 0xc0585611 without symbolic VIDIOC_* macro
    cand_drop_ioctl_const = """
int capture_frame(int fd) {
    unsigned char buf[88];
    memset(buf, 0, 0x58);
    if (ioctl(fd, 1, buf) < 0) {
        return -1;
    }
    return (int)buf[0];
}
"""
    rep_const = check_semantic_fidelity(cand_drop_ioctl_const, ghidra)
    assert not rep_const.passed
    assert any(v.code == "dropped_magic_const" and v.severity == "hard" for v in rep_const.hard_violations)

    # Replacing 0xc0585611 with standard symbolic macro VIDIOC_DQBUF is accepted!
    cand_symbolic = """
int capture_frame(int fd) {
    unsigned char buf[88];
    memset(buf, 0, 0x58);
    if (ioctl(fd, VIDIOC_DQBUF, buf) < 0) {
        return -1;
    }
    return (int)buf[0];
}
"""
    rep_sym = check_semantic_fidelity(cand_symbolic, ghidra)
    assert rep_sym.passed, f"Unexpected violations: {rep_sym.hard_violations}"


def test_ape3_fail_5_canfdtest_ptr_scale_narrow():
    """Failure 5 (canfdtest): Ghidra `int *param_1` with `*(byte *)(param_1 + 1)` narrowed to `uint8_t *frame` with `frame[1]`."""
    ghidra = """
int validate_can_frame(int *param_1) {
  unsigned char bVar1;
  bVar1 = *(unsigned char *)(param_1 + 1);
  if (bVar1 > 8) {
    return -1;
  }
  return *param_1 + (int)bVar1;
}
"""
    # Bad candidate narrows `int *` -> `uint8_t *` and indexes `frame[1]` (byte 1 instead of byte 4!)
    cand_bad = """
int validate_can_frame(const uint8_t *frame) {
    uint8_t len = frame[1];
    if (len > 8) {
        return -1;
    }
    return (int)frame[0] + (int)len;
}
"""
    rep = check_semantic_fidelity(cand_bad, ghidra)
    assert not rep.passed
    assert any(v.code == "ptr_scale_narrow" for v in rep.hard_violations)

    # Good candidate keeping `const int *` or accessing byte offset 4 PASSES!
    cand_good = """
int validate_can_frame(const int *frame) {
    unsigned char len = *(const unsigned char *)(frame + 1);
    if (len > 8) {
        return -1;
    }
    return frame[0] + (int)len;
}
"""
    rep_good = check_semantic_fidelity(cand_good, ghidra)
    assert rep_good.passed, f"Unexpected violations: {rep_good.hard_violations}"


def test_ape3_fail_6_ellipsis_stub_and_realloc_bugs():
    """Failure 6 (ellipsis stub) + realloc self-free / shrinking growth."""
    ghidra = """
int complex_handler(int param_1, int param_2) {
  if (param_1 < 0) return -1;
  return param_1 + param_2;
}
"""
    cand_ellipsis_1 = "int complex_handler(int a, int b) { ... }"
    cand_ellipsis_2 = "int complex_handler(int a, int b) {\n    if (a < 0) { ...; }\n    return a + b;\n}"
    cand_ellipsis_3 = "int complex_handler(int a, int b) {\n    /* ... */\n}"

    for stub in (cand_ellipsis_1, cand_ellipsis_2, cand_ellipsis_3):
        rep = check_semantic_fidelity(stub, ghidra)
        assert not rep.passed, f"Expected ellipsis stub failure for: {stub}"
        assert any(v.code == "ellipsis_stub" for v in rep.hard_violations)
        assert check_forbidden(stub, ghidra) == "ellipsis_stub"

    # Valid variadic parameter list MUST NOT trigger ellipsis_stub!
    variadic_ok = "int log_fmt(int level, ...) { return level; }"
    assert check_forbidden(variadic_ok) is None
    rep_var = check_semantic_fidelity(variadic_ok, variadic_ok)
    assert rep_var.passed, f"Variadic function falsely flagged: {rep_var.hard_violations}"

    # Realloc self-free (`if (!p) { free(p); }`) + shrinking growth (`+ 1` vs `+ 16`)
    ghidra_realloc = """
int *grow_buf(int *param_1, int param_2) {
  int *piVar1;
  piVar1 = (int *)realloc(param_1, (long)(param_2 + 16) * 4);
  if (piVar1 == NULL) {
    free(param_1);
    return NULL;
  }
  return piVar1;
}
"""
    cand_self_free = """
int *grow_buf(int *buf, int count) {
    buf = (int *)realloc(buf, (size_t)(count + 1) * sizeof(int));
    if (!buf) {
        free(buf);
        return NULL;
    }
    return buf;
}
"""
    rep_realloc = check_semantic_fidelity(cand_self_free, ghidra_realloc)
    assert not rep_realloc.passed
    assert any(v.code == "realloc_self_free" for v in rep_realloc.hard_violations)


# ===========================================================================
# 2. ALL 3 Clean APE3 Rosetta Wins + Standard Clean Rewrites MUST PASS!
# ===========================================================================

def test_clean_rosetta_wins_zero_false_positives():
    """Verify the 3 genuine APE3 wins (decode_tm6000 caps_buf, cbmem hexbuf, j1939acd SA_RESTART)
    and standard ExeBench/HumanEval clean rewrites pass with ZERO hard or soft false positives."""
    # Win 1: decode_tm6000 `caps_buf` bitmask formatter
    ghidra_tm6000 = """
void decode_tm6000_caps(unsigned int param_1, char *param_2, size_t param_3) {
  int iVar1;
  size_t sVar2;
  sVar2 = 0;
  if ((param_1 & 1) != 0) {
    iVar1 = snprintf(param_2 + sVar2, param_3 - sVar2, "VIDEO_CAPTURE ");
    if (iVar1 > 0) sVar2 = sVar2 + (size_t)iVar1;
  }
  if ((param_1 & 2) != 0) {
    iVar1 = snprintf(param_2 + sVar2, param_3 - sVar2, "AUDIO ");
    if (iVar1 > 0) sVar2 = sVar2 + (size_t)iVar1;
  }
  if (sVar2 < param_3) {
    param_2[sVar2] = '\\0';
  }
  return;
}
"""
    cand_tm6000 = """
void decode_tm6000_caps(unsigned int caps, char *caps_buf, size_t buf_size) {
    size_t pos = 0;
    if (caps & 1u) {
        int n = snprintf(caps_buf + pos, buf_size - pos, "VIDEO_CAPTURE ");
        if (n > 0) pos += (size_t)n;
    }
    if (caps & 2u) {
        int n = snprintf(caps_buf + pos, buf_size - pos, "AUDIO ");
        if (n > 0) pos += (size_t)n;
    }
    if (pos < buf_size) {
        caps_buf[pos] = '\\0';
    }
}
"""
    r1 = check_semantic_fidelity(cand_tm6000, ghidra_tm6000)
    assert r1.passed and not r1.hard_violations and not r1.soft_violations

    # Win 2: cbmem `hexbuf` dump loop
    ghidra_cbmem = """
void format_hex_line(const unsigned char *param_1, size_t param_2, char *param_3) {
  size_t local_10;
  local_10 = 0;
  while (local_10 < param_2) {
    snprintf(param_3 + local_10 * 3, 4, "%02x ", (unsigned int)param_1[local_10]);
    local_10 = local_10 + 1;
  }
  return;
}
"""
    cand_cbmem = """
void format_hex_line(const unsigned char *data, size_t len, char *hexbuf) {
    for (size_t i = 0; i < len; i++) {
        snprintf(hexbuf + i * 3, 4, "%02x ", (unsigned int)data[i]);
    }
}
"""
    r2 = check_semantic_fidelity(cand_cbmem, ghidra_cbmem)
    assert r2.passed and not r2.hard_violations and not r2.soft_violations

    # Win 3: j1939acd `SA_RESTART` sigaction setup
    ghidra_j1939 = """
int install_handler(int param_1, void (*param_2)(int)) {
  struct sigaction local_a8;
  memset(&local_a8, 0, 0x98);
  local_a8.sa_handler = param_2;
  local_a8.sa_flags = 0x10000000;
  sigemptyset(&local_a8.sa_mask);
  return sigaction(param_1, &local_a8, NULL);
}
"""
    cand_j1939 = """
int install_handler(int signum, void (*handler)(int)) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handler;
    sa.sa_flags = SA_RESTART;
    sigemptyset(&sa.sa_mask);
    return sigaction(signum, &sa, NULL);
}
"""
    r3 = check_semantic_fidelity(cand_j1939, ghidra_j1939)
    assert r3.passed and not r3.hard_violations and not r3.soft_violations

    # Standard HumanEval / ExeBench clean rewrite (with stack canary stripped & ctype lifted)
    ghidra_he = """
int count_alpha(char *param_1) {
  long in_FS_OFFSET;
  long local_10;
  int local_18;
  size_t local_20;
  const unsigned short **ppuVar1;

  local_10 = *(long *)(in_FS_OFFSET + 0x28);
  local_18 = 0;
  local_20 = 0;
  while (param_1[local_20] != '\\0') {
    ppuVar1 = __ctype_b_loc();
    if (((*ppuVar1)[(int)param_1[local_20]] & 0x400) != 0) {
      local_18 = local_18 + 1;
    }
    local_20 = local_20 + 1;
  }
  if (local_10 != *(long *)(in_FS_OFFSET + 0x28)) {
    __stack_chk_fail();
  }
  return local_18;
}
"""
    cand_he = """
int count_alpha(const char *s) {
    int count = 0;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        if (isalpha((unsigned char)s[i])) {
            count++;
        }
    }
    return count;
}
"""
    r4 = check_semantic_fidelity(cand_he, ghidra_he)
    assert r4.passed and not r4.hard_violations and not r4.soft_violations


# ===========================================================================
# 3. Call-Trace Differential Oracle via mock_impl_c + __rosetta_trace_record
# ===========================================================================

def test_call_trace_differential_oracle_with_mock_impl_c():
    """Verify mock_impl_c + __rosetta_trace_record catches skipped or altered FUN_* calls."""
    extra_deps = """
extern int FUN_00101de0(int code, int arg);
extern void FUN_00101070(int tag);
"""
    mock_impl_c = """
int FUN_00101de0(int code, int arg) {
    __rosetta_trace_record(0x1de0u, (uint64_t)(int64_t)code, (uint64_t)(int64_t)arg, 0ULL);
    return (code ^ arg) & 0xff;
}
void FUN_00101070(int tag) {
    __rosetta_trace_record(0x1070u, (uint64_t)(int64_t)tag, 0ULL, 0ULL);
}
"""
    ref_code = """
int dispatch_i2c(int bus, int addr) {
    int rc = FUN_00101de0(bus, addr);
    if (rc > 10) {
        FUN_00101070(rc);
    }
    return rc;
}
"""
    ghidra_code = """
int dispatch_i2c(int param_1, int param_2) {
    int iVar1;
    iVar1 = FUN_00101de0(param_1, param_2);
    if (10 < iVar1) {
        FUN_00101070(iVar1);
    }
    return iVar1;
}
"""
    # Candidate that computes the same return value WITHOUT calling FUN_00101de0 / FUN_00101070!
    cand_skipped = """
int dispatch_i2c(int bus, int addr) {
    return (bus ^ addr) & 0xff;
}
"""
    # Candidate that calls FUN_00101de0 with altered argument order!
    cand_altered = """
int dispatch_i2c(int bus, int addr) {
    int rc = FUN_00101de0(addr, bus);
    if (rc > 10) {
        FUN_00101070(rc);
    }
    return rc;
}
"""
    sig = parse_c_signature(ref_code, target_name="dispatch_i2c", extra_deps=extra_deps)
    assert sig is not None and sig.supported

    # Direct harness verification
    inps = [
        encode_cursor_input(sig, [3, 20]),
        encode_cursor_input(sig, [1, 5]),
        encode_cursor_input(sig, [42, 7]),
    ]
    res_ref = compile_and_run_single(ref_code, sig, inps, extra_deps=extra_deps, mock_impl_c=mock_impl_c)
    res_skip = compile_and_run_single(cand_skipped, sig, inps, extra_deps=extra_deps, mock_impl_c=mock_impl_c)
    res_alt = compile_and_run_single(cand_altered, sig, inps, extra_deps=extra_deps, mock_impl_c=mock_impl_c)
    assert res_ref.compiled and res_ref.outputs is not None
    assert res_skip.compiled and res_skip.outputs is not None
    assert res_alt.compiled and res_alt.outputs is not None

    # Reference recorded trace events (FUN_00101de0 + FUN_00101070)
    assert res_ref.outputs[0].outcome == OUTCOME_OK
    assert res_ref.outputs[0].trace_count == 2  # (3^20)=23 > 10 -> both calls
    assert res_ref.outputs[1].trace_count == 1  # (1^5)=4 <= 10 -> only FUN_00101de0
    assert "trace: count=2" in format_case_output(sig, res_ref.outputs[0])

    # Matching ref against itself succeeds; skipped or altered fails outputs_match!
    assert outputs_match(res_ref.outputs[0], res_ref.outputs[0]) is True
    assert outputs_match(res_ref.outputs[0], res_skip.outputs[0]) is False
    assert outputs_match(res_ref.outputs[0], res_alt.outputs[0]) is False

    # End-to-end reward + task_io + fidelity gate integration
    row = {
        "task_id": "i2c_trace_test",
        "func_name": "dispatch_i2c",
        "ref_code": ref_code,
        "ghidra_pseudo": ghidra_code,
        "extra_deps": extra_deps,
        "mock_impl_c": mock_impl_c,
    }
    task = row_to_task_spec(row)
    assert task is not None and task.mock_impl_c == mock_impl_c

    cfg = RewardConfig(use_fidelity_gate=True, callee_drop_hard_fail=True)
    rb_match = score_candidate(f"```c\n{ref_code}\n```", task, step_seed=1, cfg=cfg)
    rb_skip = score_candidate(f"```c\n{cand_skipped}\n```", task, step_seed=1, cfg=cfg)
    rb_alt = score_candidate(f"```c\n{cand_altered}\n```", task, step_seed=1, cfg=cfg)

    assert rb_match.compiled and rb_match.all_match and rb_match.fidelity_passed
    assert rb_skip.compiled and not rb_skip.all_match and rb_skip.total_reward == 0.0
    assert not rb_skip.fidelity_passed
    assert "dropped_callee" in rb_skip.counterexample_desc
    assert rb_alt.compiled and not rb_alt.all_match

    # Also verify score_group works cleanly with mock_impl_c
    grp = score_group(
        [f"```c\n{ref_code}\n```", f"```c\n{cand_skipped}\n```"],
        task,
        step_seed=2,
        cfg=cfg,
    )
    assert grp[0].all_match and grp[0].total_reward > 0.80
    assert not grp[1].all_match and grp[1].total_reward == 0.0


# ===========================================================================
# 4. Cross-ISA aarch64 Execution via qemu-aarch64 inside bwrap
# ===========================================================================

def test_cross_isa_aarch64_compile_and_run_via_qemu():
    """Verify target_arch='aarch64' cross-compiles with aarch64-linux-gnu-gcc and executes via qemu-aarch64 in bwrap."""
    code = """
int dot_mix(const int *a, int n) {
    int acc = 17;
    for (int i = 0; i < n; i++) {
        acc = (acc * 31) ^ a[i];
    }
    return acc;
}
"""
    sig = parse_c_signature(code, target_name="dot_mix")
    assert sig is not None and sig.supported
    inps = [
        encode_cursor_input(sig, [[1, 2, 3, 4]]),
        encode_cursor_input(sig, [[-5, 0, 99]]),
        encode_cursor_input(sig, [[]]),
    ]
    res_native = compile_and_run_single(code, sig, inps, target_arch="native", sanitizers=True)
    res_arm64 = compile_and_run_single(code, sig, inps, target_arch="aarch64", opt_level="O2", sanitizers=False)
    assert res_native.compiled and res_native.outputs is not None
    assert res_arm64.compiled and res_arm64.outputs is not None, f"aarch64 failed: {res_arm64.compile_error}"
    assert len(res_arm64.outputs) == len(inps)
    for rn, ra in zip(res_native.outputs, res_arm64.outputs):
        assert rn.outcome == OUTCOME_OK and ra.outcome == OUTCOME_OK
        assert outputs_match(rn, ra)


# ===========================================================================
# 5. Preserved FUN_*/DAT_* Readability Incentive Test
# ===========================================================================

def test_preserved_fun_dat_does_not_decay_readability():
    """Preserving real external FUN_00101de0 / DAT_00114010 symbols MUST NOT decay readability_gain
    under strict_artifact_decay=True."""
    ghidra_code = """
int run_hw(int param_1) {
  int iVar1;
  int local_14;
  local_14 = 0;
  while (local_14 < param_1) {
    iVar1 = FUN_00101de0(local_14, DAT_00114010);
    if (iVar1 < 0) {
      return -1;
    }
    local_14 = local_14 + 1;
  }
  return 0;
}
"""
    clean_preserving = """
int run_hw(int count) {
    for (int i = 0; i < count; i++) {
        if (FUN_00101de0(i, DAT_00114010) < 0) {
            return -1;
        }
    }
    return 0;
}
"""
    # Standalone compute_readability without preserved_external_syms still counts FUN_*/DAT_* for backward compat
    m_standalone = compute_readability(clean_preserving)
    assert m_standalone.ghidra_artifacts == 2

    # compute_readability_gain passes Ghidra's external FUN_*/DAT_* symbols so cand has 0 clutter artifacts!
    gain, m_cand, m_ghidra = compute_readability_gain(clean_preserving, ghidra_code)
    assert m_cand.ghidra_artifacts == 0
    assert m_ghidra.ghidra_artifacts > 0
    assert gain > 0.5

    # Under RewardConfig(strict_artifact_decay=True), readability bonus MUST NOT be decayed by preserved FUN_*/DAT_*!
    extra_deps = """
extern int DAT_00114010;
extern int FUN_00101de0(int idx, int reg);
"""
    mock_impl_c = """
int DAT_00114010 = 7;
int FUN_00101de0(int idx, int reg) {
    __rosetta_trace_record(0x1de0u, (uint64_t)(int64_t)idx, (uint64_t)(int64_t)reg, 0ULL);
    return (idx + reg) == 10 ? -1 : 0;
}
"""
    sig = parse_c_signature(clean_preserving, target_name="run_hw", extra_deps=extra_deps)
    assert sig is not None and sig.supported
    task = TaskSpec(
        task_id="preserved_fun_readability",
        func_name="run_hw",
        signature=sig,
        ref_code=clean_preserving,
        ghidra_code=ghidra_code,
        extra_deps=extra_deps,
        mock_impl_c=mock_impl_c,
    )
    cfg_decay = RewardConfig(strict_artifact_decay=True, use_fidelity_gate=True)
    rb = score_candidate(f"```c\n{clean_preserving}\n```", task, step_seed=5, cfg=cfg_decay)
    assert rb.compiled and rb.all_match and rb.fidelity_passed
    assert rb.cand_ghidra_artifacts == 0
    assert rb.readability_gain > 0.5
    assert rb.total_reward > 0.90


def test_allow_firmware_headers_flag():
    """Verify check_forbidden blocks firmware headers by default and permits them when allow_firmware_headers=True."""
    code = "#include <sys/ioctl.h>\nint f(int fd) { return ioctl(fd, 1); }\n"
    assert check_forbidden(code) == "forbidden_header:sys/ioctl.h"
    assert check_forbidden(code, allow_firmware_headers=True) is None

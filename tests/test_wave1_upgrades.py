"""Comprehensive Wave-1 upgrade unit & integration test suite for decomp_verify and train.prompts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decomp_verify.ast_audit import check_forbidden, count_inventions
from decomp_verify.harness import (
    OUTCOME_OK,
    compile_and_run_single,
    decode_cursor_input,
    encode_cursor_input,
    format_case_output,
    generate_seeded_inputs,
    outputs_match,
)
from decomp_verify.reward import (
    RewardConfig,
    TaskSpec,
    _build_eval_inputs,
    extract_binary_dictionary,
    score_candidate,
    score_candidate_nosig_binary_only,
    score_group,
)
from decomp_verify.signatures import (
    ParamKind,
    ReturnKind,
    extract_c_code,
    is_truncated_c,
    parse_c_signature,
)
from train.prompts import SYSTEM_PROMPT, build_cleanup_messages

HUMANEVAL_FULLABI = REPO_ROOT / "datasets_built" / "eval_humaneval_fullabi.jsonl"


def _load_humaneval_by_id() -> dict[str, dict]:
    with HUMANEVAL_FULLABI.open("r", encoding="utf-8") as f:
        return {r["task_id"]: r for r in (json.loads(ln) for ln in f if ln.strip())}


# ---------------------------------------------------------------------------
# 1. Code Extraction & Truncation Detection
# ---------------------------------------------------------------------------

def test_extract_c_code_fences_thinking_and_ranking():
    # Unclosed ```c fence (truncated output hitting max_tokens)
    unclosed = "Sure, here is the C code:\n```c\nint func0(int x) {\n    int y = x + 1;\n    return y;"
    code = extract_c_code(unclosed, target_name="func0")
    assert "```" not in code
    assert code.startswith("int func0(int x)")
    assert is_truncated_c(code) is True

    # Closed thinking + unclosed thinking
    with_think = "<think>let me analyze</think>\n```c\nint func0(int x) { return x * 2; }\n```"
    assert extract_c_code(with_think, target_name="func0") == "int func0(int x) { return x * 2; }"
    assert is_truncated_c(extract_c_code(with_think)) is False

    unclosed_think = "<think>still thinking without end... int fake() { return 0; }"
    assert extract_c_code(unclosed_think) == ""

    unclosed_reasoning = "<reasoning>truncated mid thought"
    assert extract_c_code(unclosed_reasoning) == ""

    # Inkling content_thinking / content_text markers
    inkling = "<|content_thinking|>scratch<|content_text|>```c\nint func0(int a) { return a; }\n```"
    assert extract_c_code(inkling, target_name="func0") == "int func0(int a) { return a; }"
    assert extract_c_code("<|content_thinking|>cut off before text") == ""

    # Multi-block ranking: prefer target_name + valid function over declaration or broken snippet
    multi = (
        "Prototype:\n```c\nint func0(int x);\n```\n"
        "Helper:\n```c\nint other(int x) { return x + 1; }\n```\n"
        "Target:\n```c\nint func0(int x) { return x + 2; }\n```\n"
        "Broken:\n```c\nint func0(int x) { return x +\n```"
    )
    picked = extract_c_code(multi, target_name="func0")
    assert picked == "int func0(int x) { return x + 2; }"
    assert "```" not in picked

    # Tie-break equal-quality blocks by later block
    tie = "```c\nint func0(int x) { return x + 1; }\n```\nRevised:\n```c\nint func0(int x) { return x + 2; }\n```"
    assert extract_c_code(tie, target_name="func0") == "int func0(int x) { return x + 2; }"

    # Bare fences must never leak
    assert "```" not in extract_c_code("```c\n```")
    assert extract_c_code("```c\n") == ""


def test_is_truncated_c():
    assert is_truncated_c("") is False
    assert is_truncated_c("int f(int x) { return x + 1; }") is False
    assert is_truncated_c("int f(int x) {\n  if (x > 0) {\n    return x;\n  }\n  return -x;") is True
    assert is_truncated_c("int f(int x") is True
    assert is_truncated_c("int f(int x) { return x +") is True
    # Syntax error in the middle of a closed function is not EOF truncation
    assert is_truncated_c("int f(int x) { int y = @; return x; }") is False


# ---------------------------------------------------------------------------
# 2. Signature Parser: Zero Bogus (void) & 656/656 HumanEval Full-ABI Coverage
# ---------------------------------------------------------------------------

def test_parse_c_signature_never_fabricates_void_on_unsupported():
    cases = [
        ("int bad(int (*cb)(int)) { return cb(1); }", "cb"),
        ("int varfn(int a, ...) { return a; }", "..."),
        ("struct Unknown *make_obj(int x, double y) { return 0; }", "double y"),
        ("int ***deep(int ***p, int n) { return p; }", "int n"),
        ("static inline int (*ret_fp(int a, int b))(int) { return 0; }", "int b"),
    ]
    for code, expected_substr in cases:
        sig = parse_c_signature(code)
        assert sig is not None
        assert not sig.supported
        proto = sig.c_prototype("target_fn")
        assert "(void)" not in proto, f"Fabricated (void) in: {proto}"
        assert "target_fn" in proto
        assert expected_substr in proto


def test_humaneval_fullabi_656_of_656_supported_and_zero_void():
    rows_by_id = _load_humaneval_by_id()
    assert len(rows_by_id) == 656
    unsupported = []
    void_protos = []
    for tid, row in rows_by_id.items():
        sig = parse_c_signature(
            row["ref_code"],
            target_name=row["func_name"],
            extra_deps=row.get("extra_deps", ""),
        )
        if sig is None or not sig.supported:
            unsupported.append((tid, None if sig is None else sig.unsupported_reason))
        else:
            proto = sig.c_prototype(row["func_name"])
            if "(void)" in proto:
                void_protos.append((tid, proto))
    assert unsupported == [], f"Unsupported rows ({len(unsupported)}): {unsupported[:10]}"
    assert void_protos == [], f"Bogus (void) prototypes ({len(void_protos)}): {void_protos[:10]}"


# ---------------------------------------------------------------------------
# 3. End-to-End Compile+Run on All 11 Newly Supported / Fixed HumanEval ABIs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "base_id",
    [
        "he_692",   # int *func0(int *numbers, int size) - SCALAR_ARRAY_HEAP
        "he_1056",  # int *func0(int n) - SCALAR_ARRAY_HEAP + bounded [0..24]
        "he_1084",  # int *func0(int n) -> malloc(2*sizeof(int)) - SCALAR_ARRAY_HEAP + bounded [0..24]
        "he_1176",  # int *func0(int n) -> malloc((n+1)*sizeof(int)) - SCALAR_ARRAY_HEAP + bounded [0..24]
        "he_980",   # char **func0(float *grades, int size) - CSTR_ARRAY_HEAP
        "he_952",   # char **func0(char **arr1, int n1, char **arr2, int n2) - CSTR_ARRAY_HEAP (ptr identity)
        "he_1036",  # int func0(char *dict[][2], int size) - CSTR_PAIR_ARRAY
        "he_1004",  # int **func0(int **lst, int lst_size, int *row_sizes, int x, int *return_size) - JAGGED_2D + SCALAR_2D_ARRAY
        "he_688",   # void func0(int *numbers, int size, int *result) - OUT_BUF_ARRAY linked
        "he_1100",  # void func0(const char *test, int *freq, int *max_count, char *letters) - fixed_len=64 + is_out_cstr
        "he_1308",  # void func0(int a, int b, int *out, int *size) - OUT_BUF_ARRAY + OUT_PTR size
    ],
)
def test_newly_supported_humaneval_abis_end_to_end(base_id: str):
    rows_by_id = _load_humaneval_by_id()
    row = rows_by_id[f"{base_id}_O0"]
    sig = parse_c_signature(row["ref_code"], target_name=row["func_name"], extra_deps=row.get("extra_deps", ""))
    assert sig is not None and sig.supported

    task = TaskSpec(
        task_id=row["task_id"],
        func_name=row["func_name"],
        signature=sig,
        ref_code=row["ref_code"],
        ghidra_code=row["ghidra_pseudo"],
        extra_deps=row.get("extra_deps", ""),
        rodata=row.get("rodata") or {},
    )
    # Run via cegar_probe (48 blind binary probes!) with ASan
    cfg_asan = RewardConfig(use_sanitizers=True)
    rb_asan = score_candidate(f"```c\n{row['ref_code']}\n```", task, step_seed=42, cfg=cfg_asan, split="cegar_probe")
    assert rb_asan.compiled and rb_asan.all_match, f"{base_id} ASan failed: {rb_asan.compile_error} {rb_asan.counterexample_desc}"
    assert rb_asan.n_valid_ref_cases >= 4, f"{base_id} had too few valid cases: {rb_asan.n_valid_ref_cases}"

    # Also verify non-ASan (--wrap=malloc/calloc/realloc) works identically!
    inps = generate_seeded_inputs(7, n_inputs=6, include_boundaries=True)
    if base_id == "he_1100":
        inps = [encode_cursor_input(sig, ["a b b c a"])] + inps
    elif base_id == "he_1004":
        inps = [encode_cursor_input(sig, [[[1, 2, 1], [2, 1], [3]], 1])] + inps
    r_asan = compile_and_run_single(row["ref_code"], sig, inps, sanitizers=True)
    r_wrap = compile_and_run_single(row["ref_code"], sig, inps, sanitizers=False)
    assert r_asan.compiled and r_wrap.compiled
    assert r_asan.outputs is not None and r_wrap.outputs is not None
    for a, b in zip(r_asan.outputs, r_wrap.outputs):
        if a.outcome == OUTCOME_OK and b.outcome == OUTCOME_OK:
            assert outputs_match(a, b), f"{base_id} ASan vs --wrap=malloc mismatch!"


def test_heap_array_overalloc_passes_and_underalloc_or_wrong_fails():
    ref_code = """
int *func0(int n) {
    int *out = (int *)malloc(2 * sizeof(int));
    out[0] = n;
    out[1] = n * 2;
    return out;
}
"""
    overalloc_cand = """
int *func0(int n) {
    int *out = (int *)calloc(8, sizeof(int));
    out[0] = n;
    out[1] = n * 2;
    return out;
}
"""
    underalloc_cand = """
int *func0(int n) {
    int *out = (int *)malloc(1 * sizeof(int));
    out[0] = n;
    return out;
}
"""
    wrong_val_cand = """
int *func0(int n) {
    int *out = (int *)malloc(2 * sizeof(int));
    out[0] = n;
    out[1] = n * 3;
    return out;
}
"""
    sig = parse_c_signature(ref_code, target_name="func0")
    assert sig is not None and sig.supported and sig.return_kind == ReturnKind.SCALAR_ARRAY_HEAP
    task = TaskSpec(task_id="heap_alloc_test", func_name="func0", signature=sig, ref_code=ref_code, ghidra_code=ref_code)

    r_over = score_candidate(f"```c\n{overalloc_cand}\n```", task, step_seed=1, split="cegar_probe")
    r_under = score_candidate(f"```c\n{underalloc_cand}\n```", task, step_seed=1, split="cegar_probe")
    r_wrong = score_candidate(f"```c\n{wrong_val_cand}\n```", task, step_seed=1, split="cegar_probe")
    assert r_over.compiled and r_over.all_match
    assert r_under.compiled and not r_under.all_match
    assert r_wrong.compiled and not r_wrong.all_match


# ---------------------------------------------------------------------------
# 4. AST Audit: Contextual `exit`, Anonymous Union Exemption, Expanded Libc/Types
# ---------------------------------------------------------------------------

def test_exit_contextual_rules():
    # exit(1) allowed when `exit` appears in ghidra_code
    ghidra_with_exit = "void f(int x) { if (x < 0) exit(1); }"
    cand_exit1 = "void f(int x) { if (x < 0) exit(1); }"
    assert check_forbidden(cand_exit1, ghidra_with_exit) is None

    # exit(0) and exit(EXIT_SUCCESS) ALWAYS blocked, even when exit is in ghidra_code or after malloc!
    assert check_forbidden("void f(int x) { if (x < 0) exit(0); }", ghidra_with_exit) is not None
    assert check_forbidden("void f(int x) { if (x < 0) exit(EXIT_SUCCESS); }", ghidra_with_exit) is not None
    assert check_forbidden("void f(int x) { exit(); }", ghidra_with_exit) is not None

    # exit(1) / exit(EXIT_FAILURE) allowed in OOM NULL branch after malloc/calloc/realloc
    oom_malloc = """
int *f(int n) {
    int *p = (int *)malloc((size_t)n * sizeof(int));
    if (!p) exit(1);
    return p;
}
"""
    oom_calloc = """
int *f(int n) {
    int *p = (int *)calloc((size_t)n, sizeof(int));
    if (p == NULL) { exit(EXIT_FAILURE); }
    return p;
}
"""
    oom_exit0 = """
int *f(int n) {
    int *p = (int *)malloc((size_t)n * sizeof(int));
    if (!p) exit(0);
    return p;
}
"""
    assert check_forbidden(oom_malloc, "int *f(int n) { return malloc(n * 4); }") is None
    assert check_forbidden(oom_calloc, "int *f(int n) { return calloc(n, 4); }") is None
    assert check_forbidden(oom_exit0, "int *f(int n) { return malloc(n * 4); }") is not None

    # Unauthorized exit(1) on non-alloc pointer (no exit in Ghidra) MUST be blocked!
    non_oom = "int f(int *arr) { if (!arr) exit(1); return arr[0]; }"
    assert check_forbidden(non_oom, "int f(int *param_1) { return *param_1; }") is not None


def test_anonymous_union_exemption_and_expanded_libc_types():
    ghidra = "uint f(float param_1) { return (uint)param_1; }"
    cand_union = """
uint32_t f(float x) {
    union { float fl; uint32_t bits; } conv;
    conv.fl = x;
    div_t d = div((int)conv.bits, 3);
    float_t z = fmaf(x, 2.0f, 1.0f);
    (void)d; (void)z;
    return conv.bits;
}
"""
    rep = count_inventions(cand_union, ghidra)
    assert rep.introduced_fields == []
    assert rep.introduced_types == []
    assert rep.introduced_callees == []

    # Named struct fields & FakeType MUST still be penalized!
    cand_fake_struct = """
typedef int FakeType;
struct FakeBox { int secret_field; };
int f(float x) {
    struct FakeBox b;
    FakeType v = (FakeType)x;
    b.secret_field = v;
    return b.secret_field;
}
"""
    rep_bad = count_inventions(cand_fake_struct, ghidra)
    assert "secret_field" in rep_bad.introduced_fields
    assert "FakeType" in rep_bad.introduced_types


# ---------------------------------------------------------------------------
# 5. Trailing `static` Helper Function Compilation & Linking via `_wrap_c_unit`
# ---------------------------------------------------------------------------

def test_trailing_static_comparator_links_cleanly():
    ref_code = """
static int cmp_ref(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}
void func0(int *arr, int n) {
    if (n > 1) qsort(arr, (size_t)n, sizeof(int), cmp_ref);
}
"""
    # Put `static int cmp_int` TRAILING AFTER `func0` (previously broke `_wrap_c_unit`!)
    cand_trailing_static = """
static int cmp_int(const void *a, const void *b);
void func0(int *arr, int n) {
    if (n > 1) qsort(arr, (size_t)n, sizeof(int), cmp_int);
}
static int cmp_int(const void *a, const void *b) {
    int x = *(const int *)a;
    int y = *(const int *)b;
    return (x > y) - (x < y);
}
"""
    sig = parse_c_signature(ref_code, target_name="func0")
    assert sig is not None and sig.supported
    task = TaskSpec(task_id="qsort_static", func_name="func0", signature=sig, ref_code=ref_code, ghidra_code=ref_code)
    rb = score_candidate(f"```c\n{cand_trailing_static}\n```", task, step_seed=99, split="cegar_probe")
    assert rb.compiled, f"Failed to compile/link trailing static helper: {rb.compile_error}"
    assert rb.all_match


# ---------------------------------------------------------------------------
# 6. Binary Dictionary Mining (GCC Bitmasks!) + Zero-Leakage 48-Probe CEGAR
# ---------------------------------------------------------------------------

def test_extract_binary_dictionary_bitmasks_and_templates():
    rows_by_id = _load_humaneval_by_id()
    he1022 = rows_by_id["he_1022_O2"]
    bdict = extract_binary_dictionary(he1022["ghidra_pseudo"], he1022.get("rodata"))
    assert {"!", ".", "?"}.issubset(bdict["chars"]), f"Expected {{'!', '.', '?'}} in {bdict['chars']}"
    assert "I" in bdict["chars"]
    assert "ctype" in bdict["parser_hints"]

    # Date template + stack canary exclusion + offset bitmask + parser hints
    synthetic_ghidra = """
int func0(char *param_1) {
    long in_FS_OFFSET;
    long local_10 = *(long *)(in_FS_OFFSET + 0x28);
    size_t sVar1 = strlen(param_1);
    if (sVar1 != 10) return 0;
    if (param_1[2] != '-' || param_1[5] != 0x2d) return 0;
    double d = strtod(param_1, NULL);
    int v = atoi(param_1);
    if ((0x104111UL >> ((ulong)(param_1[0] - 0x41) & 0x3f) & 1) != 0) return 1;
    if (local_10 != *(long *)(in_FS_OFFSET + 0x28)) __stack_chk_fail();
    return (int)d + v;
}
"""
    d2 = extract_binary_dictionary(synthetic_ghidra, rodata={"DAT_1": "2026-01-01"})
    assert "(" not in d2["chars"]  # 0x28 from in_FS_OFFSET + 0x28 MUST be ignored!
    assert "03-11-2000" in d2["templates"]
    assert "2026-01-01" in d2["strings"]
    assert {"A", "E", "I", "O", "U"}.issubset(d2["chars"])
    assert {"float", "int"}.issubset(d2["parser_hints"])


def test_cegar_probe_48_inputs_zero_leakage_and_rich_counterexamples():
    rows_by_id = _load_humaneval_by_id()
    row = rows_by_id["he_1022_O2"]
    sig = parse_c_signature(row["ref_code"], target_name="func0")
    assert sig is not None and sig.supported

    t_clean = TaskSpec(
        task_id=row["task_id"],
        func_name="func0",
        signature=sig,
        ref_code=row["ref_code"],
        ghidra_code=row["ghidra_pseudo"],
        rodata=row.get("rodata") or {},
    )
    t_poisoned = TaskSpec(
        task_id=row["task_id"],
        func_name="func0",
        signature=sig,
        ref_code=row["ref_code"],
        ghidra_code=row["ghidra_pseudo"],
        rodata=row.get("rodata") or {},
        corpus_train=[b"\xaa\xbb\xcc\xdd" * 8],
        corpus_eval=[b"\xde\xad\xbe\xef" * 8],
        crash_inputs=[b"\xca\xfe\xba\xbe" * 8],
    )

    cfg = RewardConfig()
    inps1, n1 = _build_eval_inputs(t_clean, step_seed=12345, cfg=cfg, split="cegar_probe")
    inps2, n2 = _build_eval_inputs(t_poisoned, step_seed=12345, cfg=cfg, split="cegar_probe")
    assert n1 == len(inps1) == 48
    assert inps1 == inps2  # 100% bit-for-bit identical regardless of corpus_eval/crash_inputs!

    stub = "```c\nint func0(const char *S) { return 0; }\n```"
    rb1 = score_candidate(stub, t_clean, step_seed=12345, cfg=cfg, split="cegar_probe")
    rb2 = score_candidate(stub, t_poisoned, step_seed=12345, cfg=cfg, split="cegar_probe")
    assert rb1.total_reward == rb2.total_reward
    assert rb1.n_matched_cases == rb2.n_matched_cases
    assert not rb1.all_match  # Dictionary-guided inputs trigger non-zero boredom count!
    assert "Binary output:" in rb1.counterexample_desc and "Your output:" in rb1.counterexample_desc

    # Also verify small-int sweep (0,1,2,3,5,7,10,12) and duplicate-heavy int array ([3,1,3,2,1,2])
    sig_int = parse_c_signature("long long f(int n) { return (long long)n * n; }")
    t_int = TaskSpec(task_id="t_int", func_name="f", signature=sig_int, ref_code="", ghidra_code="")
    inps_int, _ = _build_eval_inputs(t_int, step_seed=1, cfg=cfg, split="cegar_probe")
    decoded_ints = [decode_cursor_input(sig_int, b) for b in inps_int[:24]]
    for target_n in (0, 1, 2, 3, 5, 7, 10, 12):
        assert any(f"n={target_n})" in d for d in decoded_ints), f"Missing small int sweep n={target_n}"

    sig_arr = parse_c_signature("int f(const int *a, int n) { return n; }")
    t_arr = TaskSpec(task_id="t_arr", func_name="f", signature=sig_arr, ref_code="", ghidra_code="")
    inps_arr, _ = _build_eval_inputs(t_arr, step_seed=1, cfg=cfg, split="cegar_probe")
    decoded_arrs = [decode_cursor_input(sig_arr, b) for b in inps_arr[:24]]
    assert any("[3, 1, 3, 2, 1, 2]" in d for d in decoded_arrs)

    # Verify score_group(..., split="cegar_probe") matches score_candidate & preserves blind Crash Parity!
    buggy_ref = "int read_at(const int *buf, int n, int idx) { if (n <= 0) return 0; return buf[idx]; }"
    defensive_cand = "int read_at(const int *buf, int n, int idx) { if (n <= 0 || idx < 0 || idx >= n) return 0; return buf[idx]; }"
    sig_bug = parse_c_signature(buggy_ref)
    t_bug = TaskSpec(task_id="bug_grp", func_name="read_at", signature=sig_bug, ref_code=buggy_ref, ghidra_code=buggy_ref)
    grp = score_group([f"```c\n{buggy_ref}\n```", f"```c\n{defensive_cand}\n```"], t_bug, step_seed=77, split="cegar_probe")
    assert grp[0].all_match
    assert grp[1].n_crash_cases > 0 and grp[1].crash_parity_rate < 1.0
    assert "Crash Absence" in grp[1].counterexample_desc


# ---------------------------------------------------------------------------
# 7. Leak-Free Zero-Signature Binary-Only CEGAR (`score_candidate_nosig_binary_only`)
# ---------------------------------------------------------------------------

def test_score_candidate_nosig_binary_only_catches_abi_mismatch():
    ref_code = """
int func0(const int *arr) {
    return arr[0] + arr[1];
}
"""
    ghidra_code = """
int func0(long param_1) {
    return *(int *)param_1 + *(int *)(param_1 + 4);
}
"""
    # Intentionally set task.signature to a poisoned/unrelated signature to PROVE it is never read!
    poisoned_sig = parse_c_signature("void totally_wrong(double z) {}")
    task = TaskSpec(
        task_id="nosig_abi_test",
        func_name="func0",
        signature=poisoned_sig,
        ref_code=ref_code,
        ghidra_code=ghidra_code,
    )

    # Candidate with WRONG signature (long scalar instead of int * pointer -> SIGSEGV on stripped ref.o!)
    wrong_sig_cand = "```c\nint func0(long arr) { return (int)arr; }\n```"
    rb_abi = score_candidate_nosig_binary_only(wrong_sig_cand, task, step_seed=5)
    assert rb_abi.compiled and not rb_abi.all_match
    assert "ABI Mismatch" in rb_abi.counterexample_desc

    # Candidate with RIGHT signature and RIGHT logic -> passes!
    good_cand = "```c\nint func0(const int *arr) { return arr[0] + arr[1]; }\n```"
    rb_good = score_candidate_nosig_binary_only(good_cand, task, step_seed=5)
    assert rb_good.compiled and rb_good.all_match

    # Candidate with RIGHT signature and WRONG logic -> decoded counterexample!
    buggy_cand = "```c\nint func0(const int *arr) { return arr[0] - arr[1]; }\n```"
    rb_bug = score_candidate_nosig_binary_only(buggy_cand, task, step_seed=5)
    assert rb_bug.compiled and not rb_bug.all_match
    assert "Binary output:" in rb_bug.counterexample_desc and "Your output:" in rb_bug.counterexample_desc

    # Truncated candidate caught cleanly in Tier 1 with truncation hint
    trunc_cand = "```c\nint func0(const int *arr) {\n  return arr[0] +"
    rb_trunc = score_candidate_nosig_binary_only(trunc_cand, task, step_seed=5)
    assert not rb_trunc.compiled
    assert "TRUNCATION" in rb_trunc.counterexample_desc


# ---------------------------------------------------------------------------
# 8. Opt-in Same-TU Signature Check (for v3 RL Training on No-Sig Rollouts)
# ---------------------------------------------------------------------------

def test_enforce_same_tu_sig_flag():
    ref_code = "float func0(const float *xs, int n) { float s = 0; for (int i = 0; i < n; i++) s += xs[i]; return s; }"
    sig = parse_c_signature(ref_code, target_name="func0")
    task = TaskSpec(task_id="same_tu_test", func_name="func0", signature=sig, ref_code=ref_code, ghidra_code=ref_code)

    # Candidate passing `long` instead of `float *` (would wrongly link in separate TU!)
    bad_long_cand = "```c\nfloat func0(long xs, int n) { float s = 0; float *p = (float *)xs; for (int i = 0; i < n; i++) s += p[i]; return s; }\n```"
    cfg_strict = RewardConfig(enforce_same_tu_sig=True)
    rb_bad = score_candidate(bad_long_cand, task, step_seed=1, cfg=cfg_strict)
    assert not rb_bad.compiled and rb_bad.total_reward == 0.0
    assert "same_tu_sig" in rb_bad.compile_error

    # Candidate dropping `const` (harmless in C) MUST pass!
    good_nonconst = "```c\nfloat func0(float *xs, int n) { float s = 0; for (int i = 0; i < n; i++) s += xs[i]; return s; }\n```"
    rb_ok = score_candidate(good_nonconst, task, step_seed=1, cfg=cfg_strict)
    assert rb_ok.compiled and rb_ok.all_match


# ---------------------------------------------------------------------------
# 9. Prompts Wave-1 Rules, Disassembly Snippet & Zero-Signature Guidance
# ---------------------------------------------------------------------------

def test_prompts_wave1_upgrades():
    assert "static" in SYSTEM_PROMPT and "qsort" in SYSTEM_PROMPT
    assert "__stack_chk_fail" in SYSTEM_PROMPT
    assert "__ctype_b_loc" in SYSTEM_PROMPT

    # Backward-compatible call with signature and no asm_snippet
    m1 = build_cleanup_messages("int f(int param_1) { return param_1; }", target_signature="int f(int x)")
    assert len(m1) == 2
    assert "Target C signature" in m1[1]["content"]
    assert "Disassembly snippet" not in m1[1]["content"]

    # Zero-signature mode + asm_snippet
    m2 = build_cleanup_messages(
        "int f(long param_1) { return *(int *)param_1; }",
        target_signature=None,
        arch="x86_64",
        asm_snippet="mov eax, dword ptr [rdi]\nret",
    )
    assert "zero-signature mode" in m2[1]["content"]
    assert "RDI" in m2[1]["content"] and "XMM0" in m2[1]["content"]
    assert "Disassembly snippet (x86_64)" in m2[1]["content"]
    assert "mov eax, dword ptr [rdi]" in m2[1]["content"]

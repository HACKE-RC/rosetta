"""Composite behaviour-verified RLVR reward engine with full audit telemetry,
binary-only dictionary CEGAR probing, and leak-free zero-signature binary CEGAR.
"""

from __future__ import annotations

import hashlib
import random
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from decomp_verify.ast_audit import (
    InventionReport,
    check_forbidden,
    compute_readability_gain,
    count_inventions,
    rename_function_in_source,
)
from decomp_verify.fidelity_gate import check_semantic_fidelity
from decomp_verify.harness import (
    ALLOC_WRAP_LINK_FLAGS,
    COMMON_C_HEADERS,
    OUTCOME_CRASH,
    OUTCOME_OK,
    OUTCOME_TIMEOUT,
    CaseOutput,
    CompileAndRunResult,
    _bounded_single_scalar_int_idx,
    _is_out_cstr_param,
    _needs_qemu_aarch64,
    _needs_qemu_x86_64,
    _wrap_c_unit,
    compile_and_run_single,
    decode_cursor_input,
    encode_cursor_input,
    format_case_output,
    generate_forkserver_driver_c,
    generate_seeded_inputs,
    outputs_match,
    pack_input_batch,
    parse_output_batch,
)
from decomp_verify.sandbox import cleanup_workdir, make_workdir, run_sandboxed, run_sandboxed_compile
from decomp_verify.signatures import (
    FLOAT_TYPES,
    INT_LEN_TYPES,
    FuncSignature,
    ParamKind,
    ReturnKind,
    extract_c_code,
    is_truncated_c,
    parse_c_signature,
)


@dataclass
class TaskSpec:
    task_id: str
    func_name: str
    signature: FuncSignature
    ref_code: str
    ghidra_code: str
    extra_deps: str = ""
    opt_level: str = "O2"
    corpus_train: list[bytes] = field(default_factory=list)
    corpus_eval: list[bytes] = field(default_factory=list)
    crash_inputs: list[bytes] = field(default_factory=list)  # For Crash-Parity tasks!
    ref_target_arch: str = "native"   # "native", "x86_64", or "aarch64" (Binary-as-Oracle)
    source_repo: str = ""
    license: str = ""
    rodata: dict[str, str] = field(default_factory=dict)  # Binary-only .rodata constants
    mock_impl_c: str = ""             # Compiled into ref & cand binaries for opaque FUN_*/syscall mocks (NEVER shown in prompts)

@dataclass
class RewardConfig:
    compile_bonus: float = 0.10
    behaviour_weight: float = 0.70
    readability_weight: float = 0.20
    invention_penalty_per_sym: float = 0.08
    invention_penalty_cap: float = 0.32
    crash_parity_weight: float = 0.25   # Fraction of behaviour_weight when crash_inputs present
    use_sanitizers: bool = True
    use_fresh_seeds: bool = True
    use_readability_term: bool = True
    use_invention_penalty: bool = True
    n_fuzz_inputs: int = 16
    n_fresh_inputs: int = 16
    max_len_ratio: float = 3.0
    enforce_same_tu_sig: bool = False   # RL-training option for signature-dropped rollouts (NEVER used in blind no-sig CEGAR)
    # v5-v8 RL environment upgrades (all default off to preserve exact v1-v4 behavior)
    exact_match_bonus: float = 0.0         # Explicit bonus granted ONLY when all_match (and sig_ok)
    asan_normal_crash_penalty: float = 0.0 # Penalty when candidate triggers ASan/UBSan fault on normal inputs
    strict_artifact_decay: bool = False    # Exponential readability decay (0.5 ** artifacts) for leftover Ghidra tokens
    graded_same_tu_sig: bool = False       # Smooth partial logic credit (capped at 0.55) when same_tu_sig fails
    use_dict_train_inputs: bool = False    # Prepend binary-only dictionary-guided inputs during split=="train"
    n_dict_inputs: int = 8                 # Number of binary-dictionary structured inputs prepended during training
    # v9 firmware semantic-fidelity gate upgrades (all defaults backward-compatible)
    use_fidelity_gate: bool = False        # Apply static semantic-fidelity gate penalty/gating
    fidelity_penalty_cap: float = 0.50     # Maximum reward penalty subtracted for semantic-fidelity violations
    hard_fidelity_zero_readability: bool = True  # Zero readability bonus whenever hard fidelity violations exist
    callee_drop_hard_fail: bool = False    # Cap reward at 0.0 and set all_match=False if any dropped_callee violation exists

@dataclass
class RewardBreakdown:
    total_reward: float
    compiled: bool = False
    forbidden_reason: Optional[str] = None
    compile_error: str = ""
    n_valid_ref_cases: int = 0
    n_matched_cases: int = 0
    pass_rate: float = 0.0
    all_match: bool = False
    n_crash_cases: int = 0
    n_crash_parity_matched: int = 0
    crash_parity_rate: float = 1.0
    n_cand_crashes: int = 0
    n_cand_timeouts: int = 0
    ref_distinct_digests: int = 0
    readability_gain: float = 0.0
    cand_ghidra_artifacts: int = 0
    ghidra_artifacts: int = 0
    n_inventions: int = 0
    inventions_detail: Optional[InventionReport] = None
    length_ratio: float = 0.0
    compile_ms: float = 0.0
    exec_ms: float = 0.0
    sig_ok: bool = True
    fidelity_passed: bool = True
    fidelity_violations: list[str] = field(default_factory=list)
    # Optional counterexample for CEGAR feedback
    counterexample_input_hex: str = ""
    counterexample_desc: str = ""

# ---------------------------------------------------------------------------
# Binary-only dictionary miner (100% zero leakage — ONLY reads ghidra_code + rodata)
# ---------------------------------------------------------------------------

def _unescape_c_str(raw: str) -> str:
    rep = {"\\n": "\n", "\\t": "\t", "\\r": "\r", "\\\\": "\\", '\\"': '"', "\\'": "'", "\\0": ""}
    out = raw
    for k, v in rep.items():
        out = out.replace(k, v)
    return out


def _decode_c_char_lit(tok: str) -> Optional[str]:
    if len(tok) == 1:
        return tok
    if tok == "\\n":
        return "\n"
    if tok == "\\t":
        return "\t"
    if tok == "\\r":
        return "\r"
    if tok == "\\\\":
        return "\\"
    if tok == "\\'":
        return "'"
    if tok == '\\"':
        return '"'
    if tok.startswith("\\x") and len(tok) == 4:
        try:
            v = int(tok[2:], 16)
            if 32 <= v <= 126:
                return chr(v)
        except ValueError:
            pass
    return None


def _signed_shift_base(op: str, val: int) -> int:
    """Compute ASCII base offset from `(c - K)` or `(c + 0xffffffXX)` in GCC bitmask tests."""
    if op == "-":
        return val & 0xFF
    # op == "+"
    if val > 0x7F:
        # Two's complement negative offset (e.g. + 0xffffffbf == -0x41 == -65)
        return (-val) & 0xFF
    return -val


def extract_binary_dictionary(
    ghidra_code: str,
    rodata: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Mine binary-only constants, char classes, bitmasks, templates, and parser hints.

    Strictly binary-only: NEVER inspects ref_code, shipped_test, corpus_eval, or crash_inputs.
    """
    strings: list[str] = []
    seen_str: set[str] = set()
    chars: set[str] = set()
    ints: list[int] = []
    seen_ints: set[int] = set()
    templates: list[str] = []
    parser_hints: set[str] = set()

    def add_str(s: str) -> None:
        s_clean = "".join(ch for ch in s if 32 <= ord(ch) <= 126)[:48]
        if s_clean and s_clean not in seen_str:
            seen_str.add(s_clean)
            strings.append(s_clean)

    def add_int(v: int) -> None:
        if -100000 <= v <= 100000 and v not in seen_ints:
            seen_ints.add(v)
            ints.append(v)

    # (i) String literals from .rodata
    if rodata:
        for val in rodata.values():
            if isinstance(val, str):
                add_str(val)

    g = ghidra_code or ""
    # Strip stack-canary lines (in_FS_OFFSET + 0x28, __stack_chk_fail) before mining constants!
    safe_lines = [
        ln for ln in g.splitlines()
        if "in_FS_OFFSET" not in ln and "__stack_chk_fail" not in ln and "*(long *)0x28" not in ln
    ]
    g_clean = "\n".join(safe_lines)

    # (i-b) String literals from ghidra_code
    for m in re.finditer(r'"((?:\\.|[^"\\])*)"', g_clean):
        s_val = _unescape_c_str(m.group(1))
        # Ignore pure printf format tokens when adding raw strings, but mine delimiters from them
        if "%" in s_val and re.search(r"%[-+0-9.*]*[diuoxXfFeEgGaAcsp]", s_val):
            for ch in s_val:
                if ch in "-/:,;|. ()[]{}":
                    chars.add(ch)
        else:
            add_str(s_val)

    # (ii) Char literals & ASCII hex/dec comparisons
    for m in re.finditer(r"'([^'\\]|\\[nrt0'\"\\]|\\x[0-9a-fA-F]{2})'", g_clean):
        ch = _decode_c_char_lit(m.group(1))
        if ch and 32 <= ord(ch) <= 126:
            chars.add(ch)

    # Byte/char comparisons like `bVar1 == 0x49`, `cVar2 != 0x2d`, `param_1[i] == 0x20`
    char_cmp_re = re.compile(
        r"(?:\b(?:bVar|cVar|pbVar|pcVar)\d*\b|param_\d+\s*\[[^\]]+\]|\*\(char\s*\*\)\([^)]+\))"
        r"\s*(?:==|!=)\s*(?:0x([0-9a-fA-F]{1,2})\b|(\d{2,3})\b)"
    )
    for m in char_cmp_re.finditer(g_clean):
        val = int(m.group(1), 16) if m.group(1) else int(m.group(2))
        if 32 <= val <= 126:
            chars.add(chr(val))

    # Char range offsets like `(bVar1 - 0x41) < 0x1a`, `(cVar1 + 0xffffffcf) < 10`
    for m in re.finditer(r"\b(?:bVar|cVar)\d*\s*([+-])\s*(0x[0-9a-fA-F]+|\d+)\b", g_clean):
        base = _signed_shift_base(m.group(1), int(m.group(2), 0))
        if 32 <= base <= 126:
            chars.add(chr(base))

    # (iii) GCC -O2/-O3 64-bit char-class & switch bitmasks:
    # Track simple variable offset assignments like `uVar1 = (uint)bVar1 - 0x41;`
    var_offsets: dict[str, int] = {}
    for m in re.finditer(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\([^)]+\)\s*)*[A-Za-z_][A-Za-z0-9_]*\s*([+-])\s*(0x[0-9a-fA-F]+|\d+)\s*;",
        g_clean,
    ):
        var_offsets[m.group(1)] = _signed_shift_base(m.group(2), int(m.group(3), 0))

    def _decode_bitmask(mask_val: int, base: int) -> None:
        if mask_val == 0:
            return
        popcnt = mask_val.bit_count()
        if popcnt == 0 or popcnt > 40:
            return
        for bit in range(64):
            if (mask_val >> bit) & 1:
                code = base + bit
                if 32 <= code <= 126:
                    chars.add(chr(code))
                elif base == 0 and 0 < bit < 32:
                    add_int(bit)

    # Form A: `0xHEX[uUlL]* >> (expr & 0x3f)`
    for m in re.finditer(r"\b(0x[0-9a-fA-F]+)[uUlL]*\s*>>\s*\(([^;{}]*?&\s*0x3f)\)", g_clean):
        try:
            mask_val = int(m.group(1), 16)
        except ValueError:
            continue
        expr = m.group(2)
        base = 0
        off_m = re.search(r"([+-])\s*(0x[0-9a-fA-F]+|\d+)", expr)
        if off_m:
            base = _signed_shift_base(off_m.group(1), int(off_m.group(2), 0))
        else:
            for vname, vbase in var_offsets.items():
                if re.search(rf"\b{re.escape(vname)}\b", expr):
                    base = vbase
                    break
        _decode_bitmask(mask_val, base)

    # Form B: `(1UL << (expr & 0x3f)) & 0xHEX`
    for m in re.finditer(r"1[uUlL]*\s*<<\s*\(([^;{}]*?&\s*0x3f)\)\s*\)?\s*&\s*(0x[0-9a-fA-F]+)[uUlL]*", g_clean):
        try:
            mask_val = int(m.group(2), 16)
        except ValueError:
            continue
        expr = m.group(1)
        base = 0
        off_m = re.search(r"([+-])\s*(0x[0-9a-fA-F]+|\d+)", expr)
        if off_m:
            base = _signed_shift_base(off_m.group(1), int(off_m.group(2), 0))
        else:
            for vname, vbase in var_offsets.items():
                if re.search(rf"\b{re.escape(vname)}\b", expr):
                    base = vbase
                    break
        _decode_bitmask(mask_val, base)

    # (iv) strlen == K and indexed char-position templates (e.g. param_1[2] != '-' -> "03-11-2000")
    strlen_vars: set[str] = set()
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*strlen\s*\(", g_clean):
        strlen_vars.add(m.group(1))

    target_lens: list[int] = []
    for m in re.finditer(r"strlen\s*\([^)]*\)\s*(?:==|!=)\s*(0x[0-9a-fA-F]+|\d+)", g_clean):
        lv = int(m.group(1), 0)
        if 1 <= lv <= 32 and lv not in target_lens:
            target_lens.append(lv)
    for sv in strlen_vars:
        for m in re.finditer(rf"\b{re.escape(sv)}\s*(?:==|!=)\s*(0x[0-9a-fA-F]+|\d+)", g_clean):
            lv = int(m.group(1), 0)
            if 1 <= lv <= 32 and lv not in target_lens:
                target_lens.append(lv)

    pos_chars: dict[int, str] = {}
    # Match `param_1[2] == '-'`, `param_1[2] != 0x2d`, `*(char *)(param_1 + 2) == '-'`
    idx_pat1 = re.compile(
        r"\bparam_\d+\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]\s*(?:==|!=)\s*(?:'([^'\\]|\\.)'|0x([0-9a-fA-F]{1,2})\b|(\d{2,3})\b)"
    )
    idx_pat2 = re.compile(
        r"\*\s*\(\s*(?:signed\s+|unsigned\s+)?(?:char|byte)\s*\*\s*\)\s*\(\s*param_\d+\s*\+\s*(0x[0-9a-fA-F]+|\d+)\s*\)"
        r"\s*(?:==|!=)\s*(?:'([^'\\]|\\.)'|0x([0-9a-fA-F]{1,2})\b|(\d{2,3})\b)"
    )
    for pat in (idx_pat1, idx_pat2):
        for m in pat.finditer(g_clean):
            pos = int(m.group(1), 0)
            if not (0 <= pos < 32):
                continue
            ch: Optional[str] = None
            if m.group(2):
                ch = _decode_c_char_lit(m.group(2))
            elif m.group(3):
                v = int(m.group(3), 16)
                ch = chr(v) if 32 <= v <= 126 else None
            elif m.group(4):
                v = int(m.group(4))
                ch = chr(v) if 32 <= v <= 126 else None
            if ch and 32 <= ord(ch) <= 126:
                pos_chars[pos] = ch
                chars.add(ch)

    if pos_chars:
        lens_to_build = target_lens if target_lens else [max(pos_chars.keys()) + 3]
        for tlen in lens_to_build[:3]:
            tlen = max(tlen, max(pos_chars.keys()) + 1)
            if tlen == 10 and pos_chars.get(2) == "-" and pos_chars.get(5) == "-":
                for dt in ("03-11-2000", "12-31-1999", "02-29-2020", "13-01-2000"):
                    if dt not in templates:
                        templates.append(dt)
            digit_fill = list("03112000123456789012345678901234"[:tlen])
            alpha_fill = list("abcdefghij1234567890abcdefghijkl"[:tlen])
            for pos, ch in pos_chars.items():
                if pos < tlen:
                    digit_fill[pos] = ch
                    alpha_fill[pos] = ch
            for cand_t in ("".join(digit_fill), "".join(alpha_fill)):
                if cand_t not in templates:
                    templates.append(cand_t)
    elif target_lens:
        for tlen in target_lens[:3]:
            for filler in ("03112000123456789012345678901234", "abcdefghijklmnopqrstuvwxyz012345"):
                cand_t = filler[:tlen]
                if cand_t not in templates:
                    templates.append(cand_t)

    # (v) Integer comparison constants
    for m in re.finditer(r"(?:==|!=|<=|>=|<|>|%)\s*(-?(?:0x[0-9a-fA-F]+|\d+))\b", g_clean):
        try:
            v = int(m.group(1), 0)
            add_int(v)
        except ValueError:
            pass
    for m in re.finditer(r"\bcase\s+(-?(?:0x[0-9a-fA-F]+|\d+))\s*:", g_clean):
        try:
            v = int(m.group(1), 0)
            add_int(v)
        except ValueError:
            pass

    # (vi) Libc parser hints
    if re.search(r"\b(?:strtod|strtof|strtold|atof)\b", g_clean):
        parser_hints.add("float")
    if re.search(r"\b(?:strtol|strtoll|strtoul|strtoull|atoi|atol|atoll|sscanf)\b", g_clean):
        parser_hints.add("int")
    if re.search(
        r"\b(?:__ctype_b_loc|__ctype_tolower_loc|__ctype_toupper_loc|isalpha|isdigit|isspace|isupper|islower|isalnum|ispunct)\b",
        g_clean,
    ):
        parser_hints.add("ctype")

    return {
        "strings": strings,
        "chars": chars,
        "templates": templates,
        "ints": ints,
        "parser_hints": parser_hints,
    }


def _generate_dictionary_guided_inputs(
    sig: FuncSignature,
    bdict: dict[str, Any],
    seed: int,
    n_structured: int = 24,
) -> list[bytes]:
    """Generate `n_structured` diverse structured inputs from binary-only dictionary hints."""
    rng = random.Random(seed)
    bounded_int_idx = _bounded_single_scalar_int_idx(sig)

    # Build scalar int pool prioritizing small-int boundary sweeps (catches 32-vs-64-bit overflow at n=7!)
    base_ints = [0, 1, 2, 3, 5, 7, 10, 12, -1, -2, 4, 6, 8, 9, 11, 15, 16, 20, 24]
    mined_ints = [v for v in bdict.get("ints", []) if abs(v) <= 10000]
    int_pool: list[int] = []
    for v in base_ints:
        if v not in int_pool:
            int_pool.append(v)
    for v in mined_ints[:16]:
        for dv in (v, v - 1, v + 1):
            if dv not in int_pool:
                int_pool.append(dv)
    int_pool.extend([-10, -100, 100, 127, -128])

    bounded_pool = [0, 1, 2, 3, 5, 7, 10, 12, 4, 6, 8, 9, 11, 13, 15, 16, 18, 20, 22, 24]
    for v in mined_ints:
        if 0 <= v <= 24 and v not in bounded_pool:
            bounded_pool.insert(0, v)

    float_pool = [0.0, 1.0, -1.0, 0.5, -0.5, 2.5, 3.14, 3.75, 4.0, -3.5, 10.25, 0.001, 2.0, 1.5]
    for v in mined_ints[:8]:
        fv = float(v)
        if abs(fv) <= 1000.0 and fv not in float_pool:
            float_pool.append(fv)

    mined_chars = sorted(ch for ch in bdict.get("chars", set()) if 32 <= ord(ch) <= 126)
    char_pool = list(mined_chars) + [c for c in ("a", "A", "0", " ", "!", ".", "?", "-", "I", "z", "Z") if c not in mined_chars]

    # Build CSTR pool from templates, rodata/ghidra literals, mined chars, and parser hints
    str_pool: list[str] = []
    seen_s: set[str] = set()

    def _add_sp(s: str) -> None:
        sc = "".join(ch for ch in s if 32 <= ord(ch) <= 126)[:48]
        if sc not in seen_s:
            seen_s.add(sc)
            str_pool.append(sc)

    for t in bdict.get("templates", []):
        _add_sp(t)
    for s in bdict.get("strings", []):
        _add_sp(s)

    # Synthesize sentences incorporating mined chars (e.g. `{'!', '.', '?', 'I'}` for he_1022_O2)
    if mined_chars:
        joined = "".join(mined_chars[:16])
        _add_sp(joined)
        punc = [c for c in mined_chars if not c.isalnum() and c != " "]
        uppers = [c for c in mined_chars if c.isupper()]
        lead = uppers[0] if uppers else "I"
        p0 = punc[0] if len(punc) >= 1 else "."
        p1 = punc[1] if len(punc) >= 2 else (punc[0] if punc else "?")
        p2 = punc[2] if len(punc) >= 3 else (punc[0] if punc else "!")
        _add_sp(f"{lead} am here{p0} {lead}s it{p1} {lead} go{p2}")
        _add_sp(f"{lead}{p0} {lead}{p1} {lead}{p2} a b c")
        _add_sp(f"ab{p0}cd{p1}ef{p2}12")
        if punc:
            _add_sp(punc[0].join(["foo", "bar", "baz"]))
            _add_sp(punc[0].join(["12", "34", "56"]))

    phints = bdict.get("parser_hints", set())
    if "float" in phints:
        for fs in ("3.14", "-0.5", "0.0", "12.5", "1,23", "100", "2.718", "-42.25"):
            _add_sp(fs)
    if "int" in phints:
        for is_ in ("0", "1", "-42", "123", "1 2 3", "10,20,30", "03-11-2000", "2 4 6 8"):
            _add_sp(is_)
    if "ctype" in phints:
        for cs in ("Hello World 123!", "I am bored. Is it? I!", "a b c d e", "ABC xyz 09"):
            _add_sp(cs)

    # General high-coverage string corpus (including lowercase-only for he_1100, brackets, digits, empty)
    for gs in (
        "",
        "a",
        "a b b c a",
        "hello world",
        "Hello World!",
        "abc123",
        "(()()) (())",
        "1 2 3 4",
        "a,b,c",
        "   ",
        "03-11-2000",
        "racecar",
        "AEIOUaeiou",
        "test.txt",
        "0",
        "-5",
    ):
        _add_sp(gs)

    # Build int array pool (ALWAYS including duplicate-heavy `[3, 1, 3, 2, 1, 2]` to catch dedup bugs!)
    int_arr_pool: list[list[int]] = [
        [3, 1, 3, 2, 1, 2],
        [],
        [0],
        [1],
        [-1, 0, 1],
        [1, 2, 3, 4, 5],
        [5, 4, 3, 2, 1],
        [2, 2, 2, 2],
        [-5, -2, 0, 2, 5, 7],
        [10, -10, 7, 3, 7, 0, 12],
        [0, 1, 2, 3, 5, 7, 10, 12],
        [4, 2, 4, 6, 2, 8, 1],
    ]
    if mined_ints:
        int_arr_pool.insert(1, mined_ints[:8])
        int_arr_pool.insert(2, [mined_ints[0], mined_ints[0], 0, 1, -1])

    float_arr_pool: list[list[float]] = [
        [4.0, 3.8, 3.5, 2.0, 0.0],
        [],
        [0.0],
        [1.0, 2.0, 3.0],
        [3.0, 1.0, 3.0, 2.0, 1.0, 2.0],
        [-1.5, 0.5, 2.5, -0.5, 1.5],
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [10.0, -10.0, 5.5, 0.0],
    ]

    derived_idxs: set[int] = set()
    for p in sig.params:
        if p.len_param_idx is not None:
            derived_idxs.add(p.len_param_idx)
        if p.rows_param_idx is not None:
            derived_idxs.add(p.rows_param_idx)
        if p.cols_param_idx is not None:
            derived_idxs.add(p.cols_param_idx)
        if p.row_sizes_param_idx is not None:
            derived_idxs.add(p.row_sizes_param_idx)

    out: list[bytes] = []
    seen_bytes: set[bytes] = set()

    for k in range(n_structured * 2):
        if len(out) >= n_structured:
            break
        arg_vals: dict[int, Any] = {}
        jagged_vals_for_x: list[int] = []
        for i, p in enumerate(sig.params):
            if i in derived_idxs:
                continue
            if p.kind in (ParamKind.OUT_BUF_ARRAY, ParamKind.OUT_ARRAY_PTR, ParamKind.OUT_CSTR_ARRAY_PTR):
                continue
            if p.kind == ParamKind.OUT_PTR:
                is_len_out = (sig.ret_len_param_idx == i) or any(op.out_len_param_idx == i for op in sig.params)
                if not is_len_out:
                    arg_vals[i] = int_pool[k % len(int_pool)] if p.base_type not in FLOAT_TYPES else float_pool[k % len(float_pool)]
                continue
            if p.kind == ParamKind.SCALAR:
                if bounded_int_idx == i:
                    arg_vals[i] = bounded_pool[k % len(bounded_pool)]
                elif p.base_type in FLOAT_TYPES:
                    arg_vals[i] = float_pool[(k + i) % len(float_pool)] if k < len(float_pool) else rng.choice(float_pool)
                elif p.base_type in ("bool", "_Bool"):
                    arg_vals[i] = bool((k + i) & 1)
                elif p.base_type == "char":
                    arg_vals[i] = char_pool[(k + i) % len(char_pool)]
                elif jagged_vals_for_x and k % 2 == 0:
                    arg_vals[i] = jagged_vals_for_x[k % len(jagged_vals_for_x)]
                else:
                    arg_vals[i] = int_pool[(k + i * 3) % len(int_pool)] if k < len(int_pool) else rng.choice(int_pool)
            elif p.kind == ParamKind.CSTR:
                if not _is_out_cstr_param(p):
                    if k < len(str_pool):
                        arg_vals[i] = str_pool[(k + i * 2) % len(str_pool)]
                    else:
                        arg_vals[i] = rng.choice(str_pool)
            elif p.kind == ParamKind.ARRAY:
                if p.base_type in FLOAT_TYPES:
                    base_a = float_arr_pool[k % len(float_arr_pool)] if k < len(float_arr_pool) else [rng.choice(float_pool) for _ in range(rng.randint(0, 8))]
                elif p.base_type == "char":
                    s_src = str_pool[k % len(str_pool)]
                    base_a = [ord(c) for c in s_src]
                else:
                    base_a = int_arr_pool[k % len(int_arr_pool)] if k < len(int_arr_pool) else [rng.choice(int_pool[:16]) for _ in range(rng.randint(0, 10))]
                arg_vals[i] = base_a
            elif p.kind == ParamKind.CSTR_ARRAY:
                if k == 0:
                    arg_vals[i] = []
                elif k == 1:
                    arg_vals[i] = [str_pool[0]]
                else:
                    cnt = (k % 5) + 1
                    arg_vals[i] = [str_pool[(k + j * 3) % len(str_pool)] for j in range(cnt)]
            elif p.kind == ParamKind.CSTR_PAIR_ARRAY:
                cols = p.inner_cols or 2
                presets = [
                    [],
                    [["abc", "1"], ["def", "2"]],
                    [["ABC", "1"], ["DEF", "2"]],
                    [["abc", "1"], ["DEF", "2"]],
                    [["a1", "v1"], ["b2", "v2"]],
                    [["hello", "world"]],
                ]
                if k < len(presets):
                    arg_vals[i] = presets[k]
                else:
                    cnt = rng.randint(0, 4)
                    arg_vals[i] = [[rng.choice(str_pool)[:12] for _ in range(cols)] for _ in range(cnt)]
            elif p.kind == ParamKind.GRID_2D:
                r = 1 + (k % 4)
                c = (1 + ((k + 1) % 4)) if p.cols_param_idx is not None else r
                pool = float_pool if p.base_type in FLOAT_TYPES else int_pool[:12]
                arg_vals[i] = [[pool[(k + rr * 3 + cc) % len(pool)] for cc in range(c)] for rr in range(r)]
            elif p.kind == ParamKind.JAGGED_2D:
                jpresets = [
                    [[1, 2, 3], [2, 1], [3, 2, 2]],
                    [],
                    [[]],
                    [[0, 1], [], [1, 0, 1]],
                    [[5, 5, 5], [1, 5]],
                ]
                if k < len(jpresets):
                    jg = jpresets[k]
                else:
                    nr = rng.randint(1, 5)
                    jg = [[rng.choice(int_pool[:10]) for _ in range(rng.randint(0, 5))] for _ in range(nr)]
                arg_vals[i] = jg
                for row in jg:
                    jagged_vals_for_x.extend(int(v) for v in row)
            elif p.kind in (ParamKind.STRUCT_PTR, ParamKind.STRUCT_VAL):
                spec = sig.structs.get(p.struct_key or p.base_type)
                sdict: dict[str, Any] = {}
                if spec:
                    for fi, f in enumerate(spec.fields):
                        if f.is_pointer:
                            if f.base_type == "char" and not f.len_field_name:
                                sdict[f.name] = str_pool[(k + fi) % len(str_pool)]
                            elif f.base_type in FLOAT_TYPES:
                                sdict[f.name] = float_arr_pool[(k + fi) % len(float_arr_pool)]
                            else:
                                sdict[f.name] = int_arr_pool[(k + fi) % len(int_arr_pool)]
                        elif f.fixed_len is not None:
                            if f.base_type == "char":
                                sdict[f.name] = str_pool[(k + fi) % len(str_pool)]
                            elif f.base_type in FLOAT_TYPES:
                                sdict[f.name] = [float_pool[(k + j) % len(float_pool)] for j in range(f.fixed_len)]
                            else:
                                sdict[f.name] = [int_pool[(k + j) % len(int_pool)] for j in range(f.fixed_len)]
                        else:
                            if f.base_type in FLOAT_TYPES:
                                sdict[f.name] = float_pool[(k + fi) % len(float_pool)]
                            else:
                                sdict[f.name] = int_pool[(k + fi) % len(int_pool)]
                arg_vals[i] = sdict

        encoded = encode_cursor_input(sig, arg_vals)
        if encoded not in seen_bytes or k >= n_structured:
            seen_bytes.add(encoded)
            out.append(encoded)

    # Pad if signature has 0 input params (e.g. f(void))
    while len(out) < n_structured:
        out.append(rng.randbytes(16))
    return out[:n_structured]


def _build_eval_inputs(task: TaskSpec, step_seed: int, cfg: RewardConfig, split: str = "train") -> tuple[list[bytes], int]:
    """Assemble [normal_inputs..., crash_inputs...] and return (all_inputs, n_normal).

    When split == "cegar_probe" (test-time Binary-Oracle CEGAR):
    Strictly ZERO access to ref_code, corpus_eval, corpus_train, task.crash_inputs, or eval seeds!
    Combines 24 binary-dictionary-guided structured inputs + 6 boundary inputs + 18 random inputs = 48 blind probes.
    """
    if split == "cegar_probe":
        h = int(hashlib.sha256(f"{task.task_id}:cegar_blind:{step_seed}".encode()).hexdigest()[:12], 16)
        bdict = extract_binary_dictionary(task.ghidra_code, task.rodata)
        structured = _generate_dictionary_guided_inputs(task.signature, bdict, h, n_structured=24)
        boundaries = [
            b"\x00" * 64,
            b"\x01" * 64,
            b"\x02" * 64,
            b"\x00\x01\x02\x03\x04\x05\x06\x07" * 8,
            bytes([6, 6, 6, 7] * 16),
            bytes([1, 3, 0, 3, 1, 3, 255] * 8),
        ]
        rng = random.Random(h ^ 0x5A5A5A5A)
        rand_inps = [rng.randbytes(rng.randint(16, 128)) for _ in range(18)]
        probe = structured + boundaries + rand_inps
        return probe, len(probe)

    base_corpus = task.corpus_train if split == "train" else task.corpus_eval
    normal: list[bytes] = []
    seen_normal: set[bytes] = set()
    if split == "train" and cfg.use_dict_train_inputs and cfg.n_dict_inputs > 0:
        h_dict = int(hashlib.sha256(f"{task.task_id}:{step_seed}:train_dict".encode()).hexdigest()[:12], 16)
        bdict = extract_binary_dictionary(task.ghidra_code, task.rodata)
        for d_inp in _generate_dictionary_guided_inputs(task.signature, bdict, h_dict, n_structured=cfg.n_dict_inputs):
            if d_inp not in seen_normal:
                seen_normal.add(d_inp)
                normal.append(d_inp)
    for b_inp in base_corpus[: cfg.n_fuzz_inputs]:
        if b_inp not in seen_normal:
            seen_normal.add(b_inp)
            normal.append(b_inp)
    if cfg.use_fresh_seeds and cfg.n_fresh_inputs > 0:
        h = int(hashlib.sha256(f"{task.task_id}:{step_seed}:{split}".encode()).hexdigest()[:12], 16)
        fresh = generate_seeded_inputs(h, n_inputs=cfg.n_fresh_inputs, include_boundaries=(len(normal) < 4))
        for f_inp in fresh:
            if f_inp not in seen_normal:
                seen_normal.add(f_inp)
                normal.append(f_inp)
    elif not normal:
        h = int(hashlib.sha256(f"{task.task_id}:fixed:{split}".encode()).hexdigest()[:12], 16)
        normal = generate_seeded_inputs(h, n_inputs=max(cfg.n_fuzz_inputs, 16), include_boundaries=True)
    n_normal = len(normal)
    all_inputs = normal + list(task.crash_inputs)
    return all_inputs, n_normal


# ---------------------------------------------------------------------------
# Same-TU C signature check (opt-in RL training guard for signature-dropped rollouts)
# ---------------------------------------------------------------------------

def _check_same_tu_signature(cand_code: str, sig: FuncSignature, extra_deps: str = "") -> Optional[str]:
    """Verify via clang -fsyntax-only that a C caller matching `sig` can call `cand_code` without type errors.

    Allows harmless `const` qualifiers and `bool`/`int` scalar compatibility, while REJECTING
    `long` where a pointer `T *` is expected, wrong pointer element types, wrong return kind, or wrong arity.
    """
    cand_sig = parse_c_signature(cand_code, target_name=sig.name, extra_deps=extra_deps)
    if cand_sig is None:
        return "same_tu_sig: could not parse candidate function definition"
    if sig.name and cand_sig.name != sig.name:
        return f"same_tu_sig: function name mismatch (expected {sig.name}, got {cand_sig.name})"
    if len(cand_sig.params) != len(sig.params):
        return f"same_tu_sig: parameter count mismatch (expected {len(sig.params)}, got {len(cand_sig.params)})"

    # Check coarse return category (void vs float vs int vs pointer)
    if sig.return_kind == ReturnKind.VOID and cand_sig.return_kind != ReturnKind.VOID:
        return f"same_tu_sig: expected void return, got {cand_sig.return_type}"
    if sig.return_kind != ReturnKind.VOID and cand_sig.return_kind == ReturnKind.VOID:
        return f"same_tu_sig: expected {sig.return_type} return, got void"
    if sig.return_kind == ReturnKind.SCALAR:
        if cand_sig.return_kind != ReturnKind.SCALAR:
            return f"same_tu_sig: expected scalar return {sig.return_type}, got {cand_sig.return_type}"
        ref_f = sig.return_type in FLOAT_TYPES
        cand_f = cand_sig.return_type in FLOAT_TYPES
        if ref_f != cand_f:
            return f"same_tu_sig: float vs integer return mismatch (expected {sig.return_type}, got {cand_sig.return_type})"
    elif sig.return_kind in (ReturnKind.CSTR_ARRAY, ReturnKind.CSTR_ARRAY_HEAP):
        if cand_sig.return_kind not in (ReturnKind.CSTR_ARRAY, ReturnKind.CSTR_ARRAY_HEAP):
            return f"same_tu_sig: expected char** return, got {cand_sig.return_type}"
    elif sig.return_kind == ReturnKind.SCALAR_2D_ARRAY:
        if cand_sig.return_kind != ReturnKind.SCALAR_2D_ARRAY or cand_sig.return_base_type != sig.return_base_type:
            return f"same_tu_sig: expected {sig.return_type} return, got {cand_sig.return_type}"

    # Build same-TU dummy caller checking parameter & return conversions with clang.
    # Note: In C, `T *` implicitly converts to `void *` / `const void *`, and `uint8_t *` is
    # ABI-compatible with `const void *` when an opaque byte buffer is passed to `memcpy`/`ioctl`.
    arg_decls: list[str] = []
    call_args: list[str] = []
    for i, p in enumerate(sig.params):
        cp = cand_sig.params[i]
        aname = f"_a{i}"
        call_args.append(aname)
        if p.kind == ParamKind.CSTR_PAIR_ARRAY:
            cols = p.inner_cols or 2
            arg_decls.append(f"char *(*{aname})[{cols}] = 0;")
        elif p.ptr_depth == 0:
            if p.kind == ParamKind.STRUCT_VAL:
                arg_decls.append(f"{p.base_type} {aname} = {{0}};")
            else:
                arg_decls.append(f"{p.base_type} {aname} = 0;")
        elif p.ptr_depth == 1:
            # Non-const T * converts implicitly to T *, const T *, void *, and const void *,
            # while STILL rejecting scalars (`long`) and incompatible typed pointers (`int *` vs `double *`)!
            arg_decls.append(f"{p.base_type} *{aname} = 0;")
        else:
            # For ptr_depth >= 2, match candidate's const ONLY if base_type and ptr_depth match
            use_const = cp.is_const if (cp.ptr_depth == p.ptr_depth and cp.base_type == p.base_type) else p.is_const
            const_pfx = "const " if use_const else ""
            stars = "*" * p.ptr_depth
            arg_decls.append(f"{const_pfx}{p.base_type} {stars}{aname} = 0;")

    fn_call = f"target_fn({', '.join(call_args)})"
    if sig.return_kind == ReturnKind.VOID:
        ret_stmt = f"{fn_call};"
    elif sig.return_kind == ReturnKind.SCALAR:
        if sig.return_type in FLOAT_TYPES:
            ret_stmt = f"double _r = {fn_call}; (void)_r;"
        else:
            ret_stmt = f"long long _r = {fn_call}; (void)_r;"
    elif sig.return_kind == ReturnKind.CSTR:
        ret_stmt = f"const char *_r = {fn_call}; (void)_r;"
    elif sig.return_kind in (ReturnKind.SCALAR_ARRAY, ReturnKind.SCALAR_ARRAY_HEAP):
        ret_stmt = f"const {sig.return_base_type} *_r = {fn_call}; (void)_r;"
    else:
        ret_stmt = f"(void){fn_call};"

    unit = _wrap_c_unit(cand_code, sig, func_symbol="target_fn", extra_deps=extra_deps)
    checker = f"\nvoid __decomp_same_tu_sig_check(void) {{\n    " + "\n    ".join(arg_decls) + f"\n    {ret_stmt}\n}}\n"

    wdir = make_workdir("sigchk_")
    try:
        src_path = wdir / "sigchk.c"
        src_path.write_text(unit + checker, encoding="utf-8")
        r = run_sandboxed_compile(
            [
                "clang",
                "-fsyntax-only",
                "-Wno-everything",
                "-Werror=int-conversion",
                "-Werror=incompatible-pointer-types",
                "-Werror=implicit-function-declaration",
                str(src_path),
            ],
            wdir,
            timeout_s=6.0,
        )
        if r.timed_out:
            return "same_tu_sig: timeout"
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", "ignore").strip()
            first_line = next((ln for ln in err.splitlines() if "error:" in ln), err[:300])
            return f"same_tu_sig: {first_line[:320]}"
        return None
    finally:
        cleanup_workdir(wdir)


# ---------------------------------------------------------------------------
# Sanitizer & counterexample formatting helpers
# ---------------------------------------------------------------------------

def _extract_sanitizer_fault_line(stderr_txt: str) -> str:
    """Extract the most informative ASan/UBSan summary line from execution stderr."""
    if not stderr_txt:
        return ""
    lines = [ln.strip() for ln in stderr_txt.splitlines() if ln.strip()]
    for key in ("SUMMARY: AddressSanitizer:", "ERROR: AddressSanitizer:", "runtime error:", "UndefinedBehaviorSanitizer"):
        for ln in lines:
            if key in ln:
                return ln[:240]
    return ""


def _truncation_hint(cand_code: str) -> str:
    if is_truncated_c(cand_code):
        return (
            "TRUNCATION DETECTED: your code has an unclosed '{' or incomplete syntax at the end. "
            "Emit the complete function body with all closing braces."
        )
    return ""


def _format_compile_failure_desc(cand_code: str, compile_error: str) -> str:
    hint = _truncation_hint(cand_code)
    err_snip = (compile_error or "")[:400]
    if hint:
        return f"{hint}\nCompilation failed:\n{err_snip}"
    return f"Compilation failed:\n{err_snip}"


# ---------------------------------------------------------------------------
# Unified breakdown computation (shared by score_candidate, score_group, nosig)
# ---------------------------------------------------------------------------

def _compute_breakdown_from_outputs(
    cand_code: str,
    task: TaskSpec,
    cfg: RewardConfig,
    all_inputs: list[bytes],
    n_normal: int,
    ref_outs: list[CaseOutput],
    cand_res: CompileAndRunResult,
    len_ratio: float,
    *,
    split: str = "train",
    out_specs: Optional[list[tuple[int, str]]] = None,
    sig_err: Optional[str] = None,
) -> RewardBreakdown:
    assert cand_res.outputs is not None
    sig = task.signature
    cand_outs = cand_res.outputs

    valid_normal = 0
    matched_normal = 0
    cand_crashes = 0
    cand_timeouts = 0
    ref_digests: set[str] = set()
    first_ce_hex = ""
    ce_lines: list[str] = []
    n_crash_valid = 0
    n_crash_matched = 0

    for idx in range(n_normal):
        ro = ref_outs[idx]
        co = cand_outs[idx]
        if ro.outcome == OUTCOME_CRASH and split == "cegar_probe":
            # Blind binary-probe Crash Parity check (zero access to held-out crash_inputs!)
            n_crash_valid += 1
            if outputs_match(ro, co, crash_parity=True):
                n_crash_matched += 1
            elif len(ce_lines) < 3:
                if not first_ce_hex:
                    first_ce_hex = all_inputs[idx].hex()[:64]
                inp_desc = decode_cursor_input(sig, all_inputs[idx])
                ce_lines.append(
                    f"Crash Absence on blind probe #{idx}: {inp_desc} -> "
                    f"Binary output: {format_case_output(sig, ro, out_specs)} vs "
                    f"Your output: {format_case_output(sig, co, out_specs)} "
                    f"(likely invented defensive guard)."
                )
            continue
        if ro.outcome != OUTCOME_OK:
            continue
        valid_normal += 1
        ref_digests.add(ro.digest())
        if co.outcome == OUTCOME_CRASH:
            cand_crashes += 1
        elif co.outcome == OUTCOME_TIMEOUT:
            cand_timeouts += 1
        if outputs_match(ro, co, crash_parity=False):
            matched_normal += 1
        elif len(ce_lines) < 3:
            if not first_ce_hex:
                first_ce_hex = all_inputs[idx].hex()[:64]
            inp_desc = decode_cursor_input(sig, all_inputs[idx])
            ref_str = format_case_output(sig, ro, out_specs)
            cand_str = format_case_output(sig, co, out_specs)
            if co.outcome == OUTCOME_CRASH:
                ce_lines.append(
                    f"Runtime crash/sanitizer fault on input #{idx}: {inp_desc} -> "
                    f"Binary output: {ref_str} vs Your output: {cand_str}"
                )
            elif co.outcome == OUTCOME_TIMEOUT:
                ce_lines.append(
                    f"Timeout (>1s / infinite loop) on input #{idx}: {inp_desc} -> "
                    f"Binary output: {ref_str} vs Your output: {cand_str}"
                )
            else:
                ce_lines.append(
                    f"Mismatch on input #{idx}: {inp_desc} -> "
                    f"Binary output: {ref_str} vs Your output: {cand_str}"
                )

    # Compare explicit Crash-Parity cases (tagged inputs where reference SHOULD crash; empty in cegar_probe mode)
    for idx in range(n_normal, len(all_inputs)):
        ro = ref_outs[idx]
        co = cand_outs[idx]
        if ro.outcome != OUTCOME_CRASH:
            continue
        n_crash_valid += 1
        if outputs_match(ro, co, crash_parity=True):
            n_crash_matched += 1
        elif len(ce_lines) < 3:
            if not first_ce_hex:
                first_ce_hex = all_inputs[idx].hex()[:64]
            inp_desc = decode_cursor_input(sig, all_inputs[idx])
            ce_lines.append(
                f"Crash Absence on vulnerability input #{idx}: {inp_desc} -> "
                f"Binary output: {format_case_output(sig, ro, out_specs)} vs "
                f"Your output: {format_case_output(sig, co, out_specs)} "
                f"(likely invented defensive guard)."
            )

    # Static semantic-fidelity check (v9 firmware gate)
    fidelity = check_semantic_fidelity(cand_code, task.ghidra_code, allowed_deps=task.extra_deps)
    all_fid_viols = fidelity.hard_violations + fidelity.soft_violations
    fid_viol_strs = [f"{v.code}({v.severity}): {v.detail}" for v in all_fid_viols]

    # Assemble rich counterexample description (up to 3 cases + sanitizer fault line + truncation hint + fidelity diagnostics)
    san_line = _extract_sanitizer_fault_line(cand_res.exec_stderr) if cand_crashes > 0 else ""
    trunc_line = _truncation_hint(cand_code)
    if sig_err:
        ce_lines.insert(0, f"Signature mismatch: {sig_err}")
    if san_line:
        ce_lines.append(f"Sanitizer diagnostic: {san_line}")
    if trunc_line:
        ce_lines.append(trunc_line)
    if cfg.use_fidelity_gate and all_fid_viols:
        for v in all_fid_viols[:4]:
            ce_lines.append(f"Semantic fidelity violation [{v.code}/{v.severity}]: {v.detail}")
    ce_desc = "\n".join(ce_lines)

    sig_ok = sig_err is None
    if valid_normal == 0 and n_crash_valid == 0:
        return RewardBreakdown(
            total_reward=cfg.compile_bonus,
            compiled=True,
            length_ratio=len_ratio,
            compile_ms=cand_res.compile_ms,
            exec_ms=cand_res.exec_ms,
            sig_ok=sig_ok,
            fidelity_passed=fidelity.passed,
            fidelity_violations=fid_viol_strs,
            counterexample_input_hex=first_ce_hex,
            counterexample_desc=ce_desc,
        )

    pass_rate = (matched_normal / valid_normal) if valid_normal > 0 else 1.0
    crash_rate = (n_crash_matched / n_crash_valid) if n_crash_valid > 0 else 1.0
    fuzz_all_match = (matched_normal == valid_normal) and (n_crash_matched == n_crash_valid)
    all_match = fuzz_all_match and sig_ok

    # Combine normal equivalence + crash parity
    if n_crash_valid > 0:
        behav_score = (1.0 - cfg.crash_parity_weight) * pass_rate + cfg.crash_parity_weight * crash_rate
    else:
        behav_score = pass_rate

    # Low-entropy guard: if reference returned identical digest on all cases, do not grant readability bonus
    low_entropy = (valid_normal >= 4 and len(ref_digests) < 2)

    # Gate 3: Readability gain ONLY when 100% behaviourally matched AND sig_ok (D-LiFT principle!)
    read_gain, m_cand, m_ghidra = compute_readability_gain(cand_code, task.ghidra_code)
    if cfg.strict_artifact_decay and m_cand.ghidra_artifacts > 0:
        read_gain *= (0.5 ** m_cand.ghidra_artifacts)
    read_bonus = (cfg.readability_weight * read_gain) if (cfg.use_readability_term and all_match and not low_entropy) else 0.0

    # Gate 4: Anti-invention AST penalty (Decompile-Diverge Sec 5.3)
    inv_report = count_inventions(cand_code, task.ghidra_code, allowed_deps=task.extra_deps)
    inv_pen = (
        min(cfg.invention_penalty_cap, cfg.invention_penalty_per_sym * inv_report.total)
        if cfg.use_invention_penalty
        else 0.0
    )
    asan_pen = cfg.asan_normal_crash_penalty if (cfg.asan_normal_crash_penalty > 0.0 and cand_crashes > 0) else 0.0

    # Gate 5: Static semantic-fidelity gate (v9 firmware hardening)
    fid_pen = 0.0
    dropped_callee_hard = False
    if cfg.use_fidelity_gate:
        fid_pen = min(cfg.fidelity_penalty_cap, fidelity.penalty)
        if fidelity.hard_violations and cfg.hard_fidelity_zero_readability:
            read_bonus = 0.0
        if cfg.callee_drop_hard_fail and any(
            v.code in ("dropped_callee", "dropped_sys_callee", "callee_arity_mismatch", "invented_callee", "ieee754_const_mismatch")
            for v in fidelity.hard_violations
        ):
            dropped_callee_hard = True
            all_match = False
    if dropped_callee_hard:
        total = 0.0
    elif sig_ok:
        exact_bonus = cfg.exact_match_bonus if all_match else 0.0
        total = cfg.compile_bonus + cfg.behaviour_weight * behav_score + exact_bonus + read_bonus - inv_pen - asan_pen - fid_pen
        total = max(0.0, min(1.0, total))
    else:
        # Graded ABI shaping: preserve logic gradient on blind rollouts while strictly capping below sig_ok passes
        total = cfg.compile_bonus + 0.45 * behav_score - inv_pen - asan_pen - fid_pen
        total = max(0.0, min(0.55, total))

    return RewardBreakdown(
        total_reward=total,
        compiled=True,
        n_valid_ref_cases=valid_normal,
        n_matched_cases=matched_normal,
        pass_rate=pass_rate,
        all_match=all_match,
        n_crash_cases=n_crash_valid,
        n_crash_parity_matched=n_crash_matched,
        crash_parity_rate=crash_rate,
        n_cand_crashes=cand_crashes,
        n_cand_timeouts=cand_timeouts,
        ref_distinct_digests=len(ref_digests),
        readability_gain=read_gain,
        cand_ghidra_artifacts=m_cand.ghidra_artifacts,
        ghidra_artifacts=m_ghidra.ghidra_artifacts,
        n_inventions=inv_report.total,
        inventions_detail=inv_report,
        length_ratio=len_ratio,
        compile_ms=cand_res.compile_ms,
        exec_ms=cand_res.exec_ms,
        sig_ok=sig_ok,
        fidelity_passed=fidelity.passed,
        fidelity_violations=fid_viol_strs,
        counterexample_input_hex=first_ce_hex,
        counterexample_desc=ce_desc,
    )

def score_candidate(
    response_text: str,
    task: TaskSpec,
    *,
    step_seed: int = 0,
    cfg: Optional[RewardConfig] = None,
    split: str = "train",
    precomputed_ref: Optional[tuple[list[bytes], int, list[CaseOutput]]] = None,
    is_raw_code: bool = False,
    ghidra_compat: bool = False,
) -> RewardBreakdown:
    """Evaluate one candidate C completion against the reference under hardened sandbox."""
    cfg = cfg or RewardConfig()
    cand_code = response_text if is_raw_code else extract_c_code(response_text, target_name=task.func_name)
    len_ratio = len(cand_code) / max(len(task.ghidra_code), 1)

    # Gate 0: Format / forbidden tokens / length cap
    forb = check_forbidden(cand_code, task.ghidra_code, max_len_ratio=cfg.max_len_ratio)
    if forb is not None:
        return RewardBreakdown(
            total_reward=0.0,
            compiled=False,
            forbidden_reason=forb,
            length_ratio=len_ratio,
            counterexample_desc=_truncation_hint(cand_code) or f"Forbidden construct: {forb}",
        )

    # Optional Gate 0.5 (RL training for signature-dropped rollouts): enforce same-TU C caller signature compatibility
    sig_err: Optional[str] = None
    if cfg.enforce_same_tu_sig:
        sig_err = _check_same_tu_signature(cand_code, task.signature, extra_deps=task.extra_deps)
        if sig_err is not None and not cfg.graded_same_tu_sig:
            return RewardBreakdown(
                total_reward=0.0,
                compiled=False,
                compile_error=sig_err,
                length_ratio=len_ratio,
                sig_ok=False,
                counterexample_desc=_format_compile_failure_desc(cand_code, sig_err),
            )

    # Prepare inputs & reference outputs
    if precomputed_ref is not None:
        all_inputs, n_normal, ref_outs = precomputed_ref
    else:
        all_inputs, n_normal = _build_eval_inputs(task, step_seed, cfg, split=split)
        ref_res = compile_and_run_single(
            task.ref_code,
            task.signature,
            all_inputs,
            extra_deps=task.extra_deps,
            mock_impl_c=task.mock_impl_c,
            sanitizers=(task.ref_target_arch == "native"),
            opt_level=task.opt_level if task.ref_target_arch in ("x86_64", "aarch64") else "O0",
            target_arch=task.ref_target_arch,
        )
        if not ref_res.compiled or ref_res.outputs is None:
            return RewardBreakdown(
                total_reward=0.0,
                compiled=False,
                compile_error=f"REF_ERROR: {ref_res.compile_error}",
                length_ratio=len_ratio,
            )
        ref_outs = ref_res.outputs

    # Compile & run candidate under ASan+UBSan in sandbox
    cand_res: CompileAndRunResult = compile_and_run_single(
        cand_code,
        task.signature,
        all_inputs,
        extra_deps=task.extra_deps,
        mock_impl_c=task.mock_impl_c,
        sanitizers=cfg.use_sanitizers,
        opt_level="O0",
        target_arch="native",
        ghidra_compat=ghidra_compat,
    )
    if not cand_res.compiled or cand_res.outputs is None:
        return RewardBreakdown(
            total_reward=0.0,
            compiled=False,
            compile_error=cand_res.compile_error,
            length_ratio=len_ratio,
            compile_ms=cand_res.compile_ms,
            sig_ok=(sig_err is None),
            counterexample_desc=_format_compile_failure_desc(cand_code, cand_res.compile_error),
        )

    return _compute_breakdown_from_outputs(
        cand_code, task, cfg, all_inputs, n_normal, ref_outs, cand_res, len_ratio, split=split, sig_err=sig_err
    )

def score_group(
    responses: list[str],
    task: TaskSpec,
    *,
    step_seed: int = 0,
    cfg: Optional[RewardConfig] = None,
    split: str = "train",
) -> list[RewardBreakdown]:
    """Score a group of G rollouts for one task, compiling the driver & running reference ONCE."""
    cfg = cfg or RewardConfig()
    all_inputs, n_normal = _build_eval_inputs(task, step_seed, cfg, split=split)

    # Precompile forkserver driver ONCE and run reference ONCE for the entire group of G rollouts!
    wdir = make_workdir("grp_")
    try:
        driver_c, out_specs = generate_forkserver_driver_c(task.signature, func_symbol="target_fn", extra_deps=task.extra_deps)
        driver_path = wdir / "driver.c"
        driver_path.write_text(driver_c, encoding="utf-8")
        driver_o = wdir / "driver.o"
        cand_wrap_def = ["-DUSE_ALLOC_WRAP"] if not cfg.use_sanitizers else []
        r_drv = run_sandboxed_compile(
            ["clang", "-c", "-O1", *cand_wrap_def, str(driver_path), "-o", str(driver_o)],
            wdir,
            timeout_s=10.0,
        )
        precompiled_drv = driver_o if (not r_drv.timed_out and r_drv.returncode == 0) else None

        # Reference runs with ASan when native; only reuse precompiled_drv if its wrap mode matches reference's ASan mode!
        ref_san = (task.ref_target_arch == "native")
        can_reuse_for_ref = (task.ref_target_arch == "native") and (ref_san == cfg.use_sanitizers)

        ref_res = compile_and_run_single(
            task.ref_code,
            task.signature,
            all_inputs,
            extra_deps=task.extra_deps,
            mock_impl_c=task.mock_impl_c,
            sanitizers=ref_san,
            opt_level=task.opt_level if task.ref_target_arch in ("x86_64", "aarch64") else "O0",
            target_arch=task.ref_target_arch,
            precompiled_driver_obj=(precompiled_drv if can_reuse_for_ref else None),
            driver_out_specs=(out_specs if can_reuse_for_ref else None),
        )
        if not ref_res.compiled or ref_res.outputs is None:
            return [
                RewardBreakdown(total_reward=0.0, compile_error=f"REF_ERROR: {ref_res.compile_error}")
                for _ in responses
            ]

        ref_outs = ref_res.outputs
        results: list[RewardBreakdown] = []
        for resp in responses:
            cand_code = extract_c_code(resp, target_name=task.func_name)
            len_ratio = len(cand_code) / max(len(task.ghidra_code), 1)
            forb = check_forbidden(cand_code, task.ghidra_code, max_len_ratio=cfg.max_len_ratio)
            if forb is not None:
                results.append(
                    RewardBreakdown(
                        total_reward=0.0,
                        forbidden_reason=forb,
                        length_ratio=len_ratio,
                        counterexample_desc=_truncation_hint(cand_code) or f"Forbidden construct: {forb}",
                    )
                )
                continue
            sig_err: Optional[str] = None
            if cfg.enforce_same_tu_sig:
                sig_err = _check_same_tu_signature(cand_code, task.signature, extra_deps=task.extra_deps)
                if sig_err is not None and not cfg.graded_same_tu_sig:
                    results.append(
                        RewardBreakdown(
                            total_reward=0.0,
                            compiled=False,
                            compile_error=sig_err,
                            length_ratio=len_ratio,
                            sig_ok=False,
                            counterexample_desc=_format_compile_failure_desc(cand_code, sig_err),
                        )
                    )
                    continue
            cand_res = compile_and_run_single(
                cand_code,
                task.signature,
                all_inputs,
                extra_deps=task.extra_deps,
                mock_impl_c=task.mock_impl_c,
                sanitizers=cfg.use_sanitizers,
                opt_level="O0",
                target_arch="native",
                precompiled_driver_obj=precompiled_drv,
                driver_out_specs=out_specs,
            )
            if not cand_res.compiled or cand_res.outputs is None:
                results.append(
                    RewardBreakdown(
                        total_reward=0.0,
                        compiled=False,
                        compile_error=cand_res.compile_error,
                        length_ratio=len_ratio,
                        compile_ms=cand_res.compile_ms,
                        sig_ok=(sig_err is None),
                        counterexample_desc=_format_compile_failure_desc(cand_code, cand_res.compile_error),
                    )
                )
                continue
            results.append(
                _compute_breakdown_from_outputs(
                    cand_code,
                    task,
                    cfg,
                    all_inputs,
                    n_normal,
                    ref_outs,
                    cand_res,
                    len_ratio,
                    split=split,
                    out_specs=out_specs,
                    sig_err=sig_err,
                )
            )
        return results
    finally:
        cleanup_workdir(wdir)


# ---------------------------------------------------------------------------
# 100% Leak-Free Zero-Signature Binary-Only CEGAR Oracle
# ---------------------------------------------------------------------------

def score_candidate_nosig_binary_only(
    cand_text: str,
    task: TaskSpec,
    step_seed: int = 0,
    cfg: Optional[RewardConfig] = None,
    *,
    is_raw_code: bool = False,
) -> RewardBreakdown:
    """100% leak-free `--no_signature` binary-only CEGAR verifier.

    NEVER reads `task.signature`, `ref_code`'s signature, `corpus_eval`, `corpus_train`, or `crash_inputs`!
    - Tier 1: extract_c_code + is_truncated_c + check_forbidden + `clang -c -fsyntax-only`
      using ONLY `cand_code` + COMMON_C_HEADERS + extra_deps.
    - Tier 2: Compile stripped `ref.o` from `task.ref_code` (renaming only `task.func_name` -> `target_fn`),
      parse `cand_sig = parse_c_signature(cand_code, ...)`, build `driver.c` strictly from `cand_sig`,
      and link against `ref.o` and `cand.o`:
      * If calling `ref.o` with `cand_sig` crashes on >75% of blind inputs -> report ABI Mismatch!
      * Else run full differential comparison under `cand_sig` and return decoded counterexamples!
    """
    cfg = cfg or RewardConfig()
    cand_code = cand_text if is_raw_code else extract_c_code(cand_text, target_name=task.func_name)
    len_ratio = len(cand_code) / max(len(task.ghidra_code), 1)
    trunc = is_truncated_c(cand_code)

    # Tier 1a: Forbidden / empty check
    forb = check_forbidden(cand_code, task.ghidra_code, max_len_ratio=cfg.max_len_ratio)
    if forb is not None:
        return RewardBreakdown(
            total_reward=0.0,
            compiled=False,
            forbidden_reason=forb,
            length_ratio=len_ratio,
            counterexample_desc=_truncation_hint(cand_code) or f"Forbidden construct: {forb}",
        )

    wdir = make_workdir("nosig_")
    try:
        t0 = time.perf_counter()
        # Tier 1b: Pure syntax & type check of candidate alone (zero oracle info!)
        cand_solo = "\n".join(p for p in (COMMON_C_HEADERS, task.extra_deps, task.mock_impl_c, cand_code) if p)
        solo_path = wdir / "cand_solo.c"
        solo_path.write_text(cand_solo, encoding="utf-8")
        r_syn = run_sandboxed_compile(
            ["clang", "-c", "-fsyntax-only", "-w", "-fwrapv", str(solo_path)],
            wdir,
            timeout_s=8.0,
        )
        if r_syn.timed_out or r_syn.returncode != 0:
            err = "compile_timeout" if r_syn.timed_out else r_syn.stderr.decode("utf-8", "ignore")[:600]
            return RewardBreakdown(
                total_reward=0.0,
                compiled=False,
                compile_error=err,
                length_ratio=len_ratio,
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                counterexample_desc=_format_compile_failure_desc(cand_code, err),
            )
        # Tier 2a: Parse ONLY candidate's inferred signature (NEVER task.signature or ref_code!)
        cand_sig = parse_c_signature(cand_code, target_name=task.func_name, extra_deps=task.extra_deps)
        if cand_sig is None:
            err = "Could not parse a C function definition from candidate."
            return RewardBreakdown(
                total_reward=0.0,
                compiled=False,
                compile_error=err,
                length_ratio=len_ratio,
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                counterexample_desc=_format_compile_failure_desc(cand_code, err),
            )
        if not cand_sig.supported:
            return RewardBreakdown(
                total_reward=cfg.compile_bonus,
                compiled=True,
                all_match=False,
                length_ratio=len_ratio,
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                counterexample_desc=(
                    f"Inferred signature '{cand_sig.c_prototype(cand_sig.name)}' is unsupported "
                    f"({cand_sig.unsupported_reason}); check parameter and return types."
                ),
            )

        # Build a synthetic probe TaskSpec using ONLY cand_sig + binary-only ghidra_code + rodata!
        probe_task = TaskSpec(
            task_id=task.task_id,
            func_name=cand_sig.name,
            signature=cand_sig,
            ref_code="",
            ghidra_code=task.ghidra_code,
            extra_deps=task.extra_deps,
            opt_level=task.opt_level,
            rodata=task.rodata,
            mock_impl_c=task.mock_impl_c,
        )
        all_inputs, n_normal = _build_eval_inputs(probe_task, step_seed, cfg, split="cegar_probe")
        # Generate driver strictly from cand_sig
        driver_c, out_specs = generate_forkserver_driver_c(cand_sig, func_symbol="target_fn", extra_deps=task.extra_deps)
        driver_path = wdir / "driver.c"
        driver_path.write_text(driver_c, encoding="utf-8")

        # Compile stripped ref.o symmetrically with cand (same sanitizer mode so ASan/UBSan crash parity holds!)
        cross_x86 = _needs_qemu_x86_64(task.ref_target_arch)
        cross_arm64 = _needs_qemu_aarch64(task.ref_target_arch)
        use_san = (not cross_x86) and (not cross_arm64) and (task.ref_target_arch not in ("x86_64", "aarch64")) and cfg.use_sanitizers
        ref_renamed = rename_function_in_source(task.ref_code, task.func_name, "target_fn")
        ref_unit = "\n".join(p for p in (COMMON_C_HEADERS, task.extra_deps, task.mock_impl_c, ref_renamed) if p)
        ref_c_path = wdir / "ref_unit.c"
        ref_c_path.write_text(ref_unit, encoding="utf-8")
        ref_o_path = wdir / "ref.o"
        drv_ref_o = wdir / "driver_ref.o"
        ref_runner = wdir / "ref_runner"

        if cross_x86:
            cc_ref_o = ["x86_64-linux-gnu-gcc", "-c", f"-{task.opt_level}", "-fwrapv", "-fno-strict-aliasing", "-w", str(ref_c_path), "-o", str(ref_o_path)]
            cc_drv_ref = ["x86_64-linux-gnu-gcc", "-c", "-O1", "-DUSE_ALLOC_WRAP", str(driver_path), "-o", str(drv_ref_o)]
            cc_link_ref = ["x86_64-linux-gnu-gcc", str(ref_o_path), str(drv_ref_o), *ALLOC_WRAP_LINK_FLAGS, "-lm", "-o", str(ref_runner)]
            ref_run_cmd = ["/usr/bin/qemu-x86_64", "-L", "/usr/x86_64-linux-gnu", "/work/ref_runner"]
        elif cross_arm64:
            cc_ref_o = ["aarch64-linux-gnu-gcc", "-c", f"-{task.opt_level}", "-fwrapv", "-fno-strict-aliasing", "-w", str(ref_c_path), "-o", str(ref_o_path)]
            cc_drv_ref = ["aarch64-linux-gnu-gcc", "-c", "-O1", "-DUSE_ALLOC_WRAP", str(driver_path), "-o", str(drv_ref_o)]
            cc_link_ref = ["aarch64-linux-gnu-gcc", str(ref_o_path), str(drv_ref_o), *ALLOC_WRAP_LINK_FLAGS, "-lm", "-o", str(ref_runner)]
            ref_run_cmd = ["/usr/bin/qemu-aarch64", "-L", "/usr/aarch64-linux-gnu", "/work/ref_runner"]
        elif task.ref_target_arch in ("x86_64", "aarch64"):
            cc_ref_o = ["gcc", "-c", f"-{task.opt_level}", "-fwrapv", "-fno-strict-aliasing", "-w", str(ref_c_path), "-o", str(ref_o_path)]
            cc_drv_ref = ["gcc", "-c", "-O1", "-DUSE_ALLOC_WRAP", str(driver_path), "-o", str(drv_ref_o)]
            cc_link_ref = ["gcc", str(ref_o_path), str(drv_ref_o), *ALLOC_WRAP_LINK_FLAGS, "-lm", "-o", str(ref_runner)]
            ref_run_cmd = ["/work/ref_runner"]
        elif use_san:
            san_flags = [
                "-fsanitize=address,undefined",
                "-fno-sanitize=signed-integer-overflow",
                "-fwrapv",
                "-fno-sanitize-recover=all",
                "-fno-omit-frame-pointer",
            ]
            cc_ref_o = ["clang", "-c", "-O0", "-fno-strict-aliasing", "-w", *san_flags, str(ref_c_path), "-o", str(ref_o_path)]
            cc_drv_ref = ["clang", "-c", "-O1", str(driver_path), "-o", str(drv_ref_o)]
            cc_link_ref = ["clang", *san_flags, str(ref_o_path), str(drv_ref_o), "-lm", "-o", str(ref_runner)]
            ref_run_cmd = ["/work/ref_runner"]
        else:
            cc_ref_o = ["clang", "-c", "-O1", "-fwrapv", "-fno-strict-aliasing", "-w", str(ref_c_path), "-o", str(ref_o_path)]
            cc_drv_ref = ["clang", "-c", "-O1", "-DUSE_ALLOC_WRAP", str(driver_path), "-o", str(drv_ref_o)]
            cc_link_ref = ["clang", str(ref_o_path), str(drv_ref_o), *ALLOC_WRAP_LINK_FLAGS, "-lm", "-o", str(ref_runner)]
            ref_run_cmd = ["/work/ref_runner"]

        for cmd in (cc_ref_o, cc_drv_ref, cc_link_ref):
            rr = run_sandboxed_compile(cmd, wdir, timeout_s=10.0)
            if rr.timed_out or rr.returncode != 0:
                err_txt = "timeout" if rr.timed_out else rr.stderr.decode("utf-8", "ignore")[:400]
                return RewardBreakdown(
                    total_reward=0.0,
                    compiled=False,
                    compile_error=f"REF_OBJ_ERROR: {err_txt}",
                    length_ratio=len_ratio,
                )

        # Execute stripped ref binary under cand_sig on the 48 blind probe inputs
        stdin_data = pack_input_batch(all_inputs)
        ref_exec = run_sandboxed(
            ref_run_cmd, wdir, timeout_s=8.0, memory_max="512M", tasks_max=32, stdin_bytes=stdin_data
        )
        if ref_exec.timed_out:
            ref_outs = [CaseOutput(OUTCOME_TIMEOUT, 14, False, 0) for _ in all_inputs]
        else:
            parsed_ref = parse_output_batch(ref_exec.stdout, len(all_inputs), out_specs)
            if parsed_ref is None:
                ref_outs = [CaseOutput(OUTCOME_CRASH, ref_exec.returncode, False, 0) for _ in all_inputs]
            else:
                ref_outs = parsed_ref

        # Tier 2b: Compile & execute candidate under cand_sig on the SAME blind probe inputs (symmetric sanitizer!)
        cand_res = compile_and_run_single(
            cand_code,
            cand_sig,
            all_inputs,
            extra_deps=task.extra_deps,
            mock_impl_c=task.mock_impl_c,
            sanitizers=use_san,
            opt_level="O0",
            target_arch="native",
        )
        if not cand_res.compiled or cand_res.outputs is None:
            return RewardBreakdown(
                total_reward=0.0,
                compiled=False,
                compile_error=cand_res.compile_error,
                length_ratio=len_ratio,
                compile_ms=cand_res.compile_ms,
                counterexample_desc=_format_compile_failure_desc(cand_code, cand_res.compile_error),
            )

        # ABI mismatch check: if calling stripped ref.o with cand_sig crashed on >75% of blind inputs
        # while the candidate itself did NOT mirror those crashes (e.g. wrong pointer vs scalar signature)!
        # If cand ALSO crashes symmetrically on the same inputs (true OOB/crash-parity function), score normally.
        n_total = len(ref_outs)
        n_ref_crash = sum(1 for o in ref_outs if o.outcome == OUTCOME_CRASH)
        n_cand_crash = sum(1 for o in cand_res.outputs if o.outcome == OUTCOME_CRASH)
        if n_total > 0 and (n_ref_crash / n_total) > 0.75 and n_cand_crash < max(1, int(0.5 * n_ref_crash)):
            abi_msg = (
                f"ABI Mismatch: calling the stripped binary with your inferred signature "
                f"'{cand_sig.c_prototype(cand_sig.name)}' crashed (SIGSEGV/fault) on {n_ref_crash}/{n_total} inputs "
                f"while your candidate crashed on only {n_cand_crash}/{n_total}; "
                f"verify pointer vs scalar types and parameter order."
            )
            if trunc:
                abi_msg = _truncation_hint(cand_code) + "\n" + abi_msg
            return RewardBreakdown(
                total_reward=cfg.compile_bonus,
                compiled=True,
                all_match=False,
                n_valid_ref_cases=0,
                n_crash_cases=n_ref_crash,
                crash_parity_rate=0.0,
                length_ratio=len_ratio,
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                counterexample_desc=abi_msg,
            )

        return _compute_breakdown_from_outputs(
            cand_code,
            probe_task,
            cfg,
            all_inputs,
            n_normal,
            ref_outs,
            cand_res,
            len_ratio,
            split="cegar_probe",
            out_specs=out_specs,
        )
    finally:
        cleanup_workdir(wdir)

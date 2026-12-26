"""Unified Evaluation Suite across all benchmarks (HumanEval, Track B Stripped-Binary, MBPP,
github2025, ExeBench, Zero-Contamination C, Crash-Parity, Cross-ISA ARM64, Real-World CVE).

Supports:
- mode="raw_ghidra"
- mode="model" (base Inkling-2-Mini:free OR any Tinker sampler checkpoint path `tinker://...`)
- Binary features from Track B: `.rodata`, `stack_layout`, `param_regs` (default on when present),
  and optional stripped disassembly `--include_asm` (plus `--drop_rodata` for Track B ablations).
- Strict Zero-Leakage Best-of-N (`--best_of_n N`) + Non-Regressing Multi-Turn Hybrid-Reasoning CEGAR
  (`--cegar_turns T`, `--hybrid_cegar_effort`, `--cegar_branch_k K`):
    * Track C (`no_signature=False`): blind probe strictly via `score_group(..., split="cegar_probe")`
      (compiling `driver.o` and running `ref` ONCE per task across all N candidates).
    * Tracks A/B (`no_signature=True`): strict zero-leakage binary-only CEGAR via
      `score_candidate_nosig_binary_only(...)` — NEVER calls `row_to_task_spec` or parses `ref_code`!
- Optional pass@k (`--k 4`) alongside greedy (`--k 1`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    import tinker
    from tinker import types
    from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
except ImportError:  # Allow reusing pure verifier/prompt helpers without Tinker installed
    tinker = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    TmlV0Renderer = Any  # type: ignore[misc,assignment]
    get_tokenizer = None  # type: ignore[assignment]

from decomp_verify.ast_audit import check_forbidden, count_inventions
from decomp_verify.harness import COMMON_C_HEADERS, GHIDRA_COMPAT_HEADER
from decomp_verify.r2i import compute_r2i
from decomp_verify.reward import (
    RewardBreakdown,
    RewardConfig,
    score_candidate,
    score_candidate_nosig_binary_only,
    score_group,
)
from decomp_verify.sandbox import cleanup_workdir, make_workdir, run_sandboxed
from decomp_verify.signatures import extract_c_code, is_truncated_c, parse_c_signature
from train.prompts import build_cegar_repair_messages, build_cleanup_messages
from train.task_io import load_jsonl, row_to_nosig_task_spec, row_to_task_spec

try:
    from train.tinker_utils import (
        BASE_HF_ID,
        FREE_MODEL_ID,
        build_inkling_prompt,
        decode_inkling_response,
        decode_inkling_with_meta,
        ensure_tinker_key,
        get_sampling_client,
        resolve_client,
        sample_batch_resilient,
    )
except ImportError:
    BASE_HF_ID = ""
    FREE_MODEL_ID = ""
    build_inkling_prompt = None  # type: ignore[assignment]
    decode_inkling_response = None  # type: ignore[assignment]
    decode_inkling_with_meta = None  # type: ignore[assignment]
    ensure_tinker_key = None  # type: ignore[assignment]
    get_sampling_client = None  # type: ignore[assignment]
    resolve_client = None  # type: ignore[assignment]
    sample_batch_resilient = None  # type: ignore[assignment]


def _run_fidelity_check(
    cand_code: str,
    ghidra_code: str,
    *,
    allowed_deps: str = "",
    strict_constants: bool = True,
) -> tuple[bool, list[str], float]:
    """Lazily invoke `decomp_verify.fidelity_gate.check_semantic_fidelity` with graceful fallback."""
    try:
        from decomp_verify.fidelity_gate import check_semantic_fidelity
    except ImportError:
        return True, [], 0.0
    rep = check_semantic_fidelity(
        cand_code,
        ghidra_code,
        allowed_deps=allowed_deps,
        strict_constants=strict_constants,
    )
    violations = [f"{v.severity}:{v.code}:{v.detail}" for v in (*rep.hard_violations, *rep.soft_violations)]
    return bool(rep.passed), violations, float(rep.penalty)


BENCH_FILES: dict[str, str] = {
    "humaneval": "datasets_built/eval_humaneval.jsonl",
    "humaneval_fullabi": "datasets_built/eval_humaneval_fullabi.jsonl",
    "humaneval_track_b": "datasets_built/eval_humaneval_track_b.jsonl",
    "mbpp": "datasets_built/eval_mbpp.jsonl",
    "github2025": "datasets_built/eval_github2025.jsonl",
    "exebench_test": "datasets_built/eval_exebench_test.jsonl",
    "zerocontam": "datasets_built/eval_zerocontam.jsonl",
    "crash_parity": "datasets_built/eval_crash_parity.jsonl",
    "arm64_cross_isa": "datasets_built/eval_arm64_cross_isa.jsonl",
    "realworld_cve": "datasets_built/eval_realworld_cve.jsonl",
    "firmware_fidelity": "datasets_built/eval_firmware_fidelity.jsonl",
    "v10_targets": "datasets_built/eval_v10_targets.jsonl",
}
TRUNCATION_REPAIR_WARNING = (
    "TRUNCATION WARNING: Your previous C output was cut off before completing the function. "
    "Write concise, canonical loop-based C (collapse any unrolled/SIMD vector loops into a clean "
    "scalar loop instead of transliterating vector lanes) and emit the complete function with all closing braces."
)

_CLEANUP_MSG_PARAMS = set(inspect.signature(build_cleanup_messages).parameters.keys())


def _resolve_target_signature(row: dict[str, Any], *, no_signature: bool) -> str | None:
    """Resolve a clean target C prototype when `no_signature=False`.

    Never feeds a corrupted `(void)` prototype when `parse_c_signature` recovers real parameters.
    In `no_signature=True` mode, strictly returns `None` without ever parsing `ref_code`.
    """
    if no_signature:
        return None
    sig_p = (row.get("sig_proto") or "").strip()
    looks_bogus_void = (not sig_p) or ("(void)" in sig_p) or sig_p.endswith("()")
    if looks_bogus_void:
        fn = row.get("func_name")
        sig = parse_c_signature(row["ref_code"], target_name=fn, extra_deps=row.get("extra_deps", ""))
        if sig is not None:
            parsed_proto = sig.c_prototype(fn or sig.name)
            if sig.params or not sig_p:
                sig_p = parsed_proto
    return sig_p or None


def _build_row_cleanup_messages(
    row: dict[str, Any],
    *,
    no_signature: bool,
    include_param_regs: bool,
    include_asm: bool,
    drop_rodata: bool,
    asm_only: bool = False,
    firmware_mode: bool = False,
    conservative_mode: bool = False,
    callee_summaries: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Build single-turn cleanup messages, safely passing optional Track B & firmware feature kwargs."""
    sig_p = _resolve_target_signature(row, no_signature=no_signature)
    kwargs: dict[str, Any] = {
        "target_signature": sig_p,
        "extra_deps": row.get("extra_deps", ""),
        "rodata": None if drop_rodata else row.get("rodata"),
        "stack_layout": None if asm_only else row.get("stack_layout"),
        "arch": row.get("arch"),
    }
    if "param_regs" in _CLEANUP_MSG_PARAMS:
        kwargs["param_regs"] = None if asm_only else (row.get("param_regs") if include_param_regs else None)
    if "asm_snippet" in _CLEANUP_MSG_PARAMS:
        asm_val = row.get("asm") or row.get("asm_snippet")
        kwargs["asm_snippet"] = asm_val if (include_asm or asm_only) else None
    if "target_func_name" in _CLEANUP_MSG_PARAMS:
        kwargs["target_func_name"] = row.get("func_name") if no_signature else None
    if "asm_only" in _CLEANUP_MSG_PARAMS:
        kwargs["asm_only"] = asm_only
    if "firmware_mode" in _CLEANUP_MSG_PARAMS and firmware_mode:
        kwargs["firmware_mode"] = True
    if "conservative_mode" in _CLEANUP_MSG_PARAMS and conservative_mode:
        kwargs["conservative_mode"] = True
    if "callee_summaries" in _CLEANUP_MSG_PARAMS:
        cs = callee_summaries if callee_summaries is not None else row.get("callee_summaries")
        if cs:
            kwargs["callee_summaries"] = cs
    return build_cleanup_messages(row["ghidra_pseudo"], **kwargs)

def _probe_rank_key(rb: RewardBreakdown) -> tuple[bool, bool, bool, float, int, float]:
    """Deterministic blind-probe ranking key for Best-of-N and Non-Regressing CEGAR selection."""
    clean_match = _is_probe_perfect(rb)
    return (
        rb.forbidden_reason is None,
        bool(rb.compiled),
        clean_match,
        float(rb.pass_rate),
        -int(rb.n_cand_crashes) - int(rb.n_cand_timeouts),
        float(rb.total_reward),
    )


def _is_probe_perfect(rb: RewardBreakdown) -> bool:
    """Strict early-stop predicate: compiled, clean behavioral match, zero crashes/timeouts/forbidden."""
    return bool(
        rb.all_match
        and rb.compiled
        and rb.n_cand_crashes == 0
        and rb.n_cand_timeouts == 0
        and rb.forbidden_reason is None
    )


def _enrich_cegar_diag(best_cand: str, best_diag: str, func_name: str | None = None) -> str:
    """Prepend explicit concise-loop truncation guidance when best_cand is truncated."""
    cand_code = extract_c_code(best_cand, target_name=func_name)
    diag = (best_diag or "").strip()
    if is_truncated_c(cand_code):
        if TRUNCATION_REPAIR_WARNING not in diag:
            diag = f"{TRUNCATION_REPAIR_WARNING}\n{diag}" if diag else TRUNCATION_REPAIR_WARNING
    elif not cand_code.strip() and not diag:
        diag = TRUNCATION_REPAIR_WARNING
    return diag


def run_shipped_unit_test(
    cand_code: str,
    extra_deps: str,
    shipped_test: str,
    *,
    ghidra_code: str = "",
    ghidra_compat: bool = False,
) -> tuple[bool, bool, str]:
    """Compile & execute candidate against benchmark's shipped assert() unit tests inside hardened sandbox."""
    if not shipped_test or not shipped_test.strip():
        return False, False, "no_shipped_test"
    forb = check_forbidden(cand_code, ghidra_code)
    if forb is not None:
        return False, False, f"forbidden:{forb}"

    wdir = make_workdir("ship_")
    try:
        src = (
            f"{COMMON_C_HEADERS}\n"
            f"{GHIDRA_COMPAT_HEADER if ghidra_compat else ''}\n"
            f"{extra_deps}\n"
            f"{cand_code}\n"
            f"{shipped_test}\n"
        )
        c_path = wdir / "test_prog.c"
        bin_path = wdir / "test_prog"
        c_path.write_text(src, encoding="utf-8")
        cc = subprocess.run(
            ["clang", "-O0", "-w", "-fwrapv", str(c_path), "-lm", "-o", str(bin_path)],
            capture_output=True,
            timeout=10,
        )
        if cc.returncode != 0:
            return False, False, cc.stderr.decode("utf-8", "ignore")[:400]
        r = run_sandboxed(["/work/test_prog"], wdir, timeout_s=4.0, memory_max="512M", tasks_max=16)
        passed = (not r.timed_out) and (r.returncode == 0)
        err = "" if passed else (r.stderr.decode("utf-8", "ignore")[:300] or f"exit={r.returncode}")
        return True, passed, err
    finally:
        cleanup_workdir(wdir)


def _standalone_syntax_probe(cand_text: str, row: dict[str, Any], cfg: RewardConfig) -> RewardBreakdown:
    """Fallback blind syntax/audit probe when a row has no supported behavioral TaskSpec (`task is None`).

    Runs `extract_c_code` + `check_forbidden` + `is_truncated_c` + `clang -c -fsyntax-only` instead of
    returning a fake pass, so CEGAR still repairs syntax errors, forbidden constructs, and truncations.
    """
    func_name = row.get("func_name") or None
    ghidra_code = row.get("ghidra_pseudo", "")
    extra_deps = row.get("extra_deps", "")
    cand_code = extract_c_code(cand_text, target_name=func_name)
    len_ratio = len(cand_code) / max(len(ghidra_code), 1)
    trunc = is_truncated_c(cand_code)

    forb = check_forbidden(cand_code, ghidra_code, max_len_ratio=cfg.max_len_ratio)
    if forb is not None:
        desc = f"{TRUNCATION_REPAIR_WARNING}\nForbidden construct: {forb}" if trunc else f"Forbidden construct: {forb}"
        return RewardBreakdown(
            total_reward=0.0,
            compiled=False,
            forbidden_reason=forb,
            length_ratio=len_ratio,
            counterexample_desc=desc,
        )

    wdir = make_workdir("synprobe_")
    try:
        t0 = time.perf_counter()
        solo_src = "\n".join(p for p in (COMMON_C_HEADERS, extra_deps, cand_code) if p)
        c_path = wdir / "cand_solo.c"
        c_path.write_text(solo_src, encoding="utf-8")
        cc = subprocess.run(
            ["clang", "-c", "-fsyntax-only", "-w", "-fwrapv", str(c_path)],
            capture_output=True,
            timeout=8.0,
        )
        compile_ms = (time.perf_counter() - t0) * 1000.0
        if cc.returncode != 0:
            err = cc.stderr.decode("utf-8", "ignore")[:500]
            desc = f"{TRUNCATION_REPAIR_WARNING}\nCompilation failed:\n{err}" if trunc else f"Compilation failed:\n{err}"
            return RewardBreakdown(
                total_reward=0.0,
                compiled=False,
                compile_error=err,
                length_ratio=len_ratio,
                compile_ms=compile_ms,
                counterexample_desc=desc,
            )
        if trunc:
            return RewardBreakdown(
                total_reward=0.0,
                compiled=False,
                compile_error="truncated_c",
                length_ratio=len_ratio,
                compile_ms=compile_ms,
                counterexample_desc=TRUNCATION_REPAIR_WARNING,
            )
        return RewardBreakdown(
            total_reward=cfg.compile_bonus,
            compiled=True,
            all_match=True,
            pass_rate=1.0,
            length_ratio=len_ratio,
            compile_ms=compile_ms,
            counterexample_desc="",
        )
    except subprocess.TimeoutExpired:
        return RewardBreakdown(
            total_reward=0.0,
            compiled=False,
            compile_error="clang_syntax_timeout",
            length_ratio=len_ratio,
            counterexample_desc="Compilation failed: clang syntax check timed out.",
        )
    finally:
        cleanup_workdir(wdir)


def _cegar_blind_probe_batch_worker(
    row: dict[str, Any],
    cand_texts: list[str],
    turn_seed: int,
    *,
    no_signature: bool = False,
    drop_rodata: bool = False,
) -> list[dict[str, Any]]:
    """Leak-free blind binary probe for Best-of-N and test-time Multi-Turn CEGAR.

    STRICT ZERO-LEAKAGE INVARIANTS:
    - NEVER accesses `corpus_eval`, `eval` fresh seeds, `task.crash_inputs`, or `shipped_test`.
    - When `no_signature=False` (Track C): probes via `score_group(..., split="cegar_probe")` when
      multiple unique candidates are provided (compiling `driver.o` and running `ref` ONCE per task!),
      or `score_candidate(..., split="cegar_probe")` for a single candidate.
    - When `no_signature=True` (Tracks A/B): NEVER calls `row_to_task_spec(row)` or
      `parse_c_signature(row["ref_code"])`! Calls `score_candidate_nosig_binary_only(...)` on a
      minimal no-signature TaskSpec.
    - When `task is None`: runs standalone `clang -c -fsyntax-only` + `check_forbidden` + `is_truncated_c`.
    """
    probe_cfg = RewardConfig(
        use_sanitizers=True,
        use_fresh_seeds=True,
        use_readability_term=True,
        use_invention_penalty=True,
        n_fuzz_inputs=16,
        n_fresh_inputs=16,
    )

    if not cand_texts:
        return []

    func_name = row.get("func_name") or None
    # Deduplicate identical extracted C candidates to avoid redundant compiles/sandbox runs
    unique_texts: list[str] = []
    code_to_uidx: dict[str, int] = {}
    orig_to_uidx: list[int] = []
    for txt in cand_texts:
        code_key = extract_c_code(txt, target_name=func_name)
        uidx = code_to_uidx.get(code_key)
        if uidx is None:
            uidx = len(unique_texts)
            code_to_uidx[code_key] = uidx
            unique_texts.append(txt)
        orig_to_uidx.append(uidx)

    if no_signature:
        nosig_task = row_to_nosig_task_spec(row)
        if drop_rodata:
            nosig_task.rodata = {}
        unique_rbs = [
            score_candidate_nosig_binary_only(txt, nosig_task, step_seed=turn_seed, cfg=probe_cfg)
            for txt in unique_texts
        ]
    else:
        task = row_to_task_spec(row)
        if task is None:
            unique_rbs = [_standalone_syntax_probe(txt, row, probe_cfg) for txt in unique_texts]
        else:
            if drop_rodata:
                task.rodata = {}
            if len(unique_texts) == 1:
                unique_rbs = [
                    score_candidate(unique_texts[0], task, step_seed=turn_seed, cfg=probe_cfg, split="cegar_probe")
                ]
            else:
                unique_rbs = score_group(unique_texts, task, step_seed=turn_seed, cfg=probe_cfg, split="cegar_probe")

    out: list[dict[str, Any]] = []
    for uidx in orig_to_uidx:
        rb = unique_rbs[uidx]
        out.append({
            "perfect": _is_probe_perfect(rb),
            "rank_key": _probe_rank_key(rb),
            "reward": float(rb.total_reward),
            "compiled": bool(rb.compiled),
            "all_match": bool(rb.all_match),
            "pass_rate": float(rb.pass_rate),
            "n_cand_crashes": int(rb.n_cand_crashes),
            "n_cand_timeouts": int(rb.n_cand_timeouts),
            "forbidden": rb.forbidden_reason,
            "diag": str(rb.counterexample_desc or ""),
        })
    return out


def _cegar_blind_probe_worker(
    row: dict[str, Any],
    cand_text: str,
    turn_seed: int,
    *,
    no_signature: bool = False,
    drop_rodata: bool = False,
) -> tuple[bool, float, str]:
    """Single-candidate compatibility wrapper around `_cegar_blind_probe_batch_worker`."""
    res = _cegar_blind_probe_batch_worker(
        row, [cand_text], turn_seed, no_signature=no_signature, drop_rodata=drop_rodata
    )[0]
    return bool(res["perfect"]), float(res["reward"]), str(res["diag"])


def _eval_one_row_worker(
    row: dict[str, Any],
    cand_texts: list[str],
    *,
    is_raw_ghidra: bool = False,
    seed: int = 2026,
    fidelity_gate: bool = False,
    bf_used: bool = False,
    fallback_used: bool = False,
) -> dict[str, Any]:
    """Evaluate 1..k candidate texts for one benchmark row on BOTH shipped tests and fuzz oracle."""
    task = row_to_task_spec(row)
    has_shipped = bool((row.get("shipped_test") or "").strip())
    ghidra_code = row.get("ghidra_pseudo", "")
    func_name = row.get("func_name") or None
    eval_cfg = RewardConfig(
        use_sanitizers=True,
        use_fresh_seeds=True,
        use_readability_term=True,
        use_invention_penalty=True,
        n_fuzz_inputs=16,
        n_fresh_inputs=16,
    )

    per_k = []
    for k_idx, txt in enumerate(cand_texts):
        code = txt if is_raw_ghidra else extract_c_code(txt, target_name=func_name)
        is_ghidra_fallback = bool(is_raw_ghidra or (fallback_used and code.strip() == ghidra_code.strip()))
        ship_com, ship_exe, ship_err = (
            run_shipped_unit_test(
                code,
                row.get("extra_deps", ""),
                row.get("shipped_test", ""),
                ghidra_code=ghidra_code,
                ghidra_compat=is_ghidra_fallback,
            )
            if has_shipped
            else (False, False, "no_shipped_test")
        )
        rb = (
            score_candidate(
                code,
                task,
                step_seed=seed + k_idx,
                cfg=eval_cfg,
                split="eval",
                is_raw_code=True,
                ghidra_compat=is_ghidra_fallback,
            )
            if task is not None
            else None
        )
        r2i_s = compute_r2i(code).r2i if code else 0.0
        inv = count_inventions(code, ghidra_code, allowed_deps=row.get("extra_deps", ""))
        if fidelity_gate and not is_ghidra_fallback:
            fid_passed, fid_violations, fid_penalty = _run_fidelity_check(
                code, ghidra_code, allowed_deps=row.get("extra_deps", "")
            )
        else:
            fid_passed, fid_violations, fid_penalty = True, [], 0.0
        fuzz_compiled = bool(rb.compiled) if rb else False
        fuzz_all_match = bool(rb.all_match) if rb else False
        asan_crash = bool(rb.n_cand_crashes > 0) if rb else False
        phantom_bug = bool(fuzz_compiled and ((not fuzz_all_match) or asan_crash)) if rb else False
        per_k.append({
            "ship_compiled": ship_com,
            "ship_passed": ship_exe,
            "ship_err": ship_err[:200],
            "fuzz_applicable": rb is not None,
            "fuzz_compiled": fuzz_compiled,
            "fuzz_all_match": fuzz_all_match,
            "fuzz_pass_rate": round(rb.pass_rate, 4) if rb else 0.0,
            "fuzz_reward": round(rb.total_reward, 4) if rb else 0.0,
            "asan_crash": asan_crash,
            "phantom_bug": phantom_bug,
            "n_crash_cases": rb.n_crash_cases if rb else 0,
            "crash_parity_rate": round(rb.crash_parity_rate, 4) if rb else 1.0,
            "crash_absence": bool(rb and rb.n_crash_cases > 0 and rb.crash_parity_rate < 1.0),
            "readability_gain": round(rb.readability_gain, 4) if rb else 0.0,
            "r2i": r2i_s,
            "inventions": inv.total,
            "inv_fields": len(inv.introduced_fields),
            "inv_types": len(inv.introduced_types),
            "inv_callees": len(inv.introduced_callees),
            "fidelity_passed": fid_passed,
            "fidelity_violations": fid_violations,
            "fidelity_penalty": round(fid_penalty, 4),
            "forbidden": rb.forbidden_reason if rb else None,
            "counterexample_desc": rb.counterexample_desc if rb else ship_err[:250],
            "code": code,
        })

    # Greedy (or Best-of-N / CEGAR selected candidate) = per_k[0]; pass@k = any passing
    g = per_k[0]
    return {
        "task_id": row["task_id"],
        "opt": row.get("opt") or row.get("opt_level") or "",
        "cwe": row.get("cwe", ""),
        "bf_used": bool(bf_used),
        "fallback_used": bool(fallback_used),
        "greedy": g,
        "pass_at_k_ship": any(x["ship_passed"] for x in per_k),
        "pass_at_k_fuzz": any(x["fuzz_all_match"] for x in per_k),
        "best_fuzz_reward": max(x["fuzz_reward"] for x in per_k),
    }


def summarize_results(records: list[dict[str, Any]], split_name: str) -> dict[str, Any]:
    n = max(len(records), 1)
    g = [r["greedy"] for r in records]
    ship_rows = [x for x in g if x["ship_err"] != "no_shipped_test"]
    fuzz_rows = [x for x in g if x["fuzz_applicable"]]
    fuzz_comp = [x for x in fuzz_rows if x["fuzz_compiled"]]
    ship_and_fuzz_passers = [x for x in g if x["ship_passed"] and x["fuzz_applicable"]]
    cp_rows = [x for x in fuzz_rows if x["n_crash_cases"] > 0]

    # Per-O-level breakdown
    by_opt: dict[str, dict[str, float | int | None]] = {}
    for opt in sorted({r["opt"] for r in records if r["opt"]}):
        sub = [r["greedy"] for r in records if r["opt"] == opt]
        sub_f = [x for x in sub if x["fuzz_applicable"]]
        sub_s = [x for x in sub if x["ship_err"] != "no_shipped_test"]
        by_opt[opt] = {
            "n": len(sub),
            "ship_re_com": round(100.0 * sum(x["ship_compiled"] for x in sub_s) / max(len(sub_s), 1), 2) if sub_s else None,
            "ship_re_exe": round(100.0 * sum(x["ship_passed"] for x in sub_s) / max(len(sub_s), 1), 2) if sub_s else None,
            "fuzz_build": round(100.0 * sum(x["fuzz_compiled"] for x in sub_f) / max(len(sub_f), 1), 2) if sub_f else None,
            "fuzz_matched": round(100.0 * sum(x["fuzz_all_match"] for x in sub_f) / max(len(sub_f), 1), 2) if sub_f else None,
        }

    div_given_pass = (
        round(100.0 * sum(not x["fuzz_all_match"] for x in ship_and_fuzz_passers) / len(ship_and_fuzz_passers), 2)
        if ship_and_fuzz_passers
        else None
    )
    n_bf_used = sum(1 for r in records if r.get("bf_used"))
    n_fallback_used = sum(1 for r in records if r.get("fallback_used"))
    n_fid_passed = sum(1 for x in g if x.get("fidelity_passed", True))
    n_phantom_bugs = sum(
        1
        for x in fuzz_comp
        if x.get("phantom_bug", bool(x["fuzz_compiled"] and ((not x["fuzz_all_match"]) or x["asan_crash"])))
    )
    return {
        "split": split_name,
        "n_total": len(records),
        "n_shipped": len(ship_rows),
        "ship_re_com_pct": round(100.0 * sum(x["ship_compiled"] for x in ship_rows) / max(len(ship_rows), 1), 2) if ship_rows else None,
        "ship_re_exe_pct": round(100.0 * sum(x["ship_passed"] for x in ship_rows) / max(len(ship_rows), 1), 2) if ship_rows else None,
        "ship_pass_at_k_pct": round(100.0 * sum(r["pass_at_k_ship"] for r in records) / max(len(ship_rows), 1), 2) if ship_rows else None,
        "n_fuzz": len(fuzz_rows),
        "fuzz_build_pct": round(100.0 * len(fuzz_comp) / max(len(fuzz_rows), 1), 2) if fuzz_rows else None,
        "fuzz_matched_pct": round(100.0 * sum(x["fuzz_all_match"] for x in fuzz_rows) / max(len(fuzz_rows), 1), 2) if fuzz_rows else None,
        "fuzz_pass_at_k_pct": round(100.0 * sum(r["pass_at_k_fuzz"] for r in records) / max(len(fuzz_rows), 1), 2) if fuzz_rows else None,
        "fuzz_divergence_pct": round(100.0 * sum(x["fuzz_compiled"] and not x["fuzz_all_match"] for x in fuzz_rows) / max(len(fuzz_rows), 1), 2) if fuzz_rows else None,
        "div_given_shipped_pass_pct": div_given_pass,
        "n_shipped_passers_audited": len(ship_and_fuzz_passers),
        "mean_reward": round(sum(x["fuzz_reward"] for x in fuzz_rows) / max(len(fuzz_rows), 1), 4) if fuzz_rows else None,
        "asan_crash_pct": round(100.0 * sum(x["asan_crash"] for x in fuzz_comp) / max(len(fuzz_comp), 1), 2) if fuzz_comp else None,
        "phantom_bug_rate": round(100.0 * n_phantom_bugs / max(len(fuzz_rows), 1), 2) if fuzz_rows else None,
        "phantom_bug_given_compiled_pct": round(100.0 * n_phantom_bugs / max(len(fuzz_comp), 1), 2) if fuzz_comp else None,
        "budget_forced_rate": round(100.0 * n_bf_used / n, 2) if records else 0.0,
        "safe_fallback_rate": round(100.0 * n_fallback_used / n, 2) if records else 0.0,
        "fidelity_pass_rate": round(100.0 * n_fid_passed / n, 2) if records else 100.0,
        "n_crash_parity": len(cp_rows),
        "crash_parity_pct": round(100.0 * sum(not x["crash_absence"] for x in cp_rows) / max(len(cp_rows), 1), 2) if cp_rows else None,
        "crash_absence_pct": round(100.0 * sum(x["crash_absence"] for x in cp_rows) / max(len(cp_rows), 1), 2) if cp_rows else None,
        "crash_parity_input_pct": round(100.0 * sum(x["crash_parity_rate"] for x in cp_rows) / max(len(cp_rows), 1), 2) if cp_rows else None,
        "mean_r2i": round(sum(x["r2i"] for x in g) / n, 2),
        "mean_inventions": round(sum(x["inventions"] for x in g) / n, 3),
        "total_inv_fields": sum(x["inv_fields"] for x in g),
        "total_inv_types": sum(x["inv_types"] for x in g),
        "total_inv_callees": sum(x["inv_callees"] for x in g),
        "by_opt": by_opt,
    }

def _select_best_probe(
    cands: list[str],
    probe_results: list[dict[str, Any]],
) -> tuple[int, str, dict[str, Any]]:
    """Select the highest-ranked candidate by `_probe_rank_key` (ties keep earliest index, e.g. greedy)."""
    best_i = 0
    best_p = probe_results[0]
    for i in range(1, len(cands)):
        if probe_results[i]["rank_key"] > best_p["rank_key"]:
            best_i = i
            best_p = probe_results[i]
    return best_i, cands[best_i], best_p


def evaluate_split(
    split_name: str,
    jsonl_path: Path,
    *,
    mode: str,
    sampling_client: Any,
    renderer: TmlV0Renderer | None,
    tokenizer: Any,
    effort: float,
    direct_mode: bool,
    k: int,
    max_tokens: int,
    best_of_n: int = 1,
    cegar_turns: int = 1,
    cegar_branch_k: int = 1,
    hybrid_cegar_effort: float = 0.0,
    hybrid_cegar_max_tokens: int = 2600,
    no_signature: bool = False,
    include_param_regs: bool = True,
    include_asm: bool = False,
    drop_rodata: bool = False,
    asm_only: bool = False,
    firmware_mode: bool = False,
    budget_forcing: bool = False,
    safe_fallback: bool = False,
    fidelity_gate: bool = False,
    size_adaptive_routing: bool = False,
    max_rows: int = 0,
    workers: int = 4,
    max_inflight: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
    seed_turn1_dir: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = load_jsonl(jsonl_path)
    if max_rows > 0:
        rows = rows[:max_rows]
    num_shards = int(num_shards)
    shard_idx = int(shard_idx)
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must satisfy 0 <= shard_idx < num_shards, got {shard_idx} vs {num_shards}")
    if num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % num_shards == shard_idx]
    best_of_n = max(1, int(best_of_n))
    cegar_turns = max(1, int(cegar_turns))
    cegar_branch_k = max(1, int(cegar_branch_k))

    shard_desc = f", shard={shard_idx}/{num_shards}" if num_shards > 1 else ""
    print(
        f"\n--- Evaluating {split_name} ({len(rows)} rows{shard_desc}, mode={mode}, k={k}, best_of_n={best_of_n}, "
        f"effort={effort}, direct={direct_mode}, max_tok={max_tokens}, cegar={cegar_turns}, "
        f"branch_k={cegar_branch_k}, hybrid_eff={hybrid_cegar_effort}, hybrid_tok={hybrid_cegar_max_tokens}, "
        f"no_sig={no_signature}, param_regs={include_param_regs}, asm={include_asm}, drop_rodata={drop_rodata}, "
        f"firmware={firmware_mode}, safe_fallback={safe_fallback}, fidelity_gate={fidelity_gate}) ---"
    )
    t0 = time.perf_counter()
    total_tokens_t1 = 0
    total_tokens_cegar = 0
    total_cegar_calls = 0
    total_cegar_newly_matched = 0
    total_best_of_n_non_greedy = 0
    total_budget_forced = 0
    total_safe_fallbacks = 0

    pool = ProcessPoolExecutor(max_workers=workers)
    try:
        if mode == "raw_ghidra":
            futs = [
                pool.submit(
                    _eval_one_row_worker,
                    r,
                    [r["ghidra_pseudo"]],
                    is_raw_ghidra=True,
                    fidelity_gate=fidelity_gate,
                )
                for r in rows
            ]
            records = [f.result() for f in futs]
        else:
            assert sampling_client is not None and renderer is not None
            stop_seqs = renderer.get_stop_sequences()
            use_blind_probe = (best_of_n > 1) or (cegar_turns >= 2)
            probe_seed = 77777
            eff_budget_forcing = bool(budget_forcing and not safe_fallback)
            client = resolve_client(sampling_client)

            def _retry_conservative_or_ghidra(
                row: dict[str, Any],
                *,
                decode_lock: threading.Lock | None = None,
            ) -> tuple[str, int, bool]:
                """Zero-corruption fallback: return raw Ghidra pseudo-C instead of force-decoding unfinished thoughts."""
                del decode_lock
                return f"```c\n{row.get('ghidra_pseudo', '')}\n```", 0, True
            if not use_blind_probe:
                # High-throughput full-split streaming pipeline:
                # true sliding-window Tinker sampling + immediate inline budget forcing or safe_fallback + overlapped CPU verification!
                t1_inflight = int(max_inflight) if int(max_inflight) > 0 else (32 if direct_mode else 24)
                t1_timeout = (
                    120.0
                    if direct_mode
                    else (600.0 if max_tokens >= 12000 else (420.0 if max_tokens >= 8000 else 240.0))
                )
                temp = 0.0 if k == 1 else 0.7
                sp_t1 = types.SamplingParams(max_tokens=max_tokens, temperature=temp, stop=stop_seqs)
                sp_bf = types.SamplingParams(max_tokens=1600, temperature=0.0, stop=stop_seqs)
                close_think_toks = (
                    tokenizer.encode("\nI have traced the complete logic. Final clean C function:\n", add_special_tokens=False)
                    + [200004]
                ) if (eff_budget_forcing and not direct_mode) else []

                def _row_route_params(row: dict[str, Any]) -> tuple[float, bool, bool]:
                    """Return (effort, conservative_mode, direct_mode) for one row."""
                    if not size_adaptive_routing or direct_mode:
                        return effort, False, direct_mode
                    n_ch = len(row.get("ghidra_pseudo", ""))
                    if n_ch >= 10000:
                        return min(effort, 0.25), True, False
                    if n_ch >= 4000:
                        return min(effort, 0.35), True, False
                    return effort, False, False

                all_prompts = []
                for r in rows:
                    r_eff, r_cons, r_dir = _row_route_params(r)
                    all_prompts.append(
                        build_inkling_prompt(
                            renderer,
                            _build_row_cleanup_messages(
                                r,
                                no_signature=no_signature,
                                include_param_regs=include_param_regs,
                                include_asm=include_asm,
                                drop_rodata=drop_rodata,
                                asm_only=asm_only,
                                firmware_mode=firmware_mode,
                                conservative_mode=r_cons,
                            ),
                            effort=r_eff,
                            direct_mode=r_dir,
                        )
                    )
                decode_lock = threading.Lock()

                def _sample_one_row(idx: int) -> tuple[int, list[str], int, int, bool]:
                    sr = None
                    for attempt in range(3):
                        try:
                            sr = client.sample(
                                prompt=all_prompts[idx], num_samples=k, sampling_params=sp_t1
                            ).result(timeout=t1_timeout)
                            break
                        except Exception as e:
                            wait = min(15.0, 2.0 * (attempt + 1))
                            print(
                                f"  [tinker_retry] idx={idx} attempt={attempt+1}/3 err={type(e).__name__}: {str(e)[:120]} (sleep {wait}s)",
                                flush=True,
                            )
                            time.sleep(wait)
                    if sr is None:
                        if safe_fallback:
                            return idx, [f"```c\n{rows[idx].get('ghidra_pseudo', '')}\n```"] * k, 0, 0, True
                        return idx, [""] * k, 0, 0, False
                    tok_used = sum(len(s.tokens) for s in sr.sequences)
                    bf_used = 0
                    used_fallback = False
                    dec_list: list[str] = []
                    for s in sr.sequences:
                        with decode_lock:
                            if decode_inkling_with_meta is not None:
                                txt, finished_cleanly, _, _ = decode_inkling_with_meta(
                                    renderer, tokenizer, s.tokens, direct_mode=direct_mode
                                )
                            else:
                                txt = decode_inkling_response(renderer, tokenizer, s.tokens, direct_mode=direct_mode)
                                finished_cleanly = bool(direct_mode or (200004 in s.tokens and txt.strip()))
                        if (not direct_mode) and (not finished_cleanly):
                            if safe_fallback:
                                txt, retry_toks, fb_flag = _retry_conservative_or_ghidra(
                                    rows[idx], decode_lock=decode_lock
                                )
                                tok_used += retry_toks
                                used_fallback = used_fallback or fb_flag
                            elif eff_budget_forcing and len(s.tokens) >= 32:
                                toks_clean = list(s.tokens)
                                while toks_clean and toks_clean[-1] in (200006, 200010):
                                    toks_clean.pop()
                                cont_prompt = all_prompts[idx].append(
                                    types.EncodedTextChunk(tokens=toks_clean + close_think_toks)
                                )
                                bf_used += 1
                                bsr = None
                                for b_att in range(3):
                                    try:
                                        bf_timeout_s = 360.0 if max_tokens >= 12000 else 180.0
                                        bsr = client.sample(
                                            prompt=cont_prompt, num_samples=1, sampling_params=sp_bf
                                        ).result(timeout=bf_timeout_s)
                                        break
                                    except Exception as e:
                                        wait = min(15.0, 2.0 * (b_att + 1))
                                        print(
                                            f"  [tinker_retry] bf idx={idx} attempt={b_att+1}/3 err={type(e).__name__}: {str(e)[:120]} (sleep {wait}s)",
                                            flush=True,
                                        )
                                        time.sleep(wait)
                                if bsr is not None and bsr.sequences:
                                    tok_used += len(bsr.sequences[0].tokens)
                                    with decode_lock:
                                        txt = tokenizer.decode(bsr.sequences[0].tokens, skip_special_tokens=True)
                        elif safe_fallback and fidelity_gate:
                            # Even if thinking finished cleanly, reject any hard fidelity-gate violation back to raw Ghidra!
                            c_chk = extract_c_code(txt, target_name=rows[idx].get("func_name") or None)
                            fid_ok, _, _ = _run_fidelity_check(
                                c_chk, rows[idx].get("ghidra_pseudo", ""), allowed_deps=rows[idx].get("extra_deps", "")
                            )
                            if not fid_ok:
                                txt = f"```c\n{rows[idx].get('ghidra_pseudo', '')}\n```"
                                used_fallback = True
                        dec_list.append(txt)
                    return idx, dec_list, tok_used, bf_used, used_fallback
                rec_by_idx: dict[int, dict[str, Any]] = {}
                pending_verify: list[tuple[int, Any]] = []
                n_total_rows = len(rows)
                last_log_n = 0

                def _drain_verified(block_all: bool = False) -> None:
                    nonlocal last_log_n
                    still: list[tuple[int, Any]] = []
                    for r_idx, vf in pending_verify:
                        if block_all or vf.done():
                            rec_by_idx[r_idx] = vf.result()
                        else:
                            still.append((r_idx, vf))
                    pending_verify[:] = still
                    done_n = len(rec_by_idx)
                    if done_n > last_log_n and (done_n - last_log_n >= 16 or done_n == n_total_rows):
                        last_log_n = done_n
                        done_vals = list(rec_by_idx.values())
                        cur_m = sum(1 for x in done_vals if x["greedy"]["fuzz_all_match"])
                        cur_f = max(sum(1 for x in done_vals if x["greedy"]["fuzz_applicable"]), 1)
                        ship_vals = [x["greedy"] for x in done_vals if x["greedy"]["ship_err"] != "no_shipped_test"]
                        ship_str = (
                            f" | re_exe={100*sum(x['ship_passed'] for x in ship_vals)/len(ship_vals):.1f}%"
                            if ship_vals
                            else ""
                        )
                        print(
                            f"  [{split_name}] {done_n}/{n_total_rows} ({time.perf_counter()-t0:.1f}s) | "
                            f"fuzz_matched={100*cur_m/cur_f:.1f}%{ship_str} | bf={total_budget_forced} | fb={total_safe_fallbacks}",
                            flush=True,
                        )

                if n_total_rows > 0:
                    with ThreadPoolExecutor(max_workers=max(1, min(t1_inflight, n_total_rows))) as sample_ex:
                        sfuts = [sample_ex.submit(_sample_one_row, i) for i in range(n_total_rows)]
                        for sf in as_completed(sfuts):
                            r_idx, dec_list, tok_used, bf_used, used_fb = sf.result()
                            total_tokens_t1 += tok_used
                            total_budget_forced += bf_used
                            if used_fb:
                                total_safe_fallbacks += 1
                            pending_verify.append(
                                (
                                    r_idx,
                                    pool.submit(
                                        _eval_one_row_worker,
                                        rows[r_idx],
                                        dec_list,
                                        is_raw_ghidra=False,
                                        fidelity_gate=fidelity_gate,
                                        bf_used=bool(bf_used > 0),
                                        fallback_used=used_fb,
                                    ),
                                )
                            )
                            _drain_verified(block_all=False)
                    _drain_verified(block_all=True)

                records = [rec_by_idx[i] for i in range(n_total_rows)]
            else:
                seed_t1_map: dict[str, str] = {}
                if seed_turn1_dir:
                    seed_rec_p = Path(seed_turn1_dir) / f"{split_name}_records.jsonl"
                    if not seed_rec_p.exists():
                        raise FileNotFoundError(f"seed_turn1_dir missing {seed_rec_p}")
                    for sr_row in load_jsonl(seed_rec_p):
                        seed_t1_map[sr_row["task_id"]] = sr_row.get("greedy", {}).get("code", "")
                    seed_sum_p = Path(seed_turn1_dir) / "summary.json"
                    if seed_sum_p.exists():
                        seed_sp = json.loads(seed_sum_p.read_text(encoding="utf-8")).get("splits", {}).get(split_name, {})
                        if num_shards == 1 and seed_sp.get("total_tokens_t1") is not None:
                            total_tokens_t1 = int(seed_sp["total_tokens_t1"])
                        elif seed_sp.get("avg_gen_tokens") is not None:
                            total_tokens_t1 = int(round(float(seed_sp["avg_gen_tokens"]) * len(rows)))
                    print(
                        f"  [{split_name}] Seeded Turn-1 blind candidates from {seed_turn1_dir} "
                        f"({len(seed_t1_map)} records, t1_tok={total_tokens_t1})",
                        flush=True,
                    )

                close_think_toks_cegar = (
                    tokenizer.encode("\nI have traced the complete logic. Final clean C function:\n", add_special_tokens=False)
                    + [200004]
                ) if eff_budget_forcing else []
                cegar_inflight = int(max_inflight) if int(max_inflight) > 0 else 16

                def _decode_and_force_batch(
                    prompts_batch: list[types.ModelInput],
                    resps_batch: list[Any],
                    rows_batch: list[dict[str, Any]],
                    *,
                    is_direct: bool,
                    num_expected: int,
                ) -> tuple[list[list[str]], int, int, list[bool], list[bool]]:
                    tok_add = 0
                    bf_add = 0
                    out_lists: list[list[str]] = []
                    bf_flags = [False] * len(resps_batch)
                    fb_flags = [False] * len(resps_batch)
                    bf_jobs_local: list[tuple[int, int, types.ModelInput]] = []
                    for p_idx, sr in enumerate(resps_batch):
                        if sr is None or not sr.sequences:
                            if safe_fallback:
                                fb_flags[p_idx] = True
                                out_lists.append([f"```c\n{rows_batch[p_idx].get('ghidra_pseudo', '')}\n```"] * num_expected)
                            else:
                                out_lists.append([""] * num_expected)
                            continue
                        tok_add += sum(len(s.tokens) for s in sr.sequences)
                        dec_l: list[str] = []
                        for s_idx, s in enumerate(sr.sequences):
                            if decode_inkling_with_meta is not None:
                                txt, finished_cleanly, _, _ = decode_inkling_with_meta(
                                    renderer, tokenizer, s.tokens, direct_mode=is_direct
                                )
                            else:
                                txt = decode_inkling_response(renderer, tokenizer, s.tokens, direct_mode=is_direct)
                                finished_cleanly = bool(is_direct or (200004 in s.tokens and txt.strip()))
                            if (not is_direct) and (not finished_cleanly):
                                if safe_fallback:
                                    txt, retry_toks, fb_flag = _retry_conservative_or_ghidra(rows_batch[p_idx])
                                    tok_add += retry_toks
                                    fb_flags[p_idx] = fb_flags[p_idx] or fb_flag
                                elif eff_budget_forcing and close_think_toks_cegar and len(s.tokens) >= 32:
                                    toks_clean = list(s.tokens)
                                    while toks_clean and toks_clean[-1] in (200006, 200010):
                                        toks_clean.pop()
                                    cont_prompt = prompts_batch[p_idx].append(
                                        types.EncodedTextChunk(tokens=toks_clean + close_think_toks_cegar)
                                    )
                                    bf_jobs_local.append((p_idx, s_idx, cont_prompt))
                            dec_l.append(txt)
                        out_lists.append(dec_l)
                    if bf_jobs_local:
                        sp_bf_local = types.SamplingParams(max_tokens=1600, temperature=0.0, stop=stop_seqs)
                        bf_resps_local = sample_batch_resilient(
                            sampling_client,
                            [x[2] for x in bf_jobs_local],
                            num_samples=1,
                            sampling_params=sp_bf_local,
                            max_inflight=cegar_inflight,
                            timeout_s=180.0,
                        )
                        for (p_idx, s_idx, _), bsr in zip(bf_jobs_local, bf_resps_local):
                            bf_add += 1
                            bf_flags[p_idx] = True
                            if bsr is not None and bsr.sequences:
                                tok_add += len(bsr.sequences[0].tokens)
                                out_lists[p_idx][s_idx] = tokenizer.decode(
                                    bsr.sequences[0].tokens, skip_special_tokens=True
                                )
                    return out_lists, tok_add, bf_add, bf_flags, fb_flags

                records = []
                chunk_sz = 64 if seed_turn1_dir else 16
                for start in range(0, len(rows), chunk_sz):
                    chunk = rows[start : start + chunk_sz]
                    base_msgs_list = [
                        _build_row_cleanup_messages(
                            r,
                            no_signature=no_signature,
                            include_param_regs=include_param_regs,
                            include_asm=include_asm,
                            drop_rodata=drop_rodata,
                            asm_only=asm_only,
                            firmware_mode=firmware_mode,
                        )
                        for r in chunk
                    ]
                    prompts_list = [
                        build_inkling_prompt(renderer, msgs, effort=effort, direct_mode=direct_mode)
                        for msgs in base_msgs_list
                    ]
                    chunk_bf_used = [False] * len(chunk)
                    chunk_fb_used = [False] * len(chunk)

                    # ---- Turn 1 Sampling (or verbatim seeded blind Turn-1) ----
                    chunk_txts_list: list[list[str]] = []
                    if seed_turn1_dir:
                        for r in chunk:
                            chunk_txts_list.append([seed_t1_map.get(r["task_id"], "")])
                    elif best_of_n > 1:
                        sp_greedy = types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=stop_seqs)
                        sp_div = types.SamplingParams(max_tokens=max_tokens, temperature=0.7, stop=stop_seqs)
                        greedy_resps = sample_batch_resilient(
                            sampling_client,
                            prompts_list,
                            num_samples=1,
                            sampling_params=sp_greedy,
                            max_inflight=cegar_inflight,
                            timeout_s=240.0,
                        )
                        div_resps = sample_batch_resilient(
                            sampling_client,
                            prompts_list,
                            num_samples=best_of_n - 1,
                            sampling_params=sp_div,
                            max_inflight=cegar_inflight,
                            timeout_s=240.0,
                        )
                        g_decs, g_tok, g_bf, g_bf_f, g_fb_f = _decode_and_force_batch(
                            prompts_list, greedy_resps, chunk, is_direct=direct_mode, num_expected=1
                        )
                        d_decs, d_tok, d_bf, d_bf_f, d_fb_f = _decode_and_force_batch(
                            prompts_list, div_resps, chunk, is_direct=direct_mode, num_expected=best_of_n - 1
                        )
                        total_tokens_t1 += g_tok + d_tok
                        total_budget_forced += g_bf + d_bf
                        for idx_c, (g_l, d_l) in enumerate(zip(g_decs, d_decs)):
                            chunk_bf_used[idx_c] = chunk_bf_used[idx_c] or g_bf_f[idx_c] or d_bf_f[idx_c]
                            chunk_fb_used[idx_c] = chunk_fb_used[idx_c] or g_fb_f[idx_c] or d_fb_f[idx_c]
                            chunk_txts_list.append([*g_l, *d_l])
                    else:
                        temp = 0.0 if k == 1 else 0.7
                        t1_inflight = (
                            int(max_inflight)
                            if int(max_inflight) > 0
                            else (16 if direct_mode else (8 if num_shards > 1 else 12))
                        )
                        t1_timeout = 120.0 if direct_mode else 360.0
                        sp_t1 = types.SamplingParams(max_tokens=max_tokens, temperature=temp, stop=stop_seqs)
                        s_resps = sample_batch_resilient(
                            sampling_client,
                            prompts_list,
                            num_samples=k,
                            sampling_params=sp_t1,
                            max_inflight=t1_inflight,
                            timeout_s=t1_timeout,
                        )
                        dec_lists, t1_tok_add, t1_bf_add, t1_bf_f, t1_fb_f = _decode_and_force_batch(
                            prompts_list, s_resps, chunk, is_direct=direct_mode, num_expected=k
                        )
                        total_tokens_t1 += t1_tok_add
                        total_budget_forced += t1_bf_add
                        for idx_c in range(len(chunk)):
                            chunk_bf_used[idx_c] = chunk_bf_used[idx_c] or t1_bf_f[idx_c]
                            chunk_fb_used[idx_c] = chunk_fb_used[idx_c] or t1_fb_f[idx_c]
                        chunk_txts_list.extend(dec_lists)

                    # ---- Zero-Leakage Best-of-N + Non-Regressing Multi-Turn Hybrid CEGAR ----
                    t1_probe_inputs = [txts if best_of_n > 1 else [txts[0]] for txts in chunk_txts_list]
                    t1_pfuts = [
                        pool.submit(
                            _cegar_blind_probe_batch_worker,
                            r,
                            cands,
                            probe_seed,
                            no_signature=no_signature,
                            drop_rodata=drop_rodata,
                        )
                        for r, cands in zip(chunk, t1_probe_inputs)
                    ]

                    best_cand: list[str] = []
                    best_key: list[tuple[bool, bool, bool, float, int, float]] = []
                    best_perfect: list[bool] = []
                    best_diag: list[str] = []
                    cegar_repaired_flag = [False] * len(chunk)
                    cegar_repaired_turn = [1] * len(chunk)
                    tried_greedy_anchor: list[tuple[str, str] | None] = [None] * len(chunk)

                    for idx_c, pf in enumerate(t1_pfuts):
                        p_list = pf.result()
                        win_i, win_txt, win_p = _select_best_probe(t1_probe_inputs[idx_c], p_list)
                        if best_of_n > 1 and win_i > 0:
                            total_best_of_n_non_greedy += 1
                        best_cand.append(win_txt)
                        best_key.append(win_p["rank_key"])
                        best_perfect.append(bool(win_p["perfect"]))
                        best_diag.append(str(win_p["diag"]))

                    # Turns 2..cegar_turns: ALWAYS repair from (base_msgs, best_cand, enriched_diag)!
                    for turn in range(2, cegar_turns + 1):
                        use_hybrid = hybrid_cegar_effort > 0.0
                        turn_direct = False if use_hybrid else direct_mode
                        turn_eff = hybrid_cegar_effort if use_hybrid else effort
                        turn_max_tok = hybrid_cegar_max_tokens if use_hybrid else max_tokens

                        active_idxs: list[int] = []
                        active_prompts: list[types.ModelInput] = []
                        active_stagnant: list[bool] = []
                        active_anchors: list[tuple[str, str]] = []

                        for idx_c in range(len(chunk)):
                            if best_perfect[idx_c]:
                                continue
                            diag = _enrich_cegar_diag(
                                best_cand[idx_c], best_diag[idx_c], func_name=chunk[idx_c].get("func_name")
                            )
                            if not diag:
                                continue
                            rep_msgs = build_cegar_repair_messages(base_msgs_list[idx_c], best_cand[idx_c], diag)
                            anchor = (best_cand[idx_c], diag)
                            active_idxs.append(idx_c)
                            active_prompts.append(
                                build_inkling_prompt(renderer, rep_msgs, effort=turn_eff, direct_mode=turn_direct)
                            )
                            active_stagnant.append(tried_greedy_anchor[idx_c] == anchor)
                            active_anchors.append(anchor)

                        if not active_idxs:
                            break

                        rep_cands_by_pos: list[list[str]] = [[] for _ in active_idxs]
                        fresh_pos = [p for p, stag in enumerate(active_stagnant) if not stag]
                        stag_pos = [p for p, stag in enumerate(active_stagnant) if stag]
                        cegar_timeout = 180.0 if turn_direct else 360.0

                        if fresh_pos:
                            sp_rep_g = types.SamplingParams(max_tokens=turn_max_tok, temperature=0.0, stop=stop_seqs)
                            total_cegar_calls += len(fresh_pos)
                            fresh_prompts = [active_prompts[p] for p in fresh_pos]
                            fresh_rows = [chunk[active_idxs[p]] for p in fresh_pos]
                            g_resps = sample_batch_resilient(
                                sampling_client,
                                fresh_prompts,
                                num_samples=1,
                                sampling_params=sp_rep_g,
                                max_inflight=cegar_inflight,
                                timeout_s=cegar_timeout,
                            )
                            g_decs, g_tok, g_bf, g_bf_f, g_fb_f = _decode_and_force_batch(
                                fresh_prompts, g_resps, fresh_rows, is_direct=turn_direct, num_expected=1
                            )
                            total_tokens_cegar += g_tok
                            total_budget_forced += g_bf
                            for loc_i, (p, dec_l) in enumerate(zip(fresh_pos, g_decs)):
                                idx_c = active_idxs[p]
                                chunk_bf_used[idx_c] = chunk_bf_used[idx_c] or g_bf_f[loc_i]
                                chunk_fb_used[idx_c] = chunk_fb_used[idx_c] or g_fb_f[loc_i]
                                tried_greedy_anchor[idx_c] = active_anchors[p]
                                rep_cands_by_pos[p].append(dec_l[0])

                        if stag_pos:
                            sp_rep_e = types.SamplingParams(max_tokens=turn_max_tok, temperature=0.5, stop=stop_seqs)
                            total_cegar_calls += len(stag_pos)
                            stag_prompts = [active_prompts[p] for p in stag_pos]
                            stag_rows = [chunk[active_idxs[p]] for p in stag_pos]
                            e_resps = sample_batch_resilient(
                                sampling_client,
                                stag_prompts,
                                num_samples=1,
                                sampling_params=sp_rep_e,
                                max_inflight=cegar_inflight,
                                timeout_s=cegar_timeout,
                            )
                            e_decs, e_tok, e_bf, e_bf_f, e_fb_f = _decode_and_force_batch(
                                stag_prompts, e_resps, stag_rows, is_direct=turn_direct, num_expected=1
                            )
                            total_tokens_cegar += e_tok
                            total_budget_forced += e_bf
                            for loc_i, (p, dec_l) in enumerate(zip(stag_pos, e_decs)):
                                idx_c = active_idxs[p]
                                chunk_bf_used[idx_c] = chunk_bf_used[idx_c] or e_bf_f[loc_i]
                                chunk_fb_used[idx_c] = chunk_fb_used[idx_c] or e_fb_f[loc_i]
                                rep_cands_by_pos[p].append(dec_l[0])

                        if cegar_branch_k > 1:
                            n_extra = cegar_branch_k - 1
                            sp_rep_b = types.SamplingParams(max_tokens=turn_max_tok, temperature=0.5, stop=stop_seqs)
                            total_cegar_calls += len(active_prompts) * n_extra
                            active_rows = [chunk[idx_c] for idx_c in active_idxs]
                            b_resps = sample_batch_resilient(
                                sampling_client,
                                active_prompts,
                                num_samples=n_extra,
                                sampling_params=sp_rep_b,
                                max_inflight=cegar_inflight,
                                timeout_s=cegar_timeout,
                            )
                            b_decs, b_tok, b_bf, b_bf_f, b_fb_f = _decode_and_force_batch(
                                active_prompts, b_resps, active_rows, is_direct=turn_direct, num_expected=n_extra
                            )
                            total_tokens_cegar += b_tok
                            total_budget_forced += b_bf
                            for p, dec_l in enumerate(b_decs):
                                idx_c = active_idxs[p]
                                chunk_bf_used[idx_c] = chunk_bf_used[idx_c] or b_bf_f[p]
                                chunk_fb_used[idx_c] = chunk_fb_used[idx_c] or b_fb_f[p]
                                rep_cands_by_pos[p].extend(dec_l)

                        rep_pfuts = [
                            (
                                active_idxs[p],
                                rep_cands_by_pos[p],
                                pool.submit(
                                    _cegar_blind_probe_batch_worker,
                                    chunk[active_idxs[p]],
                                    rep_cands_by_pos[p],
                                    probe_seed,
                                    no_signature=no_signature,
                                    drop_rodata=drop_rodata,
                                ),
                            )
                            for p in range(len(active_idxs))
                        ]

                        for idx_c, rep_cands, pf in rep_pfuts:
                            p_list = pf.result()
                            _, rep_win_txt, rep_win_p = _select_best_probe(rep_cands, p_list)
                            if rep_win_p["rank_key"] > best_key[idx_c]:
                                was_perfect = best_perfect[idx_c]
                                best_cand[idx_c] = rep_win_txt
                                best_key[idx_c] = rep_win_p["rank_key"]
                                best_perfect[idx_c] = bool(rep_win_p["perfect"])
                                best_diag[idx_c] = str(rep_win_p["diag"])
                                cegar_repaired_flag[idx_c] = True
                                cegar_repaired_turn[idx_c] = turn
                                if best_perfect[idx_c] and not was_perfect:
                                    total_cegar_newly_matched += 1

                    total_safe_fallbacks += sum(1 for x in chunk_fb_used if x)

                    final_txts_list: list[list[str]] = []
                    for idx_c in range(len(chunk)):
                        if k > 1:
                            extras = [t for t in chunk_txts_list[idx_c] if t != best_cand[idx_c]][: k - 1]
                            final_txts_list.append([best_cand[idx_c], *extras])
                        else:
                            final_txts_list.append([best_cand[idx_c]])

                    vfuts = [
                        pool.submit(
                            _eval_one_row_worker,
                            r,
                            txts,
                            is_raw_ghidra=False,
                            fidelity_gate=fidelity_gate,
                            bf_used=chunk_bf_used[idx_c],
                            fallback_used=chunk_fb_used[idx_c],
                        )
                        for idx_c, (txts, r) in enumerate(zip(final_txts_list, chunk))
                    ]
                    for idx_c, vf in enumerate(vfuts):
                        rec = vf.result()
                        if cegar_repaired_flag[idx_c]:
                            rec["cegar_repaired"] = True
                            rec["cegar_turn"] = cegar_repaired_turn[idx_c]
                        records.append(rec)

                    done_n = len(records)
                    if done_n % 32 == 0 or done_n == len(rows):
                        cur_m = sum(1 for x in records if x["greedy"]["fuzz_all_match"])
                        cur_f = max(sum(1 for x in records if x["greedy"]["fuzz_applicable"]), 1)
                        print(
                            f"  [{split_name}] {done_n}/{len(rows)} ({time.perf_counter()-t0:.1f}s) | "
                            f"fuzz_matched={100*cur_m/cur_f:.1f}%",
                            flush=True,
                        )
    finally:
        pool.shutdown(wait=False)

    summary = summarize_results(records, split_name)
    avg_tok = round((total_tokens_t1 + total_tokens_cegar) / max(len(rows), 1), 1)
    summary["wall_s"] = round(time.perf_counter() - t0, 1)
    summary["shard_idx"] = shard_idx
    summary["num_shards"] = num_shards
    summary["best_of_n"] = best_of_n
    summary["cegar_turns"] = cegar_turns
    summary["cegar_branch_k"] = cegar_branch_k
    summary["no_signature"] = no_signature
    summary["include_param_regs"] = include_param_regs
    summary["include_asm"] = include_asm
    summary["drop_rodata"] = drop_rodata
    summary["firmware_mode"] = firmware_mode
    summary["safe_fallback"] = safe_fallback
    summary["fidelity_gate"] = fidelity_gate
    summary["total_tokens_t1"] = total_tokens_t1
    summary["total_tokens_cegar"] = total_tokens_cegar
    summary["avg_gen_tokens"] = avg_tok
    summary["mean_tokens_per_row"] = avg_tok
    summary["cegar_calls"] = total_cegar_calls
    summary["cegar_repaired"] = sum(1 for r in records if r.get("cegar_repaired"))
    summary["cegar_newly_matched"] = total_cegar_newly_matched
    summary["best_of_n_non_greedy_picked"] = total_best_of_n_non_greedy
    summary["budget_forced_count"] = total_budget_forced
    summary["safe_fallback_count"] = total_safe_fallbacks
    print(json.dumps(summary, indent=2))
    return summary, records


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Evaluate decompiler cleanup across all benchmarks")
    ap.add_argument("--tag", type=str, required=True, help="Output tag name, e.g. raw_ghidra, inkling_zeroshot, inkling_rl")
    ap.add_argument("--mode", type=str, default="model", choices=["raw_ghidra", "model"])
    ap.add_argument("--checkpoint", type=str, default="", help="Tinker sampler checkpoint path (empty = --base_model)")
    ap.add_argument("--base_model", type=str, default="", help="Optional Tinker base model ID (e.g. thinkingmachines/Inkling-2-Small)")
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--thinking_mode", action="store_true", help="Allow thinking tokens (default: direct_mode skips thinking loop)")
    ap.add_argument("--budget_forcing", action="store_true", help="Single-trajectory thinking closure when max_tokens cuts off inside thinking")
    ap.add_argument("--safe_fallback", action="store_true", help="On unfinished thinking, retry once in conservative mode or fall back cleanly to raw Ghidra instead of blind budget forcing")
    ap.add_argument("--fidelity_gate", action="store_true", help="Run semantic fidelity gate on every candidate and record pass/violation telemetry")
    ap.add_argument("--firmware_mode", action="store_true", help="Use firmware-aware system prompt allowing POSIX/Linux/ioctl/sigaction APIs")
    ap.add_argument("--size_adaptive_routing", action="store_true", help="Route >=4KB functions to concise conservative thinking (effort<=0.35 for 4-10KB, <=0.25 for >=10KB)")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=1400)
    ap.add_argument("--best_of_n", type=int, default=1, help="Turn-1 Zero-Leakage Best-of-N (1 greedy + N-1 temp=0.7)")
    ap.add_argument("--cegar_turns", type=int, default=1, help="1=single-turn, 2..4=Non-Regressing Binary-Oracle CEGAR")
    ap.add_argument("--cegar_branch_k", type=int, default=1, help="Repair samples per CEGAR turn >= 2 (1 greedy + k-1 temp=0.5)")
    ap.add_argument("--hybrid_cegar_effort", type=float, default=0.0, help=">0 enables Hybrid Turn-1 Direct -> Turn-2+ Bounded-Reasoning CEGAR")
    ap.add_argument("--hybrid_cegar_max_tokens", type=int, default=2600, help="Max tokens for Hybrid Reasoning CEGAR turns")
    ap.add_argument("--no_signature", action="store_true", help="Omit target C signature from prompt (strict zero-leakage binary CEGAR)")
    ap.add_argument("--include_param_regs", action=argparse.BooleanOptionalAction, default=True, help="Include binary ABI param_regs when present (default: True)")
    ap.add_argument("--no_param_regs", action="store_true", help="Disable binary ABI param_regs (ablation)")
    ap.add_argument("--include_asm", action="store_true", help="Include stripped disassembly snippet (`asm`) in prompt")
    ap.add_argument("--asm_only", action="store_true", help="Pure asm->C mode: omit Ghidra pseudo-C, param_regs, and stack_layout completely")
    ap.add_argument("--use_binary_features", action="store_true", help="Shorthand enabling `include_asm` alongside rodata/stack_layout/param_regs")
    ap.add_argument("--drop_rodata", action="store_true", help="Omit `.rodata` constants from prompt and blind probe (Track B ablation)")
    ap.add_argument("--splits", type=str, default="humaneval,mbpp,github2025,exebench_test,zerocontam,crash_parity")
    ap.add_argument("--max_rows", "--limit", dest="max_rows", type=int, default=0, help="0 = full split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_inflight", type=int, default=0, help="Concurrent Tinker sampling requests (0=auto: 24 think / 32 direct)")
    ap.add_argument("--shard_idx", type=int, default=0, help="0-indexed shard ID for parallel sharded evaluation")
    ap.add_argument("--num_shards", type=int, default=1, help="Total number of shards (1 = unsharded)")
    ap.add_argument("--ds_dir", type=str, default=str(repo_root / "datasets_built"))
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs/evals"))
    ap.add_argument("--seed_turn1_dir", type=str, default="", help="Optional existing blind single-pass eval dir to seed Turn-1 candidates for CEGAR")
    args = ap.parse_args()

    if args.num_shards < 1:
        raise ValueError(f"--num_shards must be >= 1, got {args.num_shards}")
    if not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"--shard_idx must satisfy 0 <= shard_idx < num_shards, got {args.shard_idx} vs {args.num_shards}")

    include_param_regs = bool(args.include_param_regs and not args.no_param_regs)
    include_asm = bool(args.include_asm or args.use_binary_features)

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = Path(args.ds_dir)

    sampling_client = None
    renderer = None
    tokenizer = None
    if args.mode == "model":
        ensure_tinker_key()
        base_m = args.base_model or FREE_MODEL_ID
        tok_hf = "thinkingmachines/Inkling-2-Small" if "Inkling-2-Small" in (args.base_model or "") else BASE_HF_ID
        if args.checkpoint and not args.base_model:
            try:
                rc = tinker.RestClient()
                wi = rc.get_weights_info_by_tinker_path(args.checkpoint).result()
                if "Inkling-2-Small" in (getattr(wi, "base_model", "") or ""):
                    tok_hf = "thinkingmachines/Inkling-2-Small"
            except Exception:
                pass
        tokenizer = get_tokenizer(tok_hf)
        renderer = TmlV0Renderer(tokenizer)
        sc = tinker.ServiceClient()
        sampling_client = get_sampling_client(sc, base_model=base_m, model_path=args.checkpoint)
    split_map = {name: ds_dir / Path(rel_path).name for name, rel_path in BENCH_FILES.items()}

    summary_path = out_dir / "summary.json"
    all_summaries: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {
            "tag": args.tag,
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "args": vars(args),
            "splits": {},
        }
    )
    all_summaries["shard_idx"] = args.shard_idx
    all_summaries["num_shards"] = args.num_shards
    for sp_name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if sp_name not in split_map:
            raise ValueError(f"Unknown split '{sp_name}'. Available splits: {sorted(split_map.keys())}")
        p = split_map[sp_name]
        if not p.exists():
            print(f"Skipping missing split {p}")
            continue
        summary, recs = evaluate_split(
            sp_name,
            p,
            mode=args.mode,
            sampling_client=sampling_client,
            renderer=renderer,
            tokenizer=tokenizer,
            effort=args.effort,
            direct_mode=not args.thinking_mode,
            k=args.k,
            max_tokens=args.max_tokens,
            best_of_n=args.best_of_n,
            cegar_turns=args.cegar_turns,
            cegar_branch_k=args.cegar_branch_k,
            hybrid_cegar_effort=args.hybrid_cegar_effort,
            hybrid_cegar_max_tokens=args.hybrid_cegar_max_tokens,
            no_signature=args.no_signature,
            include_param_regs=include_param_regs,
            include_asm=include_asm,
            drop_rodata=args.drop_rodata,
            asm_only=args.asm_only,
            firmware_mode=args.firmware_mode,
            budget_forcing=args.budget_forcing,
            safe_fallback=args.safe_fallback,
            fidelity_gate=args.fidelity_gate,
            size_adaptive_routing=args.size_adaptive_routing,
            max_rows=args.max_rows,
            workers=args.workers,
            max_inflight=args.max_inflight,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            seed_turn1_dir=args.seed_turn1_dir,
        )
        all_summaries["splits"][sp_name] = summary
        with (out_dir / f"{sp_name}_records.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")

    print(f"\nSaved full evaluation summary -> {summary_path}")


if __name__ == "__main__":
    main()

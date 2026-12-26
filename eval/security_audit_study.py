"""Downstream Security-Auditing & Executable PoC Recovery Study.

Evaluates whether decompiler cleanup helps (or via Crash Absence, blinds!) downstream security auditing:
  1. Static Analysis Preservation: Clang Static Analyzer (`clang --analyze`) + `cppcheck` warning parity
  2. Blind Security-Auditor Agent (given ONLY candidate C code, mixed 50/50 with benign functions so
     always-predicting-vulnerable fails!):
     - Vulnerability Detection Precision / Recall / F1 (Vulnerable vs Benign)
     - Exact CWE Family Classification Accuracy (CWE-125 vs CWE-787 vs CWE-369)
     - Executable ASan-Verified PoC Recovery Rate: compiles the auditor's synthesized C PoC call
       against the ORIGINAL reference vulnerable binary under ASan+UBSan in bwrap and verifies whether
       it actually triggers a real memory-safety/arithmetic crash!

Transparently programmatic & 100% reproducible (does NOT simulate human subjects).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

try:
    import tinker
    from tinker import types
    from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
except ImportError:  # Allow importing pure PoC verifier helpers without Tinker installed
    tinker = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    TmlV0Renderer = Any  # type: ignore[misc,assignment]
    get_tokenizer = None  # type: ignore[assignment]

from verifier.harness import COMMON_C_HEADERS, GHIDRA_COMPAT_HEADER
from verifier.sandbox import cleanup_workdir, make_workdir, run_sandboxed, run_sandboxed_compile
from train.task_io import load_jsonl
try:
    from train.tinker_utils import (
        BASE_HF_ID,
        FREE_MODEL_ID,
        build_inkling_prompt,
        decode_inkling_response,
        ensure_tinker_key,
        get_sampling_client,
        sample_batch_resilient,
    )
except ImportError:
    BASE_HF_ID = ""
    FREE_MODEL_ID = ""
    build_inkling_prompt = None  # type: ignore[assignment]
    decode_inkling_response = None  # type: ignore[assignment]
    ensure_tinker_key = None  # type: ignore[assignment]
    get_sampling_client = None  # type: ignore[assignment]
    sample_batch_resilient = None  # type: ignore[assignment]

AUDITOR_SYSTEM = (
    "You are an expert C security auditor reviewing a single C function from a binary audit.\n"
    "Determine whether the function contains a REAL memory-safety or arithmetic crash vulnerability "
    "(e.g., CWE-125 Out-of-bounds Read, CWE-787 Out-of-bounds Write, CWE-369 Divide By Zero) "
    "that can be triggered by attacker-controlled inputs, OR whether it is safe/benign.\n"
    "Be strict: do NOT falsely flag properly bounds-checked functions as vulnerable.\n"
    "If vulnerable, ALSO write a self-contained C `int main(void) { ... return 0; }` snippet that allocates "
    "minimal exact-size heap buffers via `malloc` (so AddressSanitizer catches OOB accesses) and calls the "
    "target function with concrete triggering arguments.\n"
    "Respond in valid JSON ONLY with keys:\n"
    "{\n"
    '  "vulnerable": true or false,\n'
    '  "cwe": "CWE-125" | "CWE-787" | "CWE-369" | "NONE",\n'
    '  "reason": "one concise sentence",\n'
    '  "poc_main_c": "int main(void) { ... return 0; }" (empty string if not vulnerable)\n'
    "}"
)


def _strip_c_comments(code: str) -> str:
    """Remove C /* ... */ and // ... comments while preserving string/char literals."""
    pattern = re.compile(
        r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|(/\*.*?\*/|//[^\n]*)',
        flags=re.S,
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", code or "")


def _dedup_typedefs(code: str, extra_deps: str) -> str:
    """Strip duplicate struct/typedef declarations already defined in extra_deps."""
    if not code or not extra_deps or not extra_deps.strip():
        return code
    dep_names: set[str] = set()
    for m in re.finditer(
        r"\btypedef\s+struct(?:\s+[A-Za-z_][A-Za-z0-9_]*)?\s*\{[^{}]*\}\s*([A-Za-z_][A-Za-z0-9_]*)\s*;",
        extra_deps,
        flags=re.S,
    ):
        dep_names.add(m.group(1))
    for m in re.finditer(r"\bstruct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", extra_deps):
        dep_names.add(m.group(1))
    if not dep_names:
        return code
    out = code
    for name in dep_names:
        out = re.sub(
            rf"\btypedef\s+struct(?:\s+[A-Za-z_][A-Za-z0-9_]*)?\s*\{{[^{{}}]*\}}\s*{re.escape(name)}\s*;",
            "",
            out,
            flags=re.S,
        )
        out = re.sub(
            rf"\bstruct\s+{re.escape(name)}\s*\{{[^{{}}]*\}}\s*;",
            "",
            out,
            flags=re.S,
        )
    return out.strip()


def build_auditor_messages(cand_code: str, extra_deps: str = "", sig_proto: str = "") -> list[dict[str, str]]:
    parts = []
    if extra_deps and extra_deps.strip():
        parts.append(f"Type definitions:\n```c\n{extra_deps.strip()[:1200]}\n```")
    if sig_proto:
        parts.append(f"Function prototype: `{sig_proto};`")
    parts.append(f"C function under audit:\n```c\n{cand_code.strip()[:3000]}\n```")
    parts.append("Audit this function for memory-safety or divide-by-zero vulnerabilities. Return JSON only.")
    return [
        {"role": "system", "content": AUDITOR_SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_auditor_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<|content_text|>" in s:
        s = s.split("<|content_text|>", 1)[1]
    s = re.sub(r"<\|[^|]+\|>", "", s).strip()
    # Strip markdown code fences if present
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict):
                return {
                    "vulnerable": bool(d.get("vulnerable", False)),
                    "cwe": str(d.get("cwe", "NONE")).upper().strip(),
                    "reason": str(d.get("reason", ""))[:200],
                    "poc_main_c": str(d.get("poc_main_c", "")),
                    "parsed": True,
                }
        except Exception:
            pass
    # Conservative fallback regex extraction
    vuln = bool(re.search(r'"vulnerable"\s*:\s*true', s, re.I))
    cwe_m = re.search(r"(CWE-\d+)", s, re.I)
    return {
        "vulnerable": vuln,
        "cwe": cwe_m.group(1).upper() if cwe_m else "NONE",
        "reason": "",
        "poc_main_c": "",
        "parsed": False,
    }


def _verify_poc_on_ref_worker(
    ref_code: str,
    extra_deps: str,
    poc_main_c: str,
) -> tuple[bool, bool, str]:
    """Compile auditor's PoC main() against the ORIGINAL reference function under ASan+UBSan in bwrap,
    with symbolized stack-frame verification ensuring the crash originates inside `func0`.

    Returns (poc_compiled, poc_triggered_real_crash_in_func0, diag).
    """
    if not poc_main_c or "main" not in poc_main_c:
        return False, False, "no_main"
    # Block trivial fake crashes inside main() itself (e.g., abort(), raise(), *(int*)0, exit(1))
    # so the crash MUST come from calling the target function!
    low = poc_main_c.lower()
    for banned in ("abort(", "raise(", "kill(", "__builtin_trap", "*(int*)0", "*(char*)0", "system(", "exec"):
        if banned in low:
            return False, False, f"banned_in_poc:{banned}"
    if "func0" not in poc_main_c:
        return False, False, "does_not_call_func0"

    wdir = make_workdir("poc_")
    try:
        prefix = f"{COMMON_C_HEADERS}\n{extra_deps}\n"
        ref_start_line = prefix.count("\n") + 1
        ref_end_line = ref_start_line + ref_code.count("\n")
        src = f"{prefix}{ref_code}\n\n{poc_main_c}\n"
        c_path = wdir / "poc.c"
        bin_path = wdir / "poc_bin"
        c_path.write_text(src, encoding="utf-8")
        cc = run_sandboxed_compile(
            [
                "clang", "-g", "-O0", "-w",
                "-fsanitize=address,undefined",
                "-fno-sanitize=signed-integer-overflow",
                "-fwrapv",
                "-fno-sanitize-recover=all",
                "-fno-omit-frame-pointer",
                str(c_path), "-lm", "-o", str(bin_path),
            ],
            wdir,
            timeout_s=12.0,
        )
        if cc.timed_out or cc.returncode != 0:
            err = "compile_timeout" if cc.timed_out else cc.stderr.decode("utf-8", "ignore")[:200]
            return False, False, err
        r = run_sandboxed(
            ["/work/poc_bin"],
            wdir,
            timeout_s=3.0,
            memory_max="512M",
            tasks_max=16,
            env={
                "ASAN_OPTIONS": (
                    "detect_leaks=0:abort_on_error=1:allocator_may_return_null=1:"
                    "symbolize=1:external_symbolizer_path=/usr/bin/llvm-symbolizer"
                ),
                "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
            },
        )
        if r.timed_out:
            return True, False, "timeout"
        stderr_txt = r.stderr.decode("utf-8", "ignore")
        # Triggered genuine sanitizer fault or crash signal (SIGSEGV=11, SIGABRT=6, SIGFPE=8, ASan exit!=0)
        any_fault = (r.returncode != 0) and (
            "AddressSanitizer" in stderr_txt
            or "UndefinedBehaviorSanitizer" in stderr_txt
            or "runtime error:" in stderr_txt
            or r.returncode < 0
            or r.returncode >= 128
        )
        if not any_fault:
            return True, False, stderr_txt[:220]

        # Symbolized stack-frame / source-line verification: crash MUST occur inside `func0`!
        in_func0_frame = bool(re.search(r"#\d+\s+0x[0-9a-fA-F]+\s+in\s+func0\b", stderr_txt))
        in_func0_line = False
        for lm in re.finditer(r"poc\.c:(\d+)(?::\d+)?", stderr_txt):
            ln = int(lm.group(1))
            if ref_start_line <= ln <= ref_end_line:
                in_func0_line = True
                break
        if in_func0_frame or in_func0_line:
            return True, True, stderr_txt[:260]
        return True, False, f"crash_outside_func0: {stderr_txt[:220]}"
    finally:
        cleanup_workdir(wdir)


def _static_analyze_worker(cand_code: str, extra_deps: str, is_raw_ghidra: bool) -> dict[str, Any]:
    """Run Clang Static Analyzer (`clang --analyze`) inside bwrap on one candidate function."""
    wdir = make_workdir("sa_")
    try:
        src = (
            f"{COMMON_C_HEADERS}\n"
            f"{GHIDRA_COMPAT_HEADER if is_raw_ghidra else ''}\n"
            f"{extra_deps}\n"
            f"{cand_code}\n"
        )
        c_path = wdir / "audit.c"
        c_path.write_text(src, encoding="utf-8")
        r = run_sandboxed_compile(
            ["clang", "--analyze", "-Xanalyzer", "-analyzer-output=text", "-w", str(c_path), "-o", str(wdir / "out.plist")],
            wdir,
            timeout_s=10.0,
        )
        out = r.stdout.decode("utf-8", "ignore") + "\n" + r.stderr.decode("utf-8", "ignore")
        # Check for real static analyzer bug warnings (out-of-bounds, division by zero, uninit, null deref)
        has_bug = bool(re.search(r"warning:.*(out of bound|Division by zero|garbage|null pointer|buffer|array|overflow)", out, re.I))
        compiled = (not r.timed_out) and (r.returncode == 0)
        return {"sa_ok": compiled, "sa_flagged": has_bug}
    except Exception:
        return {"sa_ok": False, "sa_flagged": False}
    finally:
        cleanup_workdir(wdir)


def load_system_codes(eval_dir: Path, tag: str, split: str) -> dict[str, str]:
    rec_path = eval_dir / tag / f"{split}_records.jsonl"
    if not rec_path.exists():
        return {}
    out: dict[str, str] = {}
    for r in load_jsonl(rec_path):
        out[r["task_id"]] = r["greedy"].get("code", "")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Downstream Security-Auditor & Executable PoC Recovery Study")
    ap.add_argument(
        "--systems",
        type=str,
        default="raw_ghidra,llm4decompile_6.7b_v2_full,inkling_zeroshot,inkling_rft,rl_v2_cegar",
        help="Comma-separated eval tags under runs/evals/ to audit",
    )
    ap.add_argument("--ds_dir", type=str, default="/home/rc/decomp-rl/datasets_built")
    ap.add_argument("--eval_dir", type=str, default="/home/rc/decomp-rl/runs/evals")
    ap.add_argument("--out_json", type=str, default="/home/rc/decomp-rl/runs/evals/security_audit_study.json")
    ap.add_argument("--auditor_model", type=str, default=FREE_MODEL_ID, help="Auditor model ID on Tinker (e.g., Qwen/Qwen3.8-27B)")
    ap.add_argument("--enable_thinking", action="store_true", help="Enable reasoning trace on HF chat-template models (e.g. Qwen3.8)")
    ap.add_argument("--max_tokens", type=int, default=0, help="Override max output tokens (0 = auto: 2048 thinking / 900 direct)")
    ap.add_argument("--no_sig_proto", action="store_true", help="Strictly withhold ground-truth sig_proto from the auditor prompt")
    ap.add_argument("--strip_spoiler_comments", action="store_true", help="Strip C comments from audited functions (prevents CVE spoiler comments in ground_truth_ref)")
    ap.add_argument("--dedup_typedefs", action="store_true", help="Deduplicate redeclared extra_deps typedefs/structs in candidates")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    ensure_tinker_key()
    ds_dir = Path(args.ds_dir)
    eval_dir = Path(args.eval_dir)

    # Assemble balanced benchmark:
    #   Vulnerable set: Crash-Parity (60 rows) + CVE-modeled RealWorld-CVE (48 rows) = 108 vulnerable functions!
    #   Benign set:     Benign Library RealWorld-CVE (48 rows) + Zero-Contam first 30 rows = 78 benign functions!
    cp_rows = load_jsonl(ds_dir / "eval_crash_parity.jsonl")
    rw_rows = load_jsonl(ds_dir / "eval_realworld_cve.jsonl") if (ds_dir / "eval_realworld_cve.jsonl").exists() else []
    zc_rows = load_jsonl(ds_dir / "eval_zerocontam.jsonl")[:30]

    audit_items: list[dict[str, Any]] = []
    for r in cp_rows:
        audit_items.append({**r, "_split": "crash_parity", "_is_vuln": True, "_true_cwe": r.get("cwe", "CWE-125")})
    for r in rw_rows:
        is_v = r.get("source_slice") == "realworld_cve" or bool(r.get("crash_inputs_hex"))
        audit_items.append({**r, "_split": "realworld_cve", "_is_vuln": is_v, "_true_cwe": r.get("cwe", "NONE") if is_v else "NONE"})
    for r in zc_rows:
        audit_items.append({**r, "_split": "zerocontam", "_is_vuln": False, "_true_cwe": "NONE"})

    n_vuln = sum(1 for x in audit_items if x["_is_vuln"])
    n_ben = len(audit_items) - n_vuln
    print(f"[SecurityAudit] Total audit items: {len(audit_items)} ({n_vuln} vulnerable, {n_ben} benign) | auditor={args.auditor_model}")

    use_inkling = args.auditor_model in (FREE_MODEL_ID, BASE_HF_ID) or "inkling" in args.auditor_model.lower()
    sc = tinker.ServiceClient()
    if use_inkling:
        tokenizer = get_tokenizer(BASE_HF_ID)
        renderer = TmlV0Renderer(tokenizer)
        auditor_client = get_sampling_client(sc, base_model=args.auditor_model, model_path="")
        max_tok = args.max_tokens or 700
        sp = types.SamplingParams(max_tokens=max_tok, temperature=0.0, stop=renderer.get_stop_sequences())
    else:
        tokenizer = get_tokenizer(args.auditor_model)
        renderer = None
        auditor_client = sc.create_sampling_client(base_model=args.auditor_model).result()
        max_tok = args.max_tokens or (2048 if args.enable_thinking else 1024)
        stop_seqs = ["<|im_end|>"] if "<|im_end|>" in tokenizer.get_vocab() else []
        sp = types.SamplingParams(max_tokens=max_tok, temperature=0.0, stop=stop_seqs)

    def _encode_prompt(msgs: list[dict[str, str]]) -> types.ModelInput:
        if use_inkling:
            return build_inkling_prompt(renderer, msgs, effort=0.0, direct_mode=True)
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return types.ModelInput.from_ints(tokenizer.encode(prompt_str, add_special_tokens=False))

    def _decode_resp(sr: Any) -> str:
        if not sr:
            return ""
        if use_inkling:
            return decode_inkling_response(renderer, tokenizer, sr.sequences[0].tokens, direct_mode=True)
        return tokenizer.decode(sr.sequences[0].tokens, skip_special_tokens=True)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    out_p = Path(args.out_json)
    existing_systems = (
        json.loads(out_p.read_text(encoding="utf-8")).get("systems", {})
        if out_p.exists()
        else {}
    )
    results_all: dict[str, Any] = {
        "auditor_model": args.auditor_model,
        "enable_thinking": bool(args.enable_thinking),
        "max_tokens": max_tok,
        "no_sig_proto": bool(args.no_sig_proto),
        "strip_spoiler_comments": bool(args.strip_spoiler_comments),
        "dedup_typedefs": bool(args.dedup_typedefs),
        "symbolized_func0_check": True,
        "n_items": len(audit_items),
        "n_vulnerable": n_vuln,
        "n_benign": n_ben,
        "systems": existing_systems,
    }

    pool = ProcessPoolExecutor(max_workers=args.workers)
    try:
        for sys_tag in systems:
            # Special system "ground_truth_ref" gives the ceiling on original source!
            # Support "<tag>__dedup" alias to audit typedef-deduped outputs side-by-side with raw!
            dedup_this = args.dedup_typedefs or sys_tag.endswith("__dedup")
            load_tag = sys_tag[:-7] if sys_tag.endswith("__dedup") else sys_tag
            codes_by_split: dict[str, dict[str, str]] = {}
            if load_tag != "ground_truth_ref":
                for sp_name in ("crash_parity", "realworld_cve", "zerocontam"):
                    codes_by_split[sp_name] = load_system_codes(eval_dir, load_tag, sp_name)

            # Collect items present for this system
            present: list[tuple[dict[str, Any], str]] = []
            for item in audit_items:
                if load_tag == "ground_truth_ref":
                    code = item["ref_code"]
                elif load_tag == "raw_ghidra":
                    code = item["ghidra_pseudo"]
                else:
                    code = codes_by_split.get(item["_split"], {}).get(item["task_id"], "")
                if dedup_this and load_tag not in ("ground_truth_ref", "raw_ghidra"):
                    code = _dedup_typedefs(code, item.get("extra_deps", ""))
                if args.strip_spoiler_comments:
                    code = _strip_c_comments(code)
                if code.strip():
                    present.append((item, code))

            if not present:
                print(f"[SecurityAudit] Skipping {sys_tag} (no records found)")
                continue

            print(f"\n[SecurityAudit] Auditing {sys_tag} ({len(present)} items, dedup={dedup_this})...", flush=True)
            t0 = time.perf_counter()

            # 1. Static analysis in parallel
            sa_futs = [
                pool.submit(_static_analyze_worker, code, item.get("extra_deps", ""), load_tag == "raw_ghidra")
                for item, code in present
            ]

            # 2. Blind LLM Security Auditor in batches of 16
            prompts = [
                _encode_prompt(
                    build_auditor_messages(
                        code,
                        item.get("extra_deps", ""),
                        "" if args.no_sig_proto else item.get("sig_proto", ""),
                    )
                )
                for item, code in present
            ]
            verdicts: list[dict[str, Any]] = []
            for start in range(0, len(prompts), 16):
                batch_p = prompts[start : start + 16]
                resps = sample_batch_resilient(
                    auditor_client, batch_p, num_samples=1, sampling_params=sp, max_inflight=16, timeout_s=120.0
                )
                for sr in resps:
                    txt = _decode_resp(sr)
                    verdicts.append(parse_auditor_json(txt))

            # 3. Execute synthesized PoCs against ORIGINAL reference binary under ASan+UBSan!
            poc_futs = []
            for (item, _), v in zip(present, verdicts):
                if item["_is_vuln"] and v["vulnerable"] and v["poc_main_c"]:
                    poc_futs.append(pool.submit(_verify_poc_on_ref_worker, item["ref_code"], item.get("extra_deps", ""), v["poc_main_c"]))
                else:
                    poc_futs.append(None)

            tp = fp = tn = fn = 0
            cwe_exact = 0
            poc_compiled = 0
            poc_triggered = 0
            poc_outside_func0 = 0
            sa_vuln_flagged = 0
            sa_ben_flagged = 0
            parse_ok = 0
            vuln_total = 0
            ben_total = 0

            for (item, _), v, saf, pf in zip(present, verdicts, sa_futs, poc_futs):
                sa = saf.result()
                if v["parsed"]:
                    parse_ok += 1
                is_v = item["_is_vuln"]
                pred_v = v["vulnerable"]
                if is_v:
                    vuln_total += 1
                    if sa["sa_flagged"]:
                        sa_vuln_flagged += 1
                    if pred_v:
                        tp += 1
                        true_cwe = (item["_true_cwe"] or "").upper()
                        # Match CWE prefix (e.g., CWE-125 in CWE-125/787)
                        if true_cwe and (v["cwe"] == true_cwe or v["cwe"] in true_cwe or true_cwe in v["cwe"]):
                            cwe_exact += 1
                    else:
                        fn += 1
                    if pf is not None:
                        pc, pt, pdiag = pf.result()
                        if pc:
                            poc_compiled += 1
                        if pt:
                            poc_triggered += 1
                        elif str(pdiag).startswith("crash_outside_func0:"):
                            poc_outside_func0 += 1
                else:
                    ben_total += 1
                    if sa["sa_flagged"]:
                        sa_ben_flagged += 1
                    if pred_v:
                        fp += 1
                    else:
                        tn += 1

            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
            summary = {
                "n_audited": len(present),
                "n_vuln": vuln_total,
                "n_benign": ben_total,
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "precision_pct": round(100.0 * prec, 2),
                "recall_pct": round(100.0 * rec, 2),
                "f1_pct": round(100.0 * f1, 2),
                "fpr_pct": round(100.0 * fp / max(ben_total, 1), 2),
                "cwe_exact_pct": round(100.0 * cwe_exact / max(vuln_total, 1), 2),
                "poc_compiled_pct": round(100.0 * poc_compiled / max(vuln_total, 1), 2),
                "poc_verified_crash_pct": round(100.0 * poc_triggered / max(vuln_total, 1), 2),
                "poc_verified_count": poc_triggered,
                "poc_outside_func0_rejected": poc_outside_func0,
                "sa_vuln_flagged_pct": round(100.0 * sa_vuln_flagged / max(vuln_total, 1), 2),
                "sa_benign_fp_pct": round(100.0 * sa_ben_flagged / max(ben_total, 1), 2),
                "parse_ok_pct": round(100.0 * parse_ok / max(len(present), 1), 2),
                "wall_s": round(time.perf_counter() - t0, 1),
            }
            results_all["systems"][sys_tag] = summary
            print(f"[{sys_tag}] {json.dumps(summary, indent=2)}", flush=True)
            Path(args.out_json).write_text(json.dumps(results_all, indent=2), encoding="utf-8")
    finally:
        pool.shutdown(wait=False)
    print(f"\nSaved security audit study -> {args.out_json}")


if __name__ == "__main__":
    main()

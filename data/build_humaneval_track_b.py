"""Build Setting B (Stripped-Binary End-to-End) HumanEval benchmark (`datasets_built/eval_humaneval_track_b.jsonl`).

Protocol (strictly fair stripped-binary benchmark matching LLM4Decompile / ReF Decompile / SK2Decompile / AutoDecompiler):
  - Reads the 656 rows from `datasets_built/eval_humaneval_fullabi.jsonl` (164 unique C functions x {O0, O1, O2, O3}).
  - Compiles each function per opt level with `x86_64-linux-gnu-gcc -O{0,1,2,3} -g0 -fPIC -fvisibility=hidden`
    with `__attribute__((noinline, used, visibility("default")))` strictly on the renamed target symbol `he_b_<idx:03d>`.
  - Links per-opt batched `.so` with `-shared -Wl,--strip-all -Wl,--version-script=... -lm` so:
      * ZERO DWARF debug info (`-g0`),
      * ZERO `.symtab`/`.strtab` local/helper/table symbol names (`-Wl,--strip-all`),
      * ONLY the target entry symbols `he_b_000`..`he_b_163` are exported in `.dynsym`.
  - Verifies binary strip integrity via `x86_64-linux-gnu-nm` and `x86_64-linux-gnu-readelf` before decompiling.
  - Runs local Ghidra 12.2 headless (`GhidraExport.java`) to extract strictly stripped-binary features:
      * `ghidra_pseudo` (normalized back to `func0`),
      * `rodata` (strings, IEEE-754 abs/neg masks, float/double/16B SIMD/LUT constants),
      * `param_regs` (exact SysV x86-64 ABI parameter register/storage mapping),
      * `stack_layout` (stack frame slot layout),
      * `asm` (compact stripped disassembly, normalized back to `func0`),
      * `arch = "x86_64"`.
  - Preserves all evaluation fields (`task_id`, `base_id`, `func_name`, `opt`, `ref_code`, `extra_deps`,
    `shipped_test`, `sig_proto`, `fuzz_supported`, `source_repo`, `corpus_train_hex`, `corpus_eval_hex`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from data.batch_ghidra import (
    GHIDRA_HEADLESS,
    GHIDRA_SCRIPT_DIR,
    JAVA_HOME_25,
    attach_target_visibility,
)
from decomp_verify.ast_audit import rename_function_in_source
from decomp_verify.harness import COMMON_C_HEADERS
from decomp_verify.sandbox import cleanup_workdir, make_workdir

DEFAULT_IN = Path("/home/rc/decomp-rl/datasets_built/eval_humaneval_fullabi.jsonl")
DEFAULT_OUT = Path("/home/rc/decomp-rl/datasets_built/eval_humaneval_track_b.jsonl")

UNRESOLVED_REF_RE = re.compile(
    r"\b(?:_?(?:DAT|FLOAT|DOUBLE|INT|UINT|LONG|ULONG|SHORT|USHORT|BYTE|CHAR|WORD|DWORD|QWORD|ARRAY|UNK)_"
    r"|_?[ufdilcbps]Ram"
    r"|PTR_(?:[A-Za-z0-9_]+_)?"
    r"|s_(?:[A-Za-z0-9_]+_)?)"
    r"[0-9a-fA-F]{6,16}\b"
)


def _verify_stripped_so(so_path: Path, expected_syms: set[str]) -> dict[str, Any]:
    """Strict benchmark integrity check on the compiled .so before Ghidra analysis."""
    # 1. Zero .symtab symbols
    r_nm = subprocess.run(
        ["x86_64-linux-gnu-nm", str(so_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    symtab_lines = [ln for ln in r_nm.stdout.splitlines() if ln.strip()]
    if symtab_lines:
        raise RuntimeError(f"Integrity violation: {so_path.name} still has {len(symtab_lines)} .symtab symbols!")

    # 2. Zero .debug* and zero .symtab/.strtab sections
    r_sec = subprocess.run(
        ["x86_64-linux-gnu-readelf", "-S", "-W", str(so_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if r_sec.returncode != 0:
        raise RuntimeError(f"readelf failed on {so_path}: {r_sec.stderr}")
    bad_secs = []
    for ln in r_sec.stdout.splitlines():
        parts = ln.split()
        for tok in parts:
            if tok.startswith(".debug") or tok in (".symtab", ".strtab"):
                bad_secs.append(tok)
    if bad_secs:
        raise RuntimeError(f"Integrity violation: {so_path.name} has forbidden sections: {bad_secs}")

    # 3. .dynsym defined text symbols must equal EXACTLY expected_syms
    r_dyn = subprocess.run(
        ["x86_64-linux-gnu-nm", "-D", "--defined-only", str(so_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if r_dyn.returncode != 0:
        raise RuntimeError(f"nm -D failed on {so_path}: {r_dyn.stderr}")
    defined_syms: set[str] = set()
    for ln in r_dyn.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 3:
            sym_name = parts[2].split("@")[0]
            defined_syms.add(sym_name)
    extra_syms = defined_syms - expected_syms
    missing_syms = expected_syms - defined_syms
    if extra_syms or missing_syms:
        raise RuntimeError(
            f"Integrity violation in {so_path.name}: missing={sorted(missing_syms)[:5]} extra={sorted(extra_syms)[:5]}"
        )
    return {
        "so_bytes": so_path.stat().st_size,
        "symtab_count": 0,
        "debug_sections": 0,
        "dynsym_defined": len(defined_syms),
    }


def _build_opt_slice(opt: str, opt_rows: list[dict[str, Any]]) -> tuple[str, dict[str, dict[str, Any]], dict[str, Any]]:
    """Compile all 164 functions for one opt level into a single stripped .so and decompile via Ghidra 12.2."""
    wdir = make_workdir(f"he_trackb_{opt}_")
    cc_bin = "x86_64-linux-gnu-gcc"
    try:
        objs: list[Path] = []
        sym_to_task_id: dict[str, str] = {}
        sym_to_func_name: dict[str, str] = {}

        for idx, row in enumerate(opt_rows):
            sym = f"he_b_{idx:03d}"
            orig_fn = row.get("func_name", "func0")
            renamed = rename_function_in_source(row["ref_code"], orig_fn, sym)
            annotated, has_vis = attach_target_visibility(renamed, sym)
            c_src = (
                f"{COMMON_C_HEADERS}\n"
                f"{row.get('extra_deps', '')}\n"
                f"{annotated}\n"
            )
            c_path = wdir / f"{sym}.c"
            o_path = wdir / f"{sym}.o"
            c_path.write_text(c_src, encoding="utf-8")

            flags = [
                cc_bin,
                f"-{opt}",
                "-g0",
                "-fPIC",
                "-w",
            ]
            if has_vis:
                flags.append("-fvisibility=hidden")
            flags.extend(["-c", str(c_path), "-o", str(o_path)])

            r_cc = subprocess.run(flags, capture_output=True, text=True, timeout=20)
            if r_cc.returncode != 0 or not o_path.exists():
                raise RuntimeError(
                    f"Compile failed for {row['task_id']} ({opt}): {r_cc.stderr[:400]}"
                )
            objs.append(o_path)
            sym_to_task_id[sym] = row["task_id"]
            sym_to_func_name[sym] = orig_fn

        ver_map = wdir / "exports.map"
        ver_map.write_text("{\n  global: he_b_*;\n  local: *;\n};\n", encoding="utf-8")

        so_path = wdir / f"humaneval_trackb_{opt}.so"
        r_ld = subprocess.run(
            [
                cc_bin,
                "-shared",
                "-Wl,--strip-all",
                f"-Wl,--version-script={ver_map}",
                *[str(o) for o in objs],
                "-lm",
                "-o",
                str(so_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r_ld.returncode != 0 or not so_path.exists():
            raise RuntimeError(f"Link failed for {opt}: {r_ld.stderr[:500]}")

        integrity = _verify_stripped_so(so_path, set(sym_to_task_id.keys()))

        out_jsonl = wdir / f"exported_{opt}.jsonl"
        env = dict(os.environ)
        env["JAVA_HOME"] = JAVA_HOME_25
        env["PATH"] = f"{JAVA_HOME_25}/bin:" + env.get("PATH", "")

        proj_name = f"he_tb_{opt}_{uuid.uuid4().hex[:6]}"
        r_gh = subprocess.run(
            [
                GHIDRA_HEADLESS,
                str(wdir),
                proj_name,
                "-import", str(so_path),
                "-scriptPath", GHIDRA_SCRIPT_DIR,
                "-postScript", "GhidraExport.java", str(out_jsonl), "he_b_",
                "-deleteProject",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=360,
        )
        if r_gh.returncode != 0 or not out_jsonl.exists():
            raise RuntimeError(
                f"Ghidra failed for {opt} (rc={r_gh.returncode}):\n"
                f"STDOUT: {r_gh.stdout[-1200:]}\nSTDERR: {r_gh.stderr[-800:]}"
            )

        extracted_by_tid: dict[str, dict[str, Any]] = {}
        for ln in out_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            sym = rec["func_name"]
            tid = sym_to_task_id.get(sym)
            if tid is None:
                continue
            orig_fn = sym_to_func_name[sym]
            ghidra_pseudo = rec["ghidra_pseudo"].replace(sym, orig_fn)
            asm_text = (rec.get("asm") or "").replace(sym, orig_fn)
            extracted_by_tid[tid] = {
                "ghidra_pseudo": ghidra_pseudo,
                "rodata": rec.get("rodata", {}),
                "param_regs": rec.get("param_regs", []),
                "stack_layout": rec.get("stack_layout", []),
                "asm": asm_text,
                "arch": "x86_64",
            }

        if len(extracted_by_tid) != len(opt_rows):
            missing_tids = [r["task_id"] for r in opt_rows if r["task_id"] not in extracted_by_tid]
            raise RuntimeError(
                f"Ghidra exported {len(extracted_by_tid)}/{len(opt_rows)} for {opt}! Missing: {missing_tids[:10]}"
            )

        return opt, extracted_by_tid, integrity
    finally:
        cleanup_workdir(wdir)


def build_humaneval_track_b(
    in_path: Path = DEFAULT_IN,
    out_path: Path = DEFAULT_OUT,
    max_workers: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    orig_rows = [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[track_b] Loaded {len(orig_rows)} rows from {in_path}")

    by_opt: dict[str, list[dict[str, Any]]] = {}
    for row in orig_rows:
        opt = row.get("opt") or row.get("opt_level")
        by_opt.setdefault(opt, []).append(row)

    print(f"[track_b] Opt breakdown: { {k: len(v) for k, v in sorted(by_opt.items())} }")

    extracted_all: dict[str, dict[str, Any]] = {}
    integrity_by_opt: dict[str, dict[str, Any]] = {}

    with ProcessPoolExecutor(max_workers=min(max_workers, len(by_opt))) as ex:
        futs = {ex.submit(_build_opt_slice, opt, rows): opt for opt, rows in sorted(by_opt.items())}
        for fut in as_completed(futs):
            opt, ext_map, integ = fut.result()
            extracted_all.update(ext_map)
            integrity_by_opt[opt] = integ
            print(
                f"[track_b] {opt} done: {len(ext_map)} functions | "
                f"stripped integrity={integ}"
            )

    out_rows: list[dict[str, Any]] = []
    leaked_batch_syms = 0
    for row in orig_rows:
        tid = row["task_id"]
        ext = extracted_all[tid]
        new_row = dict(row)
        new_row["ghidra_pseudo"] = ext["ghidra_pseudo"]
        new_row["rodata"] = ext["rodata"]
        new_row["param_regs"] = ext["param_regs"]
        new_row["stack_layout"] = ext["stack_layout"]
        new_row["asm"] = ext["asm"]
        new_row["arch"] = "x86_64"
        if re.search(r"\bhe_b_\d+\b", new_row["ghidra_pseudo"]) or re.search(r"\bhe_b_\d+\b", new_row["asm"]):
            leaked_batch_syms += 1
        out_rows.append(new_row)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compute detailed coverage & resolution statistics
    n_total = len(out_rows)
    n_rodata = sum(1 for r in out_rows if r.get("rodata"))
    n_param_regs = sum(1 for r in out_rows if r.get("param_regs"))
    n_stack = sum(1 for r in out_rows if r.get("stack_layout"))
    n_asm = sum(1 for r in out_rows if (r.get("asm") or "").strip())

    total_pseudo_refs = 0
    resolved_pseudo_refs = 0
    unresolved_refs: list[tuple[str, str]] = []
    for r in out_rows:
        ro = r.get("rodata") or {}
        refs = sorted(set(UNRESOLVED_REF_RE.findall(r["ghidra_pseudo"])))
        for ref in refs:
            total_pseudo_refs += 1
            if ref in ro:
                resolved_pseudo_refs += 1
            else:
                unresolved_refs.append((r["task_id"], ref))

    elapsed = time.perf_counter() - t0
    stats = {
        "elapsed_s": round(elapsed, 2),
        "n_total": n_total,
        "non_empty_rodata": n_rodata,
        "non_empty_param_regs": n_param_regs,
        "non_empty_stack_layout": n_stack,
        "non_empty_asm": n_asm,
        "total_pseudo_data_refs": total_pseudo_refs,
        "resolved_pseudo_data_refs": resolved_pseudo_refs,
        "unresolved_pseudo_data_refs": len(unresolved_refs),
        "unresolved_sample": unresolved_refs[:25],
        "leaked_batch_syms": leaked_batch_syms,
        "integrity_by_opt": integrity_by_opt,
    }
    print("\n=== Track B Build Summary ===")
    print(json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Setting B Stripped-Binary HumanEval benchmark")
    ap.add_argument("--in_path", type=Path, default=DEFAULT_IN)
    ap.add_argument("--out_path", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    build_humaneval_track_b(args.in_path, args.out_path, max_workers=args.workers)


if __name__ == "__main__":
    main()

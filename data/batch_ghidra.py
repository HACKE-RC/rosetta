"""Batched stripped-binary cross-compilation + Ghidra 12.2 headless decompilation across O0..O3."""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

from decomp_verify.ast_audit import rename_function_in_source
from decomp_verify.harness import COMMON_C_HEADERS
from decomp_verify.sandbox import cleanup_workdir, make_workdir

GHIDRA_HEADLESS = "/home/rc/tools/ghidra_12.2_PUBLIC/support/analyzeHeadless"
GHIDRA_SCRIPT_DIR = "/home/rc/decomp-rl/data/ghidra_scripts"
JAVA_HOME_25 = "/usr/lib/jvm/java-25-openjdk-arm64"

_C_LANG = Language(tsc.language())
_C_PARSER = Parser(_C_LANG)


def _find_decl_identifier(node, src: bytes) -> str | None:
    """Recursively locate the function identifier inside a tree-sitter function_declarator."""
    if node is None:
        return None
    if node.type == "identifier":
        return src[node.start_byte : node.end_byte].decode("utf-8", "ignore")
    if node.type == "function_declarator":
        decl = node.child_by_field_name("declarator")
        if decl is not None:
            return _find_decl_identifier(decl, src)
    for child in node.children:
        if child.type in ("function_declarator", "pointer_declarator", "parenthesized_declarator", "identifier"):
            res = _find_decl_identifier(child, src)
            if res is not None:
                return res
    return None


def attach_target_visibility(code: str, func_name: str) -> tuple[str, bool]:
    """Insert `__attribute__((noinline, used, visibility("default")))` strictly on `func_name`."""
    src = code.encode("utf-8", errors="replace")
    tree = _C_PARSER.parse(src)
    target_start: int | None = None

    def walk(node) -> None:
        nonlocal target_start
        if target_start is not None:
            return
        if node.type == "function_definition":
            decl = node.child_by_field_name("declarator")
            if _find_decl_identifier(decl, src) == func_name:
                target_start = node.start_byte
                return
        for c in node.children:
            walk(c)

    walk(tree.root_node)
    if target_start is None:
        return code, False
    attr = b'__attribute__((noinline, used, visibility("default")))\n'
    out = src[:target_start] + attr + src[target_start:]
    return out.decode("utf-8", errors="replace"), True


def _decompile_batch_worker(
    batch_items: list[dict[str, Any]],
    opt_level: str,
    batch_idx: int,
    target_arch: str = "x86_64",
    sym_prefix: str = "target",
    min_pseudo_chars: int = 25,
    max_pseudo_chars: int = 12000,
) -> list[dict[str, Any]]:
    """Compile a batch of C functions to stripped .so (ZERO DWARF, ONLY target symbols exported), run Ghidra once."""
    wdir = make_workdir(f"gh_{target_arch}_{opt_level}_{batch_idx}_")
    cc_bin = "gcc" if target_arch == "aarch64" else "x86_64-linux-gnu-gcc"
    batch_sym_prefix = f"{sym_prefix}_{batch_idx:04d}_"
    try:
        objs: list[Path] = []
        sym_to_item: dict[str, dict[str, Any]] = {}
        for j, item in enumerate(batch_items):
            sym = f"{batch_sym_prefix}{j:04d}"
            renamed = rename_function_in_source(item["ref_code"], item["orig_func_name"], sym)
            annotated, has_vis_attr = attach_target_visibility(renamed, sym)
            c_src = (
                f"{COMMON_C_HEADERS}\n"
                f"{item.get('extra_deps', '')}\n"
                f"{annotated}\n"
            )
            c_path = wdir / f"{sym}.c"
            o_path = wdir / f"{sym}.o"
            c_path.write_text(c_src, encoding="utf-8")
            cc_flags = [
                cc_bin,
                f"-{opt_level}",
                "-g0",
                "-fPIC",
                "-fwrapv",
                "-fno-stack-protector",
                "-w",
            ]
            if has_vis_attr:
                cc_flags.append("-fvisibility=hidden")
            cc_flags.extend(["-c", str(c_path), "-o", str(o_path)])
            r = subprocess.run(cc_flags, capture_output=True, timeout=15)
            if r.returncode == 0 and o_path.exists():
                objs.append(o_path)
                sym_to_item[sym] = item

        if not objs:
            return []

        # Linker version script: export ONLY target symbols in .dynsym; localize all helpers/tables.
        # Combined with -Wl,--strip-all, .symtab/.strtab and all debug/local symbols are completely removed.
        ver_map = wdir / "exports.map"
        ver_map.write_text(f"{{\n  global: {batch_sym_prefix}*;\n  local: *;\n}};\n", encoding="utf-8")

        so_path = wdir / f"batch_{opt_level}_{batch_idx}.so"
        link_base = [
            cc_bin,
            "-shared",
            "-Wl,--strip-all",
            f"-Wl,--version-script={ver_map}",
            "-Wl,--allow-multiple-definition",
        ]
        r_ld = subprocess.run(
            [*link_base, *[str(o) for o in objs], "-lm", "-o", str(so_path)],
            capture_output=True,
            timeout=30,
        )
        if r_ld.returncode != 0:
            # Fallback: allow unresolved symbols if an external dataset snippet calls an unknown helper
            r_ld = subprocess.run(
                [
                    *link_base,
                    "-Wl,--unresolved-symbols=ignore-all",
                    *[str(o) for o in objs],
                    "-lm",
                    "-o", str(so_path),
                ],
                capture_output=True,
                timeout=30,
            )
            if r_ld.returncode != 0:
                return []

        out_jsonl = wdir / "exported.jsonl"
        env = dict(os.environ)
        env["JAVA_HOME"] = JAVA_HOME_25
        env["PATH"] = f"{JAVA_HOME_25}/bin:" + env.get("PATH", "")

        proj_name = f"p_{opt_level}_{batch_idx}_{uuid.uuid4().hex[:6]}"
        r_gh = subprocess.run(
            [
                GHIDRA_HEADLESS,
                str(wdir),
                proj_name,
                "-import", str(so_path),
                "-scriptPath", GHIDRA_SCRIPT_DIR,
                "-postScript", "GhidraExport.java", str(out_jsonl), batch_sym_prefix,
                "-deleteProject",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if r_gh.returncode != 0 or not out_jsonl.exists():
            return []

        results: list[dict[str, Any]] = []
        for ln in out_jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            sym = row["func_name"]
            orig = sym_to_item.get(sym)
            if orig is None:
                continue
            # Neutralize symbol name to `func0` in ghidra_pseudo, asm, and ref_code
            neutral_name = orig.get("neutral_name", "func0")
            ghidra_pseudo = row["ghidra_pseudo"].replace(sym, neutral_name)
            asm_text = (row.get("asm") or "").replace(sym, neutral_name)
            ref_neutral = rename_function_in_source(orig["ref_code"], orig["orig_func_name"], neutral_name)
            if max_pseudo_chars > 0 and len(ghidra_pseudo) > max_pseudo_chars:
                continue
            if min_pseudo_chars > 0 and len(ghidra_pseudo) < min_pseudo_chars:
                continue
            rec = dict(orig)
            rec["func_name"] = neutral_name
            rec["ref_code"] = ref_neutral
            rec["ghidra_pseudo"] = ghidra_pseudo
            rec["rodata"] = row.get("rodata", {})
            rec["param_regs"] = row.get("param_regs", [])
            rec["stack_layout"] = row.get("stack_layout", [])
            rec["asm"] = asm_text
            rec["arch"] = target_arch
            rec["opt"] = opt_level
            arch_sfx = "_arm64" if target_arch == "aarch64" else ""
            rec["task_id"] = f"{orig['base_id']}{arch_sfx}_{opt_level}"
            results.append(rec)
        return results
    finally:
        cleanup_workdir(wdir)


def batch_decompile_functions(
    items: list[dict[str, Any]],
    opt_levels: list[str] = ["O0", "O1", "O2", "O3"],
    batch_size: int = 80,
    max_workers: int = 4,
    target_arch: str = "x86_64",
    sym_prefix: str = "target",
    min_pseudo_chars: int = 25,
    max_pseudo_chars: int = 12000,
) -> list[dict[str, Any]]:
    """Compile (x86_64 or aarch64) and Ghidra-decompile `items` across `opt_levels` in parallel batches.

    Preserves all requested optimization levels without dropping O3 rows that resemble O2.
    """
    jobs: list[tuple[list[dict[str, Any]], str, int]] = []
    b_idx = 0
    for opt in opt_levels:
        for i in range(0, len(items), batch_size):
            jobs.append((items[i : i + batch_size], opt, b_idx))
            b_idx += 1

    all_out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [
            ex.submit(
                _decompile_batch_worker,
                batch,
                opt,
                idx,
                target_arch,
                sym_prefix,
                min_pseudo_chars,
                max_pseudo_chars,
            )
            for batch, opt, idx in jobs
        ]
        for fut in as_completed(futs):
            try:
                all_out.extend(fut.result())
            except Exception as e:
                print(f"[batch_ghidra] worker error: {e}")
    return all_out

"""Shared prompt templates for Ghidra decompiler cleanup, CEGAR repair, and LLM-as-Judge."""

from __future__ import annotations

import random
import re
from typing import Optional

_GHIDRA_DIALECT_TYPE_RE = re.compile(r"\b(undefined8|undefined4|undefined2|undefined1|undefined)\b")
_GHIDRA_DIALECT_TYPE_MAP = {
    "undefined8": "int8",
    "undefined4": "int4",
    "undefined2": "int2",
    "undefined1": "int1",
    "undefined": "int1",
}


def apply_ghidra_dialect_augmentation(
    ghidra_pseudo: str,
    func_name: str,
    rng: random.Random,
    *,
    allow_part0: bool = True,
) -> str:
    """Augment Ghidra pseudo-C into the HuggingFace `decompile-eval` Ghidra dialect.

    - Converts `undefined8/4/2/1/undefined` to `int8/int4/int2/int1` without touching
      standard C types such as `int8_t` or `uint8_t`.
    - With 20% probability (when `allow_part0` is True), renames ONLY the function
      definition header `<func_name>(` -> `<func_name>_part_0(`.
    """
    out = _GHIDRA_DIALECT_TYPE_RE.sub(lambda m: _GHIDRA_DIALECT_TYPE_MAP[m.group(1)], ghidra_pseudo)
    if allow_part0 and func_name and not func_name.endswith("_part_0") and rng.random() < 0.20:
        hdr_def_re = re.compile(
            rf"(?m)^([ \t]*(?:[A-Za-z_][\w\s\*]*?[ \t\*])?)({re.escape(func_name)})"
            rf"(\s*\([^;{{}}]*\)(?:\s|/\*[\s\S]*?\*/|//[^\n]*\n)*\{{)"
        )
        out_new, n_sub = hdr_def_re.subn(r"\g<1>\g<2>_part_0\g<3>", out, count=1)
        if n_sub == 0:
            hdr_fallback_re = re.compile(
                rf"(?m)^([ \t]*(?:[A-Za-z_][\w\s\*]*?[ \t\*])?)({re.escape(func_name)})(\s*\()"
            )
            out_new = hdr_fallback_re.sub(r"\g<1>\g<2>_part_0\g<3>", out, count=1)
        out = out_new
    return out

SYSTEM_PROMPT = (
    "You are an expert C reverse engineer. Rewrite the given Ghidra decompiled pseudo-C function "
    "into clean, idiomatic, compilable C that preserves the EXACT observable behavior of the binary "
    "(including edge cases, wrapping integer arithmetic, memory accesses, and faults/crashes on invalid inputs).\n"
    "Rules:\n"
    "1. Preserve the exact target function name and C signature (or infer the exact C signature faithfully from the binary when no signature is given).\n"
    "2. Replace Ghidra placeholders (param_N, local_*, uVar*, iVar*, undefined*, redundant casts, raw pointer offsets, gotos) "
    "with clean C variable names, types, array indexing, and structured control flow.\n"
    "3. You may define small local `static` helper or comparator functions (e.g. for `qsort`) when needed, "
    "but do NOT invent external calls, new structs, fields, typedefs, or defensive bounds/null checks that are not in the binary.\n"
    "4. Never copy stack-protector canaries (`in_FS_OFFSET + 0x28`, `*(long *)0x28`, `__stack_chk_fail`) or fortified `__*_chk` calls "
    "(strip the extra buffer-size arg when lifting `__sprintf_chk`/`__strncpy_chk`/`__strcpy_chk` to standard `sprintf`/`strncpy`/`strcpy`).\n"
    "5. Lift glibc `__ctype_b_loc()` / `__ctype_tolower_loc()` / `__ctype_toupper_loc()` bitmasks into clean `<ctype.h>` calls "
    "(`isalpha`, `isdigit`, `isspace`, `isupper`, `islower`, `tolower`, `toupper`). When `-O2`/`-O3` emits an unrolled/SIMD vector loop "
    "plus scalar tail, recover the clean canonical scalar loop instead of transliterating vector lanes. Never leave Ghidra types "
    "(`int8`/`int4`/`int2`/`int1`/`undefined*`/`byte`/`uint`/`ulong`) or `_part_0` suffixes in C code.\n"
    "6. Do NOT include OS/file/process headers (unistd.h, sys/*, fcntl.h) or inline assembly.\n"
    "7. Output ONLY a single ```c ... ``` code block containing the complete function."
)


def build_cleanup_messages(
    ghidra_pseudo: str,
    target_signature: Optional[str] = None,
    extra_deps: str = "",
    rodata: Optional[dict[str, str]] = None,
    stack_layout: Optional[list[str]] = None,
    arch: Optional[str] = None,
    asm_snippet: Optional[str] = None,
    param_regs: Optional[list[str]] = None,
    target_func_name: Optional[str] = None,
    asm_only: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages for single-turn Ghidra cleanup (with optional signature, ABI regs, & disassembly)."""
    parts: list[str] = []
    if target_signature:
        parts.append(f"Target C signature (must match exactly):\n```c\n{target_signature};\n```")
    else:
        arch_note = (
            "Check `x86_64` argument registers (`RDI`/`RSI`/`RDX`/`RCX`/`R8`/`R9` for integer/pointer args, "
            "`XMM0`-`XMM7` for float/double args; or `X0`-`X7`/`S0`-`S7`/`D0`-`D7` on `aarch64`) "
            "to distinguish pointer (`T *`) vs scalar parameters and preserve exact parameter ordering. "
            "Note that Ghidra often prints float/double (`XMM`/`s`/`d`) parameters before integer/pointer (`RDI`/`RSI`/`x0`/`x1`) "
            "parameters even when the C signature places array/pointer and length arguments before scalar float/double thresholds; "
            "recover the natural C parameter order carefully and ALWAYS preserve the exact target function name (never rename it). "
            "Ghidra also frequently mis-infers `void` return type on stripped standalone functions when no caller is present: "
            "if the function allocates and populates a buffer via `malloc`/`calloc`/`realloc` without freeing it, or leaves a computed "
            "pointer/integer/float result live in `RAX`/`EAX`/`XMM0`/`X0`/`S0`/`D0` at `RET`, recover the real non-`void` return type "
            "and return that value explicitly. Use `const T *` for read-only pointer or string parameters that are never modified."
        )
        parts.append(
            "No target C signature is provided (zero-signature mode). "
            "Infer the exact standard C signature (return type, pointer vs scalar parameter types, and parameter order) "
            "from the Ghidra pseudo-C, ABI parameter registers, disassembly, and `.rodata` constants. "
            "Never leave non-C Ghidra types (`int8`, `int4`, `int2`, `int1`, `undefined*`, `byte`, `uint`, `ulong`) or `_part_0` suffixes. "
            + arch_note
        )
        if target_func_name and target_func_name.strip():
            parts.append(
                f"Target function name: {target_func_name.strip()} "
                "(infer the exact C return type and parameter types/order from the binary)"
            )
    if extra_deps and extra_deps.strip():
        dep_clean = extra_deps.strip()[:1200]
        parts.append(f"Available headers / definitions:\n```c\n{dep_clean}\n```")
    if rodata:
        ro_lines = "\n".join(f"  {k} = {v!r}" for k, v in list(rodata.items())[:32])
        parts.append(f"Referenced .rodata constants:\n{ro_lines}")
    if not asm_only and param_regs:
        reg_items = [str(r).strip() for r in param_regs if str(r).strip()][:16]
        if reg_items:
            reg_lines = "\n".join(f"  {r}" for r in reg_items)
            parts.append(
                "Binary ABI parameter register storage "
                "(match float/XMM/s/d regs separately from int/ptr RDI/RSI/x0/x1 regs):\n"
                f"{reg_lines}"
            )
    if not asm_only and stack_layout:
        st_lines = "\n".join(f"  {s}" for s in stack_layout[:12])
        arch_tag = f" ({arch})" if arch else ""
        parts.append(f"Ghidra stack frame layout{arch_tag} (adjacent slots may be one contiguous array):\n{st_lines}")
    if asm_snippet and asm_snippet.strip():
        asm_clean = asm_snippet.strip()[:6000]
        arch_tag = f" ({arch})" if arch else ""
        parts.append(f"Disassembly snippet{arch_tag} (stripped):\n```asm\n{asm_clean}\n```")
    if asm_only:
        parts.append("Decompile this stripped assembly function directly into clean, behaviour-equivalent C.")
    else:
        parts.append(f"Ghidra pseudo-C:\n```c\n{ghidra_pseudo.strip()}\n```")
        parts.append("Rewrite this function into clean, behaviour-equivalent C.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_cegar_repair_messages(
    base_messages: list[dict[str, str]],
    previous_response: str,
    diagnostic_feedback: str,
) -> list[dict[str, str]]:
    """Build Turn-2 Binary-Oracle CEGAR repair prompt from compiler/sanitizer/counterexample feedback."""
    return [
        *base_messages,
        {"role": "assistant", "content": previous_response},
        {
            "role": "user",
            "content": (
                "Differential verification against the binary oracle FAILED:\n"
                f"{diagnostic_feedback}\n\n"
                "Fix the discrepancy while keeping the code clean, faithful to the binary (do NOT add invented "
                "defensive guards if Crash Absence was reported), and matching the exact target signature "
                "(or exact binary ABI signature in zero-signature mode). "
                "Output ONLY one corrected ```c ... ``` code block."
            ),
        },
    ]


LLM_JUDGE_SYSTEM = (
    "You are an expert reverse engineer evaluating two decompiled C versions (Candidate A and Candidate B) "
    "of the same binary function. Judge strictly on code quality and human readability across DecompileBench's "
    "12 criteria: (1) identifier/variable naming clarity, (2) accurate & clean data types, (3) structured control flow "
    "(eliminating gotos/spaghetti), (4) elimination of decompiler artifacts (param_N, local_*, undefined*, raw byte-offset "
    "pointer casts), (5) conciseness without dead code, (6) idiomatic C array/loop syntax, (7) absence of hallucinated "
    "or ungrounded symbols, (8) expression simplicity, (9) semantic clarity, (10) maintainability, (11) faithful structure "
    "to original logic, and (12) overall reverse-engineering usefulness.\n"
    "Respond in JSON ONLY: {\"winner\": \"A\" | \"B\" | \"TIE\", \"score_a\": 1-10, \"score_b\": 1-10, \"reason\": \"brief sentence\"}."
)


def build_judge_messages(ghidra_pseudo: str, cand_a: str, cand_b: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": LLM_JUDGE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Original Ghidra pseudo-C:\n```c\n{ghidra_pseudo.strip()[:2500]}\n```\n\n"
                f"Candidate A:\n```c\n{cand_a.strip()[:2500]}\n```\n\n"
                f"Candidate B:\n```c\n{cand_b.strip()[:2500]}\n```\n\n"
                "Return JSON verdict."
            ),
        },
    ]

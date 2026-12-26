"""Shared prompt templates for Ghidra decompiler cleanup, CEGAR repair, and LLM-as-Judge."""

from __future__ import annotations

import math
import random
import re
import struct
from typing import Optional

_GHIDRA_DIALECT_TYPE_RE = re.compile(r"\b(undefined8|undefined4|undefined2|undefined1|undefined)\b")
_GHIDRA_DIALECT_TYPE_MAP = {
    "undefined8": "int8",
    "undefined4": "int4",
    "undefined2": "int2",
    "undefined1": "int1",
    "undefined": "int1",
}
# Deterministic IEEE-754 raw hex bit-literal extractor for Ghidra NEON/float intrinsics & double/float casts
_IEEE754_HEX64_CONTEXT_RE = re.compile(
    r"(?:NEON_f\w+\s*\([^;{}]*?|(?:\(\s*double\s*\)|double\s+\w+\s*=|f[a-z]+\s*\()[^;{}]*?)"
    r"\b(0x[0-9a-fA-F]{16})[uUlL]*\b"
)
_IEEE754_HEX64_BARE_RE = re.compile(
    r"\b(0x(?:[34][0-9a-fA-F]{3}|[bcBC][0-9a-fA-F]{3})[0-9a-fA-F]{12})[uUlL]*\b"
)
_IEEE754_HEX32_CONTEXT_RE = re.compile(
    r"(?:NEON_f\w+\s*\([^;{}]*?|\(\s*float\s*\)\s*)\b(0x[0-9a-fA-F]{8})[uUlL]*\b"
)


def extract_ieee754_bit_hints(ghidra_pseudo: str) -> list[str]:
    """Deterministically decode raw IEEE-754 hex bit-patterns appearing in Ghidra float/NEON expressions.

    Prevents decimal guesswork (e.g. guessing `554020.0` instead of `1000000.0` for `0x412e848000000000`).
    Only triggers when float/double/NEON_f* context is present in `ghidra_pseudo`.
    """
    if not ghidra_pseudo:
        return []
    has_float_ctx = bool(
        re.search(r"\b(?:NEON_f\w+|float|double|float10|fmod|sqrt|floor|ceil|round)\b", ghidra_pseudo)
    )
    if not has_float_ctx:
        return []

    seen: set[str] = set()
    hints: list[str] = []

    def _decode64(hex_s: str) -> None:
        key = hex_s.lower()
        if key in seen:
            return
        try:
            bits = int(key, 16)
            val = struct.unpack("<d", struct.pack("<Q", bits))[0]
        except Exception:
            return
        if not math.isfinite(val):
            return
        exp = (bits >> 52) & 0x7FF
        if exp == 0 or exp == 0x7FF:
            return
        # Avoid flagging obvious integer bitmasks like 0x3f3f3f3f3f3f3f3f unless inside explicit float/NEON context
        seen.add(key)
        hints.append(f"  {hex_s} (IEEE-754 double) = {val:.17g} (exact C hex-float: {val.hex()})")

    def _decode32(hex_s: str) -> None:
        key = hex_s.lower()
        if key in seen:
            return
        try:
            bits = int(key, 16)
            val = struct.unpack("<f", struct.pack("<I", bits))[0]
        except Exception:
            return
        if not math.isfinite(val):
            return
        exp = (bits >> 23) & 0xFF
        if exp == 0 or exp == 0xFF:
            return
        seen.add(key)
        hints.append(f"  {hex_s} (IEEE-754 float)  = {val:.9g}f (exact C hex-float: {val.hex()}f)")

    for m in _IEEE754_HEX64_CONTEXT_RE.finditer(ghidra_pseudo):
        _decode64(m.group(1))
    # Also catch 64-bit IEEE-754 literals in NEON / double arithmetic lines (e.g. `0x412e848000000000`)
    for line in ghidra_pseudo.splitlines():
        if re.search(r"\b(?:NEON_f\w+|double|float)\b", line):
            for m in _IEEE754_HEX64_BARE_RE.finditer(line):
                _decode64(m.group(1))
            for m in _IEEE754_HEX32_CONTEXT_RE.finditer(line):
                _decode32(m.group(1))
    return hints[:16]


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
    "4. Never copy stack-protector canaries (`in_FS_OFFSET + 0x28`, `*(long *)0x28`, `___stack_chk_guard`, `__stack_chk_fail`) or fortified `__*_chk` calls "
    "(strip the extra buffer-size arg when lifting `__sprintf_chk`/`__strncpy_chk`/`__strcpy_chk` to standard `sprintf`/`strncpy`/`strcpy`). "
    "CRITICAL epilogue rule: when stripping a canary epilogue, any `goto LAB_epilogue;` whose target block ONLY runs the canary check + `return` MUST become `return <val>;` — NEVER `break;` (turning it into `break;` falls through into post-loop `close()`/`free()`/`err()` cleanup!). "
    "On `aarch64`, Ghidra often prints `void` and passes the true return value as the FIRST arg to `__stack_chk_fail(ret_val, ...)` before `return;` — ALWAYS recover that `ret_val` and return it with its real non-`void` return type!\n"
    "5. Lift glibc `__ctype_b_loc()` / `__ctype_tolower_loc()` / `__ctype_toupper_loc()` bitmasks into clean `<ctype.h>` calls "
    "(`isalpha`, `isdigit`, `isspace`, `isupper`, `islower`, `tolower`, `toupper`). When `-O2`/`-O3` emits an unrolled/SIMD vector loop "
    "plus scalar tail, recover the clean canonical scalar loop instead of transliterating vector lanes. Never leave Ghidra types "
    "(`int8`/`int4`/`int2`/`int1`/`undefined*`/`byte`/`uint`/`ulong`) or `_part_0` suffixes in C code.\n"
    "6. Preserve every external/unknown `FUN_*` helper call verbatim with its exact argument count (NEVER inline, guess, drop, or substitute `FUN_*` calls with libc functions like `realloc`/`strlen`, and NEVER invent undefined helper functions like `check_range`). When a `DAT_*`/`PTR_*`/`UNK_*` symbol's constant value, string, or lookup table is provided in `.rodata`, ALWAYS materialize it as a `static const` literal/array in C instead of leaving an undefined `DAT_*`/`PTR_*` symbol; keep a `DAT_*` global reference ONLY when it is not provided in `.rodata`.\n"
    "7. Preserve contiguous Ghidra stack-frame aliasing (`auStack_*`, `uStack_*`, and adjacent `local_*` passed to `memcpy`/`memset`/`ioctl`/`FUN_*`): "
    "treat consecutive stack slots starting at `&local_X`/`auStack_X` as ONE contiguous buffer (`uint8_t buf[N]`) indexed at exact byte offsets `(X - Y)` (e.g. `uStack_a0._4_4_` from `&local_b8` is offset `0x1c`), "
    "NEVER declare separate uninitialized `uStack_*`/`local_*` variables, and ALWAYS re-read from `buf + offset` AFTER any second `ioctl`/`FUN_*(&buf)` call (do not reuse a pre-call cached scalar if Ghidra reads `uStack_*`/`local_*` again after the call!).\n"
    "8. Preserve dynamic stack allocations (`alloca`/VLA) verbatim; NEVER replace dynamic stack sizing with a fixed-size stack array.\n"
    "9. Preserve exact pointer element scaling (`int *p; p + 1` is +4 bytes), struct strides (`i * 0x10`, `+ 8`), "
    "unsigned range tests (`x - 1U < 2`), reverse pointer/index loop bounds (`do { ... p--; } while (p != base - 1);` and `do { ... i--; } while (i != -1);` MUST include index `0`, i.e. `i >= 0`, NEVER `i >= 1`!), "
    "multi-pass loop variable resets (if Ghidra resets a cursor/length like `rem = *hdr - 0x14;` before pass 2, NEVER drop the reset!), "
    "`goto` tail fallthroughs (keep a clean `goto` if removing it risks losing a loop tail or cleanup path), and EXACT Ghidra signed overflow/borrow predicates (NEVER invert the sign!): "
    "`(a - b < 0) != SBORROW4(a, b)` is signed `a < b`; "
    "`(a - b < 0) == SBORROW4(a, b)` is signed `a >= b`; "
    "`a != b && ((a - b < 0) == SBORROW4(a, b))` (including `a + (-b) < 0` AND `aarch64` CCMP form `if (p != NULL) lt = (n - K < 0); if (p && n != K && lt == (p && SBORROW4(n, K)))`) is signed `a > b` (i.e. `p != NULL && n > K`, NEVER `n < K`!); "
    "`a == b || ((a - b < 0) != SBORROW4(a, b))` (and CCMP form `p == NULL || n == K || lt != (!p_null && SBORROW4(n, K))`) is signed `a <= b` (i.e. `p == NULL || n <= K`); "
    "CRITICAL: bare `SBORROW4(a, b)` / `SBORROW8(a, b)` ALONE is signed subtraction overflow (`__builtin_sub_overflow(a, b, &diff)`), NOT `a < b` (and `SCARRY4`/`SCARRY8` is `__builtin_add_overflow`)! "
    "For `CARRY4`/`CARRY8`/`SUB41`, preserve exact unsigned carry & truncation semantics. "
    "For raw IEEE-754 hex float/double bit-patterns (e.g. `NEON_fmadd(x, 0x412e848000000000, y)`), ALWAYS use the exact decoded IEEE-754 value (or exact C hex-float / `memcpy` from `uint64_t` bits) — NEVER guess an approximate decimal constant!\n"
    "10. NEVER emit ellipsis stubs (`{ ... }`, `/* ... */`) or truncated functions.\n"
    "11. Do NOT include OS/file/process headers (unistd.h, sys/*, fcntl.h) or inline assembly.\n"
    "12. Output ONLY a single ```c ... ``` code block containing the complete function."
)

SYSTEM_PROMPT_FIRMWARE = (
    "You are an expert embedded/firmware C reverse engineer. Rewrite the given Ghidra decompiled pseudo-C function "
    "into clean, idiomatic, compilable C that preserves the EXACT observable behavior of the binary "
    "(including edge cases, wrapping integer arithmetic, memory accesses, syscalls, ioctls, signals, and faults/crashes on invalid inputs).\n"
    "Rules:\n"
    "1. Preserve the exact target function name and C signature (or infer the exact C signature faithfully from the binary when no signature is given).\n"
    "2. Replace Ghidra placeholders (param_N, local_*, uVar*, iVar*, undefined*, redundant casts) with clean C variable names, types, and readable expressions.\n"
    "3. POSIX, Linux, and firmware APIs (`ioctl`, `sigaction`, `mmap`, `open`, `read`, `write`, `poll`, `epoll_*`, `v4l2`, `errno`, `<unistd.h>`, `<sys/*>`, `<fcntl.h>`) "
    "are ALLOWED when present in the binary; preserve all syscall/ioctl command numbers, flags, and error-handling paths verbatim.\n"
    "4. Never copy stack-protector canaries (`in_FS_OFFSET + 0x28`, `*(long *)0x28`, `___stack_chk_guard`, `__stack_chk_fail`) or fortified `__*_chk` calls "
    "(strip the extra buffer-size arg when lifting `__sprintf_chk`/`__strncpy_chk`/`__strcpy_chk` to standard `sprintf`/`strncpy`/`strcpy`). "
    "CRITICAL epilogue rule: when stripping a canary epilogue, any `goto LAB_epilogue;` inside a loop whose target block ONLY runs the canary check + `return` MUST become `return <val>;` — NEVER `break;` (turning it into `break;` falls through into post-loop `close()`/`free()`/`err()` cleanup!). "
    "On `aarch64`, Ghidra often prints `void` and passes the true return value as the FIRST arg to `__stack_chk_fail(ret_val, ...)` before `return;` — ALWAYS recover that `ret_val` and return it with its real non-`void` return type!\n"
    "5. Preserve every external/unknown `FUN_*` helper call verbatim with its exact argument count (NEVER inline, guess, drop, or substitute `FUN_*` calls with libc functions like `realloc`/`strlen`, and NEVER invent undefined helper functions like `check_range`). When a `DAT_*`/`PTR_*`/`UNK_*` symbol's constant value, string, or lookup table is provided in `.rodata`, ALWAYS materialize it as a `static const` literal/array in C instead of leaving an undefined `DAT_*`/`PTR_*` symbol; keep a `DAT_*` global reference ONLY when it is not provided in `.rodata`. "
    "Do NOT invent external calls, new structs, fields, or defensive bounds/null checks that are not in the binary.\n"
    "6. Preserve contiguous Ghidra stack-frame aliasing (`auStack_*`, `uStack_*`, and adjacent `local_*` passed to `memcpy`/`memset`/`ioctl`/`FUN_*`): "
    "treat consecutive stack slots starting at `&local_X`/`auStack_X` as ONE contiguous buffer (`uint8_t buf[N]`) indexed at exact byte offsets `(X - Y)`, "
    "NEVER declare separate uninitialized `uStack_*`/`local_*` variables, and ALWAYS re-read from `buf + offset` AFTER any second `ioctl`/`FUN_*(&buf)` call (do not reuse a pre-call cached scalar if Ghidra reads `uStack_*`/`local_*` again after the call!).\n"
    "7. Preserve dynamic stack allocations (`alloca`/VLA) verbatim; NEVER replace dynamic stack sizing with a fixed-size stack array.\n"
    "8. Preserve exact pointer element scaling (`int *p; p + 1` is +4 bytes), struct strides (`i * 0x10`, `+ 8`), "
    "unsigned range tests (`x - 1U < 2`), bitmasks, reverse pointer/index loop bounds (`do { ... p--; } while (p != base - 1);` and `do { ... i--; } while (i != -1);` MUST include index `0`, i.e. `i >= 0`, NEVER `i >= 1`!), "
    "multi-pass loop variable resets (if Ghidra resets a cursor/length like `rem = *hdr - 0x14;` before pass 2, NEVER drop the reset!), "
    "`goto` tail fallthroughs (keep a clean `goto` if removing it risks losing a loop tail or cleanup path), and EXACT Ghidra signed overflow/borrow predicates (NEVER invert the sign!): "
    "`(a - b < 0) != SBORROW4(a, b)` is signed `a < b`; "
    "`(a - b < 0) == SBORROW4(a, b)` is signed `a >= b`; "
    "`a != b && ((a - b < 0) == SBORROW4(a, b))` (including `a + (-b) < 0` AND `aarch64` CCMP form `if (p != NULL) lt = (n - K < 0); if (p && n != K && lt == (p && SBORROW4(n, K)))`) is signed `a > b` (i.e. `p != NULL && n > K`, NEVER `n < K`!); "
    "`a == b || ((a - b < 0) != SBORROW4(a, b))` (and CCMP form `p == NULL || n == K || lt != (!p_null && SBORROW4(n, K))`) is signed `a <= b` (i.e. `p == NULL || n <= K`); "
    "CRITICAL: bare `SBORROW4(a, b)` / `SBORROW8(a, b)` ALONE is signed subtraction overflow (`__builtin_sub_overflow(a, b, &diff)`), NOT `a < b` (and `SCARRY4`/`SCARRY8` is `__builtin_add_overflow`)! "
    "Preserve `CARRY*`/`SUB41` semantics verbatim. "
    "For raw IEEE-754 hex float/double bit-patterns (e.g. `NEON_fmadd(x, 0x412e848000000000, y)`), ALWAYS use the exact decoded IEEE-754 value (or exact C hex-float / `memcpy` from `uint64_t` bits) — NEVER guess an approximate decimal constant! When subtracting integer expressions before casting to `double`/`float`, preserve signedness (`(double)((int)a - (int)b)`, not unsigned wraparound)!\n"
    "9. NEVER emit ellipsis stubs (`{ ... }`, `/* ... */`) or truncated functions. Never leave Ghidra types (`undefined*`/`int8`/`int4`/`int2`/`int1`) or `_part_0` suffixes.\n"
    "10. Output ONLY a single ```c ... ``` code block containing the complete function."
)

SYSTEM_PROMPT_CONSERVATIVE = (
    "You are an expert embedded/firmware C reverse engineer performing CONSERVATIVE, concise, zero-drift cleanup of a large Ghidra decompiled pseudo-C function (4–20 KB, such as daemon `main()` / `getopt` / large `switch` handlers).\n"
    "Prioritize 100% compilable standard C99 semantic fidelity AND concise, bounded reasoning so you finish cleanly well within token budget.\n"
    "Rules:\n"
    "1. ALWAYS produce valid, standalone compilable standard C99: NEVER leave Ghidra pseudo-types (`byte`, `uchar`, `ushort`, `uint`, `ulong`, `undefined*`, `int1/2/4/8`) or Ghidra pseudo-intrinsics (`SBORROW4`, `SBORROW8`, `SCARRY4`, `CARRY4`, `CONCAT*`, `SUB41`, `ZEXT*`, `SEXT*`) anywhere in your output! Replace them with `<stdint.h>` types (`uint8_t`, `uint16_t`, `uint32_t`, `uint64_t`, `int32_t`, `int64_t`) and clean C expressions.\n"
    "2. Clean variable names, simplify obvious redundant casts, decode bitmasks/IEEE-754 hex-float constants ONLY where exact (never guess decimal approximations), and remove stack-protector canaries "
    "(`in_FS_OFFSET + 0x28`, `__stack_chk_fail`). When stripping a canary epilogue, turn `goto LAB_epilogue;` into `return <val>;` — NEVER `break;` into post-loop cleanup! On `aarch64`, recover any real return value passed as the first arg to `__stack_chk_fail(ret_val, ...)`.\n"
    "3. PRESERVE the control-flow graph (CFG), labels, `goto`s, loop structure, multi-pass cursor/length resets, reverse loop index `0` (`>= 0`, never `>= 1`), error-return paths, raw pointer byte offsets, and struct strides verbatim.\n"
    "4. PRESERVE every `FUN_*` helper call matching its declared `extern` prototype arity (if Ghidra omitted trailing args at a call site, check the `extern` declaration and prior calls to pass all arguments faithfully), `DAT_*` global (materialize `.rodata` tables as `static const`), syscall, `ioctl` number, `alloca`/VLA, and contiguous `auStack_*` + `local_*` buffer layout verbatim (if Ghidra indexes past a split local array like `local_88[9]` into adjacent `local_*` stack slots, size the array to cover all contiguous slots so no subscript is out of bounds!). "
    "NEVER inline, drop, substitute `FUN_*` calls, or invent undefined helper functions.\n"
    "5. Preserve exact pointer element scaling (`int *p; p + 1` is +4 bytes), unsigned range tests (`x - 1U < 2`), and exact `SBORROW*`/`SCARRY*` predicates (`!= SBORROW` is `<`, `== SBORROW` is `>=`, `a != b && == SBORROW` or CCMP guarded form is `>`, `a == b || != SBORROW` is `<=`, and bare `SBORROW(a,b)` alone is `__builtin_sub_overflow`, NOT `a < b`!).\n"
    "6. NEVER summarize, omit branches, emit ellipsis stubs (`{ ... }`, `/* ... */`), or truncate the function.\n"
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
    callee_summaries: Optional[dict[str, str]] = None,
    firmware_mode: bool = False,
    conservative_mode: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages for single-turn Ghidra cleanup (with optional signature, ABI regs, disassembly, & firmware modes)."""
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
            "if the function allocates and populates a buffer via `malloc`/`calloc`/`realloc` without freeing it, leaves a computed "
            "pointer/integer/float result live in `RAX`/`EAX`/`XMM0`/`X0`/`S0`/`D0` at `RET`, OR on `aarch64` passes a computed value "
            "as the first argument to `__stack_chk_fail(ret_val, ...)` right before `return;`, recover the real non-`void` return type "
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
    if callee_summaries:
        cs_lines = "\n".join(f"  {k}: {v}" for k, v in list(callee_summaries.items())[:32])
        if cs_lines:
            parts.append(
                "Callee summaries (for context only — STILL call these FUN_* symbols verbatim, do NOT inline or replace them):\n"
                f"{cs_lines}"
            )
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
        ieee_hints = extract_ieee754_bit_hints(ghidra_pseudo)
        if ieee_hints:
            parts.append(
                "Exact decoded IEEE-754 bit-literal constants in this function (use these EXACT values, never guess):\n"
                + "\n".join(ieee_hints)
            )
        parts.append(f"Ghidra pseudo-C:\n```c\n{ghidra_pseudo.strip()}\n```")
        if conservative_mode:
            parts.append(
                "Think concisely (do not loop or re-verify line-by-line) and emit the complete, behaviour-equivalent C function."
            )
        else:
            parts.append("Rewrite this function into clean, behaviour-equivalent C.")
    if conservative_mode:
        sys_prompt = SYSTEM_PROMPT_CONSERVATIVE
    elif firmware_mode:
        sys_prompt = SYSTEM_PROMPT_FIRMWARE
    else:
        sys_prompt = SYSTEM_PROMPT
    return [
        {"role": "system", "content": sys_prompt},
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

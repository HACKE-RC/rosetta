"""Static semantic-fidelity gate for decompiled C candidates (v9 firmware & systems hardening).

Uses tree-sitter-c + static dataflow/offset analysis to catch real-world decompiler semantic
drift, hallucination, and memory-safety regressions WITHOUT needing execution:
  1. `truncated_output`: truncated / unbalanced C or empty function body.
  2. `ellipsis_stub`: `{ ... }`, `...;`, or `/* ... */`-only stub body (not variadic params).
  3. `stmt_collapse`: non-trivial Ghidra function (>= 8 non-canary statements) collapsed to
     < 35% statement count while dropping callees or loops.
  4. `dropped_callee` / `callee_arity_mismatch` / `dropped_sys_callee`: missing external
     `FUN_*` / `PTR_*` / non-libc / critical system callees or wrong argument count.
  5. `stack_alias_split` / `oob_const_index` / `uninit_local_read`: Ghidra stack-frame
     aliasing (`auStack_*` / `&local_*`) split into uninitialized local reads or constant OOB
     array indexing.
  6. `vla_to_fixed_buf`: Ghidra dynamic stack allocation (`alloca` / `-(... & ~0xf)`) replaced
     by fixed-size stack buffer (`char buf[N]`, N >= 256) with unbounded `memcpy`/`strcpy`.
  7. `ptr_scale_narrow`: Ghidra multi-byte typed pointer param (`int *`, `long *`, ...)
     dereferenced at `+ 1` / `[1]` narrowed to 1-byte pointer (`uint8_t *`, `char *`) indexed
     at `[1]`.
  8. `stride_collapse`: Ghidra struct-stride array indexing (`* 0x10` / `<< 4` / `* 0x18` /
     `* 0x20` with paired `+ 8` / `+ 0x10`) collapsed into `arr[i]` and `arr[i + 1]` on
     `void **` / `long *` with `i++`.
  9. `dropped_magic_const`: distinctive 32-bit ioctl/magic hex constant (`>= 0x10000`) dropped
     without a known symbolic replacement (`VIDIOC_*`, `SIOC*`, `CAN_*`, `I2C_*`, `TIOC*`, `FION*`).
 10. `realloc_self_free`: `if (!p) { free(p); }` after `p = realloc(p, ...)` or shrinking
     growth `(count + 1)` when Ghidra grew by `(count + K)` (`K >= 4`).
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from typing import Optional
import tree_sitter_c as tsc
from tree_sitter import Language, Parser

from decomp_verify.ast_audit import (
    SAFE_LIBC_CALLEES,
    _has_ellipsis_stub,
    _strip_comments_and_strings,
    _unwrap_parens,
)
from decomp_verify.signatures import is_truncated_c

C_LANGUAGE = Language(tsc.language())
_PARSER = Parser(C_LANGUAGE)


@dataclass
class FidelityViolation:
    code: str
    severity: str  # "hard" or "soft"
    detail: str


@dataclass
class FidelityReport:
    passed: bool
    hard_violations: list[FidelityViolation] = field(default_factory=list)
    soft_violations: list[FidelityViolation] = field(default_factory=list)
    penalty: float = 0.0


# Boilerplate / compiler / Ghidra pseudo-intrinsics that may legitimately disappear during lifting
_BOILERPLATE_CALLEES = {
    "__stack_chk_fail",
    "__assert_fail",
    "__errno_location",
    "__ctype_b_loc",
    "__ctype_tolower_loc",
    "__ctype_toupper_loc",
    "__isoc99_sscanf",
    "__isoc99_scanf",
    "__isoc99_fscanf",
    "__memcpy_chk",
    "__memmove_chk",
    "__memset_chk",
    "__strcpy_chk",
    "__strncpy_chk",
    "__strcat_chk",
    "__strncat_chk",
    "__sprintf_chk",
    "__snprintf_chk",
    "__vsprintf_chk",
    "__vsnprintf_chk",
    "__printf_chk",
    "__fprintf_chk",
    "__dprintf_chk",
    "__vfprintf_chk",
    "__read_chk",
    "__pread_chk",
    "__realpath_chk",
    "__fgets_chk",
    "__gethostname_chk",
    "__longjmp_chk",
    # Common printf/stdio/stdlib/posix wrappers that may be lifted or folded into standard libc
    "printf", "fprintf", "puts", "putchar", "fputs", "fputc", "fwrite", "fflush",
    "perror", "warn", "warnx", "err", "errx",
    "malloc", "calloc", "realloc", "alloca", "exit", "abort",
    "memcpy", "memmove", "memset", "memcmp", "strlen", "strnlen",
    "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "strncat",
    "strchr", "strrchr", "strstr", "strtol", "strtoul", "strtoll", "strtoull",
    "strtod", "strtof", "atoi", "atol", "atoll", "snprintf", "sprintf", "sscanf",
    "bzero", "bcmp", "bcopy", "index", "rindex",
    "__builtin_bswap16", "__builtin_bswap32", "__builtin_bswap64",
    "__builtin_expect", "__builtin_unreachable",
}

_GHIDRA_CAST_AND_INTRINSIC_CALLEES = {
    # Ghidra pseudo-C scalar/typedef names misparsed as call_expression in `(ulong)(x)` casts
    "byte", "sbyte", "uchar", "ushort", "uint", "ulong", "ulonglong", "longlong",
    "bool", "wchar_t", "wchar16", "wchar32", "code", "pointer",
    "undefined", "undefined1", "undefined2", "undefined3", "undefined4",
    "undefined5", "undefined6", "undefined7", "undefined8", "undefined16",
    "int1", "int2", "int3", "int4", "int5", "int6", "int7", "int8", "int16",
    "uint1", "uint2", "uint3", "uint4", "uint5", "uint6", "uint7", "uint8", "uint16",
    "unkbyte10", "unkuint10", "unkint10", "float10", "float16",
    "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
}

# x86 SSE/AVX & ARM NEON Ghidra decompiler SIMD intrinsics that legitimately fold into scalar C
_SIMD_INTRINSIC_RE = re.compile(
    r"^(?:"
    r"(?:add|sub|mul|div|min|max|sqrt|rcp|rsqrt|cmp|and|andn|or|xor|mov|shuf|unpck[hl]|cvt[a-z0-9]+|ucomi|comi|hadd|hsub)[ps][sd]|"
    r"p(?:add|sub|mul|min|max|avg|cmp|and|andn|or|xor|sll|srl|sra|shuf|unpck|pack|alignr|mov|ext|ins|sad|madd|abs|sign|blend|test)[a-z0-9]*|"
    r"v(?:add|sub|mul|div|min|max|mov|shuf|perm|blend|cmp|and|or|xor|p[a-z]+)[a-z0-9]*|"
    r"mov[a-z0-9]*(?:ps|pd|ss|sd|dqa|dqu|q|d)|"
    r"lddqu|maskmovdqu|pmovmskb|movmskps|movmskpd"
    r")$"
)

_GHIDRA_PSEUDO_CALLEE_RE = re.compile(
    r"^(?:"
    r"__.*_chk|"
    r"__ctype_.*_loc|"
    r"NEON_.*|"
    r"CONCAT\d+|"
    r"SUB\d+|"
    r"ZEXT\d+|"
    r"SEXT\d+|"
    r"CARRY\d+|"
    r"SCARRY\d+|"
    r"SBORROW\d+|"
    r"ROUND|"
    r"ABS|"
    r"SQRT|"
    r"NAN|"
    r"POPCOUNT|"
    r"LZCOUNT|"
    r"INT_.*|"
    r"FLOAT_.*|"
    r"BOOL_.*|"
    r"PIECE|"
    r"SWI|"
    r"LOCK|"
    r"UNLOCK|"
    r"halt_baddata|"
    r"trap|"
    r".*_part_\d+"
    r")$"
)
# Critical system/resource callees whose silent removal indicates real semantic drift
_CRITICAL_SYS_CALLEES = {
    "ioctl",
    "v4l2_ioctl",
    "v4l2_munmap",
    "v4l2_mmap",
    "v4l2_open",
    "v4l2_close",
    "munmap",
    "sigaction",
    "sigemptyset",
    "sigaddset",
    "free",
}

_SYMBOLIC_MAGIC_PREFIXES = (
    "VIDIOC_",
    "V4L2_",
    "SIOC",
    "CAN_",
    "I2C_",
    "TIOC",
    "FION",
    "SO_",
    "SOL_",
    "AF_",
    "PF_",
    "MSG_",
    "O_",
    "SA_",
    "SIG",
    "MAP_",
    "PROT_",
    "E",
    "IOC_",
    "_IO",
    "_IOR",
    "_IOW",
    "_IOWR",
)

# Common non-magic bitmasks / sentinel / alignment / shift / ASCII constants to ignore in magic check
_COMMON_NON_MAGIC_CONSTS = {
    0xFFFF,
    0x10000,
    0x10001,
    0x7FFF,
    0x8000,
    0xFFFFF,
    0x100000,
    0xFFFFFF,
    0x1000000,
    0x7FFFFFF,
    0xFFFFFFF,
    0x7FFFFFFF,
    0x80000000,
    0xFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFF0,
    0xFFFFFFFFFFFFFFF8,
    0xFFFFFFFFFFFFFFFC,
    0xFFFFFFFFFFFFFFFE,
    0xFFFFFFFFFFFFF000,
    0xFFFFFFFF00000000,
    0x00000000FFFFFFFF,
    0x7FFFFFFFFFFFFFFF,
    0x8000000000000000,
    0x01010101,
    0x80808080,
    0x7F7F7F7F,
    0xFEFEFEFF,
    0x0101010101010101,
    0x8080808080808080,
    0x55555555,
    0x33333333,
    0x0F0F0F0F,
    0x00FF00FF,
    0x0000FFFF,
    0xFFFF0000,
    0xFF000000,
    0x00FF0000,
    0x0000FF00,
    0x000000FF,
}

_MULTI_BYTE_SCALAR_BASES = {
    "short", "ushort", "unsigned short", "signed short", "int16_t", "uint16_t",
    "int", "uint", "unsigned", "unsigned int", "signed", "signed int", "int32_t", "uint32_t",
    "undefined2", "undefined4", "undefined8",
    "long", "ulong", "unsigned long", "signed long", "long long", "longlong", "ulonglong",
    "unsigned long long", "signed long long", "int64_t", "uint64_t", "size_t", "ssize_t",
    "intptr_t", "uintptr_t", "ptrdiff_t", "float", "double",
}

_SINGLE_BYTE_SCALAR_BASES = {
    "char", "signed char", "unsigned char", "int8_t", "uint8_t", "byte", "undefined", "undefined1",
}

_C_KEYWORDS_AND_BUILTINS = {
    "NULL", "true", "false", "sizeof", "alignof", "offsetof",
    "stdin", "stdout", "stderr", "errno",
    "EXIT_SUCCESS", "EXIT_FAILURE", "EOF",
    "INT_MAX", "INT_MIN", "UINT_MAX", "LONG_MAX", "LONG_MIN", "ULONG_MAX",
    "SIZE_MAX", "CHAR_BIT", "DBL_MAX", "FLT_MAX", "INFINITY", "NAN",
}


def _node_text(node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "ignore")


def _parse_int_literal(text: str) -> Optional[int]:
    s = text.strip()
    s = re.sub(r"[uUlL]+$", "", s)
    if not s:
        return None
    try:
        return int(s, 0)
    except ValueError:
        return None
def _is_boilerplate_callee(name: str) -> bool:
    if name in _BOILERPLATE_CALLEES or name in SAFE_LIBC_CALLEES or name in _GHIDRA_CAST_AND_INTRINSIC_CALLEES:
        return True
    if _GHIDRA_PSEUDO_CALLEE_RE.match(name) or _SIMD_INTRINSIC_RE.match(name):
        return True
    return False


def _find_primary_function(root, src: bytes):
    """Return the primary (last non-static, or last) function_definition node in `root`."""
    funcs = []
    for c in root.children:
        if c.type == "function_definition":
            funcs.append(c)
    if not funcs:
        # Walk recursively in case wrapped in preprocessor/linkage blocks
        stack = list(root.children)
        while stack:
            n = stack.pop(0)
            if n.type == "function_definition":
                funcs.append(n)
            else:
                stack.extend(n.children)
    if not funcs:
        return None
    non_static = []
    for fn in funcs:
        is_st = any(
            ch.type == "storage_class_specifier" and _node_text(ch, src).strip() == "static"
            for ch in fn.children
        )
        if not is_st:
            non_static.append(fn)
    return non_static[-1] if non_static else funcs[-1]

def _extract_func_name(fn_node, src: bytes) -> str:
    decl = fn_node.child_by_field_name("declarator")
    if decl is None:
        return ""
    stack = [decl]
    while stack:
        cur = stack.pop()
        if cur.type == "function_declarator":
            inner = cur.child_by_field_name("declarator")
            if inner is not None and inner.type == "identifier":
                return _node_text(inner, src)
            break
        stack.extend(cur.children)
    return ""


def _extract_declarator_name_and_ptr(decl, src: bytes) -> tuple[str, int, Optional[int], bool]:
    """Return (name, ptr_depth, array_const_size, is_array)."""
    ptr_depth = 0
    arr_size: Optional[int] = None
    is_array = False
    name = ""
    cur = decl
    while cur is not None:
        t = cur.type
        if t == "identifier":
            name = _node_text(cur, src)
            break
        elif t == "pointer_declarator":
            ptr_depth += 1
            cur = cur.child_by_field_name("declarator")
        elif t == "array_declarator":
            is_array = True
            sz = cur.child_by_field_name("size")
            if sz is not None and arr_size is None:
                arr_size = _parse_int_literal(_node_text(sz, src))
            cur = cur.child_by_field_name("declarator")
        elif t == "parenthesized_declarator":
            inner = [c for c in cur.children if c.type not in ("(", ")")]
            cur = inner[0] if inner else None
        elif t == "function_declarator":
            cur = cur.child_by_field_name("declarator")
        elif t == "init_declarator":
            cur = cur.child_by_field_name("declarator")
        else:
            break
    return name, ptr_depth, arr_size, is_array

def _extract_type_spec_str(node, src: bytes) -> tuple[str, bool]:
    """Extract normalized base type string and whether it is a struct/union/enum aggregate."""
    parts: list[str] = []
    is_aggregate = False
    for c in node.children:
        t = c.type
        if t in ("primitive_type", "sized_type_specifier", "type_identifier"):
            txt = _node_text(c, src).strip()
            parts.append(txt)
        elif t in ("struct_specifier", "union_specifier"):
            is_aggregate = True
            parts.append(_node_text(c, src).strip())
        elif t == "enum_specifier":
            parts.append("int")
    norm = " ".join(" ".join(parts).split())
    # Strip qualifiers
    toks = [w for w in norm.split() if w not in ("const", "volatile", "restrict", "__restrict", "register", "static", "extern", "inline")]
    return " ".join(toks), is_aggregate


def _collect_calls_with_arity(root, src: bytes) -> dict[str, set[int]]:
    """Return mapping callee_name -> set of argument counts observed in call_expression nodes."""
    calls: dict[str, set[int]] = {}

    def walk(n):
        if n.type == "call_expression":
            fn = _unwrap_parens(n.child_by_field_name("function"))
            while fn is not None and fn.type == "pointer_expression":
                fn = _unwrap_parens(fn.child_by_field_name("argument"))
            if fn is not None and fn.type == "identifier":
                cname = _node_text(fn, src)
                args_node = n.child_by_field_name("arguments")
                if args_node is not None:
                    argc = sum(1 for ch in args_node.children if ch.type not in ("(", ")", ","))
                else:
                    argc = 0
                calls.setdefault(cname, set()).add(argc)
        for c in n.children:
            walk(c)

    walk(root)
    return calls


def _collect_defined_funcs(root, src: bytes) -> set[str]:
    defs: set[str] = set()

    def walk(n):
        if n.type == "function_definition":
            name = _extract_func_name(n, src)
            if name:
                defs.add(name)
        for c in n.children:
            walk(c)

    walk(root)
    return defs


def _is_void_cast_noop_stmt(node, src: bytes) -> bool:
    """Return True if an expression_statement is strictly a `(void)ident;` warning-suppression cast."""
    if node.type != "expression_statement":
        return False
    txt = _node_text(node, src).strip()
    return bool(re.match(r"^\(\s*void\s*\)\s*[A-Za-z_]\w*\s*;$", txt))


def _count_statements_and_loops(root, src: bytes, *, ignore_canary: bool = False) -> tuple[int, int]:
    """Count executable statements and loops inside function bodies."""
    stmt_types = {
        "expression_statement",
        "return_statement",
        "if_statement",
        "for_statement",
        "while_statement",
        "do_statement",
        "switch_statement",
        "goto_statement",
        "break_statement",
        "continue_statement",
    }
    loop_types = {"for_statement", "while_statement", "do_statement"}
    stmts = 0
    loops = 0

    def walk(n, in_body: bool):
        nonlocal stmts, loops
        t = n.type
        if t == "function_definition":
            body = n.child_by_field_name("body")
            if body is not None:
                walk(body, True)
            return
        if in_body:
            if t in stmt_types:
                if _is_void_cast_noop_stmt(n, src):
                    return
                if ignore_canary:
                    txt = _node_text(n, src)
                    if (
                        "__stack_chk_fail" in txt
                        or "___stack_chk_guard" in txt
                        or "in_FS_OFFSET" in txt
                        or "in_TPIDR_EL0" in txt
                        or "tpidr_el0" in txt
                    ):
                        return
                    # Ignore GCC aarch64 -fstack-clash-protection probe loops emitted for alloca/VLA
                    if t in loop_types and ("-0x10000" in txt or "-0x1000" in txt) and ("0xffffffffffff0000" in txt or "0xfffffffffffff000" in txt):
                        return
                stmts += 1
            if t in loop_types:
                loops += 1
        for c in n.children:
            walk(c, in_body)

    walk(root, False)
    return stmts, loops

def _body_is_empty(root, src: bytes) -> bool:
    fn = _find_primary_function(root, src)
    if fn is None:
        return True
    body = fn.child_by_field_name("body")
    if body is None:
        return True
    meaningful = [c for c in body.children if c.type not in ("{", "}", "comment")]
    if len(meaningful) == 0:
        return True
    # Treat a single trivial `return;` in a void function (Ghidra's decompilation of `{}`) as empty
    if len(meaningful) == 1 and meaningful[0].type == "return_statement":
        if _node_text(meaningful[0], src).strip() == "return;":
            return True
    return False


def _check_dropped_callees(
    g_root,
    g_src: bytes,
    c_root,
    c_src: bytes,
    *,
    allowed_deps: str = "",
) -> list[FidelityViolation]:
    """Detect dropped external FUN_*/PTR_*/non-libc callees, arity mismatches, and dropped critical syscalls."""
    violations: list[FidelityViolation] = []
    g_calls = _collect_calls_with_arity(g_root, g_src)
    c_calls = _collect_calls_with_arity(c_root, c_src)
    g_defs = _collect_defined_funcs(g_root, g_src)
    c_defs = _collect_defined_funcs(c_root, c_src)

    # Also treat identifier references (e.g. function pointer passed to another call) as present
    c_stripped = _strip_comments_and_strings(c_src.decode("utf-8", "ignore"))
    c_idents = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", c_stripped))

    # Map primary function rename (if target function itself was renamed from FUN_xxx to clean_name)
    g_primary_name = ""
    fn_g = _find_primary_function(g_root, g_src)
    if fn_g is not None:
        g_primary_name = _extract_func_name(fn_g, g_src)

    # 1. Check FUN_* / PTR_* / non-libc external callees
    for callee, g_arities in sorted(g_calls.items()):
        # Skip self-recursion if target was renamed
        if callee == g_primary_name and callee not in c_calls and len(c_defs) >= 1:
            continue
        if _is_boilerplate_callee(callee):
            continue
        # Check critical sys callees separately
        if callee in _CRITICAL_SYS_CALLEES:
            continue

        is_ghidra_sym = bool(re.match(r"^(?:FUN|PTR)_[0-9a-fA-F]+$", callee))
        if callee not in c_calls:
            # For non-Ghidra named helpers (e.g. `decode_frame`), allow if candidate defined/inlined
            # or referenced it; ONLY flag dropped external callees that completely vanished!
            if is_ghidra_sym:
                if callee not in c_idents:
                    violations.append(
                        FidelityViolation(
                            code="dropped_callee",
                            severity="hard",
                            detail=f"External callee `{callee}` present in Ghidra is missing from candidate.",
                        )
                    )
            else:
                # Non-libc external callee (not in SAFE_LIBC_CALLEES / _BOILERPLATE_CALLEES)
                # Ignore standard POSIX helpers that may legitimately be lifted into C stdlib
                # (e.g. `getopt`, `close`, `read`, `write`, `open`? Wait: keep open/read/write/close
                # checked unless standard C equivalent used).
                _liftable_wrappers = {
                    "__isoc99_strtol", "__isoc99_strtoul", "__isoc23_strtol", "__isoc23_strtoul",
                    "__isoc23_sscanf", "__xstat", "__lxstat", "__fxstat",
                    "__fdelt_chk", "dcgettext", "dgettext", "gettext",
                    "strcasecmp", "strncasecmp", "strdup", "strndup", "asprintf",
                }
                if callee in _liftable_wrappers or callee.startswith("__"):
                    continue
                # Handle Ghidra GOT/PLT pointers named `PTR_<sym>_<hex>` lifted to `<sym>`
                m_ptr_sym = re.match(r"^PTR_([A-Za-z_]\w*)_[0-9a-fA-F]+$", callee)
                if m_ptr_sym:
                    inner_sym = m_ptr_sym.group(1)
                    if _is_boilerplate_callee(inner_sym) or inner_sym in c_calls or inner_sym in c_idents:
                        continue
                if callee not in c_idents and callee not in g_defs:
                    violations.append(
                        FidelityViolation(
                            code="dropped_callee",
                            severity="hard",
                            detail=f"Non-libc external callee `{callee}` present in Ghidra is missing from candidate.",
                        )
                    )
        else:
            # Present in both: check arity mismatch for FUN_* / PTR_* callees
            if is_ghidra_sym:
                c_arities = c_calls[callee]
                if not (g_arities & c_arities):
                    violations.append(
                        FidelityViolation(
                            code="callee_arity_mismatch",
                            severity="hard",
                            detail=(
                                f"Callee `{callee}` called with {sorted(c_arities)} arg(s) in candidate "
                                f"vs {sorted(g_arities)} arg(s) in Ghidra."
                            ),
                        )
                    )

    # 2. Check dropped critical system callees (`ioctl`, `v4l2_munmap`, `sigaction`, `free`, etc.)
    for sys_callee in sorted(_CRITICAL_SYS_CALLEES):
        if sys_callee not in g_calls:
            continue
        if sys_callee in c_calls:
            continue
        # Allow `v4l2_ioctl` <-> `ioctl`, `v4l2_munmap` <-> `munmap`? No: keep v4l2_munmap strict
        # unless exact match, because dropping v4l2_munmap / ioctl / sigaction / free is a real bug.
        # Allow `free` only if candidate didn't also drop a `malloc`/`calloc`/`realloc` (e.g. if Ghidra
        # only freed a temporary stack/string buffer? No, if Ghidra explicitly calls `free`, candidate
        # dropping `free` leaks memory — flag it!).
        violations.append(
            FidelityViolation(
                code="dropped_sys_callee",
                severity="hard",
                detail=f"Critical system/resource call `{sys_callee}()` in Ghidra is missing from candidate.",
            )
        )

    return violations


def _extract_func_params(fn_node, src: bytes) -> list[tuple[str, str, int]]:
    """Return [(param_name, norm_base_type, ptr_depth), ...] for a function_definition."""
    params: list[tuple[str, str, int]] = []
    decl = fn_node.child_by_field_name("declarator")
    if decl is None:
        return params
    # Find function_declarator
    fdecl = None
    stack = [decl]
    while stack:
        cur = stack.pop()
        if cur.type == "function_declarator":
            fdecl = cur
            break
        stack.extend(cur.children)
    if fdecl is None:
        return params
    plist = fdecl.child_by_field_name("parameters")
    if plist is None:
        return params
    for c in plist.children:
        if c.type != "parameter_declaration":
            continue
        base_t, _ = _extract_type_spec_str(c, src)
        pdecl = c.child_by_field_name("declarator")
        if pdecl is None:
            if base_t == "void":
                continue
            params.append(("", base_t, 0))
        else:
            pname, ptr_d, _, is_arr = _extract_declarator_name_and_ptr(pdecl, src)
            if is_arr:
                ptr_d += 1
            params.append((pname, base_t, ptr_d))
    return params


def _check_ptr_scale_narrow(g_root, g_src: bytes, c_root, c_src: bytes) -> list[FidelityViolation]:
    """Detect Ghidra multi-byte pointer param indexed at `+ 1`/`[1]` narrowed to 1-byte pointer in candidate."""
    violations: list[FidelityViolation] = []
    g_fn = _find_primary_function(g_root, g_src)
    c_fn = _find_primary_function(c_root, c_src)
    if g_fn is None or c_fn is None:
        return violations

    g_params = _extract_func_params(g_fn, g_src)
    c_params = _extract_func_params(c_fn, c_src)
    if not g_params or not c_params:
        return violations

    g_body_txt = _strip_comments_and_strings(_node_text(g_fn, g_src))
    c_body_txt = _strip_comments_and_strings(_node_text(c_fn, c_src))

    for idx in range(min(len(g_params), len(c_params))):
        g_name, g_base, g_ptr = g_params[idx]
        c_name, c_base, c_ptr = c_params[idx]
        if g_ptr != 1 or c_ptr != 1:
            continue
        # Skip Ghidra's synthetic `undefined8 *` / `undefined4 *` (emitted whenever O2 unrolls memset into 64-bit stores on a byte buffer!)
        if g_base.startswith("undefined") or g_base not in _MULTI_BYTE_SCALAR_BASES:
            continue
        if c_base not in _SINGLE_BYTE_SCALAR_BASES:
            continue
        if not g_name or not c_name:
            continue

        # Check if Ghidra dereferences `g_name + K` (small K >= 1) or `g_name[K]` (scaled by sizeof(*g_name) >= 2!)
        # Note: exclude `(char *)g_name + K` or `(byte *)g_name + K` or `(long)g_name + K` byte-offset arithmetic
        g_scaled_re = re.compile(
            rf"(?<!\)\s)\b{re.escape(g_name)}\s*(?:\[\s*[1-9]\d*\s*\]|\+\s*[1-9]\d*\b)"
        )
        # Also allow `*(byte *)(param_1 + 1)` where parens wrap `(param_1 + 1)`!
        g_paren_scaled_re = re.compile(
            rf"\(\s*{re.escape(g_name)}\s*\+\s*[1-9]\d*\s*\)"
        )
        if not (g_scaled_re.search(g_body_txt) or g_paren_scaled_re.search(g_body_txt)):
            continue

        # Check if candidate indexes `c_name[1]` (or `*(c_name + 1)`) directly as 1-byte pointer without scaling
        # (if candidate casts `((int *)c_name)[1]` or accesses `c_name[4]`, that preserves the 4-byte offset)
        c_unscaled_re = re.compile(
            rf"(?<!\)\s)\b{re.escape(c_name)}\s*(?:\[\s*1\s*\]|\+\s*1\b)"
        )
        if c_unscaled_re.search(c_body_txt):
            # Make sure candidate isn't multiplying by sizeof(int) or casting `c_name` to a wider pointer at that site
            violations.append(
                FidelityViolation(
                    code="ptr_scale_narrow",
                    severity="hard",
                    detail=(
                        f"Parameter #{idx + 1} narrowed from multi-byte `{g_base} *` (`{g_name}`) to "
                        f"1-byte `{c_base} *` (`{c_name}`) while indexing `[1]`/`+ 1` (byte offset 1 instead of element 1)."
                    ),
                )
            )
    return violations


def _check_stride_collapse(g_root, g_src: bytes, c_root, c_src: bytes) -> list[FidelityViolation]:
    """Detect Ghidra struct-stride array indexing (* 0x10 / << 4 / * 0x18 / * 0x20 + paired +8/+0x10)
    collapsed into `arr[i]` and `arr[i + 1]` on `void **` / `long *` with `i++`."""
    violations: list[FidelityViolation] = []
    g_txt = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))
    c_txt = _strip_comments_and_strings(c_src.decode("utf-8", "ignore"))

    # Check if Ghidra exhibits >=16-byte struct stride indexing AND paired secondary field offset (+8 or +0x10)
    has_g_stride = bool(
        re.search(r"(?:\*\s*(?:0x10|16|0x18|24|0x20|32)\b|<<\s*(?:4|5)\b)", g_txt)
    )
    has_g_paired_off = bool(
        re.search(r"\+\s*(?:8|0x8|0x10|16)\b", g_txt)
    )
    if not (has_g_stride and has_g_paired_off):
        return violations

    # Inspect candidate loops and subscript expressions:
    # Look for a pointer-to-pointer or 8-byte pointer (`void **`, `long *`, `ulong *`, `int64_t *`, `uint64_t *`, `size_t *`, `uintptr_t *`)
    # indexed as both `arr[idx]` and `arr[idx + 1]` (or `*(arr + idx)` and `*(arr + idx + 1)`) inside a loop where `idx` increments by 1!
    c_fn = _find_primary_function(c_root, c_src)
    if c_fn is None:
        return violations

    # Collect variables/params of type `void **` or `long *` / `uint64_t *` / `size_t *` (8-byte element stride)
    eight_byte_ptrs: set[str] = set()
    _eight_byte_bases = {
        "long", "unsigned long", "signed long", "long long", "unsigned long long",
        "int64_t", "uint64_t", "size_t", "ssize_t", "uintptr_t", "intptr_t", "ptrdiff_t",
    }

    for pname, pbase, pptr in _extract_func_params(c_fn, c_src):
        if not pname:
            continue
        if (pbase == "void" and pptr >= 2) or (pbase in _eight_byte_bases and pptr == 1) or (pptr >= 2):
            eight_byte_ptrs.add(pname)

    def _collect_local_8b_ptrs(n):
        if n.type == "declaration":
            base_t, is_agg = _extract_type_spec_str(n, c_src)
            if not is_agg:
                for ch in n.children:
                    if ch.type in ("init_declarator", "pointer_declarator", "array_declarator", "identifier"):
                        vname, ptr_d, _, is_arr = _extract_declarator_name_and_ptr(ch, c_src)
                        if is_arr:
                            ptr_d += 1
                        if vname and ((base_t == "void" and ptr_d >= 2) or (base_t in _eight_byte_bases and ptr_d == 1) or ptr_d >= 2):
                            eight_byte_ptrs.add(vname)
        for ch in n.children:
            _collect_local_8b_ptrs(ch)

    _collect_local_8b_ptrs(c_fn)

    # Check candidate loops (for / while) where loop var `v` increments by 1 (`v++`, `++v`, `v += 1`, `v = v + 1`)
    # and body indexes `arr[v]` AND `arr[v + 1]` on an 8-byte pointer (or unknown global/external pointer that isn't a struct).
    def _walk_loops(n):
        if n.type in ("for_statement", "while_statement", "do_statement"):
            loop_txt = _strip_comments_and_strings(_node_text(n, c_src))
            # Find variables incremented by 1
            inc_vars: set[str] = set()
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\+\+|\+\+\s*([A-Za-z_]\w*)|\b([A-Za-z_]\w*)\s*\+=\s*1\b|\b([A-Za-z_]\w*)\s*=\s*\4\s*\+\s*1\b", loop_txt):
                v = next((g for g in m.groups() if g), None)
                if v:
                    inc_vars.add(v)
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*\1\s*\+\s*1\b", loop_txt):
                inc_vars.add(m.group(1))
            for iv in inc_vars:
                # Find any `arr[iv]` and `arr[iv + 1]` pair (not `arr[iv * 2]` / `arr[2 * iv + 1]`)
                arr_zero = set(re.findall(rf"\b([A-Za-z_]\w*)\s*\[\s*{re.escape(iv)}\s*\]", loop_txt))
                arr_plus1 = set(re.findall(rf"\b([A-Za-z_]\w*)\s*\[\s*{re.escape(iv)}\s*\+\s*1\s*\]", loop_txt))
                both = arr_zero & arr_plus1
                for arr in sorted(both):
                    # Check if `arr` is either a known 8-byte pointer OR an external/global pointer
                    # (not a local struct array; structs would have `.field` access instead of raw `arr[i]` and `arr[i+1]` as two distinct args)
                    if arr in eight_byte_ptrs or not re.search(rf"\b{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\]\s*\.", loop_txt):
                        # Verify `arr[i]` and `arr[i + 1]` are actually used as paired args/values (e.g., passed to a function or assigned separately),
                        # NOT a sorting/adjacent-element comparison like `arr[i] > arr[i + 1]` or `arr[i] + arr[i + 1]`!
                        is_adj_compare_or_math = bool(
                            re.search(
                                rf"\b{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\]\s*(?:==|!=|<|<=|>|>=|\+|-|\*|/|&|\||\^|=)"
                                rf"\s*{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\+\s*1\s*\]",
                                loop_txt,
                            )
                            or re.search(
                                rf"\b{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\+\s*1\s*\]\s*(?:==|!=|<|<=|>|>=|\+|-|\*|/|&|\||\^|=)"
                                rf"\s*{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\]",
                                loop_txt,
                            )
                        )
                        if is_adj_compare_or_math:
                            continue
                        # Strongly confirm stride collapse when `arr` is an 8-byte ptr OR passed as two arguments `fn(arr[i], arr[i + 1])`
                        paired_call_arg = bool(
                            re.search(
                                rf"\b{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\]\s*,\s*(?:\([^)]+\)\s*)?{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\+\s*1\s*\]",
                                loop_txt,
                            )
                            or re.search(
                                rf"\b{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\+\s*1\s*\]\s*,\s*(?:\([^)]+\)\s*)?{re.escape(arr)}\s*\[\s*{re.escape(iv)}\s*\]",
                                loop_txt,
                            )
                        )
                        if arr in eight_byte_ptrs or paired_call_arg:
                            violations.append(
                                FidelityViolation(
                                    code="stride_collapse",
                                    severity="hard",
                                    detail=(
                                        f"Struct-stride indexing in Ghidra (*16/+8) collapsed to `{arr}[{iv}]` and "
                                        f"`{arr}[{iv} + 1]` with `{iv}++` (stride 8 instead of 16+)."
                                    ),
                                )
                            )
                            return
        for ch in n.children:
            _walk_loops(ch)

    _walk_loops(c_fn)
    return violations


def _check_vla_to_fixed_buf(g_root, g_src: bytes, c_root, c_src: bytes) -> list[FidelityViolation]:
    """Detect Ghidra dynamic stack allocation (`alloca` / `-(... & ~0xf)`) replaced by fixed stack buffer + unbounded copy."""
    violations: list[FidelityViolation] = []
    g_txt = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))
    c_txt = _strip_comments_and_strings(c_src.decode("utf-8", "ignore"))

    has_dyn_stack = bool(
        re.search(r"-\s*\([^)]*&\s*(?:0xfffffff+f0|0xffffffffffff0000|0xfffffffffffff000|~0xf|~15|0xfffffffffffffff0)\b", g_txt, re.I)
        or re.search(r"\balloca\s*\(", g_txt)
        or re.search(r"\b__builtin_alloca\s*\(", g_txt)
        or re.search(r"&\s*0xfffffffffffffff0\b", g_txt, re.I)
        or re.search(r"&\s*0xfff0\b.*-[A-Za-z_]\w*", g_txt, re.I | re.S)
    )
    has_copy_or_len = bool(re.search(r"\b(?:strlen|memcpy|strcpy|memmove|strncpy)\s*\(", g_txt))
    if not (has_dyn_stack and has_copy_or_len):
        return violations

    # If candidate preserves dynamic allocation (`alloca`, `malloc`, `calloc`, or a C99 VLA `char buf[non_const]`), it is safe
    if re.search(r"\b(?:alloca|__builtin_alloca|malloc|calloc|realloc)\s*\(", c_txt):
        return violations

    # Check candidate declarations for char array buffers: VLA vs fixed-size >= 256
    c_fn = _find_primary_function(c_root, c_src)
    if c_fn is None:
        return violations

    fixed_char_bufs: list[tuple[str, int]] = []
    has_vla = False

    def _walk_decls(n):
        nonlocal has_vla
        if n.type == "declaration":
            base_t, is_agg = _extract_type_spec_str(n, c_src)
            if not is_agg and base_t in ("char", "unsigned char", "signed char", "uint8_t", "int8_t"):
                for ch in n.children:
                    if ch.type in ("array_declarator", "init_declarator"):
                        decl = ch.child_by_field_name("declarator") if ch.type == "init_declarator" else ch
                        if decl is not None and decl.type == "array_declarator":
                            sz_node = decl.child_by_field_name("size")
                            vname, _, arr_sz, _ = _extract_declarator_name_and_ptr(decl, c_src)
                            if sz_node is not None and arr_sz is None:
                                # Non-literal size expression => C99 VLA (unless sizeof/macro? Check if contains identifier not all-caps)
                                sz_txt = _node_text(sz_node, c_src).strip()
                                if re.search(r"\b[a-z_][a-z0-9_]*\b", sz_txt):
                                    has_vla = True
                            elif arr_sz is not None and arr_sz >= 256 and vname:
                                fixed_char_bufs.append((vname, arr_sz))
        for ch in n.children:
            _walk_decls(ch)

    _walk_decls(c_fn)
    if has_vla or not fixed_char_bufs:
        return violations

    # Track simple pointer aliases of fixed char buffers (e.g. `char *path = buf + 16;`)
    for bname, bsize in fixed_char_bufs:
        aliases = {bname}
        for m_al in re.finditer(
            rf"\b([A-Za-z_]\w*)\s*=\s*(?:\([^)]*\)\s*)?{re.escape(bname)}\b",
            c_txt,
        ):
            aliases.add(m_al.group(1))
        alias_pat = "|".join(re.escape(a) for a in sorted(aliases))
        has_unbounded_copy = bool(
            re.search(rf"\b(?:memcpy|strcpy|memmove)\s*\(\s*(?:{alias_pat})\b", c_txt)
        )
        if not has_unbounded_copy:
            continue
        # Check if candidate checks against `sizeof(bname)` or `bsize`
        has_bounds_check = bool(
            re.search(rf"sizeof\s*\(\s*{re.escape(bname)}\s*\)", c_txt)
            or re.search(rf"(?:<|<=|>|>=)\s*(?:{bsize}|0x{bsize:x})\b", c_txt, re.I)
            or re.search(rf"\b(?:snprintf|strncpy)\s*\(\s*(?:{alias_pat})\b", c_txt)
        )
        if not has_bounds_check:
            violations.append(
                FidelityViolation(
                    code="vla_to_fixed_buf",
                    severity="hard",
                    detail=(
                        f"Ghidra dynamic stack allocation replaced by fixed-size buffer `char {bname}[{bsize}]` "
                        f"with unbounded copy and no alloca/VLA/malloc/bounds check."
                    ),
                )
            )
            break

    return violations


def _detect_ghidra_stack_aliasing(g_src: bytes) -> bool:
    """Return True if Ghidra exhibits a stack buffer (`auStack_X`/`acStack_X`/`abStack_X` or `&local_X`)
    initialized/populated with size S while reading `local_Y` slots whose stack address lies inside `[base - S, base)`."""
    g_txt = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))

    # Find bases: `auStack_60`, `acStack_60`, `abStack_60`, or `&local_60` passed to memset/callee with a hex/dec size
    aliased_ranges: list[tuple[int, int]] = []  # (low_offset, high_offset) in positive stack-offset coordinates
    # Note: Ghidra offsets `auStack_60` at -0x60. Writing S bytes starting at -0x60 spans [-0x60, -0x60 + S),
    # i.e. positive hex offset values in `(base - S, base]`, e.g., base=0x60, S=0x58 -> covers 0x5c, 0x58, ..., 0x09 (and 0x08 if inclusive boundary).
    for m in re.finditer(
        r"\b(?:memset|bzero|ioctl|v4l2_ioctl|memcpy|__memcpy_chk|read|recv|FUN_[0-9a-fA-F]+)\s*\([^;{}]*?"
        r"(?:&?\b(?:a[ucb]Stack|uStack|local)_([0-9a-fA-F]+)\b)[^;{}]*?,\s*(0x[0-9a-fA-F]+|\d+)\s*\)",
        g_txt,
    ):
        base = int(m.group(1), 16)
        size = int(m.group(2), 0)
        if 8 <= size <= base:
            aliased_ranges.append((base - size, base))

    # Also catch `auStack_60` declared as array `byte auStack_60[N]` or `undefined auStack_60[N]`
    for m in re.finditer(r"\b(?:a[ucb]Stack|uStack|local)_([0-9a-fA-F]+)\s*\[\s*(0x[0-9a-fA-F]+|\d+)\s*\]", g_txt):
        base = int(m.group(1), 16)
        size = int(m.group(2), 0)
        if 8 <= size <= base:
            aliased_ranges.append((base - size, base))

    # Also catch `&local_b8` passed to `FUN_*` when multiple `uStack_<hex>` exist in the same function
    for m in re.finditer(r"&\s*\b(?:a[ucb]Stack|local)_([0-9a-fA-F]+)\b", g_txt):
        base = int(m.group(1), 16)
        if base >= 0x20 and re.search(r"\buStack_[0-9a-fA-F]+\b", g_txt):
            aliased_ranges.append((max(0, base - 0x100), base))

    if not aliased_ranges:
        return False

    # Check if any other `local_<hex2>` or `uStack_<hex2>` falls strictly inside `(low, high)`
    for m in re.finditer(r"\b(?:local|uStack)_([0-9a-fA-F]+)\b", g_txt):
        off = int(m.group(1), 16)
        for lo, hi in aliased_ranges:
            if lo < off < hi:
                return True
    return False


def _check_uninit_and_oob(
    g_root,
    g_src: bytes,
    c_root,
    c_src: bytes,
) -> list[FidelityViolation]:
    """Check candidate AST for:
    - `oob_const_index`: constant subscript `buf[idx]` where `idx >= declared_array_size` or `idx < 0`.
    - `uninit_local_read` (and `stack_alias_split` when Ghidra had stack aliasing):
      local scalar/pointer variable declared without initializer, never written via assignment/update
      or address-of (`&var`), yet read in an expression."""
    violations: list[FidelityViolation] = []
    c_fn = _find_primary_function(c_root, c_src)
    if c_fn is None:
        return violations

    body = c_fn.child_by_field_name("body")
    if body is None:
        return violations

    ghidra_has_stack_alias = _detect_ghidra_stack_aliasing(g_src)

    # 1. Collect local variable declarations inside `c_fn`
    # Map var_name -> dict(initialized: bool, is_scalar_or_ptr: bool, array_size: Optional[int], decl_byte: int)
    # Handle shadowing simply by tracking per-function locals; ignore struct/union/array locals for uninit check!
    local_arrays: dict[str, int] = {}
    uninit_candidates: dict[str, int] = {}  # name -> decl end_byte

    # First collect typedef names in candidate that might be struct/array typedefs
    known_scalar_types = (
        _MULTI_BYTE_SCALAR_BASES
        | _SINGLE_BYTE_SCALAR_BASES
        | {"bool", "_Bool", "void"}
    )

    def _collect_decls(n):
        if n.type == "declaration":
            base_t, is_agg = _extract_type_spec_str(n, c_src)
            # Check if static storage class (zero-initialized in C!)
            is_static = any(
                ch.type == "storage_class_specifier" and _node_text(ch, c_src).strip() == "static"
                for ch in n.children
            )
            for ch in n.children:
                if ch.type == "init_declarator":
                    decl = ch.child_by_field_name("declarator")
                    vname, ptr_d, arr_sz, is_arr = _extract_declarator_name_and_ptr(decl, c_src)
                    if is_arr and arr_sz is not None and arr_sz > 0 and vname:
                        local_arrays[vname] = arr_sz
                elif ch.type in ("identifier", "pointer_declarator", "array_declarator"):
                    vname, ptr_d, arr_sz, is_arr = _extract_declarator_name_and_ptr(ch, c_src)
                    if not vname:
                        continue
                    if is_arr:
                        if arr_sz is not None and arr_sz > 0:
                            local_arrays[vname] = arr_sz
                    elif not is_static:
                        # Scalar or pointer declared without initializer!
                        # Skip aggregate structs/unions (unless pointer to struct: `ptr_d >= 1` IS a pointer!)
                        if ptr_d >= 1 or (not is_agg and base_t in known_scalar_types):
                            # Exclude function prototype declarations inside blocks
                            if ch.type != "function_declarator":
                                uninit_candidates[vname] = n.end_byte
        for ch in n.children:
            _collect_decls(ch)

    _collect_decls(body)

    # 2. Check constant out-of-bounds array subscripts `buf[K]` where `K >= local_arrays[buf]` or `K < 0`
    oob_reported: set[tuple[str, int]] = set()

    def _check_subscripts(n):
        if n.type == "subscript_expression":
            arg = _unwrap_parens(n.child_by_field_name("argument"))
            idx_node = _unwrap_parens(n.child_by_field_name("index"))
            if arg is not None and arg.type == "identifier" and idx_node is not None:
                aname = _node_text(arg, c_src)
                if aname in local_arrays:
                    arr_sz = local_arrays[aname]
                    ival = _parse_int_literal(_node_text(idx_node, c_src))
                    if ival is not None and (ival < 0 or ival >= arr_sz):
                        # Ignore `&buf[arr_sz]` (valid one-past-the-end pointer in C!)
                        is_one_past_addr = (
                            ival == arr_sz
                            and n.parent is not None
                            and n.parent.type == "pointer_expression"
                            and _node_text(n.parent, c_src).lstrip().startswith("&")
                        )
                        if not is_one_past_addr and (aname, ival) not in oob_reported:
                            oob_reported.add((aname, ival))
                            violations.append(
                                FidelityViolation(
                                    code="oob_const_index",
                                    severity="hard",
                                    detail=f"Out-of-bounds constant array index `{aname}[{ival}]` on buffer of size {arr_sz}.",
                                )
                            )
        for ch in n.children:
            _check_subscripts(ch)

    _check_subscripts(body)

    # 3. For each uninit scalar/pointer candidate, check if it is EVER written, has `&v` taken,
    #    or is read in an expression!
    if uninit_candidates:
        written_or_addr: set[str] = set()
        read_vars: set[str] = set()

        def _is_lvalue_write_target(ident_node) -> bool:
            p = ident_node.parent
            if p is None:
                return False
            if p.type == "assignment_expression":
                lhs = p.child_by_field_name("left")
                op = p.child_by_field_name("operator")
                op_txt = _node_text(op, c_src).strip() if op is not None else "="
                if lhs is not None and lhs.id == ident_node.id and op_txt == "=":
                    return True
            if p.type == "update_expression":
                # `v++` or `++v` both reads and writes; count as write to avoid false positives on weird idioms
                return True
            if p.type == "pointer_expression":
                op = p.child_by_field_name("operator")
                if op is not None and _node_text(op, c_src).strip() == "&":
                    return True
                # Fallback if tree-sitter doesn't expose operator field
                if _node_text(p, c_src).lstrip().startswith("&"):
                    return True
            return False

        def _is_non_value_context(ident_node) -> bool:
            p = ident_node.parent
            if p is None:
                return True
            if p.type in (
                "declaration",
                "init_declarator",
                "pointer_declarator",
                "array_declarator",
                "parameter_declaration",
                "field_identifier",
                "labeled_statement",
                "goto_statement",
                "sizeof_expression",
                "type_descriptor",
            ):
                return True
            if p.type == "field_expression":
                fld = p.child_by_field_name("field")
                if fld is not None and fld.id == ident_node.id:
                    return True
            # Inside `(void)var;` suppression cast
            if p.type == "cast_expression" and _node_text(p, c_src).replace(" ", "").startswith("(void)"):
                return True
            # Inside `sizeof(var)`
            cur = p
            while cur is not None:
                if cur.type == "sizeof_expression":
                    return True
                cur = cur.parent
            return False

        def _walk_uses(n):
            if n.type == "identifier":
                vname = _node_text(n, c_src)
                if vname in uninit_candidates and n.start_byte >= uninit_candidates[vname]:
                    if _is_non_value_context(n):
                        pass
                    elif _is_lvalue_write_target(n):
                        written_or_addr.add(vname)
                    else:
                        read_vars.add(vname)
            for ch in n.children:
                _walk_uses(ch)

        _walk_uses(body)

        truly_uninit = sorted(v for v in read_vars if v not in written_or_addr)
        if truly_uninit:
            if ghidra_has_stack_alias:
                violations.append(
                    FidelityViolation(
                        code="stack_alias_split",
                        severity="hard",
                        detail=(
                            f"Ghidra stack-aliased buffer split into uninitialized local read(s): "
                            f"{', '.join(truly_uninit[:6])}."
                        ),
                    )
                )
            else:
                violations.append(
                    FidelityViolation(
                        code="uninit_local_read",
                        severity="hard",
                        detail=f"Uninitialized local scalar/pointer variable(s) read without ever being written: {', '.join(truly_uninit[:6])}.",
                    )
                )

    return violations


def _check_dropped_magic_consts(
    g_root,
    g_src: bytes,
    c_root,
    c_src: bytes,
    *,
    strict_constants: bool = True,
) -> list[FidelityViolation]:
    """Flag distinctive 32-bit ioctl/magic hex constants (>= 0x10000) in Ghidra that vanish without symbolic replacement."""
    if not strict_constants:
        return []
    violations: list[FidelityViolation] = []
    g_txt = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))
    c_txt = _strip_comments_and_strings(c_src.decode("utf-8", "ignore"))

    # Ignore constants on stack-canary lines
    g_lines = [
        ln for ln in g_txt.splitlines()
        if "__stack_chk_fail" not in ln and "in_FS_OFFSET" not in ln and "tpidr_el0" not in ln
    ]
    g_clean = "\n".join(g_lines)

    # Collect hex constants >= 0x10000 in Ghidra (excluding 64-bit pointer addresses / sign-extension masks)
    g_hex_consts: set[int] = set()
    ioctl_consts: set[int] = set()

    # Detect ioctl request constants directly passed as 2nd arg of ioctl / v4l2_ioctl
    for m in re.finditer(r"\b(?:v4l2_)?ioctl\s*\([^,]+,\s*(?:\([^)]+\)\s*)?(0x[0-9a-fA-F]+)\b", g_clean):
        val = int(m.group(1), 16)
        if 0x10000 <= val <= 0xFFFFFFFF and val not in _COMMON_NON_MAGIC_CONSTS:
            ioctl_consts.add(val)

    for m in re.finditer(r"\b0x([0-9a-fA-F]{5,8})\b", g_clean):
        val = int(m.group(1), 16)
        if val < 0x10000 or val > 0xFFFFFFFF:
            continue
        if val in _COMMON_NON_MAGIC_CONSTS:
            continue
        # Skip powers of two and (2^k - 1) and (~(2^k - 1) & 0xffffffff)
        if (val & (val - 1)) == 0:
            continue
        if ((val + 1) & val) == 0:
            continue
        inv32 = (~val) & 0xFFFFFFFF
        if (inv32 & (inv32 + 1)) == 0:
            continue
        # Skip small negative signed 32-bit values represented as 0xffffXXXX (e.g. 0xfffffffe = -2, 0xfffffff0 = -16, 0xffffffc0 = -64)
        if val >= 0xFFFF0000:
            continue
        # Skip pure decimal-round values like 1000000 (0xf4240) / 100000 (0x186a0) which clean C writes in decimal!
        # Wait: we also check decimal presence in candidate below, so only skip GCC bitmasks or trivial constants
        g_hex_consts.add(val)

    if not g_hex_consts and not ioctl_consts:
        return violations

    # Collect all integer literals (hex & decimal, including negative signed-32 equivalents) in candidate
    c_ints: set[int] = set()
    for m in re.finditer(r"(?<![A-Za-z0-9_])-?(?:0x[0-9a-fA-F]+|\d+)(?:[uUlL]*)\b", c_txt):
        v = _parse_int_literal(m.group(0))
        if v is not None:
            c_ints.add(v & 0xFFFFFFFF)
            c_ints.add(v)

    # Check whether candidate uses symbolic macro names (`VIDIOC_*`, `SIOC*`, `CAN_*`, `I2C_*`, `TIOC*`, `FION*`, etc.)
    c_macros = set(re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", c_txt))
    has_ioctl_symbolic = any(
        any(mac.startswith(pref) for pref in ("VIDIOC_", "SIOC", "CAN_", "I2C_", "TIOC", "FION", "_IO"))
        for mac in c_macros
    )
    has_any_symbolic = any(
        any(mac.startswith(pref) for pref in _SYMBOLIC_MAGIC_PREFIXES)
        for mac in c_macros
    )

    # 1. Check ioctl constants first (HARD if dropped without symbolic VIDIOC_*/SIOC*/etc. macro!)
    reported_vals: set[int] = set()
    for val in sorted(ioctl_consts):
        if val not in c_ints and not has_ioctl_symbolic:
            reported_vals.add(val)
            violations.append(
                FidelityViolation(
                    code="dropped_magic_const",
                    severity="hard",
                    detail=f"ioctl request constant `0x{val:x}` in Ghidra disappeared without symbolic replacement.",
                )
            )

    # 2. Check other distinctive 32-bit magic constants (SOFT unless ioctl; skip if candidate uses symbolic macros
    #    OR if it was likely a GCC char-class bitmask shifted by a character `(0x... >> (c - ...))`).
    for val in sorted(g_hex_consts - reported_vals):
        if val in c_ints:
            continue
        # Skip GCC bitmask table constants used with shift `0xVAL >>` or `0xVALUL >>`
        if re.search(rf"0x0*{val:x}[uUlL]*\s*>>", g_clean, re.I):
            continue
        # Skip constants that look like IEEE754 float/double bit patterns (e.g. 0x3f800000, 0x40490fdb)
        if re.search(rf"\b(?:float|double)\b.*0x0*{val:x}\b", g_clean, re.I):
            continue
        if has_any_symbolic:
            continue
        violations.append(
            FidelityViolation(
                code="dropped_magic_const",
                severity="soft",
                detail=f"Distinctive 32-bit hex constant `0x{val:x}` from Ghidra disappeared without symbolic name.",
            )
        )

    return violations


def _check_realloc_bugs(g_root, g_src: bytes, c_root, c_src: bytes) -> list[FidelityViolation]:
    """Flag `if (!p) { free(p); }` after `p = realloc(p, ...)` or shrinking realloc growth `(count + 1)` vs `(count + K)`."""
    violations: list[FidelityViolation] = []
    c_txt = _strip_comments_and_strings(c_src.decode("utf-8", "ignore"))
    g_txt = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))

    # 1. `p = realloc(p, ...); if (!p) { ... free(p); ... }` (or `p == NULL`) -> freeing NULL / leaking old ptr!
    for m in re.finditer(r"\b([A-Za-z_]\w*)\s*=\s*(?:\([^)]+\)\s*)?realloc\s*\(\s*\1\s*,", c_txt):
        var = m.group(1)
        tail = c_txt[m.end():m.end() + 260]
        if re.search(
            rf"if\s*\(\s*(?:!\s*{re.escape(var)}|{re.escape(var)}\s*==\s*(?:NULL|0)|(?:NULL|0)\s*==\s*{re.escape(var)})\s*\)"
            rf"\s*\{{?[^;{{}}]*?\bfree\s*\(\s*{re.escape(var)}\s*\)",
            tail,
        ):
            violations.append(
                FidelityViolation(
                    code="realloc_self_free",
                    severity="hard",
                    detail=f"Buggy `if (!{var}) {{ free({var}); }}` after `{var} = realloc({var}, ...)` (leaks original pointer on failure).",
                )
            )
            break

    # 2. Shrinking realloc growth: Ghidra grows by `(x + K)` with K >= 4 (or `(x + 1) * K`? Check `realloc(..., (... + K) * ...)`),
    #    while candidate uses `(count + 1)` when `count` can be 0 (or smaller than Ghidra's K >= 4)!
    if "realloc" in g_txt and "realloc" in c_txt:
        g_growth = [
            int(m.group(1), 0)
            for m in re.finditer(r"realloc\s*\([^,]+,[^;{}]*?\+\s*(0x[0-9a-fA-F]+|\d+)\b", g_txt)
        ]
        g_max_k = max((k for k in g_growth if 4 <= k <= 1024), default=0)
        if g_max_k >= 4:
            # Check if candidate has `realloc(..., (... + 1) * ...)` and NO `+ K` (K >= 4) and NO `* 2` / `<< 1` capacity doubling
            c_has_plus1 = bool(re.search(r"realloc\s*\([^,]+,[^;{}]*?\+\s*1\b", c_txt))
            c_has_large_k = any(
                int(m.group(1), 0) >= 4
                for m in re.finditer(r"realloc\s*\([^,]+,[^;{}]*?\+\s*(0x[0-9a-fA-F]+|\d+)\b", c_txt)
            )
            c_has_doubling = bool(re.search(r"realloc\s*\([^,]+,[^;{}]*?(?:\*\s*2\b|<<\s*1\b)", c_txt))
            if c_has_plus1 and not c_has_large_k and not c_has_doubling:
                violations.append(
                    FidelityViolation(
                        code="realloc_self_free",
                        severity="hard",
                        detail=(
                            f"Realloc growth shrank from `+{g_max_k}` in Ghidra to `+1` in candidate "
                            f"(potential under-allocation/excessive reallocation)."
                        ),
                    )
                )

    return violations


# Standard POSIX / Linux / firmware APIs that are valid external callees when lifted cleanly from binary
_KNOWN_POSIX_AND_SYS_CALLEES = {
    "open", "openat", "close", "read", "write", "pread", "pwrite", "lseek",
    "ioctl", "fcntl", "poll", "ppoll", "select", "pselect", "epoll_create", "epoll_create1",
    "epoll_ctl", "epoll_wait", "socket", "bind", "listen", "accept", "accept4", "connect",
    "send", "sendto", "sendmsg", "recv", "recvfrom", "recvmsg", "setsockopt", "getsockopt",
    "shutdown", "getsockname", "getpeername", "pipe", "pipe2", "dup", "dup2",
    "mmap", "munmap", "mprotect", "msync", "stat", "fstat", "lstat", "access", "unlink",
    "sigaction", "sigemptyset", "sigfillset", "sigaddset", "sigdelset", "sigprocmask", "signal",
    "signalfd", "timerfd_create", "timerfd_settime", "eventfd", "kill", "raise",
    "clock_gettime", "gettimeofday", "nanosleep", "usleep", "sleep", "time", "localtime", "gmtime",
    "getopt", "getopt_long", "optarg", "optind",
    "fopen", "fclose", "fread", "fwrite", "fgets", "fputs", "fseek", "ftell", "rewind",
    "feof", "ferror", "fileno", "fdopen", "fflush", "fprintf", "fscanf", "printf", "scanf",
    "vprintf", "vfprintf", "puts", "putchar", "fputc", "getc", "fgetc", "getchar", "ungetc",
    "perror", "strerror", "warn", "warnx", "err", "errx", "syslog", "openlog", "closelog",
    "opendir", "readdir", "closedir", "chdir", "getcwd", "getenv", "setenv", "unsetenv",
    "getpid", "getppid", "getuid", "geteuid", "fork", "execv", "execve", "execvp", "waitpid", "_exit",
    "htons", "htonl", "ntohs", "ntohl", "inet_aton", "inet_ntoa", "inet_pton", "inet_ntop",
    "if_nametoindex", "if_indextoname", "getaddrinfo", "freeaddrinfo", "gai_strerror",
    "pthread_mutex_lock", "pthread_mutex_unlock", "pthread_mutex_init", "pthread_mutex_destroy",
    "v4l2_open", "v4l2_close", "v4l2_ioctl", "v4l2_mmap", "v4l2_munmap", "v4l2_read",
    "alloca", "__builtin_alloca", "assert",
}

_IEEE754_NEON_HEX64_RE = re.compile(
    r"(?:NEON_f\w+\s*\([^;{}]*?|(?:\(\s*double\s*\)|double\s+\w+\s*=)[^;{}]*?)"
    r"\b(0x(?:[34][0-9a-fA-F]{3}|[bcBC][0-9a-fA-F]{3})[0-9a-fA-F]{12})[uUlL]*\b"
)
_C_FLOAT_LIT_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?[pP][+-]?\d+[fFlL]?"
    r"|(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?[fFlL]?"
    r"|\d+[eE][+-]?\d+[fFlL]?"
    r")(?![A-Za-z0-9_])"
)


def _check_invented_undefined_callees(
    g_root,
    g_src: bytes,
    c_root,
    c_src: bytes,
    *,
    allowed_deps: str = "",
) -> list[FidelityViolation]:
    """Hard-fail undefined helper function calls invented by the model (e.g. `check_range(...)`)."""
    violations: list[FidelityViolation] = []
    g_calls = _collect_calls_with_arity(g_root, g_src)
    c_calls = _collect_calls_with_arity(c_root, c_src)
    c_defs = _collect_defined_funcs(c_root, c_src)

    g_stripped = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))
    g_idents = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", g_stripped))
    dep_idents = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", allowed_deps or ""))
    # Collect function-pointer variables/params/struct fields declared in candidate (callable via `cb(...)`)
    c_fn_node = _find_primary_function(c_root, c_src)
    c_param_names = {p[0] for p in _extract_func_params(c_fn_node, c_src) if p[0]} if c_fn_node is not None else set()
    c_stripped = _strip_comments_and_strings(c_src.decode("utf-8", "ignore"))
    # Any `extern ... foo(` or `type (*foo)(` declared in candidate
    c_extern_decls = set(re.findall(r"\bextern\b[^;{}]*?\b([A-Za-z_]\w*)\s*\(", c_stripped))
    c_fnptr_decls = set(re.findall(r"\(\s*\*\s*([A-Za-z_]\w*)\s*\)\s*\(", c_stripped))

    invented: list[str] = []
    for callee in sorted(c_calls.keys()):
        if callee in c_defs:
            continue
        if callee in g_calls or callee in g_idents or callee in dep_idents:
            continue
        if callee in SAFE_LIBC_CALLEES or callee in _BOILERPLATE_CALLEES or callee in _KNOWN_POSIX_AND_SYS_CALLEES:
            continue
        if callee in _GHIDRA_CAST_AND_INTRINSIC_CALLEES or callee in _C_KEYWORDS_AND_BUILTINS:
            continue
        if callee in c_param_names or callee in c_fnptr_decls:
            continue
        if callee.startswith("__builtin_") or _SIMD_INTRINSIC_RE.match(callee):
            continue
        # Macro-like ALL_CAPS (e.g. `_IOWR`, `CMSG_FIRSTHDR`, `NLMSG_OK`, `FD_SET`, `MIN`/`MAX`)
        if callee.isupper() or (callee.startswith("_") and callee.lstrip("_").isupper()):
            continue
        # Even if candidate wrote `extern int check_range(...);`, inventing a brand-new external symbol not in Ghidra/deps is hallucination!
        invented.append(callee)

    if invented:
        violations.append(
            FidelityViolation(
                code="invented_callee",
                severity="hard",
                detail=f"Candidate invented undefined external helper call(s) absent from Ghidra/headers: {', '.join(invented[:4])}.",
            )
        )
    return violations


def _check_ieee754_bit_literals(g_root, g_src: bytes, c_root, c_src: bytes) -> list[FidelityViolation]:
    """Detect guessed decimal approximations for raw IEEE-754 64-bit hex bit-patterns (e.g. `NEON_fmadd(..., 0x412e848000000000, ...)`)."""
    violations: list[FidelityViolation] = []
    g_txt = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))
    if not re.search(r"\b(?:NEON_f\w+|double)\b", g_txt):
        return violations

    g_expected: list[tuple[str, float, int]] = []
    seen_hex: set[str] = set()
    for line in g_txt.splitlines():
        if not re.search(r"\b(?:NEON_f\w+|double)\b", line):
            continue
        for m in _IEEE754_NEON_HEX64_RE.finditer(line):
            hx = m.group(1).lower()
            if hx in seen_hex:
                continue
            try:
                bits = int(hx, 16)
                val = struct.unpack("<d", struct.pack("<Q", bits))[0]
            except Exception:
                continue
            if not math.isfinite(val) or val == 0.0:
                continue
            exp = (bits >> 52) & 0x7FF
            if exp == 0 or exp == 0x7FF:
                continue
            seen_hex.add(hx)
            g_expected.append((hx, val, bits))

    if not g_expected:
        return violations

    c_txt = _strip_comments_and_strings(c_src.decode("utf-8", "ignore"))
    c_txt_low = c_txt.lower()
    # Parse all floating-point and integer numeric literals in candidate
    c_floats: list[float] = []
    for m in _C_FLOAT_LIT_RE.finditer(c_txt):
        tok = m.group(1).rstrip("fFlL")
        try:
            v = float.fromhex(tok) if tok.lower().startswith("0x") else float(tok)
            if math.isfinite(v):
                c_floats.append(v)
                c_floats.append(-v)  # unary minus may precede the token
        except Exception:
            pass
    # Also include integer literals (e.g. `1000000` or `1000000ULL` used in `(double)x * 1000000`)
    for m in re.finditer(r"(?<![A-Za-z0-9_.])(0[xX][0-9a-fA-F]+|\d+)[uUlL]*(?![A-Za-z0-9_.])", c_txt):
        try:
            iv = int(m.group(1), 0)
            if iv <= (1 << 53):
                c_floats.append(float(iv))
                c_floats.append(float(-iv))
        except Exception:
            pass

    for hx, exp_val, bits in g_expected:
        # Exact hex bit-pattern preserved (e.g. `uint64_t bits = 0x412e848000000000ULL;`) -> OK!
        if hx in c_txt_low or hex(bits) in c_txt_low:
            continue
        # Exact value or reciprocal (e.g. `/ 1000000.0` vs `* 1e-6`) within tight IEEE relative tolerance -> OK!
        matched = any(
            math.isclose(cv, exp_val, rel_tol=1e-6, abs_tol=1e-12)
            or (cv != 0.0 and math.isclose(1.0 / cv, exp_val, rel_tol=1e-6, abs_tol=1e-12))
            for cv in c_floats
        )
        if not matched:
            violations.append(
                FidelityViolation(
                    code="ieee754_const_mismatch",
                    severity="hard",
                    detail=(
                        f"Ghidra IEEE-754 double bit-literal `{hx}` (= {exp_val:.12g}) is missing or "
                        f"mistranslated in candidate (never guess approximate decimal floats)."
                    ),
                )
            )
    return violations


def _check_canary_goto_to_break(g_root, g_src: bytes, c_root, c_src: bytes) -> list[FidelityViolation]:
    """Detect stripping a `__stack_chk_fail` epilogue where loop `goto LAB_epilogue;` became `break;` into post-loop cleanup."""
    violations: list[FidelityViolation] = []
    g_txt = _strip_comments_and_strings(g_src.decode("utf-8", "ignore"))
    if "__stack_chk_fail" not in g_txt:
        return violations

    # Find labels in Ghidra whose trailing epilogue block checks the stack canary + returns
    # (handles both `if (guard == ...) { return x; } __stack_chk_fail();` and `if (guard != ...) __stack_chk_fail(); return x;`)
    epilogue_labels: set[str] = set()
    lbl_matches = list(re.finditer(r"\b(LAB_[0-9a-fA-F]+)\s*:", g_txt))
    for i, m in enumerate(lbl_matches):
        lbl = m.group(1)
        start_pos = m.end()
        end_pos = lbl_matches[i + 1].start() if (i + 1 < len(lbl_matches)) else len(g_txt)
        block = g_txt[start_pos:end_pos]
        if "__stack_chk_fail" in block and re.search(r"\breturn\b", block):
            if not re.search(
                r"\b(?:close|free|fclose|munmap|v4l2_munmap|unlock|err|errx|exit|FUN_[0-9a-fA-F]+)\s*\(",
                block,
            ):
                epilogue_labels.add(lbl)
    if not epilogue_labels:
        return violations

    # Check if Ghidra had a loop containing `goto <epilogue_label>` AND a side-effecting cleanup call after a loop
    _side_fx_re = re.compile(r"\b(?:close|free|fclose|munmap|v4l2_munmap|pthread_mutex_unlock|err|errx|exit|FUN_[0-9a-fA-F]+)\s*\(")
    g_has_loop_epilogue_goto = False
    g_has_post_loop_cleanup = False

    def _walk_g(n, in_loop: bool = False) -> None:
        nonlocal g_has_loop_epilogue_goto, g_has_post_loop_cleanup
        if n.type in ("for_statement", "while_statement", "do_statement"):
            txt = _strip_comments_and_strings(_node_text(n, g_src))
            if any(re.search(rf"\bgoto\s+{re.escape(lbl)}\b", txt) for lbl in epilogue_labels):
                g_has_loop_epilogue_goto = True
            # Check following sibling statements in parent compound_statement for side-effecting cleanup calls
            parent = n.parent
            if parent is not None and parent.type == "compound_statement":
                seen_self = False
                for sib in parent.children:
                    if sib == n:
                        seen_self = True
                        continue
                    if seen_self:
                        stxt = _strip_comments_and_strings(_node_text(sib, g_src))
                        # Stop at epilogue label itself
                        if any(f"{lbl}:" in stxt for lbl in epilogue_labels):
                            break
                        if _side_fx_re.search(stxt):
                            g_has_post_loop_cleanup = True
                            break
            for c in n.children:
                _walk_g(c, True)
            return
        for c in n.children:
            _walk_g(c, in_loop)

    _walk_g(g_root, False)
    if not (g_has_loop_epilogue_goto and g_has_post_loop_cleanup):
        return violations

    # Now check candidate: if a loop has `break;` followed by post-loop cleanup call AND NO direct `return` inside that loop
    # while Ghidra had `goto LAB_epilogue` inside the loop (and NO `break;` in Ghidra's loop!), flag as soft/hard warning!
    def _walk_c(n) -> None:
        if n.type in ("for_statement", "while_statement", "do_statement"):
            body_node = n.child_by_field_name("body")
            has_loop_break = False
            has_loop_return = False

            def _scan_loop(cur, in_switch_or_inner_loop: bool = False) -> None:
                nonlocal has_loop_break, has_loop_return
                if cur.type == "return_statement":
                    has_loop_return = True
                elif cur.type == "break_statement" and not in_switch_or_inner_loop:
                    has_loop_break = True
                if cur.type in ("switch_statement", "for_statement", "while_statement", "do_statement") and cur != n:
                    for ch in cur.children:
                        _scan_loop(ch, True)
                    return
                for ch in cur.children:
                    _scan_loop(ch, in_switch_or_inner_loop)

            if body_node is not None:
                _scan_loop(body_node, False)

            if has_loop_break and not has_loop_return:
                parent = n.parent
                if parent is not None and parent.type == "compound_statement":
                    seen_self = False
                    for sib in parent.children:
                        if sib == n:
                            seen_self = True
                            continue
                        if seen_self:
                            stxt = _strip_comments_and_strings(_node_text(sib, c_src))
                            if _side_fx_re.search(stxt):
                                violations.append(
                                    FidelityViolation(
                                        code="canary_goto_to_break",
                                        severity="soft",
                                        detail=(
                                            "Ghidra loop jumped via `goto LAB_epilogue` (skipping post-loop cleanup), "
                                            "but candidate uses `break;` without `return`, risking fallthrough into post-loop cleanup."
                                        ),
                                    )
                                )
                                return
        for c in n.children:
            _walk_c(c)

    _walk_c(c_root)
    return violations
def check_semantic_fidelity(
    cand_code: str,
    ghidra_code: str,
    *,
    allowed_deps: str = "",
    strict_constants: bool = True,
) -> FidelityReport:
    """Run static semantic-fidelity verification comparing `cand_code` against `ghidra_code`.

    Catches truncated output, ellipsis stubs, statement collapse, dropped external/system callees,
    callee arity mismatch, stack-aliasing splits, uninitialized local reads, constant OOB array
    subscripts, VLA-to-fixed-buffer regressions, pointer-scale narrowing, struct-stride collapse,
    dropped ioctl/magic constants, and realloc self-free/under-growth bugs.
    """
    hard: list[FidelityViolation] = []
    soft: list[FidelityViolation] = []

    def _add(v: FidelityViolation) -> None:
        if v.severity == "hard":
            hard.append(v)
        else:
            soft.append(v)

    if not cand_code or not cand_code.strip():
        _add(FidelityViolation("truncated_output", "hard", "Empty candidate code."))
        return FidelityReport(passed=False, hard_violations=hard, soft_violations=soft, penalty=0.50)

    c_src = cand_code.encode("utf-8", errors="replace")
    c_tree = _PARSER.parse(c_src)

    # 1. Truncated output / empty body
    if is_truncated_c(cand_code):
        _add(FidelityViolation("truncated_output", "hard", "Candidate C code is truncated or has unbalanced braces."))
    elif _body_is_empty(c_tree.root_node, c_src):
        # Allow empty void body ONLY if Ghidra also has an empty body
        g_empty = False
        if ghidra_code and ghidra_code.strip():
            g_s = ghidra_code.encode("utf-8", errors="replace")
            g_t = _PARSER.parse(g_s)
            g_empty = _body_is_empty(g_t.root_node, g_s)
        if not g_empty:
            _add(FidelityViolation("truncated_output", "hard", "Candidate function body is empty."))

    # 2. Ellipsis stub (`{ ... }`, `...;`, `/* ... */` only body)
    if _has_ellipsis_stub(c_tree.root_node, c_src):
        _add(FidelityViolation("ellipsis_stub", "hard", "Candidate contains placeholder ellipsis stub (`...`) inside function body."))

    if ghidra_code and ghidra_code.strip():
        g_src = ghidra_code.encode("utf-8", errors="replace")
        g_tree = _PARSER.parse(g_src)

        # 3. Dropped callees, arity mismatch, dropped critical system calls
        callee_viols = _check_dropped_callees(g_tree.root_node, g_src, c_tree.root_node, c_src, allowed_deps=allowed_deps)
        for v in callee_viols:
            _add(v)

        # 4. Statement collapse (non-trivial Ghidra function >= 8 non-canary stmts collapsed < 35%
        #    AND drops callees OR eliminates ALL loops when Ghidra had loops — allowing GCC -O2/-O3
        #    SIMD vector+scalar-tail loops or tail-call-to-loop recursion recovery!)
        g_stmts, g_loops = _count_statements_and_loops(g_tree.root_node, g_src, ignore_canary=True)
        c_stmts, c_loops = _count_statements_and_loops(c_tree.root_node, c_src, ignore_canary=False)
        dropped_any_callee = any(v.code in ("dropped_callee", "dropped_sys_callee") for v in callee_viols)
        c_fn_primary = _find_primary_function(c_tree.root_node, c_src)
        c_primary_name = _extract_func_name(c_fn_primary, c_src) if c_fn_primary is not None else ""
        c_calls = _collect_calls_with_arity(c_tree.root_node, c_src)
        cand_is_recursive = bool(c_primary_name and c_primary_name in c_calls)
        dropped_all_loops = g_loops > 0 and c_loops == 0 and not cand_is_recursive
        if g_stmts >= 8 and c_stmts < 0.35 * g_stmts and (dropped_any_callee or dropped_all_loops):
            _add(
                FidelityViolation(
                    code="stmt_collapse",
                    severity="hard",
                    detail=(
                        f"Non-trivial function collapsed from {g_stmts} Ghidra statements ({g_loops} loops) "
                        f"to {c_stmts} candidate statements ({c_loops} loops)."
                    ),
                )
            )
        for v in _check_ptr_scale_narrow(g_tree.root_node, g_src, c_tree.root_node, c_src):
            _add(v)

        # 6. Struct-stride collapse
        for v in _check_stride_collapse(g_tree.root_node, g_src, c_tree.root_node, c_src):
            _add(v)

        # 7. VLA / dynamic alloca -> fixed stack buffer regression
        for v in _check_vla_to_fixed_buf(g_tree.root_node, g_src, c_tree.root_node, c_src):
            _add(v)

        # 8. Stack-alias split, uninitialized local read, constant OOB subscript
        for v in _check_uninit_and_oob(g_tree.root_node, g_src, c_tree.root_node, c_src):
            _add(v)

        # 9. Dropped ioctl / distinctive 32-bit magic constants
        for v in _check_dropped_magic_consts(
            g_tree.root_node, g_src, c_tree.root_node, c_src, strict_constants=strict_constants
        ):
            _add(v)

        # 10. Realloc self-free & under-growth bugs
        for v in _check_realloc_bugs(g_tree.root_node, g_src, c_tree.root_node, c_src):
            _add(v)

        # 11. v10: Invented undefined external helper calls (e.g. `check_range`)
        for v in _check_invented_undefined_callees(
            g_tree.root_node, g_src, c_tree.root_node, c_src, allowed_deps=allowed_deps
        ):
            _add(v)

        # 12. v10: Raw IEEE-754 hex double bit-literal mistranslation (e.g. NEON_fmadd 0x412e848000000000)
        for v in _check_ieee754_bit_literals(g_tree.root_node, g_src, c_tree.root_node, c_src):
            _add(v)

        # 13. v10: Canary epilogue `goto LAB_epilogue` converted to `break;` falling into post-loop cleanup
        for v in _check_canary_goto_to_break(g_tree.root_node, g_src, c_tree.root_node, c_src):
            _add(v)
    else:
        # Even without ghidra_code, still catch uninit local reads and constant OOB subscripts
        empty_tree = _PARSER.parse(b"")
        for v in _check_uninit_and_oob(empty_tree.root_node, b"", c_tree.root_node, c_src):
            _add(v)
        for v in _check_realloc_bugs(empty_tree.root_node, b"", c_tree.root_node, c_src):
            _add(v)

    penalty = min(1.0, 0.25 * len(hard) + 0.08 * len(soft))
    return FidelityReport(
        passed=(len(hard) == 0),
        hard_violations=hard,
        soft_violations=soft,
        penalty=penalty,
    )

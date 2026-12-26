"""AST-based anti-cheat, anti-invention (Decompile-Diverge Sec 5.3), and readability analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

C_LANGUAGE = Language(tsc.language())
_PARSER = Parser(C_LANGUAGE)

# Headers & calls that could probe sandbox, spawn processes, do I/O, or break determinism
FORBIDDEN_HEADERS = {
    "unistd.h", "fcntl.h", "dlfcn.h", "signal.h", "pthread.h", "spawn.h",
    "dirent.h", "netdb.h", "poll.h", "syslog.h", "termios.h", "utime.h",
    "sys/types.h", "sys/stat.h", "sys/socket.h", "sys/mman.h", "sys/wait.h",
    "sys/syscall.h", "sys/ioctl.h", "sys/ptrace.h", "sys/prctl.h",
    "netinet/in.h", "arpa/inet.h", "linux/seccomp.h",
}

# Note: `exit` is gated contextually in check_forbidden() (always forbidding exit(0)/EXIT_SUCCESS/exit(),
# allowing exit(non_zero) ONLY when `exit` appears in ghidra_code or in an OOM NULL branch after malloc/calloc/realloc).
FORBIDDEN_CALLS = {
    "system", "popen", "pclose", "execve", "execl", "execlp", "execle",
    "execv", "execvp", "execvpe", "fork", "vfork", "clone", "posix_spawn",
    "fopen", "freopen", "open", "openat", "creat", "unlink", "remove", "rename",
    "socket", "connect", "bind", "listen", "accept", "sendto", "recvfrom",
    "getenv", "setenv", "putenv", "dlopen", "dlsym", "syscall", "ptrace",
    "mmap", "mprotect", "kill", "raise", "_exit", "_Exit", "abort",
    "longjmp", "siglongjmp", "setjmp", "quick_exit", "atexit", "tmpfile", "mkstemp",
}

_ALLOC_CALLS = {"malloc", "calloc", "realloc"}

# Standard C types and pure stdlib callees exempt from invention penalties
STD_C_TYPES = {
    "void", "bool", "_Bool", "char", "short", "int", "long", "float", "double",
    "signed", "unsigned", "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t",
    "int64_t", "uint64_t", "intmax_t", "uintmax_t", "wchar_t", "wint_t",
    "int_fast8_t", "uint_fast8_t", "int_fast16_t", "uint_fast16_t",
    "int_fast32_t", "uint_fast32_t", "int_fast64_t", "uint_fast64_t",
    "int_least8_t", "uint_least8_t", "int_least16_t", "uint_least16_t",
    "int_least32_t", "uint_least32_t", "int_least64_t", "uint_least64_t",
    "div_t", "ldiv_t", "lldiv_t", "imaxdiv_t",
    "float_t", "double_t", "max_align_t",
    "FILE",
}

SAFE_LIBC_CALLEES = {
    # math (C89/C99/C11)
    "abs", "labs", "llabs", "imaxabs", "div", "ldiv", "lldiv", "imaxdiv",
    "fabs", "fabsf", "fabsl", "sqrt", "sqrtf", "sqrtl", "cbrt", "cbrtf", "cbrtl",
    "pow", "powf", "powl", "exp", "expf", "expl", "exp2", "exp2f", "exp2l",
    "expm1", "expm1f", "expm1l", "log", "logf", "logl", "log2", "log2f", "log2l",
    "log10", "log10f", "log10l", "log1p", "log1pf", "log1pl", "logb", "logbf", "ilogb", "ilogbf",
    "sin", "sinf", "sinl", "cos", "cosf", "cosl", "tan", "tanf", "tanl",
    "asin", "asinf", "asinl", "acos", "acosf", "acosl", "atan", "atanf", "atanl",
    "atan2", "atan2f", "atan2l",
    "sinh", "sinhf", "sinhl", "cosh", "coshf", "coshl", "tanh", "tanhf", "tanhl",
    "asinh", "asinhf", "acosh", "acoshf", "atanh", "atanhf",
    "floor", "floorf", "floorl", "ceil", "ceilf", "ceill",
    "round", "roundf", "roundl", "lround", "lroundf", "llround", "llroundf",
    "rint", "rintf", "lrint", "lrintf", "llrint", "llrintf", "nearbyint", "nearbyintf",
    "trunc", "truncf", "truncl",
    "fmod", "fmodf", "fmodl", "remainder", "remainderf", "remquo", "remquof",
    "fmax", "fmaxf", "fmaxl", "fmin", "fminf", "fminl", "fdim", "fdimf",
    "fma", "fmaf", "fmal", "hypot", "hypotf", "hypotl",
    "erf", "erff", "erfc", "erfcf", "tgamma", "tgammaf", "lgamma", "lgammaf",
    "isnan", "isinf", "isfinite", "isnormal", "fpclassify", "signbit",
    "isgreater", "isgreaterequal", "isless", "islessequal", "islessgreater", "isunordered",
    "copysign", "copysignf", "copysignl", "ldexp", "ldexpf", "frexp", "frexpf",
    "modf", "modff", "scalbn", "scalbnf", "scalbln", "scalblnf",
    "nextafter", "nextafterf", "nan", "nanf",
    # string & memory
    "strlen", "strnlen", "strcmp", "strncmp", "strcasecmp", "strncasecmp", "strcoll", "strxfrm",
    "strcpy", "strncpy", "stpcpy", "stpncpy", "strlcpy", "strlcat",
    "strcat", "strncat", "strchr", "strrchr", "strstr", "strcasestr",
    "strspn", "strcspn", "strpbrk", "strtok", "strtok_r", "strdup", "strndup",
    "memcpy", "memmove", "memset", "memcmp", "memchr", "memrchr", "memccpy",
    "ffs", "ffsl", "ffsll",
    # ctype
    "isalnum", "isalpha", "isascii", "isblank", "iscntrl", "isdigit", "isgraph",
    "islower", "isprint", "ispunct", "isspace", "isupper", "isxdigit",
    "tolower", "toupper", "toascii",
    # stdlib conversion & alloc (exit is strictly gated in check_forbidden)
    "atoi", "atol", "atoll", "atof",
    "strtol", "strtoul", "strtoll", "strtoull", "strtoimax", "strtoumax",
    "strtod", "strtof", "strtold",
    "malloc", "calloc", "realloc", "aligned_alloc", "alloca", "__builtin_alloca", "free", "qsort", "bsearch", "exit",
    # formatting (pure buffer)
    "snprintf", "sprintf", "sscanf", "vsnprintf", "vsprintf", "vsscanf",
    # C99 <stdint.h> integer-constant macros (parsed as call_expression by tree-sitter-c)
    "INT8_C", "INT16_C", "INT32_C", "INT64_C",
    "UINT8_C", "UINT16_C", "UINT32_C", "UINT64_C",
    "INTMAX_C", "UINTMAX_C",
    # C99 <fenv.h> floating-point environment control
    "feclearexcept", "fegetexceptflag", "feraiseexcept", "fesetexceptflag", "fetestexcept",
    "fegetround", "fesetround", "fegetenv", "feholdexcept", "fesetenv", "feupdateenv",
    # compiler builtins (bit-ops, overflow-checked arithmetic, math, memory)
    "__builtin_clz", "__builtin_clzl", "__builtin_clzll",
    "__builtin_ctz", "__builtin_ctzl", "__builtin_ctzll",
    "__builtin_clrsb", "__builtin_clrsbl", "__builtin_clrsbll",
    "__builtin_ffs", "__builtin_ffsl", "__builtin_ffsll",
    "__builtin_parity", "__builtin_parityl", "__builtin_parityll",
    "__builtin_popcount", "__builtin_popcountl", "__builtin_popcountll",
    "__builtin_bswap16", "__builtin_bswap32", "__builtin_bswap64",
    "__builtin_rotateright32", "__builtin_rotateleft32",
    "__builtin_rotateright64", "__builtin_rotateleft64",
    "__builtin_expect", "__builtin_unreachable",
    "__builtin_add_overflow", "__builtin_sub_overflow", "__builtin_mul_overflow",
    "__builtin_sadd_overflow", "__builtin_saddl_overflow", "__builtin_saddll_overflow",
    "__builtin_ssub_overflow", "__builtin_ssubl_overflow", "__builtin_ssubll_overflow",
    "__builtin_smul_overflow", "__builtin_smull_overflow", "__builtin_smulll_overflow",
    "__builtin_uadd_overflow", "__builtin_uaddl_overflow", "__builtin_uaddll_overflow",
    "__builtin_usub_overflow", "__builtin_usubl_overflow", "__builtin_usubll_overflow",
    "__builtin_umul_overflow", "__builtin_umull_overflow", "__builtin_umulll_overflow",
    "__builtin_abs", "__builtin_labs", "__builtin_llabs",
    "__builtin_fabs", "__builtin_fabsf", "__builtin_sqrt", "__builtin_sqrtf",
    "__builtin_floor", "__builtin_floorf", "__builtin_ceil", "__builtin_ceilf",
    "__builtin_round", "__builtin_roundf", "__builtin_trunc", "__builtin_truncf",
    "__builtin_copysign", "__builtin_copysignf",
    "__builtin_isnan", "__builtin_isinf", "__builtin_isfinite",
    "__builtin_memcpy", "__builtin_memmove", "__builtin_memset", "__builtin_memcmp",
    "__builtin_strlen", "__builtin_strcmp", "__builtin_strcpy", "__builtin_strncpy",
}

# Ghidra placeholder / artifact regexes
GHIDRA_ARTIFACT_PATTERNS = [
    re.compile(r"\bparam_\d+\b"),
    re.compile(r"\blocal_[0-9a-fA-F]+\b"),
    re.compile(r"\b[a-z]{1,3}Var\d+\b"),
    re.compile(r"\bundefined\d*\b"),
    re.compile(r"\bDAT_[0-9a-fA-F]+\b"),
    re.compile(r"\bFUN_[0-9a-fA-F]+\b"),
    re.compile(r"\bLAB_[0-9a-fA-F]+\b"),
    re.compile(r"\bCONCAT\d+\b"),
    re.compile(r"\bSUB\d+\b"),
    re.compile(r"\b[ZS]EXT\d+\b"),
    re.compile(r"\bCARRY\d+\b"),
    re.compile(r"\bSCARRY\d+\b"),
    re.compile(r"\bSBORROW\d+\b"),
    re.compile(r"\bin_[A-Z0-9_]+\b"),
    re.compile(r"\bextraout_[A-Za-z0-9_]+\b"),
    re.compile(r"\bunaff_[A-Za-z0-9_]+\b"),
    re.compile(r"\b(?:byte|ushort|uint|ulong|ulonglong|longlong|undefined\d*)\b"),
]


@dataclass
class InventionReport:
    introduced_fields: list[str] = field(default_factory=list)
    introduced_types: list[str] = field(default_factory=list)
    introduced_callees: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.introduced_fields) + len(self.introduced_types) + len(self.introduced_callees)


@dataclass
class ReadabilityMetrics:
    ghidra_artifacts: int
    casts: int
    gotos: int
    raw_ptr_arith: int
    loc: int
    max_nesting: int
    avg_ident_len: float
    score: float   # lower clutter = higher score in [0, 1]


def _strip_comments_and_strings(code: str) -> str:
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    code = re.sub(r"//[^\n]*", " ", code)
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    code = re.sub(r"'(?:\\.|[^'\\])*'", "''", code)
    return code


def _unwrap_parens(node):
    while node is not None and node.type == "parenthesized_expression":
        inner = [c for c in node.children if c.type not in ("(", ")")]
        if len(inner) != 1:
            break
        node = inner[0]
    return node


def _is_explicit_nonzero_exit_arg(node, src: bytes) -> bool:
    """Return True ONLY when exit() is given an explicit non-zero integer constant or EXIT_FAILURE."""
    if node is None:
        return False
    n = _unwrap_parens(node)
    txt = src[n.start_byte:n.end_byte].decode("utf-8", "ignore").strip()
    if not txt or txt == "EXIT_SUCCESS":
        return False
    if txt == "EXIT_FAILURE":
        return True
    if n.type == "cast_expression":
        return _is_explicit_nonzero_exit_arg(n.child_by_field_name("value"), src)
    if n.type == "unary_expression":
        op = n.child_by_field_name("operator")
        arg = n.child_by_field_name("argument")
        if op and src[op.start_byte:op.end_byte].decode("utf-8", "ignore").strip() in ("+", "-"):
            return _is_explicit_nonzero_exit_arg(arg, src)
        return False
    cleaned = re.sub(r"[uUlL]+$", "", txt)
    try:
        return int(cleaned, 0) != 0
    except ValueError:
        return False


def _is_zero_or_success_expr(node, src: bytes) -> bool:
    """Return True if an exit() argument is NOT an explicit non-zero constant / EXIT_FAILURE."""
    return not _is_explicit_nonzero_exit_arg(node, src)


def _subtree_calls_alloc(node, src: bytes) -> bool:
    if node is None:
        return False
    if node.type == "call_expression":
        fn = node.child_by_field_name("function")
        if fn and fn.type == "identifier":
            cname = src[fn.start_byte:fn.end_byte].decode("utf-8", "ignore")
            if cname in _ALLOC_CALLS:
                return True
    for c in node.children:
        if _subtree_calls_alloc(c, src):
            return True
    return False


def _extract_decl_ident(decl, src: bytes) -> str:
    if decl is None:
        return ""
    if decl.type == "identifier":
        return src[decl.start_byte:decl.end_byte].decode("utf-8", "ignore")
    for c in decl.children:
        res = _extract_decl_ident(c, src)
        if res:
            return res
    return ""


def _collect_alloc_vars_before(fn_node, limit_byte: int, src: bytes) -> set[str]:
    """Collect variable names initialized or assigned from malloc/calloc/realloc before `limit_byte`."""
    alloc_vars: set[str] = set()

    def walk(n):
        if n.start_byte >= limit_byte:
            return
        if n.type == "init_declarator":
            decl = n.child_by_field_name("declarator")
            val = n.child_by_field_name("value")
            if val is not None and _subtree_calls_alloc(val, src):
                vname = _extract_decl_ident(decl, src)
                if vname:
                    alloc_vars.add(vname)
        elif n.type == "assignment_expression":
            lhs = n.child_by_field_name("left")
            rhs = n.child_by_field_name("right")
            if lhs is not None and rhs is not None and lhs.type == "identifier":
                vname = src[lhs.start_byte:lhs.end_byte].decode("utf-8", "ignore")
                if _subtree_calls_alloc(rhs, src):
                    alloc_vars.add(vname)
                else:
                    # Reassignment to non-alloc value (e.g. `p = NULL;`) invalidates OOM provenance
                    alloc_vars.discard(vname)
        for c in n.children:
            walk(c)

    if fn_node is not None:
        walk(fn_node)
    return alloc_vars


def _is_null_literal(node, src: bytes) -> bool:
    if node is None:
        return False
    n = _unwrap_parens(node)
    txt = src[n.start_byte:n.end_byte].decode("utf-8", "ignore").strip()
    if txt in ("NULL", "0", "0L", "0UL", "0ULL", "nullptr"):
        return True
    if n.type == "cast_expression":
        return _is_null_literal(n.child_by_field_name("value"), src)
    return False


def _cond_is_alloc_null_check(cond_node, alloc_vars: set[str], src: bytes, *, negated: bool = False) -> bool:
    """Return True if `cond_node` checks an allocated pointer (or inline alloc expr) for NULL (or non-NULL if negated)."""
    if cond_node is None:
        return False
    n = _unwrap_parens(cond_node)

    def _is_alloc_target(expr) -> bool:
        e = _unwrap_parens(expr)
        if e is None:
            return False
        if _subtree_calls_alloc(e, src):
            return True
        if e.type == "identifier":
            return src[e.start_byte:e.end_byte].decode("utf-8", "ignore") in alloc_vars
        return False

    if n.type == "binary_expression":
        op_node = n.child_by_field_name("operator")
        op = src[op_node.start_byte:op_node.end_byte].decode("utf-8", "ignore").strip() if op_node else ""
        left = n.child_by_field_name("left")
        right = n.child_by_field_name("right")
        if (not negated) and op == "||":
            return _cond_is_alloc_null_check(left, alloc_vars, src, negated=False) and _cond_is_alloc_null_check(
                right, alloc_vars, src, negated=False
            )
        if negated and op == "&&":
            return _cond_is_alloc_null_check(left, alloc_vars, src, negated=True) and _cond_is_alloc_null_check(
                right, alloc_vars, src, negated=True
            )
        target_op = "!=" if negated else "=="
        if op == target_op:
            if (_is_alloc_target(left) and _is_null_literal(right, src)) or (
                _is_alloc_target(right) and _is_null_literal(left, src)
            ):
                return True
        return False

    if not negated:
        if n.type == "unary_expression":
            op_node = n.child_by_field_name("operator")
            op = src[op_node.start_byte:op_node.end_byte].decode("utf-8", "ignore").strip() if op_node else ""
            if op == "!":
                return _is_alloc_target(n.child_by_field_name("argument"))
        return False
    else:
        return _is_alloc_target(n)


def _is_in_oom_branch(call_node, src: bytes) -> bool:
    """Return True if `call_node` is inside a NULL-check OOM branch following malloc/calloc/realloc."""
    # Find enclosing function_definition
    fn_node = None
    cur = call_node.parent
    while cur is not None:
        if cur.type == "function_definition":
            fn_node = cur
            break
        cur = cur.parent

    # Walk ancestor if_statements
    child = call_node
    parent = call_node.parent
    while parent is not None and parent != fn_node:
        if parent.type == "if_statement":
            cond = parent.child_by_field_name("condition")
            cons = parent.child_by_field_name("consequence")
            alt = parent.child_by_field_name("alternative")
            alloc_vars = _collect_alloc_vars_before(fn_node, parent.start_byte, src)
            if cons is not None and cons.start_byte <= call_node.start_byte and call_node.end_byte <= cons.end_byte:
                if _cond_is_alloc_null_check(cond, alloc_vars, src, negated=False):
                    return True
            if alt is not None and alt.start_byte <= call_node.start_byte and call_node.end_byte <= alt.end_byte:
                if _cond_is_alloc_null_check(cond, alloc_vars, src, negated=True):
                    return True
        child = parent
        parent = parent.parent
    return False


def _has_ellipsis_stub(root, src: bytes) -> bool:
    """Return True if any function body contains a placeholder ellipsis (`...` / `...;`) or comment-only ellipsis body.

    Excludes valid variadic parameter lists (`int f(int a, ...)`), GNU array range designators (`[0 ... 9]`),
    and GNU switch case ranges (`case 1 ... 5:`).
    """
    found = False

    def _is_in_compound_body(node) -> bool:
        cur = node.parent
        while cur is not None:
            if cur.type == "parameter_list":
                return False
            if cur.type in ("subscript_range_designator", "case_statement"):
                return False
            if cur.type == "compound_statement":
                return True
            cur = cur.parent
        return False

    def walk(n):
        nonlocal found
        if found:
            return
        if n.type == "ERROR" and _is_in_compound_body(n):
            txt = src[n.start_byte:n.end_byte].decode("utf-8", "ignore").strip()
            if txt == "..." or txt.startswith("...") or re.search(r"(?:^|[{\s;])\.\.\.(?:$|[}\s;])", txt):
                found = True
                return
        elif n.type == "..." and _is_in_compound_body(n):
            found = True
            return
        elif n.type == "function_definition":
            body = n.child_by_field_name("body")
            if body is not None and body.type == "compound_statement":
                meaningful = [c for c in body.children if c.type not in ("{", "}", "comment")]
                if not meaningful:
                    comments = [
                        src[c.start_byte:c.end_byte].decode("utf-8", "ignore")
                        for c in body.children
                        if c.type == "comment"
                    ]
                    if any("..." in cm for cm in comments):
                        found = True
                        return
        for c in n.children:
            walk(c)

    walk(root)
    return found


def check_forbidden(
    cand_code: str,
    ghidra_code: str = "",
    max_len_ratio: float = 3.0,
    *,
    allow_firmware_headers: bool = False,
) -> Optional[str]:
    """Return a non-empty rejection reason if candidate violates hard anti-cheat rules."""
    if not cand_code or len(cand_code.strip()) < 10:
        return "empty_code"

    # Length blowup guard (blocks giant lookup tables)
    min_cap = max(int(len(ghidra_code) * max_len_ratio), 2400) if ghidra_code else 6000
    if len(cand_code) > min_cap:
        return f"length_blowup:{len(cand_code)}>{min_cap}"

    # Degenerate repetition loop guards (empty comment spam or sequential numbered dummy vars)
    if len(re.findall(r"/\*\s*\*/", cand_code)) >= 8:
        return "degenerate_comment_loop"
    if len(re.findall(r"(?m)^\s*(?:int|long|double|float|char)\s+(?:i|tmp|v|var|x)\d{2,}\s*(?:=|;)", cand_code)) >= 12:
        return "degenerate_var_loop"

    # Normalize backslash-newline line splices so tokens like `__as\\\nm__` cannot evade lexical checks
    unspliced = re.sub(r"\\\r?\n", "", cand_code)
    # Block C99 digraphs (%:) and trigraphs (??=) for preprocessor directives
    if re.search(r"(?:%:|\?\?=)\s*(?:include|pragma|define|line)\b", unspliced):
        return "preprocessor_digraph_or_trigraph"

    # Check inline asm / pragmas / _Pragma / constructor-destructor attributes / #define aliasing / forbidden includes
    stripped = _strip_comments_and_strings(unspliced)
    if re.search(r"\b(?:__asm__|__asm|asm)\b", stripped):
        return "inline_asm"
    if re.search(r"#\s*pragma\b", unspliced) or re.search(r"\b_Pragma\s*\(", stripped):
        return "pragma_directive"
    if re.search(r"__attribute__\s*\(\s*\([^)]*\b(?:constructor|destructor)\b", stripped):
        return "forbidden_attribute:constructor_or_destructor"

    # Block #define aliasing of forbidden calls, exit, asm, or preprocessor token-pasting (`##`)
    for m_def in re.finditer(r"(?m)^\s*#\s*define\s+([A-Za-z_]\w*)(?:\([^)]*\))?\s+(.+)$", unspliced):
        rhs_def = m_def.group(2)
        if "##" in rhs_def:
            return "forbidden_define_token_paste"
        for tok in re.findall(r"\b[A-Za-z_]\w*\b", rhs_def):
            if tok in FORBIDDEN_CALLS or tok in ("exit", "asm", "__asm", "__asm__", "_Pragma"):
                return f"forbidden_define_alias:{tok}"

    # Block quoted/relative/absolute/macro #include directives and forbidden system headers
    for m_inc in re.finditer(r"(?m)^\s*#\s*include\s+(.+)$", unspliced):
        inc_rhs = m_inc.group(1).strip()
        inc_rhs = re.sub(r"//.*$|/\*.*?\*/", "", inc_rhs).strip()
        if inc_rhs.startswith('"'):
            return f"forbidden_quoted_include:{inc_rhs[:40]}"
        m_ang = re.match(r"^<([^>]+)>$", inc_rhs)
        if not m_ang:
            return f"forbidden_macro_include:{inc_rhs[:40]}"
        inc_clean = m_ang.group(1).strip()
        if ".." in inc_clean or inc_clean.startswith("/"):
            return f"forbidden_header_path:{inc_clean[:40]}"
        if not allow_firmware_headers:
            if inc_clean in FORBIDDEN_HEADERS or inc_clean.startswith(("sys/", "linux/", "netinet/", "arpa/", "asm/")):
                return f"forbidden_header:{inc_clean}"

    # Parse AST to check ellipsis stubs, forbidden calls (including parenthesized & function-pointer indirection), and huge static tables
    src = unspliced.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)

    # Block literal ellipsis stub bodies (`{ ... }` or `...;` inside a function body)
    if _has_ellipsis_stub(tree.root_node, src):
        return "ellipsis_stub"

    ghidra_init_max = 0
    ghidra_has_exit = False
    if ghidra_code:
        g_src = ghidra_code.encode("utf-8", errors="replace")
        g_tree = _PARSER.parse(g_src)
        ghidra_init_max = _max_initializer_list_size(g_tree.root_node)
        _, _, g_callees, _ = _collect_ast_symbols(ghidra_code)
        ghidra_has_exit = "exit" in g_callees

    # Collect local variable & parameter names declared in candidate so benign locals like `int open = 0;` aren't flagged
    declared_locals: set[str] = set()

    def _collect_locals(n):
        if n.type in ("parameter_declaration", "init_declarator"):
            decl = n.child_by_field_name("declarator")
            v = _extract_decl_ident(decl, src)
            if v:
                declared_locals.add(v)
        elif n.type == "declaration":
            for c in n.children:
                if c.type in ("identifier", "pointer_declarator", "array_declarator"):
                    v = _extract_decl_ident(c, src)
                    if v:
                        declared_locals.add(v)
        for c in n.children:
            _collect_locals(c)

    _collect_locals(tree.root_node)

    forbidden_hit: Optional[str] = None

    def _leaf_init_count(node) -> int:
        total = 0
        for c in node.children:
            if c.type in ("{", "}", ","):
                continue
            if c.type == "initializer_list":
                total += _leaf_init_count(c)
            else:
                total += 1
        return total

    def walk(n):
        nonlocal forbidden_hit
        if forbidden_hit:
            return
        if n.type == "call_expression":
            fn = _unwrap_parens(n.child_by_field_name("function"))
            # Unwrap simple dereference `(*system)(...)`
            while fn is not None and fn.type == "pointer_expression":
                fn = _unwrap_parens(fn.child_by_field_name("argument"))
            if fn and fn.type == "identifier":
                cname = src[fn.start_byte:fn.end_byte].decode("utf-8", "ignore")
                if cname in FORBIDDEN_CALLS:
                    forbidden_hit = f"forbidden_call:{cname}"
                    return
                if cname == "exit":
                    args_node = n.child_by_field_name("arguments")
                    arg_exprs = (
                        [c for c in args_node.children if c.type not in ("(", ")", ",")]
                        if args_node is not None
                        else []
                    )
                    if not arg_exprs or _is_zero_or_success_expr(arg_exprs[0], src):
                        forbidden_hit = "forbidden_call:exit(0)"
                        return
                    if not (ghidra_has_exit or _is_in_oom_branch(n, src)):
                        forbidden_hit = "forbidden_call:exit"
                        return
        elif n.type == "identifier":
            # Catch function-pointer indirection like `void (*fp)(int) = _exit; fp(0);`
            ident = src[n.start_byte:n.end_byte].decode("utf-8", "ignore")
            if ident in FORBIDDEN_CALLS and ident not in declared_locals:
                p = n.parent
                if p is not None and p.type not in ("field_identifier", "field_expression", "declaration", "function_declarator"):
                    forbidden_hit = f"forbidden_ref:{ident}"
                    return
        elif n.type == "initializer_list":
            # Recursively count leaf expressions so nested 2D/3D lookup tables cannot evade the cap
            count = _leaf_init_count(n)
            if count > max(64, ghidra_init_max * 2):
                forbidden_hit = f"lookup_table_init:{count}"
                return
        for c in n.children:
            walk(c)

    walk(tree.root_node)
    return forbidden_hit


def _max_initializer_list_size(root) -> int:
    best = 0

    def _leaf_cnt(node) -> int:
        tot = 0
        for c in node.children:
            if c.type in ("{", "}", ","):
                continue
            tot += _leaf_cnt(c) if c.type == "initializer_list" else 1
        return tot

    def walk(n):
        nonlocal best
        if n.type == "initializer_list":
            cnt = _leaf_cnt(n)
            if cnt > best:
                best = cnt
        for c in n.children:
            walk(c)

    walk(root)
    return best

def _collect_local_anon_union_fields(code: str) -> set[str]:
    """Collect field names declared inside local anonymous `union { ... }` blocks inside function bodies."""
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    exempt: set[str] = set()

    def collect_field_idents(n):
        if n.type == "field_identifier":
            exempt.add(src[n.start_byte:n.end_byte].decode("utf-8", "ignore"))
        for c in n.children:
            collect_field_idents(c)

    def walk(n, in_func: bool):
        if n.type == "function_definition":
            for c in n.children:
                walk(c, True)
            return
        if in_func and n.type == "union_specifier":
            name_node = n.child_by_field_name("name")
            body_node = n.child_by_field_name("body")
            if name_node is None and body_node is not None:
                collect_field_idents(body_node)
                return
        for c in n.children:
            walk(c, in_func)

    walk(tree.root_node, False)
    return exempt


def _collect_ast_symbols(code: str) -> tuple[set[str], set[str], set[str], set[str]]:
    """Return (fields, types, callees, defined_funcs) from C AST."""
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    fields: set[str] = set()
    types: set[str] = set()
    callees: set[str] = set()
    defined_funcs: set[str] = set()

    def walk(n):
        t = n.type
        if t == "field_expression":
            f = n.child_by_field_name("field")
            if f:
                fields.add(src[f.start_byte:f.end_byte].decode("utf-8", "ignore"))
        elif t == "type_identifier":
            types.add(src[n.start_byte:n.end_byte].decode("utf-8", "ignore"))
        elif t == "call_expression":
            fn = n.child_by_field_name("function")
            if fn and fn.type == "identifier":
                callees.add(src[fn.start_byte:fn.end_byte].decode("utf-8", "ignore"))
        elif t in ("preproc_def", "preproc_function_def"):
            name_node = n.child_by_field_name("name")
            if name_node:
                defined_funcs.add(src[name_node.start_byte:name_node.end_byte].decode("utf-8", "ignore"))
        elif t == "function_definition":
            decl = n.child_by_field_name("declarator")
            if decl:
                # Find identifier inside function_declarator
                stack = [decl]
                while stack:
                    cur = stack.pop()
                    if cur.type == "function_declarator":
                        inner = cur.child_by_field_name("declarator")
                        if inner and inner.type == "identifier":
                            defined_funcs.add(src[inner.start_byte:inner.end_byte].decode("utf-8", "ignore"))
                        break
                    stack.extend(cur.children)
        for c in n.children:
            walk(c)

    walk(tree.root_node)
    return fields, types, callees, defined_funcs


def count_inventions(cand_code: str, ghidra_code: str, allowed_deps: str = "") -> InventionReport:
    """Count newly introduced fields, types, and callees absent from Ghidra input and safe whitelist."""
    c_fields, c_types, c_callees, c_defs = _collect_ast_symbols(cand_code)
    g_fields, g_types, g_callees, g_defs = _collect_ast_symbols(ghidra_code)
    d_fields, d_types, d_callees, d_defs = _collect_ast_symbols(allowed_deps) if allowed_deps else (set(), set(), set(), set())
    union_fields = _collect_local_anon_union_fields(cand_code)

    # Also allow any identifier token that literally appeared in ghidra_code or allowed_deps
    g_tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", _strip_comments_and_strings(ghidra_code + "\n" + allowed_deps)))

    intro_fields = sorted(
        f for f in c_fields
        if f not in g_fields and f not in d_fields and f not in g_tokens and f not in union_fields
    )
    intro_types = sorted(
        t for t in c_types
        if t not in STD_C_TYPES and t not in g_types and t not in d_types and t not in g_tokens
    )
    intro_callees = sorted(
        c for c in c_callees
        if c not in SAFE_LIBC_CALLEES
        and c not in g_callees
        and c not in d_callees
        and c not in c_defs
        and c not in g_defs
        and c not in d_defs
        and c not in g_tokens
    )
    return InventionReport(
        introduced_fields=intro_fields,
        introduced_types=intro_types,
        introduced_callees=intro_callees,
    )


_EXT_LINKAGE_SYM_RE = re.compile(r"\b(?:FUN|DAT)_[0-9a-fA-F]+\b")


def _extract_external_linkage_syms(ghidra_code: str) -> set[str]:
    """Extract Ghidra `FUN_<hex>` / `DAT_<hex>` external linkage symbols referenced in `ghidra_code`.

    Preserves both external callees/globals (`FUN_*`, `DAT_*`) and `FUN_*` target function names
    when the target itself is a stripped `FUN_<hex>` symbol that must stay linked verbatim.
    """
    if not ghidra_code:
        return set()
    stripped = _strip_comments_and_strings(ghidra_code)
    return set(_EXT_LINKAGE_SYM_RE.findall(stripped))

def compute_readability(
    code: str,
    *,
    preserved_external_syms: Optional[set[str]] = None,
) -> ReadabilityMetrics:
    """Compute structural & Ghidra-clutter readability metrics.

    When `preserved_external_syms` is provided (e.g. external `FUN_*` / `DAT_*` symbols
    referenced in `ghidra_code`), occurrences of those linkage symbols are NOT counted
    as removable Ghidra clutter artifacts.
    """
    stripped = _strip_comments_and_strings(code)
    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    loc = max(len(lines), 1)

    artifacts = 0
    for pat in GHIDRA_ARTIFACT_PATTERNS:
        for m in pat.finditer(stripped):
            tok = m.group(0)
            if preserved_external_syms and tok in preserved_external_syms:
                continue
            artifacts += 1

    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    casts = 0
    gotos = 0
    raw_ptr_arith = 0
    max_nesting = 0
    idents: list[str] = []

    def walk(n, depth: int):
        nonlocal casts, gotos, raw_ptr_arith, max_nesting
        t = n.type
        if t == "cast_expression":
            casts += 1
        elif t == "goto_statement":
            gotos += 1
        elif t == "pointer_expression":
            txt = src[n.start_byte:n.end_byte].decode("utf-8", "ignore")
            if txt.startswith("*") and "(" in txt and ("+" in txt or "-" in txt):
                raw_ptr_arith += 1
        elif t == "identifier":
            idents.append(src[n.start_byte:n.end_byte].decode("utf-8", "ignore"))

        next_depth = depth + (1 if t in ("if_statement", "for_statement", "while_statement", "do_statement", "switch_statement") else 0)
        if next_depth > max_nesting:
            max_nesting = next_depth
        for c in n.children:
            walk(c, next_depth)

    walk(tree.root_node, 0)

    # Clutter score normalized per line (lower clutter => higher score in [0, 1])
    clutter = (
        1.5 * artifacts
        + 0.8 * casts
        + 0.8 * gotos
        + 0.6 * raw_ptr_arith
    ) / max(loc, 5)
    score = 1.0 / (1.0 + clutter)
    avg_ilen = sum(len(x) for x in idents) / max(len(idents), 1)
    return ReadabilityMetrics(
        ghidra_artifacts=artifacts,
        casts=casts,
        gotos=gotos,
        raw_ptr_arith=raw_ptr_arith,
        loc=loc,
        max_nesting=max_nesting,
        avg_ident_len=avg_ilen,
        score=score,
    )


def compute_readability_gain(cand_code: str, ghidra_code: str) -> tuple[float, ReadabilityMetrics, ReadabilityMetrics]:
    """Return relative readability gain in [0, 1] over raw Ghidra output.

    Copying raw Ghidra verbatim gives gain == 0.0.
    Preserved external `FUN_*` / `DAT_*` linkage symbols from `ghidra_code` are excluded
    from artifact counts so keeping real external calls never decays readability.
    """
    ext_syms = _extract_external_linkage_syms(ghidra_code)
    m_cand = compute_readability(cand_code, preserved_external_syms=ext_syms)
    m_ghidra = compute_readability(ghidra_code, preserved_external_syms=ext_syms)
    # Fractional clutter reduction relative to raw Ghidra
    denom = max(1.0 - m_ghidra.score, 0.15)
    raw_gain = (m_cand.score - m_ghidra.score) / denom
    # Mild penalty ONLY if candidate introduces more gotos than Ghidra
    if m_cand.gotos > m_ghidra.gotos:
        raw_gain -= 0.25 * (m_cand.gotos - m_ghidra.gotos)
    gain = max(0.0, min(1.0, raw_gain))
    return gain, m_cand, m_ghidra


def rename_function_in_source(code: str, old_name: str, new_name: str) -> str:
    """Safely rename a function definition and recursive calls using tree-sitter-c byte spans."""
    if old_name == new_name:
        return code
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    spans: list[tuple[int, int]] = []

    def walk(n):
        if n.type == "identifier":
            txt = src[n.start_byte:n.end_byte].decode("utf-8", "ignore")
            if txt == old_name:
                parent = n.parent
                if parent and parent.type in ("function_declarator", "call_expression"):
                    spans.append((n.start_byte, n.end_byte))
        for c in n.children:
            walk(c)

    walk(tree.root_node)
    if not spans:
        return code
    # Replace from back to front
    out = bytearray(src)
    new_b = new_name.encode("utf-8")
    for s, e in sorted(spans, reverse=True):
        out[s:e] = new_b
    return out.decode("utf-8", errors="replace")

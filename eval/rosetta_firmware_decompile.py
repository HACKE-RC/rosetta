"""Production-grade whole-file firmware decompiler for Ghidra C exports.

Compatible with Tesla APE3's `// === <func_name> @ <hex_addr> ===` `.c` file format:
- Parses whole `.c` files into structured `FuncEntry` blocks while preserving file preamble,
  PLT/CRT stubs, and exact layout.
- Builds an internal call graph and sorts functions bottom-up (Tarjan SCC for cycles) so leaf
  `FUN_*` callees are summarized first and fed into caller prompts as context-only hints.
- Routes each function by size into thinking / conservative_thinking / fallback_ghidra tiers.
- Enforces a zero-corruption acceptance gate:
    1. Rejects unfinished thinking or budget-forced outputs cleanly (optional conservative direct
       retry, otherwise raw Ghidra fallback).
    2. Runs `decomp_verify.fidelity_gate.check_semantic_fidelity`; ANY hard violation immediately
       rejects back to raw Ghidra with full audit telemetry.
- Emits the cleaned `.c` file, a companion `.rosetta_manifest.json`, and an optional side-by-side
  raw Ghidra oracle directory (`--keep_ghidra_oracle_dir`) for downstream triage.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from decomp_verify.signatures import extract_c_code, is_truncated_c
from train.prompts import build_cleanup_messages

try:
    import tinker
    from tinker import types
    from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
except ImportError:  # Allow offline parsing / unit testing without Tinker installed
    tinker = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    TmlV0Renderer = Any  # type: ignore[misc,assignment]
    get_tokenizer = None  # type: ignore[assignment]

try:
    from train.tinker_utils import (
        BASE_HF_ID,
        DEFAULT_PAID_MODEL_ID,
        PAID_SMALL_MODEL_ID,
        V8_SOTA_SAMPLER,
        V10_SMALL_SOTA_SAMPLER,
        build_inkling_prompt,
        decode_inkling_with_meta,
        ensure_tinker_key,
        get_sampling_client,
        resolve_client,
    )
except ImportError:
    BASE_HF_ID = ""
    DEFAULT_PAID_MODEL_ID = ""
    PAID_SMALL_MODEL_ID = ""
    V8_SOTA_SAMPLER = ""
    V10_SMALL_SOTA_SAMPLER = ""
    build_inkling_prompt = None  # type: ignore[assignment]
    decode_inkling_with_meta = None  # type: ignore[assignment]
    ensure_tinker_key = None  # type: ignore[assignment]
    get_sampling_client = None  # type: ignore[assignment]
    resolve_client = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

FUNC_HEADER_RE = re.compile(
    r"^[ \t]*//[ \t]*===[ \t]*(?P<name>[^\s@]+)[ \t]*@[ \t]*(?P<addr>(?:0x)?[0-9a-fA-F]+)[ \t]*===[ \t]*$",
    re.MULTILINE,
)

_CALL_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_FUN_IDENT_RE = re.compile(r"\b(FUN_[0-9a-fA-F]+)\b")
_DAT_IDENT_RE = re.compile(r"\b(DAT_[0-9a-fA-F]+)\b")

_C_KEYWORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "return", "sizeof", "typeof",
    "alignof", "goto", "break", "continue", "default", "struct", "union", "enum",
}

_CRT_STUB_NAMES = {
    "_init", "_fini", "_start", "deregister_tm_clones", "register_tm_clones",
    "__do_global_dtors_aux", "frame_dummy", "__libc_csu_init", "__libc_csu_fini",
    "call_weak_fn", "__gmon_start__", "_dl_relocate_static_pie",
}


@dataclass
class FuncEntry:
    name: str
    addr: str
    header_line: str
    code: str
    raw_block: str
    is_stub: bool = False
    preamble: str = ""  # Non-empty only on the first entry when file has leading text
    index: int = 0


@dataclass
class RouteDecision:
    mode: str  # "thinking" | "conservative_thinking" | "conservative_direct" | "fallback_ghidra" | "skip_stub"
    effort: float
    max_tokens: int
    direct_mode: bool
    conservative_mode: bool
    reason: str = ""


@dataclass
class DecompileResult:
    name: str
    addr: str
    status: str  # "accepted" | "fallback_ghidra" | "skipped_stub"
    reason: str
    code: str
    route_mode: str
    violations: list[str] = field(default_factory=list)
    think_tokens: int = 0
    answer_tokens: int = 0
    tokens: int = 0
    latency_s: float = 0.0
    callee_summary: str = ""
    used_callee_summaries: list[str] = field(default_factory=list)


@dataclass
class _FallbackViolation:
    code: str
    severity: str
    detail: str


@dataclass
class _FallbackReport:
    passed: bool
    hard_violations: list[_FallbackViolation]
    soft_violations: list[_FallbackViolation]
    penalty: float


# ---------------------------------------------------------------------------
# Built-in fallback semantic check (used ONLY if decomp_verify.fidelity_gate
# is not yet installed/importable; delegates directly to check_semantic_fidelity
# whenever available!)
# ---------------------------------------------------------------------------

def _fallback_check_semantic_fidelity(
    cand_code: str,
    ghidra_code: str,
    *,
    allowed_deps: str = "",
    strict_constants: bool = True,
) -> _FallbackReport:
    """Minimal safety net when `decomp_verify.fidelity_gate` is unavailable."""
    del allowed_deps, strict_constants
    hard: list[_FallbackViolation] = []
    soft: list[_FallbackViolation] = []
    if not cand_code or not cand_code.strip():
        hard.append(_FallbackViolation("EMPTY_OUTPUT", "hard", "Candidate code is empty"))
        return _FallbackReport(False, hard, soft, 1.0)
    if is_truncated_c(cand_code):
        hard.append(_FallbackViolation("TRUNCATED_C", "hard", "Candidate code has unbalanced braces/parens"))
    if re.search(r"\{\s*\.\.\.\s*\}|/\*\s*\.\.\.\s*\*/", cand_code):
        hard.append(_FallbackViolation("ELLIPSIS_STUB", "hard", "Candidate contains ellipsis stub"))
    # Strip the function definition header line(s) from ghidra_code so we check called FUN_* helpers
    ghidra_body = ghidra_code.split("{", 1)[1] if "{" in ghidra_code else ghidra_code
    cand_body = cand_code.split("{", 1)[1] if "{" in cand_code else cand_code
    ghidra_funs = set(_FUN_IDENT_RE.findall(ghidra_body))
    cand_funs = set(_FUN_IDENT_RE.findall(cand_body))
    dropped = sorted(ghidra_funs - cand_funs)
    if dropped:
        hard.append(
            _FallbackViolation(
                "DROPPED_FUN_CALLEE",
                "hard",
                f"Dropped FUN_* callee(s): {', '.join(dropped)}",
            )
        )
    if re.search(r"\balloca\s*\(", ghidra_body) and not re.search(r"\balloca\s*\(", cand_body):
        hard.append(_FallbackViolation("DROPPED_ALLOCA", "hard", "Dynamic alloca() removed"))
    passed = len(hard) == 0
    return _FallbackReport(passed, hard, soft, 0.0 if passed else 1.0)


def run_fidelity_gate(
    cand_code: str,
    ghidra_code: str,
    *,
    allowed_deps: str = "",
    strict_constants: bool = True,
) -> Any:
    """Invoke `decomp_verify.fidelity_gate.check_semantic_fidelity` (with safe fallback)."""
    try:
        from decomp_verify.fidelity_gate import check_semantic_fidelity
    except ImportError:
        return _fallback_check_semantic_fidelity(
            cand_code, ghidra_code, allowed_deps=allowed_deps, strict_constants=strict_constants
        )
    return check_semantic_fidelity(
        cand_code,
        ghidra_code,
        allowed_deps=allowed_deps,
        strict_constants=strict_constants,
    )


# ---------------------------------------------------------------------------
# 1. File Parsing & Materialization
# ---------------------------------------------------------------------------

def _is_plt_or_crt_stub(name: str, code: str) -> bool:
    """Detect PLT thunks, external thunks, and CRT boilerplate stubs that must be preserved verbatim."""
    if name in _CRT_STUB_NAMES or name.startswith(("__libc_", "_ITM_", "thunk_")):
        return True
    if name.endswith("@plt") or ".plt" in name:
        return True
    stripped = code.strip()
    if not stripped:
        return True
    # Pure PLT trampoline: `(*(code *)PTR_...)(...)` with <= 6 non-empty lines
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) <= 6 and any("PTR_" in ln and "(*(code *)" in ln for ln in lines):
        return True
    if "/* WARNING: Control flow encountered bad instruction data */" in stripped and len(lines) <= 8:
        return True
    return False


def parse_ghidra_c_file(text: str) -> list[FuncEntry]:
    """Parse a whole-file Ghidra export delimited by `// === <func_name> @ <hex_addr> ===` headers."""
    matches = list(FUNC_HEADER_RE.finditer(text))
    if not matches:
        return []
    preamble = text[: matches[0].start()]
    entries: list[FuncEntry] = []
    for i, m in enumerate(matches):
        block_start = m.start()
        body_start = m.end()
        block_end = matches[i + 1].start() if (i + 1 < len(matches)) else len(text)
        header_line = m.group(0)
        name = m.group("name").strip()
        addr = m.group("addr").strip()
        code = text[body_start:block_end].strip("\n")
        raw_block = text[block_start:block_end]
        entries.append(
            FuncEntry(
                name=name,
                addr=addr,
                header_line=header_line,
                code=code,
                raw_block=raw_block,
                is_stub=_is_plt_or_crt_stub(name, code),
                preamble=preamble if i == 0 else "",
                index=i,
            )
        )
    return entries


def materialize_c_file(
    entries: list[FuncEntry],
    results: dict[str, DecompileResult] | list[DecompileResult],
) -> str:
    """Reassemble a cleaned `.c` file preserving preamble, headers, stubs, and exact ordering."""
    if not entries:
        return ""
    res_map: dict[str, DecompileResult]
    if isinstance(results, list):
        res_map = {r.name: r for r in results}
    else:
        res_map = results

    chunks: list[str] = []
    if entries[0].preamble:
        chunks.append(entries[0].preamble)

    for idx, entry in enumerate(entries):
        res = res_map.get(entry.name)
        if res is None or res.status in ("skipped_stub", "fallback_ghidra"):
            body = entry.code.strip("\n")
        else:
            body = res.code.strip("\n")
        # Preserve trailing spacing between blocks cleanly
        block = f"{entry.header_line}\n{body}\n"
        if idx + 1 < len(entries):
            block += "\n"
        chunks.append(block)
    return "".join(chunks)


# ---------------------------------------------------------------------------
# 2. Call Graph & Bottom-Up Topological Ordering (with Tarjan SCC for cycles)
# ---------------------------------------------------------------------------

def build_call_graph(entries: list[FuncEntry]) -> dict[str, list[str]]:
    """Build directed internal call graph `caller -> [callees present in entries]` (deduped, ordered)."""
    known = {e.name for e in entries}
    graph: dict[str, list[str]] = {}
    for entry in entries:
        body = entry.code.split("{", 1)[1] if "{" in entry.code else entry.code
        seen: set[str] = set()
        callees: list[str] = []
        for m in _CALL_IDENT_RE.finditer(body):
            sym = m.group(1)
            if sym in known and sym != entry.name and sym not in _C_KEYWORDS and sym not in seen:
                seen.add(sym)
                callees.append(sym)
        # Also include direct FUN_* function-pointer references (e.g., callback registrations)
        for m in _FUN_IDENT_RE.finditer(body):
            sym = m.group(1)
            if sym in known and sym != entry.name and sym not in seen:
                seen.add(sym)
                callees.append(sym)
        graph[entry.name] = callees
    return graph


def topo_sort_bottom_up(entries: list[FuncEntry]) -> list[FuncEntry]:
    """Return `entries` ordered bottom-up (callees BEFORE callers), handling cycles via Tarjan SCC.

    If A calls B, B appears BEFORE A in the returned list.
    Mutual recursion / cycles are grouped into an SCC and ordered deterministically by original file index.
    """
    if not entries:
        return []
    entry_by_name = {e.name: e for e in entries}
    order_idx = {e.name: i for i, e in enumerate(entries)}
    graph = build_call_graph(entries)

    # Tarjan's strongly connected components algorithm emits SCCs in reverse topological order:
    # because edges point `caller -> callee`, an SCC containing a callee is popped BEFORE its caller!
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs_bottom_up: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in graph.get(v, []):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            comp.sort(key=lambda n: order_idx[n])
            sccs_bottom_up.append(comp)

    for e in entries:
        if e.name not in indices:
            strongconnect(e.name)

    ordered_names = [name for comp in sccs_bottom_up for name in comp]
    return [entry_by_name[n] for n in ordered_names]


# ---------------------------------------------------------------------------
# 3. Deterministic Static Callee Summarizer
# ---------------------------------------------------------------------------

def _extract_param_names(ghidra_code: str, func_name: str) -> list[str]:
    """Extract parameter names from the function definition header."""
    hdr_re = re.compile(rf"\b{re.escape(func_name)}\s*\(([^)]*)\)")
    m = hdr_re.search(ghidra_code)
    if not m:
        # Fallback: first parenthesized list before `{`
        head = ghidra_code.split("{", 1)[0]
        m = re.search(r"\(([^)]*)\)", head)
    if not m:
        return []
    raw = m.group(1).strip()
    if not raw or raw == "void":
        return []
    params: list[str] = []
    for part in raw.split(","):
        toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", part)
        if toks:
            params.append(toks[-1])
    return params


def summarize_callee_static(func_name: str, ghidra_code: str) -> str:
    """Fast deterministic 1-line static summary of what a `FUN_*` helper does.

    Designed for bottom-up context propagation without LLM cost or hallucination risk.
    """
    code = ghidra_code.strip()
    params = _extract_param_names(code, func_name)
    sig_head = f"{func_name}({', '.join(params)})"
    body = code.split("{", 1)[1] if "{" in code else code
    compact_body = re.sub(r"\s+", " ", body).strip()

    # Pattern 1: realloc / malloc / calloc wrapper (e.g. FUN_00101de0)
    for alloc_fn in ("realloc", "calloc", "malloc"):
        m_alloc = re.search(rf"\b{alloc_fn}\s*\(([^;]{{1,140}})\)", compact_body)
        if m_alloc:
            args_expr = re.sub(r"\s+", " ", m_alloc.group(1)).strip()
            # Balance parentheses in case of nested casts/arithmetic
            depth = 1
            cut = len(args_expr)
            for idx_ch, ch in enumerate(args_expr):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        cut = idx_ch
                        break
            args_expr = args_expr[:cut].strip()
            returns_alloc = bool(re.search(rf"\breturn\b[^;]*\b{alloc_fn}\s*\(", compact_body)) or (
                re.search(rf"([A-Za-z_]\w*)\s*=\s*(?:\([^)]*\)\s*)?{alloc_fn}\s*\(", compact_body) is not None
                and re.search(r"\breturn\b", compact_body) is not None
            )
            verb = "returns" if returns_alloc else "calls"
            return f"{sig_head}: {verb} {alloc_fn}({args_expr})"

    # Pattern 2: ioctl wrapper (captures exact ioctl command number!)
    m_ioctl = re.search(r"\bioctl\s*\(([^,]+),\s*([^,]+),\s*([^)]+)\)", compact_body)
    if m_ioctl:
        fd_e = m_ioctl.group(1).strip()
        cmd_e = m_ioctl.group(2).strip()
        arg_e = m_ioctl.group(3).strip()
        return f"{sig_head}: calls ioctl({fd_e}, {cmd_e}, {arg_e})"

    # Pattern 3: string / trailing-whitespace trimmer (e.g. FUN_00101d5c)
    has_strlen = bool(re.search(r"\bstrlen\s*\(", compact_body))
    has_isspace = bool(re.search(r"\b(?:isspace|__ctype_b_loc)\b|0x20|' '|0x9|0xa|0xd|'\\n'|'\\r'|'\\t'", compact_body))
    writes_nul = bool(re.search(r"=\s*(?:0|'\\0'|0x0)\s*;", compact_body))
    has_loop = bool(re.search(r"\b(?:while|for|do)\b", compact_body))
    if (has_strlen or has_loop) and has_isspace and writes_nul:
        if re.search(r"return\s+[^;]*\+\s*1\b", compact_body):
            return f"{sig_head}: trims trailing whitespace, returns len + 1 (includes NUL)"
        return f"{sig_head}: trims trailing whitespace and NUL-terminates string"

    # Pattern 4: sigaction / signal handler setup
    if re.search(r"\bsigaction\s*\(", compact_body):
        return f"{sig_head}: configures signal handler via sigaction()"

    # Pattern 5: direct return expression (short helper)
    ret_matches = re.findall(r"\breturn\s+([^;]{1,100});", compact_body)
    calls = [
        c
        for c in _CALL_IDENT_RE.findall(body)
        if c not in _C_KEYWORDS and c != func_name
    ]
    uniq_calls: list[str] = []
    for c in calls:
        if c not in uniq_calls:
            uniq_calls.append(c)
    dats = sorted(set(_DAT_IDENT_RE.findall(body)))

    parts: list[str] = []
    if uniq_calls:
        parts.append(f"calls {', '.join(uniq_calls[:5])}")
    if dats:
        parts.append(f"reads/writes {', '.join(dats[:3])}")
    if ret_matches:
        last_ret = re.sub(r"\s+", " ", ret_matches[-1]).strip()
        if len(last_ret) <= 64:
            parts.append(f"returns {last_ret}")
    if not parts:
        line_cnt = len([ln for ln in code.splitlines() if ln.strip()])
        parts.append(f"helper ({line_cnt} lines)")
    return f"{sig_head}: {'; '.join(parts)}"


# ---------------------------------------------------------------------------
# 4. Size-Based Routing Policy
# ---------------------------------------------------------------------------

def route_function_policy(
    ghidra_code: str,
    *,
    allow_large_conservative: bool = False,
    allow_v10_large_thinking: bool = False,
) -> RouteDecision:
    """Route a function by character size into thinking / conservative / fallback tiers.

    Default keeps backward-compatible `fallback_ghidra` above 10 KB; pass
    `allow_v10_large_thinking=True` (v10 models trained on 4–20 KB functions) to run bounded
    concise conservative thinking (`effort=0.25`, `max_tokens=12288`) up to 20 KB before fallback.
    """
    n = len(ghidra_code)
    if n < 1200:
        return RouteDecision(
            mode="thinking",
            effort=0.35,
            max_tokens=4096,
            direct_mode=False,
            conservative_mode=False,
            reason=f"small_func({n}B<1200)",
        )
    if n < 4000:
        return RouteDecision(
            mode="thinking",
            effort=0.50,
            max_tokens=6144,
            direct_mode=False,
            conservative_mode=False,
            reason=f"medium_func(1200<={n}B<4000)",
        )
    if n <= 10000:
        return RouteDecision(
            mode="conservative_thinking",
            effort=0.35,
            max_tokens=8192,
            direct_mode=False,
            conservative_mode=True,
            reason=f"large_func(4000<={n}B<=10000)",
        )
    if allow_v10_large_thinking and n <= 20000:
        return RouteDecision(
            mode="conservative_thinking",
            effort=0.25,
            max_tokens=12288,
            direct_mode=False,
            conservative_mode=True,
            reason=f"xlarge_v10_concise_thinking(10000<{n}B<=20000)",
        )
    if allow_large_conservative:
        return RouteDecision(
            mode="conservative_direct",
            effort=0.0,
            max_tokens=8192,
            direct_mode=True,
            conservative_mode=True,
            reason=f"xlarge_func_direct_conservative({n}B>10000)",
        )
    return RouteDecision(
        mode="fallback_ghidra",
        effort=0.0,
        max_tokens=0,
        direct_mode=True,
        conservative_mode=True,
        reason=f"xlarge_func_fallback({n}B>10000)",
    )

# ---------------------------------------------------------------------------
# 5. Sampler Adapter & Zero-Corruption Acceptance Gate
# ---------------------------------------------------------------------------

# Signature of pluggable sampler callback for testing or Tinker execution:
#   sampler_fn(messages, effort, max_tokens, direct_mode) -> (text, finished_cleanly, think_tokens, answer_tokens)
SamplerFn = Callable[
    [list[dict[str, str]], float, int, bool],
    tuple[str, bool, int, int],
]


def make_tinker_sampler_fn(
    sampling_client: Any,
    renderer: Any,
    tokenizer: Any,
    *,
    timeout_s: float = 300.0,
    max_retries: int = 3,
) -> SamplerFn:
    """Wrap a Tinker sampling client into a thread-safe `SamplerFn`."""
    client = resolve_client(sampling_client)
    stop_seqs = renderer.get_stop_sequences()
    decode_lock = threading.Lock()

    def _sample(
        messages: list[dict[str, str]],
        effort: float,
        max_tokens: int,
        direct_mode: bool,
    ) -> tuple[str, bool, int, int]:
        prompt = build_inkling_prompt(renderer, messages, effort=effort, direct_mode=direct_mode)
        sp = types.SamplingParams(max_tokens=max_tokens, temperature=0.0, stop=stop_seqs)
        sr = None
        for attempt in range(max_retries):
            try:
                sr = client.sample(prompt=prompt, num_samples=1, sampling_params=sp).result(timeout=timeout_s)
                break
            except Exception as e:
                wait = min(15.0, 2.0 * (attempt + 1))
                print(
                    f"  [firmware_retry] attempt={attempt+1}/{max_retries} err={type(e).__name__}: {str(e)[:120]} (sleep {wait}s)",
                    flush=True,
                )
                time.sleep(wait)
        if sr is None or not sr.sequences:
            return "", False, 0, 0
        toks = list(sr.sequences[0].tokens)
        with decode_lock:
            return decode_inkling_with_meta(renderer, tokenizer, toks, direct_mode=direct_mode)

    return _sample


def decompile_function(
    entry: FuncEntry,
    sampler_fn: SamplerFn,
    *,
    callee_summaries: Optional[dict[str, str]] = None,
    arch: str = "aarch64",
    allow_large_conservative: bool = False,
    allow_v10_large_thinking: bool = False,
    retry_conservative_on_unfinished: bool = False,
    strict_constants: bool = True,
) -> DecompileResult:
    t0 = time.perf_counter()
    static_summary = summarize_callee_static(entry.name, entry.code)

    if entry.is_stub:
        return DecompileResult(
            name=entry.name,
            addr=entry.addr,
            status="skipped_stub",
            reason="plt_or_crt_stub",
            code=entry.code,
            route_mode="skip_stub",
            latency_s=round(time.perf_counter() - t0, 4),
            callee_summary=static_summary,
        )

    route = route_function_policy(
        entry.code,
        allow_large_conservative=allow_large_conservative,
        allow_v10_large_thinking=allow_v10_large_thinking,
    )
    if route.mode == "fallback_ghidra":
        return DecompileResult(
            name=entry.name,
            addr=entry.addr,
            status="fallback_ghidra",
            reason=route.reason,
            code=entry.code,
            route_mode=route.mode,
            latency_s=round(time.perf_counter() - t0, 4),
            callee_summary=static_summary,
        )

    used_cs = sorted(callee_summaries.keys()) if callee_summaries else []
    msgs = build_cleanup_messages(
        entry.code,
        target_signature=None,
        arch=arch,
        target_func_name=entry.name,
        callee_summaries=callee_summaries or None,
        firmware_mode=True,
        conservative_mode=route.conservative_mode,
    )

    text, finished_cleanly, think_toks, ans_toks = sampler_fn(
        msgs, route.effort, route.max_tokens, route.direct_mode
    )
    total_toks = think_toks + ans_toks

    # Gate 1: NEVER accept unfinished / budget-forced thinking trajectories!
    if not finished_cleanly:
        if retry_conservative_on_unfinished and not route.direct_mode:
            retry_msgs = build_cleanup_messages(
                entry.code,
                target_signature=None,
                arch=arch,
                target_func_name=entry.name,
                callee_summaries=callee_summaries or None,
                firmware_mode=True,
                conservative_mode=True,
            )
            r_text, r_clean, r_think, r_ans = sampler_fn(
                retry_msgs, 0.0, min(route.max_tokens, 6144), True
            )
            total_toks += r_think + r_ans
            ans_toks += r_ans
            if r_clean and r_text.strip():
                text = r_text
                finished_cleanly = True
        if not finished_cleanly:
            return DecompileResult(
                name=entry.name,
                addr=entry.addr,
                status="fallback_ghidra",
                reason="unfinished_thinking",
                code=entry.code,
                route_mode=route.mode,
                violations=["hard:UNFINISHED_THINKING:thinking did not emit <|content_text|> cleanly"],
                think_tokens=think_toks,
                answer_tokens=ans_toks,
                tokens=total_toks,
                latency_s=round(time.perf_counter() - t0, 4),
                callee_summary=static_summary,
                used_callee_summaries=used_cs,
            )

    cand_code = extract_c_code(text, target_name=entry.name)
    if not cand_code.strip() or is_truncated_c(cand_code):
        reason = "empty_output" if not cand_code.strip() else "truncated_output"
        return DecompileResult(
            name=entry.name,
            addr=entry.addr,
            status="fallback_ghidra",
            reason=reason,
            code=entry.code,
            route_mode=route.mode,
            violations=[f"hard:{reason.upper()}:candidate code empty or truncated"],
            think_tokens=think_toks,
            answer_tokens=ans_toks,
            tokens=total_toks,
            latency_s=round(time.perf_counter() - t0, 4),
            callee_summary=static_summary,
            used_callee_summaries=used_cs,
        )

    # Gate 2: Semantic fidelity gate (ANY hard violation immediately rejects to raw Ghidra!)
    report = run_fidelity_gate(cand_code, entry.code, strict_constants=strict_constants)
    violations = [
        f"{v.severity}:{v.code}:{v.detail}"
        for v in (*report.hard_violations, *report.soft_violations)
    ]
    if (not report.passed) or len(report.hard_violations) > 0:
        return DecompileResult(
            name=entry.name,
            addr=entry.addr,
            status="fallback_ghidra",
            reason="fidelity_gate_rejected",
            code=entry.code,
            route_mode=route.mode,
            violations=violations,
            think_tokens=think_toks,
            answer_tokens=ans_toks,
            tokens=total_toks,
            latency_s=round(time.perf_counter() - t0, 4),
            callee_summary=static_summary,
            used_callee_summaries=used_cs,
        )

    return DecompileResult(
        name=entry.name,
        addr=entry.addr,
        status="accepted",
        reason="passed_fidelity_gate",
        code=cand_code,
        route_mode=route.mode,
        violations=violations,
        think_tokens=think_toks,
        answer_tokens=ans_toks,
        tokens=total_toks,
        latency_s=round(time.perf_counter() - t0, 4),
        callee_summary=static_summary,
        used_callee_summaries=used_cs,
    )


# ---------------------------------------------------------------------------
# 6. Whole-File Orchestration (Bottom-Up Waves + Manifest + Oracle Dir)
# ---------------------------------------------------------------------------

def _compute_bottom_up_waves(
    ordered_entries: list[FuncEntry],
    call_graph: dict[str, list[str]],
) -> list[list[FuncEntry]]:
    """Group bottom-up sorted entries into parallel waves where all callees live in strictly earlier waves."""
    name_to_wave: dict[str, int] = {}
    waves: list[list[FuncEntry]] = []
    for entry in ordered_entries:
        callees = call_graph.get(entry.name, [])
        w = 0
        for c in callees:
            if c in name_to_wave:
                w = max(w, name_to_wave[c] + 1)
        name_to_wave[entry.name] = w
        while len(waves) <= w:
            waves.append([])
        waves[w].append(entry)
    return waves


def decompile_c_file(
    input_text: str,
    sampler_fn: SamplerFn,
    *,
    source_name: str = "<memory>",
    arch: str = "aarch64",
    workers: int = 8,
    allow_large_conservative: bool = False,
    allow_v10_large_thinking: bool = False,
    retry_conservative_on_unfinished: bool = False,
    strict_constants: bool = True,
) -> tuple[str, dict[str, Any]]:
    t0 = time.perf_counter()
    entries = parse_ghidra_c_file(input_text)
    if not entries:
        return input_text, {
            "source": source_name,
            "n_functions": 0,
            "n_accepted": 0,
            "n_fallback": 0,
            "n_skipped_stub": 0,
            "wall_s": round(time.perf_counter() - t0, 4),
            "functions": [],
        }

    call_graph = build_call_graph(entries)
    ordered = topo_sort_bottom_up(entries)
    waves = _compute_bottom_up_waves(ordered, call_graph)

    # Pre-seed static summaries for every entry (so even cyclic callees have summaries)
    summaries_by_name: dict[str, str] = {
        e.name: summarize_callee_static(e.name, e.code) for e in entries
    }
    results_by_name: dict[str, DecompileResult] = {}

    max_workers = max(1, int(workers))
    for wave in waves:
        if max_workers == 1 or len(wave) == 1:
            for e in wave:
                cs = {
                    c: summaries_by_name[c]
                    for c in call_graph.get(e.name, [])
                    if c in summaries_by_name
                }
                res = decompile_function(
                    e,
                    sampler_fn,
                    callee_summaries=cs,
                    arch=arch,
                    allow_large_conservative=allow_large_conservative,
                    allow_v10_large_thinking=allow_v10_large_thinking,
                    retry_conservative_on_unfinished=retry_conservative_on_unfinished,
                    strict_constants=strict_constants,
                )
                results_by_name[e.name] = res
                if res.callee_summary:
                    summaries_by_name[e.name] = res.callee_summary
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(wave))) as ex:
                fut_map = {}
                for e in wave:
                    cs = {
                        c: summaries_by_name[c]
                        for c in call_graph.get(e.name, [])
                        if c in summaries_by_name
                    }
                    fut = ex.submit(
                        decompile_function,
                        e,
                        sampler_fn,
                        callee_summaries=cs,
                        arch=arch,
                        allow_large_conservative=allow_large_conservative,
                        allow_v10_large_thinking=allow_v10_large_thinking,
                        retry_conservative_on_unfinished=retry_conservative_on_unfinished,
                        strict_constants=strict_constants,
                    )
                    fut_map[fut] = e
                for fut in as_completed(fut_map):
                    e = fut_map[fut]
                    res = fut.result()
                    results_by_name[e.name] = res
                    if res.callee_summary:
                        summaries_by_name[e.name] = res.callee_summary

    cleaned_text = materialize_c_file(entries, results_by_name)
    ordered_results = [results_by_name[e.name] for e in entries]

    n_acc = sum(1 for r in ordered_results if r.status == "accepted")
    n_fb = sum(1 for r in ordered_results if r.status == "fallback_ghidra")
    n_stub = sum(1 for r in ordered_results if r.status == "skipped_stub")
    total_toks = sum(r.tokens for r in ordered_results)

    manifest: dict[str, Any] = {
        "source": source_name,
        "arch": arch,
        "n_functions": len(ordered_results),
        "n_accepted": n_acc,
        "n_fallback": n_fb,
        "n_skipped_stub": n_stub,
        "accept_rate_pct": round(100.0 * n_acc / max(n_acc + n_fb, 1), 2),
        "total_tokens": total_toks,
        "wall_s": round(time.perf_counter() - t0, 3),
        "topo_order": [e.name for e in ordered],
        "functions": [
            {
                **{k: v for k, v in asdict(r).items() if k != "code"},
                "ghidra_chars": len(e.code),
                "output_chars": len(r.code),
            }
            for e, r in zip(entries, ordered_results)
        ],
    }
    return cleaned_text, manifest


def process_path(
    input_path: Path,
    output_path: Path,
    sampler_fn: SamplerFn,
    *,
    arch: str = "aarch64",
    workers: int = 8,
    allow_large_conservative: bool = False,
    allow_v10_large_thinking: bool = False,
    retry_conservative_on_unfinished: bool = False,
    strict_constants: bool = True,
    keep_ghidra_oracle_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Process either a single `.c` file or a directory tree of `.c` files."""
    if input_path.is_file():
        files = [(input_path, output_path)]
    elif input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        files = [
            (p, output_path / p.relative_to(input_path))
            for p in sorted(input_path.rglob("*.c"))
        ]
    else:
        raise FileNotFoundError(f"Input path not found: {input_path}")

    all_manifests: list[dict[str, Any]] = []
    for src_file, dst_file in files:
        raw_text = src_file.read_text(encoding="utf-8", errors="replace")
        cleaned_text, manifest = decompile_c_file(
            raw_text,
            sampler_fn,
            source_name=str(src_file),
            arch=arch,
            workers=workers,
            allow_large_conservative=allow_large_conservative,
            allow_v10_large_thinking=allow_v10_large_thinking,
            retry_conservative_on_unfinished=retry_conservative_on_unfinished,
            strict_constants=strict_constants,
        )
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_text(cleaned_text, encoding="utf-8")

        manifest_path = dst_file.with_name(f"{dst_file.name}.rosetta_manifest.json")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if keep_ghidra_oracle_dir is not None:
            rel = src_file.relative_to(input_path) if input_path.is_dir() else Path(src_file.name)
            oracle_dst = keep_ghidra_oracle_dir / rel
            oracle_dst.parent.mkdir(parents=True, exist_ok=True)
            oracle_dst.write_text(raw_text, encoding="utf-8")

        all_manifests.append(manifest)

    total_funcs = sum(m["n_functions"] for m in all_manifests)
    total_acc = sum(m["n_accepted"] for m in all_manifests)
    total_fb = sum(m["n_fallback"] for m in all_manifests)
    total_stub = sum(m["n_skipped_stub"] for m in all_manifests)
    return {
        "n_files": len(all_manifests),
        "n_functions": total_funcs,
        "n_accepted": total_acc,
        "n_fallback": total_fb,
        "n_skipped_stub": total_stub,
        "accept_rate_pct": round(100.0 * total_acc / max(total_acc + total_fb, 1), 2),
        "files": all_manifests,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Production whole-file firmware decompiler with bottom-up callee context and zero-corruption fidelity gate"
    )
    ap.add_argument("--input", type=str, required=True, help="Input Ghidra .c file or directory tree")
    ap.add_argument("--output", type=str, required=True, help="Output cleaned .c file or directory tree")
    ap.add_argument("--checkpoint", type=str, default=V10_SMALL_SOTA_SAMPLER, help="Tinker sampler checkpoint path (empty = base paid model)")
    ap.add_argument("--base_model", type=str, default=PAID_SMALL_MODEL_ID or DEFAULT_PAID_MODEL_ID, help="Base Tinker model ID when --checkpoint is empty")
    ap.add_argument("--arch", type=str, default="aarch64", help="Target ISA (default: aarch64)")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent sampling workers per call-graph wave")
    ap.add_argument("--timeout_s", type=float, default=300.0, help="Per-function Tinker sampling timeout in seconds")
    ap.add_argument("--allow_large_conservative", action="store_true", help="Run direct conservative cleanup on >10KB functions (still gated by fidelity check)")
    ap.add_argument("--allow_v10_large_thinking", action="store_true", help="Run bounded concise thinking (effort=0.25, max_tokens=12288) on 10-20KB functions (v10 mode)")
    ap.add_argument("--retry_conservative_on_unfinished", action="store_true", help="Retry once in direct conservative mode if thinking does not finish cleanly")
    ap.add_argument("--no_strict_constants", action="store_true", help="Relax strict constant preservation in fidelity gate")
    ap.add_argument("--keep_ghidra_oracle_dir", type=str, default="", help="Optional directory to mirror raw Ghidra reference .c files side by side")
    ap.add_argument("--report_json", type=str, default="", help="Optional path to write aggregate telemetry JSON report")
    args = ap.parse_args()

    if tinker is None or get_tokenizer is None:
        raise RuntimeError("Tinker SDK and tinker_cookbook are required for CLI inference.")

    ensure_tinker_key()
    tok_hf = "thinkingmachines/Inkling-2-Small" if "Inkling-2-Small" in (args.base_model or "") else BASE_HF_ID
    if args.checkpoint:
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
    sampling_client = get_sampling_client(sc, base_model=args.base_model, model_path=args.checkpoint)
    sampler_fn = make_tinker_sampler_fn(
        sampling_client, renderer, tokenizer, timeout_s=args.timeout_s
    )

    oracle_dir = Path(args.keep_ghidra_oracle_dir) if args.keep_ghidra_oracle_dir else None
    report = process_path(
        Path(args.input),
        Path(args.output),
        sampler_fn,
        arch=args.arch,
        workers=args.workers,
        allow_large_conservative=args.allow_large_conservative,
        allow_v10_large_thinking=args.allow_v10_large_thinking,
        retry_conservative_on_unfinished=args.retry_conservative_on_unfinished,
        strict_constants=not args.no_strict_constants,
        keep_ghidra_oracle_dir=oracle_dir,
    )
    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "files"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

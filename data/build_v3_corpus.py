"""Leak-free v3 RL training & dev corpus builder with 5-layer anti-leakage gate.

Resumable multi-stage pipeline:
  --stage mine    : Mine & stratify candidate base functions across Slices A/B1/B2/C/D,
                    enforce Anti-Leakage Layers 1-3 against ALL eval_*.jsonl, and
                    validate under clang -fsanitize=address,undefined.
  --stage fuzz    : Run offline libFuzzer + dense ASan sweep once per unique base_id to
                    attach disjoint corpus_train_hex & corpus_eval_hex (preserving
                    crash_inputs_hex for crash_parity bases).
  --stage ghidra  : Batch-compile (x86_64 O0/O1/O2/O3 + aarch64 slice, with ~25%
                    -fstack-protector-strong and fortified -D_FORTIFY_SOURCE=2 mix)
                    and decompile via Ghidra 12.2 headless.
  --stage merge   : Enforce Anti-Leakage Layer 4 (normalized ghidra_pseudo SHA-256),
                    preserve balanced O0/O1/O2/O3 (~25% each, NO cross-opt dedup loss!),
                    carve strictly base_id-disjoint dev_rl_v3.jsonl (~120-160 rows),
                    and write train_rl_v3.jsonl + dev_rl_v3.jsonl + v3_leakage_audit.json.
  --stage all     : Run mine -> fuzz -> ghidra -> merge end-to-end.

Supports --dry_run and --limit N for fast verification without touching datasets_built/.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT_PATH not in sys.path:
    sys.path.insert(0, _REPO_ROOT_PATH)

import pyarrow.parquet as pq
import zstandard

from data.synth_algo_v3_gen import (
    COMMON_C_HEADERS,
    generate_synth_algo_v3,
    jaccard_sim,
    token_shingles,
)
from decomp_verify.ast_audit import FORBIDDEN_CALLS, SAFE_LIBC_CALLEES, rename_function_in_source
from decomp_verify.fuzzer import fuzz_reference_corpus
from decomp_verify.harness import OUTCOME_CRASH, OUTCOME_OK, compile_and_run_single, generate_seeded_inputs
from decomp_verify.sandbox import cleanup_workdir, make_workdir
from decomp_verify.signatures import parse_c_signature

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "data_cache"
DS_DIR = REPO_ROOT / "datasets_built"

GHIDRA_100K_PARQUET = CACHE_DIR / "decompile-ghidra-100k" / "data" / "train-00000-of-00001.parquet"
EXEBENCH_REAL_TAR = CACHE_DIR / "exebench" / "train_real_simple_io.tar.gz"
EXEBENCH_RICH_TAR = CACHE_DIR / "exebench" / "train_synth_rich_io.tar.gz"
V2_CEGAR_JSONL = DS_DIR / "train_rl_v2_cegar.jsonl"

DEFAULT_WORK_DIR = CACHE_DIR / "v3_build_state"

# Disallowed I/O & non-deterministic symbols for mined standalone functions
MINED_IO_OR_NONDET = frozenset({
    "printf", "fprintf", "vprintf", "vfprintf", "puts", "fputs", "putchar", "putc", "fputc",
    "scanf", "fscanf", "sscanf_s", "getchar", "getc", "fgetc", "gets", "fgets", "perror",
    "stdout", "stderr", "stdin", "rand", "srand", "random", "srandom", "drand48",
    "time", "clock", "gettimeofday", "clock_gettime", "sleep", "usleep", "nanosleep",
    "assert", "setjmp", "sigsetjmp", "asm", "__asm__", "__asm",
})

_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
_C_CONTROL_KW = frozenset({
    "if", "for", "while", "switch", "return", "sizeof", "typeof", "__typeof__",
    "defined", "alignof", "_Alignof", "static_assert", "_Static_assert",
})

_MATH_RE = re.compile(
    r"\b(?:fabs|fabsf|sqrt|sqrtf|pow|powf|floor|floorf|ceil|ceilf|round|roundf|"
    r"trunc|truncf|fmod|fmodf|fmax|fmaxf|fmin|fminf|hypot|sin|cos|tan|exp|log|log2|log10)\s*\("
)
_STRING_RE = re.compile(
    r"\b(?:strlen|strnlen|strcmp|strncmp|strcpy|strncpy|strcat|strncat|strchr|strrchr|"
    r"strstr|strspn|strcspn|memcpy|memmove|memset|memcmp|memchr|sprintf|snprintf|"
    r"strtol|strtoul|strtod|strtof|atoi|atol|isalpha|isdigit|isalnum|isspace|isupper|islower|tolower|toupper)\s*\("
)
_MALLOC_RE = re.compile(r"\b(?:malloc|calloc|realloc|free)\s*\(")
_QSORT_RE = re.compile(r"\bqsort\s*\(")
_DAT_RE = re.compile(r"\bDAT_[0-9a-fA-F]+\b")


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(rows)} rows -> {path}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def normalize_ws(code: str) -> str:
    return re.sub(r"\s+", " ", (code or "").strip())


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def normalize_repo_keys(repo: str) -> set[str]:
    """Extract canonical owner/repo and project keys across ExeBench and github2025 formats."""
    if not repo:
        return set()
    r = repo.strip().lower()
    if not r or r in ("humaneval", "mbpp", "github2025"):
        return set()
    keys = {r}
    # github2025 uses 'owner[p]repo/path/to/file.c'
    if "[p]" in r:
        lhs, rhs = r.split("[p]", 1)
        proj = rhs.split("/", 1)[0]
        if lhs and proj:
            keys.add(f"{lhs}/{proj}")
            keys.add(proj)
    parts = [p for p in r.split("/") if p]
    if len(parts) >= 2:
        keys.add(f"{parts[0]}/{parts[1]}")
    return keys


def _neutralize_ghidra_pseudo(gp: str, func_name: str = "") -> str:
    """Normalize whitespace and target function name in Ghidra pseudo-C for Layer-4 dedup."""
    s = gp or ""
    if func_name and func_name != "func0":
        s = re.sub(rf"\b{re.escape(func_name)}\b", "func0", s)
    return normalize_ws(s)


# =============================================================================
# 5-Layer Anti-Leakage Gate (runs AUTOMATICALLY against ALL eval_*.jsonl)
# =============================================================================
class AntiLeakageGate:
    """Strict 5-layer anti-leakage gate against all frozen eval_*.jsonl splits."""

    def __init__(self, eval_dir: Path = DS_DIR, shingle_threshold: float = 0.70) -> None:
        self.eval_dir = eval_dir
        self.shingle_threshold = shingle_threshold
        self.eval_files = sorted(eval_dir.glob("eval_*.jsonl"))

        self.eval_exact_hashes: set[str] = set()
        self.eval_ws_hashes: set[str] = set()
        self.eval_repos: set[str] = set()
        self.eval_ghidra_hashes: set[str] = set()

        # Unique eval shingle sets + inverted index for fast O(1) candidate filtering
        self.eval_shingle_meta: list[tuple[str, set[tuple[str, ...]]]] = []
        self._inv_index: dict[tuple[str, ...], list[int]] = defaultdict(list)

        self._load_eval_splits()

    def _load_eval_splits(self) -> None:
        seen_shingle_norm: set[str] = set()
        for ef in self.eval_files:
            is_repo_eval = ef.name in (
                "eval_exebench_test.jsonl",
                "eval_github2025.jsonl",
                "eval_arm64_cross_isa.jsonl",
                "eval_realworld_cve.jsonl",
            )
            for row in load_jsonl(ef):
                rc = (row.get("ref_code") or "").strip()
                fname = (row.get("func_name") or row.get("orig_func_name") or "").strip()
                if rc:
                    self.eval_exact_hashes.add(sha256_str(rc))
                    ws = normalize_ws(rc)
                    self.eval_ws_hashes.add(sha256_str(ws))
                    if fname and fname != "func0":
                        rc_n = rename_function_in_source(rc, fname, "func0").strip()
                        self.eval_exact_hashes.add(sha256_str(rc_n))
                        self.eval_ws_hashes.add(sha256_str(normalize_ws(rc_n)))

                    if ws not in seen_shingle_norm:
                        seen_shingle_norm.add(ws)
                        sh = token_shingles(rc, k=5, normalize_literals=False)
                        if sh:
                            idx = len(self.eval_shingle_meta)
                            self.eval_shingle_meta.append((f"{ef.name}:{row.get('base_id', row.get('task_id', idx))}", sh))
                            for g in sh:
                                self._inv_index[g].append(idx)

                if is_repo_eval and row.get("source_repo"):
                    self.eval_repos.update(normalize_repo_keys(str(row["source_repo"])))

                gp = (row.get("ghidra_pseudo") or "").strip()
                if gp:
                    self.eval_ghidra_hashes.add(sha256_str(normalize_ws(gp)))
                    self.eval_ghidra_hashes.add(sha256_str(_neutralize_ghidra_pseudo(gp, fname)))

    def max_shingle_jaccard(self, ref_code: str) -> tuple[float, str]:
        sh = token_shingles(ref_code, k=5, normalize_literals=False)
        if not sh:
            return 0.0, ""
        cand_counts: Counter[int] = Counter()
        for g in sh:
            hits = self._inv_index.get(g)
            if hits:
                for idx in hits:
                    cand_counts[idx] += 1
        best_j = 0.0
        best_id = ""
        n_a = len(sh)
        for idx, inter in cand_counts.items():
            eid, esh = self.eval_shingle_meta[idx]
            j = inter / (n_a + len(esh) - inter)
            if j > best_j:
                best_j = j
                best_id = eid
        return best_j, best_id

    def check_base(
        self,
        ref_code: str,
        orig_func_name: str = "",
        source_repo: str = "",
    ) -> tuple[bool, str]:
        """Run Layers 1, 2, 3 on a base function before compilation/decompilation."""
        rc = (ref_code or "").strip()
        if not rc:
            return False, "empty_code"

        # Layer 1: Exact & ws-normalized SHA-256 (original + func0-neutralized)
        if sha256_str(rc) in self.eval_exact_hashes or sha256_str(normalize_ws(rc)) in self.eval_ws_hashes:
            return False, "layer1_exact_ref"
        if orig_func_name and orig_func_name != "func0":
            rc_n = rename_function_in_source(rc, orig_func_name, "func0").strip()
            if sha256_str(rc_n) in self.eval_exact_hashes or sha256_str(normalize_ws(rc_n)) in self.eval_ws_hashes:
                return False, "layer1_neutral_ref"

        # Layer 3: Repository exclusion (fast O(1) before shingles)
        if source_repo:
            rkeys = normalize_repo_keys(source_repo)
            if rkeys & self.eval_repos:
                return False, "layer3_repo_overlap"

        # Layer 2: 5-gram identifier-stripped token shingle Jaccard >= 0.70
        best_j, best_id = self.max_shingle_jaccard(rc)
        if best_j >= self.shingle_threshold:
            return False, f"layer2_shingle_{best_j:.3f}_{best_id}"

        return True, "ok"

    def check_ghidra_row(self, row: dict[str, Any]) -> tuple[bool, str]:
        """Run Layers 1-4 on a post-Ghidra row."""
        ok, reason = self.check_base(
            row.get("ref_code", ""),
            orig_func_name=row.get("orig_func_name", row.get("func_name", "")),
            source_repo=row.get("source_repo", ""),
        )
        if not ok:
            return False, reason

        gp = (row.get("ghidra_pseudo") or "").strip()
        if gp:
            if sha256_str(normalize_ws(gp)) in self.eval_ghidra_hashes:
                return False, "layer4_ghidra_exact"
            fn = row.get("func_name", "func0")
            if sha256_str(_neutralize_ghidra_pseudo(gp, fn)) in self.eval_ghidra_hashes:
                return False, "layer4_ghidra_neutral"
        return True, "ok"

    def audit_final_splits(
        self,
        train_rows: list[dict[str, Any]],
        dev_rows: list[dict[str, Any]],
        audit_path: Path | None = None,
    ) -> dict[str, Any]:
        """Layer 5: Run full 4-layer verification on final train + dev splits and write audit JSON."""
        exact_overlap = 0
        shingle_overlap_ge_070 = 0
        repo_overlap = 0
        ghidra_overlap = 0
        max_jaccard_seen = 0.0

        checked_bases: dict[str, tuple[float, bool, bool]] = {}
        for split_rows in (train_rows, dev_rows):
            for row in split_rows:
                rc = (row.get("ref_code") or "").strip()
                fn = row.get("orig_func_name", row.get("func_name", ""))
                repo = row.get("source_repo", "")
                bid = row.get("base_id", sha256_str(rc)[:16])

                if bid not in checked_bases:
                    is_ex = (
                        sha256_str(rc) in self.eval_exact_hashes
                        or sha256_str(normalize_ws(rc)) in self.eval_ws_hashes
                    )
                    if not is_ex and fn and fn != "func0":
                        rc_n = rename_function_in_source(rc, fn, "func0").strip()
                        is_ex = (
                            sha256_str(rc_n) in self.eval_exact_hashes
                            or sha256_str(normalize_ws(rc_n)) in self.eval_ws_hashes
                        )
                    is_repo = bool(repo and (normalize_repo_keys(repo) & self.eval_repos))
                    jac, _ = self.max_shingle_jaccard(rc)
                    checked_bases[bid] = (jac, is_ex, is_repo)
                else:
                    jac, is_ex, is_repo = checked_bases[bid]

                if jac > max_jaccard_seen:
                    max_jaccard_seen = jac
                if is_ex:
                    exact_overlap += 1
                if jac >= self.shingle_threshold:
                    shingle_overlap_ge_070 += 1
                if is_repo:
                    repo_overlap += 1

                gp = (row.get("ghidra_pseudo") or "").strip()
                if gp:
                    if (
                        sha256_str(normalize_ws(gp)) in self.eval_ghidra_hashes
                        or sha256_str(_neutralize_ghidra_pseudo(gp, row.get("func_name", "func0"))) in self.eval_ghidra_hashes
                    ):
                        ghidra_overlap += 1

        train_bases = {r["base_id"] for r in train_rows}
        dev_bases = {r["base_id"] for r in dev_rows}
        train_dev_base_overlap = len(train_bases & dev_bases)

        train_code_h = {sha256_str(normalize_ws(r["ref_code"])) for r in train_rows}
        dev_code_h = {sha256_str(normalize_ws(r["ref_code"])) for r in dev_rows}
        train_dev_code_overlap = len(train_code_h & dev_code_h)

        audit = {
            "eval_files_checked": [p.name for p in self.eval_files],
            "eval_unique_shingle_funcs": len(self.eval_shingle_meta),
            "eval_repos_blocked": len(self.eval_repos),
            "eval_ghidra_hashes_blocked": len(self.eval_ghidra_hashes),
            "train_rows": len(train_rows),
            "train_unique_bases": len(train_bases),
            "dev_rows": len(dev_rows),
            "dev_unique_bases": len(dev_bases),
            "exact_overlap": exact_overlap,
            "shingle_overlap_ge_070": shingle_overlap_ge_070,
            "max_shingle_jaccard_seen": round(max_jaccard_seen, 4),
            "repo_overlap": repo_overlap,
            "ghidra_overlap": ghidra_overlap,
            "train_dev_base_id_overlap": train_dev_base_overlap,
            "train_dev_code_overlap": train_dev_code_overlap,
            "train_opt_counts": dict(Counter(r.get("opt", "?") for r in train_rows)),
            "train_arch_counts": dict(Counter(r.get("arch", "x86_64") for r in train_rows)),
            "train_slice_counts": dict(Counter(r.get("source_slice", "?") for r in train_rows)),
            "dev_opt_counts": dict(Counter(r.get("opt", "?") for r in dev_rows)),
            "dev_arch_counts": dict(Counter(r.get("arch", "x86_64") for r in dev_rows)),
            "dev_slice_counts": dict(Counter(r.get("source_slice", "?") for r in dev_rows)),
        }
        if audit_path is not None:
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
            print(f"Wrote leakage audit -> {audit_path}")

        assert exact_overlap == 0, f"Leakage failure: exact_overlap={exact_overlap}"
        assert shingle_overlap_ge_070 == 0, f"Leakage failure: shingle_overlap_ge_070={shingle_overlap_ge_070}"
        assert repo_overlap == 0, f"Leakage failure: repo_overlap={repo_overlap}"
        assert ghidra_overlap == 0, f"Leakage failure: ghidra_overlap={ghidra_overlap}"
        assert train_dev_base_overlap == 0, f"Split leakage: train_dev_base_id_overlap={train_dev_base_overlap}"
        assert train_dev_code_overlap == 0, f"Split leakage: train_dev_code_overlap={train_dev_code_overlap}"
        return audit


# =============================================================================
# Pre-filter, Stratification Tags & ASan/UBSan Validation
# =============================================================================
def _clean_exebench_deps(real_deps: str) -> str:
    if not real_deps or real_deps == "None":
        return ""
    lines: list[str] = []
    for ln in real_deps.splitlines():
        s = ln.strip()
        if not s or s.startswith("# 1 ") or s.startswith("# "):
            continue
        if s.startswith("#include"):
            if any(bad in s for bad in ('"', "sys/", "unistd", "fcntl", "pthread", "linux/")):
                continue
            lines.append(s)
        elif s.startswith("#define") and len(s) < 120:
            lines.append(s)
    return "\n".join(lines[:20])


def _is_standalone_safe_mined(code: str, fname: str, allow_external_deps: bool = False) -> bool:
    """Fast static pre-filter rejecting main, I/O, non-determinism, and unknown external calls."""
    if not code or not fname or fname == "main":
        return False
    if len(code) > 3200:
        return False
    loc = len([ln for ln in code.splitlines() if ln.strip()])
    if loc < 5 or loc > 95:
        return False
    if "{" not in code or "}" not in code:
        return False
    body = code[code.find("{") + 1 :]
    for bad in MINED_IO_OR_NONDET:
        if re.search(rf"\b{re.escape(bad)}\b", body):
            return False
    for fc in FORBIDDEN_CALLS:
        if re.search(rf"\b{re.escape(fc)}\s*\(", body):
            return False
    if not allow_external_deps:
        # Reject functions calling undefined external helpers (dramatically speeds up clang validation!)
        for m in _CALL_RE.finditer(body):
            callee = m.group(1)
            if callee == fname or callee in _C_CONTROL_KW or callee in SAFE_LIBC_CALLEES:
                continue
            return False
    return True


def _tag_function_buckets(code: str, sig: Any, fname: str) -> list[str]:
    """Classify a function into stratified capability buckets."""
    tags: list[str] = []
    if sig.return_kind.value == "void":
        tags.append("void")
    if sig.return_kind.value == "cstr" or any(p.kind.value == "cstr" for p in sig.params):
        tags.append("char*")
    if sig.return_base_type in ("bool", "_Bool") or any(p.base_type in ("bool", "_Bool") for p in sig.params):
        tags.append("bool")
    if sig.return_base_type in ("float", "double") or any(p.base_type in ("float", "double") for p in sig.params):
        tags.append("float_double")
    if _MATH_RE.search(code):
        tags.append("math.h")
    if _STRING_RE.search(code):
        tags.append("string.h")
    if _MALLOC_RE.search(code):
        tags.append("malloc")
    if _QSORT_RE.search(code):
        tags.append("qsort")
    if sum(1 for p in sig.params if p.is_pointer) >= 2:
        tags.append("multi_ptr")
    if any(p.kind.value in ("struct_ptr", "struct_val") for p in sig.params):
        tags.append("struct")
    if sig.return_kind.value in ("scalar_array", "cstr_array") or any(
        p.kind.value in ("out_array_ptr", "out_cstr_array_ptr", "grid_2d", "cstr_array") for p in sig.params
    ):
        tags.append("rich_io")
    body = code[code.find("{") + 1 :] if "{" in code else ""
    if fname and re.search(rf"\b{re.escape(fname)}\s*\(", body):
        tags.append("recursion")
    if not tags:
        tags.append("general")
    return tags


def _stratified_select(
    pool: list[dict[str, Any]],
    bucket_order: list[str],
    target_n: int,
    seed: int = 20261203,
) -> list[dict[str, Any]]:
    """Round-robin stratified selection across capability buckets (prioritizing rarer buckets)."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = {b: [] for b in bucket_order}
    overflow: list[dict[str, Any]] = []
    for item in pool:
        tags = item.get("tags", [])
        placed = False
        for b in bucket_order:
            if b in tags:
                buckets[b].append(item)
                placed = True
        if not placed:
            overflow.append(item)
    for b in bucket_order:
        rng.shuffle(buckets[b])
    rng.shuffle(overflow)

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # Sort buckets rarest-first for round-robin priority
    ordered_b = sorted(bucket_order, key=lambda b: len(buckets[b]))
    ptrs = {b: 0 for b in ordered_b}
    while len(selected) < target_n:
        progressed = False
        for b in ordered_b:
            lst = buckets[b]
            while ptrs[b] < len(lst):
                cand = lst[ptrs[b]]
                ptrs[b] += 1
                bid = cand["base_id"]
                if bid not in seen_ids:
                    seen_ids.add(bid)
                    selected.append(cand)
                    progressed = True
                    break
            if len(selected) >= target_n:
                break
        if not progressed:
            break
    for cand in overflow:
        if len(selected) >= target_n:
            break
        if cand["base_id"] not in seen_ids:
            seen_ids.add(cand["base_id"])
            selected.append(cand)
    return selected


def _validate_base_worker(cand: dict[str, Any]) -> dict[str, Any] | None:
    """Validate standalone ASan/UBSan compilation + >= 8 non-crashing cases + non-degenerate entropy."""
    # Intentional crash_parity items are preserved as-is if they already have verified inputs
    if cand.get("source_slice") == "crash_parity" and cand.get("crash_inputs_hex"):
        sig = parse_c_signature(
            cand["ref_code"],
            target_name=cand.get("orig_func_name", cand.get("func_name")),
            extra_deps=cand.get("extra_deps", ""),
        )
        if sig is None or not sig.supported:
            return None
        cand["sig_proto"] = sig.c_prototype(cand.get("neutral_name", "func0"))
        return cand

    sig = parse_c_signature(
        cand["ref_code"],
        target_name=cand.get("orig_func_name", cand.get("func_name")),
        extra_deps=cand.get("extra_deps", ""),
    )
    if sig is None or not sig.supported or len(sig.params) == 0:
        return None

    seed_i = int(sha256_str(cand["base_id"])[:8], 16)
    inps = generate_seeded_inputs(seed_i, n_inputs=24, include_boundaries=True)
    res = compile_and_run_single(
        cand["ref_code"],
        sig,
        inps,
        extra_deps=cand.get("extra_deps", ""),
        sanitizers=True,
        opt_level="O0",
        compile_timeout_s=8.0,
        exec_timeout_s=6.0,
    )
    if not res.compiled or res.outputs is None:
        return None
    ok_outs = [o for o in res.outputs if o.outcome == OUTCOME_OK]
    if len(ok_outs) < 8:
        return None
    digests = {o.digest() for o in ok_outs}
    # Bool predicates have 2 possible return values (true/false); require >= 2 for bool, >= 3 otherwise
    min_digests = 2 if sig.return_base_type in ("bool", "_Bool") else 3
    if len(digests) < min_digests:
        return None
    cand["sig_proto"] = sig.c_prototype(cand.get("neutral_name", "func0"))
    cand["ref_distinct_digests"] = len(digests)
    cand["asan_ok_cases"] = len(ok_outs)
    return cand


def _validate_pool_parallel(
    cands: list[dict[str, Any]],
    target_valid: int,
    workers: int,
    label: str,
) -> list[dict[str, Any]]:
    if not cands:
        return []
    t0 = time.perf_counter()
    valid: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_validate_base_worker, c) for c in cands]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception:
                continue
            if res is not None:
                valid.append(res)
                if len(valid) >= target_valid:
                    for ff in futs:
                        ff.cancel()
                    break
    valid.sort(key=lambda x: x["base_id"])
    print(f"  [{label}] ASan/UBSan validated {len(valid)}/{len(cands)} candidates (target={target_valid}) in {time.perf_counter()-t0:.1f}s")
    return valid[:target_valid]


# =============================================================================
# Slice Miners: A (decompile-ghidra-100k), B1 (ExeBench real), B2 (ExeBench rich),
#               C (synth_algo_v3), D (v2 crash-parity/struct/ARM64 core)
# =============================================================================
def mine_slice_a_ghidra100k(
    gate: AntiLeakageGate,
    target_n: int = 280,
    workers: int = 8,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Slice A: Mine rich standalone C functions from cached decompile-ghidra-100k parquet."""
    if not GHIDRA_100K_PARQUET.exists():
        print(f"  [Slice A] WARN: Parquet not found at {GHIDRA_100K_PARQUET}; skipping.")
        return []

    print(f"\n=== Slice A: Mining {GHIDRA_100K_PARQUET} (target={target_n}) ===")
    tbl = pq.read_table(GHIDRA_100K_PARQUET, columns=["output"])
    seen_code: set[str] = set()
    pre_pool: list[dict[str, Any]] = []
    rejected_leak: Counter[str] = Counter()

    for raw in tbl["output"].to_pylist():
        if not raw:
            continue
        code = raw.strip()
        ws = normalize_ws(code)
        ch = sha256_str(ws)[:16]
        if ch in seen_code:
            continue
        seen_code.add(ch)

        sig = parse_c_signature(code)
        if sig is None or not sig.supported or len(sig.params) == 0:
            continue
        if not _is_standalone_safe_mined(code, sig.name, allow_external_deps=False):
            continue

        ok, reason = gate.check_base(code, orig_func_name=sig.name, source_repo="decompile-ghidra-100k")
        if not ok:
            rejected_leak[reason.split("_")[0]] += 1
            continue

        tags = _tag_function_buckets(code, sig, sig.name)
        pre_pool.append({
            "base_id": f"gh100k_{ch}",
            "orig_func_name": sig.name,
            "neutral_name": "func0",
            "ref_code": code,
            "extra_deps": "",
            "source_repo": "decompile-ghidra-100k",
            "source_slice": "ghidra100k_v3",
            "license": "mit-derived",
            "tags": tags,
        })

    bucket_order = ["math.h", "bool", "malloc", "float_double", "string.h", "multi_ptr", "char*", "void"]
    stratified = _stratified_select(pre_pool, bucket_order, target_n=target_n * 3 if not dry_run else min(len(pre_pool), target_n))
    tag_hist = Counter(t for it in stratified for t in it["tags"])
    print(f"  [Slice A] Standalone pre_pool={len(pre_pool)}, leak_rejected={dict(rejected_leak)}, selected_for_val={len(stratified)}")
    print(f"  [Slice A] Stratified tag counts: {dict(tag_hist)}")
    if dry_run:
        return stratified[:target_n]
    return _validate_pool_parallel(stratified, target_valid=target_n, workers=workers, label="Slice A ghidra100k")


def mine_slice_b_exebench(
    tar_path: Path,
    slice_name: str,
    prefix: str,
    gate: AntiLeakageGate,
    bucket_order: list[str],
    target_n: int,
    max_scan: int = 80000,
    workers: int = 8,
    dry_run: bool = False,
    allow_external_deps: bool = False,
) -> list[dict[str, Any]]:
    """Stream an ExeBench .tar.gz (.jsonl.zst shards), stratify, anti-leakage filter, and validate."""
    if not tar_path.exists():
        print(f"  [{slice_name}] Cache not found at {tar_path}; skipping gracefully.")
        return []

    print(f"\n=== {slice_name}: Streaming {tar_path} (max_scan={max_scan}, target={target_n}) ===")
    seen_hashes: set[str] = set()
    pre_pool: list[dict[str, Any]] = []
    bucket_hits: Counter[str] = Counter()
    rejected_leak: Counter[str] = Counter()
    scanned = 0
    # Per-bucket cap prevents common buckets (char*, void) from stopping scan before rare buckets (math.h, bool, recursion) fill!
    per_bucket_cap = max(target_n, 40) if not dry_run else max(target_n, 15)
    max_pre = max(target_n * 8, 2400) if not dry_run else max(target_n * 4, 80)

    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".zst"):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            with zstandard.ZstdDecompressor().stream_reader(f) as sr:
                tr = io.TextIOWrapper(sr, encoding="utf-8", errors="replace")
                for line in tr:
                    if scanned >= max_scan or len(pre_pool) >= max_pre:
                        break
                    scanned += 1
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = obj.get("text") if isinstance(obj.get("text"), dict) else obj
                    if not isinstance(txt, dict):
                        continue
                    code = (txt.get("func_def") or "").strip()
                    fname = (txt.get("fname") or "").strip()
                    path = (txt.get("path") or "").strip()
                    if not _is_standalone_safe_mined(code, fname, allow_external_deps=allow_external_deps):
                        continue

                    parts = path.split("/")
                    repo = "/".join(parts[:2]) if len(parts) >= 2 else path
                    ch = sha256_str(normalize_ws(code))[:16]
                    if ch in seen_hashes:
                        continue

                    deps = _clean_exebench_deps(txt.get("real_deps") or txt.get("synth_deps") or "")
                    sig = parse_c_signature(code, target_name=fname, extra_deps=deps)
                    if sig is None or not sig.supported or len(sig.params) == 0:
                        continue

                    tags = _tag_function_buckets(code, sig, fname)
                    # Skip if all of this item's target buckets are already saturated
                    rel_tags = [t for t in tags if t in bucket_order]
                    if rel_tags and all(bucket_hits[t] >= per_bucket_cap for t in rel_tags):
                        continue
                    if not rel_tags and bucket_hits["__other__"] >= per_bucket_cap:
                        continue

                    ok, reason = gate.check_base(code, orig_func_name=fname, source_repo=repo)
                    if not ok:
                        rejected_leak[reason.split("_")[0]] += 1
                        continue

                    seen_hashes.add(ch)
                    for t in (rel_tags or ["__other__"]):
                        bucket_hits[t] += 1
                    pre_pool.append({
                        "base_id": f"{prefix}_{ch}",
                        "orig_func_name": fname,
                        "neutral_name": "func0",
                        "ref_code": code,
                        "extra_deps": deps,
                        "source_repo": repo or slice_name,
                        "source_slice": slice_name,
                        "license": "exebench",
                        "tags": tags,
                    })
            if scanned >= max_scan or len(pre_pool) >= max_pre:
                break

    stratified = _stratified_select(pre_pool, bucket_order, target_n=target_n * 3 if not dry_run else min(len(pre_pool), target_n))
    tag_hist = Counter(t for it in stratified for t in it["tags"])
    print(f"  [{slice_name}] scanned={scanned}, pre_pool={len(pre_pool)}, leak_rejected={dict(rejected_leak)}, selected={len(stratified)}")
    print(f"  [{slice_name}] Stratified tag counts: {dict(tag_hist)}")
    if dry_run:
        return stratified[:target_n]
    return _validate_pool_parallel(stratified, target_valid=target_n, workers=workers, label=slice_name)


def maybe_download_rich_io() -> bool:
    """Optionally download jordiae/exebench train_synth_rich_io.tar.gz if requested."""
    if EXEBENCH_RICH_TAR.exists():
        return True
    try:
        from huggingface_hub import hf_hub_download

        print(f"  [Slice B2] Attempting download of train_synth_rich_io.tar.gz -> {EXEBENCH_RICH_TAR.parent}...")
        dl = hf_hub_download(
            repo_id="jordiae/exebench",
            filename="data/train_synth_rich_io.tar.gz",
            repo_type="dataset",
            local_dir=str(EXEBENCH_RICH_TAR.parent),
        )
        dl_path = Path(dl)
        if dl_path.exists() and dl_path != EXEBENCH_RICH_TAR:
            EXEBENCH_RICH_TAR.parent.mkdir(parents=True, exist_ok=True)
            dl_path.rename(EXEBENCH_RICH_TAR)
        return EXEBENCH_RICH_TAR.exists()
    except Exception as e:
        print(f"  [Slice B2] Download skipped/unavailable ({type(e).__name__}: {e}); continuing without Slice B2.")
        return False


def mine_slice_c_synth(
    gate: AntiLeakageGate,
    seed: int = 20261203,
    limit: int = 0,
    workers: int = 8,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Slice C: All ~469 generated algorithmic C functions from synth_algo_v3_gen.py."""
    print("\n=== Slice C: Generating programmatic algorithmic C functions (synth_algo_v3) ===")
    raw_items = generate_synth_algo_v3(seed=seed)
    if limit > 0:
        raw_items = raw_items[:limit]

    clean_items: list[dict[str, Any]] = []
    rejected = 0
    for it in raw_items:
        ok, _ = gate.check_base(it["ref_code"], orig_func_name=it["orig_func_name"], source_repo=it["source_repo"])
        if not ok:
            rejected += 1
            continue
        sig = parse_c_signature(it["ref_code"], target_name=it["orig_func_name"], extra_deps=it.get("extra_deps", ""))
        it["tags"] = _tag_function_buckets(it["ref_code"], sig, it["orig_func_name"]) if (sig and sig.supported) else [it["family"]]
        clean_items.append(it)

    print(f"  [Slice C] Generated={len(raw_items)}, passed_leak_gate={len(clean_items)}, rejected={rejected}")
    if dry_run:
        return clean_items
    return _validate_pool_parallel(clean_items, target_valid=len(clean_items), workers=workers, label="Slice C synth_algo_v3")


def mine_slice_d_v2_core(
    gate: AntiLeakageGate,
    target_n: int = 120,
    workers: int = 8,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Slice D: Unique crash-parity + struct + rich-ABI + ARM64 core from train_rl_v2_cegar.jsonl."""
    if not V2_CEGAR_JSONL.exists():
        print(f"  [Slice D] WARN: {V2_CEGAR_JSONL} not found; skipping.")
        return []

    print(f"\n=== Slice D: Extracting v2 Crash-Parity + Struct + ARM64 core (target={target_n}) ===")
    rows = load_jsonl(V2_CEGAR_JSONL)

    # Deduplicate by normalized ref_code (since v2 ARM64 rows have separate tr_arm64_* base_ids!)
    by_code: dict[str, dict[str, Any]] = {}
    arm64_codes: set[str] = set()
    for r in rows:
        ws = normalize_ws(r["ref_code"])
        ch = sha256_str(ws)[:16]
        if r.get("arch") == "aarch64":
            arm64_codes.add(ch)
        if ch not in by_code:
            by_code[ch] = dict(r)
        else:
            # Prefer row carrying crash_inputs_hex or richer metadata
            if r.get("crash_inputs_hex") and not by_code[ch].get("crash_inputs_hex"):
                by_code[ch]["crash_inputs_hex"] = r["crash_inputs_hex"]
            if r.get("cwe") and not by_code[ch].get("cwe"):
                by_code[ch]["cwe"] = r["cwe"]
            if r.get("source_slice") in ("crash_parity", "train_struct", "train_rich_abi"):
                by_code[ch]["source_slice"] = r["source_slice"]

    priority_items: list[dict[str, Any]] = []
    arm64_extra: list[dict[str, Any]] = []
    rejected = 0

    for ch, r in sorted(by_code.items()):
        ok, _ = gate.check_base(
            r["ref_code"],
            orig_func_name=r.get("orig_func_name", r.get("func_name", "func0")),
            source_repo=r.get("source_repo", ""),
        )
        if not ok:
            rejected += 1
            continue
        sl = r.get("source_slice", "v2_core")
        item = {
            "base_id": f"v2d_{sl}_{ch}",
            "orig_func_name": r.get("func_name", r.get("orig_func_name", "func0")),
            "neutral_name": "func0",
            "ref_code": r["ref_code"].strip(),
            "extra_deps": r.get("extra_deps", ""),
            "source_repo": r.get("source_repo", f"v2_{sl}"),
            "source_slice": sl if sl in ("crash_parity", "train_struct", "train_rich_abi") else "v2_arm64_core",
            "license": r.get("license", "apache-2.0"),
            "cwe": r.get("cwe", ""),
            "crash_inputs_hex": r.get("crash_inputs_hex", []),
            "corpus_train_hex": r.get("corpus_train_hex", []) if sl == "crash_parity" else [],
            "corpus_eval_hex": r.get("corpus_eval_hex", []) if sl == "crash_parity" else [],
            "include_arm64": (sl in ("crash_parity", "train_struct", "train_rich_abi") or ch in arm64_codes),
        }
        sig = parse_c_signature(item["ref_code"], target_name=item["orig_func_name"], extra_deps=item["extra_deps"])
        if sig is None or not sig.supported:
            continue
        item["tags"] = _tag_function_buckets(item["ref_code"], sig, item["orig_func_name"])
        if sl in ("crash_parity", "train_struct", "train_rich_abi"):
            priority_items.append(item)
        elif ch in arm64_codes:
            arm64_extra.append(item)

    # Sort arm64_extra deterministically, preferring richer/longer non-degenerate functions
    arm64_extra.sort(key=lambda x: (-len(x["tags"]), -len(x["ref_code"]), x["base_id"]))
    need_extra = max(0, target_n - len(priority_items))
    selected = priority_items[:target_n] + arm64_extra[:need_extra]
    sl_counts = Counter(x["source_slice"] for x in selected)
    print(f"  [Slice D] Selected={len(selected)} (leak_rejected={rejected}): {dict(sl_counts)}")
    if dry_run:
        return selected
    return _validate_pool_parallel(selected, target_valid=target_n, workers=workers, label="Slice D v2_core")


# =============================================================================
# Stage 2: Offline libFuzzer + ASan Corpus Harvesting
# =============================================================================
def _fuzz_one_base_worker(item: dict[str, Any], fuzz_s: int) -> dict[str, Any] | None:
    if item.get("source_slice") == "crash_parity" and item.get("corpus_train_hex") and item.get("crash_inputs_hex"):
        return item

    sig = parse_c_signature(
        item["ref_code"],
        target_name=item.get("orig_func_name", item.get("func_name")),
        extra_deps=item.get("extra_deps", ""),
    )
    if sig is None or not sig.supported:
        return None
    seed = int(sha256_str(item["base_id"])[:8], 16)
    c_tr, c_ev = fuzz_reference_corpus(
        item["ref_code"],
        sig,
        extra_deps=item.get("extra_deps", ""),
        max_total_time_s=fuzz_s,
        max_corpus_size=36,
        seed=seed,
    )
    probe = list(dict.fromkeys(c_tr + c_ev + generate_seeded_inputs(seed + 777, n_inputs=96, include_boundaries=True)))
    res = compile_and_run_single(
        item["ref_code"],
        sig,
        probe,
        extra_deps=item.get("extra_deps", ""),
        sanitizers=True,
        opt_level="O0",
        compile_timeout_s=8.0,
        exec_timeout_s=8.0,
    )
    if not res.compiled or res.outputs is None:
        return None

    ok_inps: list[bytes] = []
    crash_inps: list[bytes] = []
    digests: set[str] = set()
    for inp, out in zip(probe, res.outputs):
        if out.outcome == OUTCOME_OK:
            ok_inps.append(inp)
            digests.add(out.digest())
        elif out.outcome == OUTCOME_CRASH:
            crash_inps.append(inp)

    if len(ok_inps) < 8:
        return None
    min_dig = 2 if sig.return_base_type in ("bool", "_Bool") else 3
    if len(digests) < min_dig:
        return None

    ok_inps.sort(key=lambda b: hashlib.sha256(b).hexdigest())
    ok_inps = ok_inps[:36]
    split_pt = max(5, int(len(ok_inps) * 0.6))

    rec = dict(item)
    rec["sig_proto"] = sig.c_prototype(rec.get("neutral_name", "func0"))
    rec["fuzz_supported"] = True
    rec["corpus_train_hex"] = [b.hex() for b in ok_inps[:split_pt]]
    rec["corpus_eval_hex"] = [b.hex() for b in ok_inps[split_pt:]]
    if item.get("source_slice") == "crash_parity" and crash_inps:
        rec["crash_inputs_hex"] = [b.hex() for b in crash_inps[:6]]
    else:
        rec.setdefault("crash_inputs_hex", [])
    rec["ref_distinct_digests"] = len(digests)
    return rec


def run_stage_fuzz(bases: list[dict[str, Any]], fuzz_s: int, workers: int) -> list[dict[str, Any]]:
    print(f"\n=== Stage FUZZ: libFuzzer ({fuzz_s}s/func) + ASan sweep on {len(bases)} unique bases ===")
    t0 = time.perf_counter()
    fuzzed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_fuzz_one_base_worker, b, fuzz_s) for b in bases]
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception:
                continue
            if res is not None:
                fuzzed.append(res)
    fuzzed.sort(key=lambda x: x["base_id"])
    print(f"  Stage FUZZ kept {len(fuzzed)}/{len(bases)} verified bases in {time.perf_counter() - t0:.1f}s")
    return fuzzed


# =============================================================================
# Stage 3: Ghidra 12.2 Batch Decompilation (with ~25% -fstack-protector-strong
#          & fortified -D_FORTIFY_SOURCE=2 mix, x86_64 O0..O3 + aarch64 slice)
# =============================================================================
def _decompile_custom_worker(
    batch_items: list[dict[str, Any]],
    opt_level: str,
    batch_idx: int,
    target_arch: str,
    extra_cflags: list[str],
) -> list[dict[str, Any]]:
    """Compile batch with explicit flags (e.g., -fstack-protector-strong) and run Ghidra headless."""
    from data.batch_ghidra import GHIDRA_HEADLESS, GHIDRA_SCRIPT_DIR, JAVA_HOME_25

    wdir = make_workdir(f"ghv3_{target_arch}_{opt_level}_{batch_idx}_")
    cc_bin = "aarch64-linux-gnu-gcc" if target_arch == "aarch64" else "x86_64-linux-gnu-gcc"
    # Fallback to native gcc if running directly on that host arch and cross-gcc absent
    import shutil
    if shutil.which(cc_bin) is None:
        cc_bin = "gcc"

    try:
        objs: list[Path] = []
        sym_to_item: dict[str, dict[str, Any]] = {}
        use_ssp = any("stack-protector" in fl and "no-stack-protector" not in fl for fl in extra_cflags)

        for j, item in enumerate(batch_items):
            sym = f"target_{batch_idx:04d}_{j:04d}"
            orig_name = item.get("orig_func_name", item.get("func_name", "func0"))
            renamed = rename_function_in_source(item["ref_code"], orig_name, sym)
            c_src = (
                f"{COMMON_C_HEADERS}\n"
                f"{item.get('extra_deps', '')}\n"
                f"__attribute__((noinline, used))\n"
                f"{renamed}\n"
            )
            c_path = wdir / f"{sym}.c"
            o_path = wdir / f"{sym}.o"
            c_path.write_text(c_src, encoding="utf-8")

            cflags = [
                cc_bin,
                f"-{opt_level}",
                "-g0",
                "-fPIC",
                "-fwrapv",
                "-w",
            ]
            if not use_ssp:
                cflags.append("-fno-stack-protector")
            cflags.extend(extra_cflags)
            cflags.extend(["-c", str(c_path), "-o", str(o_path)])

            r = subprocess.run(cflags, capture_output=True, timeout=15)
            if r.returncode == 0 and o_path.exists():
                objs.append(o_path)
                sym_to_item[sym] = item

        if not objs:
            return []

        so_path = wdir / f"batch_{opt_level}_{batch_idx}.so"
        r_ld = subprocess.run(
            [cc_bin, "-shared", "-Wl,--allow-multiple-definition", "-Wl,--unresolved-symbols=ignore-all", *[str(o) for o in objs], "-lm", "-o", str(so_path)],
            capture_output=True,
            timeout=30,
        )
        if r_ld.returncode != 0:
            return []

        out_jsonl = wdir / "exported.jsonl"
        env = dict(os.environ)
        if Path(JAVA_HOME_25).exists():
            env["JAVA_HOME"] = JAVA_HOME_25
            env["PATH"] = f"{JAVA_HOME_25}/bin:" + env.get("PATH", "")

        proj_name = f"pv3_{opt_level}_{batch_idx}_{uuid.uuid4().hex[:6]}"
        r_gh = subprocess.run(
            [
                GHIDRA_HEADLESS,
                str(wdir),
                proj_name,
                "-import", str(so_path),
                "-scriptPath", GHIDRA_SCRIPT_DIR,
                "-postScript", "GhidraExport.java", str(out_jsonl), f"target_{batch_idx:04d}_",
                "-deleteProject",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=360,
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
            neutral_name = orig.get("neutral_name", "func0")
            orig_name = orig.get("orig_func_name", orig.get("func_name", "func0"))
            ghidra_pseudo = row["ghidra_pseudo"].replace(sym, neutral_name)
            ref_neutral = rename_function_in_source(orig["ref_code"], orig_name, neutral_name)
            if len(ghidra_pseudo) > 14000 or len(ghidra_pseudo) < 25:
                continue
            rec = dict(orig)
            rec["func_name"] = neutral_name
            rec["ref_code"] = ref_neutral
            rec["ghidra_pseudo"] = ghidra_pseudo
            rec["rodata"] = row.get("rodata", {})
            rec["stack_layout"] = row.get("stack_layout", [])
            if "helper_pseudos" in row:
                rec["helper_pseudos"] = row["helper_pseudos"]
            rec["arch"] = target_arch
            rec["opt"] = opt_level
            rec["stack_protector"] = use_ssp
            arch_sfx = "_arm64" if target_arch == "aarch64" else ""
            rec["task_id"] = f"{orig['base_id']}{arch_sfx}_{opt_level}"
            sig = parse_c_signature(ref_neutral, target_name=neutral_name, extra_deps=rec.get("extra_deps", ""))
            if sig:
                rec["sig_proto"] = sig.c_prototype(neutral_name)
            results.append(rec)
        return results
    finally:
        cleanup_workdir(wdir)


def _batch_decompile_flexible(
    items: list[dict[str, Any]],
    opt_levels: list[str],
    batch_size: int,
    max_workers: int,
    target_arch: str,
    extra_cflags: list[str],
) -> list[dict[str, Any]]:
    """Delegate to data.batch_ghidra.batch_decompile_functions if compatible, else run custom cflags worker."""
    if not extra_cflags:
        from data.batch_ghidra import batch_decompile_functions

        rows = batch_decompile_functions(
            items,
            opt_levels=opt_levels,
            batch_size=batch_size,
            max_workers=max_workers,
            target_arch=target_arch,
        )
        for r in rows:
            r.setdefault("stack_protector", False)
            sig = parse_c_signature(r["ref_code"], target_name=r.get("func_name", "func0"), extra_deps=r.get("extra_deps", ""))
            if sig:
                r["sig_proto"] = sig.c_prototype(r.get("func_name", "func0"))
        return rows

    # Check if upgraded batch_decompile_functions accepts extra_cflags directly
    from data.batch_ghidra import batch_decompile_functions

    sig_fn = inspect.signature(batch_decompile_functions)
    if "extra_cflags" in sig_fn.parameters:
        rows = batch_decompile_functions(
            items,
            opt_levels=opt_levels,
            batch_size=batch_size,
            max_workers=max_workers,
            target_arch=target_arch,
            extra_cflags=extra_cflags,
        )
        for r in rows:
            r["stack_protector"] = any("stack-protector" in f and "no-stack-protector" not in f for f in extra_cflags)
        return rows

    jobs: list[tuple[list[dict[str, Any]], str, int]] = []
    b_idx = 0
    for opt in opt_levels:
        for i in range(0, len(items), batch_size):
            jobs.append((items[i : i + batch_size], opt, b_idx))
            b_idx += 1

    all_out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [
            ex.submit(_decompile_custom_worker, batch, opt, idx, target_arch, extra_cflags)
            for batch, opt, idx in jobs
        ]
        for fut in as_completed(futs):
            try:
                all_out.extend(fut.result())
            except Exception as e:
                print(f"  [ghidra] worker error: {e}")
    return all_out


def run_stage_ghidra(
    bases: list[dict[str, Any]],
    workers: int,
    stack_protector_frac: float = 0.25,
    batch_size: int = 60,
) -> list[dict[str, Any]]:
    """Decompile all bases on x86_64 O0/O1/O2/O3 (with ~25% -fstack-protector-strong + fortify)
    plus 15% of synth_algo_v3 at aarch64 O2/O3 and Slice D ARM64 core at aarch64 O0/O2."""
    print(f"\n=== Stage GHIDRA: Decompiling {len(bases)} bases (ssp_frac={stack_protector_frac:.2f}) ===")
    t0 = time.perf_counter()

    # Deterministic 25% partition for -fstack-protector-strong (+ -D_FORTIFY_SOURCE=2 on O2/O3)
    ssp_items: list[dict[str, Any]] = []
    std_items: list[dict[str, Any]] = []
    for b in bases:
        h = int(sha256_str(b["base_id"])[:8], 16) % 100
        if h < int(round(stack_protector_frac * 100)):
            ssp_items.append(b)
        else:
            std_items.append(b)

    print(f"  x86_64 split: standard={len(std_items)}, stack-protector-strong={len(ssp_items)}")
    rows: list[dict[str, Any]] = []
    if std_items:
        rows.extend(_batch_decompile_flexible(
            std_items, ["O0", "O1", "O2", "O3"], batch_size=batch_size, max_workers=workers,
            target_arch="x86_64", extra_cflags=[],
        ))
    if ssp_items:
        # O0/O1 with -fstack-protector-strong; O2/O3 with -fstack-protector-strong + -D_FORTIFY_SOURCE=2
        rows.extend(_batch_decompile_flexible(
            ssp_items, ["O0", "O1"], batch_size=batch_size, max_workers=workers,
            target_arch="x86_64", extra_cflags=["-fstack-protector-strong"],
        ))
        rows.extend(_batch_decompile_flexible(
            ssp_items, ["O2", "O3"], batch_size=batch_size, max_workers=workers,
            target_arch="x86_64", extra_cflags=["-fstack-protector-strong", "-D_FORTIFY_SOURCE=2"],
        ))

    # ARM64 slice: 15% of synth_algo_v3 at O2/O3 + Slice D ARM64 core at O0/O2
    synth_arm64 = [
        b for b in bases
        if b.get("source_slice") == "synth_algo_v3" and (int(sha256_str("arm64:" + b["base_id"])[:8], 16) % 100) < 15
    ]
    v2_arm64 = [b for b in bases if b.get("include_arm64")]
    print(f"  aarch64 slice: synth_v3(O2,O3)={len(synth_arm64)}, v2_core(O0,O2)={len(v2_arm64)}")
    if synth_arm64:
        rows.extend(_batch_decompile_flexible(
            synth_arm64, ["O2", "O3"], batch_size=batch_size, max_workers=workers,
            target_arch="aarch64", extra_cflags=[],
        ))
    if v2_arm64:
        rows.extend(_batch_decompile_flexible(
            v2_arm64, ["O0", "O2"], batch_size=batch_size, max_workers=workers,
            target_arch="aarch64", extra_cflags=[],
        ))

    print(f"  Stage GHIDRA produced {len(rows)} rows in {time.perf_counter() - t0:.1f}s")
    return rows


# =============================================================================
# Stage 4: Merge, Opt-Balanced Deduplication, Stratified Dev Split & Audit
# =============================================================================
def dedupe_preserving_opt_balance(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate ghidra_pseudo WITHIN each (arch, opt) bucket so O3 is NEVER discarded by O2!"""
    seen_per_bucket: dict[tuple[str, str], set[str]] = defaultdict(set)
    seen_task_ids: set[str] = set()
    kept: list[dict[str, Any]] = []
    for r in rows:
        tid = r["task_id"]
        if tid in seen_task_ids:
            continue
        bucket = (r.get("arch", "x86_64"), r.get("opt", "O2"))
        gh = sha256_str(normalize_ws(r.get("ghidra_pseudo", "")))[:16]
        if gh in seen_per_bucket[bucket]:
            continue
        seen_task_ids.add(tid)
        seen_per_bucket[bucket].add(gh)
        kept.append(r)
    return kept


def _row_dev_capabilities(rows_for_base: list[dict[str, Any]]) -> set[str]:
    caps: set[str] = set()
    for r in rows_for_base:
        rc = r.get("ref_code", "")
        gp = r.get("ghidra_pseudo", "")
        if r.get("arch") == "aarch64":
            caps.add("arm64")
        if r.get("source_slice") == "train_struct" or "struct " in r.get("extra_deps", ""):
            caps.add("struct")
        if r.get("source_slice") == "crash_parity":
            caps.add("crash_parity")
        if _DAT_RE.search(gp) or r.get("rodata"):
            caps.add("DAT_")
        if _MATH_RE.search(rc):
            caps.add("math.h")
        if _STRING_RE.search(rc):
            caps.add("string.h")
        if _MALLOC_RE.search(rc):
            caps.add("malloc")
        if re.search(r"\bbool\b", rc):
            caps.add("bool")
        if "char *" in rc or "char*" in rc:
            caps.add("char*")
        if r.get("stack_protector"):
            caps.add("stack_protector")
    return caps


def split_train_and_balanced_dev(
    rows: list[dict[str, Any]],
    target_dev_rows: int = 144,
    seed: int = 20261203,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Carve a strictly base_id-disjoint, multi-capability balanced dev_rl_v3.jsonl (~120-160 rows)."""
    by_base: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_base[r["base_id"]].append(r)

    # Prefer bases that have full O0..O3 coverage so dev_rl_v3 is evenly balanced across O0..O3
    base_caps: dict[str, set[str]] = {bid: _row_dev_capabilities(rs) for bid, rs in by_base.items()}
    target_caps = ["struct", "crash_parity", "arm64", "DAT_", "math.h", "string.h", "malloc", "bool", "char*", "stack_protector"]

    rng = random.Random(seed)
    dev_base_ids: set[str] = set()
    dev_rows: list[dict[str, Any]] = []

    # Round-robin pick bases covering every capability bucket (at least 3-4 bases per bucket)
    cap_candidates: dict[str, list[str]] = {}
    for cap in target_caps:
        cands = [bid for bid, cs in base_caps.items() if cap in cs]
        # Prefer bases having all 4 opt levels
        cands.sort(key=lambda b: (-len({r.get("opt") for r in by_base[b]}), sha256_str(f"dev:{seed}:{b}")))
        cap_candidates[cap] = cands

    # Pass 1: Ensure every capability gets representation
    for round_idx in range(5):
        for cap in target_caps:
            if len(dev_rows) >= target_dev_rows:
                break
            for bid in cap_candidates[cap]:
                if bid in dev_base_ids:
                    continue
                # Don't over-consume rare slices (>20% of struct or crash_parity)
                sl = by_base[bid][0].get("source_slice", "")
                if sl in ("train_struct", "crash_parity"):
                    already_sl = sum(1 for d in dev_base_ids if by_base[d][0].get("source_slice") == sl)
                    if already_sl >= 3:
                        continue
                dev_base_ids.add(bid)
                # Take up to 4 rows (one per opt O0..O3, prioritizing x86_64 + 1 arm64 if available)
                rs = by_base[bid]
                dev_rows.extend(rs)
                break
        if len(dev_rows) >= target_dev_rows:
            break

    # Trim dev_rows gently if overshoot > 160 by dropping last added multi-row base
    if len(dev_rows) > 160:
        ordered_dev_bases = sorted(dev_base_ids)
        while len(dev_rows) > 160 and ordered_dev_bases:
            drop_b = ordered_dev_bases.pop()
            dev_base_ids.remove(drop_b)
            dev_rows = [r for r in dev_rows if r["base_id"] != drop_b]

    train_rows = [r for r in rows if r["base_id"] not in dev_base_ids]
    rng.shuffle(train_rows)
    rng.shuffle(dev_rows)
    return train_rows, dev_rows


def run_stage_merge(
    ghidra_rows: list[dict[str, Any]],
    gate: AntiLeakageGate,
    out_dir: Path,
    seed: int = 20261203,
    dry_run: bool = False,
) -> dict[str, Any]:
    print(f"\n=== Stage MERGE: Layer-4 anti-leakage + opt-balanced dedup on {len(ghidra_rows)} rows ===")
    clean_rows: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    for r in ghidra_rows:
        ok, reason = gate.check_ghidra_row(r)
        if not ok:
            dropped[reason.split("_")[0]] += 1
            continue
        clean_rows.append(r)

    deduped = dedupe_preserving_opt_balance(clean_rows)
    print(f"  After Layer 1-4 gate: {len(clean_rows)} (dropped={dict(dropped)}), after per-(arch,opt) dedup: {len(deduped)}")

    train_rows, dev_rows = split_train_and_balanced_dev(deduped, target_dev_rows=144, seed=seed)
    audit_path = None if dry_run else (out_dir / "v3_leakage_audit.json")
    audit = gate.audit_final_splits(train_rows, dev_rows, audit_path=audit_path)

    if not dry_run:
        save_jsonl(out_dir / "train_rl_v3.jsonl", train_rows)
        save_jsonl(out_dir / "dev_rl_v3.jsonl", dev_rows)
    else:
        print("  [DRY RUN] Skipped writing train_rl_v3.jsonl / dev_rl_v3.jsonl / v3_leakage_audit.json")

    print("\n=== v3 MERGE & LEAKAGE AUDIT SUMMARY ===")
    print(json.dumps(audit, indent=2))
    return audit


# =============================================================================
# CLI Entry Point
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free v3 RL training & dev corpus")
    ap.add_argument("--stage", choices=["mine", "fuzz", "ghidra", "merge", "all"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work_dir", type=str, default=str(DEFAULT_WORK_DIR))
    ap.add_argument("--out_dir", type=str, default=str(DS_DIR))
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--fuzz_s", type=int, default=1)
    ap.add_argument("--stack_protector_frac", type=float, default=0.25)
    ap.add_argument("--batch_size", type=int, default=60)
    ap.add_argument("--download_rich_io", action="store_true", help="Auto-download ExeBench train_synth_rich_io.tar.gz if missing")
    ap.add_argument("--limit", type=int, default=0, help="Optional per-slice cap for fast smoke tests")
    ap.add_argument("--dry_run", action="store_true", help="Run mining & anti-leakage verification without writing datasets_built/")
    args = ap.parse_args()

    t_all = time.perf_counter()
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    mined_path = work_dir / "mined_bases.jsonl"
    fuzzed_path = work_dir / "fuzzed_bases.jsonl"
    ghidra_path = work_dir / "ghidra_rows.jsonl"

    gate = AntiLeakageGate(eval_dir=DS_DIR, shingle_threshold=0.70)
    print(
        f"Loaded AntiLeakageGate across {len(gate.eval_files)} eval_*.jsonl files: "
        f"{len(gate.eval_shingle_meta)} unique eval funcs, {len(gate.eval_repos)} blocked repo keys, "
        f"{len(gate.eval_ghidra_hashes)} blocked ghidra hashes"
    )

    lim = args.limit

    # Stage 1: MINE
    if args.stage in ("mine", "all"):
        bases: list[dict[str, Any]] = []
        bases.extend(mine_slice_a_ghidra100k(
            gate, target_n=(lim if lim > 0 else 280), workers=args.workers, dry_run=args.dry_run
        ))
        bases.extend(mine_slice_b_exebench(
            EXEBENCH_REAL_TAR,
            slice_name="exebench_real_v3",
            prefix="exeb_r",
            gate=gate,
            bucket_order=["math.h", "bool", "recursion", "string.h", "float_double", "char*", "void"],
            target_n=(lim if lim > 0 else 260),
            max_scan=(6000 if lim > 0 else 90000),
            workers=args.workers,
            dry_run=args.dry_run,
        ))
        if args.download_rich_io:
            maybe_download_rich_io()
        bases.extend(mine_slice_b_exebench(
            EXEBENCH_RICH_TAR,
            slice_name="exebench_rich_io_v3",
            prefix="exeb_io",
            gate=gate,
            bucket_order=["qsort", "struct", "malloc", "rich_io", "char*", "void"],
            target_n=(lim if lim > 0 else 175),
            max_scan=(6000 if lim > 0 else 60000),
            workers=args.workers,
            dry_run=args.dry_run,
            allow_external_deps=False,
        ))
        bases.extend(mine_slice_c_synth(
            gate, seed=args.seed, limit=lim, workers=args.workers, dry_run=args.dry_run
        ))
        bases.extend(mine_slice_d_v2_core(
            gate, target_n=(lim if lim > 0 else 120), workers=args.workers, dry_run=args.dry_run
        ))

        # Global cross-slice dedup by normalized ref_code (preserve first occurrence; prioritize Slice D/C/A/B)
        uniq_bases: list[dict[str, Any]] = []
        seen_global: set[str] = set()
        for b in bases:
            ch = sha256_str(normalize_ws(b["ref_code"]))
            if ch in seen_global:
                continue
            seen_global.add(ch)
            uniq_bases.append(b)

        sl_summary = Counter(b.get("source_slice", "?") for b in uniq_bases)
        print(f"\n=== Stage MINE Complete: {len(uniq_bases)} unique bases ===")
        print("  Per-slice counts:", dict(sl_summary))

        # Run Layers 1-3 leakage verification summary on mined bases
        leak_check_fail = 0
        for b in uniq_bases:
            ok, _ = gate.check_base(b["ref_code"], b.get("orig_func_name", ""), b.get("source_repo", ""))
            if not ok:
                leak_check_fail += 1
        assert leak_check_fail == 0, f"Mined pool failed anti-leakage gate: {leak_check_fail}"
        print(f"  Anti-leakage Layers 1-3 verified: 0 overlaps across {len(uniq_bases)} mined bases!")

        if not args.dry_run:
            save_jsonl(mined_path, uniq_bases)
        else:
            print(f"  [DRY RUN] Skipped writing {mined_path}")

        if args.stage == "mine":
            print(f"Done in {time.perf_counter() - t_all:.1f}s")
            return

    # Stage 2: FUZZ
    if args.stage in ("fuzz", "all"):
        bases = load_jsonl(mined_path)
        if not bases:
            raise RuntimeError(f"No mined bases found at {mined_path}; run --stage mine first.")
        fuzzed = run_stage_fuzz(bases, fuzz_s=args.fuzz_s, workers=args.workers)
        if not args.dry_run:
            save_jsonl(fuzzed_path, fuzzed)
        if args.stage == "fuzz":
            print(f"Done in {time.perf_counter() - t_all:.1f}s")
            return

    # Stage 3: GHIDRA
    if args.stage in ("ghidra", "all"):
        fuzzed = load_jsonl(fuzzed_path)
        if not fuzzed:
            raise RuntimeError(f"No fuzzed bases found at {fuzzed_path}; run --stage fuzz first.")
        gh_rows = run_stage_ghidra(
            fuzzed,
            workers=args.workers,
            stack_protector_frac=args.stack_protector_frac,
            batch_size=args.batch_size,
        )
        if not args.dry_run:
            save_jsonl(ghidra_path, gh_rows)
        if args.stage == "ghidra":
            print(f"Done in {time.perf_counter() - t_all:.1f}s")
            return

    # Stage 4: MERGE
    if args.stage in ("merge", "all"):
        gh_rows = load_jsonl(ghidra_path)
        if not gh_rows:
            raise RuntimeError(f"No ghidra rows found at {ghidra_path}; run --stage ghidra first.")
        run_stage_merge(gh_rows, gate, out_dir=out_dir, seed=args.seed, dry_run=args.dry_run)
        print(f"All requested stages complete in {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()

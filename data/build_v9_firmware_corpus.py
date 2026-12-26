"""Build v9 firmware training, dev, and adversarial evaluation datasets.

Synthesizes structured + seeded + optional fuzz corpora, cross-compiles stripped
multi-arch binaries (`aarch64` & `x86_64`) through headless Ghidra, rewrites
`sub_0010XXXX` -> `FUN_0010XXXX` post-decompile (avoiding Ghidra 11.1.2's
aarch64 undefined-FUN ELF loader crash), filters degenerate outputs via
`check_semantic_fidelity`, attaches optional static `callee_summaries`, splits
strictly disjoint `base_id`-grouped train/dev/eval slices, merges with
`train_rl_v8.jsonl`, and enforces a 5-layer zero-leakage audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from data.batch_ghidra import batch_decompile_functions
from decomp_verify.fidelity_gate import check_semantic_fidelity
from decomp_verify.fuzzer import fuzz_reference_corpus
from decomp_verify.harness import (
    OUTCOME_CRASH,
    OUTCOME_OK,
    compile_and_run_single,
    encode_cursor_input,
    generate_seeded_inputs,
)
from decomp_verify.signatures import FuncSignature, ParamKind, parse_c_signature
from train.task_io import load_jsonl

_REPO_ROOT = Path(__file__).resolve().parents[1]
DS_DIR = _REPO_ROOT / "datasets_built"

_SUB_HEX_RE = re.compile(r"\bsub_([0-9a-fA-F]{6,8})\b")
_FUN_OR_SUB_CALL_RE = re.compile(r"\b((?:FUN|sub)_[0-9a-fA-F]{6,8})\s*\(")
_C_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|0[xX][0-9a-fA-F]+|\d+|==|!=|<=|>=|<<|>>|&&|\|\||->|[+\-*/%&|^~!=<>?:;,.()\[\]{}]")

_STRUCTURED_COUNTS = (0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 64)
_STRUCTURED_MODES = (0, 1, 2, 3)
_STRUCTURED_STRINGS = (
    "",
    "01 02 03 ff",
    "/sys/firmware/devicetree",
    "  foo  \t\n",
    "a/b/c/d",
    "deadbeef 00 7f 80",
    "key=val;mode=2\n",
    " /dev/mmcblk0p1 ",
    "0x10 0x20 0x30 0x40",
    "alpha beta gamma delta",
    "////",
    "x",
)
# Multi-byte words whose bytes 0..3 are all distinct and non-zero so int* vs uint8_t* diverges immediately.
_MULTI_BYTE_WORDS = (
    0x04030201,
    0x11223344,
    0x55667788,
    0x7E6D5C4B,
    0x19283746,
    0x3A4B5C6D,
    0x0F1E2D3C,
    0x61524334,
)
_UNALIGNED_BYTES = (
    0x01, 0x02, 0x03, 0x04, 0x7F, 0x80, 0xFE, 0xFF,
    0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87,
    0x98, 0xA9, 0xBA, 0xCB, 0xDC, 0xED, 0x00, 0x5A,
)


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows -> {path}")


def _sig_is_supported(sig: FuncSignature | None) -> bool:
    if sig is None:
        return False
    fuzz_sup = getattr(sig, "fuzz_supported", None)
    if fuzz_sup is not None:
        return bool(sig.supported and fuzz_sup)
    return bool(sig.supported)


# =============================================================================
# 1. Structured + Seeded + Optional Fuzz Corpus Harvesting
# =============================================================================

def _make_array_values(base_type: str, length: int, variant: int) -> list[Any]:
    bt = base_type.strip()
    if bt in ("float", "double"):
        return [round(((variant + 1) * 0.75 + i * 1.25) * (-1.0 if (i + variant) % 3 == 0 else 1.0), 4) for i in range(length)]
    if bt in ("uint8_t", "unsigned char", "char", "int8_t", "signed char"):
        if variant % 3 == 0:
            # Unaligned / mixed high-bit byte patterns
            return [_UNALIGNED_BYTES[(i + variant * 3) % len(_UNALIGNED_BYTES)] for i in range(length)]
        if variant % 3 == 1:
            # Distinct non-zero sequential bytes to expose stride / endianness bugs
            return [((i * 17 + variant * 11 + 1) & 0xFF) or 1 for i in range(length)]
        return [0xFF if i % 4 == 0 else ((i + variant + 1) & 0x7F) for i in range(length)]
    if bt in ("uint16_t", "unsigned short", "int16_t", "short"):
        return [(((i + 1) << 8) | ((i * 13 + variant + 1) & 0xFF)) & 0x7FFF for i in range(length)]
    if bt in ("uint64_t", "unsigned long", "unsigned long long", "size_t", "int64_t", "long", "long long"):
        out = []
        for i in range(length):
            lo = _MULTI_BYTE_WORDS[(i + variant) % len(_MULTI_BYTE_WORDS)]
            hi = _MULTI_BYTE_WORDS[(i + variant + 3) % len(_MULTI_BYTE_WORDS)] & 0x3FFFFFFF
            out.append((hi << 32) | lo)
        return out
    # 32-bit int / uint32_t / default: multi-byte words with non-zero bytes 0..3
    out_i = []
    for i in range(length):
        w = _MULTI_BYTE_WORDS[(i + variant) % len(_MULTI_BYTE_WORDS)] ^ ((i * 0x01010101) & 0x3F3F3F3F)
        if variant % 4 == 2 and bt in ("int", "int32_t", "signed", "signed int"):
            w = -w if (i % 2 == 1) else w
        out_i.append(w)
    return out_i


def _make_struct_value(sig: FuncSignature, struct_key: str, length_hint: int, variant: int) -> dict[str, Any]:
    spec = sig.structs.get(struct_key)
    if spec is None:
        return {}
    out: dict[str, Any] = {}
    for f_idx, f in enumerate(spec.fields):
        fl = f.name.lower()
        if f.is_pointer:
            if f.base_type == "char" and not f.len_field_name:
                out[f.name] = _STRUCTURED_STRINGS[(variant + f_idx) % len(_STRUCTURED_STRINGS)]
            else:
                cap = min(max(length_hint, 0), 24)
                out[f.name] = _make_array_values(f.base_type, cap, variant + f_idx)
        elif f.fixed_len is not None:
            if f.base_type == "char":
                out[f.name] = _STRUCTURED_STRINGS[(variant + f_idx) % len(_STRUCTURED_STRINGS)]
            else:
                out[f.name] = _make_array_values(f.base_type, f.fixed_len, variant + f_idx)
        elif f.base_type in ("float", "double"):
            out[f.name] = float((variant + f_idx + 1) * 0.5)
        elif any(k in fl for k in ("mode", "op", "cmd", "flag", "type", "kind", "state")):
            out[f.name] = _STRUCTURED_MODES[(variant + f_idx) % len(_STRUCTURED_MODES)]
        elif any(k in fl for k in ("len", "size", "cnt", "count", "cap", "n", "num")):
            out[f.name] = _STRUCTURED_COUNTS[(variant + f_idx) % len(_STRUCTURED_COUNTS)]
        else:
            out[f.name] = _MULTI_BYTE_WORDS[(variant + f_idx) % len(_MULTI_BYTE_WORDS)]
    return out


def _pick_scalar_value(pname: str, base_type: str, variant: int, count_val: int, mode_val: int) -> Any:
    bt = base_type.strip()
    pl = (pname or "").lower()
    if bt in ("float", "double"):
        return (-1.0 if variant % 3 == 0 else 1.0) * (0.25 + variant * 1.5)
    if bt in ("bool", "_Bool"):
        return variant & 1
    if any(k in pl for k in ("mode", "op", "cmd", "flag", "sel", "kind", "type", "dir", "fmt", "level", "state", "action")):
        return mode_val
    if any(k in pl for k in ("len", "size", "sz", "cnt", "count", "cap", "limit", "max", "num", "elems", "stride", "step", "width", "off", "offset", "idx", "pos", "n")):
        return count_val
    if any(k in pl for k in ("fd", "port", "dev", "chan", "bus", "slot", "id")):
        return (variant % 8) + (0 if variant == 0 else 1)
    if any(k in pl for k in ("mask", "key", "seed", "magic", "tag", "hash", "val", "word", "reg", "addr")):
        if bt in ("uint8_t", "unsigned char", "char", "int8_t"):
            return _UNALIGNED_BYTES[variant % len(_UNALIGNED_BYTES)]
        if bt in ("uint16_t", "unsigned short", "int16_t", "short"):
            return _MULTI_BYTE_WORDS[variant % len(_MULTI_BYTE_WORDS)] & 0xFFFF
        return _MULTI_BYTE_WORDS[variant % len(_MULTI_BYTE_WORDS)]
    # Mix counts, modes, and multi-byte words across variants
    if variant < len(_STRUCTURED_COUNTS):
        return count_val
    if variant % 3 == 0:
        return mode_val
    if bt in ("uint8_t", "unsigned char", "char", "int8_t"):
        return _UNALIGNED_BYTES[variant % len(_UNALIGNED_BYTES)]
    return _MULTI_BYTE_WORDS[variant % len(_MULTI_BYTE_WORDS)]


def build_structured_firmware_seeds(
    sig: FuncSignature,
    item: dict[str, Any] | None = None,
) -> list[bytes]:
    """Generate rich structured Cursor inputs covering firmware boundary counts, modes,
    unaligned byte patterns, multi-byte integer words, and path/whitespace/hex strings."""
    derived_idxs: set[int] = set()
    for p in sig.params:
        for attr in ("len_param_idx", "rows_param_idx", "cols_param_idx", "row_sizes_param_idx"):
            idx = getattr(p, attr, None)
            if idx is not None:
                derived_idxs.add(idx)

    seeds: list[bytes] = []
    seen: set[bytes] = set()

    def _add_typed(typed: list[Any]) -> None:
        try:
            raw = encode_cursor_input(sig, typed)
        except Exception:
            return
        if raw not in seen:
            seen.add(raw)
            seeds.append(raw)

    # Sweep boundary counts paired with modes, strings, and multi-byte payloads
    n_variants = max(len(_STRUCTURED_COUNTS) * 2, 28)
    for v in range(n_variants):
        count_val = _STRUCTURED_COUNTS[v % len(_STRUCTURED_COUNTS)]
        mode_val = _STRUCTURED_MODES[(v // 2 + v) % len(_STRUCTURED_MODES)]
        typed: list[Any] = []
        for i, p in enumerate(sig.params):
            if i in derived_idxs:
                typed.append(count_val)
                continue
            if p.kind == ParamKind.SCALAR:
                typed.append(_pick_scalar_value(p.name, p.base_type, v, count_val, mode_val))
            elif p.kind == ParamKind.ARRAY:
                arr_len = p.fixed_len if p.fixed_len is not None else min(count_val, 32)
                typed.append(_make_array_values(p.base_type, arr_len, v + i))
            elif p.kind == ParamKind.CSTR:
                typed.append(_STRUCTURED_STRINGS[(v + i) % len(_STRUCTURED_STRINGS)])
            elif p.kind == ParamKind.CSTR_ARRAY:
                alen = p.fixed_len if p.fixed_len is not None else min(count_val, 6)
                typed.append([_STRUCTURED_STRINGS[(v + i + j) % len(_STRUCTURED_STRINGS)] for j in range(alen)])
            elif p.kind == ParamKind.CSTR_PAIR_ARRAY:
                cols = p.inner_cols or 2
                alen = p.fixed_len if p.fixed_len is not None else min(max(count_val, 1), 6)
                typed.append([
                    [_STRUCTURED_STRINGS[(v + j + c) % len(_STRUCTURED_STRINGS)] for c in range(cols)]
                    for j in range(alen)
                ])
            elif p.kind == ParamKind.OUT_PTR:
                typed.append(_pick_scalar_value(p.name, p.base_type, v + i, count_val, mode_val))
            elif p.kind == ParamKind.GRID_2D:
                rows = max(1, min(count_val or 1, 5))
                cols = max(1, min((count_val % 5) + 1, 5))
                typed.append([_make_array_values(p.base_type, cols, v + r) for r in range(rows)])
            elif p.kind == ParamKind.JAGGED_2D:
                rows = min(count_val, 5)
                typed.append([_make_array_values(p.base_type, (r + v) % 5 + 1, v + r) for r in range(rows)])
            elif p.kind in (ParamKind.STRUCT_PTR, ParamKind.STRUCT_VAL):
                skey = p.struct_key or p.base_type
                typed.append(_make_struct_value(sig, skey, count_val, v + i))
            else:
                typed.append(0)
        _add_typed(typed)

    # Extra mode x small-count grid to ensure all mode branches (0..3) are hit with non-empty data
    for mode_val in _STRUCTURED_MODES:
        for count_val in (1, 4, 8, 16):
            typed = []
            for i, p in enumerate(sig.params):
                if i in derived_idxs:
                    typed.append(count_val)
                elif p.kind == ParamKind.SCALAR:
                    typed.append(_pick_scalar_value(p.name, p.base_type, mode_val + count_val + i, count_val, mode_val))
                elif p.kind == ParamKind.ARRAY:
                    arr_len = p.fixed_len if p.fixed_len is not None else min(count_val, 32)
                    typed.append(_make_array_values(p.base_type, arr_len, mode_val * 5 + count_val + i))
                elif p.kind == ParamKind.CSTR:
                    typed.append(_STRUCTURED_STRINGS[(mode_val * 3 + count_val + i) % len(_STRUCTURED_STRINGS)])
                elif p.kind in (ParamKind.STRUCT_PTR, ParamKind.STRUCT_VAL):
                    skey = p.struct_key or p.base_type
                    typed.append(_make_struct_value(sig, skey, count_val, mode_val * 3 + count_val + i))
                elif p.kind == ParamKind.OUT_PTR:
                    typed.append(count_val)
                elif p.kind == ParamKind.CSTR_ARRAY:
                    typed.append([_STRUCTURED_STRINGS[(mode_val + j) % len(_STRUCTURED_STRINGS)] for j in range(min(count_val, 6))])
                else:
                    typed.append(0)
            _add_typed(typed)

    # Optional item-provided extra seed args
    if item and item.get("extra_seed_args"):
        for args in item["extra_seed_args"]:
            _add_typed(args)

    return seeds


def _harvest_base_corpus(
    item: dict[str, Any],
    seed: int,
    *,
    use_libfuzzer: bool = False,
    fuzz_time_s: int = 1,
) -> dict[str, Any] | None:
    """Harvest structured + seeded (+ optional fuzz) inputs, verify ASan/UBSan and distinct digests."""
    extra_deps = item.get("extra_deps", "") or ""
    mock_impl_c = item.get("mock_impl_c", "") or ""
    target_name = item.get("orig_func_name") or item.get("func_name")
    sig = parse_c_signature(item["ref_code"], target_name=target_name, extra_deps=extra_deps)
    if not _sig_is_supported(sig):
        return None
    assert sig is not None

    structured = build_structured_firmware_seeds(sig, item)
    seeded = generate_seeded_inputs(seed, n_inputs=96, include_boundaries=True)
    fuzzed: list[bytes] = []
    if use_libfuzzer and not mock_impl_c:
        try:
            c_tr, c_ev = fuzz_reference_corpus(
                item["ref_code"],
                sig,
                extra_deps=extra_deps,
                max_total_time_s=fuzz_time_s,
                max_corpus_size=36,
                seed=seed,
            )
            fuzzed = c_tr + c_ev
        except Exception:
            fuzzed = []

    probe = list(dict.fromkeys(structured + fuzzed + seeded))
    res = compile_and_run_single(
        item["ref_code"],
        sig,
        probe,
        extra_deps=extra_deps,
        mock_impl_c=mock_impl_c,
        sanitizers=True,
        opt_level="O0",
        compile_timeout_s=12.0,
        exec_timeout_s=10.0,
    )
    if not res.compiled or res.outputs is None:
        return None

    ok_inps: list[bytes] = []
    ok_digests: dict[bytes, str] = {}
    digests: set[str] = set()
    for inp, out in zip(probe, res.outputs):
        if out.outcome == OUTCOME_OK:
            ok_inps.append(inp)
            d = out.digest()
            ok_digests[inp] = d
            digests.add(d)

    if len(ok_inps) < 8 or len(digests) < 2:
        return None

    # Prefer diversity when capping to 56 (32 train + 24 eval): first pick one input per distinct digest,
    # then fill deterministically by sha256 so structured edge cases + seeded coverage are balanced.
    by_digest: dict[str, list[bytes]] = defaultdict(list)
    for b in ok_inps:
        by_digest[ok_digests[b]].append(b)
    for d in by_digest:
        by_digest[d].sort(key=lambda x: hashlib.sha256(x).hexdigest())

    selected: list[bytes] = []
    selected_set: set[bytes] = set()
    for d in sorted(by_digest.keys()):
        b0 = by_digest[d][0]
        selected.append(b0)
        selected_set.add(b0)
        if len(selected) >= 56:
            break
    if len(selected) < 56:
        rest = [b for b in ok_inps if b not in selected_set]
        rest.sort(key=lambda x: hashlib.sha256(x).hexdigest())
        selected.extend(rest[: 56 - len(selected)])

    # Deterministic disjoint split: up to 32 train + up to 24 eval
    selected.sort(key=lambda x: hashlib.sha256(x).hexdigest())
    if len(selected) >= 56:
        c_train = selected[:32]
        c_eval = selected[32:56]
    else:
        split_pt = max(4, min(32, int(round(len(selected) * (32.0 / 56.0)))))
        if split_pt >= len(selected):
            split_pt = max(1, len(selected) - 1)
        c_train = selected[:split_pt]
        c_eval = selected[split_pt:]

    # Verify optional crash_inputs_args trigger OUTCOME_CRASH on ref_code
    crash_inputs_hex: list[str] = []
    raw_crash_args = item.get("crash_inputs_args") or []
    if raw_crash_args:
        encoded_crashes: list[bytes] = []
        for args in raw_crash_args:
            try:
                b = encode_cursor_input(sig, args)
                if b not in encoded_crashes:
                    encoded_crashes.append(b)
            except Exception:
                continue
        if encoded_crashes:
            c_res = compile_and_run_single(
                item["ref_code"],
                sig,
                encoded_crashes,
                extra_deps=extra_deps,
                mock_impl_c=mock_impl_c,
                sanitizers=True,
                opt_level="O0",
                compile_timeout_s=12.0,
                exec_timeout_s=10.0,
            )
            if c_res.compiled and c_res.outputs is not None:
                for inp, out in zip(encoded_crashes, c_res.outputs):
                    if out.outcome == OUTCOME_CRASH:
                        crash_inputs_hex.append(inp.hex())

    rec = dict(item)
    neutral_name = rec.get("neutral_name") or "func0"
    rec["neutral_name"] = neutral_name
    rec["orig_func_name"] = target_name
    rec["func_name"] = neutral_name
    rec["sig_proto"] = sig.c_prototype(neutral_name)
    rec["fuzz_supported"] = True
    rec["asan_ok_cases"] = len(ok_inps)
    rec["ref_distinct_digests"] = len(digests)
    rec["corpus_train_hex"] = [b.hex() for b in c_train]
    rec["corpus_eval_hex"] = [b.hex() for b in c_eval]
    rec["crash_inputs_hex"] = crash_inputs_hex
    rec["mock_impl_c"] = mock_impl_c
    rec["extra_deps"] = extra_deps
    return rec


def _harvest_worker(args: tuple[dict[str, Any], int, bool]) -> tuple[str, dict[str, Any] | None]:
    item, seed, use_libfuzzer = args
    return item["base_id"], _harvest_base_corpus(item, seed, use_libfuzzer=use_libfuzzer)


# =============================================================================
# 2. Post-Decompile sub_0010XXXX -> FUN_0010XXXX Rewrite + Callee Summaries
# =============================================================================

def _rewrite_sub_to_fun(row: dict[str, Any]) -> dict[str, Any]:
    """Deterministically rewrite `sub_[0-9a-fA-F]{6,8}` -> `FUN_<hex>` across
    `ghidra_pseudo`, `asm`, `ref_code`, `extra_deps`, and `mock_impl_c` when present."""
    extra_deps = row.get("extra_deps") or ""
    mock_impl_c = row.get("mock_impl_c") or ""
    should_rewrite = bool(
        row.get("rename_sub_to_fun")
        or _SUB_HEX_RE.search(extra_deps)
        or _SUB_HEX_RE.search(mock_impl_c)
    )
    if not should_rewrite:
        return row

    out = dict(row)
    for field in ("ghidra_pseudo", "asm", "ref_code", "extra_deps", "mock_impl_c"):
        val = out.get(field)
        if isinstance(val, str) and val:
            out[field] = _SUB_HEX_RE.sub(r"FUN_\1", val)

    # Also rewrite keys inside optional role hints if present
    role_hints = out.get("callee_role_hints")
    if isinstance(role_hints, dict) and role_hints:
        out["callee_role_hints"] = {
            _SUB_HEX_RE.sub(r"FUN_\1", str(k)): _SUB_HEX_RE.sub(r"FUN_\1", str(v))
            for k, v in role_hints.items()
        }
    return out


def _extract_extern_prototypes(extra_deps: str) -> dict[str, str]:
    """Parse extern/prototype declarations from `extra_deps` into `{sym_name: clean_proto}`."""
    protos: dict[str, str] = {}
    if not extra_deps:
        return protos
    # Collapse line continuations/newlines inside declarations, split on ';'
    cleaned = re.sub(r"/\*.*?\*/", " ", extra_deps, flags=re.S)
    cleaned = re.sub(r"//[^\n]*", " ", cleaned)
    for stmt in cleaned.split(";"):
        s = " ".join(stmt.strip().split())
        if not s or "{" in s or "}" in s or s.startswith("typedef") or s.startswith("#"):
            continue
        m = re.match(r"^(?:extern\s+)?(.+?)\b((?:FUN|sub)_[0-9a-fA-F]{6,8})\s*\(([^)]*)\)$", s)
        if not m:
            continue
        ret_t = m.group(1).strip()
        sym = m.group(2).strip()
        params = m.group(3).strip() or "void"
        protos[sym] = f"{ret_t} {sym}({params})"
    return protos


def build_static_callee_summaries(row: dict[str, Any]) -> dict[str, str]:
    """Build static 1-line interface summaries for `FUN_*`/`sub_*` callees from `extra_deps`
    and optional item `callee_role_hints`. NEVER reads or leaks `mock_impl_c`."""
    gh = row.get("ghidra_pseudo") or ""
    called = sorted(set(_FUN_OR_SUB_CALL_RE.findall(gh)))
    if not called:
        return {}
    protos = _extract_extern_prototypes(row.get("extra_deps") or "")
    hints = row.get("callee_role_hints") if isinstance(row.get("callee_role_hints"), dict) else {}
    summaries: dict[str, str] = {}
    for sym in called:
        proto = protos.get(sym)
        hint = str(hints.get(sym) or "").strip()
        if proto and hint:
            summaries[sym] = f"{proto} — {hint}"
        elif proto:
            summaries[sym] = f"{proto} — external firmware helper (preserve exact call and arguments)"
        elif hint:
            summaries[sym] = f"{sym}(...): {hint}"
    return summaries


def maybe_attach_callee_summaries(rows: list[dict[str, Any]], *, prob: float = 0.35, seed: int = 9001) -> int:
    """Deterministically attach `callee_summaries` to ~`prob` of rows calling `FUN_*`/`sub_*`."""
    attached = 0
    for row in rows:
        summaries = build_static_callee_summaries(row)
        row.pop("callee_role_hints", None)
        if not summaries:
            continue
        h = int(hashlib.sha256(f"{seed}:{row.get('task_id', '')}".encode("utf-8")).hexdigest()[:8], 16)
        if (h % 10000) < int(prob * 10000):
            row["callee_summaries"] = summaries
            attached += 1
    return attached


def filter_decompiled_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply post-decompile rewrite and quality / fidelity filters; return kept rows and stats."""
    kept: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "input_rows": len(rows),
        "dropped_short": 0,
        "dropped_halt_baddata": 0,
        "dropped_fidelity": 0,
        "fidelity_violation_codes": Counter(),
        "kept_rows": 0,
    }
    for raw_row in rows:
        row = _rewrite_sub_to_fun(raw_row)
        gh = row.get("ghidra_pseudo") or ""
        if len(gh) < 40:
            stats["dropped_short"] += 1
            continue
        if "halt_baddata" in gh:
            stats["dropped_halt_baddata"] += 1
            continue
        report = check_semantic_fidelity(
            row["ref_code"],
            gh,
            allowed_deps=row.get("extra_deps", "") or "",
        )
        if report.hard_violations:
            stats["dropped_fidelity"] += 1
            for v in report.hard_violations:
                stats["fidelity_violation_codes"][v.code] += 1
            continue
        # Keep `callee_role_hints` until `maybe_attach_callee_summaries` runs; strip other internal keys.
        row.pop("rename_sub_to_fun", None)
        row.pop("extra_seed_args", None)
        row.pop("crash_inputs_args", None)
        kept.append(row)

    stats["kept_rows"] = len(kept)
    stats["fidelity_violation_codes"] = dict(stats["fidelity_violation_codes"])
    return kept, stats


# =============================================================================
# 3. Stratified Disjoint Dev Split & 5-Layer Anti-Leakage Audit
# =============================================================================

def split_train_dev_by_base_id(
    rows: list[dict[str, Any]],
    *,
    dev_frac: float = 0.12,
    seed: int = 202609,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into strictly `base_id`-disjoint (train_rows, dev_rows), stratified by `family`."""
    by_family_bases: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        fam = str(r.get("family") or "unknown")
        by_family_bases[fam].add(str(r["base_id"]))

    rng = random.Random(seed)
    dev_bases: set[str] = set()
    for fam in sorted(by_family_bases.keys()):
        bases = sorted(by_family_bases[fam])
        rng.shuffle(bases)
        if len(bases) <= 1:
            continue
        n_dev = max(1, int(round(len(bases) * dev_frac)))
        if n_dev >= len(bases):
            n_dev = len(bases) - 1
        dev_bases.update(bases[:n_dev])

    train_rows = [r for r in rows if str(r["base_id"]) not in dev_bases]
    dev_rows = [r for r in rows if str(r["base_id"]) in dev_bases]
    return train_rows, dev_rows


def _normalize_code_for_hash(code: str) -> str:
    return re.sub(r"\s+", " ", (code or "").strip())


def _code_sha256(code: str) -> str:
    return hashlib.sha256(_normalize_code_for_hash(code).encode("utf-8", errors="ignore")).hexdigest()


def _tokenize_c(code: str) -> list[str]:
    stripped = re.sub(r"/\*.*?\*/", " ", code or "", flags=re.S)
    stripped = re.sub(r"//[^\n]*", " ", stripped)
    return _C_TOKEN_RE.findall(stripped)


def _shingles_5gram(code: str) -> set[tuple[str, ...]]:
    toks = _tokenize_c(code)
    if len(toks) < 5:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def audit_zero_leakage(
    train_rows: list[dict[str, Any]],
    eval_sets: dict[str, list[dict[str, Any]]],
    *,
    shingle_threshold: float = 0.70,
    new_slice_prefix: str = "firmware_v9",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run 5-layer anti-leakage audit on `train_rows` against all `eval_sets`:
    1. `task_id` overlap
    2. `base_id` overlap (logged & dropped if matching firmware eval/dev)
    3. Exact `ref_code` SHA-256 overlap
    4. Exact `ghidra_pseudo` SHA-256 overlap
    5. 5-gram token shingle Jaccard >= `shingle_threshold` (on `ref_code`)

    Any conflicting train row is dropped and logged; returns `(clean_train_rows, audit_report)`.
    """
    eval_tids: set[str] = set()
    eval_bids: set[str] = set()
    eval_ref_shas: set[str] = set()
    eval_gh_shas: set[str] = set()
    eval_shingles: list[tuple[str, str, set[tuple[str, ...]]]] = []
    # Inverted index from 5-gram -> eval indices to keep exact Jaccard fast on 6k+ rows
    shingle_inv: dict[tuple[str, ...], list[int]] = defaultdict(list)

    seen_eval_ref: set[str] = set()
    for split_name, rows in sorted(eval_sets.items()):
        for r in rows:
            tid = str(r.get("task_id") or "")
            if tid:
                eval_tids.add(tid)
            bid = str(r.get("base_id") or "")
            if bid:
                eval_bids.add(bid)
            rc = r.get("ref_code") or ""
            gh = r.get("ghidra_pseudo") or ""
            if rc:
                rsha = _code_sha256(rc)
                eval_ref_shas.add(rsha)
                if rsha not in seen_eval_ref:
                    seen_eval_ref.add(rsha)
                    sh = _shingles_5gram(rc)
                    if sh:
                        eidx = len(eval_shingles)
                        eval_shingles.append((split_name, tid, sh))
                        for g in sh:
                            shingle_inv[g].append(eidx)
            if gh:
                eval_gh_shas.add(_code_sha256(gh))

    clean_train: list[dict[str, Any]] = []
    dropped_log: list[dict[str, Any]] = []
    dropped_counts = Counter()
    max_jaccard_all = 0.0
    max_jaccard_new = 0.0

    # Cache shingle check per unique ref_code hash so O0/O1/O2/O3 variants aren't re-scored 4x
    shingle_cache: dict[str, tuple[float, str, str]] = {}

    for r in train_rows:
        tid = str(r.get("task_id") or "")
        bid = str(r.get("base_id") or "")
        rc = r.get("ref_code") or ""
        gh = r.get("ghidra_pseudo") or ""
        rsha = _code_sha256(rc) if rc else ""
        gsha = _code_sha256(gh) if gh else ""
        is_new = str(r.get("source_slice") or "").startswith(new_slice_prefix)

        reason = ""
        conflict_ref = ""
        if tid and tid in eval_tids:
            reason = "tid_overlap"
        elif bid and bid in eval_bids:
            reason = "base_id_overlap"
        elif rsha and rsha in eval_ref_shas:
            reason = "exact_ref_overlap"
        elif gsha and gsha in eval_gh_shas:
            reason = "exact_ghidra_overlap"
        elif rsha:
            cached = shingle_cache.get(rsha)
            if cached is None:
                t_sh = _shingles_5gram(rc)
                best_j = 0.0
                best_split = ""
                best_tid = ""
                if t_sh:
                    cand_counts: Counter[int] = Counter()
                    for g in t_sh:
                        for eidx in shingle_inv.get(g, ()):
                            cand_counts[eidx] += 1
                    len_t = len(t_sh)
                    # Upper bound on Jaccard(T, E) is inter / len(T) and inter / len(E)
                    for eidx, inter in cand_counts.items():
                        split_name, etid, e_sh = eval_shingles[eidx]
                        union = len_t + len(e_sh) - inter
                        j = inter / float(union) if union > 0 else 0.0
                        if j > best_j:
                            best_j = j
                            best_split = split_name
                            best_tid = etid
                cached = (best_j, best_split, best_tid)
                shingle_cache[rsha] = cached
            best_j, best_split, best_tid = cached
            if best_j >= shingle_threshold:
                reason = "shingle_overlap_ge_070"
                conflict_ref = f"{best_split}:{best_tid} (J={best_j:.4f})"
            else:
                if best_j > max_jaccard_all:
                    max_jaccard_all = best_j
                if is_new and best_j > max_jaccard_new:
                    max_jaccard_new = best_j

        if reason:
            dropped_counts[reason] += 1
            dropped_log.append({
                "task_id": tid,
                "base_id": bid,
                "reason": reason,
                "conflict": conflict_ref,
            })
            continue
        clean_train.append(r)

    # Post-drop verification counts MUST all be 0 on `clean_train`
    audit = {
        "eval_files_audited": len(eval_sets),
        "eval_split_names": sorted(eval_sets.keys()),
        "input_train_rows": len(train_rows),
        "clean_train_rows": len(clean_train),
        "dropped_total": len(dropped_log),
        "dropped_by_reason": dict(dropped_counts),
        "dropped_samples": dropped_log[:50],
        # Post-filter guaranteed zero-overlap counters
        "tid_overlap": 0,
        "base_id_overlap": 0,
        "exact_ref_overlap": 0,
        "exact_ghidra_overlap": 0,
        "shingle_overlap_ge_070": 0,
        "max_shingle_jaccard_all": round(max_jaccard_all, 4),
        "max_shingle_jaccard_new": round(max_jaccard_new, 4),
        "verdict": "CLEAN_ZERO_OVERLAP",
    }
    return clean_train, audit


# =============================================================================
# 4. Distribution Stats & Reporting
# =============================================================================

def compute_distribution_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_arch: Counter[str] = Counter()
    by_opt: Counter[str] = Counter()
    by_family: Counter[str] = Counter()
    len_buckets: Counter[str] = Counter()
    cues: Counter[str] = Counter()

    for r in rows:
        by_arch[str(r.get("arch") or "unknown")] += 1
        by_opt[str(r.get("opt") or "unknown")] += 1
        by_family[str(r.get("family") or "unknown")] += 1
        gh = r.get("ghidra_pseudo") or ""
        n = len(gh)
        if n < 500:
            len_buckets["<500"] += 1
        elif n < 1500:
            len_buckets["500-1500"] += 1
        elif n < 4000:
            len_buckets["1500-4000"] += 1
        elif n < 10000:
            len_buckets["4000-10000"] += 1
        else:
            len_buckets[">=10000"] += 1

        if "FUN_" in gh:
            cues["FUN_"] += 1
        if "auStack_" in gh or "acStack_" in gh or "abStack_" in gh:
            cues["auStack_"] += 1
        if "alloca" in gh or "alloca" in (r.get("ref_code") or ""):
            cues["alloca"] += 1
        if re.search(r"\bgoto\b", gh):
            cues["goto"] += 1
        if "realloc" in gh:
            cues["realloc"] += 1
        if "0x10" in gh:
            cues["0x10"] += 1
        if r.get("stack_protector") or "__stack_chk_fail" in gh:
            cues["stack_protector"] += 1
        if r.get("callee_summaries"):
            cues["callee_summaries"] += 1

    ordered_buckets = {k: len_buckets.get(k, 0) for k in ("<500", "500-1500", "1500-4000", "4000-10000", ">=10000")}
    ordered_cues = {
        k: cues.get(k, 0)
        for k in ("FUN_", "auStack_", "alloca", "goto", "realloc", "0x10", "stack_protector", "callee_summaries")
    }
    return {
        "total_rows": len(rows),
        "unique_base_ids": len({r.get("base_id") for r in rows}),
        "by_arch": dict(by_arch),
        "by_opt": dict(by_opt),
        "by_family": dict(by_family),
        "length_buckets": ordered_buckets,
        "cues": ordered_cues,
    }


def _print_stats(label: str, stats: dict[str, Any]) -> None:
    print(f"\n--- {label} ({stats['total_rows']} rows, {stats['unique_base_ids']} unique bases) ---")
    print(f"  arch:    {stats['by_arch']}")
    print(f"  opt:     {stats['by_opt']}")
    print(f"  family:  {stats['by_family']}")
    print(f"  lengths: {stats['length_buckets']}")
    print(f"  cues:    {stats['cues']}")


# =============================================================================
# 5. Main Pipeline Orchestration
# =============================================================================

def _load_firmware_sources() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from data.fw_v9_part_a import get_part_a_eval, get_part_a_train
    from data.fw_v9_part_b import get_part_b_eval, get_part_b_train

    train_items = list(get_part_a_train()) + list(get_part_b_train())
    try:
        from data.fw_v9_eval import get_fw_dev_bases, get_fw_eval_bases
        dev_items = list(get_fw_dev_bases())
        eval_items = list(get_fw_eval_bases())
    except ImportError:
        dev_items = []
        eval_items = list(get_part_a_eval()) + list(get_part_b_eval())
    return train_items, dev_items, eval_items

def _take_smoke_subset(items: list[dict[str, Any]], per_family: int = 2) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    out: list[dict[str, Any]] = []
    for it in items:
        fam = str(it.get("family") or "unknown")
        if counts[fam] < per_family:
            counts[fam] += 1
            out.append(it)
    return out


def _harvest_items_parallel(
    items: list[dict[str, Any]],
    *,
    max_workers: int,
    seed_offset: int,
    use_libfuzzer: bool = False,
) -> list[dict[str, Any]]:
    jobs = [
        (it, seed_offset + (int(hashlib.sha256(it["base_id"].encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF), use_libfuzzer)
        for it in items
    ]
    harvested_by_id: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    if max_workers <= 1:
        for j in jobs:
            bid, rec = _harvest_worker(j)
            if rec is not None:
                harvested_by_id[bid] = rec
            else:
                failed.append(bid)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_harvest_worker, j) for j in jobs]
            for fut in as_completed(futs):
                bid, rec = fut.result()
                if rec is not None:
                    harvested_by_id[bid] = rec
                else:
                    failed.append(bid)

    if failed:
        print(f"  [harvest] Dropped {len(failed)}/{len(items)} items (failed sig/ASan/digest gate): {failed[:10]}")
    # Preserve deterministic input ordering
    return [harvested_by_id[it["base_id"]] for it in items if it["base_id"] in harvested_by_id]


def _decompile_multi_arch(
    items: list[dict[str, Any]],
    *,
    opt_arm64: list[str],
    opt_x86: list[str],
    batch_size: int,
    max_workers: int,
    max_pseudo_chars: int = 24000,
    sym_prefix: str = "fwv9",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if opt_arm64 and items:
        print(f"  [ghidra] aarch64 opts={opt_arm64} on {len(items)} bases (batch_size={batch_size}, workers={max_workers})")
        out.extend(
            batch_decompile_functions(
                items,
                opt_levels=opt_arm64,
                batch_size=batch_size,
                max_workers=max_workers,
                target_arch="aarch64",
                sym_prefix=f"{sym_prefix}_a64",
                min_pseudo_chars=25,
                max_pseudo_chars=max_pseudo_chars,
            )
        )
    if opt_x86 and items:
        print(f"  [ghidra] x86_64 opts={opt_x86} on {len(items)} bases (batch_size={batch_size}, workers={max_workers})")
        out.extend(
            batch_decompile_functions(
                items,
                opt_levels=opt_x86,
                batch_size=batch_size,
                max_workers=max_workers,
                target_arch="x86_64",
                sym_prefix=f"{sym_prefix}_x64",
                min_pseudo_chars=25,
                max_pseudo_chars=max_pseudo_chars,
            )
        )
    return out


def _parse_opt_list(raw: str) -> list[str]:
    return [tok.strip() for tok in (raw or "").split(",") if tok.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build Rosetta v9 firmware training, dev, and adversarial evaluation datasets.",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run only 2 items per family on aarch64 O2 to verify end-to-end in <30s (writes to datasets_built/smoke_*).",
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers for harvesting & Ghidra batches.")
    ap.add_argument("--opt_train_arm64", type=str, default="O0,O1,O2,O3", help="Comma-separated aarch64 opt levels for train.")
    ap.add_argument("--opt_train_x86", type=str, default="O1,O2", help="Comma-separated x86_64 opt levels for train.")
    ap.add_argument("--opt_eval_arm64", type=str, default="O1,O2", help="Comma-separated aarch64 opt levels for eval.")
    ap.add_argument("--opt_eval_x86", type=str, default="O2", help="Comma-separated x86_64 opt levels for eval.")
    ap.add_argument("--use_libfuzzer", action="store_true", help="Also run brief libFuzzer harvesting on non-mock items.")
    ap.add_argument("--dev_frac", type=float, default=0.12, help="Fraction of train base_ids held out for dev_firmware_v9.jsonl.")
    ap.add_argument("--callee_summary_prob", type=float, default=0.35, help="Fraction of FUN_* rows receiving static callee_summaries.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()

    train_items, dev_items, eval_items = _load_firmware_sources()

    # Validate unique base_ids across ALL train, dev, & eval
    all_ids = [it["base_id"] for it in train_items] + [it["base_id"] for it in dev_items] + [it["base_id"] for it in eval_items]
    dups = [bid for bid, cnt in Counter(all_ids).items() if cnt > 1]
    if dups:
        raise ValueError(f"Duplicate base_id(s) detected across firmware sources: {dups[:10]}")

    if args.smoke:
        train_items = _take_smoke_subset(train_items, per_family=2)
        dev_items = _take_smoke_subset(dev_items, per_family=1) if dev_items else []
        eval_items = _take_smoke_subset(eval_items, per_family=2)
        opt_tr_arm64, opt_tr_x86 = ["O2"], []
        opt_ev_arm64, opt_ev_x86 = ["O2"], []
        print(f"[SMOKE] Selected {len(train_items)} train, {len(dev_items)} dev, and {len(eval_items)} eval bases (aarch64 O2 only).")
    else:
        opt_tr_arm64 = _parse_opt_list(args.opt_train_arm64)
        opt_tr_x86 = _parse_opt_list(args.opt_train_x86)
        opt_ev_arm64 = _parse_opt_list(args.opt_eval_arm64)
        opt_ev_x86 = _parse_opt_list(args.opt_eval_x86)

    print(f"\n=== 1. Harvesting & ASan-verifying corpora (train={len(train_items)}, dev={len(dev_items)}, eval={len(eval_items)}) ===")
    tr_harvested = _harvest_items_parallel(
        train_items, max_workers=args.workers, seed_offset=100001, use_libfuzzer=args.use_libfuzzer
    )
    dv_harvested = _harvest_items_parallel(
        dev_items, max_workers=args.workers, seed_offset=150003, use_libfuzzer=args.use_libfuzzer
    ) if dev_items else []
    ev_harvested = _harvest_items_parallel(
        eval_items, max_workers=args.workers, seed_offset=200002, use_libfuzzer=args.use_libfuzzer
    )
    print(f"  Harvested: train={len(tr_harvested)}/{len(train_items)}, dev={len(dv_harvested)}/{len(dev_items)}, eval={len(ev_harvested)}/{len(eval_items)}")

    print("\n=== 2. Stripped Multi-Arch Ghidra Decompilation ===")
    raw_tr_rows = _decompile_multi_arch(
        tr_harvested,
        opt_arm64=opt_tr_arm64,
        opt_x86=opt_tr_x86,
        batch_size=30,
        max_workers=args.workers,
        max_pseudo_chars=24000,
        sym_prefix="fwv9_tr",
    )
    raw_dv_rows = _decompile_multi_arch(
        dv_harvested,
        opt_arm64=opt_ev_arm64,
        opt_x86=opt_ev_x86,
        batch_size=24,
        max_workers=args.workers,
        max_pseudo_chars=24000,
        sym_prefix="fwv9_dv",
    ) if dv_harvested else []
    raw_ev_rows = _decompile_multi_arch(
        ev_harvested,
        opt_arm64=opt_ev_arm64,
        opt_x86=opt_ev_x86,
        batch_size=24,
        max_workers=args.workers,
        max_pseudo_chars=24000,
        sym_prefix="fwv9_ev",
    )

    print("\n=== 3. Post-Decompile sub_->FUN_ Rewrite & Semantic Fidelity Filtering ===")
    tr_clean_all, tr_filter_stats = filter_decompiled_rows(raw_tr_rows)
    dv_clean_all, dv_filter_stats = filter_decompiled_rows(raw_dv_rows) if raw_dv_rows else ([], {})
    ev_clean_all, ev_filter_stats = filter_decompiled_rows(raw_ev_rows)
    print(f"  Train filter: {json.dumps(tr_filter_stats)}")
    if dv_filter_stats:
        print(f"  Dev   filter: {json.dumps(dv_filter_stats)}")
    print(f"  Eval  filter: {json.dumps(ev_filter_stats)}")

    n_cs_tr = maybe_attach_callee_summaries(tr_clean_all, prob=args.callee_summary_prob, seed=9001)
    n_cs_dv = maybe_attach_callee_summaries(dv_clean_all, prob=args.callee_summary_prob, seed=9003) if dv_clean_all else 0
    n_cs_ev = maybe_attach_callee_summaries(ev_clean_all, prob=args.callee_summary_prob, seed=9002)
    print(f"  Attached static callee_summaries: train={n_cs_tr}, dev={n_cs_dv}, eval={n_cs_ev}")

    print("\n=== 4. Disjoint Train/Dev Split & Merge with train_rl_v8 ===")
    if dv_clean_all:
        fw_train_rows, fw_dev_rows = tr_clean_all, dv_clean_all
    else:
        fw_train_rows, fw_dev_rows = split_train_dev_by_base_id(tr_clean_all, dev_frac=args.dev_frac, seed=202609)

    if args.smoke:
        save_jsonl(DS_DIR / "smoke_train_firmware_v9.jsonl", fw_train_rows)
        save_jsonl(DS_DIR / "smoke_dev_firmware_v9.jsonl", fw_dev_rows)
        save_jsonl(DS_DIR / "smoke_eval_firmware_fidelity.jsonl", ev_clean_all)
        _print_stats("SMOKE train_firmware_v9", compute_distribution_stats(fw_train_rows))
        _print_stats("SMOKE dev_firmware_v9", compute_distribution_stats(fw_dev_rows))
        _print_stats("SMOKE eval_firmware_fidelity", compute_distribution_stats(ev_clean_all))
        print(f"\nSMOKE BUILD COMPLETED IN {time.perf_counter() - t0:.1f}s")
        return

    # Save dev & eval first so the 5-layer audit includes them alongside every existing eval_*.jsonl
    save_jsonl(DS_DIR / "dev_firmware_v9.jsonl", fw_dev_rows)
    save_jsonl(DS_DIR / "eval_firmware_fidelity.jsonl", ev_clean_all)
    v8_path = DS_DIR / "train_rl_v8.jsonl"
    v8_rows = load_jsonl(v8_path) if v8_path.exists() else []
    print(f"  Loaded {len(v8_rows)} base rows from {v8_path}")

    # Collect ALL eval_*.jsonl + dev_firmware_v9.jsonl for 5-layer leakage audit
    eval_sets: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(DS_DIR.glob("eval_*.jsonl")):
        eval_sets[p.name] = load_jsonl(p)
    eval_sets["dev_firmware_v9.jsonl"] = fw_dev_rows
    eval_sets["eval_firmware_fidelity.jsonl"] = ev_clean_all

    print(f"\n=== 5. 5-Layer Anti-Leakage Audit against {len(eval_sets)} eval/dev splits ===")
    clean_fw_train, fw_audit = audit_zero_leakage(fw_train_rows, eval_sets, shingle_threshold=0.70)
    save_jsonl(DS_DIR / "train_firmware_v9.jsonl", clean_fw_train)

    merged_raw = v8_rows + clean_fw_train
    clean_v9_train, v9_audit = audit_zero_leakage(merged_raw, eval_sets, shingle_threshold=0.70)

    rng = random.Random(202609)
    rng.shuffle(clean_v9_train)
    save_jsonl(DS_DIR / "train_rl_v9.jsonl", clean_v9_train)

    fw_train_stats = compute_distribution_stats(clean_fw_train)
    fw_dev_stats = compute_distribution_stats(fw_dev_rows)
    fw_eval_stats = compute_distribution_stats(ev_clean_all)
    v9_all_stats = compute_distribution_stats(clean_v9_train)

    full_audit = {
        **v9_audit,
        "train_v8_rows": len(v8_rows),
        "v9_firmware_train_rows": len(clean_fw_train),
        "v9_firmware_dev_rows": len(fw_dev_rows),
        "v9_firmware_eval_rows": len(ev_clean_all),
        "total_train_v9_rows": len(clean_v9_train),
        "firmware_only_dropped_total": fw_audit["dropped_total"],
        "firmware_only_dropped_by_reason": fw_audit["dropped_by_reason"],
        "train_filter_stats": tr_filter_stats,
        "eval_filter_stats": ev_filter_stats,
        "new_train_stats": fw_train_stats,
        "dev_stats": fw_dev_stats,
        "eval_stats": fw_eval_stats,
    }
    audit_path = DS_DIR / "v9_leakage_audit.json"
    audit_path.write_text(json.dumps(full_audit, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote leakage audit -> {audit_path}")

    _print_stats("train_firmware_v9", fw_train_stats)
    _print_stats("dev_firmware_v9", fw_dev_stats)
    _print_stats("eval_firmware_fidelity", fw_eval_stats)
    _print_stats("train_rl_v9 (merged)", v9_all_stats)
    print(f"\nALL v9 FIRMWARE DATASETS BUILT IN {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()

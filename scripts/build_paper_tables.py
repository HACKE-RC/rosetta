"""Generate verified paper_data.json directly from raw evaluation JSONs.

Guarantees:
- ZERO hand-copying or double-rounding errors (every percentage computed directly from raw k/N counts)
- Exact CP + CA == 100.00% function-level identity
- Exact 95% bootstrap CIs and two-sided exact McNemar p-values (loaded from stat_tests.json)
- Complete 8-benchmark aggregation (including SK2Decompile-6.7B, AutoDecompiler-6.7B, LLM4Decompile-6.7B)
- True 3-seed mean +/- std across rl_v2_main_s200 (seed 42), rl_v2_seed2_1turn (seed 2026), rl_v2_seed3_1turn (seed 777)
- HumanEval Track A / Track B / Track C indexing + automatic discovery of future v3_* runs
- v3 corpus leakage audit (datasets_built/v3_leakage_audit.json) & Wave-1 anti-hacking audit
- Strict backwards compatibility with every key read by PAPER.typ
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path("/home/rc/decomp-rl")
EVALS = REPO / "runs/evals"
RUNS = REPO / "runs"
DATASETS = REPO / "datasets_built"

ALL_8_SPLITS = [
    "humaneval_fullabi",
    "mbpp",
    "github2025",
    "exebench_test",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
    "realworld_cve",
]

OOD_4_SPLITS = [
    "realworld_cve",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
]

BENCH_7_SPLITS = [
    "mbpp",
    "github2025",
    "exebench_test",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
    "realworld_cve",
]

AUTO_PREFIXES = ("v3_", "w2_", "w3_")

V4_AND_FRONTIER_MODEL_TAGS = [
    "base_8bench_nosig_1shot_think8k",
    "v4_direct_s40_8bench_nosig_1shot",
    "rosetta_8bench_nosig_1shot",
    "v4_flagship_8bench_sig_1shot_think8k",
    "rosetta_plus_8bench_e55",
    "rosetta_plus_8bench_e95",
    "rosetta_plus_7bench_e55",
    "rosetta_plus_7bench_e95",
    "omp_opus55_ood_nosig_1shot",
    "omp_astra_ood_nosig_1shot",
]

V4_AND_FRONTIER_HE_TAGS = [
    "v4_probe_base_track_b_nosig_1shot_think8k",
    "v4_probe_base_track_a_nosig_1shot_think8k",
    "base_8bench_nosig_1shot_think8k",
    "v4_direct_s40_track_b_nosig_1shot",
    "v4_direct_s40_track_a_nosig_1shot",
    "v4_direct_s40_8bench_nosig_1shot",
    "v4_think_s60_track_b_nosig_1shot_think8k",
    "v4_think_s60_track_a_nosig_1shot_think8k",
    "rosetta_8bench_nosig_1shot",
    "v4_flagship_8bench_sig_1shot_think8k",
    "rosetta_plus_track_b_e35",
    "rosetta_plus_track_a_e35",
    "rosetta_plus_track_b_e55",
    "rosetta_plus_track_a_e55",
    "rosetta_plus_track_b_e95",
    "rosetta_plus_track_a_e95",
    "omp_opus55_track_b_nosig_1shot",
    "omp_opus55_ood_nosig_1shot",
    "omp_astra_track_b_nosig_1shot",
]

V4_TRAINING_RUNS = [
    ("rl_v4_think_s100", "Rosetta", "thinking"),
    ("rl_v4_direct_s140", "Rosetta-Fast", "direct"),
]

PUBLISHED_SOTA_ANCHORS = [
    {"id": "deepseek_v4_ida", "label": "DeepSeek-V4 (IDA Pro)", "decompiler": "IDA Pro", "re_exe_pct": 71.95, "setting": "single-pass"},
    {"id": "sk2decompile_6.7b_ida", "label": "SK2Decompile-6.7B (IDA Pro)", "decompiler": "IDA Pro", "re_exe_pct": 69.0, "setting": "single-pass"},
    {"id": "codex_ida", "label": "Codex (IDA asm)", "decompiler": "IDA Pro", "re_exe_pct": 66.3, "re_exe_pct_exact": 66.34, "setting": "single-pass"},
    {"id": "autodecompiler_30b", "label": "AutoDecompiler-30B (3-turn)", "decompiler": "Ghidra", "re_exe_pct": 64.1, "setting": "3-turn"},
    {"id": "gpt56_ida", "label": "GPT-5.6 (IDA asm)", "decompiler": "IDA Pro", "re_exe_pct": 60.1, "re_exe_pct_exact": 60.06, "setting": "single-pass"},
    {"id": "sk2decompile_6.7b_ghidra", "label": "SK2Decompile-6.7B (Ghidra)", "decompiler": "Ghidra", "re_exe_pct": 59.0, "re_exe_pct_exact": 58.99, "setting": "single-pass"},
    {"id": "llm4decompile_6.7b_ghidra", "label": "LLM4Decompile-6.7B (Ghidra)", "decompiler": "Ghidra", "re_exe_pct": 47.3, "re_exe_pct_exact": 47.26, "setting": "single-pass"},
]


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def fmt_p(p: float) -> str:
    if p < 1e-99:
        return "<10^-99"
    if p < 0.0001:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        return f"{mant:.1f}e{exp}"
    return f"{p:.4f}"


_RAW_GHIDRA_FUZZ_ANCHOR: dict[str, set[str]] | None = None

ASM_ONLY_PROBE_CANONICAL = [
    "probe_asm_only_base_1turn",
    "probe_asm_only_v3s80_1turn",
    "probe_asm_only_v3s80_bon4",
]

V3_TRAINING_RUNS = [
    "rl_v3_warm_s160",
    "rl_v3_sota_s240",
    "cegar_rl_v3_warm_s50",
]


def _get_raw_ghidra_fuzz_anchor() -> dict[str, set[str]]:
    """Load and cache the exact 1,437 fuzz-applicable task IDs anchored by raw_ghidra across ALL_8_SPLITS."""
    global _RAW_GHIDRA_FUZZ_ANCHOR
    if _RAW_GHIDRA_FUZZ_ANCHOR is None:
        anchor: dict[str, set[str]] = {}
        for sp in ALL_8_SPLITS:
            rp = EVALS / "raw_ghidra" / f"{sp}_records.jsonl"
            if rp.exists():
                anchor[sp] = {
                    r["task_id"] for r in _load_jsonl(rp) if r["greedy"].get("fuzz_applicable")
                }
        _RAW_GHIDRA_FUZZ_ANCHOR = anchor
    return _RAW_GHIDRA_FUZZ_ANCHOR


def _extract_run_meta(sjson: dict[str, Any]) -> dict[str, Any]:
    sargs = sjson.get("args", {}) if isinstance(sjson.get("args"), dict) else {}
    splits = sjson.get("splits", {}) if isinstance(sjson.get("splits"), dict) else {}
    first_sp = next(iter(splits.values()), {}) if splits else {}
    if not isinstance(first_sp, dict):
        first_sp = {}

    def _g(key: str, default: Any = None) -> Any:
        if key in sargs and sargs[key] is not None:
            return sargs[key]
        if key in first_sp and first_sp[key] is not None:
            return first_sp[key]
        return default

    return {
        "no_signature": bool(_g("no_signature", False)),
        "include_asm": bool(_g("include_asm", False)),
        "asm_only": bool(_g("asm_only", False)),
        "include_param_regs": bool(_g("include_param_regs", False)),
        "drop_rodata": bool(_g("drop_rodata", False)),
        "best_of_n": _g("best_of_n"),
        "cegar_turns": _g("cegar_turns"),
        "cegar_branch_k": _g("cegar_branch_k"),
        "hybrid_cegar_effort": _g("hybrid_cegar_effort"),
        "effort": _g("effort"),
        "thinking_mode": _g("thinking_mode") or sjson.get("thinking"),
        "budget_forcing": bool(_g("budget_forcing", False)),
        "checkpoint": sjson.get("checkpoint") or sargs.get("checkpoint") or sjson.get("model") or "",
        "mode": sargs.get("mode") or sjson.get("mode") or "",
    }


def _is_v3_flagship_tag(tag: str) -> bool:
    return tag.startswith("v3_flagship_")


def _format_humaneval_labels(
    tag: str,
    track: str,
    no_sig: bool,
    include_asm: bool,
    asm_only: bool,
    sargs: dict[str, Any],
) -> tuple[str, str, str]:
    """Return (label, budget_label, track_label) with clean human-readable names (never 'BoN1+CEGAR1')."""
    sig_str = "no-sig" if no_sig else "full-ABI"
    bon = int(sargs.get("best_of_n") or 1)
    turns = int(sargs.get("cegar_turns") or 1)
    eff = float(sargs.get("hybrid_cegar_effort") or 0.0)

    if tag.startswith("raw_ghidra"):
        dec = "0-turn"
    elif bon > 1 and turns > 1:
        dec = f"BoN{bon}+CEGAR{turns}"
    elif turns > 1 and eff > 0:
        dec = f"Hybrid-{turns}"
    elif turns > 1:
        dec = f"CEGAR-{turns}"
    elif bon > 1:
        dec = f"BoN{bon}"
    else:
        dec = "1-shot"
    budget_label = f"{dec} ({sig_str})"

    if asm_only or tag.startswith("probe_asm_only_"):
        track_label = "Asm-Only Probe (zero Ghidra, no-sig)"
    elif track in ("baseline_track_a", "track_a_nosig"):
        track_label = "Track A · HF Ghidra (no-sig)"
    elif track == "baseline_track_b":
        track_label = "Track B · Stripped ELF Ghidra 12.2 (no-sig)"
    elif track == "track_b_binary_nosig":
        track_label = (
            "Track B · Stripped ELF + Asm (no-sig)"
            if include_asm
            else "Track B · Stripped ELF (no-sig)"
        )
    elif track == "track_b_binary_fullabi":
        track_label = (
            "Track B · Stripped ELF + Asm (full-ABI)"
            if include_asm
            else "Track B · Stripped ELF (full-ABI)"
        )
    else:
        track_label = "Track C · HF Full-ABI"

    known_labels = {
        "raw_ghidra": "Raw Ghidra (HF)",
        "raw_ghidra_track_b": "Raw Ghidra 12.2 (Track B)",
        "llm4decompile_1.3b_v2_full": "LLM4Decompile-1.3B-v2",
        "llm4decompile_6.7b_v2_full": "LLM4Decompile-6.7B-v2",
        "autodecompiler_6.7b_pscode_full": "AutoDecompiler-6.7B (local)",
        "sk2decompile_6.7b_full": "SK2Decompile-6.7B (local)",
        "inkling_zs_direct": "Inkling-2-Mini Zero-Shot",
        "rft_sft": "Inkling RFT (SFT)",
        "rl_v2_main_s200": "Ours v2 Stage-1 (1-shot, full-ABI)",
        "rl_v2_main_s200_nosig": "Ours v2 Stage-1 (1-shot, no-sig)",
        "cegar_rl_v2_joint_1turn": "Ours v2 Joint (1-shot, full-ABI)",
        "cegar_rl_v2_joint_hybrid3": "Ours v2 Joint (Hybrid-3, full-ABI)",
        "w1_v2_track_a_nosig_bon4": "Ours v2 Track A (BoN4+CEGAR3, no-sig)",
        "w1_v2_track_b_nosig_bon4": "Ours v2 Track B (BoN4+CEGAR3, no-sig)",
        "w1_v2_fullabi_hybrid3": "Ours v2 Track C (Hybrid-3, full-ABI)",
        "w1_v2_fullabi_bon4_cegar3": "Ours v2 Track C (BoN4+CEGAR3, full-ABI)",
        "w1_v2_track_b_bon4_cegar3": "Ours v2 Track B (BoN4+CEGAR3, full-ABI)",
        "probe_asm_only_base_1turn": "Base Inkling-2-Mini (Asm-Only, 1-shot)",
        "probe_asm_only_v3s80_1turn": "Ours v3 s80 (Asm-Only, 1-shot)",
        "probe_asm_only_v3s80_bon4": "Ours v3 s80 (Asm-Only, BoN4+CEGAR3)",
        "rosetta_plus_track_b_e95": "Rosetta+ Track B (e=0.95, blind)",
        "rosetta_plus_track_b_e55": "Rosetta+ Track B (e=0.55, blind)",
        "rosetta_plus_track_b_e35": "Rosetta+ Track B (e=0.35, blind)",
        "rosetta_plus_track_a_e95": "Rosetta+ Track A (e=0.95, blind)",
        "rosetta_plus_track_a_e55": "Rosetta+ Track A (e=0.55, blind)",
        "rosetta_plus_track_a_e35": "Rosetta+ Track A (e=0.35, blind)",
        "v4_think_s60_track_b_nosig_1shot_think8k": "Rosetta Track B (e=0.35, blind)",
        "v4_think_s60_track_a_nosig_1shot_think8k": "Rosetta Track A (e=0.35, blind)",
        "rosetta_8bench_nosig_1shot": "Rosetta Track A (e=0.35, blind)",
        "v4_flagship_8bench_sig_1shot_think8k": "Rosetta Sig (e=0.35, full-ABI)",
        "v4_direct_s40_track_b_nosig_1shot": "Rosetta-Fast Track B (e=0.00, blind)",
        "v4_direct_s40_track_a_nosig_1shot": "Rosetta-Fast Track A (e=0.00, blind)",
        "v4_direct_s40_8bench_nosig_1shot": "Rosetta-Fast Track A (e=0.00, blind)",
        "v4_probe_base_track_b_nosig_1shot_think8k": "Base Thinking Track B (e=0.35, blind)",
        "v4_probe_base_track_a_nosig_1shot_think8k": "Base Thinking Track A (e=0.35, blind)",
        "base_8bench_nosig_1shot_think8k": "Base Thinking Track A (e=0.35, blind)",
        "omp_opus55_track_b_nosig_1shot": "Claude Opus 5.5 Track B (blind)",
        "omp_opus55_ood_nosig_1shot": "Claude Opus 5.5 Track A (blind)",
        "omp_astra_track_b_nosig_1shot": "GPT-6 Astra Track B (blind)",
    }
    if tag in known_labels:
        label = known_labels[tag]
    elif tag.startswith("probe_asm_only_"):
        if "flagship" in tag:
            label = f"Ours v3 Flagship (Asm-Only, {dec})"
        else:
            label = f"Asm-Only {tag.removeprefix('probe_asm_only_')} ({dec})"
    elif tag.startswith("v3_flagship_"):
        short_track = (
            "Track A" if track == "track_a_nosig"
            else ("Track B" if track.startswith("track_b_") else "Track C")
        )
        label = f"Ours v3 Flagship {short_track} ({budget_label})"
    elif tag.startswith("v3_"):
        short_track = (
            "Track A" if track == "track_a_nosig"
            else ("Track B" if track.startswith("track_b_") else "Track C")
        )
        if tag.startswith("v3_warm_s80_"):
            prefix = "Ours v3 Warm-s80"
        elif tag.startswith("v3_warm_final_"):
            prefix = "Ours v3 Warm-s160"
        elif tag.startswith("v3_fresh_s140_"):
            prefix = "Ours v3 Fresh-s140"
        else:
            prefix = "Ours v3"
        label = f"{prefix} {short_track} ({budget_label})"
    else:
        label = f"{tag} ({budget_label})"

    return label, budget_label, track_label


def _discover_auto_tags(prefixes: tuple[str, ...] = AUTO_PREFIXES) -> list[str]:
    found: list[str] = []
    if not EVALS.exists():
        return found
    for d in sorted(EVALS.iterdir()):
        if d.is_dir() and any(d.name.startswith(p) for p in prefixes):
            if any(d.glob("*_records.jsonl")):
                found.append(d.name)
    return found


def compute_exact_from_records(tag: str) -> dict[str, Any]:
    """Compute exact k/N counts directly from *_records.jsonl (never double-rounded!)."""
    out: dict[str, Any] = {}
    tdir = EVALS / tag
    sjson = _load(tdir / "summary.json") or {}
    anchor_by_split = _get_raw_ghidra_fuzz_anchor()
    pooled_fk = pooled_fn = 0
    pooled_fck = pooled_fcn = 0
    pooled_sk = pooled_sn = 0
    pooled_r2i_sum = 0.0
    pooled_n_rows = 0
    pooled_tok_sum = 0.0
    pooled_tok_n = 0
    pooled_bf_sum = 0
    pooled_bf_seen = False
    pooled_primary_k = pooled_primary_n = 0
    pooled_inv_callees = 0

    for sp in ALL_8_SPLITS:
        rp = tdir / f"{sp}_records.jsonl"
        if not rp.exists():
            continue
        recs = _load_jsonl(rp)
        gs = [r["greedy"] for r in recs]
        n_tot = len(gs)
        frows = [g for g in gs if g.get("fuzz_applicable")]
        srows = [g for g in gs if g.get("ship_err") != "no_shipped_test"]
        fcomp = [g for g in frows if g.get("fuzz_compiled")]
        cprows = [g for g in frows if g.get("n_crash_cases", 0) > 0]
        spass_aud = [g for g in gs if g.get("ship_passed") and g.get("fuzz_applicable")]

        fk = sum(1 for g in frows if g.get("fuzz_all_match"))
        fn = len(frows)
        anchor_ids = anchor_by_split.get(sp, set())
        fmap = {r["task_id"]: r["greedy"] for r in recs if r["greedy"].get("fuzz_applicable")}
        common_ids = [tid for tid in anchor_ids if tid in fmap]
        fc_k = sum(1 for tid in common_ids if fmap[tid].get("fuzz_all_match"))
        fc_n = len(common_ids)

        fb = len(fcomp)
        sk = sum(1 for g in srows if g.get("ship_passed"))
        sc = sum(1 for g in srows if g.get("ship_compiled"))
        sn = len(srows)
        cp_k = sum(1 for g in cprows if not g.get("crash_absence"))
        ca_k = sum(1 for g in cprows if g.get("crash_absence"))
        cp_n = len(cprows)
        asan_k = sum(1 for g in fcomp if g.get("asan_crash"))
        div_k = sum(1 for g in spass_aud if not g.get("fuzz_all_match"))
        r2i_m = sum(g.get("r2i", 0.0) for g in gs) / max(n_tot, 1)
        inv_f = sum(g.get("inv_fields", 0) for g in gs)
        inv_t = sum(g.get("inv_types", 0) for g in gs)
        inv_c = sum(g.get("inv_callees", 0) for g in gs)
        inv_m = sum(g.get("inventions", 0) for g in gs) / max(n_tot, 1)

        sp_meta = sjson.get("splits", {}).get(sp, {})
        tok_per_row = sp_meta.get("mean_tokens_per_row")
        if tok_per_row is None:
            tok_per_row = sp_meta.get("avg_gen_tokens")
        bf_cnt = sp_meta.get("budget_forced_count")

        out[sp] = {
            "n_total": n_tot,
            "fuzz_k": fk,
            "fuzz_n": fn,
            "fuzz_pct": round(100.0 * fk / max(fn, 1), 1),
            "fuzz_pct2": round(100.0 * fk / max(fn, 1), 2),
            "fuzz_common_k": fc_k,
            "fuzz_common_n": fc_n,
            "fuzz_common_pct": round(100.0 * fc_k / max(fc_n, 1), 1) if fc_n else None,
            "fuzz_common_pct2": round(100.0 * fc_k / max(fc_n, 1), 2) if fc_n else None,
            "build_k": fb,
            "build_pct": round(100.0 * fb / max(fn, 1), 1),
            "ship_k": sk if sn else None,
            "ship_c": sc if sn else None,
            "ship_n": sn,
            "re_exe_pct": round(100.0 * sk / sn, 1) if sn else None,
            "re_exe_pct2": round(100.0 * sk / sn, 2) if sn else None,
            "re_com_pct": round(100.0 * sc / sn, 1) if sn else None,
            "div_given_pass_pct": round(100.0 * div_k / len(spass_aud), 1) if spass_aud else None,
            "cp_k": cp_k,
            "ca_k": ca_k,
            "cp_n": cp_n,
            "cp_pct": round(100.0 * cp_k / cp_n, 1) if cp_n else None,
            "ca_pct": round(100.0 * ca_k / cp_n, 1) if cp_n else None,
            "asan_k": asan_k,
            "asan_pct": round(100.0 * asan_k / max(fb, 1), 1) if fb else 0.0,
            "r2i": round(r2i_m, 1),
            "inv_mean": round(inv_m, 3),
            "inv_fields": inv_f,
            "inv_types": inv_t,
            "inv_callees": inv_c,
            "tok_per_row": round(tok_per_row, 1) if tok_per_row is not None else None,
            "budget_forced_count": int(bf_cnt) if bf_cnt is not None else None,
            "by_opt": sp_meta.get("by_opt", {}),
        }
        pooled_fk += fk
        pooled_fn += fn
        pooled_fck += fc_k
        pooled_fcn += fc_n
        pooled_sk += sk
        pooled_sn += sn
        pooled_primary_k += (sk if sn else fk)
        pooled_primary_n += (sn if sn else fn)
        pooled_inv_callees += inv_c
        pooled_r2i_sum += sum(g.get("r2i", 0.0) for g in gs)
        pooled_n_rows += n_tot
        if tok_per_row is not None:
            pooled_tok_sum += tok_per_row * n_tot
            pooled_tok_n += n_tot
        if bf_cnt is not None:
            pooled_bf_sum += int(bf_cnt)
            pooled_bf_seen = True

    out["POOLED"] = {
        "n_splits": sum(1 for sp in ALL_8_SPLITS if sp in out),
        "n_rows": pooled_n_rows,
        "fuzz_k": pooled_fk,
        "fuzz_n": pooled_fn,
        "fuzz_pct": round(100.0 * pooled_fk / max(pooled_fn, 1), 1),
        "fuzz_pct2": round(100.0 * pooled_fk / max(pooled_fn, 1), 2),
        "fuzz_common_k": pooled_fck,
        "fuzz_common_n": pooled_fcn,
        "fuzz_common_pct": round(100.0 * pooled_fck / max(pooled_fcn, 1), 1) if pooled_fcn else None,
        "fuzz_common_pct2": round(100.0 * pooled_fck / max(pooled_fcn, 1), 2) if pooled_fcn else None,
        "primary_k": pooled_primary_k,
        "primary_n": pooled_primary_n,
        "primary_pct": round(100.0 * pooled_primary_k / max(pooled_primary_n, 1), 1) if pooled_primary_n else None,
        "primary_pct2": round(100.0 * pooled_primary_k / max(pooled_primary_n, 1), 2) if pooled_primary_n else None,
        "ship_k": pooled_sk,
        "ship_n": pooled_sn,
        "re_exe_pct": round(100.0 * pooled_sk / max(pooled_sn, 1), 1) if pooled_sn else None,
        "re_exe_pct2": round(100.0 * pooled_sk / max(pooled_sn, 1), 2) if pooled_sn else None,
        "r2i": round(pooled_r2i_sum / max(pooled_n_rows, 1), 1),
        "inv_callees": pooled_inv_callees,
        "tok_per_row": round(pooled_tok_sum / max(pooled_tok_n, 1), 1) if pooled_tok_n > 0 else None,
        "budget_forced_count": pooled_bf_sum if pooled_bf_seen else None,
    }
    if all(sp in out for sp in OOD_4_SPLITS):
        ok = sum(out[sp]["fuzz_k"] for sp in OOD_4_SPLITS)
        on = sum(out[sp]["fuzz_n"] for sp in OOD_4_SPLITS)
        ob = sum(out[sp]["build_k"] for sp in OOD_4_SPLITS)
        orows = sum(out[sp]["n_total"] for sp in OOD_4_SPLITS)
        oinv_c = sum(out[sp]["inv_callees"] for sp in OOD_4_SPLITS)
        otok_s = sum((out[sp]["tok_per_row"] or 0.0) * out[sp]["n_total"] for sp in OOD_4_SPLITS if out[sp]["tok_per_row"] is not None)
        otok_n = sum(out[sp]["n_total"] for sp in OOD_4_SPLITS if out[sp]["tok_per_row"] is not None)
        obf = sum(out[sp]["budget_forced_count"] for sp in OOD_4_SPLITS if out[sp]["budget_forced_count"] is not None)
        obf_any = any(out[sp]["budget_forced_count"] is not None for sp in OOD_4_SPLITS)
        or2i = sum(out[sp]["r2i"] * out[sp]["n_total"] for sp in OOD_4_SPLITS) / max(orows, 1)
        out["OOD_454"] = {
            "n_rows": orows,
            "fuzz_k": ok,
            "fuzz_n": on,
            "fuzz_pct": round(100.0 * ok / max(on, 1), 1),
            "fuzz_pct2": round(100.0 * ok / max(on, 1), 2),
            "build_k": ob,
            "build_pct": round(100.0 * ob / max(on, 1), 1),
            "r2i": round(or2i, 1),
            "inv_callees": oinv_c,
            "tok_per_row": round(otok_s / max(otok_n, 1), 1) if otok_n > 0 else None,
            "budget_forced_count": obf if obf_any else None,
        }
    out["meta"] = _extract_run_meta(sjson)
    return out


def compute_humaneval_record_metrics(tag: str, stats_he: dict[str, Any]) -> dict[str, Any] | None:
    """Compute exact HumanEval-656 metrics from humaneval_fullabi or humaneval_track_b records."""
    tdir = EVALS / tag
    split_file = None
    for cand_sp in ("humaneval_fullabi", "humaneval_track_b", "humaneval"):
        if (tdir / f"{cand_sp}_records.jsonl").exists():
            split_file = cand_sp
            break
    if split_file is None:
        return None

    recs = _load_jsonl(tdir / f"{split_file}_records.jsonl")
    if not recs:
        return None
    sjson = _load(tdir / "summary.json") or {}
    sargs = sjson.get("args", {}) if isinstance(sjson.get("args"), dict) else {}
    sp_meta = sjson.get("splits", {}).get(split_file, {}) if isinstance(sjson.get("splits"), dict) else {}

    gs = [r["greedy"] for r in recs]
    n_tot = len(gs)
    frows = [g for g in gs if g.get("fuzz_applicable")]
    srows = [g for g in gs if g.get("ship_err") != "no_shipped_test"]
    fcomp = [g for g in frows if g.get("fuzz_compiled")]
    spass_aud = [g for g in gs if g.get("ship_passed") and g.get("fuzz_applicable")]

    fk = sum(1 for g in frows if g.get("fuzz_all_match"))
    fn = len(frows)
    fb = len(fcomp)
    sk = sum(1 for g in srows if g.get("ship_passed"))
    sc = sum(1 for g in srows if g.get("ship_compiled"))
    sn = len(srows)
    div_k = sum(1 for g in spass_aud if not g.get("fuzz_all_match"))
    r2i_m = sum(g.get("r2i", 0.0) for g in gs) / max(n_tot, 1)
    inv_f = sum(g.get("inv_fields", 0) for g in gs)
    inv_t = sum(g.get("inv_types", 0) for g in gs)
    inv_c = sum(g.get("inv_callees", 0) for g in gs)
    inv_m = sum(g.get("inventions", 0) for g in gs) / max(n_tot, 1)
    forb_k = sum(1 for g in gs if g.get("forbidden"))
    asan_k = sum(1 for g in fcomp if g.get("asan_crash"))
    tok_per_row = sp_meta.get("mean_tokens_per_row")
    if tok_per_row is None:
        tok_per_row = sp_meta.get("avg_gen_tokens")
    bf_cnt = sp_meta.get("budget_forced_count")

    # Exact per-opt counts directly from records (no double rounding)
    by_opt: dict[str, Any] = {}
    for opt in ("O0", "O1", "O2", "O3"):
        orecs = [r["greedy"] for r in recs if r.get("opt") == opt]
        if not orecs:
            continue
        on = len(orecs)
        os_k = sum(1 for g in orecs if g.get("ship_passed"))
        os_c = sum(1 for g in orecs if g.get("ship_compiled"))
        of_rows = [g for g in orecs if g.get("fuzz_applicable")]
        of_k = sum(1 for g in of_rows if g.get("fuzz_all_match"))
        of_b = sum(1 for g in of_rows if g.get("fuzz_compiled"))
        by_opt[opt] = {
            "n": on,
            "ship_k": os_k,
            "ship_c": os_c,
            "re_exe_pct": round(100.0 * os_k / on, 2),
            "re_com_pct": round(100.0 * os_c / on, 2),
            "fuzz_k": of_k,
            "fuzz_n": len(of_rows),
            "fuzz_pct": round(100.0 * of_k / max(len(of_rows), 1), 2),
            "build_pct": round(100.0 * of_b / max(len(of_rows), 1), 2),
        }

    # Helper reading args with fallback to split metadata (crucial for shard-merged rosetta_plus_* runs)
    def _meta_g(key: str, default: Any = None) -> Any:
        if key in sargs and sargs[key] is not None:
            return sargs[key]
        if key in sp_meta and sp_meta[key] is not None:
            return sp_meta[key]
        return default

    # Classify track cleanly
    no_sig = bool(_meta_g("no_signature", False))
    if tag in ("raw_ghidra", "llm4decompile_1.3b_v2_full", "llm4decompile_6.7b_v2_full", "autodecompiler_6.7b_pscode_full", "sk2decompile_6.7b_full"):
        track = "baseline_track_a"
        no_sig = True
    elif tag == "raw_ghidra_track_b":
        track = "baseline_track_b"
        no_sig = True
    elif split_file == "humaneval_track_b":
        track = "track_b_binary_nosig" if no_sig else "track_b_binary_fullabi"
    else:
        track = "track_a_nosig" if no_sig else "track_c_fullabi"

    ci_info = stats_he.get("bootstrap_ci95", {}).get(tag, {})
    include_asm = bool(_meta_g("include_asm", False))
    asm_only = bool(_meta_g("asm_only", False))
    eff_args = {**sp_meta, **sargs}
    label, budget_label, track_label = _format_humaneval_labels(
        tag=tag,
        track=track,
        no_sig=no_sig,
        include_asm=include_asm,
        asm_only=asm_only,
        sargs=eff_args,
    )
    return {
        "tag": tag,
        "label": label,
        "budget_label": budget_label,
        "track_label": track_label,
        "split_file": split_file,
        "track": track,
        "no_signature": no_sig,
        "include_asm": include_asm,
        "asm_only": asm_only,
        "include_param_regs": bool(_meta_g("include_param_regs", False)),
        "drop_rodata": bool(_meta_g("drop_rodata", False)),
        "best_of_n": _meta_g("best_of_n"),
        "cegar_turns": _meta_g("cegar_turns"),
        "cegar_branch_k": _meta_g("cegar_branch_k"),
        "hybrid_cegar_effort": _meta_g("hybrid_cegar_effort"),
        "effort": _meta_g("effort"),
        "budget_forcing": bool(_meta_g("budget_forcing", False)) or (bf_cnt is not None),
        "budget_forced_count": int(bf_cnt) if bf_cnt is not None else None,
        "checkpoint": sjson.get("checkpoint") or sargs.get("checkpoint") or sjson.get("model") or "",
        "n_total": n_tot,
        "ship_k": sk,
        "ship_c": sc,
        "ship_n": sn,
        "re_exe_pct": round(100.0 * sk / max(sn, 1), 1),
        "re_exe_pct2": round(100.0 * sk / max(sn, 1), 2),
        "re_com_pct": round(100.0 * sc / max(sn, 1), 1),
        "re_com_pct2": round(100.0 * sc / max(sn, 1), 2),
        "fuzz_k": fk,
        "fuzz_n": fn,
        "fuzz_pct": round(100.0 * fk / max(fn, 1), 1),
        "fuzz_pct2": round(100.0 * fk / max(fn, 1), 2),
        "build_k": fb,
        "build_pct": round(100.0 * fb / max(fn, 1), 1),
        "div_given_pass_k": div_k,
        "div_given_pass_n": len(spass_aud),
        "div_given_pass_pct": round(100.0 * div_k / max(len(spass_aud), 1), 2) if spass_aud else None,
        "r2i": round(r2i_m, 1),
        "inv_mean": round(inv_m, 3),
        "inv_fields": inv_f,
        "inv_types": inv_t,
        "inv_callees": inv_c,
        "forbidden_k": forb_k,
        "asan_k": asan_k,
        "tok_per_row": round(tok_per_row, 1) if tok_per_row is not None else None,
        "by_opt": by_opt,
        "ci95_re_exe": ci_info.get("re_exe"),
        "ci95_fuzz": ci_info.get("fuzz"),
        "ci95_fuzz_common612": ci_info.get("fuzz_common612"),
    }


def build_humaneval_tracks_section(stats: dict[str, Any], auto_tags: list[str]) -> dict[str, Any]:
    """Build clean Track A / Track B / Track C HumanEval-656 index (+ auto-discovered v3_* runs)."""
    stats_he = stats.get("humaneval_tracks_stats", {})

    baseline_tags = [
        "raw_ghidra",
        "raw_ghidra_track_b",
        "llm4decompile_1.3b_v2_full",
        "llm4decompile_6.7b_v2_full",
        "autodecompiler_6.7b_pscode_full",
        "sk2decompile_6.7b_full",
        "inkling_zs_direct",
        "rft_sft",
    ]
    run_tags = [
        "rl_v2_main_s200",
        "rl_v2_main_s200_nosig",
        "cegar_rl_v2_joint_1turn",
        "cegar_rl_v2_joint_hybrid3",
        "w1_v2_track_a_nosig_bon4",
        "w1_v2_track_b_nosig_bon4",
        "w1_v2_fullabi_hybrid3",
        "w1_v2_fullabi_bon4_cegar3",
        "w1_v2_track_b_bon4_cegar3",
    ]
    v3_discovered: list[str] = []
    v3_flagship: list[str] = []
    v3_interim: list[str] = []
    for t in auto_tags:
        if t.startswith("probe_asm_only_"):
            continue
        if t not in baseline_tags and t not in run_tags:
            m_cand = compute_humaneval_record_metrics(t, stats_he)
            if m_cand is not None and not m_cand.get("asm_only"):
                run_tags.append(t)
                v3_discovered.append(t)
                if _is_v3_flagship_tag(t):
                    v3_flagship.append(t)
                else:
                    v3_interim.append(t)

    v4_runs_added: list[str] = []
    frontier_runs_added: list[str] = []
    for t in V4_AND_FRONTIER_HE_TAGS:
        if t not in baseline_tags and t not in run_tags:
            m_cand = compute_humaneval_record_metrics(t, stats_he)
            if m_cand is not None and not m_cand.get("asm_only"):
                run_tags.append(t)
                if t.startswith("omp_"):
                    frontier_runs_added.append(t)
                else:
                    v4_runs_added.append(t)

    baselines: dict[str, Any] = {}
    for t in baseline_tags:
        m = compute_humaneval_record_metrics(t, stats_he)
        if m is not None:
            baselines[t] = m

    runs: dict[str, Any] = {}
    by_track: dict[str, list[str]] = {
        "track_a_nosig": [],
        "track_b_binary_nosig": [],
        "track_b_binary_fullabi": [],
        "track_c_fullabi": [],
        "v3_flagship": v3_flagship,
        "v3_interim": v3_interim,
        "v3_all_discovered": v3_discovered,
        "v3_auto_discovered": v3_flagship,
        "v4_runs": v4_runs_added,
        "frontier_runs": frontier_runs_added,
    }
    for t in run_tags:
        if t.startswith("probe_asm_only_"):
            continue
        m = compute_humaneval_record_metrics(t, stats_he)
        if m is not None and not m.get("asm_only"):
            m["is_v3_flagship"] = _is_v3_flagship_tag(t)
            m["is_v3_interim"] = t in v3_interim
            runs[t] = m
            tr = m["track"]
            if tr in by_track:
                by_track[tr].append(t)

    return {
        "n_humaneval_tasks": 656,
        "baselines": baselines,
        "runs": runs,
        "by_track": by_track,
        "v3_flagship_runs": {t: runs[t] for t in v3_flagship if t in runs},
        "v3_interim_runs": {t: runs[t] for t in v3_interim if t in runs},
        "mcnemar_vs_baselines": stats_he.get("comparisons", {}),
    }


def build_v3_full8_runs_section(models: dict[str, Any], stats: dict[str, Any]) -> dict[str, Any]:
    """Index full 8-split (POOLED.n_splits == 8) v3_* runs separated cleanly into sig and nosig."""
    sig_runs: dict[str, Any] = {}
    nosig_runs: dict[str, Any] = {}
    v3_cmps = stats.get("v3_full_comparisons", {})
    ci_by_model = stats.get("bootstrap_ci95_by_model", {})

    for tag in sorted(models.keys()):
        if not tag.startswith("v3_"):
            continue
        m = models[tag]
        pooled = m.get("POOLED", {})
        if pooled.get("n_splits") != 8:
            continue
        meta = m.get("meta", {})
        is_nosig = bool(meta.get("no_signature", False)) or ("_nosig" in tag)
        entry = {
            "tag": tag,
            "mode": "nosig" if is_nosig else "sig",
            "meta": meta,
            "POOLED": pooled,
            "splits": {sp: m[sp] for sp in ALL_8_SPLITS if sp in m},
            "ci95_pooled_fuzz": ci_by_model.get(tag, {}).get("POOLED_FUZZ"),
            "ci95_pooled_fuzz_common1437": ci_by_model.get(tag, {}).get("POOLED_FUZZ_COMMON1437"),
            "ci95_pooled_re_exe": ci_by_model.get(tag, {}).get("POOLED_RE_EXE"),
            "mcnemar_vs_refs": v3_cmps.get(tag, {}),
        }
        if is_nosig:
            nosig_runs[tag] = entry
        else:
            sig_runs[tag] = entry

    return {
        "n_total_full8": len(sig_runs) + len(nosig_runs),
        "sig_tags": list(sig_runs.keys()),
        "nosig_tags": list(nosig_runs.keys()),
        "sig": sig_runs,
        "nosig": nosig_runs,
    }


def build_asm_only_probe_section(stats: dict[str, Any]) -> dict[str, Any]:
    """Build dedicated asm-only decompilation probe section (kept strictly separate from humaneval_tracks)."""
    asm_stats = stats.get("asm_only_probe_stats", {})
    discovered = _discover_auto_tags(prefixes=("probe_asm_only_",))
    tags = list(dict.fromkeys([t for t in ASM_ONLY_PROBE_CANONICAL if t in discovered] + discovered))

    runs: dict[str, Any] = {}
    for tag in tags:
        m = compute_humaneval_record_metrics(tag, asm_stats)
        if m is not None:
            m["track"] = "asm_only_probe"
            ci_info = asm_stats.get("bootstrap_ci95", {}).get(tag, {})
            m["ci95_build"] = ci_info.get("build")
            m["ci95_r2i"] = ci_info.get("r2i")
            runs[tag] = m

    return {
        "n_runs": len(runs),
        "n_tasks": next((m["n_total"] for m in runs.values()), 0),
        "split": next((m["split_file"] for m in runs.values()), "humaneval_track_b"),
        "tags": list(runs.keys()),
        "runs": runs,
        "vs_base": asm_stats.get("vs_base", {}),
        "bon4_vs_1turn": asm_stats.get("bon4_vs_1turn", {}),
        "pairwise": asm_stats.get("pairwise", {}),
    }


def compute_v3_training_summary() -> dict[str, Any]:
    """Summarize v3 RL & CEGAR-RL training trajectories (gracefully handling absent/partial runs)."""
    out: dict[str, Any] = {}
    run_names = list(V3_TRAINING_RUNS)
    if RUNS.exists():
        for d in sorted(RUNS.iterdir()):
            if d.is_dir() and (d.name.startswith("cegar_rl_v3_") or d.name.startswith("rl_v3_")):
                if d.name not in run_names:
                    run_names.append(d.name)
    for rn in run_names:
        rdir = RUNS / rn
        cfg = _load(rdir / "config.json") or {}
        ckpts = _load(rdir / "checkpoints.json") or []
        rows = _load_jsonl(rdir / "metrics.jsonl")
        if not rdir.exists() or (not rows and not cfg):
            out[rn] = {"run_name": rn, "present": False, "status": "not_present"}
            continue

        tr_std = [r for r in rows if r.get("train/reward") is not None]
        tr_cegar = [r for r in rows if r.get("t1_grp_reward") is not None]
        is_cegar = (not tr_std) and bool(tr_cegar)
        tr_rows = tr_cegar if is_cegar else tr_std
        dev_rows = [r for r in rows if r.get("dev/reward") is not None or r.get("dev_nosig/reward") is not None]

        max_steps = cfg.get("max_steps")
        completed_steps = max((int(r.get("step", 0)) for r in rows), default=0)
        has_final = any(isinstance(c, dict) and c.get("kind") == "final" for c in ckpts)
        if has_final or (max_steps and completed_steps >= int(max_steps)):
            status = "complete"
        elif rows:
            status = "in_progress"
        else:
            status = "initialized"

        dev_curve: list[dict[str, Any]] = []
        for r in dev_rows:
            pt: dict[str, Any] = {"step": int(r.get("step", 0))}
            if r.get("dev/reward") is not None:
                pt["dev_reward"] = r["dev/reward"]
                if r.get("dev/all_match_rate") is not None:
                    pt["dev_all_match_pct"] = round(100.0 * float(r["dev/all_match_rate"]), 2)
                if r.get("dev/compile_rate") is not None:
                    pt["dev_compile_pct"] = round(100.0 * float(r["dev/compile_rate"]), 2)
                pt["dev_r2i"] = r.get("dev/mean_r2i")
                pt["dev_inventions"] = r.get("dev/mean_inventions")
                pt["dev_asan_crash_pct"] = round(100.0 * float(r.get("dev/asan_crash_rate", 0.0)), 2)
            if r.get("dev_nosig/reward") is not None:
                pt["dev_nosig_reward"] = r["dev_nosig/reward"]
                if r.get("dev_nosig/all_match_rate") is not None:
                    pt["dev_nosig_all_match_pct"] = round(100.0 * float(r["dev_nosig/all_match_rate"]), 2)
                if r.get("dev_nosig/compile_rate") is not None:
                    pt["dev_nosig_compile_pct"] = round(100.0 * float(r["dev_nosig/compile_rate"]), 2)
                pt["dev_nosig_r2i"] = r.get("dev_nosig/mean_r2i")
                pt["dev_nosig_inventions"] = r.get("dev_nosig/mean_inventions")
                pt["dev_nosig_asan_crash_pct"] = round(100.0 * float(r.get("dev_nosig/asan_crash_rate", 0.0)), 2)
            if r.get("dev/combined_reward") is not None:
                pt["dev_combined_reward"] = r["dev/combined_reward"]
            dev_curve.append(pt)

        sig_pts = [x for x in dev_curve if "dev_reward" in x]
        best_sig = max(sig_pts, key=lambda x: x["dev_reward"]) if sig_pts else None
        nosig_pts = [x for x in dev_curve if "dev_nosig_reward" in x]
        best_nosig = max(nosig_pts, key=lambda x: x["dev_nosig_reward"]) if nosig_pts else None
        comb_pts = [x for x in dev_curve if "dev_combined_reward" in x]
        best_comb = max(comb_pts, key=lambda x: x["dev_combined_reward"]) if comb_pts else None

        train_summary: dict[str, Any] = {"train_steps": len(tr_rows)}
        if tr_rows:
            last_tr = tr_rows[-1]
            if is_cegar:
                t1_vals = [float(r["t1_grp_reward"]) for r in tr_rows if "t1_grp_reward" in r]
                t2_rew = [float(r["t2_mean_reward"]) for r in tr_rows if "t2_mean_reward" in r]
                t2_rec = [
                    float(r["t2_recovery_rate"])
                    for r in tr_rows
                    if "t2_recovery_rate" in r and r.get("n_repair_targets", 1) > 0
                ]
                t2_ns_rec = [float(r["t2_nosig_recovery_rate"]) for r in tr_rows if "t2_nosig_recovery_rate" in r]
                train_summary.update({
                    "final_t1_grp_reward": last_tr.get("t1_grp_reward"),
                    "mean_t1_grp_reward": round(sum(t1_vals) / max(len(t1_vals), 1), 4),
                    "final_t2_mean_reward": last_tr.get("t2_mean_reward"),
                    "mean_t2_mean_reward": round(sum(t2_rew) / max(len(t2_rew), 1), 4) if t2_rew else None,
                    "final_t2_recovery_rate": last_tr.get("t2_recovery_rate"),
                    "mean_t2_recovery_rate": round(sum(t2_rec) / max(len(t2_rec), 1), 4) if t2_rec else None,
                    "mean_t2_nosig_recovery_rate": round(sum(t2_ns_rec) / len(t2_ns_rec), 4) if t2_ns_rec else None,
                    "total_repair_targets": int(sum(int(r.get("n_repair_targets", 0)) for r in tr_rows)),
                    "total_wall_s": round(sum(float(r.get("step_s", 0.0)) for r in tr_rows), 1),
                })
            else:
                train_summary.update({
                    "final_train_reward": last_tr.get("train/reward"),
                    "final_train_all_match_pct": round(100.0 * float(last_tr.get("train/all_match_rate", 0.0)), 2),
                    "final_train_sig_reward": last_tr.get("train/sig_reward"),
                    "final_train_nosig_reward": last_tr.get("train/nosig_reward"),
                    "total_wall_s": round(sum(float(r.get("time/step_s", 0.0)) for r in tr_rows), 1),
                })

        cfg_keys = [
            "loss_fn", "lora_rank", "lr", "batch_size", "group_size", "max_steps",
            "seed", "init_checkpoint", "nosig_prob", "asm_prob", "param_regs_prob",
            "rodata_drop_prob", "hf_dialect_prob", "dev_nosig_eval", "t1_batch_size",
        ]
        out[rn] = {
            "run_name": rn,
            "present": True,
            "status": status,
            "train_mode": "cegar_rl" if is_cegar else "single_turn_rl",
            "completed_steps": completed_steps,
            "max_steps": max_steps,
            "config": {k: cfg[k] for k in cfg_keys if k in cfg},
            "checkpoints": ckpts,
            "train_summary": train_summary,
            "init_dev": dev_curve[0] if dev_curve else None,
            "final_dev": dev_curve[-1] if dev_curve else None,
            "best_dev_sig": best_sig,
            "best_dev_nosig": best_nosig,
            "best_dev_combined": best_comb,
            "dev_curve": dev_curve,
        }
    return out


def compute_multiseed_stats() -> dict[str, Any]:
    """Summarize dev convergence + full eval mean +/- std across available v2 seeds."""
    seed_runs = ["rl_v2_main_s200", "rl_v2_seed2", "rl_v2_seed3"]
    dev_by_step: dict[int, list[dict[str, float]]] = {}
    for rn in seed_runs:
        rows = _load_jsonl(RUNS / rn / "metrics.jsonl")
        for r in rows:
            if "dev/reward" in r:
                dev_by_step.setdefault(r["step"], []).append({
                    "reward": r["dev/reward"],
                    "match": 100.0 * r["dev/all_match_rate"],
                    "r2i": r["dev/mean_r2i"],
                })
    summary_steps = {}
    for st, vals in sorted(dev_by_step.items()):
        summary_steps[str(st)] = {
            "n_seeds": len(vals),
            "reward_mean": round(float(np.mean([v["reward"] for v in vals])), 4),
            "reward_std": round(float(np.std([v["reward"] for v in vals], ddof=1)), 4) if len(vals) > 1 else 0.0,
            "match_mean": round(float(np.mean([v["match"] for v in vals])), 2),
            "match_std": round(float(np.std([v["match"] for v in vals], ddof=1)), 2) if len(vals) > 1 else 0.0,
            "r2i_mean": round(float(np.mean([v["r2i"] for v in vals])), 2),
            "r2i_std": round(float(np.std([v["r2i"] for v in vals], ddof=1)), 2) if len(vals) > 1 else 0.0,
        }

    # Check if full 8-benchmark evals exist for all 3 seeds (seed 42, 2026, 777)
    seed_candidates = [
        ("rl_v2_main_s200",),
        ("rl_v2_seed2_1turn", "rl_v2_seed2_eval"),
        ("rl_v2_seed3_1turn", "rl_v2_seed3_eval"),
    ]
    eval_seeds: list[str] = []
    for cands in seed_candidates:
        for t in cands:
            if (EVALS / t / "summary.json").exists():
                eval_seeds.append(t)
                break

    eval_ms: dict[str, Any] = {"n_eval_seeds": len(eval_seeds), "seed_tags": eval_seeds, "per_split": {}}
    if len(eval_seeds) >= 2:
        exacts = [compute_exact_from_records(t) for t in eval_seeds]
        for sp in ALL_8_SPLITS + ["POOLED"]:
            if all(sp in ex for ex in exacts):
                fvs = [ex[sp]["fuzz_pct2"] for ex in exacts]
                rvs = [ex[sp]["r2i"] for ex in exacts]
                entry: dict[str, Any] = {
                    "fuzz_mean": round(float(np.mean(fvs)), 2),
                    "fuzz_std": round(float(np.std(fvs, ddof=1)), 2),
                    "r2i_mean": round(float(np.mean(rvs)), 2),
                    "r2i_std": round(float(np.std(rvs, ddof=1)), 2),
                }
                if all(ex[sp].get("re_exe_pct2") is not None for ex in exacts):
                    svs = [ex[sp]["re_exe_pct2"] for ex in exacts]
                    entry["re_exe_mean"] = round(float(np.mean(svs)), 2)
                    entry["re_exe_std"] = round(float(np.std(svs, ddof=1)), 2)
                eval_ms["per_split"][sp] = entry

    return {"dev_by_step": summary_steps, "eval_multiseed": eval_ms}


def build_v4_effort_scaling_section(
    models: dict[str, Any],
    humaneval_tracks: dict[str, Any],
    stats: dict[str, Any],
) -> dict[str, Any]:
    """Structured v4 single-pass test-time effort scaling across Track B, Track A, 8-Bench, and OOD-454."""
    he_runs = humaneval_tracks.get("runs", {})
    he_bases = humaneval_tracks.get("baselines", {})
    v4_stats = stats.get("v4_comparisons", {})
    ci_all = stats.get("bootstrap_ci95_by_model", {})

    def _he_pt(tag: str, codename: str, effort: float, budget_forcing: bool) -> dict[str, Any] | None:
        r = he_runs.get(tag) or he_bases.get(tag)
        if not r:
            return None
        return {
            "tag": tag,
            "codename": codename,
            "effort": effort,
            "budget_forcing": budget_forcing,
            "n_total": r["n_total"],
            "ship_k": r["ship_k"],
            "ship_c": r["ship_c"],
            "ship_n": r["ship_n"],
            "re_exe_pct": r["re_exe_pct2"],
            "re_com_pct": r["re_com_pct2"],
            "fuzz_k": r["fuzz_k"],
            "fuzz_n": r["fuzz_n"],
            "fuzz_pct": r["fuzz_pct2"],
            "build_k": r["build_k"],
            "build_pct": r["build_pct"],
            "r2i": r["r2i"],
            "inv_callees": r["inv_callees"],
            "forbidden_k": r["forbidden_k"],
            "avg_tokens": r["tok_per_row"],
            "budget_forced_count": r.get("budget_forced_count"),
            "by_opt": r["by_opt"],
            "ci95_re_exe": r.get("ci95_re_exe"),
            "ci95_fuzz": r.get("ci95_fuzz"),
        }

    def _b8_pt(tag: str, codename: str, effort: float, budget_forcing: bool) -> dict[str, Any] | None:
        m = models.get(tag)
        if not m or "POOLED" not in m:
            return None
        p = m["POOLED"]
        o = m.get("OOD_454", {})
        ci = ci_all.get(tag, {})
        b7_k = sum(m[sp]["fuzz_k"] for sp in BENCH_7_SPLITS if sp in m)
        b7_n = sum(m[sp]["fuzz_n"] for sp in BENCH_7_SPLITS if sp in m)
        b7_build_k = sum(m[sp]["build_k"] for sp in BENCH_7_SPLITS if sp in m)
        all_build_k = sum(m[sp]["build_k"] for sp in ALL_8_SPLITS if sp in m)
        return {
            "tag": tag,
            "codename": codename,
            "effort": effort,
            "budget_forcing": budget_forcing,
            "n_splits": p["n_splits"],
            "n_rows": p["n_rows"],
            "fuzz_k": p["fuzz_k"],
            "fuzz_n": p["fuzz_n"],
            "fuzz_pct": p["fuzz_pct2"],
            "fuzz_common1437_k": p.get("fuzz_common_k"),
            "fuzz_common1437_n": p.get("fuzz_common_n"),
            "fuzz_common1437_pct": p.get("fuzz_common_pct2"),
            "primary_k": p.get("primary_k"),
            "primary_n": p.get("primary_n"),
            "primary_pct": p.get("primary_pct2"),
            "bench7_k": b7_k,
            "bench7_n": b7_n,
            "bench7_pct": round(100.0 * b7_k / max(b7_n, 1), 2) if b7_n else None,
            "build_k": all_build_k,
            "build_pct": round(100.0 * all_build_k / max(p["fuzz_n"], 1), 2),
            "re_exe_pct": p.get("re_exe_pct2"),
            "he_re_exe_pct": m.get("humaneval_fullabi", {}).get("re_exe_pct2"),
            "he_re_com_pct": m.get("humaneval_fullabi", {}).get("re_com_pct"),
            "mbpp_re_exe_pct": m.get("mbpp", {}).get("re_exe_pct2"),
            "r2i": p["r2i"],
            "inv_callees": p.get("inv_callees", 0),
            "avg_tokens": p.get("tok_per_row"),
            "budget_forced_count": p.get("budget_forced_count"),
            "ood_454": o,
            "by_split": {
                sp: {
                    "fuzz_k": m[sp]["fuzz_k"],
                    "fuzz_n": m[sp]["fuzz_n"],
                    "fuzz_pct": m[sp]["fuzz_pct2"],
                    "build_pct": m[sp]["build_pct"],
                    "re_exe_pct": m[sp].get("re_exe_pct2"),
                    "re_com_pct": m[sp].get("re_com_pct"),
                    "r2i": m[sp]["r2i"],
                    "avg_tokens": m[sp].get("tok_per_row"),
                    "budget_forced_count": m[sp].get("budget_forced_count"),
                }
                for sp in ALL_8_SPLITS if sp in m
            },
            "ci95_pooled_fuzz": ci.get("POOLED_FUZZ"),
            "ci95_common1437": ci.get("POOLED_FUZZ_COMMON1437"),
            "ci95_ood_454": ci.get("OOD_454_FUZZ"),
        }

    track_b_ladder = [
        pt for pt in [
            _he_pt("v4_direct_s40_track_b_nosig_1shot", "Rosetta-Fast (e=0.00)", 0.00, False),
            _he_pt("v4_think_s60_track_b_nosig_1shot_think8k", "Rosetta (e=0.35)", 0.35, False),
            _he_pt("rosetta_plus_track_b_e35", "Rosetta+ (e=0.35)", 0.35, True),
            _he_pt("rosetta_plus_track_b_e55", "Rosetta+ (e=0.55)", 0.55, True),
            _he_pt("rosetta_plus_track_b_e95", "Rosetta+ (e=0.95)", 0.95, True),
        ] if pt is not None
    ]
    track_a_ladder = [
        pt for pt in [
            _he_pt("v4_direct_s40_track_a_nosig_1shot", "Rosetta-Fast (e=0.00)", 0.00, False),
            _he_pt("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35)", 0.35, False),
            _he_pt("rosetta_plus_track_a_e35", "Rosetta+ (e=0.35)", 0.35, True),
            _he_pt("rosetta_plus_track_a_e55", "Rosetta+ (e=0.55)", 0.55, True),
            _he_pt("rosetta_plus_track_a_e95", "Rosetta+ (e=0.95)", 0.95, True),
        ] if pt is not None
    ]
    bench8_ladder = [
        pt for pt in [
            _b8_pt("v4_direct_s40_8bench_nosig_1shot", "Rosetta-Fast (e=0.00)", 0.00, False),
            _b8_pt("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35)", 0.35, False),
            _b8_pt("rosetta_plus_8bench_e55", "Rosetta+ (e=0.55)", 0.55, True),
            _b8_pt("rosetta_plus_8bench_e95", "Rosetta+ (e=0.95)", 0.95, True),
        ] if pt is not None
    ]
    ood_454_ladder = [
        {
            "tag": pt["tag"],
            "codename": pt["codename"],
            "effort": pt["effort"],
            "budget_forcing": pt["budget_forcing"],
            "fuzz_k": pt["ood_454"]["fuzz_k"],
            "fuzz_n": pt["ood_454"]["fuzz_n"],
            "fuzz_pct": pt["ood_454"]["fuzz_pct2"],
            "build_pct": pt["ood_454"]["build_pct"],
            "r2i": pt["ood_454"]["r2i"],
            "avg_tokens": pt["ood_454"].get("tok_per_row"),
            "budget_forced_count": pt["ood_454"].get("budget_forced_count"),
            "ci95": pt.get("ci95_ood_454"),
            "by_split": {sp: pt["by_split"][sp] for sp in OOD_4_SPLITS if sp in pt["by_split"]},
        }
        for pt in bench8_ladder if pt.get("ood_454")
    ]

    return {
        "track_b": track_b_ladder,
        "track_a": track_a_ladder,
        "bench8": bench8_ladder,
        "ood_454": ood_454_ladder,
        "controls": {
            "base_thinking_track_b": _he_pt("v4_probe_base_track_b_nosig_1shot_think8k", "Base Thinking (e=0.35)", 0.35, False),
            "base_thinking_track_a": _he_pt("v4_probe_base_track_a_nosig_1shot_think8k", "Base Thinking (e=0.35)", 0.35, False),
            "base_thinking_8bench": _b8_pt("base_8bench_nosig_1shot_think8k", "Base Thinking (e=0.35)", 0.35, False),
            "rosetta_sig_8bench": _b8_pt("v4_flagship_8bench_sig_1shot_think8k", "Rosetta Sig (e=0.35)", 0.35, False),
            "anvil_hybrid3_8bench": _b8_pt("v3_flagship_8bench_hybrid3", "Rosetta-Repair (Hybrid-3)", 0.00, False),
        },
        "mcnemar": {
            "bench8": v4_stats.get("bench8", {}).get("comparisons", {}),
            "track_b": v4_stats.get("track_b", {}).get("comparisons", {}),
            "track_a": v4_stats.get("track_a", {}).get("comparisons", {}),
        },
    }


def build_frontier_head_to_head_section(
    models: dict[str, Any],
    humaneval_tracks: dict[str, Any],
    sec: dict[str, Any],
    stats: dict[str, Any],
    mem_audit: dict[str, Any],
) -> dict[str, Any]:
    """Complete frontier head-to-head comparison across OOD-454, Track B, Track A, security PoCs, and memorization."""
    he_runs = humaneval_tracks.get("runs", {})
    he_bases = humaneval_tracks.get("baselines", {})
    sec_sys = sec.get("systems", {})
    v4_stats = stats.get("v4_comparisons", {})
    ci_all = stats.get("bootstrap_ci95_by_model", {})

    ood_specs = [
        ("rosetta_plus_8bench_e95", "Rosetta+ (e=0.95)", "rosetta_plus_7bench_e95"),
        ("rosetta_plus_8bench_e55", "Rosetta+ (e=0.55)", None),
        ("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35)", "rosetta_8bench_nosig_1shot"),
        ("v4_direct_s40_8bench_nosig_1shot", "Rosetta-Fast (e=0.00)", None),
        ("base_8bench_nosig_1shot_think8k", "Base Thinking (e=0.35)", None),
        ("omp_astra_ood_nosig_1shot", "GPT-6 Astra (medium)", "omp_astra_ood_nosig_1shot"),
        ("omp_opus55_ood_nosig_1shot", "Claude Opus 5.5 (medium)", "omp_opus55_ood_nosig_1shot"),
        ("sk2decompile_6.7b_full", "SK2Decompile-6.7B", "sk2decompile_6.7b_full"),
        ("raw_ghidra", "Raw Ghidra 12.2", "raw_ghidra"),
        ("v4_flagship_8bench_sig_1shot_think8k", "Rosetta Sig (e=0.35)", "v4_flagship_8bench_sig_1shot_think8k"),
        ("v3_flagship_8bench_hybrid3", "Rosetta-Repair (Hybrid-3)", "v3_flagship_8bench_hybrid3"),
    ]

    ood_454_systems: dict[str, Any] = {}
    for tag, label, sec_tag in ood_specs:
        m = models.get(tag)
        if not m or "OOD_454" not in m:
            continue
        o = m["OOD_454"]
        ood_454_systems[tag] = {
            "tag": tag,
            "label": label,
            "fuzz_k": o["fuzz_k"],
            "fuzz_n": o["fuzz_n"],
            "fuzz_pct": o["fuzz_pct2"],
            "build_k": o["build_k"],
            "build_pct": o["build_pct"],
            "r2i": o["r2i"],
            "inv_callees": o["inv_callees"],
            "avg_tokens": o.get("tok_per_row"),
            "ci95": ci_all.get(tag, {}).get("OOD_454_FUZZ"),
            "splits": {
                sp: {
                    "fuzz_k": m[sp]["fuzz_k"],
                    "fuzz_n": m[sp]["fuzz_n"],
                    "fuzz_pct": m[sp]["fuzz_pct2"],
                    "build_k": m[sp]["build_k"],
                    "build_pct": m[sp]["build_pct"],
                    "cp_k": m[sp].get("cp_k"),
                    "ca_k": m[sp].get("ca_k"),
                    "cp_n": m[sp].get("cp_n"),
                    "cp_pct": m[sp].get("cp_pct"),
                    "ca_pct": m[sp].get("ca_pct"),
                    "r2i": m[sp]["r2i"],
                    "inv_callees": m[sp]["inv_callees"],
                    "avg_tokens": m[sp].get("tok_per_row"),
                }
                for sp in OOD_4_SPLITS if sp in m
            },
            "security_audit": sec_sys.get(sec_tag) if sec_tag else None,
        }

    tb_tags = [
        ("rosetta_plus_track_b_e95", "Rosetta+ (e=0.95)"),
        ("rosetta_plus_track_b_e55", "Rosetta+ (e=0.55)"),
        ("rosetta_plus_track_b_e35", "Rosetta+ (e=0.35)"),
        ("v4_think_s60_track_b_nosig_1shot_think8k", "Rosetta (e=0.35)"),
        ("v4_direct_s40_track_b_nosig_1shot", "Rosetta-Fast (e=0.00)"),
        ("v4_probe_base_track_b_nosig_1shot_think8k", "Base Thinking (e=0.35)"),
        ("omp_opus55_track_b_nosig_1shot", "Claude Opus 5.5 (medium)"),
        ("omp_astra_track_b_nosig_1shot", "GPT-6 Astra (medium)"),
        ("raw_ghidra_track_b", "Raw Ghidra 12.2 (Track B)"),
    ]
    track_b_systems: dict[str, Any] = {}
    for tag, label in tb_tags:
        r = he_runs.get(tag) or he_bases.get(tag)
        if not r:
            continue
        track_b_systems[tag] = {
            "tag": tag,
            "label": label,
            "re_exe_pct": r["re_exe_pct2"],
            "re_com_pct": r["re_com_pct2"],
            "ship_k": r["ship_k"],
            "ship_n": r["ship_n"],
            "fuzz_k": r["fuzz_k"],
            "fuzz_n": r["fuzz_n"],
            "fuzz_pct": r["fuzz_pct2"],
            "r2i": r["r2i"],
            "inv_callees": r["inv_callees"],
            "avg_tokens": r.get("tok_per_row"),
            "by_opt": r["by_opt"],
            "ci95_re_exe": r.get("ci95_re_exe"),
        }

    ta_tags = [
        ("rosetta_plus_track_a_e95", "Rosetta+ (e=0.95)"),
        ("rosetta_plus_track_a_e55", "Rosetta+ (e=0.55)"),
        ("rosetta_plus_track_a_e35", "Rosetta+ (e=0.35)"),
        ("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35)"),
        ("v4_direct_s40_track_a_nosig_1shot", "Rosetta-Fast (e=0.00)"),
        ("v4_probe_base_track_a_nosig_1shot_think8k", "Base Thinking (e=0.35)"),
        ("omp_opus55_ood_nosig_1shot", "Claude Opus 5.5 (medium)"),
        ("sk2decompile_6.7b_full", "SK2Decompile-6.7B"),
        ("raw_ghidra", "Raw Ghidra (HF)"),
    ]
    track_a_systems: dict[str, Any] = {}
    for tag, label in ta_tags:
        r = he_runs.get(tag) or he_bases.get(tag)
        if not r:
            continue
        track_a_systems[tag] = {
            "tag": tag,
            "label": label,
            "re_exe_pct": r["re_exe_pct2"],
            "re_com_pct": r["re_com_pct2"],
            "ship_k": r["ship_k"],
            "ship_n": r["ship_n"],
            "fuzz_k": r["fuzz_k"],
            "fuzz_n": r["fuzz_n"],
            "fuzz_pct": r["fuzz_pct2"],
            "r2i": r["r2i"],
            "inv_callees": r["inv_callees"],
            "avg_tokens": r.get("tok_per_row"),
            "by_opt": r["by_opt"],
            "ci95_re_exe": r.get("ci95_re_exe"),
        }

    invented_callees = {
        "track_b": {tag: r["inv_callees"] for tag, r in track_b_systems.items()},
        "ood_454": {tag: r["inv_callees"] for tag, r in ood_454_systems.items()},
    }

    sec_keys = [
        "raw_ghidra",
        "sk2decompile_6.7b_full",
        "llm4decompile_6.7b_v2_full",
        "autodecompiler_6.7b_pscode_full",
        "omp_opus55_ood_nosig_1shot",
        "omp_astra_ood_nosig_1shot",
        "rosetta_8bench_nosig_1shot",
        "rosetta_plus_7bench_e95",
        "v4_flagship_8bench_sig_1shot_think8k",
        "v3_flagship_8bench_nosig_1turn",
        "v3_flagship_8bench_hybrid3",
        "ground_truth_ref",
    ]
    security_audit_summary = {k: sec_sys[k] for k in sec_keys if k in sec_sys}

    return {
        "ood_454_splits": OOD_4_SPLITS,
        "ood_454_n": 454,
        "ood_454": ood_454_systems,
        "track_b": track_b_systems,
        "track_a": track_a_systems,
        "invented_callees": invented_callees,
        "security_audit": security_audit_summary,
        "mcnemar_ood_454": v4_stats.get("ood_454", {}).get("comparisons", {}),
        "mcnemar_track_b": v4_stats.get("track_b", {}).get("comparisons", {}),
        "memorization": mem_audit,
    }


def compute_v4_training_summary() -> dict[str, Any]:
    """Parse dev & train trajectories, cutoff collapse, token efficiency, and configs for v4 RL runs."""
    out: dict[str, Any] = {}
    for rn, codename, regime in V4_TRAINING_RUNS:
        rdir = RUNS / rn
        cfg = _load(rdir / "config.json") or {}
        ckpts = _load(rdir / "checkpoints.json") or []
        rows = _load_jsonl(rdir / "metrics.jsonl")
        if not rdir.exists() or (not rows and not cfg):
            out[rn] = {"run_name": rn, "codename": codename, "regime": regime, "present": False}
            continue

        tr_rows = [r for r in rows if r.get("train/reward") is not None]
        dev_rows = [r for r in rows if r.get("dev/reward") is not None or r.get("dev_nosig/reward") is not None]
        max_steps = cfg.get("max_steps")
        completed_steps = max((int(r.get("step", 0)) for r in rows), default=0)

        dev_curve: list[dict[str, Any]] = []
        for r in dev_rows:
            pt: dict[str, Any] = {"step": int(r.get("step", 0))}
            if r.get("dev/reward") is not None:
                pt["dev_reward"] = r["dev/reward"]
                pt["dev_all_match_pct"] = round(100.0 * float(r.get("dev/all_match_rate", 0.0)), 2)
                pt["dev_compile_pct"] = round(100.0 * float(r.get("dev/compile_rate", 0.0)), 2)
                pt["dev_forbidden_pct"] = round(100.0 * float(r.get("dev/forbidden_rate", 0.0)), 2)
                pt["dev_r2i"] = r.get("dev/mean_r2i")
                pt["dev_inventions"] = r.get("dev/mean_inventions")
                pt["dev_asan_crash_pct"] = round(100.0 * float(r.get("dev/asan_crash_rate", 0.0)), 2)
            if r.get("dev_nosig/reward") is not None:
                pt["dev_nosig_reward"] = r["dev_nosig/reward"]
                pt["dev_nosig_all_match_pct"] = round(100.0 * float(r.get("dev_nosig/all_match_rate", 0.0)), 2)
                pt["dev_nosig_compile_pct"] = round(100.0 * float(r.get("dev_nosig/compile_rate", 0.0)), 2)
                pt["dev_nosig_forbidden_pct"] = round(100.0 * float(r.get("dev_nosig/forbidden_rate", 0.0)), 2)
                pt["dev_nosig_r2i"] = r.get("dev_nosig/mean_r2i")
                pt["dev_nosig_inventions"] = r.get("dev_nosig/mean_inventions")
                pt["dev_nosig_asan_crash_pct"] = round(100.0 * float(r.get("dev_nosig/asan_crash_rate", 0.0)), 2)
            if r.get("dev/combined_reward") is not None:
                pt["dev_combined_reward"] = r["dev/combined_reward"]
            dev_curve.append(pt)

        train_curve: list[dict[str, Any]] = [
            {
                "step": int(r.get("step", 0)),
                "train_reward": r.get("train/reward"),
                "train_all_match_pct": round(100.0 * float(r.get("train/all_match_rate", 0.0)), 2),
                "train_nosig_all_match_pct": round(100.0 * float(r.get("train/nosig_all_match_rate", 0.0)), 2) if r.get("train/nosig_all_match_rate") is not None else None,
                "train_forbidden_pct": round(100.0 * float(r.get("train/forbidden_rate", 0.0)), 2),
                "train_mean_gen_tokens": r.get("train/mean_gen_tokens"),
                "step_s": r.get("time/step_s"),
            }
            for r in tr_rows
        ]

        best_nosig_rew = max((x for x in dev_curve if "dev_nosig_reward" in x), key=lambda x: x["dev_nosig_reward"], default=None)
        best_nosig_match = max((x for x in dev_curve if "dev_nosig_all_match_pct" in x), key=lambda x: x["dev_nosig_all_match_pct"], default=None)
        best_comb = max((x for x in dev_curve if "dev_combined_reward" in x), key=lambda x: x["dev_combined_reward"], default=None)

        out[rn] = {
            "run_name": rn,
            "codename": codename,
            "regime": regime,
            "present": True,
            "status": "complete" if (max_steps and completed_steps >= int(max_steps)) else "in_progress",
            "completed_steps": completed_steps,
            "max_steps": max_steps,
            "config": cfg,
            "checkpoints": ckpts,
            "init_dev": dev_curve[0] if dev_curve else None,
            "final_dev": dev_curve[-1] if dev_curve else None,
            "best_dev_nosig_reward": best_nosig_rew,
            "best_dev_nosig_match": best_nosig_match,
            "best_dev_combined": best_comb,
            "total_wall_s": round(sum(float(r.get("time/step_s", 0.0)) for r in tr_rows), 1),
            "dev_curve": dev_curve,
            "train_curve": train_curve,
        }
    return out


def main() -> None:
    auto_tags = _discover_auto_tags()
    tags = [
        "raw_ghidra",
        "llm4decompile_1.3b_v2_full",
        "llm4decompile_6.7b_v2_full",
        "autodecompiler_6.7b_pscode_full",
        "sk2decompile_6.7b_full",
        "inkling_zs_direct",
        "rft_sft",
        "inkling_rl_main",
        "rl_v2_main_s200",
        "rl_v2_seed2_1turn",
        "rl_v2_seed3_1turn",
        "rl_v2_main_s200_nosig",
        "rl_v2_main_s200_cegar2",
        "cegar_rl_v2_joint_1turn",
        "cegar_rl_v2_joint_cegar2",
        "cegar_rl_v2_joint_hybrid2",
        "cegar_rl_v2_joint_hybrid3",
    ]
    for t in auto_tags:
        if t not in tags and any((EVALS / t / f"{sp}_records.jsonl").exists() for sp in ALL_8_SPLITS):
            tags.append(t)
    for t in V4_AND_FRONTIER_MODEL_TAGS:
        if t not in tags and (EVALS / t).exists() and any((EVALS / t / f"{sp}_records.jsonl").exists() for sp in ALL_8_SPLITS):
            tags.append(t)

    models: dict[str, Any] = {}
    for t in tags:
        if (EVALS / t).exists():
            models[t] = compute_exact_from_records(t)

    stats = _load(EVALS / "stat_tests.json") or _load(EVALS / "statistical_tests.json") or {}
    sec = _load(EVALS / "security_audit_study.json") or {}
    hack = _load(RUNS / "reward_hacking_audit.json") or {}
    w1_hack = _load(EVALS / "audit_hacking_w1.json") or {}
    v3_hack = _load(EVALS / "audit_hacking_v3.json") or w1_hack or {}
    v4_hack = _load(EVALS / "audit_hacking_v4.json") or {}
    v3_corpus_audit = _load(DATASETS / "v3_leakage_audit.json") or {}
    v4_corpus_audit = _load(DATASETS / "v4_leakage_audit.json") or {}
    mem_audit = _load(EVALS / "frontier_memorization_audit.json") or {}
    judges = {}
    jdir = EVALS / "judge_v2"
    if jdir.exists():
        for jp in sorted(jdir.glob("*.json")):
            judges[jp.stem] = _load(jp)
    judge_v3 = {}
    for jp in sorted(EVALS.glob("judge_v3_*.json")):
        payload = _load(jp)
        if payload is not None:
            judge_v3[jp.stem] = payload
            judges[jp.stem] = payload
    judge_v4 = {}
    for jstem in ("judge_rosetta_vs_ghidra", "judge_rosetta_vs_sk2"):
        payload = _load(EVALS / f"{jstem}.json")
        if payload is not None:
            judge_v4[jstem] = payload
            judges[jstem] = payload

    ms = compute_multiseed_stats()
    three_seed_v2 = stats.get("three_seed_v2") or ms.get("eval_multiseed") or {}
    humaneval_tracks = build_humaneval_tracks_section(stats, auto_tags)
    v3_full8_runs = build_v3_full8_runs_section(models, stats)
    asm_only_probe = build_asm_only_probe_section(stats)
    v3_training = compute_v3_training_summary()
    v4_effort_scaling = build_v4_effort_scaling_section(models, humaneval_tracks, stats)
    frontier_head_to_head = build_frontier_head_to_head_section(models, humaneval_tracks, sec, stats, mem_audit)
    v4_training = compute_v4_training_summary()

    data = {
        "models": models,
        "stats": stats,
        "security_audit": sec,
        "judges": judges,
        "judge_v3": judge_v3,
        "judge_v4": judge_v4,
        "hacking_audit": hack,
        "multiseed": ms,
        "three_seed_v2": three_seed_v2,
        "humaneval_tracks": humaneval_tracks,
        "v3_corpus_audit": v3_corpus_audit,
        "v4_corpus_audit": v4_corpus_audit,
        "wave1_hacking_audit": w1_hack,
        "v3_hacking_audit": v3_hack,
        "v4_hacking_audit": v4_hack,
        "v3_full8_runs": v3_full8_runs,
        "asm_only_probe": asm_only_probe,
        "v3_training": v3_training,
        "v4_training": v4_training,
        "v4_effort_scaling": v4_effort_scaling,
        "frontier_head_to_head": frontier_head_to_head,
        "published_sota_anchors": PUBLISHED_SOTA_ANCHORS,
    }
    (REPO / "paper_data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

    site_dir = REPO / "site"
    site_dir.mkdir(parents=True, exist_ok=True)
    site_js = site_dir / "site_data.js"
    compact_json = json.dumps(data, separators=(",", ":"))
    site_js.write_text(
        f"window.DECOMP_DATA = {compact_json};\nwindow.PAPER_DATA = window.DECOMP_DATA;\n",
        encoding="utf-8",
    )

    print(
        f"Saved {REPO / 'paper_data.json'} + {site_js} "
        f"({len(models)} models, {len(judges)} judge matchups ({len(judge_v3)} v3), "
        f"{len(sec.get('systems', {}))} security-audited systems, "
        f"{three_seed_v2.get('n_seeds', 0)} v2 seeds, "
        f"{len(humaneval_tracks.get('runs', {}))} HumanEval track runs, "
        f"{v3_full8_runs.get('n_total_full8', 0)} v3 full-8 runs, "
        f"{asm_only_probe.get('n_runs', 0)} asm-only probes, "
        f"v3_corpus_rows={v3_corpus_audit.get('train_rows', 0)})"
    )

    # Print clean summary verification table
    print("\n=== EXACT VERIFIED POOLED SUMMARY (NO DOUBLE ROUNDING) ===")
    for t in [
        "raw_ghidra", "llm4decompile_1.3b_v2_full", "llm4decompile_6.7b_v2_full",
        "autodecompiler_6.7b_pscode_full", "sk2decompile_6.7b_full",
        "inkling_zs_direct", "rft_sft",
        "rl_v2_main_s200", "rl_v2_seed2_1turn", "rl_v2_seed3_1turn",
        "cegar_rl_v2_joint_1turn", "cegar_rl_v2_joint_cegar2",
        "cegar_rl_v2_joint_hybrid2", "cegar_rl_v2_joint_hybrid3",
    ] + [t for t in auto_tags if t in models]:
        if t not in models:
            continue
        p = models[t]["POOLED"]
        he = models[t].get("humaneval_fullabi", {})
        mb = models[t].get("mbpp", {})
        c_str = f" [c1437={p['fuzz_common_k']}/{p['fuzz_common_n']} {p['fuzz_common_pct2']:.2f}%]" if p.get("fuzz_common_n") == 1437 and p["fuzz_n"] != 1437 else ""
        print(
            f"  {t:36s} | splits={p['n_splits']}/8 | Pooled Fuzz={p['fuzz_k']:4d}/{p['fuzz_n']:4d} ({p['fuzz_pct2']:5.2f}%){c_str} "
            f"| HE Re-exe={str(he.get('re_exe_pct2')):>6s}% | MBPP Re-exe={str(mb.get('re_exe_pct2')):>6s}% | R2I={p['r2i']:5.1f}"
        )

    print("\n=== HUMANEVAL-656 TRACK A / B / C SUMMARY ===")
    for group_name, grp in [("BASELINES", humaneval_tracks["baselines"]), ("RUNS", humaneval_tracks["runs"])]:
        print(f"  -- {group_name} --")
        for t, m in grp.items():
            print(
                f"  {t:36s} | {m['track']:22s} | Re-exe={m['ship_k']:3d}/{m['ship_n']} ({m['re_exe_pct2']:5.2f}%) "
                f"| Fuzz={m['fuzz_k']:3d}/{m['fuzz_n']} ({m['fuzz_pct2']:5.2f}%) | Div|P={str(m['div_given_pass_pct']):>5s}% | R2I={m['r2i']:4.1f}"
            )

    if asm_only_probe["runs"]:
        print(f"\n=== ASM-ONLY PROBE SUMMARY (N={asm_only_probe['n_tasks']}) ===")
        for t, m in asm_only_probe["runs"].items():
            print(
                f"  {t:36s} | Re-exe={m['ship_k']:3d}/{m['ship_n']} ({m['re_exe_pct2']:5.2f}%) "
                f"| Fuzz={m['fuzz_k']:3d}/{m['fuzz_n']} ({m['fuzz_pct2']:5.2f}%) | Build={m['build_pct']:5.1f}% | R2I={m['r2i']:4.1f}"
            )

    print("\n=== v3 TRAINING SUMMARY ===")
    for rn, info in v3_training.items():
        if not info.get("present"):
            print(f"  {rn:26s} | status={info['status']}")
            continue
        fd = info.get("final_dev") or {}
        bc = info.get("best_dev_combined") or {}
        print(
            f"  {rn:26s} | {info['status']:11s} | steps={info['completed_steps']}/{info.get('max_steps')} "
            f"| final sig={fd.get('dev_all_match_pct')}% nosig={fd.get('dev_nosig_all_match_pct')}% "
            f"| best_comb={bc.get('dev_combined_reward')}@s{bc.get('step')}"
        )

    print("\n=== v4 EFFORT SCALING SUMMARY ===")
    for suite_k in ("track_b", "track_a", "bench8", "ood_454"):
        print(f"  -- {suite_k} --")
        for pt in v4_effort_scaling.get(suite_k, []):
            if suite_k in ("track_b", "track_a"):
                print(
                    f"  {pt['codename']:20s} (e={pt['effort']:.2f}, bf={str(pt['budget_forcing']):5s}) | "
                    f"Re-exe={pt['ship_k']}/{pt['ship_n']} ({pt['re_exe_pct']:.2f}%) | "
                    f"Fuzz={pt['fuzz_k']}/{pt['fuzz_n']} ({pt['fuzz_pct']:.2f}%) | "
                    f"tok={pt['avg_tokens']} | bf_cnt={pt['budget_forced_count']}"
                )
            elif suite_k == "bench8":
                print(
                    f"  {pt['codename']:20s} (e={pt['effort']:.2f}) | "
                    f"Fuzz={pt['fuzz_k']}/{pt['fuzz_n']} ({pt['fuzz_pct']:.2f}%) "
                    f"[c1437={pt['fuzz_common1437_pct']}% | prim={pt['primary_pct']}%] | "
                    f"OOD454={pt['ood_454'].get('fuzz_pct2')}% | tok={pt['avg_tokens']} | bf_cnt={pt['budget_forced_count']}"
                )
            else:
                print(
                    f"  {pt['codename']:20s} (e={pt['effort']:.2f}) | "
                    f"OOD454={pt['fuzz_k']}/{pt['fuzz_n']} ({pt['fuzz_pct']:.2f}%) | tok={pt['avg_tokens']}"
                )

    print("\n=== FRONTIER HEAD-TO-HEAD (OOD-454) ===")
    for tag, r in frontier_head_to_head.get("ood_454", {}).items():
        sp_str = " ".join(f"{sp[:4]}={r['splits'][sp]['fuzz_pct']:.1f}%" for sp in OOD_4_SPLITS if sp in r["splits"])
        sa_r = r.get("security_audit") or {}
        poc_s = f"PoC={sa_r.get('poc_verified_count')}/{sa_r.get('n_vuln')} F1={sa_r.get('f1_pct')}%" if sa_r else ""
        print(f"  {r['label']:26s} | OOD454={r['fuzz_k']:3d}/{r['fuzz_n']} ({r['fuzz_pct']:5.2f}%) | {sp_str} | inv_c={r['inv_callees']:2d} | {poc_s}")

    print("\n=== v4 TRAINING SUMMARY ===")
    for rn, info in v4_training.items():
        if not info.get("present"):
            continue
        idv = info.get("init_dev") or {}
        bdv = info.get("best_dev_combined") or {}
        print(
            f"  {rn:20s} ({info['codename']:7s}) | steps={info['completed_steps']}/{info.get('max_steps')} "
            f"| s0 nosig={idv.get('dev_nosig_all_match_pct')}% (forb={idv.get('dev_nosig_forbidden_pct')}%) "
            f"-> best@s{bdv.get('step')} nosig={bdv.get('dev_nosig_all_match_pct')}% (forb={bdv.get('dev_nosig_forbidden_pct')}%, comb={bdv.get('dev_combined_reward')})"
        )


if __name__ == "__main__":
    main()

"""Paired statistical significance tests (exact McNemar test + 95% bootstrap CIs + exact k/N counts)
across all 8 frozen v2 benchmarks (both fuzz-oracle exact match and shipped unit-test Re-exe),
plus HumanEval-Decompile Track A/B/C Wave-1 (+ auto-discovered v3_*) comparisons and true 3-seed mean +/- std.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from train.task_io import load_jsonl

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

V4_8BENCH_AND_OOD_TAGS = [
    "rosetta_plus_8bench_e95",
    "rosetta_plus_8bench_e55",
    "rosetta_plus_7bench_e95",
    "rosetta_plus_7bench_e55",
    "rosetta_8bench_nosig_1shot",
    "v4_flagship_8bench_sig_1shot_think8k",
    "v4_direct_s40_8bench_nosig_1shot",
    "base_8bench_nosig_1shot_think8k",
    "omp_opus55_ood_nosig_1shot",
    "omp_astra_ood_nosig_1shot",
]

V4_HE_TAGS = [
    "rosetta_plus_track_b_e95",
    "rosetta_plus_track_b_e55",
    "rosetta_plus_track_b_e35",
    "v4_think_s60_track_b_nosig_1shot_think8k",
    "v4_direct_s40_track_b_nosig_1shot",
    "v4_probe_base_track_b_nosig_1shot_think8k",
    "omp_opus55_track_b_nosig_1shot",
    "omp_astra_track_b_nosig_1shot",
    "rosetta_plus_track_a_e95",
    "rosetta_plus_track_a_e55",
    "rosetta_plus_track_a_e35",
    "v4_think_s60_track_a_nosig_1shot_think8k",
    "v4_direct_s40_track_a_nosig_1shot",
    "v4_probe_base_track_a_nosig_1shot_think8k",
    "rosetta_8bench_nosig_1shot",
    "v4_direct_s40_8bench_nosig_1shot",
    "v4_flagship_8bench_sig_1shot_think8k",
    "base_8bench_nosig_1shot_think8k",
    "omp_opus55_ood_nosig_1shot",
]

THREE_SEED_V2_SPECS = [
    ("rl_v2_main_s200", 42),
    ("rl_v2_seed2_1turn", 2026),
    ("rl_v2_seed3_1turn", 777),
]

WAVE1_HE_TAGS = [
    "w1_v2_track_a_nosig_bon4",
    "w1_v2_track_b_nosig_bon4",
    "w1_v2_fullabi_hybrid3",
    "w1_v2_fullabi_bon4_cegar3",
    "w1_v2_track_b_bon4_cegar3",
]

HE_BASELINES = [
    "raw_ghidra",
    "raw_ghidra_track_b",
    "llm4decompile_6.7b_v2_full",
    "autodecompiler_6.7b_pscode_full",
    "sk2decompile_6.7b_full",
    "cegar_rl_v2_joint_hybrid3",
    "rl_v2_main_s200_nosig",
    "w1_v2_track_a_nosig_bon4",
    "w1_v2_track_b_nosig_bon4",
    "w1_v2_fullabi_hybrid3",
    "w1_v2_fullabi_bon4_cegar3",
    "w1_v2_track_b_bon4_cegar3",
]

ASM_ONLY_PROBE_CANONICAL = [
    "probe_asm_only_base_1turn",
    "probe_asm_only_v3s80_1turn",
    "probe_asm_only_v3s80_bon4",
]


def _binom_two_sided_half(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value for H0: p = 0.5 using pure stdlib math."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    # Sum P(X <= m) + P(X >= n - m) = 2 * sum_{i=0..m} C(n, i) * 2^{-n}
    # Use log-space via lgamma for arbitrarily large n with zero overflow
    log2_n = n * math.log(2.0)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n) for i in range(m + 1))
    return min(1.0, 2.0 * tail)


def mcnemar_exact(a_pass: list[bool], b_pass: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing paired binary outcomes A (baseline) vs B (ours)."""
    assert len(a_pass) == len(b_pass)
    n = len(a_pass)
    ka = sum(a_pass)
    kb = sum(b_pass)
    n01 = sum(1 for a, b in zip(a_pass, b_pass) if (not a) and b)  # B wins
    n10 = sum(1 for a, b in zip(a_pass, b_pass) if a and (not b))  # A wins
    n_disc = n01 + n10
    p_val = _binom_two_sided_half(n01, n_disc) if n_disc > 0 else 1.0
    return {
        "n_paired": n,
        "a_k": ka,
        "b_k": kb,
        "a_rate_pct": round(100.0 * ka / max(n, 1), 2),
        "b_rate_pct": round(100.0 * kb / max(n, 1), 2),
        "delta_pct": round(100.0 * (kb - ka) / max(n, 1), 2),
        "b_wins_n01": n01,
        "a_wins_n10": n10,
        "p_value": p_val,
        "sig": "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns")),
    }


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(vals) / n
    try:
        import numpy as np
        arr = np.asarray(vals, dtype=np.float64)
        rng = np.random.default_rng(seed)
        if np.all((arr == 0.0) | (arr == 100.0)):
            p = float(arr.mean() / 100.0)
            boots = np.sort(rng.binomial(n, p, size=n_boot) * (100.0 / n))
        else:
            idx = rng.integers(0, n, size=(n_boot, n))
            boots = np.sort(arr[idx].mean(axis=1))
        return round(mean, 2), round(float(boots[int(0.025 * n_boot)]), 2), round(float(boots[int(0.975 * n_boot)]), 2)
    except Exception:
        rng_py = random.Random(seed)
        boots_py = [sum(vals[rng_py.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
        boots_py.sort()
        return round(mean, 2), round(boots_py[int(0.025 * n_boot)], 2), round(boots_py[int(0.975 * n_boot)], 2)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    """Unbiased sample mean and standard deviation (ddof=1)."""
    if not vals:
        return 0.0, 0.0
    mu = sum(vals) / len(vals)
    if len(vals) < 2:
        return round(mu, 2), 0.0
    var = sum((x - mu) ** 2 for x in vals) / (len(vals) - 1)
    return round(mu, 2), round(math.sqrt(var), 2)


def _discover_auto_tags(eval_dir: Path, prefixes: tuple[str, ...] = ("v3_", "w2_", "w3_")) -> list[str]:
    found: list[str] = []
    if not eval_dir.exists():
        return found
    for d in sorted(eval_dir.iterdir()):
        if d.is_dir() and any(d.name.startswith(p) for p in prefixes):
            if any(d.glob("*_records.jsonl")):
                found.append(d.name)
    return found


def _load_humaneval_records(eval_dir: Path, tag: str) -> tuple[str | None, list[dict[str, Any]]]:
    tdir = eval_dir / tag
    for sp in ("humaneval_fullabi", "humaneval_track_b", "humaneval"):
        p = tdir / f"{sp}_records.jsonl"
        if p.exists():
            return sp, load_jsonl(p)
    return None, []


def _read_checkpoint(eval_dir: Path, tag: str) -> str:
    sp = eval_dir / tag / "summary.json"
    if not sp.exists():
        return ""
    try:
        d = json.loads(sp.read_text(encoding="utf-8"))
        return str(d.get("checkpoint") or d.get("args", {}).get("checkpoint") or "")
    except Exception:
        return ""


def compute_three_seed_v2(
    eval_dir: Path,
    splits: list[str],
    cache_fuzz: dict[str, dict[str, dict[str, dict[str, Any]]]],
    cache_ship: dict[str, dict[str, dict[str, dict[str, Any]]]],
) -> dict[str, Any]:
    """Compute true 3-seed mean +/- std across rl_v2_main_s200 (seed 42),
    rl_v2_seed2_1turn (seed 2026), and rl_v2_seed3_1turn (seed 777) for every split + pooled.
    Also reports strictly matched common-task denominator stats (n=612 HE / n=1437 pooled)
    alongside each seed's full evaluated denominator (n=1437 / 1481 / 1481).
    """
    present = [(tag, sd) for tag, sd in THREE_SEED_V2_SPECS if (eval_dir / tag).exists()]
    seeds_meta = [
        {"tag": tag, "seed": sd, "checkpoint": _read_checkpoint(eval_dir, tag)}
        for tag, sd in present
    ]

    # Load full record dicts for all present seeds
    raw_recs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for tag, _ in present:
        raw_recs[tag] = {}
        for sp in splits:
            p = eval_dir / tag / f"{sp}_records.jsonl"
            if p.exists():
                raw_recs[tag][sp] = load_jsonl(p)

    per_split: dict[str, Any] = {}
    pooled_own: dict[str, dict[str, float]] = {
        tag: {"fk": 0, "fn": 0, "bk": 0, "sk": 0, "sn": 0, "r2i_sum": 0.0, "n_rows": 0}
        for tag, _ in present
    }
    pooled_common: dict[str, dict[str, int]] = {tag: {"fk": 0, "fn": 0} for tag, _ in present}

    for sp in splits:
        if not all(sp in raw_recs[tag] for tag, _ in present):
            continue
        # Common fuzz_applicable task IDs across all present seeds
        common_fuzz_ids = sorted(
            set.intersection(*(set(cache_fuzz.get(tag, {}).get(sp, {}).keys()) for tag, _ in present))
        ) if present else []

        sp_per_seed: dict[str, Any] = {}
        fuzz_rates: list[float] = []
        fuzz_common_rates: list[float] = []
        build_rates: list[float] = []
        r2i_vals: list[float] = []
        re_exe_rates: list[float] = []
        ca_rates: list[float] = []
        diff_denoms = False
        seen_fn: set[int] = set()

        for tag, sd in present:
            recs = raw_recs[tag][sp]
            gs = [r["greedy"] for r in recs]
            n_tot = len(gs)
            frows = [g for g in gs if g.get("fuzz_applicable")]
            srows = [g for g in gs if g.get("ship_err") != "no_shipped_test"]
            fcomp = [g for g in frows if g.get("fuzz_compiled")]
            cprows = [g for g in frows if g.get("n_crash_cases", 0) > 0]

            fk = sum(1 for g in frows if g.get("fuzz_all_match"))
            fn = len(frows)
            seen_fn.add(fn)
            bk = len(fcomp)
            sk = sum(1 for g in srows if g.get("ship_passed"))
            sn = len(srows)
            ca_k = sum(1 for g in cprows if g.get("crash_absence"))
            cp_n = len(cprows)

            fpct = 100.0 * fk / max(fn, 1)
            bpct = 100.0 * bk / max(fn, 1)
            r2i_m = sum(g.get("r2i", 0.0) for g in gs) / max(n_tot, 1)
            repct = (100.0 * sk / sn) if sn else None
            capct = (100.0 * ca_k / cp_n) if cp_n else None

            fk_com = sum(1 for tid in common_fuzz_ids if cache_fuzz[tag][sp][tid].get("fuzz_all_match"))
            fn_com = len(common_fuzz_ids)
            fpct_com = 100.0 * fk_com / max(fn_com, 1)

            fuzz_rates.append(fpct)
            fuzz_common_rates.append(fpct_com)
            build_rates.append(bpct)
            r2i_vals.append(r2i_m)
            if repct is not None:
                re_exe_rates.append(repct)
            if capct is not None:
                ca_rates.append(capct)

            sp_per_seed[tag] = {
                "seed": sd,
                "n_total": n_tot,
                "fuzz_k": fk,
                "fuzz_n": fn,
                "fuzz_pct": round(fpct, 2),
                "fuzz_common_k": fk_com,
                "fuzz_common_n": fn_com,
                "fuzz_common_pct": round(fpct_com, 2),
                "build_k": bk,
                "build_pct": round(bpct, 2),
                "ship_k": sk if sn else None,
                "ship_n": sn,
                "re_exe_pct": round(repct, 2) if repct is not None else None,
                "ca_pct": round(capct, 2) if capct is not None else None,
                "r2i": round(r2i_m, 2),
            }

            po = pooled_own[tag]
            po["fk"] += fk
            po["fn"] += fn
            po["bk"] += bk
            po["sk"] += sk
            po["sn"] += sn
            po["r2i_sum"] += sum(g.get("r2i", 0.0) for g in gs)
            po["n_rows"] += n_tot
            pooled_common[tag]["fk"] += fk_com
            pooled_common[tag]["fn"] += fn_com

        diff_denoms = len(seen_fn) > 1
        fm, fs = _mean_std(fuzz_rates)
        fcm, fcs = _mean_std(fuzz_common_rates)
        bm, bs = _mean_std(build_rates)
        rm, rs = _mean_std(r2i_vals)

        entry: dict[str, Any] = {
            "n_seeds": len(present),
            "common_fuzz_n": len(common_fuzz_ids),
            "denominators_differ": diff_denoms,
            "fuzz_mean": fm,
            "fuzz_std": fs,
            "fuzz_min": round(min(fuzz_rates), 2),
            "fuzz_max": round(max(fuzz_rates), 2),
            "fuzz_common_mean": fcm,
            "fuzz_common_std": fcs,
            "build_mean": bm,
            "build_std": bs,
            "r2i_mean": rm,
            "r2i_std": rs,
            "per_seed": sp_per_seed,
        }
        if len(re_exe_rates) == len(present):
            rem, res = _mean_std(re_exe_rates)
            entry["re_exe_mean"] = rem
            entry["re_exe_std"] = res
            entry["re_exe_min"] = round(min(re_exe_rates), 2)
            entry["re_exe_max"] = round(max(re_exe_rates), 2)
        if len(ca_rates) == len(present):
            cam, cas = _mean_std(ca_rates)
            entry["ca_mean"] = cam
            entry["ca_std"] = cas
        per_split[sp] = entry

    # Pooled across all 8 splits (both each seed's full evaluated fuzz_n AND common 1,437 tasks)
    if present:
        own_fuzz_rates = [100.0 * pooled_own[t]["fk"] / max(pooled_own[t]["fn"], 1) for t, _ in present]
        com_fuzz_rates = [100.0 * pooled_common[t]["fk"] / max(pooled_common[t]["fn"], 1) for t, _ in present]
        own_build_rates = [100.0 * pooled_own[t]["bk"] / max(pooled_own[t]["fn"], 1) for t, _ in present]
        own_r2i = [pooled_own[t]["r2i_sum"] / max(pooled_own[t]["n_rows"], 1) for t, _ in present]
        own_re_exe = [100.0 * pooled_own[t]["sk"] / max(pooled_own[t]["sn"], 1) for t, _ in present]

        fm, fs = _mean_std(own_fuzz_rates)
        fcm, fcs = _mean_std(com_fuzz_rates)
        bm, bs = _mean_std(own_build_rates)
        rm, rs = _mean_std(own_r2i)
        rem, res = _mean_std(own_re_exe)

        pooled_per_seed: dict[str, Any] = {}
        for tag, sd in present:
            po = pooled_own[tag]
            pc = pooled_common[tag]
            pooled_per_seed[tag] = {
                "seed": sd,
                "n_rows": int(po["n_rows"]),
                "fuzz_k": int(po["fk"]),
                "fuzz_n": int(po["fn"]),
                "fuzz_pct": round(100.0 * po["fk"] / max(po["fn"], 1), 2),
                "fuzz_common_k": int(pc["fk"]),
                "fuzz_common_n": int(pc["fn"]),
                "fuzz_common_pct": round(100.0 * pc["fk"] / max(pc["fn"], 1), 2),
                "build_k": int(po["bk"]),
                "build_pct": round(100.0 * po["bk"] / max(po["fn"], 1), 2),
                "ship_k": int(po["sk"]),
                "ship_n": int(po["sn"]),
                "re_exe_pct": round(100.0 * po["sk"] / max(po["sn"], 1), 2),
                "r2i": round(po["r2i_sum"] / max(po["n_rows"], 1), 2),
            }

        common_total_n = pooled_common[present[0][0]]["fn"]
        per_split["POOLED"] = {
            "n_seeds": len(present),
            "common_fuzz_n": int(common_total_n),
            "denominators_differ": len({pooled_own[t]["fn"] for t, _ in present}) > 1,
            "fuzz_mean": fm,
            "fuzz_std": fs,
            "fuzz_min": round(min(own_fuzz_rates), 2),
            "fuzz_max": round(max(own_fuzz_rates), 2),
            "fuzz_common_mean": fcm,
            "fuzz_common_std": fcs,
            "fuzz_common_min": round(min(com_fuzz_rates), 2),
            "fuzz_common_max": round(max(com_fuzz_rates), 2),
            "build_mean": bm,
            "build_std": bs,
            "re_exe_mean": rem,
            "re_exe_std": res,
            "r2i_mean": rm,
            "r2i_std": rs,
            "per_seed": pooled_per_seed,
        }

    # Per-seed pooled exact McNemar vs key baselines (strictly paired across all 8 splits)
    key_bases = ["raw_ghidra", "llm4decompile_6.7b_v2_full", "autodecompiler_6.7b_pscode_full", "sk2decompile_6.7b_full"]
    per_seed_vs_baselines: dict[str, dict[str, Any]] = {}
    for tag, _ in present:
        vs_map: dict[str, Any] = {}
        for base in key_bases:
            if base not in cache_fuzz:
                continue
            pa, pb = [], []
            for sp in splits:
                if sp in cache_fuzz.get(tag, {}) and sp in cache_fuzz[base]:
                    common = sorted(set(cache_fuzz[tag][sp].keys()) & set(cache_fuzz[base][sp].keys()))
                    pa.extend(bool(cache_fuzz[base][sp][tid]["fuzz_all_match"]) for tid in common)
                    pb.extend(bool(cache_fuzz[tag][sp][tid]["fuzz_all_match"]) for tid in common)
            if pa:
                vs_map[base] = mcnemar_exact(pa, pb)
        per_seed_vs_baselines[tag] = vs_map

    return {
        "n_seeds": len(present),
        "seeds": seeds_meta,
        "per_split": per_split,
        "per_seed_vs_baselines_pooled_fuzz": per_seed_vs_baselines,
    }


def compute_humaneval_tracks_stats(eval_dir: Path, auto_tags: list[str]) -> dict[str, Any]:
    """Compute exact McNemar p-values + 95% bootstrap CIs on HumanEval-Decompile (656 functions)
    comparing Wave-1 tracks (+ any auto-discovered v3_*/w2_*/w3_* runs) against all baselines.
    """
    v3_he_tags = []
    for t in auto_tags:
        sp, recs = _load_humaneval_records(eval_dir, t)
        if sp and recs:
            v3_he_tags.append(t)

    cand_tags = [t for t in WAVE1_HE_TAGS if _load_humaneval_records(eval_dir, t)[0] is not None]
    for t in v3_he_tags:
        if t not in cand_tags:
            cand_tags.append(t)

    base_tags = [t for t in HE_BASELINES if _load_humaneval_records(eval_dir, t)[0] is not None]
    v4_he_present = [t for t in V4_HE_TAGS if _load_humaneval_records(eval_dir, t)[0] is not None]
    all_he_tags = list(dict.fromkeys(base_tags + cand_tags + v4_he_present))

    loaded: dict[str, dict[str, Any]] = {}
    for tag in all_he_tags:
        sp, recs = _load_humaneval_records(eval_dir, tag)
        if not sp or not recs:
            continue
        by_id = {r["task_id"]: r for r in recs}
        loaded[tag] = {"split_file": sp, "by_id": by_id}

    # Common 612 fuzz-applicable task IDs (anchored by raw_ghidra / sk2decompile_6.7b_full)
    common612_anchor = "sk2decompile_6.7b_full" if "sk2decompile_6.7b_full" in loaded else (base_tags[0] if base_tags else None)
    common612_ids = sorted(
        tid for tid, r in loaded[common612_anchor]["by_id"].items() if r["greedy"].get("fuzz_applicable")
    ) if common612_anchor else []

    ci_by_model: dict[str, Any] = {}
    for tag, info in loaded.items():
        by_id = info["by_id"]
        tids = sorted(by_id.keys())
        re_exe_vals = [100.0 if by_id[t]["greedy"].get("ship_passed") else 0.0 for t in tids]
        re_com_vals = [100.0 if by_id[t]["greedy"].get("ship_compiled") else 0.0 for t in tids]
        fuzz_ids = [t for t in tids if by_id[t]["greedy"].get("fuzz_applicable")]
        fuzz_vals = [100.0 if by_id[t]["greedy"].get("fuzz_all_match") else 0.0 for t in fuzz_ids]
        r2i_vals = [float(by_id[t]["greedy"].get("r2i", 0.0)) for t in tids]

        em, elo, ehi = bootstrap_ci(re_exe_vals)
        cm, clo, chi = bootstrap_ci(re_com_vals)
        fm, flo, fhi = bootstrap_ci(fuzz_vals)
        rm, rlo, rhi = bootstrap_ci(r2i_vals)

        entry: dict[str, Any] = {
            "split_file": info["split_file"],
            "n_total": len(tids),
            "re_exe": {"k": int(sum(1 for v in re_exe_vals if v > 50)), "n": len(re_exe_vals), "mean": em, "ci95_lo": elo, "ci95_hi": ehi},
            "re_com": {"k": int(sum(1 for v in re_com_vals if v > 50)), "n": len(re_com_vals), "mean": cm, "ci95_lo": clo, "ci95_hi": chi},
            "fuzz": {"k": int(sum(1 for v in fuzz_vals if v > 50)), "n": len(fuzz_vals), "mean": fm, "ci95_lo": flo, "ci95_hi": fhi},
            "r2i": {"mean": rm, "ci95_lo": rlo, "ci95_hi": rhi},
        }
        if common612_ids and all(t in by_id and by_id[t]["greedy"].get("fuzz_applicable") for t in common612_ids):
            f612 = [100.0 if by_id[t]["greedy"].get("fuzz_all_match") else 0.0 for t in common612_ids]
            m6, lo6, hi6 = bootstrap_ci(f612)
            entry["fuzz_common612"] = {
                "k": int(sum(1 for v in f612 if v > 50)),
                "n": len(f612),
                "mean": m6,
                "ci95_lo": lo6,
                "ci95_hi": hi6,
            }
        ci_by_model[tag] = entry

    comparisons: dict[str, dict[str, Any]] = {}
    for cand in cand_tags:
        if cand not in loaded:
            continue
        c_ids = loaded[cand]["by_id"]
        comparisons[cand] = {}
        for base in base_tags:
            if base not in loaded or base == cand:
                continue
            b_ids = loaded[base]["by_id"]
            common_ship = sorted(
                t for t in (set(c_ids.keys()) & set(b_ids.keys()))
                if c_ids[t]["greedy"].get("ship_err") != "no_shipped_test"
                and b_ids[t]["greedy"].get("ship_err") != "no_shipped_test"
            )
            common_fuzz = sorted(
                t for t in (set(c_ids.keys()) & set(b_ids.keys()))
                if c_ids[t]["greedy"].get("fuzz_applicable")
                and b_ids[t]["greedy"].get("fuzz_applicable")
            )
            re_exe_cmp = mcnemar_exact(
                [bool(b_ids[t]["greedy"].get("ship_passed")) for t in common_ship],
                [bool(c_ids[t]["greedy"].get("ship_passed")) for t in common_ship],
            )
            fuzz_cmp = mcnemar_exact(
                [bool(b_ids[t]["greedy"].get("fuzz_all_match")) for t in common_fuzz],
                [bool(c_ids[t]["greedy"].get("fuzz_all_match")) for t in common_fuzz],
            )
            by_opt: dict[str, Any] = {}
            for opt in ("O0", "O1", "O2", "O3"):
                opt_tids = [t for t in common_ship if c_ids[t].get("opt") == opt]
                if opt_tids:
                    by_opt[opt] = mcnemar_exact(
                        [bool(b_ids[t]["greedy"].get("ship_passed")) for t in opt_tids],
                        [bool(c_ids[t]["greedy"].get("ship_passed")) for t in opt_tids],
                    )
            comparisons[cand][base] = {
                "re_exe": re_exe_cmp,
                "fuzz": fuzz_cmp,
                "re_exe_by_opt": by_opt,
            }

    return {
        "baselines": base_tags,
        "wave1_tags": [t for t in WAVE1_HE_TAGS if t in loaded],
        "v3_auto_tags": v3_he_tags,
        "bootstrap_ci95": ci_by_model,
        "comparisons": comparisons,
    }


def _paired_he_cmp(b_ids: dict[str, dict[str, Any]], c_ids: dict[str, dict[str, Any]]) -> dict[str, Any]:
    common_ship = sorted(
        t for t in (set(c_ids.keys()) & set(b_ids.keys()))
        if c_ids[t]["greedy"].get("ship_err") != "no_shipped_test"
        and b_ids[t]["greedy"].get("ship_err") != "no_shipped_test"
    )
    common_fuzz = sorted(
        t for t in (set(c_ids.keys()) & set(b_ids.keys()))
        if c_ids[t]["greedy"].get("fuzz_applicable")
        and b_ids[t]["greedy"].get("fuzz_applicable")
    )
    re_exe_cmp = mcnemar_exact(
        [bool(b_ids[t]["greedy"].get("ship_passed")) for t in common_ship],
        [bool(c_ids[t]["greedy"].get("ship_passed")) for t in common_ship],
    )
    re_com_cmp = mcnemar_exact(
        [bool(b_ids[t]["greedy"].get("ship_compiled")) for t in common_ship],
        [bool(c_ids[t]["greedy"].get("ship_compiled")) for t in common_ship],
    )
    fuzz_cmp = mcnemar_exact(
        [bool(b_ids[t]["greedy"].get("fuzz_all_match")) for t in common_fuzz],
        [bool(c_ids[t]["greedy"].get("fuzz_all_match")) for t in common_fuzz],
    )
    by_opt: dict[str, Any] = {}
    for opt in ("O0", "O1", "O2", "O3"):
        opt_tids = [t for t in common_ship if c_ids[t].get("opt") == opt]
        if opt_tids:
            by_opt[opt] = mcnemar_exact(
                [bool(b_ids[t]["greedy"].get("ship_passed")) for t in opt_tids],
                [bool(c_ids[t]["greedy"].get("ship_passed")) for t in opt_tids],
            )
    return {
        "re_exe": re_exe_cmp,
        "re_com": re_com_cmp,
        "fuzz": fuzz_cmp,
        "re_exe_by_opt": by_opt,
    }


def compute_asm_only_probe_stats(eval_dir: Path) -> dict[str, Any]:
    """Compute 95% bootstrap CIs and exact paired McNemar p-values for probe_asm_only_* runs."""
    discovered = _discover_auto_tags(eval_dir, prefixes=("probe_asm_only_",))
    tags = list(dict.fromkeys([t for t in ASM_ONLY_PROBE_CANONICAL if t in discovered] + discovered))

    loaded: dict[str, dict[str, Any]] = {}
    for tag in tags:
        sp, recs = _load_humaneval_records(eval_dir, tag)
        if sp and recs:
            loaded[tag] = {"split_file": sp, "by_id": {r["task_id"]: r for r in recs}}

    present_tags = [t for t in tags if t in loaded]
    ci_by_model: dict[str, Any] = {}
    for tag in present_tags:
        info = loaded[tag]
        by_id = info["by_id"]
        tids = sorted(by_id.keys())
        re_exe_vals = [100.0 if by_id[t]["greedy"].get("ship_passed") else 0.0 for t in tids]
        re_com_vals = [100.0 if by_id[t]["greedy"].get("ship_compiled") else 0.0 for t in tids]
        fuzz_ids = [t for t in tids if by_id[t]["greedy"].get("fuzz_applicable")]
        fuzz_vals = [100.0 if by_id[t]["greedy"].get("fuzz_all_match") else 0.0 for t in fuzz_ids]
        build_vals = [100.0 if by_id[t]["greedy"].get("fuzz_compiled") else 0.0 for t in fuzz_ids]
        r2i_vals = [float(by_id[t]["greedy"].get("r2i", 0.0)) for t in tids]

        em, elo, ehi = bootstrap_ci(re_exe_vals)
        cm, clo, chi = bootstrap_ci(re_com_vals)
        fm, flo, fhi = bootstrap_ci(fuzz_vals)
        bm, blo, bhi = bootstrap_ci(build_vals)
        rm, rlo, rhi = bootstrap_ci(r2i_vals)

        ci_by_model[tag] = {
            "split_file": info["split_file"],
            "n_total": len(tids),
            "re_exe": {"k": int(sum(1 for v in re_exe_vals if v > 50)), "n": len(re_exe_vals), "mean": em, "ci95_lo": elo, "ci95_hi": ehi},
            "re_com": {"k": int(sum(1 for v in re_com_vals if v > 50)), "n": len(re_com_vals), "mean": cm, "ci95_lo": clo, "ci95_hi": chi},
            "fuzz": {"k": int(sum(1 for v in fuzz_vals if v > 50)), "n": len(fuzz_vals), "mean": fm, "ci95_lo": flo, "ci95_hi": fhi},
            "build": {"k": int(sum(1 for v in build_vals if v > 50)), "n": len(build_vals), "mean": bm, "ci95_lo": blo, "ci95_hi": bhi},
            "r2i": {"mean": rm, "ci95_lo": rlo, "ci95_hi": rhi},
        }

    base_tag = "probe_asm_only_base_1turn"
    vs_base: dict[str, Any] = {}
    if base_tag in loaded:
        for cand in present_tags:
            if cand == base_tag:
                continue
            vs_base[cand] = _paired_he_cmp(loaded[base_tag]["by_id"], loaded[cand]["by_id"])

    bon4_vs_1turn: dict[str, Any] = {}
    for cand in present_tags:
        prefix = None
        for marker in ("_bon", "_cegar", "_hybrid"):
            if marker in cand:
                prefix = cand.split(marker, 1)[0]
                break
        if not prefix:
            continue
        base_1t = f"{prefix}_1turn"
        if base_1t in loaded and base_1t != cand:
            cmp = _paired_he_cmp(loaded[base_1t]["by_id"], loaded[cand]["by_id"])
            cmp["base_1turn_tag"] = base_1t
            bon4_vs_1turn[cand] = cmp

    pairwise: dict[str, dict[str, Any]] = {}
    for cand in present_tags:
        pairwise[cand] = {}
        for base in present_tags:
            if base == cand:
                continue
            pairwise[cand][base] = _paired_he_cmp(loaded[base]["by_id"], loaded[cand]["by_id"])

    n_tasks = len(loaded[present_tags[0]]["by_id"]) if present_tags else 0
    return {
        "tags": present_tags,
        "base_tag": base_tag,
        "n_tasks": n_tasks,
        "bootstrap_ci95": ci_by_model,
        "vs_base": vs_base,
        "bon4_vs_1turn": bon4_vs_1turn,
        "pairwise": pairwise,
    }


def _he_bootstrap_entry(split_file: str, by_id: dict[str, dict[str, Any]], common612_ids: list[str]) -> dict[str, Any]:
    tids = sorted(by_id.keys())
    re_exe_vals = [100.0 if by_id[t]["greedy"].get("ship_passed") else 0.0 for t in tids]
    re_com_vals = [100.0 if by_id[t]["greedy"].get("ship_compiled") else 0.0 for t in tids]
    fuzz_ids = [t for t in tids if by_id[t]["greedy"].get("fuzz_applicable")]
    fuzz_vals = [100.0 if by_id[t]["greedy"].get("fuzz_all_match") else 0.0 for t in fuzz_ids]
    r2i_vals = [float(by_id[t]["greedy"].get("r2i", 0.0)) for t in tids]

    em, elo, ehi = bootstrap_ci(re_exe_vals)
    cm, clo, chi = bootstrap_ci(re_com_vals)
    fm, flo, fhi = bootstrap_ci(fuzz_vals)
    rm, rlo, rhi = bootstrap_ci(r2i_vals)

    entry: dict[str, Any] = {
        "split_file": split_file,
        "n_total": len(tids),
        "re_exe": {"k": int(sum(1 for v in re_exe_vals if v > 50)), "n": len(re_exe_vals), "mean": em, "ci95_lo": elo, "ci95_hi": ehi},
        "re_com": {"k": int(sum(1 for v in re_com_vals if v > 50)), "n": len(re_com_vals), "mean": cm, "ci95_lo": clo, "ci95_hi": chi},
        "fuzz": {"k": int(sum(1 for v in fuzz_vals if v > 50)), "n": len(fuzz_vals), "mean": fm, "ci95_lo": flo, "ci95_hi": fhi},
        "r2i": {"mean": rm, "ci95_lo": rlo, "ci95_hi": rhi},
    }
    if common612_ids and all(t in by_id and by_id[t]["greedy"].get("fuzz_applicable") for t in common612_ids):
        f612 = [100.0 if by_id[t]["greedy"].get("fuzz_all_match") else 0.0 for t in common612_ids]
        m6, lo6, hi6 = bootstrap_ci(f612)
        entry["fuzz_common612"] = {
            "k": int(sum(1 for v in f612 if v > 50)),
            "n": len(f612),
            "mean": m6,
            "ci95_lo": lo6,
            "ci95_hi": hi6,
        }
    return entry


def compute_v4_comparisons(
    eval_dir: Path,
    splits: list[str],
    cache_fuzz: dict[str, dict[str, dict[str, dict[str, Any]]]],
    cache_ship: dict[str, dict[str, dict[str, dict[str, Any]]]],
    anchor_fuzz_by_split: dict[str, list[str]],
    ci_by_model_all: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact two-sided McNemar tests + 95% bootstrap CIs for v4 + frontier models
    across 8-Bench (full-1481 & common-1437), Track B (656), Track A (656), and OOD-454.
    """
    # ---- 1. 8-Bench (1,481 full & 1,437 common) ----
    b8_cands = [
        "rosetta_plus_8bench_e95",
        "rosetta_plus_8bench_e55",
        "rosetta_8bench_nosig_1shot",
        "v4_direct_s40_8bench_nosig_1shot",
        "v4_flagship_8bench_sig_1shot_think8k",
    ]
    b8_bases = [
        "sk2decompile_6.7b_full",
        "base_8bench_nosig_1shot_think8k",
        "raw_ghidra",
        "rosetta_8bench_nosig_1shot",
        "v4_direct_s40_8bench_nosig_1shot",
        "llm4decompile_6.7b_v2_full",
        "autodecompiler_6.7b_pscode_full",
        "v3_flagship_8bench_nosig_1turn",
        "v3_flagship_8bench_hybrid3",
    ]
    b8_cmps: dict[str, Any] = {}
    for cand in b8_cands:
        if not cache_fuzz.get(cand):
            continue
        c_f_all: dict[str, Any] = {}
        c_s_all: dict[str, Any] = {}
        for base in b8_bases:
            if base == cand or not cache_fuzz.get(base):
                continue
            cf: dict[str, Any] = {}
            cs: dict[str, Any] = {}
            pa_f, pb_f, pa_s, pb_s = [], [], [], []
            pa_c1437, pb_c1437 = [], []
            for sp in splits:
                if sp in cache_fuzz[cand] and sp in cache_fuzz[base]:
                    common = sorted(set(cache_fuzz[cand][sp].keys()) & set(cache_fuzz[base][sp].keys()))
                    if common:
                        a = [bool(cache_fuzz[base][sp][tid]["fuzz_all_match"]) for tid in common]
                        b = [bool(cache_fuzz[cand][sp][tid]["fuzz_all_match"]) for tid in common]
                        cf[sp] = mcnemar_exact(a, b)
                        pa_f.extend(a)
                        pb_f.extend(b)
                    anchor_tids = anchor_fuzz_by_split.get(sp, [])
                    common_a = [tid for tid in anchor_tids if tid in cache_fuzz[cand][sp] and tid in cache_fuzz[base][sp]]
                    if common_a:
                        pa_c1437.extend(bool(cache_fuzz[base][sp][tid]["fuzz_all_match"]) for tid in common_a)
                        pb_c1437.extend(bool(cache_fuzz[cand][sp][tid]["fuzz_all_match"]) for tid in common_a)
                if sp in cache_ship.get(cand, {}) and sp in cache_ship.get(base, {}):
                    common = sorted(set(cache_ship[cand][sp].keys()) & set(cache_ship[base][sp].keys()))
                    if common:
                        a = [bool(cache_ship[base][sp][tid]["ship_passed"]) for tid in common]
                        b = [bool(cache_ship[cand][sp][tid]["ship_passed"]) for tid in common]
                        cs[sp] = mcnemar_exact(a, b)
                        pa_s.extend(a)
                        pb_s.extend(b)
            if pa_f:
                cf["POOLED_ALL_SPLITS"] = mcnemar_exact(pa_f, pb_f)
            if pa_c1437:
                cf["POOLED_COMMON1437"] = mcnemar_exact(pa_c1437, pb_c1437)
            if pa_s:
                cs["POOLED_SHIPPED"] = mcnemar_exact(pa_s, pb_s)
            if cf:
                c_f_all[base] = cf
            if cs:
                c_s_all[base] = cs
        b8_cmps[cand] = {"fuzz": c_f_all, "re_exe": c_s_all}

    b8_tags_all = list(dict.fromkeys(b8_cands + b8_bases))
    b8_cis = {t: ci_by_model_all[t] for t in b8_tags_all if t in ci_by_model_all}

    # ---- 2 & 3. Track B (656) & Track A (656) ----
    tb_cands = [
        "rosetta_plus_track_b_e95",
        "rosetta_plus_track_b_e55",
        "rosetta_plus_track_b_e35",
        "v4_think_s60_track_b_nosig_1shot_think8k",
        "v4_direct_s40_track_b_nosig_1shot",
        "omp_opus55_track_b_nosig_1shot",
        "omp_astra_track_b_nosig_1shot",
    ]
    tb_bases = [
        "v4_probe_base_track_b_nosig_1shot_think8k",
        "raw_ghidra_track_b",
        "v4_think_s60_track_b_nosig_1shot_think8k",
        "v4_direct_s40_track_b_nosig_1shot",
        "sk2decompile_6.7b_full",
        "rosetta_plus_track_b_e55",
        "rosetta_plus_track_b_e35",
        "v3_flagship_track_b_nosig_1turn",
        "v3_flagship_track_b_nosig_bon4",
        "omp_opus55_track_b_nosig_1shot",
        "omp_astra_track_b_nosig_1shot",
    ]

    ta_cands = [
        "rosetta_plus_track_a_e95",
        "rosetta_plus_track_a_e55",
        "rosetta_plus_track_a_e35",
        "rosetta_8bench_nosig_1shot",
        "v4_direct_s40_8bench_nosig_1shot",
        "v4_direct_s40_track_a_nosig_1shot",
        "v4_flagship_8bench_sig_1shot_think8k",
        "omp_opus55_ood_nosig_1shot",
    ]
    ta_bases = [
        "base_8bench_nosig_1shot_think8k",
        "v4_probe_base_track_a_nosig_1shot_think8k",
        "sk2decompile_6.7b_full",
        "rosetta_8bench_nosig_1shot",
        "v4_direct_s40_8bench_nosig_1shot",
        "raw_ghidra",
        "llm4decompile_6.7b_v2_full",
        "autodecompiler_6.7b_pscode_full",
        "rosetta_plus_track_a_e55",
        "rosetta_plus_track_a_e35",
    ]

    all_he_tags = list(dict.fromkeys(tb_cands + tb_bases + ta_cands + ta_bases))
    he_loaded: dict[str, dict[str, Any]] = {}
    for t in all_he_tags:
        sp, recs = _load_humaneval_records(eval_dir, t)
        if sp and recs:
            he_loaded[t] = {"split_file": sp, "by_id": {r["task_id"]: r for r in recs}}

    common612_ids = sorted(
        tid for tid, r in he_loaded["sk2decompile_6.7b_full"]["by_id"].items()
        if r["greedy"].get("fuzz_applicable")
    ) if "sk2decompile_6.7b_full" in he_loaded else []

    def _build_he_group(cands: list[str], bases: list[str]) -> dict[str, Any]:
        tags_u = list(dict.fromkeys([t for t in cands + bases if t in he_loaded]))
        cis = {t: _he_bootstrap_entry(he_loaded[t]["split_file"], he_loaded[t]["by_id"], common612_ids) for t in tags_u}
        cmps: dict[str, Any] = {}
        for cand in cands:
            if cand not in he_loaded:
                continue
            cmps[cand] = {}
            for base in bases:
                if base == cand or base not in he_loaded:
                    continue
                cmps[cand][base] = _paired_he_cmp(he_loaded[base]["by_id"], he_loaded[cand]["by_id"])
        return {
            "candidates": [t for t in cands if t in he_loaded],
            "baselines": [t for t in bases if t in he_loaded],
            "bootstrap_ci95": cis,
            "comparisons": cmps,
        }

    track_b_out = _build_he_group(tb_cands, tb_bases)
    track_a_out = _build_he_group(ta_cands, ta_bases)

    # ---- 4. OOD-454 (realworld_cve + zerocontam + crash_parity + arm64_cross_isa) ----
    ood_cands = [
        "rosetta_plus_8bench_e95",
        "rosetta_plus_8bench_e55",
        "rosetta_8bench_nosig_1shot",
        "v4_direct_s40_8bench_nosig_1shot",
        "base_8bench_nosig_1shot_think8k",
        "v4_flagship_8bench_sig_1shot_think8k",
        "v3_flagship_8bench_hybrid3",
        "omp_opus55_ood_nosig_1shot",
        "omp_astra_ood_nosig_1shot",
    ]
    ood_bases = [
        "omp_opus55_ood_nosig_1shot",
        "omp_astra_ood_nosig_1shot",
        "base_8bench_nosig_1shot_think8k",
        "sk2decompile_6.7b_full",
        "raw_ghidra",
        "rosetta_8bench_nosig_1shot",
        "v4_direct_s40_8bench_nosig_1shot",
        "rosetta_plus_8bench_e55",
    ]
    ood_cmps: dict[str, Any] = {}
    for cand in ood_cands:
        if not all(sp in cache_fuzz.get(cand, {}) for sp in OOD_4_SPLITS):
            continue
        ood_cmps[cand] = {}
        for base in ood_bases:
            if base == cand or not all(sp in cache_fuzz.get(base, {}) for sp in OOD_4_SPLITS):
                continue
            per_sp: dict[str, Any] = {}
            pa_all, pb_all = [], []
            for sp in OOD_4_SPLITS:
                common = sorted(set(cache_fuzz[cand][sp].keys()) & set(cache_fuzz[base][sp].keys()))
                if common:
                    a = [bool(cache_fuzz[base][sp][tid]["fuzz_all_match"]) for tid in common]
                    b = [bool(cache_fuzz[cand][sp][tid]["fuzz_all_match"]) for tid in common]
                    per_sp[sp] = mcnemar_exact(a, b)
                    pa_all.extend(a)
                    pb_all.extend(b)
            if pa_all:
                per_sp["POOLED_OOD_454"] = mcnemar_exact(pa_all, pb_all)
            ood_cmps[cand][base] = per_sp

    ood_tags_all = list(dict.fromkeys(ood_cands + ood_bases))
    ood_cis: dict[str, Any] = {}
    for t in ood_tags_all:
        if t in ci_by_model_all:
            ood_cis[t] = {
                k: v for k, v in ci_by_model_all[t].items()
                if k == "OOD_454_FUZZ" or any(k == f"{sp}__fuzz" for sp in OOD_4_SPLITS)
            }

    return {
        "bench8": {
            "candidates": [t for t in b8_cands if cache_fuzz.get(t)],
            "baselines": [t for t in b8_bases if cache_fuzz.get(t)],
            "bootstrap_ci95": b8_cis,
            "comparisons": b8_cmps,
        },
        "track_b": track_b_out,
        "track_a": track_a_out,
        "ood_454": {
            "splits": OOD_4_SPLITS,
            "candidates": [t for t in ood_cands if all(sp in cache_fuzz.get(t, {}) for sp in OOD_4_SPLITS)],
            "baselines": [t for t in ood_bases if all(sp in cache_fuzz.get(t, {}) for sp in OOD_4_SPLITS)],
            "bootstrap_ci95": ood_cis,
            "comparisons": ood_cmps,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute McNemar exact p-values, k/N counts, 95% bootstrap CIs, HumanEval Track stats, and 3-seed stats")
    ap.add_argument("--eval_dir", type=str, default="/home/rc/decomp-rl/runs/evals")
    ap.add_argument("--ours", type=str, default="cegar_rl_v2_joint_hybrid3", help="Our flagship tag")
    ap.add_argument(
        "--baselines",
        type=str,
        default="raw_ghidra,llm4decompile_1.3b_v2_full,llm4decompile_6.7b_v2_full,autodecompiler_6.7b_pscode_full,sk2decompile_6.7b_full,inkling_zs_direct,rft_sft,inkling_rl_main,rl_v2_main_s200,rl_v2_main_s200_nosig,rl_v2_seed2_1turn,rl_v2_seed3_1turn,cegar_rl_v2_joint_1turn,cegar_rl_v2_joint_cegar2,cegar_rl_v2_joint_hybrid2,cegar_rl_v2_joint_hybrid3",
    )
    ap.add_argument(
        "--splits",
        type=str,
        default=",".join(ALL_8_SPLITS),
    )
    ap.add_argument("--out_json", type=str, default="/home/rc/decomp-rl/runs/evals/stat_tests.json")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    baselines = [b.strip() for b in args.baselines.split(",") if b.strip()]
    auto_tags = _discover_auto_tags(eval_dir)
    v4_present = [t for t in V4_8BENCH_AND_OOD_TAGS if (eval_dir / t).is_dir()]
    all_tags = list(dict.fromkeys([args.ours] + [b for b in baselines if b != args.ours] + auto_tags + v4_present))

    out: dict[str, Any] = {
        "ours": args.ours,
        "bootstrap_ci95_by_model": {},
        "comparisons_fuzz": {},
        "comparisons_re_exe": {},
    }

    # Load all records + compute bootstrap 95% CIs for every system across the 8 frozen benchmarks
    cache_fuzz: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    cache_ship: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for tag in all_tags:
        cache_fuzz[tag] = {}
        cache_ship[tag] = {}
        ci_tag: dict[str, Any] = {}
        pooled_fuzz_vals: list[float] = []
        pooled_ship_vals: list[float] = []
        n_total_rows = 0
        for sp in splits:
            p = eval_dir / tag / f"{sp}_records.jsonl"
            if not p.exists():
                continue
            recs = load_jsonl(p)
            n_total_rows += len(recs)
            fmap = {r["task_id"]: r["greedy"] for r in recs if r["greedy"].get("fuzz_applicable")}
            smap = {r["task_id"]: r["greedy"] for r in recs if r["greedy"].get("ship_err") != "no_shipped_test"}
            cache_fuzz[tag][sp] = fmap
            cache_ship[tag][sp] = smap
            if fmap:
                fvals = [100.0 if g["fuzz_all_match"] else 0.0 for g in fmap.values()]
                m, lo, hi = bootstrap_ci(fvals)
                ci_tag[f"{sp}__fuzz"] = {"k": int(sum(1 for g in fmap.values() if g["fuzz_all_match"])), "n": len(fvals), "mean": m, "ci95_lo": lo, "ci95_hi": hi}
                pooled_fuzz_vals.extend(fvals)
            if smap:
                svals = [100.0 if g["ship_passed"] else 0.0 for g in smap.values()]
                m, lo, hi = bootstrap_ci(svals)
                ci_tag[f"{sp}__re_exe"] = {"k": int(sum(1 for g in smap.values() if g["ship_passed"])), "n": len(svals), "mean": m, "ci95_lo": lo, "ci95_hi": hi}
                pooled_ship_vals.extend(svals)
        if pooled_fuzz_vals:
            m, lo, hi = bootstrap_ci(pooled_fuzz_vals)
            ci_tag["POOLED_FUZZ"] = {"k": int(sum(1 for v in pooled_fuzz_vals if v > 50)), "n": len(pooled_fuzz_vals), "n_total_rows": n_total_rows, "mean": m, "ci95_lo": lo, "ci95_hi": hi}
        if pooled_ship_vals:
            m, lo, hi = bootstrap_ci(pooled_ship_vals)
            ci_tag["POOLED_RE_EXE"] = {"k": int(sum(1 for v in pooled_ship_vals if v > 50)), "n": len(pooled_ship_vals), "mean": m, "ci95_lo": lo, "ci95_hi": hi}
        if all(sp in cache_fuzz[tag] for sp in OOD_4_SPLITS):
            ood_vals = [
                100.0 if g["fuzz_all_match"] else 0.0
                for sp in OOD_4_SPLITS
                for g in cache_fuzz[tag][sp].values()
            ]
            if ood_vals:
                m, lo, hi = bootstrap_ci(ood_vals)
                ci_tag["OOD_454_FUZZ"] = {
                    "k": int(sum(1 for v in ood_vals if v > 50)),
                    "n": len(ood_vals),
                    "mean": m,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                }
        if ci_tag:
            out["bootstrap_ci95_by_model"][tag] = ci_tag

    # Strictly apples-to-apples POOLED_FUZZ_COMMON1437 anchored to raw_ghidra's 1,437 fuzz-applicable task IDs
    anchor_fuzz_by_split: dict[str, list[str]] = {}
    if "raw_ghidra" in cache_fuzz and cache_fuzz["raw_ghidra"]:
        for sp in splits:
            if sp in cache_fuzz["raw_ghidra"]:
                anchor_fuzz_by_split[sp] = sorted(cache_fuzz["raw_ghidra"][sp].keys())
    else:
        for sp in splits:
            rp = eval_dir / "raw_ghidra" / f"{sp}_records.jsonl"
            if rp.exists():
                anchor_fuzz_by_split[sp] = sorted(
                    r["task_id"] for r in load_jsonl(rp) if r["greedy"].get("fuzz_applicable")
                )

    if anchor_fuzz_by_split:
        for tag, ci_tag in out["bootstrap_ci95_by_model"].items():
            if all(
                sp in cache_fuzz.get(tag, {}) and all(tid in cache_fuzz[tag][sp] for tid in tids)
                for sp, tids in anchor_fuzz_by_split.items()
            ):
                common_vals = [
                    100.0 if cache_fuzz[tag][sp][tid]["fuzz_all_match"] else 0.0
                    for sp in splits
                    if sp in anchor_fuzz_by_split
                    for tid in anchor_fuzz_by_split[sp]
                ]
                m, lo, hi = bootstrap_ci(common_vals)
                ci_tag["POOLED_FUZZ_COMMON1437"] = {
                    "k": int(sum(1 for v in common_vals if v > 50)),
                    "n": len(common_vals),
                    "mean": m,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                }

    ours_f = cache_fuzz.get(args.ours, {})
    ours_s = cache_ship.get(args.ours, {})
    for base in baselines:
        if base == args.ours or base not in cache_fuzz:
            continue
        comp_f: dict[str, Any] = {}
        comp_s: dict[str, Any] = {}
        pa_f, pb_f = [], []
        pa_s, pb_s = [], []
        for sp in splits:
            if sp in ours_f and sp in cache_fuzz[base]:
                common = sorted(set(ours_f[sp].keys()) & set(cache_fuzz[base][sp].keys()))
                if common:
                    a = [bool(cache_fuzz[base][sp][tid]["fuzz_all_match"]) for tid in common]
                    b = [bool(ours_f[sp][tid]["fuzz_all_match"]) for tid in common]
                    comp_f[sp] = mcnemar_exact(a, b)
                    pa_f.extend(a)
                    pb_f.extend(b)
            if sp in ours_s and sp in cache_ship[base]:
                common = sorted(set(ours_s[sp].keys()) & set(cache_ship[base][sp].keys()))
                if common:
                    a = [bool(cache_ship[base][sp][tid]["ship_passed"]) for tid in common]
                    b = [bool(ours_s[sp][tid]["ship_passed"]) for tid in common]
                    comp_s[sp] = mcnemar_exact(a, b)
                    pa_s.extend(a)
                    pb_s.extend(b)
        if pa_f:
            comp_f["POOLED_ALL_SPLITS"] = mcnemar_exact(pa_f, pb_f)
        if pa_s:
            comp_s["POOLED_SHIPPED"] = mcnemar_exact(pa_s, pb_s)
        out["comparisons_fuzz"][base] = comp_f
        out["comparisons_re_exe"][base] = comp_s

    # Auto-discovered v3_* full-suite comparisons (when future Wave-3 8-benchmark runs land)
    v3_full_comparisons: dict[str, Any] = {}
    ref_bases = list(dict.fromkeys([
        "raw_ghidra",
        "llm4decompile_6.7b_v2_full",
        "autodecompiler_6.7b_pscode_full",
        "sk2decompile_6.7b_full",
        "rl_v2_main_s200_nosig",
        "cegar_rl_v2_joint_hybrid3",
        args.ours,
    ]))
    for v3_tag in auto_tags:
        if not cache_fuzz.get(v3_tag):
            continue
        v3_cmp_f: dict[str, Any] = {}
        v3_cmp_s: dict[str, Any] = {}
        for base in ref_bases:
            if base == v3_tag or base not in cache_fuzz:
                continue
            cf, cs = {}, {}
            pa_f, pb_f, pa_s, pb_s = [], [], [], []
            for sp in splits:
                if sp in cache_fuzz[v3_tag] and sp in cache_fuzz[base]:
                    common = sorted(set(cache_fuzz[v3_tag][sp].keys()) & set(cache_fuzz[base][sp].keys()))
                    if common:
                        a = [bool(cache_fuzz[base][sp][tid]["fuzz_all_match"]) for tid in common]
                        b = [bool(cache_fuzz[v3_tag][sp][tid]["fuzz_all_match"]) for tid in common]
                        cf[sp] = mcnemar_exact(a, b)
                        pa_f.extend(a)
                        pb_f.extend(b)
                if sp in cache_ship[v3_tag] and sp in cache_ship[base]:
                    common = sorted(set(cache_ship[v3_tag][sp].keys()) & set(cache_ship[base][sp].keys()))
                    if common:
                        a = [bool(cache_ship[base][sp][tid]["ship_passed"]) for tid in common]
                        b = [bool(cache_ship[v3_tag][sp][tid]["ship_passed"]) for tid in common]
                        cs[sp] = mcnemar_exact(a, b)
                        pa_s.extend(a)
                        pb_s.extend(b)
            if pa_f:
                cf["POOLED_ALL_SPLITS"] = mcnemar_exact(pa_f, pb_f)
            if pa_s:
                cs["POOLED_SHIPPED"] = mcnemar_exact(pa_s, pb_s)
            if cf:
                v3_cmp_f[base] = cf
            if cs:
                v3_cmp_s[base] = cs
        if v3_cmp_f or v3_cmp_s:
            v3_full_comparisons[v3_tag] = {"fuzz": v3_cmp_f, "re_exe": v3_cmp_s}

    out["three_seed_v2"] = compute_three_seed_v2(eval_dir, splits, cache_fuzz, cache_ship)
    out["humaneval_tracks_stats"] = compute_humaneval_tracks_stats(eval_dir, auto_tags)
    out["v3_full_comparisons"] = v3_full_comparisons
    out["asm_only_probe_stats"] = compute_asm_only_probe_stats(eval_dir)
    out["v4_comparisons"] = compute_v4_comparisons(
        eval_dir,
        splits,
        cache_fuzz,
        cache_ship,
        anchor_fuzz_by_split,
        out["bootstrap_ci95_by_model"],
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved statistical tests -> {out_path}")

    print("\n=== POOLED 8-BENCHMARK FUZZ COMPARISONS ===")
    for base, cf in out["comparisons_fuzz"].items():
        pf = cf.get("POOLED_ALL_SPLITS")
        if pf:
            print(f"  {args.ours} vs {base:32s}: {pf['b_rate_pct']:5.2f}% vs {pf['a_rate_pct']:5.2f}% (delta={pf['delta_pct']:+6.2f}%, n={pf['n_paired']}, p={pf['p_value']:.2e} {pf['sig']})")

    print("\n=== 3-SEED v2 MEAN +/- STD (seed=42, 2026, 777) ===")
    for sp, row in out["three_seed_v2"]["per_split"].items():
        re_str = f" | Re-exe={row['re_exe_mean']:5.2f} +/- {row['re_exe_std']:4.2f}%" if "re_exe_mean" in row else ""
        com_str = f" (common-{row['common_fuzz_n']}: {row['fuzz_common_mean']:5.2f} +/- {row['fuzz_common_std']:4.2f}%)" if row.get("denominators_differ") else ""
        print(f"  {sp:20s}: Fuzz={row['fuzz_mean']:5.2f} +/- {row['fuzz_std']:4.2f}%{com_str}{re_str} | R2I={row['r2i_mean']:5.2f} +/- {row['r2i_std']:4.2f}")

    print("\n=== WAVE-1 / v3 HUMANEVAL (656) vs SK2Decompile-6.7B ===")
    he_cmp = out["humaneval_tracks_stats"]["comparisons"]
    for cand, vs in he_cmp.items():
        sk = vs.get("sk2decompile_6.7b_full")
        if sk:
            re_m = sk["re_exe"]
            fz_m = sk["fuzz"]
            print(
                f"  {cand:36s} | Re-exe: {re_m['b_rate_pct']:5.2f}% vs {re_m['a_rate_pct']:5.2f}% "
                f"(delta={re_m['delta_pct']:+6.2f}%, n={re_m['n_paired']}, p={re_m['p_value']:.2e} {re_m['sig']}) "
                f"| Fuzz: {fz_m['b_rate_pct']:5.2f}% vs {fz_m['a_rate_pct']:5.2f}% "
                f"(delta={fz_m['delta_pct']:+6.2f}%, n={fz_m['n_paired']}, p={fz_m['p_value']:.2e} {fz_m['sig']})"
            )

    asm_stats = out["asm_only_probe_stats"]
    if asm_stats["tags"]:
        print(f"\n=== ASM-ONLY PROBE STATS (N={asm_stats['n_tasks']}) ===")
        for tag in asm_stats["tags"]:
            ci = asm_stats["bootstrap_ci95"][tag]
            re_ci = ci["re_exe"]
            fz_ci = ci["fuzz"]
            print(
                f"  {tag:30s} | Re-exe={re_ci['k']:3d}/{re_ci['n']} ({re_ci['mean']:5.2f}%, [{re_ci['ci95_lo']:5.2f}, {re_ci['ci95_hi']:5.2f}]) "
                f"| Fuzz={fz_ci['k']:3d}/{fz_ci['n']} ({fz_ci['mean']:5.2f}%, [{fz_ci['ci95_lo']:5.2f}, {fz_ci['ci95_hi']:5.2f}])"
            )
        for cand, cmp in asm_stats["vs_base"].items():
            re_m, fz_m = cmp["re_exe"], cmp["fuzz"]
            print(
                f"  {cand:30s} vs base  | Re-exe delta={re_m['delta_pct']:+6.2f}% (p={re_m['p_value']:.2e} {re_m['sig']}) "
                f"| Fuzz delta={fz_m['delta_pct']:+6.2f}% (p={fz_m['p_value']:.2e} {fz_m['sig']})"
            )
        for cand, cmp in asm_stats["bon4_vs_1turn"].items():
            re_m, fz_m = cmp["re_exe"], cmp["fuzz"]
            print(
                f"  {cand:30s} vs 1turn | Re-exe delta={re_m['delta_pct']:+6.2f}% (p={re_m['p_value']:.2e} {re_m['sig']}) "
                f"| Fuzz delta={fz_m['delta_pct']:+6.2f}% (p={fz_m['p_value']:.2e} {fz_m['sig']})"
            )

    v4c = out["v4_comparisons"]
    print("\n=== v4 8-BENCH POOLED COMPARISONS (vs SK2Decompile-6.7B & Base Thinking) ===")
    for cand, vs in v4c["bench8"]["comparisons"].items():
        for base in ("sk2decompile_6.7b_full", "base_8bench_nosig_1shot_think8k", "rosetta_8bench_nosig_1shot"):
            pf = vs.get("fuzz", {}).get(base, {}).get("POOLED_ALL_SPLITS")
            if pf:
                print(
                    f"  {cand:36s} vs {base:32s}: {pf['b_rate_pct']:5.2f}% vs {pf['a_rate_pct']:5.2f}% "
                    f"(delta={pf['delta_pct']:+6.2f}%, n={pf['n_paired']}, p={pf['p_value']:.2e} {pf['sig']})"
                )

    print("\n=== v4 OOD-454 HEAD-TO-HEAD vs FRONTIER (Opus 5.5 & GPT-6 Astra) ===")
    for cand in ("rosetta_plus_8bench_e95", "rosetta_plus_8bench_e55", "rosetta_8bench_nosig_1shot", "v4_direct_s40_8bench_nosig_1shot"):
        for base in ("omp_opus55_ood_nosig_1shot", "omp_astra_ood_nosig_1shot"):
            pf = v4c["ood_454"]["comparisons"].get(cand, {}).get(base, {}).get("POOLED_OOD_454")
            if pf:
                print(
                    f"  {cand:36s} vs {base:28s}: {pf['b_rate_pct']:5.2f}% vs {pf['a_rate_pct']:5.2f}% "
                    f"(delta={pf['delta_pct']:+6.2f}%, n={pf['n_paired']}, p={pf['p_value']:.2e} {pf['sig']})"
                )

    print("\n=== v4 TRACK B (656) vs BASE THINKING & SK2Decompile ===")
    for cand in ("rosetta_plus_track_b_e95", "rosetta_plus_track_b_e55", "rosetta_plus_track_b_e35", "v4_think_s60_track_b_nosig_1shot_think8k", "v4_direct_s40_track_b_nosig_1shot"):
        for base in ("v4_probe_base_track_b_nosig_1shot_think8k", "sk2decompile_6.7b_full"):
            re_m = v4c["track_b"]["comparisons"].get(cand, {}).get(base, {}).get("re_exe")
            if re_m:
                print(
                    f"  {cand:40s} vs {base:40s}: {re_m['b_rate_pct']:5.2f}% vs {re_m['a_rate_pct']:5.2f}% "
                    f"(delta={re_m['delta_pct']:+6.2f}%, p={re_m['p_value']:.2e} {re_m['sig']})"
                )


if __name__ == "__main__":
    main()

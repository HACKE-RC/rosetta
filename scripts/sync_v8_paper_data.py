"""Sync verified Rosetta (v8), Base+, Judge, Security Audit, and Repair-3 metrics into
paper_data.json, runs/evals/paper_verification_supplement.json, and runs/evals/frontier_memorization_audit.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from decomp_verify.ast_audit import count_inventions

REPO = Path(__file__).resolve().parents[1]
EVALS = REPO / "runs/evals"
DS_DIR = REPO / "datasets_built"

SPLITS_8 = [
    "humaneval_fullabi",
    "mbpp",
    "github2025",
    "exebench_test",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
    "realworld_cve",
]
OOD_4 = ["realworld_cve", "zerocontam", "crash_parity", "arm64_cross_isa"]
SPLIT_DS_FILE = {
    "humaneval_fullabi": "eval_humaneval_fullabi.jsonl",
    "humaneval_track_b": "eval_humaneval_track_b.jsonl",
    "mbpp": "eval_mbpp.jsonl",
    "github2025": "eval_github2025.jsonl",
    "exebench_test": "eval_exebench_test.jsonl",
    "zerocontam": "eval_zerocontam.jsonl",
    "crash_parity": "eval_crash_parity.jsonl",
    "arm64_cross_isa": "eval_arm64_cross_isa.jsonl",
    "realworld_cve": "eval_realworld_cve.jsonl",
}


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def boot_ci(vals: list[int], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(vals)
    k = sum(vals)
    if n == 0:
        return {"k": 0, "n": 0, "mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    means = [100.0 * sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return {
        "k": k,
        "n": n,
        "mean": round(100.0 * k / n, 2),
        "ci95_lo": round(means[int(0.025 * n_boot)], 2),
        "ci95_hi": round(means[int(0.975 * n_boot)], 2),
    }


def _func_cluster_key(row: dict[str, Any], split: str) -> str:
    """Group compiled variants (-O0..-O3, cross-ISA) by unique underlying C function / problem."""
    if split in ("humaneval_fullabi", "humaneval_track_b", "humaneval"):
        tid = str(row.get("task_id", ""))
        m = re.match(r"^(he_\d+)", tid)
        if m:
            # Group 4 opt levels of same HumanEval problem (he_656..he_659 -> problem index // 4)
            num = int(m.group(1).split("_")[1])
            return f"he_prob_{num // 4}"
    ref = re.sub(r"\s+", " ", (row.get("ref_code") or "").strip())
    if ref:
        return "ref:" + hashlib.sha1(ref.encode("utf-8")).hexdigest()[:16]
    return f"{split}:{re.sub(r'_O[0-3s]$', '', str(row.get('task_id', '')))}"


def cluster_boot_ci(
    cluster_vals: dict[str, list[int]], n_boot: int = 2000, seed: int = 42
) -> dict[str, Any]:
    """Problem/function-clustered bootstrap 95% CI resampling unique clusters with replacement."""
    keys = sorted(cluster_vals.keys())
    c = len(keys)
    all_v = [v for vs in cluster_vals.values() for v in vs]
    n = len(all_v)
    k = sum(all_v)
    if c == 0 or n == 0:
        return {"k": 0, "n": 0, "n_clusters": 0, "mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = random.Random(seed)
    c_sums = [sum(cluster_vals[ky]) for ky in keys]
    c_lens = [len(cluster_vals[ky]) for ky in keys]
    means: list[float] = []
    for _ in range(n_boot):
        sk = sn = 0
        for _ in range(c):
            idx = rng.randrange(c)
            sk += c_sums[idx]
            sn += c_lens[idx]
        means.append(100.0 * sk / max(sn, 1))
    means.sort()
    return {
        "k": k,
        "n": n,
        "n_clusters": c,
        "mean": round(100.0 * k / n, 2),
        "ci95_lo": round(means[int(0.025 * n_boot)], 2),
        "ci95_hi": round(means[int(0.975 * n_boot)], 2),
    }


def cluster_perm_p(
    a_by_cluster: dict[str, list[int]], b_by_cluster: dict[str, list[int]], n_perm: int = 10000, seed: int = 42
) -> float:
    """Two-sided cluster-level paired sign-flip permutation p-value."""
    keys = sorted(set(a_by_cluster) & set(b_by_cluster))
    diffs = [sum(a_by_cluster[k]) - sum(b_by_cluster[k]) for k in keys]
    nz = [d for d in diffs if d != 0]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.getrandbits(1) else -d for d in nz)
        if abs(s) >= obs:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def exact_mcnemar(a_map: dict[str, bool], b_map: dict[str, bool]) -> dict[str, Any]:
    ids = sorted(set(a_map) & set(b_map))
    n = len(ids)
    ak = sum(1 for i in ids if a_map[i])
    bk = sum(1 for i in ids if b_map[i])
    w = sum(1 for i in ids if a_map[i] and not b_map[i])
    l = sum(1 for i in ids if not a_map[i] and b_map[i])
    tot = w + l
    if tot == 0:
        p = 1.0
    else:
        m = min(w, l)
        p = min(1.0, 2.0 * sum(math.comb(tot, i) for i in range(m + 1)) / (2 ** tot))
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    return {
        "n": n,
        "a_k": ak,
        "b_k": bk,
        "a_pct": round(100.0 * ak / max(n, 1), 2),
        "b_pct": round(100.0 * bk / max(n, 1), 2),
        "delta_pct": round(100.0 * (ak - bk) / max(n, 1), 2),
        "wins": w,
        "losses": l,
        "p_value": p,
        "sig": sig,
    }


def compute_anchor_ids() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for sp in SPLITS_8:
        recs = load_jsonl(EVALS / "sk2decompile_6.7b_full" / f"{sp}_records.jsonl")
        out[sp] = {r["task_id"] for r in recs if r["greedy"].get("fuzz_applicable")}
    return out


def summarize_model_splits(tag: str, anchor: dict[str, set[str]], splits: list[str]) -> dict[str, Any]:
    edir = EVALS / tag
    sjson = json.loads((edir / "summary.json").read_text(encoding="utf-8")) if (edir / "summary.json").exists() else {}
    out: dict[str, Any] = {}
    tot_rows = tot_fk = tot_fn = tot_ck = tot_cn = tot_pk = tot_sk = tot_sn = 0
    tot_r2i = 0.0
    tot_tok = 0.0
    tot_inv_c = 0
    tot_bf = 0
    ood_fk = ood_fn = ood_build = 0
    ood_r2i = 0.0
    ood_tok = 0.0
    ood_inv_c = 0
    present_splits = 0

    for sp in splits:
        rp = edir / f"{sp}_records.jsonl"
        if not rp.exists():
            continue
        present_splits += 1
        recs = load_jsonl(rp)
        gs = [r["greedy"] for r in recs]
        n_tot = len(recs)
        frows = [g for g in gs if g.get("fuzz_applicable")]
        fcomp = [g for g in frows if g.get("fuzz_compiled")]
        srows = [g for g in gs if g.get("ship_err") != "no_shipped_test" and g.get("ship_passed") is not None]
        cprows = [g for g in frows if g.get("n_crash_cases", 0) > 0]
        spass_aud = [g for g in gs if g.get("ship_passed") and g.get("fuzz_applicable")]

        fk = sum(1 for g in frows if g.get("fuzz_all_match"))
        fn = len(frows)
        fmap = {r["task_id"]: r["greedy"] for r in recs if r["greedy"].get("fuzz_applicable")}
        cids = [tid for tid in anchor.get(sp, set()) if tid in fmap]
        ck = sum(1 for tid in cids if fmap[tid].get("fuzz_all_match"))
        cn = len(cids)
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
        avg_tok = sp_meta.get("avg_gen_tokens")
        bf_cnt = sp_meta.get("budget_forced_count")

        by_opt: dict[str, Any] = {}
        if sp == "humaneval_fullabi":
            for o in ("O0", "O1", "O2", "O3"):
                sub = [r["greedy"] for r in recs if r.get("opt") == o]
                if sub:
                    by_opt[o] = {
                        "n": len(sub),
                        "re_exe_pct": round(100.0 * sum(1 for g in sub if g.get("ship_passed")) / len(sub), 2),
                        "ship_re_exe": round(100.0 * sum(1 for g in sub if g.get("ship_passed")) / len(sub), 2),
                        "fuzz_pct": round(100.0 * sum(1 for g in sub if g.get("fuzz_all_match")) / len(sub), 2),
                    }

        out[sp] = {
            "n_total": n_tot,
            "fuzz_k": fk,
            "fuzz_n": fn,
            "fuzz_pct": round(100.0 * fk / max(fn, 1), 1),
            "fuzz_pct2": round(100.0 * fk / max(fn, 1), 2),
            "fuzz_common_k": ck,
            "fuzz_common_n": cn,
            "fuzz_common_pct": round(100.0 * ck / cn, 1) if cn else None,
            "fuzz_common_pct2": round(100.0 * ck / cn, 2) if cn else None,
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
            "asan_pct": round(100.0 * asan_k / max(fb, 1), 1),
            "r2i": round(r2i_m, 1),
            "inv_mean": round(inv_m, 3),
            "inv_fields": inv_f,
            "inv_types": inv_t,
            "inv_callees": inv_c,
            "tok_per_row": round(float(avg_tok), 1) if avg_tok is not None else None,
            "budget_forced_count": bf_cnt,
            **({"by_opt": by_opt} if by_opt else {}),
        }

        tot_rows += n_tot
        tot_fk += fk
        tot_fn += fn
        tot_ck += ck
        tot_cn += cn
        tot_pk += sk if sp in ("humaneval_fullabi", "mbpp") else fk
        tot_sk += sk
        tot_sn += sn
        tot_r2i += sum(g.get("r2i", 0.0) for g in gs)
        if avg_tok is not None:
            tot_tok += float(avg_tok) * n_tot
        tot_inv_c += inv_c
        if bf_cnt:
            tot_bf += int(bf_cnt)

        if sp in OOD_4:
            ood_fk += fk
            ood_fn += fn
            ood_build += fb
            ood_r2i += sum(g.get("r2i", 0.0) for g in gs)
            if avg_tok is not None:
                ood_tok += float(avg_tok) * n_tot
            ood_inv_c += inv_c

    if present_splits > 0:
        out["POOLED"] = {
            "n_splits": present_splits,
            "n_rows": tot_rows,
            "fuzz_k": tot_fk,
            "fuzz_n": tot_fn,
            "fuzz_pct": round(100.0 * tot_fk / max(tot_fn, 1), 1),
            "fuzz_pct2": round(100.0 * tot_fk / max(tot_fn, 1), 2),
            "fuzz_common_k": tot_ck,
            "fuzz_common_n": tot_cn,
            "fuzz_common_pct": round(100.0 * tot_ck / max(tot_cn, 1), 1),
            "fuzz_common_pct2": round(100.0 * tot_ck / max(tot_cn, 1), 2),
            "primary_k": tot_pk,
            "primary_n": tot_rows,
            "primary_pct": round(100.0 * tot_pk / max(tot_rows, 1), 1),
            "primary_pct2": round(100.0 * tot_pk / max(tot_rows, 1), 2),
            "ship_k": tot_sk,
            "ship_n": tot_sn,
            "re_exe_pct": round(100.0 * tot_sk / tot_sn, 1) if tot_sn else None,
            "re_exe_pct2": round(100.0 * tot_sk / tot_sn, 2) if tot_sn else None,
            "r2i": round(tot_r2i / max(tot_rows, 1), 1),
            "inv_callees": tot_inv_c,
            "tok_per_row": round(tot_tok / max(tot_rows, 1), 1) if tot_tok else None,
            "budget_forced_count": tot_bf,
        }
    if ood_fn == 454:
        out["OOD_454"] = {
            "fuzz_k": ood_fk,
            "fuzz_n": ood_fn,
            "fuzz_pct": round(100.0 * ood_fk / ood_fn, 2),
            "build_k": ood_build,
            "build_pct": round(100.0 * ood_build / ood_fn, 1),
            "r2i": round(ood_r2i / ood_fn, 1),
            "inv_callees": ood_inv_c,
            "avg_tokens": round(ood_tok / ood_fn, 1) if ood_tok else None,
        }
    out["meta"] = {"tag": tag, "args": sjson.get("args", {})}
    return out


def summarize_track(tag: str, split: str, codename: str, effort: float, bf: bool) -> dict[str, Any]:
    edir = EVALS / tag
    recs = load_jsonl(edir / f"{split}_records.jsonl")
    sjson = json.loads((edir / "summary.json").read_text(encoding="utf-8"))
    sp_meta = sjson["splits"][split]
    gs = [r["greedy"] for r in recs]
    n = len(recs)
    sk = sum(1 for g in gs if g.get("ship_passed"))
    sc = sum(1 for g in gs if g.get("ship_compiled"))
    fk = sum(1 for g in gs if g.get("fuzz_all_match"))
    fb = sum(1 for g in gs if g.get("fuzz_compiled"))
    r2i = sum(g.get("r2i", 0.0) for g in gs) / max(n, 1)
    by_opt = {}
    for o in ("O0", "O1", "O2", "O3"):
        sub = [r["greedy"] for r in recs if r.get("opt") == o]
        by_opt[o] = {
            "n": len(sub),
            "re_exe_pct": round(100.0 * sum(1 for g in sub if g.get("ship_passed")) / len(sub), 2),
            "fuzz_pct": round(100.0 * sum(1 for g in sub if g.get("fuzz_all_match")) / len(sub), 2),
        }
    return {
        "tag": tag,
        "codename": codename,
        "effort": effort,
        "budget_forcing": bf,
        "n_total": n,
        "ship_k": sk,
        "ship_c": sc,
        "ship_n": n,
        "re_exe_pct": round(100.0 * sk / n, 2),
        "re_com_pct": round(100.0 * sc / n, 2),
        "fuzz_k": fk,
        "fuzz_n": n,
        "fuzz_pct": round(100.0 * fk / n, 2),
        "build_k": fb,
        "build_pct": round(100.0 * fb / n, 1),
        "r2i": round(r2i, 1),
        "inv_callees": sum(g.get("inv_callees", 0) for g in gs),
        "forbidden_k": sum(1 for g in gs if g.get("forbidden")),
        "avg_tokens": round(float(sp_meta["avg_gen_tokens"]), 1),
        "budget_forced_count": sp_meta.get("budget_forced_count"),
        "by_opt": by_opt,
        "ci95_re_exe": boot_ci([1 if g.get("ship_passed") else 0 for g in gs]),
        "ci95_fuzz": boot_ci([1 if g.get("fuzz_all_match") else 0 for g in gs]),
    }


def build_ood_fh_entry(tag: str, label: str, mrec: dict[str, Any]) -> dict[str, Any]:
    vals: list[int] = []
    splits_out: dict[str, Any] = {}
    for sp in OOD_4:
        recs = load_jsonl(EVALS / tag / f"{sp}_records.jsonl")
        vals.extend(1 if r["greedy"].get("fuzz_all_match") else 0 for r in recs)
        s = mrec[sp]
        splits_out[sp] = {
            "fuzz_k": s["fuzz_k"],
            "fuzz_n": s["fuzz_n"],
            "fuzz_pct": s["fuzz_pct2"],
            "build_k": s["build_k"],
            "build_pct": s["build_pct"],
            "cp_k": s["cp_k"],
            "ca_k": s["ca_k"],
            "cp_n": s["cp_n"],
            "cp_pct": s["cp_pct"],
            "ca_pct": s["ca_pct"],
            "r2i": s["r2i"],
            "inv_callees": s["inv_callees"],
            "avg_tokens": s["tok_per_row"],
        }
    ood = mrec["OOD_454"]
    return {
        "tag": tag,
        "label": label,
        "fuzz_k": ood["fuzz_k"],
        "fuzz_n": ood["fuzz_n"],
        "fuzz_pct": ood["fuzz_pct"],
        "build_k": ood["build_k"],
        "build_pct": ood["build_pct"],
        "r2i": ood["r2i"],
        "inv_callees": ood["inv_callees"],
        "avg_tokens": ood["avg_tokens"],
        "ci95": boot_ci(vals),
        "splits": splits_out,
    }


def compute_fixed_inventions(tag: str, splits: list[str]) -> dict[str, Any]:
    ds_cache: dict[str, dict[str, dict[str, Any]]] = {}
    for sp in splits:
        ds_cache[sp] = {r["task_id"]: r for r in load_jsonl(DS_DIR / SPLIT_DS_FILE[sp])}
    by_split: dict[str, Any] = {}
    all_f = all_t = all_c = all_n = 0
    ood_f = ood_t = ood_c = ood_n = 0
    for sp in splits:
        rp = EVALS / tag / f"{sp}_records.jsonl"
        if not rp.exists():
            continue
        recs = load_jsonl(rp)
        sf = st = sc = 0
        for r in recs:
            row = ds_cache[sp][r["task_id"]]
            code = r["greedy"].get("code", "")
            if code.strip():
                rep = count_inventions(code, row.get("ghidra_pseudo", ""), allowed_deps=row.get("extra_deps", ""))
                sf += len(rep.introduced_fields)
                st += len(rep.introduced_types)
                sc += len(rep.introduced_callees)
        by_split[sp] = {"fields": sf, "types": st, "callees": sc, "total": sf + st + sc, "n": len(recs)}
        all_f += sf; all_t += st; all_c += sc; all_n += len(recs)
        if sp in OOD_4:
            ood_f += sf; ood_t += st; ood_c += sc; ood_n += len(recs)
    return {
        "all": {"fields": all_f, "types": all_t, "callees": all_c, "n": all_n, "total": all_f + all_t + all_c},
        "ood": {"fields": ood_f, "types": ood_t, "callees": ood_c, "n": ood_n, "total": ood_f + ood_t + ood_c},
        "by_split": by_split,
    }


def load_bool_map(tag: str, splits: list[str], key: str, only_anchor: dict[str, set[str]] | None = None) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for sp in splits:
        for r in load_jsonl(EVALS / tag / f"{sp}_records.jsonl"):
            if only_anchor is not None and r["task_id"] not in only_anchor[sp]:
                continue
            out[f"{sp}::{r['task_id']}"] = bool(r["greedy"].get(key))
    return out


def main() -> None:
    anchor = compute_anchor_ids()
    pd = json.loads((REPO / "paper_data.json").read_text(encoding="utf-8"))
    supp = json.loads((EVALS / "paper_verification_supplement.json").read_text(encoding="utf-8"))
    mem = json.loads((EVALS / "frontier_memorization_audit.json").read_text(encoding="utf-8"))
    sec = json.loads((EVALS / "security_audit_study.json").read_text(encoding="utf-8"))

    # 1. Models entries (including re-scored 1,481/1,481 baselines, BF Base, and strictly blind Rosetta-Repair!)
    for tag, sp_list in [
        ("raw_ghidra", SPLITS_8),
        ("sk2decompile_6.7b_full", SPLITS_8),
        ("llm4decompile_6.7b_v2_full", SPLITS_8),
        ("autodecompiler_6.7b_pscode_full", SPLITS_8),
        ("base_plus_8bench_e35", SPLITS_8),
        ("base_plus_8bench_e95", SPLITS_8),
        ("base_plus_ood_e95", OOD_4),
        ("rosetta_v8_s45_8bench_e55", SPLITS_8),
        ("rosetta_v8_s45_8bench_e95", SPLITS_8),
        ("rosetta_v8_s45_8bench_repair3", SPLITS_8),
        ("rosetta_v8_s45_8bench_repair3_blind", SPLITS_8),
    ]:
        if (EVALS / tag).exists() and all((EVALS / tag / f"{s}_records.jsonl").exists() for s in sp_list):
            pd["models"][tag] = summarize_model_splits(tag, anchor, sp_list)
            supp["inventions_fixed"][tag] = compute_fixed_inventions(tag, sp_list)
            print(f"[models] synced {tag}: POOLED={pd['models'][tag].get('POOLED', {}).get('fuzz_pct2')} OOD={pd['models'][tag].get('OOD_454', {}).get('fuzz_pct')}")

    # 2. Track B / Track A / OOD entries in frontier_head_to_head & v4_effort_scaling
    tb_entries = [
        ("rosetta_v8_s45_track_b_e35", "Rosetta (e=0.35)", 0.35, True),
        ("rosetta_v8_s45_track_b_e55", "Rosetta (e=0.55)", 0.55, True),
        ("rosetta_v8_s45_track_b_e95", "Rosetta (e=0.95)", 0.95, True),
        ("base_plus_track_b_e35", "Base (e=0.35, no RL)", 0.35, True),
        ("base_plus_track_b_e95", "Base (e=0.95, no RL)", 0.95, True),
    ]
    es_tb_by_tag = {r["tag"]: r for r in pd["v4_effort_scaling"]["track_b"]}
    for tag, cname, eff, bf in tb_entries:
        if (EVALS / tag / "humaneval_track_b_records.jsonl").exists():
            rec = summarize_track(tag, "humaneval_track_b", cname, eff, bf)
            pd["frontier_head_to_head"]["track_b"][tag] = rec
            if tag.startswith("rosetta_v8"):
                es_tb_by_tag[tag] = rec
            else:
                pd["v4_effort_scaling"]["controls"][tag] = rec
    pd["v4_effort_scaling"]["track_b"] = list(es_tb_by_tag.values())

    es_ta_by_tag = {r["tag"]: r for r in pd["v4_effort_scaling"]["track_a"]}
    es_b8_by_tag = {r["tag"]: r for r in pd["v4_effort_scaling"]["bench8"]}
    es_ood_by_tag = {r["tag"]: r for r in pd["v4_effort_scaling"]["ood_454"]}

    for tag, cname, eff in [
        ("rosetta_v8_s45_8bench_e55", "Rosetta (e=0.55)", 0.55),
        ("rosetta_v8_s45_8bench_e95", "Rosetta (e=0.95)", 0.95),
    ]:
        if tag in pd["models"]:
            m = pd["models"][tag]
            ta_rec = summarize_track(tag, "humaneval_fullabi", cname, eff, True)
            pd["frontier_head_to_head"]["track_a"][tag] = ta_rec
            es_ta_by_tag[tag] = ta_rec
            es_b8_by_tag[tag] = {
                "tag": tag,
                "codename": cname,
                "effort": eff,
                "budget_forcing": True,
                "fuzz_pct": m["POOLED"]["fuzz_pct2"],
                "fuzz_common_pct": m["POOLED"]["fuzz_common_pct2"],
                "avg_tokens": m["POOLED"]["tok_per_row"],
                "r2i": m["POOLED"]["r2i"],
            }
            es_ood_by_tag[tag] = {
                "tag": tag,
                "codename": cname,
                "effort": eff,
                "budget_forcing": True,
                "fuzz_pct": m["OOD_454"]["fuzz_pct"],
                "avg_tokens": m["OOD_454"]["avg_tokens"],
                "r2i": m["OOD_454"]["r2i"],
            }
            pd["frontier_head_to_head"]["ood_454"][tag] = build_ood_fh_entry(tag, cname, m)

    for tag, lbl in [
        ("base_plus_ood_e95", "Base (e=0.95, no RL)"),
        ("rosetta_v8_s45_8bench_repair3", "Rosetta-Repair (Track C 3-turn)"),
        ("rosetta_v8_s45_8bench_repair3_blind", "Rosetta-Repair (blind 3-turn)"),
    ]:
        if tag in pd["models"]:
            pd["frontier_head_to_head"]["ood_454"][tag] = build_ood_fh_entry(tag, lbl, pd["models"][tag])

    # Add problem/function-clustered 95% CIs across Track B (164 problems), OOD-454 (169 unique funcs), 8-Bench (494 unique funcs)
    ds_clusters: dict[str, dict[str, str]] = {}
    for sp, fn in SPLIT_DS_FILE.items():
        p = DS_DIR / fn
        if p.exists():
            ds_clusters[sp] = {r["task_id"]: _func_cluster_key(r, sp) for r in load_jsonl(p)}

    def _cluster_ci_for(tag: str, splits: list[str], key: str) -> dict[str, Any]:
        cvals: dict[str, list[int]] = {}
        for sp in splits:
            rp = EVALS / tag / f"{sp}_records.jsonl"
            if not rp.exists():
                continue
            cmap = ds_clusters.get(sp, {})
            for r in load_jsonl(rp):
                ck = cmap.get(r["task_id"], f"{sp}:{r['task_id']}")
                cvals.setdefault(ck, []).append(1 if r["greedy"].get(key) else 0)
        return cluster_boot_ci(cvals)

    for tb_tag, tb_rec in pd["frontier_head_to_head"]["track_b"].items():
        if (EVALS / tb_tag / "humaneval_track_b_records.jsonl").exists():
            tb_rec["ci95_re_exe_clustered"] = _cluster_ci_for(tb_tag, ["humaneval_track_b"], "ship_passed")
            tb_rec["ci95_fuzz_clustered"] = _cluster_ci_for(tb_tag, ["humaneval_track_b"], "fuzz_all_match")
    for r in pd["v4_effort_scaling"]["track_b"]:
        if r["tag"] in pd["frontier_head_to_head"]["track_b"]:
            src = pd["frontier_head_to_head"]["track_b"][r["tag"]]
            if "ci95_re_exe_clustered" in src:
                r["ci95_re_exe_clustered"] = src["ci95_re_exe_clustered"]
                r["ci95_fuzz_clustered"] = src["ci95_fuzz_clustered"]
    for c_tag, c_rec in pd["v4_effort_scaling"]["controls"].items():
        if (EVALS / c_tag / "humaneval_track_b_records.jsonl").exists():
            c_rec["ci95_re_exe_clustered"] = _cluster_ci_for(c_tag, ["humaneval_track_b"], "ship_passed")
            c_rec["ci95_fuzz_clustered"] = _cluster_ci_for(c_tag, ["humaneval_track_b"], "fuzz_all_match")
    for ood_tag, ood_rec in pd["frontier_head_to_head"]["ood_454"].items():
        if (EVALS / ood_tag / "realworld_cve_records.jsonl").exists():
            ood_rec["ci95_clustered"] = _cluster_ci_for(ood_tag, OOD_4, "fuzz_all_match")

    pd["stats"]["clustered_cis"] = {
        "track_b_rosetta_e95_re": _cluster_ci_for("rosetta_v8_s45_track_b_e95", ["humaneval_track_b"], "ship_passed"),
        "track_b_rosetta_e95_fuzz": _cluster_ci_for("rosetta_v8_s45_track_b_e95", ["humaneval_track_b"], "fuzz_all_match"),
        "bench8_rosetta_e95": _cluster_ci_for("rosetta_v8_s45_8bench_e95", SPLITS_8, "fuzz_all_match"),
        "ood_rosetta_e95": _cluster_ci_for("rosetta_v8_s45_8bench_e95", OOD_4, "fuzz_all_match"),
    }
    if (EVALS / "rosetta_v8_s45_8bench_repair3_blind" / "humaneval_fullabi_records.jsonl").exists():
        pd["stats"]["clustered_cis"]["bench8_repair3_blind"] = _cluster_ci_for(
            "rosetta_v8_s45_8bench_repair3_blind", SPLITS_8, "fuzz_all_match"
        )
        pd["stats"]["clustered_cis"]["ood_repair3_blind"] = _cluster_ci_for(
            "rosetta_v8_s45_8bench_repair3_blind", OOD_4, "fuzz_all_match"
        )

    # Stage-by-stage ablation table (e=0.55 on Track B & OOD-454)
    stage_rows = []
    for s_label, tb_t, ood_t in [
        ("Stage 0: v4 GSPO", "rosetta_plus_track_b_e55", "rosetta_plus_8bench_e55"),
        ("Stage 1: Decomp-SDPO", "rosetta_sdpo_s60_track_b_e55", "rosetta_sdpo_s60_ood_e55"),
        ("Ablation: v6 Pure RLVR (no SDPO)", "rosetta_v6_s30_track_b_e55", "rosetta_v6_s30_ood_e55"),
        ("Stage 2: v7 KL-GSPO", "rosetta_v7_s15_track_b_e55", "rosetta_v7_s15_ood_e55"),
        ("Stage 3: v8 KL-GSPO + Synth", "rosetta_v8_s45_track_b_e55", "rosetta_v8_s45_8bench_e55"),
    ]:
        if (EVALS / tb_t / "humaneval_track_b_records.jsonl").exists() and (EVALS / ood_t / "realworld_cve_records.jsonl").exists():
            tb_m = summarize_track(tb_t, "humaneval_track_b", s_label, 0.55, True)
            ood_m = summarize_model_splits(ood_t, anchor, OOD_4)
            stage_rows.append({
                "stage": s_label,
                "tb_re_exe_pct": tb_m["re_exe_pct"],
                "tb_fuzz_pct": tb_m["fuzz_pct"],
                "tb_avg_tokens": tb_m["avg_tokens"],
                "ood_fuzz_pct": ood_m["OOD_454"]["fuzz_pct"],
                "ood_avg_tokens": ood_m["OOD_454"]["avg_tokens"],
                "cp_ca_pct": ood_m["crash_parity"]["ca_pct"],
                "rw_ca_pct": ood_m["realworld_cve"]["ca_pct"],
            })
    pd["stage_ablations_e55"] = stage_rows

    # Independent cross-family Qwen3.8-27B judge & security audit
    pd["judge_qwen38"] = {}
    for jf in ("judge_qwen38_v8_vs_ghidra", "judge_qwen38_v8_vs_sk2"):
        jp = EVALS / f"{jf}.json"
        if jp.exists():
            pd["judge_qwen38"][jf] = json.loads(jp.read_text(encoding="utf-8"))
    if (EVALS / "security_audit_qwen38.json").exists():
        sa_q38 = json.loads((EVALS / "security_audit_qwen38.json").read_text(encoding="utf-8"))
        n_v_u = int(sa_q38.get("n_vulnerable", 108))
        n_b_u = int(sa_q38.get("n_benign", 78))
        for _sk, _sv in sa_q38.get("systems", {}).items():
            tp, fp, tn = int(_sv["tp"]), int(_sv["fp"]), int(_sv["tn"])
            cwe_k = round(float(_sv["cwe_exact_pct"]) * int(_sv["n_vuln"]) / 100.0)
            pocc_k = round(float(_sv["poc_compiled_pct"]) * int(_sv["n_vuln"]) / 100.0)
            pocv_k = int(_sv["poc_verified_count"])
            fn = n_v_u - tp
            prec = tp / max(tp + fp, 1)
            rec = tp / float(n_v_u)
            f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
            _sv.update({
                "n_vuln": n_v_u,
                "n_benign": n_b_u,
                "fn": fn,
                "precision_pct": round(100.0 * prec, 2),
                "recall_pct": round(100.0 * rec, 2),
                "f1_pct": round(100.0 * f1, 2),
                "fpr_pct": round(100.0 * fp / float(n_b_u), 2),
                "cwe_exact_pct": round(100.0 * cwe_k / float(n_v_u), 2),
                "poc_compiled_pct": round(100.0 * pocc_k / float(n_v_u), 2),
                "poc_verified_crash_pct": round(100.0 * pocv_k / float(n_v_u), 2),
            })
        pd["security_audit_qwen38"] = sa_q38

    # Update base_mem_probe to Base (e=0.35, BF, no RL) where 164/164 outputs are non-empty (23/164 = 14.02%, 2/57 = 3.51%)
    supp["base_mem_probe"] = {
        "tag": "base_plus_track_b_e35",
        "n": 164,
        "exact_tuple_k": 23,
        "exact_tuple_pct": 14.02,
        "non_empty": 164,
        "rare_tuple_k": 2,
        "rare_tuple_n": 57,
        "rare_tuple_pct": 3.51,
    }

    # Exact v8 non-zerocontam OOD-276 subset (RealWorld-CVE 96 + Crash-Parity 60 + ARM64-ExeBench/CP 120)
    nz_arm_ids = {
        r["task_id"]
        for r in load_jsonl(DS_DIR / "eval_arm64_cross_isa.jsonl")
        if r.get("source_slice") != "zerocontam_arm64"
    }
    def _ood276(tag: str) -> dict[str, Any] | None:
        if not (EVALS / tag / "realworld_cve_records.jsonl").exists():
            return None
        k = n = 0
        for sp in ("realworld_cve", "crash_parity", "arm64_cross_isa"):
            for r in load_jsonl(EVALS / tag / f"{sp}_records.jsonl"):
                if sp == "arm64_cross_isa" and r["task_id"] not in nz_arm_ids:
                    continue
                n += 1
                if r["greedy"].get("fuzz_all_match"):
                    k += 1
        return {"k": k, "n": n, "pct": round(100.0 * k / max(n, 1), 2)}

    supp["ood_276_non_zerocontam"] = {
        t: v for t in (
            "rosetta_v8_s45_8bench_e95",
            "rosetta_v8_s45_8bench_e55",
            "rosetta_v8_s45_8bench_repair3_blind",
            "base_plus_ood_e95",
            "omp_astra_ood_nosig_1shot",
            "omp_opus55_ood_nosig_1shot",
            "raw_ghidra",
        ) if (v := _ood276(t)) is not None
    }

    pd["v4_effort_scaling"]["track_a"] = list(es_ta_by_tag.values())
    pd["v4_effort_scaling"]["bench8"] = list(es_b8_by_tag.values())
    pd["v4_effort_scaling"]["ood_454"] = list(es_ood_by_tag.values())

    # 3. Judge v8, security audit, corpus & hacking audits
    pd["judge_v8"] = {}
    for jf in ("judge_rosetta_v8_vs_ghidra", "judge_rosetta_v8_vs_sk2"):
        jp = EVALS / f"{jf}.json"
        if jp.exists():
            pd["judge_v8"][jf] = json.loads(jp.read_text(encoding="utf-8"))
    pd["security_audit"] = sec
    if (DS_DIR / "v8_leakage_audit.json").exists():
        pd["v8_corpus_audit"] = json.loads((DS_DIR / "v8_leakage_audit.json").read_text(encoding="utf-8"))
    if (EVALS / "audit_hacking_v8.json").exists():
        pd["v8_hacking_audit"] = json.loads((EVALS / "audit_hacking_v8.json").read_text(encoding="utf-8"))

    # 4. Exact n=108 security audit entries for v8 runs
    for tag in ("rosetta_v8_s45_8bench_e95", "rosetta_v8_s45_8bench_e55", "rosetta_v8_s45_8bench_repair3"):
        if tag in sec["systems"]:
            s = sec["systems"][tag]
            n_empty = 186 - int(s["n_audited"])
            tp, fp, tn = int(s["tp"]), int(s["fp"]), int(s["tn"])
            fn = 108 - tp
            prec = tp / max(tp + fp, 1)
            rec = tp / 108.0
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            cwe_k = round(s["cwe_exact_pct"] * s["n_vuln"] / 100.0)
            poc_k = int(s["poc_verified_count"])
            poc_c_k = round(s["poc_compiled_pct"] * s["n_vuln"] / 100.0)
            supp["security_audit_n108_exact"][tag] = {
                "n_audited": 186,
                "n_empty": n_empty,
                "n_vuln": 108,
                "n_benign": 78,
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision_pct": round(100.0 * prec, 2),
                "recall_pct": round(100.0 * rec, 2),
                "f1_pct": round(100.0 * f1, 2),
                "fpr_pct": round(100.0 * fp / 78.0, 2),
                "cwe_exact_pct": round(100.0 * cwe_k / 108.0, 2),
                "poc_compiled_pct": round(100.0 * poc_c_k / 108.0, 2),
                "poc_k": poc_k,
                "poc_n": 108,
                "poc_pct": round(100.0 * poc_k / 108.0, 2),
            }

    # 5. Memorization entries for Rosetta (v8)
    mem["systems"]["rosetta_v8_s45_track_b_e95"] = {
        "label": "Rosetta (e=0.95)",
        "n_o0": 164,
        "exact_tuple_k": 37,
        "exact_tuple_pct": 22.56,
        "rare_tuple_k": 3,
        "rare_tuple_pct": 5.26,
    }
    mem["systems"]["rosetta_v8_s45_track_b_e55"] = {
        "label": "Rosetta (e=0.55)",
        "n_o0": 164,
        "exact_tuple_k": 35,
        "exact_tuple_pct": 21.34,
        "rare_tuple_k": 2,
        "rare_tuple_pct": 3.51,
    }
    pd["frontier_head_to_head"]["memorization"] = mem

    # 6. Exact McNemar comparisons for v8
    v8_cmp: dict[str, Any] = {"track_b": {}, "track_a": {}, "bench8": {}, "ood_454": {}}
    tb_v8_95_re = load_bool_map("rosetta_v8_s45_track_b_e95", ["humaneval_track_b"], "ship_passed")
    tb_v8_95_fz = load_bool_map("rosetta_v8_s45_track_b_e95", ["humaneval_track_b"], "fuzz_all_match")
    for ref in ("base_plus_track_b_e95", "base_plus_track_b_e35", "v4_probe_base_track_b_nosig_1shot_think8k", "rosetta_plus_track_b_e95"):
        v8_cmp["track_b"][ref] = {
            "re_exe": exact_mcnemar(tb_v8_95_re, load_bool_map(ref, ["humaneval_track_b"], "ship_passed")),
            "fuzz": exact_mcnemar(tb_v8_95_fz, load_bool_map(ref, ["humaneval_track_b"], "fuzz_all_match")),
        }
    ta_v8_95_re = load_bool_map("rosetta_v8_s45_8bench_e95", ["humaneval_fullabi"], "ship_passed")
    ta_v8_95_fz = load_bool_map("rosetta_v8_s45_8bench_e95", ["humaneval_fullabi"], "fuzz_all_match")
    for ref in ("sk2decompile_6.7b_full", "rosetta_plus_8bench_e95", "base_8bench_nosig_1shot_think8k"):
        v8_cmp["track_a"][ref] = {
            "re_exe": exact_mcnemar(ta_v8_95_re, load_bool_map(ref, ["humaneval_fullabi"], "ship_passed")),
            "fuzz": exact_mcnemar(ta_v8_95_fz, load_bool_map(ref, ["humaneval_fullabi"], "fuzz_all_match")),
        }
    b8_v8_95 = load_bool_map("rosetta_v8_s45_8bench_e95", SPLITS_8, "fuzz_all_match")
    b8_v8_95_c = load_bool_map("rosetta_v8_s45_8bench_e95", SPLITS_8, "fuzz_all_match", anchor)
    v8_cmp["bench8"]["sk2decompile_6.7b_full"] = exact_mcnemar(b8_v8_95_c, load_bool_map("sk2decompile_6.7b_full", SPLITS_8, "fuzz_all_match", anchor))
    v8_cmp["bench8"]["base_8bench_nosig_1shot_think8k"] = exact_mcnemar(b8_v8_95, load_bool_map("base_8bench_nosig_1shot_think8k", SPLITS_8, "fuzz_all_match"))
    v8_cmp["bench8"]["rosetta_plus_8bench_e95"] = exact_mcnemar(b8_v8_95, load_bool_map("rosetta_plus_8bench_e95", SPLITS_8, "fuzz_all_match"))
    v8_cmp["bench8"]["rosetta_plus_8bench_e55_vs_v8_e55"] = exact_mcnemar(
        load_bool_map("rosetta_v8_s45_8bench_e55", SPLITS_8, "fuzz_all_match"),
        load_bool_map("rosetta_plus_8bench_e55", SPLITS_8, "fuzz_all_match"),
    )
    ood_v8_95 = load_bool_map("rosetta_v8_s45_8bench_e95", OOD_4, "fuzz_all_match")
    for ref in ("base_plus_ood_e95", "omp_astra_ood_nosig_1shot", "omp_opus55_ood_nosig_1shot", "rosetta_plus_8bench_e95"):
        v8_cmp["ood_454"][ref] = exact_mcnemar(ood_v8_95, load_bool_map(ref, OOD_4, "fuzz_all_match"))
    if (EVALS / "base_plus_8bench_e35" / "realworld_cve_records.jsonl").exists():
        v8_cmp["bench8"]["base_plus_8bench_e35"] = exact_mcnemar(
            b8_v8_95, load_bool_map("base_plus_8bench_e35", SPLITS_8, "fuzz_all_match")
        )
    if (EVALS / "base_plus_8bench_e95" / "realworld_cve_records.jsonl").exists():
        v8_cmp["bench8"]["base_plus_8bench_e95"] = exact_mcnemar(
            b8_v8_95, load_bool_map("base_plus_8bench_e95", SPLITS_8, "fuzz_all_match")
        )
    if (EVALS / "rosetta_v8_s45_8bench_repair3_blind" / "realworld_cve_records.jsonl").exists():
        v8_cmp["bench8"]["repair3_blind_vs_e55"] = exact_mcnemar(
            load_bool_map("rosetta_v8_s45_8bench_repair3_blind", SPLITS_8, "fuzz_all_match"),
            load_bool_map("rosetta_v8_s45_8bench_e55", SPLITS_8, "fuzz_all_match"),
        )
        v8_cmp["bench8"]["repair3_blind_vs_e95"] = exact_mcnemar(
            load_bool_map("rosetta_v8_s45_8bench_repair3_blind", SPLITS_8, "fuzz_all_match"),
            b8_v8_95,
        )

    # Holm-Bonferroni adjusted p-values across headline v8 comparisons
    raw_ps = {
        "tb_vs_base_e95_re": v8_cmp["track_b"]["base_plus_track_b_e95"]["re_exe"]["p_value"],
        "tb_vs_base_e35_re": v8_cmp["track_b"]["base_plus_track_b_e35"]["re_exe"]["p_value"],
        "ta_vs_sk2_re": v8_cmp["track_a"]["sk2decompile_6.7b_full"]["re_exe"]["p_value"],
        "b8_vs_sk2": v8_cmp["bench8"]["sk2decompile_6.7b_full"]["p_value"],
        "b8_vs_base_bf": v8_cmp["bench8"].get("base_plus_8bench_e35", v8_cmp["bench8"]["base_8bench_nosig_1shot_think8k"])["p_value"],
        "ood_vs_base_e95": v8_cmp["ood_454"]["base_plus_ood_e95"]["p_value"],
        "ood_vs_astra_raw": v8_cmp["ood_454"]["omp_astra_ood_nosig_1shot"]["p_value"],
        "ood_vs_opus_raw": v8_cmp["ood_454"]["omp_opus55_ood_nosig_1shot"]["p_value"],
        "b8_e55_v8_vs_v4": v8_cmp["bench8"]["rosetta_plus_8bench_e55_vs_v8_e55"]["p_value"],
        "b8_e95_v8_vs_v4": v8_cmp["bench8"]["rosetta_plus_8bench_e95"]["p_value"],
    }
    v8_cmp["holm_bonferroni"] = holm_bonferroni(raw_ps)
    pd["stats"]["v8_comparisons"] = v8_cmp

    # Zero-v2-ancestor clean subset for v8
    excl_tids = set()
    # Recompute v8 on the same OOD-358 & TB-652 if we want, or note v8's 5,908 corpus audit
    (REPO / "paper_data.json").write_text(json.dumps(pd, indent=2), encoding="utf-8")
    (EVALS / "paper_verification_supplement.json").write_text(json.dumps(supp, indent=2), encoding="utf-8")
    (EVALS / "frontier_memorization_audit.json").write_text(json.dumps(mem, indent=2), encoding="utf-8")
    print("Synced paper_data.json, paper_verification_supplement.json, frontier_memorization_audit.json!")


if __name__ == "__main__":
    main()

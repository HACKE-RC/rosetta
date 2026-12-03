"""Master dataset builder: builds and freezes all strictly disjoint train/dev/eval datasets with offline fuzz corpora."""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import zstandard
from datasets import load_from_disk

from data.batch_ghidra import batch_decompile_functions
from data.crash_parity_gen import build_verified_crash_parity_items
from data.synth_mutated_gen import generate_fresh_c_functions
from decomp_verify.fuzzer import fuzz_reference_corpus
from decomp_verify.harness import OUTCOME_OK, compile_and_run_single, generate_seeded_inputs
from decomp_verify.signatures import parse_c_signature

CACHE_DIR = Path("/home/rc/decomp-rl/data_cache")
OUT_DIR = Path("/home/rc/decomp-rl/datasets_built")


def _clean_exebench_deps(real_deps: str) -> str:
    """Keep only lightweight standard includes/defines/typedefs (drop huge preprocessed blobs)."""
    if not real_deps or real_deps == "None":
        return ""
    lines = []
    for ln in real_deps.splitlines():
        s = ln.strip()
        if not s or s.startswith("# 1 ") or s.startswith("# "):
            continue
        if s.startswith("#include"):
            # Skip non-standard project headers
            if any(bad in s for bad in ("\"", "sys/", "unistd", "fcntl", "pthread", "linux/")):
                continue
            lines.append(s)
        elif s.startswith("#define") and len(s) < 120:
            lines.append(s)
    return "\n".join(lines[:20])


def _validate_single_c_item(cand: dict[str, Any]) -> dict[str, Any] | None:
    """Worker: verify standalone ASan/UBSan compilation + >= 3 distinct digests."""
    sig = parse_c_signature(cand["ref_code"], target_name=cand["orig_func_name"])
    if sig is None or not sig.supported or len(sig.params) == 0:
        return None
    inps = generate_seeded_inputs(hash(cand["base_id"]) & 0xFFFFFFFF, n_inputs=18, include_boundaries=True)
    res = compile_and_run_single(
        cand["ref_code"],
        sig,
        inps,
        extra_deps=cand.get("extra_deps", ""),
        sanitizers=True,
        opt_level="O0",
        compile_timeout_s=6.0,
        exec_timeout_s=5.0,
    )
    if not res.compiled or res.outputs is None:
        return None
    ok_outs = [o for o in res.outputs if o.outcome == OUTCOME_OK]
    if len(ok_outs) < 10:
        return None
    digests = {o.digest() for o in ok_outs}
    if len(digests) < 3:
        return None
    cand["sig_proto"] = sig.c_prototype(cand.get("neutral_name", "func0"))
    cand["ref_distinct_digests"] = len(digests)
    return cand


def _fuzz_one_base(base_id: str, ref_code: str, func_name: str, extra_deps: str, fuzz_s: int = 1) -> tuple[str, list[str], list[str]]:
    sig = parse_c_signature(ref_code, target_name=func_name)
    if sig is None or not sig.supported:
        return base_id, [], []
    c_tr, c_ev = fuzz_reference_corpus(
        ref_code,
        sig,
        extra_deps=extra_deps,
        max_total_time_s=fuzz_s,
        max_corpus_size=36,
        seed=int(hashlib.sha256(base_id.encode()).hexdigest()[:8], 16),
    )
    return base_id, [b.hex() for b in c_tr], [b.hex() for b in c_ev]


def attach_fuzz_corpora(tasks: list[dict[str, Any]], fuzz_s: int = 1, max_workers: int = 4) -> list[dict[str, Any]]:
    """Run offline libFuzzer once per unique base_id and attach disjoint corpus_train_hex & corpus_eval_hex."""
    unique_bases: dict[str, tuple[str, str, str]] = {}
    for t in tasks:
        if t.get("corpus_train_hex") and t.get("corpus_eval_hex"):
            continue
        bid = t["base_id"]
        if bid not in unique_bases:
            unique_bases[bid] = (t["ref_code"], t["func_name"], t.get("extra_deps", ""))

    if not unique_bases:
        return tasks

    print(f"  Running offline libFuzzer ({fuzz_s}s/func) on {len(unique_bases)} unique functions...")
    t0 = time.perf_counter()
    corpora: dict[str, tuple[list[str], list[str]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [
            ex.submit(_fuzz_one_base, bid, rc, fn, dep, fuzz_s)
            for bid, (rc, fn, dep) in unique_bases.items()
        ]
        for fut in as_completed(futs):
            bid, tr_h, ev_h = fut.result()
            corpora[bid] = (tr_h, ev_h)
    print(f"  Fuzzing done in {time.perf_counter() - t0:.1f}s")

    for t in tasks:
        if not t.get("corpus_train_hex"):
            tr_h, ev_h = corpora.get(t["base_id"], ([], []))
            t["corpus_train_hex"] = tr_h
            t["corpus_eval_hex"] = ev_h
    return tasks


def load_exebench_candidates(tar_path: Path, max_scan: int, target_valid: int, exclude_repos: set[str]) -> list[dict[str, Any]]:
    """Stream ExeBench .tar.gz/.jsonl.zst, pre-filter by signature & LOC, then validate in parallel."""
    pre_cands: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    scanned = 0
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
                    if scanned >= max_scan or len(pre_cands) >= target_valid * 4:
                        break
                    scanned += 1
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = obj.get("text")
                    if not isinstance(txt, dict):
                        continue
                    code = (txt.get("func_def") or "").strip()
                    fname = (txt.get("fname") or "").strip()
                    path = (txt.get("path") or "").strip()
                    if not code or not fname or len(code) > 3200:
                        continue
                    loc = len([ln for ln in code.splitlines() if ln.strip()])
                    if loc < 4 or loc > 95:
                        continue
                    # Repo identifier (owner/repo)
                    parts = path.split("/")
                    repo = "/".join(parts[:2]) if len(parts) >= 2 else path
                    if repo in exclude_repos:
                        continue
                    ch = hashlib.sha256(re.sub(r"\s+", " ", code).encode()).hexdigest()[:16]
                    if ch in seen_hashes:
                        continue
                    sig = parse_c_signature(code, target_name=fname)
                    if sig is None or not sig.supported or len(sig.params) == 0:
                        continue
                    seen_hashes.add(ch)
                    deps = _clean_exebench_deps(txt.get("real_deps") or "")
                    pre_cands.append({
                        "base_id": f"exeb_{ch}",
                        "orig_func_name": fname,
                        "neutral_name": "func0",
                        "ref_code": code,
                        "extra_deps": deps,
                        "source_repo": repo,
                        "license": "exebench-real",
                    })
            if scanned >= max_scan or len(pre_cands) >= target_valid * 4:
                break

    print(f"  ExeBench {tar_path.name}: scanned={scanned}, pre_cands={len(pre_cands)}, validating under ASan/UBSan...")
    valid: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_validate_single_c_item, c) for c in pre_cands]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                valid.append(res)
                if len(valid) >= target_valid:
                    # Cancel remaining futures cleanly
                    for ff in futs:
                        ff.cancel()
                    break
    print(f"  ExeBench {tar_path.name}: validated={len(valid)}")
    return valid[:target_valid]


def dedupe_by_ghidra(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for t in tasks:
        norm = re.sub(r"\s+", " ", t["ghidra_pseudo"]).strip()
        h = hashlib.sha256(norm.encode()).hexdigest()[:16]
        if h not in seen:
            seen.add(h)
            out.append(t)
    return out


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(rows)} rows -> {path}")


def build_decompile_eval_splits() -> None:
    """Build frozen eval splits from LLM4Binary/decompile-eval (C language)."""
    ds = load_from_disk(str(CACHE_DIR / "decompile-eval"))

    # 1. HumanEval-Decompile (ALL 656 C rows: 164 funcs x O0..O3)
    he_rows: list[dict[str, Any]] = []
    for r in ds["humaneval"]:
        if r["language"] != "c":
            continue
        sig = parse_c_signature(r["func"], target_name=r["func_name"])
        he_rows.append({
            "task_id": f"he_{r['index']}_{r['opt']}",
            "base_id": f"he_{r['index']}",
            "func_name": r["func_name"],
            "opt": r["opt"],
            "ref_code": r["func"],
            "ghidra_pseudo": r["ghidra_pseudo"],
            "extra_deps": r["func_dep"] or "",
            "shipped_test": r["test"] or "",
            "sig_proto": sig.c_prototype(r["func_name"]) if sig else "",
            "fuzz_supported": bool(sig and sig.supported),
            "rodata": {},
            "source_repo": "humaneval",
        })
    # Attach fuzz corpora for all fuzz_supported HumanEval functions (for Decompile-Diverge Div|P eval!)
    supported_he = [r for r in he_rows if r["fuzz_supported"]]
    attach_fuzz_corpora(supported_he, fuzz_s=1)
    save_jsonl(OUT_DIR / "eval_humaneval.jsonl", he_rows)

    # 2. MBPP-Decompile (sample 120 diverse C functions x O0 & O2 = 240 rows, prioritizing fuzz-supported!)
    mbpp_by_idx: dict[str, list[dict[str, Any]]] = {}
    for r in ds["mbpp"]:
        if r["language"] != "c" or r["opt"] not in ("O0", "O2"):
            continue
        mbpp_by_idx.setdefault(str(r["index"]), []).append(r)
    mbpp_rows: list[dict[str, Any]] = []
    selected_idxs = []
    # First pick fuzz-supported C functions, then fill up to 120 unique functions
    for idx_k in sorted(mbpp_by_idx.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        group = mbpp_by_idx[idx_k]
        if len(group) < 2:
            continue
        sig = parse_c_signature(group[0]["func"], target_name=group[0]["func_name"])
        if sig and sig.supported and len(selected_idxs) < 120:
            selected_idxs.append(idx_k)
    for idx_k in selected_idxs:
        for r in mbpp_by_idx[idx_k]:
            sig = parse_c_signature(r["func"], target_name=r["func_name"])
            mbpp_rows.append({
                "task_id": f"mbpp_{r['index']}_{r['opt']}",
                "base_id": f"mbpp_{r['index']}",
                "func_name": r["func_name"],
                "opt": r["opt"],
                "ref_code": r["func"],
                "ghidra_pseudo": r["ghidra_pseudo"],
                "extra_deps": r["func_dep"] or "",
                "shipped_test": r["test"] or "",
                "sig_proto": sig.c_prototype(r["func_name"]) if sig else "",
                "fuzz_supported": bool(sig and sig.supported),
                "rodata": {},
                "source_repo": "mbpp",
            })
    attach_fuzz_corpora([r for r in mbpp_rows if r["fuzz_supported"]], fuzz_s=1)
    save_jsonl(OUT_DIR / "eval_mbpp.jsonl", mbpp_rows)

    # 3. github2025 real-world functions (validate 120 standalone C functions from decompile-eval github split)
    gh_cands: list[dict[str, Any]] = []
    seen_gh: set[str] = set()
    for r in ds["github"]:
        if r["language"] != "c" or len(gh_cands) >= 600:
            continue
        code = (r["func"] or "").strip()
        gp = (r["ghidra_pseudo"] or "").strip()
        if not code or not gp or len(code) > 2800 or len(gp) > 6000:
            continue
        loc = len([ln for ln in code.splitlines() if ln.strip()])
        if loc < 4 or loc > 90:
            continue
        sig = parse_c_signature(code, target_name=r["func_name"])
        if sig is None or not sig.supported or len(sig.params) == 0:
            continue
        k = f"{r['func_name']}_{r['opt']}_{hashlib.sha256(code.encode()).hexdigest()[:10]}"
        if k in seen_gh:
            continue
        seen_gh.add(k)
        gh_cands.append({
            "task_id": f"gh25_{r['index']}_{r['opt']}",
            "base_id": f"gh25_{r['index']}",
            "orig_func_name": r["func_name"],
            "func_name": r["func_name"],
            "neutral_name": r["func_name"],
            "opt": r["opt"],
            "ref_code": code,
            "ghidra_pseudo": gp,
            "extra_deps": "",
            "shipped_test": "",
            "rodata": {},
            "source_repo": str(r["func_dep"] or "github2025"),
        })
    print(f"  Validating github2025 standalone C candidates ({len(gh_cands)})...")
    gh_valid: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_validate_single_c_item, c) for c in gh_cands]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                res["fuzz_supported"] = True
                gh_valid.append(res)
                if len(gh_valid) >= 120:
                    for ff in futs:
                        ff.cancel()
                    break
    attach_fuzz_corpora(gh_valid, fuzz_s=1)
    save_jsonl(OUT_DIR / "eval_github2025.jsonl", gh_valid)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== [1/5] Building decompile-eval frozen splits (HumanEval, MBPP, github2025) ===")
    build_decompile_eval_splits()

    print("\n=== [2/5] Building ExeBench held-out test_real (x86_64 O0,O2 + Ghidra 12.2) ===")
    exeb_test_base = load_exebench_candidates(
        CACHE_DIR / "exebench" / "test_real.tar.gz", max_scan=5000, target_valid=80, exclude_repos=set()
    )
    test_repos = {c["source_repo"] for c in exeb_test_base}
    exeb_test_gh = dedupe_by_ghidra(batch_decompile_functions(exeb_test_base, opt_levels=["O0", "O2"], batch_size=40))
    attach_fuzz_corpora(exeb_test_gh, fuzz_s=1)
    save_jsonl(OUT_DIR / "eval_exebench_test.jsonl", exeb_test_gh)

    print("\n=== [3/5] Building ExeBench train + dev (repo-disjoint, x86_64 O0..O3 + Ghidra 12.2) ===")
    exeb_tr_base = load_exebench_candidates(
        CACHE_DIR / "exebench" / "train_real_simple_io.tar.gz", max_scan=18000, target_valid=360, exclude_repos=test_repos
    )
    # Deterministic repo split: 85% train, 15% dev
    train_base, dev_base = [], []
    for item in exeb_tr_base:
        rh = int(hashlib.sha256(item["source_repo"].encode()).hexdigest()[:8], 16) % 100
        if rh < 15:
            dev_base.append(item)
        else:
            train_base.append(item)
    print(f"  Repo split: train_base={len(train_base)} funcs, dev_base={len(dev_base)} funcs")
    exeb_train_gh = dedupe_by_ghidra(batch_decompile_functions(train_base, opt_levels=["O0", "O1", "O2", "O3"], batch_size=60))
    exeb_dev_gh = dedupe_by_ghidra(batch_decompile_functions(dev_base, opt_levels=["O0", "O2"], batch_size=50))
    attach_fuzz_corpora(exeb_train_gh, fuzz_s=1)
    attach_fuzz_corpora(exeb_dev_gh, fuzz_s=1)

    print("\n=== [4/5] Building Zero-Contamination Parametric C split (train + eval) ===")
    zc_train_base = generate_fresh_c_functions(120, seed=20261202, prefix="zc_tr")
    zc_eval_base = generate_fresh_c_functions(60, seed=99991231, prefix="zc_ev")
    zc_train_gh = dedupe_by_ghidra(batch_decompile_functions(zc_train_base, opt_levels=["O0", "O2"], batch_size=60))
    zc_eval_gh = dedupe_by_ghidra(batch_decompile_functions(zc_eval_base, opt_levels=["O0", "O2"], batch_size=60))
    attach_fuzz_corpora(zc_train_gh, fuzz_s=1)
    attach_fuzz_corpora(zc_eval_gh, fuzz_s=1)
    save_jsonl(OUT_DIR / "eval_zerocontam.jsonl", zc_eval_gh)

    print("\n=== [5/5] Building Crash-Parity Vulnerability suite (train + held-out CVE-style test) ===")
    cp_tr_base = build_verified_crash_parity_items("train")
    cp_te_base = build_verified_crash_parity_items("test")
    print(f"  Verified Crash-Parity bases: train={len(cp_tr_base)}, test={len(cp_te_base)}")
    cp_train_gh = dedupe_by_ghidra(batch_decompile_functions(cp_tr_base, opt_levels=["O0", "O2"], batch_size=40))
    cp_test_gh = dedupe_by_ghidra(batch_decompile_functions(cp_te_base, opt_levels=["O0", "O2"], batch_size=40))
    save_jsonl(OUT_DIR / "eval_crash_parity.jsonl", cp_test_gh)

    # Combine unified RL train & dev pools (ExeBench real + Zero-Contam + Crash-Parity)
    for t in exeb_train_gh:
        t["source_slice"] = "exebench"
    for t in zc_train_gh:
        t["source_slice"] = "zerocontam"
    for t in cp_train_gh:
        t["source_slice"] = "crash_parity"
    # Oversample crash_parity 2x so ~12% of RL training batches test Crash Parity!
    rl_train = exeb_train_gh + zc_train_gh + cp_train_gh + [dict(t, task_id=t["task_id"] + "_r2") for t in cp_train_gh]

    for t in exeb_dev_gh:
        t["source_slice"] = "exebench_dev"
    save_jsonl(OUT_DIR / "train_rl.jsonl", rl_train)
    save_jsonl(OUT_DIR / "dev_rl.jsonl", exeb_dev_gh)

    summary = {
        "train_rl": len(rl_train),
        "train_exebench": len(exeb_train_gh),
        "train_zerocontam": len(zc_train_gh),
        "train_crash_parity_unique": len(cp_train_gh),
        "dev_rl": len(exeb_dev_gh),
        "eval_exebench_test": len(exeb_test_gh),
        "eval_zerocontam": len(zc_eval_gh),
        "eval_crash_parity": len(cp_test_gh),
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    (OUT_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== DATASET BUILD COMPLETE ===", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

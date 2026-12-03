"""Fix MBPP grouping (by function hash instead of row index) and expand github2025 standalone C split."""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from datasets import load_from_disk

from data.build_all_datasets import (
    CACHE_DIR,
    OUT_DIR,
    _validate_single_c_item,
    attach_fuzz_corpora,
    save_jsonl,
)
from decomp_verify.signatures import parse_c_signature


def main() -> None:
    ds = load_from_disk(str(CACHE_DIR / "decompile-eval"))

    # 1. MBPP: group C rows by function code hash across O0 & O2
    mbpp_by_fn: dict[str, dict[str, dict[str, Any]]] = {}
    for r in ds["mbpp"]:
        if r["language"] != "c" or r["opt"] not in ("O0", "O2"):
            continue
        fh = hashlib.sha256(r["func"].encode()).hexdigest()[:12]
        mbpp_by_fn.setdefault(fh, {})[r["opt"]] = r

    mbpp_rows: list[dict[str, Any]] = []
    n_funcs = 0
    for fh, by_opt in mbpp_by_fn.items():
        if "O0" not in by_opt or "O2" not in by_opt:
            continue
        r0 = by_opt["O0"]
        sig = parse_c_signature(r0["func"], target_name=r0["func_name"])
        if sig is None or not sig.supported:
            continue
        for opt in ("O0", "O2"):
            r = by_opt[opt]
            mbpp_rows.append({
                "task_id": f"mbpp_{fh}_{opt}",
                "base_id": f"mbpp_{fh}",
                "func_name": r["func_name"],
                "opt": opt,
                "ref_code": r["func"],
                "ghidra_pseudo": r["ghidra_pseudo"],
                "extra_deps": r["func_dep"] or "",
                "shipped_test": r["test"] or "",
                "sig_proto": sig.c_prototype(r["func_name"]),
                "fuzz_supported": True,
                "rodata": {},
                "source_repo": "mbpp",
            })
        n_funcs += 1
        if n_funcs >= 100:
            break

    attach_fuzz_corpora(mbpp_rows, fuzz_s=1)
    save_jsonl(OUT_DIR / "eval_mbpp.jsonl", mbpp_rows)

    # 2. github2025: scan deeper to collect ~100 validated standalone C functions
    gh_cands: list[dict[str, Any]] = []
    seen_gh: set[str] = set()
    for r in ds["github"]:
        if r["language"] != "c" or len(gh_cands) >= 2400:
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

    print(f"Validating github2025 candidates ({len(gh_cands)})...")
    gh_valid: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_validate_single_c_item, c) for c in gh_cands]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                res["fuzz_supported"] = True
                gh_valid.append(res)
                if len(gh_valid) >= 100:
                    for ff in futs:
                        ff.cancel()
                    break
    attach_fuzz_corpora(gh_valid, fuzz_s=1)
    save_jsonl(OUT_DIR / "eval_github2025.jsonl", gh_valid)


if __name__ == "__main__":
    main()

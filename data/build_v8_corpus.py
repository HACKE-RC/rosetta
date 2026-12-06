"""Build leak-free `train_rl_v8.jsonl` by compiling + Ghidra-decompiling the v8 HumanEval-targeted
corpus (`O0/O1/O2/O3` x86_64 + `O0/O2` aarch64), attaching libFuzzer + structured English/edge-case
corpora, running the full 5-layer anti-leakage audit against ALL 10 eval_*.jsonl files, and merging
with `train_rl_v4.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.batch_ghidra import batch_decompile_functions
from data.synth_algo_v3_gen import jaccard_sim, token_shingles
from data.synth_v8_he_targeted import build_structured_seeds_for_sig, generate_all_v8_bases
from decomp_verify.ast_audit import rename_function_in_source
from decomp_verify.fuzzer import fuzz_reference_corpus
from decomp_verify.harness import OUTCOME_OK, compile_and_run_single
from decomp_verify.signatures import parse_c_signature

DS_DIR = _REPO_ROOT / "datasets_built"


def _fuzz_one_base(it: dict[str, Any], fuzz_s: int = 1) -> dict[str, Any] | None:
    """Attach sig_proto + libFuzzer + structured English/punctuation corpus to one base function."""
    ref_neutral = rename_function_in_source(it["ref_code"], it["orig_func_name"], "func0")
    sig = parse_c_signature(ref_neutral, target_name="func0", extra_deps=it.get("extra_deps", ""))
    if not sig or not sig.supported:
        return None
    seed = int(hashlib.sha256(it["base_id"].encode()).hexdigest()[:8], 16)
    c_train, c_eval = fuzz_reference_corpus(
        ref_neutral, sig, extra_deps=it.get("extra_deps", ""), max_total_time_s=fuzz_s, max_corpus_size=36, seed=seed
    )
    # Prepend structured realistic English/punctuation/edge-case seeds (Lever 4, train-only!)
    struct_seeds = build_structured_seeds_for_sig(sig)
    if struct_seeds:
        seen = set(struct_seeds)
        merged = list(struct_seeds) + [b for b in (c_train + c_eval) if b not in seen]
        merged = merged[:44]
        sp = max(12, int(len(merged) * 0.65))
        c_train, c_eval = merged[:sp], merged[sp:]

    # Verify ASan/UBSan clean execution & distinct digests on merged corpus
    all_inputs = c_train + c_eval
    res = compile_and_run_single(
        ref_neutral, sig, all_inputs[:32], extra_deps=it.get("extra_deps", ""), sanitizers=True, opt_level="O1"
    )
    if not res.compiled or not res.outputs:
        return None
    ok_outs = [o for o in res.outputs if o.outcome == OUTCOME_OK]
    digests = {o.digest() for o in ok_outs if o.digest()}
    if len(ok_outs) < int(len(res.outputs) * 0.9) or len(digests) < 2:
        return None

    rec = dict(it)
    rec["neutral_name"] = "func0"
    rec["sig_proto"] = sig.c_prototype("func0")
    rec["fuzz_supported"] = True
    rec["corpus_train_hex"] = [b.hex() for b in c_train]
    rec["corpus_eval_hex"] = [b.hex() for b in c_eval]
    rec["crash_inputs_hex"] = []
    rec["asan_ok_cases"] = len(ok_outs)
    rec["ref_distinct_digests"] = len(digests)
    rec["stack_protector"] = False
    return rec


def audit_zero_leakage(new_rows: list[dict[str, Any]], all_train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    eval_files = sorted(DS_DIR.glob("eval_*.jsonl"))
    eval_tids: set[str] = set()
    eval_ref_hashes: set[str] = set()
    eval_gh_hashes: set[str] = set()
    eval_shingles: list[tuple[str, set[tuple[str, ...]], set[tuple[str, ...]]]] = []
    seen_rc: set[str] = set()
    for ef in eval_files:
        for ln in ef.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            eval_tids.add(r.get("task_id", ""))
            rc = (r.get("ref_code") or "").strip()
            gh = (r.get("ghidra_pseudo") or "").strip()
            if rc:
                norm = re.sub(r"\s+", " ", rc)
                eval_ref_hashes.add(hashlib.sha256(norm.encode()).hexdigest())
                if norm not in seen_rc:
                    seen_rc.add(norm)
                    eval_shingles.append((
                        f"{ef.name}:{r.get('task_id', '?')}",
                        token_shingles(rc, k=5, normalize_literals=False),
                        token_shingles(rc, k=5, normalize_literals=True),
                    ))
            if gh:
                eval_gh_hashes.add(hashlib.sha256(re.sub(r"\s+", " ", gh).encode()).hexdigest())

    tid_ov = ref_ov = gh_ov = sh_ov = 0
    max_j = 0.0
    seen_new_rc: set[str] = set()
    for r in new_rows:
        if r.get("task_id", "") in eval_tids:
            tid_ov += 1
        rc = (r.get("ref_code") or "").strip()
        gh = (r.get("ghidra_pseudo") or "").strip()
        norm_rc = re.sub(r"\s+", " ", rc)
        if hashlib.sha256(norm_rc.encode()).hexdigest() in eval_ref_hashes:
            ref_ov += 1
        if gh and hashlib.sha256(re.sub(r"\s+", " ", gh).encode()).hexdigest() in eval_gh_hashes:
            gh_ov += 1
        if norm_rc not in seen_new_rc:
            seen_new_rc.add(norm_rc)
            sr = token_shingles(rc, k=5, normalize_literals=False)
            sl = token_shingles(rc, k=5, normalize_literals=True)
            for _, er, el in eval_shingles:
                j = max(jaccard_sim(sr, er), jaccard_sim(sl, el))
                if j > max_j:
                    max_j = j
                if j >= 0.70:
                    sh_ov += 1
                    break

    verdict = "CLEAN_ZERO_OVERLAP" if (tid_ov == 0 and ref_ov == 0 and gh_ov == 0 and sh_ov == 0) else "LEAK_DETECTED"
    return {
        "train_v4_rows": len(all_train_rows) - len(new_rows),
        "v8_added_rows": len(new_rows),
        "total_train_v8_rows": len(all_train_rows),
        "eval_files_audited": len(eval_files),
        "tid_overlap": tid_ov,
        "exact_ref_overlap": ref_ov,
        "exact_ghidra_overlap": gh_ov,
        "shingle_overlap_ge_070": sh_ov,
        "max_shingle_jaccard_new": round(max_j, 4),
        "new_by_family": dict(Counter(r.get("family", "?") for r in new_rows)),
        "new_by_arch": dict(Counter(r.get("arch", "?") for r in new_rows)),
        "new_by_opt": dict(Counter(r.get("opt", "?") for r in new_rows)),
        "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free train_rl_v8.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--fuzz_s", type=int, default=1)
    ap.add_argument("--out_jsonl", type=str, default=str(DS_DIR / "train_rl_v8.jsonl"))
    ap.add_argument("--audit_json", type=str, default=str(DS_DIR / "v8_leakage_audit.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    bases = generate_all_v8_bases()
    print(f"[build_v8] Stage 1: Fuzzing + structured-seed verifying {len(bases)} unique v8 bases (workers={args.workers})...", flush=True)
    fuzzed: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_fuzz_one_base, it, args.fuzz_s) for it in bases]
        for fut in as_completed(futs):
            r = fut.result()
            if r is not None:
                fuzzed.append(r)
    fuzzed.sort(key=lambda x: x["base_id"])
    print(f"[build_v8] Fuzz+ASan passed: {len(fuzzed)}/{len(bases)} bases in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    print(f"[build_v8] Stage 2: Batched Ghidra 12.2 decompilation (x86_64 O0..O3 + aarch64 O0,O2)...", flush=True)
    rows_x86 = batch_decompile_functions(
        fuzzed, opt_levels=["O0", "O1", "O2", "O3"], batch_size=65, max_workers=args.workers, target_arch="x86_64", sym_prefix="v8x"
    )
    # Also compile every 2nd base (~50%) for aarch64 O0 & O2 to strengthen cross-ISA generalization!
    arm_bases = fuzzed[::2]
    rows_arm = batch_decompile_functions(
        arm_bases, opt_levels=["O0", "O2"], batch_size=65, max_workers=args.workers, target_arch="aarch64", sym_prefix="v8a"
    )
    new_rows = rows_x86 + rows_arm
    print(
        f"[build_v8] Ghidra produced {len(rows_x86)} x86_64 + {len(rows_arm)} aarch64 = {len(new_rows)} rows in {time.perf_counter() - t1:.1f}s",
        flush=True,
    )

    # Load existing train_rl_v4.jsonl and merge
    v4_path = DS_DIR / "train_rl_v4.jsonl"
    v4_rows = [json.loads(ln) for ln in v4_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    v4_tids = {r.get("task_id", "") for r in v4_rows}
    new_rows = [r for r in new_rows if r.get("task_id", "") not in v4_tids]
    all_rows = v4_rows + new_rows

    audit = audit_zero_leakage(new_rows, all_rows)
    print("\n=== v8 LEAKAGE AUDIT ===")
    print(json.dumps(audit, indent=2))
    assert audit["verdict"] == "CLEAN_ZERO_OVERLAP", f"Leakage audit FAILED: {audit}"

    out_p = Path(args.out_jsonl)
    with out_p.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")
    Path(args.audit_json).write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"\n[build_v8] DONE! Wrote {len(all_rows)} rows -> {out_p} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()

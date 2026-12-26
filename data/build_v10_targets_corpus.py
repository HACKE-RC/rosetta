"""Build Rosetta v10 targeted adversarial firmware datasets (`train_v10_targets.jsonl`,
`dev_v10_targets.jsonl`, `eval_v10_targets.jsonl`, and merged `train_rl_v10.jsonl`).

Reuses the exact multi-arch GCC + headless Ghidra + mock-trace harvesting + 5-layer
anti-leakage audit pipeline from `data/build_v9_firmware_corpus.py`, targeting the 5 exact
APE3 `aarch64` failure modes from v9:
  1. `v10_sborrow_signed_cmp`   — SBORROW/SCARRY/CARRY/SUB41 signed/unsigned predicates
  2. `v10_canary_goto_epilogue` — stack-canary `goto LAB_epilogue` vs `break` into cleanup
  3. `v10_reverse_ptr_loops`    — reverse `p != base - 1` / `i != -1` index-0 bounds
  4. `v10_multipass_and_helpers`— multi-pass cursor/length resets + `FUN_*` retention
  5. `v10_large_daemon_main`    — 4–20 KB `main()` / `getopt` / `switch` state machines
  6. `v10_ieee754_float_bits`   — exact IEEE-754 double/float bit-literal FMA arithmetic
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from data.build_v9_firmware_corpus import (
    DS_DIR,
    _decompile_multi_arch,
    _harvest_items_parallel,
    _parse_opt_list,
    _print_stats,
    audit_zero_leakage,
    compute_distribution_stats,
    filter_decompiled_rows,
    maybe_attach_callee_summaries,
    save_jsonl,
)
from train.task_io import load_jsonl

def _load_v10_part_a_and_xl_sources() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from data.fw_v10_t1_sborrow import get_dev as t1_dev, get_eval as t1_eval, get_train as t1_train
    from data.fw_v10_t2_canary import get_dev as t2_dev, get_eval as t2_eval, get_train as t2_train
    from data.fw_v10_t3_revloop import get_dev as t3_dev, get_eval as t3_eval, get_train as t3_train
    from data.fw_v10_t5_xlarge_eval import get_dev as xl_dev, get_eval as xl_eval

    train_items = list(t1_train()) + list(t2_train()) + list(t3_train())
    dev_items = list(t1_dev()) + list(t2_dev()) + list(t3_dev()) + list(xl_dev())
    eval_items = list(t1_eval()) + list(t2_eval()) + list(t3_eval()) + list(xl_eval())
    return train_items, dev_items, eval_items


def _load_v10_part_b_sources() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    from data.fw_v10_part_b import get_v10_part_b_dev, get_v10_part_b_eval, get_v10_part_b_train
    return list(get_v10_part_b_train()), list(get_v10_part_b_dev()), list(get_v10_part_b_eval())
def _summarize_v10_triggers(label: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_fam = Counter(r.get("family", "?") for r in rows)
    n = max(len(rows), 1)
    sborrow = sum(1 for r in rows if re.search(r"\b(?:SBORROW|SCARRY|CARRY)\d\b|\bSUB41\b", r.get("ghidra_pseudo", "")))
    canary = sum(1 for r in rows if "__stack_chk_fail" in r.get("ghidra_pseudo", ""))
    rev_loop = sum(
        1 for r in rows
        if re.search(r"!=\s*[^;]*-\s*1\b|-\s*1\s*!=|!=\s*-1\b|\+\s*-1\b", r.get("ghidra_pseudo", ""))
    )
    fun_calls = sum(1 for r in rows if re.search(r"\bFUN_[0-9a-fA-F]+\b", r.get("ghidra_pseudo", "")))
    gt4k = sum(1 for r in rows if len(r.get("ghidra_pseudo", "")) >= 4000)
    gt10k = sum(1 for r in rows if len(r.get("ghidra_pseudo", "")) >= 10000)
    ieee_fp = sum(
        1 for r in rows
        if re.search(r"\b(?:NEON_f\w+|double|float)\b", r.get("ghidra_pseudo", ""))
    )
    info = {
        "n": len(rows),
        "by_family": dict(sorted(by_fam.items())),
        "sborrow_scarry_sub41": sborrow,
        "stack_canary": canary,
        "reverse_loop_cue": rev_loop,
        "fun_callees": fun_calls,
        "ge_4kb": gt4k,
        "ge_10kb": gt10k,
        "float_neon_rows": ieee_fp,
    }
    print(f"  [{label}] triggers: {json.dumps(info)}")
    return info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Rosetta v10 targeted adversarial firmware datasets.")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--opt_train_arm64", type=str, default="O0,O1,O2,O3")
    ap.add_argument("--opt_train_x86", type=str, default="O1,O2")
    ap.add_argument("--opt_eval_arm64", type=str, default="O1,O2")
    ap.add_argument("--opt_eval_x86", type=str, default="O2")
    ap.add_argument("--callee_summary_prob", type=float, default=0.35)
    ap.add_argument("--max_pseudo_chars", type=int, default=26000)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()
    train_items, dev_items, eval_items = _load_v10_part_a_and_xl_sources()
    b_tr_cache = DS_DIR / "_cache_v10_part_b_train.jsonl"
    b_dv_cache = DS_DIR / "_cache_v10_part_b_dev.jsonl"
    b_ev_cache = DS_DIR / "_cache_v10_part_b_eval.jsonl"
    use_b_cache = b_tr_cache.exists() and b_dv_cache.exists() and b_ev_cache.exists()

    if not use_b_cache:
        b_tr, b_dv, b_ev = _load_v10_part_b_sources()
        train_items.extend(b_tr)
        dev_items.extend(b_dv)
        eval_items.extend(b_ev)

    all_ids = [it["base_id"] for it in (*train_items, *dev_items, *eval_items)]
    dups = [bid for bid, cnt in Counter(all_ids).items() if cnt > 1]
    if dups:
        raise ValueError(f"Duplicate v10 base_id(s): {dups[:10]}")

    opt_tr_a64 = _parse_opt_list(args.opt_train_arm64)
    opt_tr_x86 = _parse_opt_list(args.opt_train_x86)
    opt_ev_a64 = _parse_opt_list(args.opt_eval_arm64)
    opt_ev_x86 = _parse_opt_list(args.opt_eval_x86)

    print(f"\n=== 1. Harvesting & ASan-verifying v10 corpora (train={len(train_items)}, dev={len(dev_items)}, eval={len(eval_items)}, reuse_part_b_cache={use_b_cache}) ===")
    tr_harv = _harvest_items_parallel(train_items, max_workers=args.workers, seed_offset=300001, use_libfuzzer=False)
    dv_harv = _harvest_items_parallel(dev_items, max_workers=args.workers, seed_offset=350003, use_libfuzzer=False)
    ev_harv = _harvest_items_parallel(eval_items, max_workers=args.workers, seed_offset=400007, use_libfuzzer=False)
    print(f"  Harvested: train={len(tr_harv)}/{len(train_items)}, dev={len(dv_harv)}/{len(dev_items)}, eval={len(ev_harv)}/{len(eval_items)}")

    print("\n=== 2. Stripped Multi-Arch Ghidra Decompilation ===")
    raw_tr = _decompile_multi_arch(
        tr_harv, opt_arm64=opt_tr_a64, opt_x86=opt_tr_x86,
        batch_size=24, max_workers=args.workers, max_pseudo_chars=args.max_pseudo_chars, sym_prefix="fwv10a_tr",
    )
    raw_dv = _decompile_multi_arch(
        dv_harv, opt_arm64=opt_ev_a64, opt_x86=opt_ev_x86,
        batch_size=20, max_workers=args.workers, max_pseudo_chars=args.max_pseudo_chars, sym_prefix="fwv10a_dv",
    )
    raw_ev = _decompile_multi_arch(
        ev_harv, opt_arm64=opt_ev_a64, opt_x86=opt_ev_x86,
        batch_size=20, max_workers=args.workers, max_pseudo_chars=args.max_pseudo_chars, sym_prefix="fwv10a_ev",
    )

    print("\n=== 3. Post-Decompile sub_->FUN_ Rewrite & Fidelity Filtering ===")
    tr_clean, tr_fstats = filter_decompiled_rows(raw_tr)
    dv_clean, dv_fstats = filter_decompiled_rows(raw_dv)
    ev_clean, ev_fstats = filter_decompiled_rows(raw_ev)
    print(f"  Part A+XL Train filter: {json.dumps(tr_fstats)}")
    print(f"  Part A+XL Dev   filter: {json.dumps(dv_fstats)}")
    print(f"  Part A+XL Eval  filter: {json.dumps(ev_fstats)}")

    if use_b_cache:
        b_tr_rows = load_jsonl(b_tr_cache)
        b_dv_rows = load_jsonl(b_dv_cache)
        b_ev_rows = load_jsonl(b_ev_cache)
        print(f"  Merged cached Part B rows: train={len(b_tr_rows)}, dev={len(b_dv_rows)}, eval={len(b_ev_rows)}")
        tr_clean.extend(b_tr_rows)
        dv_clean.extend(b_dv_rows)
        ev_clean.extend(b_ev_rows)

    maybe_attach_callee_summaries(tr_clean, prob=args.callee_summary_prob, seed=10001)
    maybe_attach_callee_summaries(dv_clean, prob=args.callee_summary_prob, seed=10002)
    maybe_attach_callee_summaries(ev_clean, prob=args.callee_summary_prob, seed=10003)

    save_jsonl(DS_DIR / "dev_v10_targets.jsonl", dv_clean)
    save_jsonl(DS_DIR / "eval_v10_targets.jsonl", ev_clean)

    # 5-layer leakage audit against ALL eval_* + dev_firmware_v9 + dev_v10_targets
    eval_sets: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(DS_DIR.glob("eval_*.jsonl")):
        eval_sets[p.name] = load_jsonl(p)
    for dev_name in ("dev_rl_v4.jsonl", "dev_firmware_v9.jsonl", "dev_v10_targets.jsonl"):
        dp = DS_DIR / dev_name
        if dp.exists():
            eval_sets[dev_name] = load_jsonl(dp)

    print(f"\n=== 4. 5-Layer Zero-Leakage Audit against {len(eval_sets)} eval/dev splits ===")
    clean_v10_train, v10_only_audit = audit_zero_leakage(tr_clean, eval_sets, shingle_threshold=0.70)
    save_jsonl(DS_DIR / "train_v10_targets.jsonl", clean_v10_train)

    v9_train_path = DS_DIR / "train_rl_v9.jsonl"
    v9_rows = load_jsonl(v9_train_path) if v9_train_path.exists() else []
    print(f"  Merging {len(v9_rows)} train_rl_v9 rows + {len(clean_v10_train)} v10 target rows...")
    merged_raw = v9_rows + clean_v10_train
    clean_merged, merged_audit = audit_zero_leakage(merged_raw, eval_sets, shingle_threshold=0.70)

    rng = random.Random(202610)
    rng.shuffle(clean_merged)
    save_jsonl(DS_DIR / "train_rl_v10.jsonl", clean_merged)

    tr_trig = _summarize_v10_triggers("train_v10_targets", clean_v10_train)
    dv_trig = _summarize_v10_triggers("dev_v10_targets", dv_clean)
    ev_trig = _summarize_v10_triggers("eval_v10_targets", ev_clean)

    _print_stats("train_v10_targets", compute_distribution_stats(clean_v10_train))
    _print_stats("dev_v10_targets", compute_distribution_stats(dv_clean))
    _print_stats("eval_v10_targets", compute_distribution_stats(ev_clean))

    full_audit = {
        **merged_audit,
        "train_rl_v9_rows": len(v9_rows),
        "v10_train_rows": len(clean_v10_train),
        "v10_dev_rows": len(dv_clean),
        "v10_eval_rows": len(ev_clean),
        "total_train_rl_v10_rows": len(clean_merged),
        "v10_only_dropped_total": v10_only_audit["dropped_total"],
        "v10_only_dropped_by_reason": v10_only_audit["dropped_by_reason"],
        "v10_train_triggers": tr_trig,
        "v10_dev_triggers": dv_trig,
        "v10_eval_triggers": ev_trig,
    }
    audit_path = DS_DIR / "v10_leakage_audit.json"
    audit_path.write_text(json.dumps(full_audit, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote v10 leakage audit -> {audit_path}")
    print(f"\nALL v10 DATASETS BUILT IN {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()

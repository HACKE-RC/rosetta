"""Position-swapped DecompileBench 12-criterion LLM-as-Judge pairwise readability evaluator."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import tinker
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from train.prompts import build_judge_messages
from train.task_io import load_jsonl
from train.tinker_utils import (
    BASE_HF_ID,
    FREE_MODEL_ID,
    build_inkling_prompt,
    decode_inkling_response,
    ensure_tinker_key,
    get_sampling_client,
    sample_batch_resilient,
)


def _parse_verdict(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return {
                "winner": str(d.get("winner", "TIE")).upper().strip(),
                "score_a": float(d.get("score_a", 5.0)),
                "score_b": float(d.get("score_b", 5.0)),
                "reason": str(d.get("reason", "")),
            }
        except Exception:
            pass
    return {"winner": "TIE", "score_a": 5.0, "score_b": 5.0, "reason": "parse_fallback"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind position-swapped 12-criterion LLM readability judge")
    ap.add_argument("--records_a", type=str, required=True)
    ap.add_argument("--records_b", type=str, required=True)
    ap.add_argument("--dataset_jsonl", type=str, required=True)
    ap.add_argument("--name_a", type=str, default="ModelA")
    ap.add_argument("--name_b", type=str, default="ModelB")
    ap.add_argument("--n_pairs", type=int, default=60)
    ap.add_argument("--only_matched", action="store_true", help="Judge only pairs where both candidates compiled & matched")
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--thinking_mode", action="store_true")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    ensure_tinker_key()
    ds_map = {r["task_id"]: r["ghidra_pseudo"] for r in load_jsonl(args.dataset_jsonl)}
    raw_a = {r["task_id"]: r["greedy"] for r in load_jsonl(args.records_a)}
    raw_b = {r["task_id"]: r["greedy"] for r in load_jsonl(args.records_b)}
    common = []
    for tid in ds_map:
        if tid in raw_a and tid in raw_b and raw_a[tid].get("code") and raw_b[tid].get("code"):
            if args.only_matched and not (raw_a[tid].get("fuzz_all_match") and raw_b[tid].get("fuzz_all_match")):
                continue
            common.append(tid)
    common = common[: args.n_pairs]
    rec_a = {tid: raw_a[tid]["code"] for tid in common}
    rec_b = {tid: raw_b[tid]["code"] for tid in common}

    tokenizer = get_tokenizer(BASE_HF_ID)
    renderer = TmlV0Renderer(tokenizer)
    sc = tinker.ServiceClient()
    judge = get_sampling_client(sc, base_model=FREE_MODEL_ID)
    direct_mode = not args.thinking_mode
    sp = types.SamplingParams(max_tokens=512 if direct_mode else 1536, temperature=0.0, stop=renderer.get_stop_sequences())

    # Run BOTH (A, B) and swapped (B, A) to eliminate position bias!
    wins_a = wins_b = ties = parse_fallbacks = 0
    scores_a: list[float] = []
    scores_b: list[float] = []
    details: list[dict[str, Any]] = []

    for start in range(0, len(common), 8):
        batch = common[start : start + 8]
        p_abs = [build_inkling_prompt(renderer, build_judge_messages(ds_map[t], rec_a[t], rec_b[t]), effort=args.effort, direct_mode=direct_mode) for t in batch]
        p_bas = [build_inkling_prompt(renderer, build_judge_messages(ds_map[t], rec_b[t], rec_a[t]), effort=args.effort, direct_mode=direct_mode) for t in batch]
        r_abs = sample_batch_resilient(judge, p_abs, num_samples=1, sampling_params=sp, max_inflight=8, timeout_s=90.0)
        r_bas = sample_batch_resilient(judge, p_bas, num_samples=1, sampling_params=sp, max_inflight=8, timeout_s=90.0)

        for tid, sr_ab, sr_ba in zip(batch, r_abs, r_bas):
            t_ab = decode_inkling_response(renderer, tokenizer, sr_ab.sequences[0].tokens, direct_mode=direct_mode) if sr_ab else ""
            t_ba = decode_inkling_response(renderer, tokenizer, sr_ba.sequences[0].tokens, direct_mode=direct_mode) if sr_ba else ""
            v_ab = _parse_verdict(t_ab)
            v_ba = _parse_verdict(t_ba)
            if v_ab["reason"] == "parse_fallback":
                parse_fallbacks += 1
            if v_ba["reason"] == "parse_fallback":
                parse_fallbacks += 1
            # In swapped (B, A), winner "A" means B won, winner "B" means A won!
            sa = 0.5 * (v_ab["score_a"] + v_ba["score_b"])
            sb = 0.5 * (v_ab["score_b"] + v_ba["score_a"])
            scores_a.append(sa)
            scores_b.append(sb)

            w1 = "A" if v_ab["winner"] == "A" else ("B" if v_ab["winner"] == "B" else "TIE")
            w2 = "B" if v_ba["winner"] == "A" else ("A" if v_ba["winner"] == "B" else "TIE")
            if w1 == w2 == "A":
                final_w = args.name_a
                wins_a += 1
            elif w1 == w2 == "B":
                final_w = args.name_b
                wins_b += 1
            elif sa > sb + 0.5:
                final_w = args.name_a
                wins_a += 1
            elif sb > sa + 0.5:
                final_w = args.name_b
                wins_b += 1
            else:
                final_w = "TIE"
                ties += 1
            details.append({"task_id": tid, "winner": final_w, "score_a": round(sa, 2), "score_b": round(sb, 2), "reason": v_ab["reason"]})

    n = max(len(common), 1)
    summary = {
        "name_a": args.name_a,
        "name_b": args.name_b,
        "n_pairs": len(common),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "win_rate_a_pct": round(100.0 * wins_a / n, 1),
        "win_rate_b_pct": round(100.0 * wins_b / n, 1),
        "mean_score_a": round(sum(scores_a) / n, 2),
        "mean_score_b": round(sum(scores_b) / n, 2),
        "parse_fallbacks": parse_fallbacks,
        "details": details[:15],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()

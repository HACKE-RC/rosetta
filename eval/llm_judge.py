"""Position-swapped DecompileBench 12-criterion LLM-as-Judge pairwise readability evaluator.

Supports:
- Independent cross-family judges (e.g., `--judge_model Qwen/Qwen3.8-27B`) as well as Inkling.
- Strict AB/BA swap agreement (`--strict_ab`: wins require `w1 == w2`, else `TIE`).
- Multi-split stratified unique-function sampling (`--eval_dir`, `--tag_a`, `--tag_b`, `--splits`,
  `--unique_functions`) deduplicating across compiler optimization levels and cross-ISA copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import tinker
from tinker import types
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
    s = (text or "").strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    if "<|content_text|>" in s:
        s = s.split("<|content_text|>", 1)[1]
    s = re.sub(r"<\|[^|]+\|>", "", s).strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    m = re.search(r"\{.*\}", s, flags=re.S)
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


def _canonical_func_key(row: dict[str, Any]) -> str:
    """Stable deduplication key grouping -O0..-O3 and cross-ISA duplicates of the same C function."""
    ref = re.sub(r"\s+", " ", (row.get("ref_code") or "").strip())
    if ref:
        return "ref:" + hashlib.sha1(ref.encode("utf-8")).hexdigest()[:16]
    tid = str(row.get("task_id", ""))
    return "tid:" + re.sub(r"_O[0-3s]$", "", tid)


def _select_pairs(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Load and select pairs either from single split files or stratified multi-split tags."""
    if args.eval_dir and args.tag_a and args.tag_b:
        eval_dir = Path(args.eval_dir)
        ds_dir = Path(args.ds_dir)
        splits = [s.strip() for s in args.splits.split(",") if s.strip()]
        rng = random.Random(args.seed)
        per_split: list[list[dict[str, Any]]] = []
        seen_keys: set[str] = set()
        for sp in splits:
            ds_p = ds_dir / f"eval_{sp}.jsonl"
            ra_p = eval_dir / args.tag_a / f"{sp}_records.jsonl"
            rb_p = eval_dir / args.tag_b / f"{sp}_records.jsonl"
            if not (ds_p.exists() and ra_p.exists() and rb_p.exists()):
                continue
            ds_rows = load_jsonl(ds_p)
            raw_a = {r["task_id"]: r["greedy"] for r in load_jsonl(ra_p)}
            raw_b = {r["task_id"]: r["greedy"] for r in load_jsonl(rb_p)}
            cand_list: list[dict[str, Any]] = []
            for row in ds_rows:
                tid = row["task_id"]
                if tid not in raw_a or tid not in raw_b:
                    continue
                ga, gb = raw_a[tid], raw_b[tid]
                if not ga.get("code") or not gb.get("code"):
                    continue
                if args.only_matched and not (ga.get("fuzz_all_match") and gb.get("fuzz_all_match")):
                    continue
                cand_list.append({
                    "task_id": tid,
                    "split": sp,
                    "func_key": _canonical_func_key(row),
                    "ghidra": row["ghidra_pseudo"],
                    "code_a": ga["code"],
                    "code_b": gb["code"],
                })
            rng.shuffle(cand_list)
            per_split.append(cand_list)

        # Round-robin stratified selection across splits enforcing unique C functions!
        selected: list[dict[str, Any]] = []
        idxs = [0] * len(per_split)
        while len(selected) < args.n_pairs:
            progressed = False
            for si, lst in enumerate(per_split):
                while idxs[si] < len(lst):
                    item = lst[idxs[si]]
                    idxs[si] += 1
                    if args.unique_functions and item["func_key"] in seen_keys:
                        continue
                    seen_keys.add(item["func_key"])
                    selected.append(item)
                    progressed = True
                    break
                if len(selected) >= args.n_pairs:
                    break
            if not progressed:
                break
        return selected

    # Legacy single-file mode
    ds_rows = load_jsonl(args.dataset_jsonl)
    raw_a = {r["task_id"]: r["greedy"] for r in load_jsonl(args.records_a)}
    raw_b = {r["task_id"]: r["greedy"] for r in load_jsonl(args.records_b)}
    selected = []
    seen_keys = set()
    for row in ds_rows:
        tid = row["task_id"]
        if tid in raw_a and tid in raw_b and raw_a[tid].get("code") and raw_b[tid].get("code"):
            if args.only_matched and not (raw_a[tid].get("fuzz_all_match") and raw_b[tid].get("fuzz_all_match")):
                continue
            fk = _canonical_func_key(row)
            if args.unique_functions and fk in seen_keys:
                continue
            seen_keys.add(fk)
            selected.append({
                "task_id": tid,
                "split": Path(args.dataset_jsonl).stem.replace("eval_", ""),
                "func_key": fk,
                "ghidra": row["ghidra_pseudo"],
                "code_a": raw_a[tid]["code"],
                "code_b": raw_b[tid]["code"],
            })
            if len(selected) >= args.n_pairs:
                break
    return selected


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind position-swapped 12-criterion LLM readability judge")
    ap.add_argument("--records_a", type=str, default="")
    ap.add_argument("--records_b", type=str, default="")
    ap.add_argument("--dataset_jsonl", type=str, default="")
    ap.add_argument("--eval_dir", type=str, default="")
    ap.add_argument("--ds_dir", type=str, default="/home/rc/decomp-rl/datasets_built")
    ap.add_argument("--tag_a", type=str, default="")
    ap.add_argument("--tag_b", type=str, default="")
    ap.add_argument(
        "--splits",
        type=str,
        default="humaneval_fullabi,mbpp,github2025,exebench_test,zerocontam,crash_parity,realworld_cve",
    )
    ap.add_argument("--name_a", type=str, default="ModelA")
    ap.add_argument("--name_b", type=str, default="ModelB")
    ap.add_argument("--n_pairs", type=int, default=60)
    ap.add_argument("--only_matched", action="store_true", help="Judge only pairs where both candidates compiled & matched")
    ap.add_argument("--unique_functions", action="store_true", help="Deduplicate across -O0..-O3 and cross-ISA copies")
    ap.add_argument("--strict_ab", action="store_true", help="Award win ONLY when AB and BA swap strictly agree (else TIE)")
    ap.add_argument("--judge_model", type=str, default=FREE_MODEL_ID, help="Judge model ID on Tinker (e.g., Qwen/Qwen3.8-27B)")
    ap.add_argument("--enable_thinking", action="store_true", help="Enable reasoning trace on HF chat-template models")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", type=float, default=0.0)
    ap.add_argument("--thinking_mode", action="store_true")
    ap.add_argument("--out_json", type=str, required=True)
    args = ap.parse_args()

    ensure_tinker_key()
    pairs = _select_pairs(args)
    if not pairs:
        raise RuntimeError("No judge pairs selected; check paths/flags.")

    use_inkling = args.judge_model in (FREE_MODEL_ID, BASE_HF_ID) or "inkling" in args.judge_model.lower()
    sc = tinker.ServiceClient()
    direct_mode = not args.thinking_mode
    if use_inkling:
        tokenizer = get_tokenizer(BASE_HF_ID)
        renderer = TmlV0Renderer(tokenizer)
        judge = get_sampling_client(sc, base_model=args.judge_model)
        sp = types.SamplingParams(max_tokens=512 if direct_mode else 1536, temperature=0.0, stop=renderer.get_stop_sequences())
    else:
        tokenizer = get_tokenizer(args.judge_model)
        renderer = None
        judge = sc.create_sampling_client(base_model=args.judge_model).result()
        stop_seqs = ["<|im_end|>"] if "<|im_end|>" in tokenizer.get_vocab() else []
        sp = types.SamplingParams(max_tokens=1536 if args.enable_thinking else 512, temperature=0.0, stop=stop_seqs)

    def _encode_prompt(msgs: list[dict[str, str]]) -> types.ModelInput:
        if use_inkling:
            return build_inkling_prompt(renderer, msgs, effort=args.effort, direct_mode=direct_mode)
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return types.ModelInput.from_ints(tokenizer.encode(prompt_str, add_special_tokens=False))

    def _decode_resp(sr: Any) -> str:
        if not sr:
            return ""
        if use_inkling:
            return decode_inkling_response(renderer, tokenizer, sr.sequences[0].tokens, direct_mode=direct_mode)
        return tokenizer.decode(sr.sequences[0].tokens, skip_special_tokens=True)

    # Run BOTH (A, B) and swapped (B, A) to eliminate position bias!
    wins_a = wins_b = ties = parse_fallbacks = ab_agree = 0
    strict_wins_a = strict_wins_b = strict_ties = 0
    scores_a: list[float] = []
    scores_b: list[float] = []
    details: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}

    for start in range(0, len(pairs), 8):
        batch = pairs[start : start + 8]
        p_abs = [_encode_prompt(build_judge_messages(it["ghidra"], it["code_a"], it["code_b"])) for it in batch]
        p_bas = [_encode_prompt(build_judge_messages(it["ghidra"], it["code_b"], it["code_a"])) for it in batch]
        r_abs = sample_batch_resilient(judge, p_abs, num_samples=1, sampling_params=sp, max_inflight=8, timeout_s=120.0)
        r_bas = sample_batch_resilient(judge, p_bas, num_samples=1, sampling_params=sp, max_inflight=8, timeout_s=120.0)

        for it, sr_ab, sr_ba in zip(batch, r_abs, r_bas):
            split_counts[it["split"]] = split_counts.get(it["split"], 0) + 1
            t_ab = _decode_resp(sr_ab)
            t_ba = _decode_resp(sr_ba)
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
            if w1 == w2:
                ab_agree += 1
            if w1 == w2 == "A":
                strict_wins_a += 1
                final_w = args.name_a
                wins_a += 1
            elif w1 == w2 == "B":
                strict_wins_b += 1
                final_w = args.name_b
                wins_b += 1
            else:
                strict_ties += 1
                if args.strict_ab:
                    final_w = "TIE"
                    ties += 1
                elif sa > sb + 0.5:
                    final_w = args.name_a
                    wins_a += 1
                elif sb > sa + 0.5:
                    final_w = args.name_b
                    wins_b += 1
                else:
                    final_w = "TIE"
                    ties += 1
            details.append({
                "task_id": it["task_id"],
                "split": it["split"],
                "w_ab": w1,
                "w_ba": w2,
                "winner": final_w,
                "score_a": round(sa, 2),
                "score_b": round(sb, 2),
                "reason": v_ab["reason"],
            })

    n = max(len(pairs), 1)
    n_unique = len({it["func_key"] for it in pairs})
    summary = {
        "judge_model": args.judge_model,
        "only_matched": bool(args.only_matched),
        "unique_functions": bool(args.unique_functions),
        "strict_ab": bool(args.strict_ab),
        "n_unique_functions": n_unique,
        "split_counts": split_counts,
        "name_a": args.name_a,
        "name_b": args.name_b,
        "n_pairs": len(pairs),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "strict_wins_a": strict_wins_a,
        "strict_wins_b": strict_wins_b,
        "strict_ties": strict_ties,
        "ab_ba_agreement_pct": round(100.0 * ab_agree / n, 1),
        "win_rate_a_pct": round(100.0 * wins_a / n, 1),
        "win_rate_b_pct": round(100.0 * wins_b / n, 1),
        "mean_score_a": round(sum(scores_a) / n, 2),
        "mean_score_b": round(sum(scores_b) / n, 2),
        "parse_fallbacks": parse_fallbacks,
        "details": details[:20],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()

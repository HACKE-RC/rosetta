"""Evaluate open-weight external 1.3B decompiler baselines locally on CPU (cached in /dev/shm) through decomp_verify."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval.eval_suite import _eval_one_row_worker, summarize_results
from train.task_io import load_jsonl


def format_prompt_for_model(model_id: str, ghidra_pseudo: str) -> str:
    """Use the baseline model's native prompt convention."""
    mid = model_id.lower()
    if "llm4decompile" in mid:
        # Official LLM4Decompile-Ref V2 prompt format
        return (
            "# This is the assembly code:\n"
            f"{ghidra_pseudo.strip()}\n"
            "# What is the source code?\n"
        )
    if "autodecompiler" in mid or "rldecompile" in mid:
        return (
            "Rewrite the following decompiled pseudo-C code into clean, compilable C code:\n\n"
            f"```c\n{ghidra_pseudo.strip()}\n```\n\n```c\n"
        )
    return f"# Decompile this pseudo-C into clean C:\n{ghidra_pseudo.strip()}\n# Clean C:\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run external 1.3B HF decompiler baseline on CPU via /dev/shm cache")
    ap.add_argument("--model_id", type=str, required=True, help="e.g. LLM4Binary/llm4decompile-1.3b-v2")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--splits", type=str, default="humaneval,exebench_test,zerocontam,crash_parity")
    ap.add_argument("--n_per_split", type=int, default=24)
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--out_dir", type=str, default="/home/rc/decomp-rl/runs/evals")
    args = ap.parse_args()

    tmp_cache = Path("/dev/shm/hf_baseline_cache")
    tmp_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(tmp_cache)
    torch.set_num_threads(4)

    print(f"[{args.tag}] Loading {args.model_id} into RAM (bf16 CPU, cache={tmp_cache})...")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.float32,
        trust_remote_code=True,
    )
    model.eval()
    print(f"[{args.tag}] Loaded in {time.perf_counter() - t0:.1f}s")

    ds_dir = Path("/home/rc/decomp-rl/datasets_built")
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_all: dict[str, Any] = {"tag": args.tag, "model_id": args.model_id, "splits": {}}
    try:
        for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
            p = ds_dir / f"eval_{sp}.jsonl"
            if not p.exists():
                continue
            rows = load_jsonl(p)
            # Pick deterministic stratified subset (prioritizing fuzz_supported & shorter prompts for fast CPU eval)
            eligible = [r for r in rows if r.get("fuzz_supported", True) and len(r["ghidra_pseudo"]) < 2400]
            step = max(1, len(eligible) // max(args.n_per_split, 1))
            sub = eligible[::step][: args.n_per_split]
            print(f"[{args.tag}] Evaluating {sp} ({len(sub)} rows)...")

            recs = []
            ts = time.perf_counter()
            for idx, r in enumerate(sub):
                prompt_str = format_prompt_for_model(args.model_id, r["ghidra_pseudo"])
                inputs = tok(prompt_str, return_tensors="pt", truncation=True, max_length=1536)
                with torch.no_grad():
                    gen = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                    )
                new_toks = gen[0][inputs["input_ids"].shape[1]:]
                txt = tok.decode(new_toks, skip_special_tokens=True)
                if "```c\n" in prompt_str and not txt.strip().startswith("```"):
                    txt = "```c\n" + txt
                rec = _eval_one_row_worker(r, [txt], is_raw_ghidra=False)
                recs.append(rec)
                if (idx + 1) % 8 == 0:
                    print(f"  [{sp}] {idx+1}/{len(sub)} done ({time.perf_counter()-ts:.1f}s)")

            s = summarize_results(recs, sp)
            s["wall_s"] = round(time.perf_counter() - ts, 1)
            summary_all["splits"][sp] = s
            with (out_dir / f"{sp}_records.jsonl").open("w", encoding="utf-8") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            print(f"  [{sp}] summary:", json.dumps({k: s.get(k) for k in ("n_total", "ship_re_exe_pct", "fuzz_build_pct", "fuzz_matched_pct", "div_given_shipped_pass_pct", "crash_parity_pct", "crash_absence_pct", "mean_r2i", "mean_inventions")}))

        (out_dir / "summary.json").write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
        print(f"Saved external baseline summary -> {out_dir / 'summary.json'}")
    finally:
        # Clean /dev/shm temporary weights cache immediately!
        del model
        shutil.rmtree(tmp_cache, ignore_errors=True)


if __name__ == "__main__":
    main()

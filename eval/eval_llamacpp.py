"""High-throughput external open-weight decompiler baseline evaluator via llama.cpp llama-server (AVX2/FMA).

Supports:
- Single-phase Ghidra-Ref models: LLM4Decompile-Ref V2 (1.3B, 6.7B, 9B)
- Two-phase Skeleton-to-Skin models: SK2Decompile (ICLR 2026: sk2decompile-struct-6.7b -> sk2decompile-ident-6.7b)
- Evaluates FULL splits (zero n=20 shortcuts!) through decomp_verify with parallel ProcessPoolExecutor verification
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from eval.eval_suite import _eval_one_row_worker, summarize_results
from train.task_io import load_jsonl

LLAMA_SERVER = Path.home() / "tools/llama.cpp/build/bin/llama-server"


def _post_completion(port: int, prompt: str, *, max_tokens: int = 512, stop: list[str] | None = None, timeout_s: float = 300.0) -> str:
    payload = {
        "prompt": prompt,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "stop": stop or ["<|EOT|>", "</s>", "<|endoftext|>", "\n# This is", "\n# What is"],
        "cache_prompt": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        d = json.loads(resp.read().decode("utf-8"))
        return d.get("content", "")


def _wait_server(port: int, proc: subprocess.Popen, timeout_s: float = 240.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_s}s")


def start_llama_server(gguf_path: str, port: int, threads: int = 8, ctx_per_slot: int = 2048, parallel: int = 2) -> subprocess.Popen:
    cmd = [
        str(LLAMA_SERVER),
        "-m", gguf_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", str(threads),
        "-c", str(ctx_per_slot * parallel),
        "--parallel", str(parallel),
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "512",
        "-ub", "256",
        "--log-disable",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _wait_server(port, proc)
    return proc


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def format_llm4decompile_prompt(ghidra_pseudo: str) -> str:
    return (
        "# This is the assembly code:\n"
        f"{ghidra_pseudo.strip()}\n"
        "# What is the source code?\n"
    )


def format_autodecompiler_prompt(ghidra_pseudo: str) -> str:
    """Official DeepSeek-Coder chat template + AutoDecompiler-pscode instruction format (arXiv:2606.16162)."""
    instr = (
        "You are a decompilation expert. Your task is to analyze the provided pseudo-code and "
        "translate/refine it into readable, functionally correct C source code.\n\n"
        "- The input pseudo-code:\n"
        "###PseudoCode###\n"
        f"{ghidra_pseudo.strip()}\n"
        "###End###"
    )
    return (
        "You are an AI programming assistant, utilizing the Deepseek Coder model, developed by Deepseek Company, "
        "and you only answer questions related to computer science. For politically sensitive questions, security "
        "and privacy issues, and other non-computer science questions, you will refuse to answer\n"
        f"### Instruction:\n{instr}\n"
        "### Response:\n"
    )


def format_sk2_phase2_prompt(norm_code: str) -> str:
    return (
        "# This is the normalized code:\n"
        f"{norm_code.strip()}\n"
        "# What is the source code?\n"
    )


def strip_sk2_func_name(gen_code: str, orig_func_name: str) -> str:
    """Official SK2Decompile function-name alignment post-process from sk2decompile_inf.py."""
    if not gen_code or "(" not in gen_code:
        return gen_code
    try:
        prefix = gen_code.split("(")[0].split()[-1].strip()
        while prefix.startswith("*"):
            prefix = prefix[1:]
        if prefix and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix) and prefix != orig_func_name:
            return gen_code.replace(prefix, orig_func_name, 1)
    except Exception:
        pass
    return gen_code


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Evaluate GGUF decompiler baselines via llama-server")
    ap.add_argument("--gguf", type=str, required=True, help="Path to Phase-1 (or single-phase) GGUF model")
    ap.add_argument("--gguf_phase2", type=str, default="", help="Optional Phase-2 GGUF model (SK2Decompile ident)")
    ap.add_argument("--prompt_style", type=str, default="llm4decompile", choices=["llm4decompile", "autodecompiler"])
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--splits", type=str, default="exebench_test,zerocontam,crash_parity,realworld_cve,github2025,mbpp,arm64_cross_isa,humaneval_fullabi")
    ap.add_argument("--max_rows", type=int, default=0, help="0 = FULL split")
    ap.add_argument("--shard_idx", type=int, default=0, help="0-based shard index for horizontal fan-out")
    ap.add_argument("--num_shards", type=int, default=1, help="Total shards across VMs (1 = no sharding)")
    ap.add_argument("--max_tokens", type=int, default=448)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=2, help="Continuous-batching slots for llama-server")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ds_dir", type=str, default=str(repo_root / "datasets_built"))
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs/evals"))
    args = ap.parse_args()

    ds_dir = Path(args.ds_dir)
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_all: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {"tag": args.tag, "gguf": args.gguf, "gguf_phase2": args.gguf_phase2, "splits": {}}
    )

    split_list = [s.strip() for s in args.splits.split(",") if s.strip()]
    # Phase 1 generation (keep generated outputs cached per split so Phase 2 or re-eval never wastes compute!)
    gen_cache: dict[str, list[str]] = {}
    need_p1_splits = []
    for sp in split_list:
        p1_cache = out_dir / f"{sp}_p1_gens.json"
        if p1_cache.exists():
            gen_cache[sp] = json.loads(p1_cache.read_text(encoding="utf-8"))
            print(f"[{args.tag}] Loaded cached Phase-1 generations for {sp} ({len(gen_cache[sp])} rows)", flush=True)
        else:
            need_p1_splits.append(sp)

    def _run_batched_prompts(prompts: list[str], label: str) -> list[str]:
        t0 = time.perf_counter()
        results: list[str] = [""] * len(prompts)
        done = 0

        def _call(idx_p: tuple[int, str]) -> tuple[int, str]:
            idx, pr = idx_p
            sfx = "\n###End###\n### Response:\n" if args.prompt_style == "autodecompiler" else "\n# What is the source code?\n"
            for trim in (None, 3200, 1800):
                cur_p = pr if trim is None else (pr[:trim] + sfx)
                try:
                    return idx, _post_completion(args.port, cur_p, max_tokens=args.max_tokens)
                except urllib.error.HTTPError as e:
                    if e.code == 400 and trim != 1800:
                        continue
                    print(f"  [WARN] {label}[{idx}] error: {e}", flush=True)
                    return idx, ""
                except Exception as e:
                    print(f"  [WARN] {label}[{idx}] error: {e}", flush=True)
                    return idx, ""
            return idx, ""

        with ThreadPoolExecutor(max_workers=args.parallel) as tp:
            for idx, txt in tp.map(_call, enumerate(prompts)):
                results[idx] = txt
                done += 1
                if done % 25 == 0 or done == len(prompts):
                    dt = time.perf_counter() - t0
                    print(f"  [{args.tag} {label}] {done}/{len(prompts)} ({dt:.1f}s, {done/max(dt,1e-3):.2f} fn/s)", flush=True)
        return results

    def _load_split_rows(sp_name: str) -> list[dict[str, Any]]:
        all_r = load_jsonl(ds_dir / f"eval_{sp_name}.jsonl")
        if args.max_rows > 0:
            all_r = all_r[: args.max_rows]
        if args.num_shards > 1:
            n = len(all_r)
            lo = (n * args.shard_idx) // args.num_shards
            hi = (n * (args.shard_idx + 1)) // args.num_shards
            return all_r[lo:hi]
        return all_r

    if need_p1_splits:
        print(f"[{args.tag}] Starting llama-server (Phase 1, parallel={args.parallel}): {args.gguf}", flush=True)
        srv1 = start_llama_server(args.gguf, args.port, threads=args.threads, parallel=args.parallel)
        try:
            for sp in need_p1_splits:
                p = ds_dir / f"eval_{sp}.jsonl"
                if not p.exists():
                    print(f"  Skipping missing {p}", flush=True)
                    continue
                rows = _load_split_rows(sp)
                fmt_fn = format_autodecompiler_prompt if args.prompt_style == "autodecompiler" else format_llm4decompile_prompt
                prompts = [fmt_fn(r["ghidra_pseudo"][:5500]) for r in rows]
                gens = _run_batched_prompts(prompts, f"P1:{sp}")
                (out_dir / f"{sp}_p1_gens.json").write_text(json.dumps(gens), encoding="utf-8")
                gen_cache[sp] = gens
        finally:
            stop_server(srv1)

    # Optional Phase 2 (SK2Decompile ident model)
    final_gens: dict[str, list[str]] = {}
    if args.gguf_phase2:
        need_p2_splits = []
        for sp in split_list:
            if sp not in gen_cache:
                continue
            p2_cache = out_dir / f"{sp}_p2_gens.json"
            if p2_cache.exists():
                final_gens[sp] = json.loads(p2_cache.read_text(encoding="utf-8"))
                print(f"[{args.tag}] Loaded cached Phase-2 generations for {sp} ({len(final_gens[sp])} rows)", flush=True)
            else:
                need_p2_splits.append(sp)

        if need_p2_splits:
            print(f"[{args.tag}] Starting llama-server (Phase 2, parallel={args.parallel}): {args.gguf_phase2}", flush=True)
            srv2 = start_llama_server(args.gguf_phase2, args.port, threads=args.threads, parallel=args.parallel)
            try:
                for sp in need_p2_splits:
                    rows = _load_split_rows(sp)
                    p1_list = gen_cache[sp]
                    prompts2 = [format_sk2_phase2_prompt(g1[:5500]) for g1 in p1_list]
                    gens2_raw = _run_batched_prompts(prompts2, f"P2:{sp}")
                    gens2 = [
                        strip_sk2_func_name(t2, r.get("func_name", "func0")) if t2 else g1
                        for r, g1, t2 in zip(rows, p1_list, gens2_raw)
                    ]
                    (out_dir / f"{sp}_p2_gens.json").write_text(json.dumps(gens2), encoding="utf-8")
                    final_gens[sp] = gens2
            finally:
                stop_server(srv2)
    else:
        final_gens = gen_cache

    # Parallel verification via decomp_verify!
    pool = ProcessPoolExecutor(max_workers=args.workers)
    try:
        for sp in split_list:
            if sp not in final_gens:
                continue
            rows = _load_split_rows(sp)
            txts = final_gens[sp]
            t0 = time.perf_counter()
            futs = [pool.submit(_eval_one_row_worker, r, [t], is_raw_ghidra=False) for r, t in zip(rows, txts)]
            recs = [f.result() for f in futs]
            s = summarize_results(recs, sp)
            s["verify_wall_s"] = round(time.perf_counter() - t0, 1)
            summary_all["splits"][sp] = s
            with (out_dir / f"{sp}_records.jsonl").open("w", encoding="utf-8") as f:
                for rec in recs:
                    f.write(json.dumps(rec) + "\n")
            summary_path.write_text(json.dumps(summary_all, indent=2), encoding="utf-8")
            print(f"\n[{args.tag}] VERIFIED {sp}: {json.dumps({k: s.get(k) for k in ('n_total', 'n_fuzz', 'ship_re_exe_pct', 'fuzz_build_pct', 'fuzz_matched_pct', 'div_given_shipped_pass_pct', 'crash_parity_pct', 'crash_absence_pct', 'asan_crash_pct', 'mean_r2i', 'mean_inventions')})}", flush=True)
    finally:
        pool.shutdown(wait=False)
    print(f"\n[{args.tag}] ALL DONE -> {summary_path}")


if __name__ == "__main__":
    main()

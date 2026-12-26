"""Rosetta Benchmark Evaluation Suite on Fireworks Serverless Training.

Supports:
- $0 Free-Tier evaluation (`--training_tier free`, default) via `FireworksServerlessSession`:
  - Step-0 exact base weights (fresh LoRA rank-32 when `--init_state` is empty).
  - Trained checkpoints (`--init_state <account>/<run-id>/<ckpt>`).
  - Publishes an in-session sampler (`eval0`) so all rollout sampling costs $0, and
    guarantees session deletion on exit/SIGINT/SIGTERM unless `--keep_session` is set.
- Standalone sampler path (`--sampler_path <account>/<run-id>/<ckpt>`) with a billing warning.
- Programmatic reuse inside an active training session via `evaluate_split_fireworks(...)`
  and `evaluate_split_fireworks_async(...)` (e.g. from `train/train_rl_fireworks.py`).
- GLM 5.3 Flash (`accounts/fireworks/models/glm-5p3-flash`) and Inkling 2 Small
  (`accounts/fireworks/models/inkling-2-small`) with reasoning effort control,
  direct `</think>`-prefill mode, and single-trajectory budget forcing.
- High-throughput `asyncio` sliding-window sampling (`asyncio.Semaphore(max_inflight)`)
  overlapped with `ProcessPoolExecutor(max_workers=workers)` local sandbox verification
  and incremental JSONL generation caching (`<out_dir>/<split>_gens.jsonl`).
- Optional strict zero-leakage Best-of-N (`--best_of_n`) and strictly non-regressing
  Multi-Turn Blind CEGAR (`--cegar_turns 1..3`, optional `--seed_turn1_dir`).
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from fireworks.training import sdk

from eval.eval_suite import (
    BENCH_FILES,
    _build_row_cleanup_messages,
    _cegar_blind_probe_batch_worker,
    _enrich_cegar_diag,
    _eval_one_row_worker,
    _is_probe_perfect,
    _probe_rank_key,
    _select_best_probe,
    summarize_results,
)
from train.fireworks_utils import (
    FireworksServerlessSession,
    ModelSpec,
    SERVERLESS_BASE_URL,
    build_concurrency_kwargs,
    build_prompt_ids,
    decode_completion_tokens,
    ensure_fireworks_key,
    load_hf_tokenizer,
    make_bf_close_tokens,
    resolve_model_spec,
    sample_prompt_async,
    strip_trailing_stop_tokens,
)
from train.prompts import build_cegar_repair_messages
from train.task_io import load_jsonl

FIREWORKS_BENCH_FILES: dict[str, str] = {
    **BENCH_FILES,
    "dev_rl_v4": "datasets_built/dev_rl_v4.jsonl",
}

__all__ = [
    "FIREWORKS_BENCH_FILES",
    "evaluate_split_fireworks",
    "evaluate_split_fireworks_async",
    "_probe_rank_key",
    "_is_probe_perfect",
]


def _load_gen_cache(path: Path, *, min_k: int = 1) -> dict[str, dict[str, Any]]:
    """Load incremental generation cache `<split>_gens.jsonl` keyed by `task_id`."""
    cached: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cached
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = rec.get("task_id")
            texts = rec.get("texts")
            if (
                tid
                and rec.get("status") == "ok"
                and isinstance(texts, list)
                and len(texts) >= min_k
            ):
                cached[str(tid)] = rec
    return cached


def _append_gen_cache(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _select_sharded_rows(
    jsonl_path: Path,
    *,
    max_rows: int = 0,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    rows = load_jsonl(jsonl_path)
    if max_rows > 0:
        rows = rows[:max_rows]
    num_shards = int(num_shards)
    shard_idx = int(shard_idx)
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx must satisfy 0 <= shard_idx < num_shards, got {shard_idx} vs {num_shards}")
    if num_shards > 1:
        rows = [r for i, r in enumerate(rows) if i % num_shards == shard_idx]
    return rows


async def _sample_with_bf_async(
    sampler: Any,
    prompt_ids: list[int],
    *,
    tokenizer: Any,
    model_spec: ModelSpec,
    num_samples: int,
    max_tokens: int,
    temperature: float,
    direct_mode: bool,
    budget_forcing: bool,
    bf_max_tokens: int,
    bf_close_tokens: list[int],
    sem: asyncio.Semaphore,
    http_timeout: float,
) -> tuple[list[str], int, int, list[str], bool]:
    """Sample `num_samples` trajectories with optional inline thinking budget forcing.

    Returns `(decoded_texts, total_gen_tokens, bf_count, finish_reasons, all_ok)`.
    """
    avail_max = max(1, min(int(max_tokens), model_spec.max_seq_len - len(prompt_ids) - 16))
    async with sem:
        trajs = await sample_prompt_async(
            sampler,
            prompt_ids,
            num_samples=num_samples,
            max_tokens=avail_max,
            temperature=temperature,
            stop_ids=model_spec.stop_ids,
            max_seq_len=model_spec.max_seq_len,
            use_r3=False,
            http_timeout=http_timeout,
        )

    if not trajs:
        return [""] * num_samples, 0, 0, ["error"] * num_samples, False

    all_ok = len(trajs) >= num_samples
    dec_texts: list[str] = []
    finish_reasons: list[str] = []
    tok_used = 0
    bf_used = 0

    for traj in trajs[:num_samples]:
        tok_used += len(traj.tokens)
        finish_reasons.append(str(traj.finish_reason or "unknown"))
        visible_text, think_closed = decode_completion_tokens(
            tokenizer,
            traj.tokens,
            model_spec=model_spec,
            direct_mode=direct_mode,
        )

        if (
            budget_forcing
            and (not direct_mode)
            and bf_close_tokens
            and (not think_closed or not visible_text.strip())
            and len(traj.tokens) >= 32
        ):
            clean_toks = strip_trailing_stop_tokens(traj.tokens, model_spec.stop_ids)
            cue_toks = [] if think_closed else bf_close_tokens
            cont_prompt_ids = prompt_ids + clean_toks + cue_toks
            bf_avail = min(int(bf_max_tokens), model_spec.max_seq_len - len(cont_prompt_ids) - 16)
            if bf_avail >= 16:
                bf_used += 1
                async with sem:
                    bf_trajs = await sample_prompt_async(
                        sampler,
                        cont_prompt_ids,
                        num_samples=1,
                        max_tokens=bf_avail,
                        temperature=0.0,
                        stop_ids=model_spec.stop_ids,
                        max_seq_len=model_spec.max_seq_len,
                        use_r3=False,
                        http_timeout=http_timeout,
                    )
                if bf_trajs and bf_trajs[0].tokens:
                    tok_used += len(bf_trajs[0].tokens)
                    cont_text, _ = decode_completion_tokens(
                        tokenizer,
                        bf_trajs[0].tokens,
                        model_spec=model_spec,
                        direct_mode=True,
                    )
                    if cont_text.strip() or not visible_text.strip():
                        visible_text = cont_text
                    finish_reasons[-1] = f"bf:{bf_trajs[0].finish_reason}"
                else:
                    finish_reasons[-1] = "bf:empty"

        dec_texts.append(visible_text)

    while len(dec_texts) < num_samples:
        dec_texts.append("")
        finish_reasons.append("missing")

    return dec_texts, tok_used, bf_used, finish_reasons, all_ok


def _load_seed_turn1(
    seed_turn1_dir: str,
    split_name: str,
    n_rows: int,
    num_shards: int,
) -> tuple[dict[str, str], int]:
    seed_rec_p = Path(seed_turn1_dir) / f"{split_name}_records.jsonl"
    if not seed_rec_p.exists():
        raise FileNotFoundError(f"seed_turn1_dir missing {seed_rec_p}")
    seed_t1_map: dict[str, str] = {}
    for sr_row in load_jsonl(seed_rec_p):
        seed_t1_map[str(sr_row["task_id"])] = str(sr_row.get("greedy", {}).get("code", ""))

    seeded_tokens_t1 = 0
    seed_sum_p = Path(seed_turn1_dir) / "summary.json"
    if seed_sum_p.exists():
        try:
            seed_sp = json.loads(seed_sum_p.read_text(encoding="utf-8")).get("splits", {}).get(split_name, {})
            if num_shards == 1 and seed_sp.get("total_tokens_t1") is not None:
                seeded_tokens_t1 = int(seed_sp["total_tokens_t1"])
            elif seed_sp.get("avg_gen_tokens") is not None:
                seeded_tokens_t1 = int(round(float(seed_sp["avg_gen_tokens"]) * n_rows))
        except Exception:
            seeded_tokens_t1 = 0
    return seed_t1_map, seeded_tokens_t1


async def evaluate_split_fireworks_async(
    split_name: str,
    jsonl_path: Path | str,
    *,
    sampler: Any,
    tokenizer: Any,
    model_spec: ModelSpec | str = "glm-5p3-flash",
    reasoning_effort: str = "low",
    direct_mode: bool = False,
    budget_forcing: bool = True,
    bf_max_tokens: int = 1600,
    k: int = 1,
    max_tokens: int = 6144,
    best_of_n: int = 1,
    cegar_turns: int = 1,
    cegar_branch_k: int = 1,
    cegar_effort: str = "",
    cegar_max_tokens: int = 0,
    no_signature: bool = False,
    include_param_regs: bool = True,
    include_asm: bool = False,
    drop_rodata: bool = False,
    asm_only: bool = False,
    max_rows: int = 0,
    workers: int = 4,
    max_inflight: int = 24,
    http_timeout: float = 600.0,
    shard_idx: int = 0,
    num_shards: int = 1,
    out_dir: Path | str | None = None,
    no_cache: bool = False,
    seed_turn1_dir: str = "",
    init_state: str = "",
    sampler_path: str = "",
    training_tier: str = "free",
    seed: int = 2026,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one Rosetta benchmark split asynchronously on a Fireworks sampler.

    Designed for both CLI runs and direct programmatic calls from `train/train_rl_fireworks.py`
    reusing an already-open sampler inside the same free Serverless Training session.
    """
    spec = resolve_model_spec(model_spec) if isinstance(model_spec, str) else model_spec
    if reasoning_effort not in spec.valid_efforts:
        raise ValueError(
            f"Unsupported reasoning_effort '{reasoning_effort}' for {spec.name}. "
            f"Valid efforts: {spec.valid_efforts}"
        )
    if cegar_effort and cegar_effort not in spec.valid_efforts:
        raise ValueError(
            f"Unsupported cegar_effort '{cegar_effort}' for {spec.name}. "
            f"Valid efforts: {spec.valid_efforts}"
        )

    k = max(1, int(k))
    best_of_n = max(1, int(best_of_n))
    cegar_turns = max(1, int(cegar_turns))
    cegar_branch_k = max(1, int(cegar_branch_k))
    max_inflight = max(1, int(max_inflight))
    workers = max(1, int(workers))

    rows = _select_sharded_rows(
        Path(jsonl_path),
        max_rows=max_rows,
        shard_idx=shard_idx,
        num_shards=num_shards,
    )
    n_total_rows = len(rows)
    use_blind_probe = (best_of_n > 1) or (cegar_turns >= 2)
    needed_t1 = best_of_n if best_of_n > 1 else k

    gen_cache_path: Path | None = None
    cached_t1: dict[str, dict[str, Any]] = {}
    if out_dir is not None and not no_cache and not seed_turn1_dir:
        gen_cache_path = Path(out_dir) / f"{split_name}_gens.jsonl"
        cached_t1 = _load_gen_cache(gen_cache_path, min_k=needed_t1)

    seed_t1_map: dict[str, str] = {}
    seeded_tokens_t1 = 0
    if seed_turn1_dir:
        seed_t1_map, seeded_tokens_t1 = _load_seed_turn1(
            seed_turn1_dir, split_name, n_total_rows, num_shards
        )

    n_cached_hits = sum(1 for r in rows if str(r["task_id"]) in cached_t1) if not seed_turn1_dir else 0
    needs_live_t1 = (not seed_turn1_dir) and (n_cached_hits < n_total_rows)
    needs_live_cegar = cegar_turns >= 2 and n_total_rows > 0
    if (needs_live_t1 or needs_live_cegar) and (sampler is None or tokenizer is None):
        raise ValueError(
            f"Split '{split_name}' requires live Fireworks sampling "
            f"(cached={n_cached_hits}/{n_total_rows}, cegar_turns={cegar_turns}) "
            "but sampler or tokenizer is None."
        )

    shard_desc = f", shard={shard_idx}/{num_shards}" if num_shards > 1 else ""
    cache_desc = f", cached={n_cached_hits}/{n_total_rows}" if gen_cache_path is not None else ""
    print(
        f"\n--- Evaluating {split_name} ({n_total_rows} rows{shard_desc}{cache_desc}, "
        f"model={spec.name}, effort={reasoning_effort}, direct={direct_mode}, "
        f"bf={budget_forcing}/{bf_max_tokens}, max_tok={max_tokens}, k={k}, "
        f"best_of_n={best_of_n}, cegar={cegar_turns}, branch_k={cegar_branch_k}, "
        f"inflight={max_inflight}, workers={workers}, no_sig={no_signature}, "
        f"param_regs={include_param_regs}, asm={include_asm}, drop_rodata={drop_rodata}, "
        f"asm_only={asm_only}) ---",
        flush=True,
    )
    if seed_turn1_dir:
        print(
            f"  [{split_name}] Seeded Turn-1 blind candidates from {seed_turn1_dir} "
            f"({len(seed_t1_map)} records, t1_tok={seeded_tokens_t1})",
            flush=True,
        )

    t0 = time.perf_counter()
    bf_close_tokens = (
        make_bf_close_tokens(tokenizer, spec)
        if (budget_forcing and tokenizer is not None)
        else []
    )
    probe_seed = 77777
    log_every = 8 if n_total_rows <= 64 else 16

    total_tokens_t1 = seeded_tokens_t1 if seed_turn1_dir else 0
    total_tokens_cegar = 0
    total_cegar_calls = 0
    total_cegar_newly_matched = 0
    total_best_of_n_non_greedy = 0
    total_budget_forced = 0
    total_gen_errors = 0

    rec_by_idx: dict[int, dict[str, Any]] = {}
    tok_by_idx: dict[int, int] = {}
    last_log_n = 0

    def _maybe_log_progress() -> None:
        nonlocal last_log_n
        done_n = len(rec_by_idx)
        if done_n > last_log_n and (done_n - last_log_n >= log_every or done_n == n_total_rows):
            last_log_n = done_n
            done_vals = list(rec_by_idx.values())
            cur_m = sum(1 for x in done_vals if x["greedy"]["fuzz_all_match"])
            cur_f = max(sum(1 for x in done_vals if x["greedy"]["fuzz_applicable"]), 1)
            ship_vals = [x["greedy"] for x in done_vals if x["greedy"]["ship_err"] != "no_shipped_test"]
            re_exe_str = (
                f"{100.0 * sum(x['ship_passed'] for x in ship_vals) / len(ship_vals):.1f}%"
                if ship_vals
                else "N/A"
            )
            avg_tok_cur = sum(tok_by_idx.get(i, 0) for i in rec_by_idx) / max(done_n, 1)
            print(
                f"  [{split_name}] {done_n}/{n_total_rows} ({time.perf_counter() - t0:.1f}s) | "
                f"fuzz_matched={100.0 * cur_m / cur_f:.1f}% | re_exe={re_exe_str} | "
                f"avg_tok={avg_tok_cur:.0f} | bf={total_budget_forced}",
                flush=True,
            )

    if n_total_rows > 0:
        loop = asyncio.get_running_loop()
        sem = asyncio.Semaphore(max_inflight)
        pool = ProcessPoolExecutor(max_workers=workers)
        try:
            async def _process_one_row(idx: int) -> None:
                nonlocal total_tokens_t1, total_tokens_cegar, total_cegar_calls
                nonlocal total_cegar_newly_matched, total_best_of_n_non_greedy
                nonlocal total_budget_forced, total_gen_errors

                row = rows[idx]
                tid = str(row["task_id"])
                base_msgs: list[dict[str, str]] | None = None

                def _get_base_msgs() -> list[dict[str, str]]:
                    nonlocal base_msgs
                    if base_msgs is None:
                        base_msgs = _build_row_cleanup_messages(
                            row,
                            no_signature=no_signature,
                            include_param_regs=include_param_regs,
                            include_asm=include_asm,
                            drop_rodata=drop_rodata,
                            asm_only=asm_only,
                        )
                    return base_msgs

                # ---- Turn 1: Seeded / Cached / Live Async Sampling ----
                row_tok_t1 = 0
                row_tok_cegar = 0
                if seed_turn1_dir:
                    t1_texts = [seed_t1_map.get(tid, "")]
                    row_tok_t1 = int(round(seeded_tokens_t1 / max(n_total_rows, 1)))
                elif tid in cached_t1:
                    c_rec = cached_t1[tid]
                    t1_texts = [str(x) for x in c_rec["texts"][:needed_t1]]
                    row_tok_t1 = int(c_rec.get("gen_tokens", 0))
                    bf_add = int(c_rec.get("budget_forced", 0))
                    total_tokens_t1 += row_tok_t1
                    total_budget_forced += bf_add
                else:
                    prompt_ids = build_prompt_ids(
                        tokenizer,
                        _get_base_msgs(),
                        model_spec=spec,
                        reasoning_effort=reasoning_effort,
                        direct_mode=direct_mode,
                    )
                    if best_of_n > 1:
                        g_texts, g_tok, g_bf, g_fin, g_ok = await _sample_with_bf_async(
                            sampler,
                            prompt_ids,
                            tokenizer=tokenizer,
                            model_spec=spec,
                            num_samples=1,
                            max_tokens=max_tokens,
                            temperature=0.0,
                            direct_mode=direct_mode,
                            budget_forcing=budget_forcing,
                            bf_max_tokens=bf_max_tokens,
                            bf_close_tokens=bf_close_tokens,
                            sem=sem,
                            http_timeout=http_timeout,
                        )
                        d_texts, d_tok, d_bf, d_fin, d_ok = await _sample_with_bf_async(
                            sampler,
                            prompt_ids,
                            tokenizer=tokenizer,
                            model_spec=spec,
                            num_samples=best_of_n - 1,
                            max_tokens=max_tokens,
                            temperature=0.7,
                            direct_mode=direct_mode,
                            budget_forcing=budget_forcing,
                            bf_max_tokens=bf_max_tokens,
                            bf_close_tokens=bf_close_tokens,
                            sem=sem,
                            http_timeout=http_timeout,
                        )
                        t1_texts = [*g_texts, *d_texts]
                        row_tok_t1 = g_tok + d_tok
                        bf_add = g_bf + d_bf
                        fin_reasons = [*g_fin, *d_fin]
                        t1_ok = g_ok and d_ok
                    else:
                        temp = 0.0 if k == 1 else 0.7
                        t1_texts, row_tok_t1, bf_add, fin_reasons, t1_ok = await _sample_with_bf_async(
                            sampler,
                            prompt_ids,
                            tokenizer=tokenizer,
                            model_spec=spec,
                            num_samples=k,
                            max_tokens=max_tokens,
                            temperature=temp,
                            direct_mode=direct_mode,
                            budget_forcing=budget_forcing,
                            bf_max_tokens=bf_max_tokens,
                            bf_close_tokens=bf_close_tokens,
                            sem=sem,
                            http_timeout=http_timeout,
                        )

                    total_tokens_t1 += row_tok_t1
                    total_budget_forced += bf_add
                    if not t1_ok:
                        total_gen_errors += 1
                    elif gen_cache_path is not None:
                        _append_gen_cache(
                            gen_cache_path,
                            {
                                "task_id": tid,
                                "status": "ok",
                                "texts": t1_texts,
                                "gen_tokens": row_tok_t1,
                                "budget_forced": bf_add,
                                "finish_reasons": fin_reasons,
                                "model": spec.base_model,
                                "reasoning_effort": reasoning_effort,
                                "direct_mode": direct_mode,
                                "k": needed_t1,
                            },
                        )

                # ---- Optional Zero-Leakage Best-of-N + Strictly Non-Regressing Blind CEGAR ----
                cegar_repaired_flag = False
                cegar_repaired_turn = 1
                final_cands = t1_texts

                if use_blind_probe:
                    t1_probe_inputs = t1_texts if best_of_n > 1 else [t1_texts[0]]
                    p_list = await loop.run_in_executor(
                        pool,
                        functools.partial(
                            _cegar_blind_probe_batch_worker,
                            row,
                            t1_probe_inputs,
                            probe_seed,
                            no_signature=no_signature,
                            drop_rodata=drop_rodata,
                        ),
                    )
                    win_i, best_cand, win_p = _select_best_probe(t1_probe_inputs, p_list)
                    if best_of_n > 1 and win_i > 0:
                        total_best_of_n_non_greedy += 1
                    best_key = win_p["rank_key"]
                    best_perfect = bool(win_p["perfect"])
                    best_diag = str(win_p["diag"])
                    tried_greedy_anchor: tuple[str, str] | None = None

                    for turn in range(2, cegar_turns + 1):
                        if best_perfect:
                            break
                        diag = _enrich_cegar_diag(best_cand, best_diag, func_name=row.get("func_name"))
                        if not diag:
                            break

                        turn_direct = False if cegar_effort else direct_mode
                        turn_eff = cegar_effort if cegar_effort else reasoning_effort
                        turn_max_tok = cegar_max_tokens if cegar_max_tokens > 0 else max_tokens

                        rep_msgs = build_cegar_repair_messages(_get_base_msgs(), best_cand, diag)
                        rep_prompt_ids = build_prompt_ids(
                            tokenizer,
                            rep_msgs,
                            model_spec=spec,
                            reasoning_effort=turn_eff,
                            direct_mode=turn_direct,
                        )
                        anchor = (best_cand, diag)
                        is_stagnant = tried_greedy_anchor == anchor

                        rep_cands: list[str] = []
                        primary_temp = 0.5 if is_stagnant else 0.0
                        total_cegar_calls += 1
                        p_txts, p_tok, p_bf, _, _ = await _sample_with_bf_async(
                            sampler,
                            rep_prompt_ids,
                            tokenizer=tokenizer,
                            model_spec=spec,
                            num_samples=1,
                            max_tokens=turn_max_tok,
                            temperature=primary_temp,
                            direct_mode=turn_direct,
                            budget_forcing=budget_forcing,
                            bf_max_tokens=bf_max_tokens,
                            bf_close_tokens=bf_close_tokens,
                            sem=sem,
                            http_timeout=http_timeout,
                        )
                        row_tok_cegar += p_tok
                        total_tokens_cegar += p_tok
                        total_budget_forced += p_bf
                        if not is_stagnant:
                            tried_greedy_anchor = anchor
                        rep_cands.append(p_txts[0])

                        if cegar_branch_k > 1:
                            n_extra = cegar_branch_k - 1
                            total_cegar_calls += n_extra
                            b_txts, b_tok, b_bf, _, _ = await _sample_with_bf_async(
                                sampler,
                                rep_prompt_ids,
                                tokenizer=tokenizer,
                                model_spec=spec,
                                num_samples=n_extra,
                                max_tokens=turn_max_tok,
                                temperature=0.5,
                                direct_mode=turn_direct,
                                budget_forcing=budget_forcing,
                                bf_max_tokens=bf_max_tokens,
                                bf_close_tokens=bf_close_tokens,
                                sem=sem,
                                http_timeout=http_timeout,
                            )
                            row_tok_cegar += b_tok
                            total_tokens_cegar += b_tok
                            total_budget_forced += b_bf
                            rep_cands.extend(b_txts)

                        rep_p_list = await loop.run_in_executor(
                            pool,
                            functools.partial(
                                _cegar_blind_probe_batch_worker,
                                row,
                                rep_cands,
                                probe_seed,
                                no_signature=no_signature,
                                drop_rodata=drop_rodata,
                            ),
                        )
                        _, rep_win_txt, rep_win_p = _select_best_probe(rep_cands, rep_p_list)
                        if rep_win_p["rank_key"] > best_key:
                            was_perfect = best_perfect
                            best_cand = rep_win_txt
                            best_key = rep_win_p["rank_key"]
                            best_perfect = bool(rep_win_p["perfect"])
                            best_diag = str(rep_win_p["diag"])
                            cegar_repaired_flag = True
                            cegar_repaired_turn = turn
                            if best_perfect and not was_perfect:
                                total_cegar_newly_matched += 1

                    if k > 1:
                        extras = [t for t in t1_texts if t != best_cand][: k - 1]
                        final_cands = [best_cand, *extras]
                    else:
                        final_cands = [best_cand]

                # ---- Overlapped Local CPU Verification (Untouched Held-Out Eval Oracle) ----
                rec = await loop.run_in_executor(
                    pool,
                    functools.partial(
                        _eval_one_row_worker,
                        row,
                        final_cands,
                        is_raw_ghidra=False,
                        seed=seed,
                    ),
                )
                if cegar_repaired_flag:
                    rec["cegar_repaired"] = True
                    rec["cegar_turn"] = cegar_repaired_turn
                rec_by_idx[idx] = rec
                tok_by_idx[idx] = row_tok_t1 + row_tok_cegar
                _maybe_log_progress()

            await asyncio.gather(*(_process_one_row(i) for i in range(n_total_rows)))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=True)

    records = [rec_by_idx[i] for i in range(n_total_rows)]
    summary = summarize_results(records, split_name)
    avg_tok = round((total_tokens_t1 + total_tokens_cegar) / max(n_total_rows, 1), 1)
    summary["wall_s"] = round(time.perf_counter() - t0, 1)
    summary["model"] = spec.base_model
    summary["model_name"] = spec.name
    summary["reasoning_effort"] = reasoning_effort
    summary["direct_mode"] = direct_mode
    summary["init_state"] = init_state
    summary["sampler_path"] = sampler_path
    summary["training_tier"] = training_tier
    summary["budget_forcing"] = budget_forcing
    summary["bf_max_tokens"] = bf_max_tokens
    summary["max_tokens"] = max_tokens
    summary["k"] = k
    summary["shard_idx"] = shard_idx
    summary["num_shards"] = num_shards
    summary["best_of_n"] = best_of_n
    summary["cegar_turns"] = cegar_turns
    summary["cegar_branch_k"] = cegar_branch_k
    summary["no_signature"] = no_signature
    summary["include_param_regs"] = include_param_regs
    summary["include_asm"] = include_asm
    summary["drop_rodata"] = drop_rodata
    summary["asm_only"] = asm_only
    summary["total_tokens_t1"] = total_tokens_t1
    summary["total_tokens_cegar"] = total_tokens_cegar
    summary["avg_gen_tokens"] = avg_tok
    summary["mean_tokens_per_row"] = avg_tok
    summary["cegar_calls"] = total_cegar_calls
    summary["cegar_repaired"] = sum(1 for r in records if r.get("cegar_repaired"))
    summary["cegar_newly_matched"] = total_cegar_newly_matched
    summary["best_of_n_non_greedy_picked"] = total_best_of_n_non_greedy
    summary["budget_forced_count"] = total_budget_forced
    summary["gen_errors"] = total_gen_errors
    print(json.dumps(summary, indent=2), flush=True)
    return summary, records


def evaluate_split_fireworks(
    split_name: str,
    jsonl_path: Path | str,
    *,
    sampler: Any,
    tokenizer: Any,
    model_spec: ModelSpec | str = "glm-5p3-flash",
    reasoning_effort: str = "low",
    direct_mode: bool = False,
    budget_forcing: bool = True,
    bf_max_tokens: int = 1600,
    k: int = 1,
    max_tokens: int = 6144,
    best_of_n: int = 1,
    cegar_turns: int = 1,
    cegar_branch_k: int = 1,
    cegar_effort: str = "",
    cegar_max_tokens: int = 0,
    no_signature: bool = False,
    include_param_regs: bool = True,
    include_asm: bool = False,
    drop_rodata: bool = False,
    asm_only: bool = False,
    max_rows: int = 0,
    workers: int = 4,
    max_inflight: int = 24,
    http_timeout: float = 600.0,
    shard_idx: int = 0,
    num_shards: int = 1,
    out_dir: Path | str | None = None,
    no_cache: bool = False,
    seed_turn1_dir: str = "",
    init_state: str = "",
    sampler_path: str = "",
    training_tier: str = "free",
    seed: int = 2026,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Synchronous entry point for evaluating one split on an open Fireworks sampler."""
    return asyncio.run(
        evaluate_split_fireworks_async(
            split_name,
            jsonl_path,
            sampler=sampler,
            tokenizer=tokenizer,
            model_spec=model_spec,
            reasoning_effort=reasoning_effort,
            direct_mode=direct_mode,
            budget_forcing=budget_forcing,
            bf_max_tokens=bf_max_tokens,
            k=k,
            max_tokens=max_tokens,
            best_of_n=best_of_n,
            cegar_turns=cegar_turns,
            cegar_branch_k=cegar_branch_k,
            cegar_effort=cegar_effort,
            cegar_max_tokens=cegar_max_tokens,
            no_signature=no_signature,
            include_param_regs=include_param_regs,
            include_asm=include_asm,
            drop_rodata=drop_rodata,
            asm_only=asm_only,
            max_rows=max_rows,
            workers=workers,
            max_inflight=max_inflight,
            http_timeout=http_timeout,
            shard_idx=shard_idx,
            num_shards=num_shards,
            out_dir=out_dir,
            no_cache=no_cache,
            seed_turn1_dir=seed_turn1_dir,
            init_state=init_state,
            sampler_path=sampler_path,
            training_tier=training_tier,
            seed=seed,
        )
    )


def _any_split_needs_live_sampling(
    split_paths: list[tuple[str, Path]],
    *,
    out_dir: Path,
    no_cache: bool,
    cegar_turns: int,
    best_of_n: int,
    k: int,
    max_rows: int,
    shard_idx: int,
    num_shards: int,
    seed_turn1_dir: str,
) -> bool:
    if not split_paths:
        return False
    if cegar_turns >= 2:
        return True
    if seed_turn1_dir:
        return False
    if no_cache:
        return True
    needed_t1 = best_of_n if best_of_n > 1 else k
    for sp_name, p in split_paths:
        rows = _select_sharded_rows(p, max_rows=max_rows, shard_idx=shard_idx, num_shards=num_shards)
        cached = _load_gen_cache(out_dir / f"{sp_name}_gens.jsonl", min_k=needed_t1)
        if any(str(r["task_id"]) not in cached for r in rows):
            return True
    return False


def build_arg_parser(repo_root: Path | None = None) -> argparse.ArgumentParser:
    root = repo_root or Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(
        description="Evaluate Rosetta benchmarks on Fireworks Serverless Training ($0 free tier by default)."
    )
    ap.add_argument("--tag", type=str, required=True, help="Output directory tag under runs/evals/")
    ap.add_argument(
        "--model",
        type=str,
        default="glm-5p3-flash",
        help="Fireworks model shorthand or full ID (glm-5p3-flash, inkling-2-small)",
    )
    ap.add_argument(
        "--reasoning_effort",
        type=str,
        default="low",
        choices=["low", "medium", "high", "max"],
        help="Reasoning effort level (GLM 5.3 Flash: low|high|max; Inkling 2 Small: low|medium|high)",
    )
    ap.add_argument(
        "--direct_mode",
        action="store_true",
        help="Skip thinking via </think> prefill",
    )
    ap.add_argument(
        "--budget_forcing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Force </think> closure when thinking exceeds max_tokens (default: True)",
    )
    ap.add_argument(
        "--no_budget_forcing",
        action="store_true",
        help="Disable thinking budget forcing",
    )
    ap.add_argument("--bf_max_tokens", type=int, default=1600, help="Max tokens for budget-forced final C continuation")
    ap.add_argument("--max_tokens", type=int, default=6144, help="Max generation tokens per Turn-1 sample")
    ap.add_argument("--k", type=int, default=1, help="Samples per row (k=1 greedy temp=0.0; k>1 pass@k temp=0.7)")

    # Fireworks session / checkpoint options
    ap.add_argument(
        "--training_tier",
        type=str,
        default="free",
        help="Fireworks serverless training tier (default: free for $0 sampling)",
    )
    ap.add_argument(
        "--init_state",
        type=str,
        default="",
        help="Resume checkpoint state <account>/<run-id>/<ckpt> inside free training session for $0 eval",
    )
    ap.add_argument(
        "--sampler_path",
        type=str,
        default="",
        help="Standalone sampler checkpoint <account>/<run-id>/<ckpt> (bills per token; prefer --init_state)",
    )
    ap.add_argument("--lora_rank", type=int, default=32, help="LoRA rank when opening fresh step-0 free session")
    ap.add_argument("--lora_alpha", type=int, default=64, help="LoRA alpha when opening fresh step-0 free session")
    ap.add_argument(
        "--keep_session",
        action="store_true",
        help="Do not delete the Fireworks serverless training session on exit",
    )

    # Best-of-N & Blind Multi-Turn CEGAR
    ap.add_argument("--best_of_n", type=int, default=1, help="Turn-1 Zero-Leakage Best-of-N (1 greedy + N-1 temp=0.7)")
    ap.add_argument("--cegar_turns", type=int, default=1, help="1=single-turn, 2..3=Strictly Non-Regressing Blind CEGAR")
    ap.add_argument("--cegar_branch_k", type=int, default=1, help="Repair candidates per CEGAR turn >= 2")
    ap.add_argument(
        "--cegar_effort",
        type=str,
        default="",
        choices=["", "low", "medium", "high", "max"],
        help="Optional reasoning_effort override for CEGAR Turn 2+ (enables thinking on repair turns)",
    )
    ap.add_argument(
        "--cegar_max_tokens",
        type=int,
        default=0,
        help="Optional max_tokens override for CEGAR Turn 2+ (0 = reuse --max_tokens)",
    )
    ap.add_argument(
        "--seed_turn1_dir",
        type=str,
        default="",
        help="Optional existing eval dir to seed Turn-1 blind candidates for CEGAR",
    )

    # Benchmark & prompt feature flags (parity with eval_suite.py)
    ap.add_argument(
        "--splits",
        type=str,
        default="humaneval,mbpp,github2025,exebench_test,zerocontam,crash_parity",
        help="Comma-separated benchmark splits (includes dev_rl_v4)",
    )
    ap.add_argument("--max_rows", "--limit", dest="max_rows", type=int, default=0, help="0 = full split")
    ap.add_argument("--no_signature", action="store_true", help="Omit target C signature from prompt (Tracks A/B)")
    ap.add_argument(
        "--include_param_regs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include binary ABI param_regs when present (default: True)",
    )
    ap.add_argument("--no_param_regs", action="store_true", help="Disable binary ABI param_regs (ablation)")
    ap.add_argument("--include_asm", action="store_true", help="Include stripped disassembly snippet (`asm`) in prompt")
    ap.add_argument(
        "--use_binary_features",
        action="store_true",
        help="Shorthand enabling `include_asm` alongside rodata/stack_layout/param_regs",
    )
    ap.add_argument("--drop_rodata", action="store_true", help="Omit `.rodata` constants from prompt and blind probe")
    ap.add_argument("--asm_only", action="store_true", help="Pure asm->C mode (omit Ghidra pseudo-C, param_regs, stack)")

    # Concurrency, caching, sharding, and paths
    ap.add_argument("--workers", type=int, default=4, help="Local ProcessPoolExecutor workers for C verification")
    ap.add_argument("--max_inflight", type=int, default=24, help="Max concurrent async Fireworks sampling requests")
    ap.add_argument("--http_timeout", type=float, default=600.0, help="Per-request HTTP timeout in seconds")
    ap.add_argument("--no_cache", action="store_true", help="Disable incremental <split>_gens.jsonl generation cache")
    ap.add_argument("--shard_idx", type=int, default=0, help="0-indexed shard ID for parallel sharded evaluation")
    ap.add_argument("--num_shards", type=int, default=1, help="Total number of shards (1 = unsharded)")
    ap.add_argument("--ds_dir", type=str, default=str(root / "datasets_built"))
    ap.add_argument("--out_dir", type=str, default=str(root / "runs/evals"))
    return ap


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = build_arg_parser(repo_root)
    args = ap.parse_args()

    if args.num_shards < 1:
        raise ValueError(f"--num_shards must be >= 1, got {args.num_shards}")
    if not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"--shard_idx must satisfy 0 <= shard_idx < num_shards, got {args.shard_idx} vs {args.num_shards}")
    if args.init_state.strip() and args.sampler_path.strip():
        raise ValueError("--init_state and --sampler_path are mutually exclusive.")

    spec = resolve_model_spec(args.model)
    if args.reasoning_effort not in spec.valid_efforts:
        raise ValueError(
            f"--reasoning_effort '{args.reasoning_effort}' is invalid for {spec.name}. "
            f"Choose from: {spec.valid_efforts}"
        )
    if args.cegar_effort and args.cegar_effort not in spec.valid_efforts:
        raise ValueError(
            f"--cegar_effort '{args.cegar_effort}' is invalid for {spec.name}. "
            f"Choose from: {spec.valid_efforts}"
        )

    include_param_regs = bool(args.include_param_regs and not args.no_param_regs)
    include_asm = bool(args.include_asm or args.use_binary_features)
    budget_forcing = bool(args.budget_forcing and not args.no_budget_forcing)

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = Path(args.ds_dir)
    split_map = {name: ds_dir / Path(rel_path).name for name, rel_path in FIREWORKS_BENCH_FILES.items()}

    requested_splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    split_paths: list[tuple[str, Path]] = []
    for sp_name in requested_splits:
        if sp_name not in split_map:
            raise ValueError(f"Unknown split '{sp_name}'. Available splits: {sorted(split_map.keys())}")
        p = split_map[sp_name]
        if not p.exists():
            print(f"Skipping missing split {p}", flush=True)
            continue
        split_paths.append((sp_name, p))

    summary_path = out_dir / "summary.json"
    all_summaries: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {
            "tag": args.tag,
            "model": spec.base_model,
            "model_name": spec.name,
            "reasoning_effort": args.reasoning_effort,
            "direct_mode": args.direct_mode,
            "init_state": args.init_state.strip(),
            "sampler_path": args.sampler_path.strip(),
            "training_tier": args.training_tier,
            "shard_idx": args.shard_idx,
            "num_shards": args.num_shards,
            "args": vars(args),
            "splits": {},
        }
    )
    all_summaries["model"] = spec.base_model
    all_summaries["model_name"] = spec.name
    all_summaries["reasoning_effort"] = args.reasoning_effort
    all_summaries["direct_mode"] = args.direct_mode
    all_summaries["init_state"] = args.init_state.strip()
    all_summaries["sampler_path"] = args.sampler_path.strip()
    all_summaries["training_tier"] = args.training_tier
    all_summaries["shard_idx"] = args.shard_idx
    all_summaries["num_shards"] = args.num_shards

    needs_live = _any_split_needs_live_sampling(
        split_paths,
        out_dir=out_dir,
        no_cache=args.no_cache,
        cegar_turns=args.cegar_turns,
        best_of_n=args.best_of_n,
        k=args.k,
        max_rows=args.max_rows,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        seed_turn1_dir=args.seed_turn1_dir,
    )

    async def _run_all_splits_async(sampler: Any, tokenizer: Any) -> None:
        for sp_name, p in split_paths:
            summary, recs = await evaluate_split_fireworks_async(
                sp_name,
                p,
                sampler=sampler,
                tokenizer=tokenizer,
                model_spec=spec,
                reasoning_effort=args.reasoning_effort,
                direct_mode=args.direct_mode,
                budget_forcing=budget_forcing,
                bf_max_tokens=args.bf_max_tokens,
                k=args.k,
                max_tokens=args.max_tokens,
                best_of_n=args.best_of_n,
                cegar_turns=args.cegar_turns,
                cegar_branch_k=args.cegar_branch_k,
                cegar_effort=args.cegar_effort,
                cegar_max_tokens=args.cegar_max_tokens,
                no_signature=args.no_signature,
                include_param_regs=include_param_regs,
                include_asm=include_asm,
                drop_rodata=args.drop_rodata,
                asm_only=args.asm_only,
                max_rows=args.max_rows,
                workers=args.workers,
                max_inflight=args.max_inflight,
                http_timeout=args.http_timeout,
                shard_idx=args.shard_idx,
                num_shards=args.num_shards,
                out_dir=out_dir,
                no_cache=args.no_cache,
                seed_turn1_dir=args.seed_turn1_dir,
                init_state=args.init_state.strip(),
                sampler_path=args.sampler_path.strip(),
                training_tier=args.training_tier,
            )
            all_summaries["splits"][sp_name] = summary
            with (out_dir / f"{sp_name}_records.jsonl").open("w", encoding="utf-8") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")

    def _run_all_splits(sampler: Any, tokenizer: Any) -> None:
        # Keep all splits inside a single asyncio event loop so FixedConcurrencyController's
        # asyncio.Semaphore stays bound to one loop across multi-split runs.
        asyncio.run(_run_all_splits_async(sampler, tokenizer))

    if not needs_live:
        print(
            "[fw_eval] All requested rows are already cached or seeded (no live Fireworks sampling needed).",
            flush=True,
        )
        _run_all_splits(sampler=None, tokenizer=None)
    elif args.sampler_path.strip():
        if args.training_tier == "free":
            raise ValueError(
                "Refusing standalone --sampler_path when --training_tier=free (standalone sampling bills per token). "
                "Use --init_state <account>/<run-id>/<ckpt> inside a free session for $0 evaluation, or pass --training_tier paid."
            )
        print(
            "[WARN] Standalone --sampler_path bills per token!",
            flush=True,
        )
        api_key = ensure_fireworks_key()
        tokenizer = load_hf_tokenizer(spec.hf_tokenizer_id)
        service = sdk.FiretitanServiceClient(api_key=api_key, base_url=SERVERLESS_BASE_URL)
        sampler = None
        try:
            sampler = service.create_sampling_client(
                model_path=args.sampler_path.strip(),
                tokenizer=tokenizer,
                **build_concurrency_kwargs(args.max_inflight),
            )
            _run_all_splits(sampler=sampler, tokenizer=tokenizer)
        finally:
            if sampler is not None:
                try:
                    sampler.close()
                except Exception:
                    pass
            try:
                service.close()
            except Exception:
                pass
    else:
        tokenizer = load_hf_tokenizer(spec.hf_tokenizer_id)
        with FireworksServerlessSession(
            base_model=spec.base_model,
            tokenizer=tokenizer,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            training_tier=args.training_tier,
            init_state=args.init_state.strip(),
            with_optimizer=False,
            keep_session=args.keep_session,
            max_concurrency=args.max_inflight,
        ) as session:
            sampler, _ = session.publish_sampler("eval0")
            _run_all_splits(sampler=sampler, tokenizer=tokenizer)

    print(f"\nSaved full evaluation summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()

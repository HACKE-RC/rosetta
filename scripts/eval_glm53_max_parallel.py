#!/usr/bin/env python3
"""Max-Parallel Single-Session 9-Benchmark Rosetta Evaluator on Fireworks Free Tier ($0).

Evaluates all 9 Rosetta benchmarks concurrently (`asyncio.gather`) inside ONE `$0`
free-tier `FireworksServerlessSession` (`training_tier="free"`, `lora_rank=32`,
`lora_alpha=32`, `with_optimizer=False`), sharing a single global `asyncio.Semaphore`
(`--max_inflight 64`) and a single `ProcessPoolExecutor` (`--workers 16`) across all
2,137 rows simultaneously:

  - OOD-454 (`454` rows, `include_asm=False`):
      `realworld_cve` (96), `zerocontam` (118), `crash_parity` (60), `arm64_cross_isa` (180)
  - Track B (`656` rows, `include_asm=True`):
      `humaneval_track_b` (656)
  - Remaining 8-Bench (`1,027` rows, `include_asm=False`):
      `humaneval_fullabi` (656), `mbpp` (200), `github2025` (41), `exebench_test` (130)

Hard $0 & Live-Session Safety Guarantees:
  1. Enforces `training_tier == "free"` and `FIREWORKS_TRAINING_TIER=free` (unless
     `--allow_paid` is explicitly passed); refuses standalone `--sampler_path`.
  2. Never touches, terminates, or interferes with any pre-existing active training
     session on the account (e.g., `bb_v23_fw_free`).
  3. Supports `--auto_wait_free_slot` (`--poll_seconds 45`): cleanly polls REST
     `list_training_sessions()` while another run holds the 1-active-free-session slot
     and launches the instant the slot becomes free.
  4. Resumable & crash-safe: writes incremental `<split>_gens.jsonl` per completed row
     and updates `<out_dir>/summary.json` (plus aggregated `aggregates.ood_454`,
     `aggregates.eight_bench_1481`, and `aggregates.track_b_656`) as each split finishes.
     If a Fireworks free session expires mid-eval, `--max_session_restarts` re-opens a
     fresh session and resumes from `<split>_gens.jsonl` with zero lost rows.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fireworks.training import sdk
from fireworks.training.sdk.errors import FreeTierError

from eval.eval_fireworks import (
    FIREWORKS_BENCH_FILES,
    _append_gen_cache,
    _load_gen_cache,
    _select_sharded_rows,
)
from eval.eval_suite import (
    _build_row_cleanup_messages,
    _eval_one_row_worker,
    summarize_results,
)
from train.fireworks_utils import (
    FireworksServerlessSession,
    ModelSpec,
    build_prompt_ids,
    decode_completion_tokens,
    ensure_fireworks_key,
    get_account_id,
    list_training_sessions,
    load_hf_tokenizer,
    make_bf_close_tokens,
    resolve_model_spec,
    sample_prompt_async,
    strip_trailing_stop_tokens,
)

DEFAULT_ROSETTA_S90_STATE = "rcx86/run-d7f2bc8e17184515b7b2f1470ec8a95e/st-best-s0030"

OOD_454_SPLITS: tuple[str, ...] = (
    "realworld_cve",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
)
EIGHT_BENCH_REST_SPLITS: tuple[str, ...] = (
    "humaneval_fullabi",
    "mbpp",
    "github2025",
    "exebench_test",
)
TRACK_B_SPLITS: tuple[str, ...] = ("humaneval_track_b",)
ALL_NINE_SPLITS: tuple[str, ...] = (
    *OOD_454_SPLITS,
    *TRACK_B_SPLITS,
    *EIGHT_BENCH_REST_SPLITS,
)
EIGHT_BENCH_ALL_SPLITS: tuple[str, ...] = (
    *OOD_454_SPLITS,
    *EIGHT_BENCH_REST_SPLITS,
)


@dataclass(frozen=True)
class SplitJobSpec:
    name: str
    jsonl_path: Path
    no_signature: bool
    include_param_regs: bool
    include_asm: bool
    drop_rodata: bool = False
    asm_only: bool = False


def assert_strict_free_tier(training_tier: str, *, allow_paid: bool = False) -> str:
    tier = str(training_tier or "").strip().lower()
    if not allow_paid and tier != "free":
        raise ValueError(
            f"Refusing non-free training_tier={training_tier!r} ($0 safety guard). "
            "Pass --allow_paid explicitly only if paid usage is intended."
        )
    return tier


def build_nine_benchmark_plan(
    ds_dir: Path,
    *,
    splits_csv: str = "",
    no_signature: bool = True,
    include_param_regs: bool = True,
    track_b_include_asm: bool = True,
    other_include_asm: bool = False,
    drop_rodata: bool = False,
    asm_only: bool = False,
) -> list[SplitJobSpec]:
    """Build per-split evaluation specs with Track B automatically receiving `include_asm=True`."""
    names = (
        [s.strip() for s in splits_csv.split(",") if s.strip()]
        if splits_csv.strip()
        else list(ALL_NINE_SPLITS)
    )
    plan: list[SplitJobSpec] = []
    for name in names:
        if name not in FIREWORKS_BENCH_FILES:
            raise ValueError(
                f"Unknown split {name!r}. Valid splits: {sorted(FIREWORKS_BENCH_FILES.keys())}"
            )
        p = ds_dir / Path(FIREWORKS_BENCH_FILES[name]).name
        if not p.exists():
            raise FileNotFoundError(f"Missing split dataset file: {p}")
        inc_asm = track_b_include_asm if name == "humaneval_track_b" else other_include_asm
        plan.append(
            SplitJobSpec(
                name=name,
                jsonl_path=p,
                no_signature=bool(no_signature),
                include_param_regs=bool(include_param_regs),
                include_asm=bool(inc_asm),
                drop_rodata=bool(drop_rodata),
                asm_only=bool(asm_only),
            )
        )
    return plan


def find_active_model_sessions(
    sessions: list[dict[str, Any]],
    base_model: str,
) -> list[dict[str, str]]:
    """Return active Fireworks training sessions holding the free-tier slot for `base_model`."""
    terminal_states = {"DELETED", "DELETING", "FAILED", "EXPIRED", "CANCELLED"}
    target_tail = base_model.strip().split("/")[-1]
    active: list[dict[str, str]] = []
    for s in sessions:
        state = str(s.get("state") or "").upper()
        if state in terminal_states or state == "TRAINING_SESSION_STATE_UNSPECIFIED":
            continue
        bm = str(s.get("baseModel") or s.get("base_model") or "").strip()
        if bm and not (bm == base_model or bm.endswith("/" + target_tail) or bm == target_tail):
            continue
        active.append(
            {
                "name": str(s.get("name") or ""),
                "state": state,
                "baseModel": bm,
                "createTime": str(s.get("createTime") or ""),
            }
        )
    return active


def wait_for_free_session_slot(
    api_key: str,
    *,
    base_model: str,
    poll_seconds: float = 45.0,
    max_wait_seconds: float = 0.0,
    sleep_fn: Any = time.sleep,
) -> str:
    """Read-only poll until `0` active sessions hold `base_model` (NEVER deletes foreign sessions!)."""
    acct = get_account_id(api_key)
    t0 = time.monotonic()
    attempt = 0
    while True:
        attempt += 1
        try:
            sessions = list_training_sessions(api_key, acct)
            active = find_active_model_sessions(sessions, base_model)
        except Exception as e:
            print(
                f"[slot_wait] poll #{attempt}: transient control-plane error "
                f"({type(e).__name__}: {str(e)[:140]}); retrying in {poll_seconds:.0f}s...",
                flush=True,
            )
            sleep_fn(poll_seconds)
            continue

        if not active:
            elapsed = time.monotonic() - t0
            print(
                f"[slot_wait] Free session slot OPEN on account={acct} for {base_model} "
                f"(waited {elapsed:.1f}s across {attempt} check(s)).",
                flush=True,
            )
            return acct

        elapsed = time.monotonic() - t0
        if max_wait_seconds > 0 and elapsed >= max_wait_seconds:
            raise TimeoutError(
                f"Timed out after {elapsed:.1f}s waiting for free Fireworks session slot; "
                f"still active: {active}"
            )
        holders = ", ".join(f"{a['name'].split('/')[-1]}({a['state']})" for a in active)
        if attempt == 1 or attempt % 4 == 0:
            print(
                f"[slot_wait] {time.strftime('%Y-%m-%d %H:%M:%S')} elapsed={elapsed/60.0:.1f}m | "
                f"1-run free slot busy on {acct}: [{holders}] (read-only wait, sleeping {poll_seconds:.0f}s)...",
                flush=True,
            )
        sleep_fn(poll_seconds)


def compute_rosetta_aggregates(split_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute weighted headline aggregates (`ood_454`, `eight_bench_1481`, `track_b_656`)."""
    out: dict[str, Any] = {}

    def _agg_group(group_splits: tuple[str, ...]) -> dict[str, Any] | None:
        if not all(sp in split_summaries for sp in group_splits):
            return None
        tot_rows = 0
        tot_fuzz = 0
        tot_fuzz_matched = 0.0
        tot_fuzz_build = 0.0
        tot_ship = 0
        tot_ship_exe = 0.0
        tot_ship_com = 0.0
        tot_crash_p = 0
        tot_crash_kept = 0.0
        tot_tok = 0
        tot_bf = 0
        tot_err = 0
        for sp in group_splits:
            s = split_summaries[sp]
            n_r = int(s.get("n_total") or 0)
            n_f = int(s.get("n_fuzz") or 0)
            n_s = int(s.get("n_shipped") or 0)
            n_cp = int(s.get("n_crash_parity") or 0)
            tot_rows += n_r
            tot_fuzz += n_f
            if n_f > 0 and s.get("fuzz_matched_pct") is not None:
                tot_fuzz_matched += (float(s["fuzz_matched_pct"]) / 100.0) * n_f
            if n_f > 0 and s.get("fuzz_build_pct") is not None:
                tot_fuzz_build += (float(s["fuzz_build_pct"]) / 100.0) * n_f
            tot_ship += n_s
            if n_s > 0 and s.get("ship_re_exe_pct") is not None:
                tot_ship_exe += (float(s["ship_re_exe_pct"]) / 100.0) * n_s
            if n_s > 0 and s.get("ship_re_com_pct") is not None:
                tot_ship_com += (float(s["ship_re_com_pct"]) / 100.0) * n_s
            tot_crash_p += n_cp
            if n_cp > 0 and s.get("crash_parity_pct") is not None:
                tot_crash_kept += (float(s["crash_parity_pct"]) / 100.0) * n_cp
            tot_tok += int(s.get("total_tokens_t1") or 0) + int(s.get("total_tokens_cegar") or 0)
            tot_bf += int(s.get("budget_forced_count") or 0)
            tot_err += int(s.get("gen_errors") or 0)

        return {
            "splits": list(group_splits),
            "n_total": tot_rows,
            "n_fuzz": tot_fuzz,
            "fuzz_matched_count": int(round(tot_fuzz_matched)),
            "fuzz_matched_pct": round(100.0 * tot_fuzz_matched / max(tot_fuzz, 1), 2) if tot_fuzz else None,
            "fuzz_build_pct": round(100.0 * tot_fuzz_build / max(tot_fuzz, 1), 2) if tot_fuzz else None,
            "n_shipped": tot_ship,
            "ship_re_exe_count": int(round(tot_ship_exe)) if tot_ship else None,
            "ship_re_exe_pct": round(100.0 * tot_ship_exe / tot_ship, 2) if tot_ship else None,
            "ship_re_com_pct": round(100.0 * tot_ship_com / tot_ship, 2) if tot_ship else None,
            "n_crash_parity": tot_crash_p,
            "crash_parity_kept_count": int(round(tot_crash_kept)) if tot_crash_p else None,
            "crash_parity_pct": round(100.0 * tot_crash_kept / tot_crash_p, 2) if tot_crash_p else None,
            "avg_gen_tokens": round(tot_tok / max(tot_rows, 1), 1),
            "budget_forced_count": tot_bf,
            "gen_errors": tot_err,
        }

    ood = _agg_group(OOD_454_SPLITS)
    if ood is not None:
        out["ood_454"] = ood
    eb = _agg_group(EIGHT_BENCH_ALL_SPLITS)
    if eb is not None:
        out["eight_bench_1481"] = eb
    tb = _agg_group(TRACK_B_SPLITS)
    if tb is not None:
        out["track_b_656"] = tb
    return out


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


async def _sample_row_with_bf_async(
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
    sample_retries: int,
) -> tuple[list[str], int, int, list[str], bool]:
    avail_max = max(1, min(int(max_tokens), model_spec.max_seq_len - len(prompt_ids) - 16))
    # CRITICAL: Hold ONE single semaphore lease across BOTH pass-1 AND any pass-2 BF
    # continuation so a truncated row NEVER releases `sem` and gets pushed to the back
    # of a 1,900-task FIFO queue while holding 24k tokens in RAM!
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
            retries=sample_retries,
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
                        retries=sample_retries,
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


async def evaluate_all_splits_parallel_async(
    plan: list[SplitJobSpec],
    *,
    sampler: Any,
    tokenizer: Any,
    model_spec: ModelSpec,
    reasoning_effort: str,
    direct_mode: bool,
    budget_forcing: bool,
    bf_max_tokens: int,
    max_tokens: int,
    k: int,
    max_rows: int,
    max_inflight: int,
    workers: int,
    http_timeout: float,
    sample_retries: int,
    out_dir: Path,
    no_cache: bool,
    init_state: str,
    training_tier: str,
    summary_doc: dict[str, Any],
    summary_path: Path,
    seed: int = 2026,
) -> dict[str, dict[str, Any]]:
    """Evaluate ALL requested splits concurrently sharing ONE `Semaphore` and ONE `ProcessPoolExecutor`."""
    loop = asyncio.get_running_loop()
    shared_sem = asyncio.Semaphore(max(1, int(max_inflight)))
    bf_close_tokens = (
        make_bf_close_tokens(tokenizer, model_spec)
        if (budget_forcing and tokenizer is not None)
        else []
    )
    summary_lock = threading.Lock()
    global_t0 = time.perf_counter()

    # Global progress counters across all 2,137 rows
    split_Rows: dict[str, list[dict[str, Any]]] = {}
    for spec_job in plan:
        split_Rows[spec_job.name] = _select_sharded_rows(spec_job.jsonl_path, max_rows=max_rows)
    grand_total_rows = sum(len(v) for v in split_Rows.values())
    grand_done_rows = 0

    shared_pool = ProcessPoolExecutor(max_workers=max(1, int(workers)))
    try:
        # Prepare per-split state first so we can dispatch cached rows immediately and
        # priority-tier uncached live HTTP requests (OOD-454 -> Track B -> 8-Bench rest)
        # in round-robin order within each tier (eliminating asyncio FIFO semaphore starvation!).
        split_ctx: dict[str, dict[str, Any]] = {}
        for job in plan:
            rows = split_Rows[job.name]
            n_rows = len(rows)
            gen_cache_path = None if no_cache else (out_dir / f"{job.name}_gens.jsonl")
            cached_t1 = _load_gen_cache(gen_cache_path, min_k=k) if gen_cache_path else {}
            print(
                f"[start {job.name:<18}] rows={n_rows:4d} cached={len(cached_t1):4d} "
                f"effort={reasoning_effort} max_tok={max_tokens} asm={job.include_asm} no_sig={job.no_signature}",
                flush=True,
            )
            split_ctx[job.name] = {
                "job": job,
                "rows": rows,
                "n_rows": n_rows,
                "gen_cache_path": gen_cache_path,
                "cached_t1": cached_t1,
                "cache_write_lock": threading.Lock(),
                "t_sp": time.perf_counter(),
                "rec_by_idx": {},
                "tok_by_idx": {},
                "tot_tok_t1": 0,
                "tot_bf": 0,
                "tot_err": 0,
                "last_log": 0,
                "log_step": 8 if n_rows <= 64 else (16 if n_rows <= 200 else 32),
                "finalized": False,
            }

        def _finalize_split_if_complete(sp_name: str) -> None:
            ctx = split_ctx[sp_name]
            if ctx["finalized"] or len(ctx["rec_by_idx"]) < ctx["n_rows"]:
                return
            ctx["finalized"] = True
            job: SplitJobSpec = ctx["job"]
            n_rows: int = ctx["n_rows"]
            rec_by_idx: dict[int, dict[str, Any]] = ctx["rec_by_idx"]
            records = [rec_by_idx[i] for i in range(n_rows)]
            summary = summarize_results(records, job.name)
            tot_tok_t1 = int(ctx["tot_tok_t1"])
            tot_bf = int(ctx["tot_bf"])
            tot_err = int(ctx["tot_err"])
            avg_tok = round(tot_tok_t1 / max(n_rows, 1), 1)
            summary.update(
                {
                    "wall_s": round(time.perf_counter() - float(ctx["t_sp"]), 1),
                    "model": model_spec.base_model,
                    "model_name": model_spec.name,
                    "reasoning_effort": reasoning_effort,
                    "direct_mode": direct_mode,
                    "init_state": init_state,
                    "sampler_path": "",
                    "training_tier": training_tier,
                    "budget_forcing": budget_forcing,
                    "bf_max_tokens": bf_max_tokens,
                    "max_tokens": max_tokens,
                    "k": k,
                    "no_signature": job.no_signature,
                    "include_param_regs": job.include_param_regs,
                    "include_asm": job.include_asm,
                    "drop_rodata": job.drop_rodata,
                    "asm_only": job.asm_only,
                    "total_tokens_t1": tot_tok_t1,
                    "total_tokens_cegar": 0,
                    "avg_gen_tokens": avg_tok,
                    "mean_tokens_per_row": avg_tok,
                    "budget_forced_count": tot_bf,
                    "gen_errors": tot_err,
                }
            )
            rec_path = out_dir / f"{job.name}_records.jsonl"
            with rec_path.open("w", encoding="utf-8") as rf:
                for r in records:
                    rf.write(json.dumps(r) + "\n")

            with summary_lock:
                summary_doc["splits"][job.name] = summary
                summary_doc["aggregates"] = compute_rosetta_aggregates(summary_doc["splits"])
                summary_doc["wall_s"] = round(time.perf_counter() - global_t0, 1)
                _write_json_atomic(summary_path, summary_doc)

            print(
                f"[DONE {job.name:<18}] n={n_rows} fuzz={summary.get('fuzz_matched_pct')}% "
                f"re_exe={summary.get('ship_re_exe_pct')}% tok={avg_tok} bf={tot_bf} "
                f"err={tot_err} ({summary['wall_s']}s)",
                flush=True,
            )

        async def _eval_split_row(sp_name: str, idx: int) -> None:
            nonlocal grand_done_rows
            ctx = split_ctx[sp_name]
            job: SplitJobSpec = ctx["job"]
            row = ctx["rows"][idx]
            tid = str(row["task_id"])
            cached_t1: dict[str, dict[str, Any]] = ctx["cached_t1"]
            gen_cache_path: Path | None = ctx["gen_cache_path"]

            if tid in cached_t1:
                c_rec = cached_t1[tid]
                t1_texts = [str(x) for x in c_rec["texts"][:k]]
                row_tok = int(c_rec.get("gen_tokens", 0))
                bf_add = int(c_rec.get("budget_forced", 0))
            else:
                msgs = _build_row_cleanup_messages(
                    row,
                    no_signature=job.no_signature,
                    include_param_regs=job.include_param_regs,
                    include_asm=job.include_asm,
                    drop_rodata=job.drop_rodata,
                    asm_only=job.asm_only,
                )
                prompt_ids = build_prompt_ids(
                    tokenizer,
                    msgs,
                    model_spec=model_spec,
                    reasoning_effort=reasoning_effort,
                    direct_mode=direct_mode,
                )
                temp = 0.0 if k == 1 else 0.7
                t1_texts, row_tok, bf_add, fin_reasons, t1_ok = await _sample_row_with_bf_async(
                    sampler,
                    prompt_ids,
                    tokenizer=tokenizer,
                    model_spec=model_spec,
                    num_samples=k,
                    max_tokens=max_tokens,
                    temperature=temp,
                    direct_mode=direct_mode,
                    budget_forcing=budget_forcing,
                    bf_max_tokens=bf_max_tokens,
                    bf_close_tokens=bf_close_tokens,
                    sem=shared_sem,
                    http_timeout=http_timeout,
                    sample_retries=sample_retries,
                )
                if not t1_ok:
                    ctx["tot_err"] += 1
                elif gen_cache_path is not None:
                    with ctx["cache_write_lock"]:
                        _append_gen_cache(
                            gen_cache_path,
                            {
                                "task_id": tid,
                                "status": "ok",
                                "texts": t1_texts,
                                "gen_tokens": row_tok,
                                "budget_forced": bf_add,
                                "finish_reasons": fin_reasons,
                                "model": model_spec.base_model,
                                "reasoning_effort": reasoning_effort,
                                "direct_mode": direct_mode,
                                "include_asm": job.include_asm,
                                "no_signature": job.no_signature,
                                "k": k,
                            },
                        )

            ctx["tot_tok_t1"] += row_tok
            ctx["tot_bf"] += bf_add

            rec = await loop.run_in_executor(
                shared_pool,
                functools.partial(
                    _eval_one_row_worker,
                    row,
                    t1_texts,
                    is_raw_ghidra=False,
                    seed=seed,
                ),
            )
            ctx["rec_by_idx"][idx] = rec
            ctx["tok_by_idx"][idx] = row_tok
            grand_done_rows += 1
            done_n = len(ctx["rec_by_idx"])
            n_rows = ctx["n_rows"]
            if done_n - ctx["last_log"] >= ctx["log_step"] or done_n == n_rows:
                ctx["last_log"] = done_n
                vals = list(ctx["rec_by_idx"].values())
                cur_m = sum(1 for x in vals if x["greedy"]["fuzz_all_match"])
                cur_f = max(sum(1 for x in vals if x["greedy"]["fuzz_applicable"]), 1)
                ship_v = [x["greedy"] for x in vals if x["greedy"]["ship_err"] != "no_shipped_test"]
                re_s = (
                    f"{100.0 * sum(x['ship_passed'] for x in ship_v) / len(ship_v):.2f}%"
                    if ship_v
                    else "N/A"
                )
                avg_t = sum(ctx["tok_by_idx"].values()) / max(done_n, 1)
                print(
                    f"  [{job.name:<18}] {done_n:3d}/{n_rows:<3d} "
                    f"(all={grand_done_rows:4d}/{grand_total_rows}, {time.perf_counter()-global_t0:6.1f}s) | "
                    f"fuzz={100.0*cur_m/cur_f:6.2f}% | re_exe={re_s:<7} | avg_tok={avg_t:6.0f} | bf={ctx['tot_bf']} | err={ctx['tot_err']}",
                    flush=True,
                )
            if done_n == n_rows:
                _finalize_split_if_complete(sp_name)

        # Build global row schedule:
        #   1. All already-cached rows first (0 HTTP wait; warms summary & CPU pool immediately)
        #   2. Uncached rows ordered by priority tier (Tier 0: OOD-454, Tier 1: Track B, Tier 2: 8-Bench rest)
        #      with round-robin interleaving across splits inside each tier!
        cached_pairs: list[tuple[str, int]] = []
        tier_queues: dict[int, list[list[tuple[str, int]]]] = {0: [], 1: [], 2: []}
        for job in plan:
            ctx = split_ctx[job.name]
            cached_t1 = ctx["cached_t1"]
            uncached_for_split: list[tuple[str, int]] = []
            for idx, row in enumerate(ctx["rows"]):
                if n_rows := ctx["n_rows"]:
                    if str(row["task_id"]) in cached_t1:
                        cached_pairs.append((job.name, idx))
                    else:
                        uncached_for_split.append((job.name, idx))
            if job.name in OOD_454_SPLITS:
                t_id = 0
            elif job.name in TRACK_B_SPLITS:
                t_id = 1
            else:
                t_id = 2
            if uncached_for_split:
                tier_queues[t_id].append(uncached_for_split)

        ordered_by_tier: dict[int, list[tuple[str, int]]] = {0: [], 1: [], 2: []}
        for t_id in (0, 1, 2):
            qs = tier_queues[t_id]
            max_len = max((len(q) for q in qs), default=0)
            for pos in range(max_len):
                for q in qs:
                    if pos < len(q):
                        ordered_by_tier[t_id].append(q[pos])

        # Finalize any 0-row splits cleanly
        for job in plan:
            if split_ctx[job.name]["n_rows"] == 0:
                _finalize_split_if_complete(job.name)

        # 1. Verify all cached rows first (0 HTTP wait; warms summary & CPU pool immediately)
        if cached_pairs:
            await asyncio.gather(*(asyncio.create_task(_eval_split_row(sp_name, idx)) for sp_name, idx in cached_pairs))

        # 2. Run uncached tiers strictly sequentially across tiers (and fully parallel within each tier)
        #    so Tier 0 (OOD-454) 100% completes & writes aggregates.ood_454 BEFORE Tier 1 (Track B) starts,
        #    and Tier 1 (Track B) 100% completes & writes aggregates.track_b_656 BEFORE Tier 2 (8-Bench rest)!
        for t_id in (0, 1, 2):
            tier_pairs = ordered_by_tier[t_id]
            if not tier_pairs:
                continue
            tier_tasks: list[asyncio.Task[None]] = []
            for sp_name, idx in tier_pairs:
                tier_tasks.append(asyncio.create_task(_eval_split_row(sp_name, idx)))
                await asyncio.sleep(0)
            await asyncio.gather(*tier_tasks)

        return {job.name: summary_doc["splits"][job.name] for job in plan if job.name in summary_doc["splits"]}
    except BaseException:
        shared_pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        shared_pool.shutdown(wait=True)


def _plan_needs_live_sampling(
    plan: list[SplitJobSpec],
    *,
    out_dir: Path,
    no_cache: bool,
    k: int,
    max_rows: int,
) -> int:
    if no_cache:
        return sum(len(_select_sharded_rows(j.jsonl_path, max_rows=max_rows)) for j in plan)
    missing = 0
    for j in plan:
        rows = _select_sharded_rows(j.jsonl_path, max_rows=max_rows)
        cached = _load_gen_cache(out_dir / f"{j.name}_gens.jsonl", min_k=k)
        missing += sum(1 for r in rows if str(r["task_id"]) not in cached)
    return missing


def build_arg_parser(repo_root: Path | None = None) -> argparse.ArgumentParser:
    root = repo_root or REPO_ROOT
    ap = argparse.ArgumentParser(
        description="Max-Parallel Single-Session 9-Benchmark Rosetta Evaluator on Fireworks Free ($0)."
    )
    ap.add_argument("--tag", type=str, default="glm53_s2_s90_max_9bench_parallel")
    ap.add_argument("--model", type=str, default="glm-5p3-flash")
    ap.add_argument("--init_state", type=str, default=DEFAULT_ROSETTA_S90_STATE)
    ap.add_argument("--training_tier", type=str, default="free")
    ap.add_argument("--allow_paid", action="store_true", help="Explicitly override $0 free-tier guard")
    ap.add_argument("--lora_rank", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--reasoning_effort", type=str, default="max", choices=["low", "high", "max"])
    ap.add_argument("--direct_mode", action="store_true")
    ap.add_argument("--budget_forcing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bf_max_tokens", type=int, default=1600)
    ap.add_argument("--max_tokens", type=int, default=24576)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--splits", type=str, default="", help="Optional comma-separated subset (default: all 9 splits)")
    ap.add_argument("--max_rows", type=int, default=0, help="0 = full splits")
    ap.add_argument("--no_signature", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include_param_regs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--track_b_include_asm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include stripped asm automatically on humaneval_track_b (default: True)",
    )
    ap.add_argument("--other_include_asm", action="store_true", help="Include asm on non-Track-B splits")
    ap.add_argument("--drop_rodata", action="store_true")
    ap.add_argument("--asm_only", action="store_true")
    ap.add_argument("--max_inflight", type=int, default=20, help="Global concurrent Fireworks requests across all 9 splits (20 avoids single-replica ReadTimeout at max_tokens=24576)")
    ap.add_argument("--workers", type=int, default=16, help="Shared local ProcessPoolExecutor workers for C verification")
    ap.add_argument("--http_timeout", type=float, default=1200.0)
    ap.add_argument("--sample_retries", type=int, default=2)
    ap.add_argument("--no_cache", action="store_true")
    ap.add_argument("--keep_session", action="store_true")
    ap.add_argument(
        "--auto_wait_free_slot",
        action="store_true",
        help="Read-only poll until active Fireworks free session finishes, then launch immediately",
    )
    ap.add_argument("--poll_seconds", type=float, default=45.0)
    ap.add_argument("--max_wait_seconds", type=float, default=0.0, help="0 = unlimited wait")
    ap.add_argument("--max_session_restarts", type=int, default=4, help="Auto-reopen session & resume from _gens.jsonl on transient session expiry")
    ap.add_argument("--ds_dir", type=str, default=str(root / "datasets_built"))
    ap.add_argument("--out_dir", type=str, default=str(root / "runs/evals"))
    ap.add_argument("--dry_run", action="store_true", help="Validate config, splits, and $0 guards without API calls")
    return ap


def main() -> None:
    ap = build_arg_parser(REPO_ROOT)
    args = ap.parse_args()

    tier = assert_strict_free_tier(args.training_tier, allow_paid=args.allow_paid)
    if tier == "free":
        os.environ["FIREWORKS_TRAINING_TIER"] = "free"

    spec = resolve_model_spec(args.model)
    if args.reasoning_effort not in spec.valid_efforts:
        raise ValueError(f"Invalid --reasoning_effort={args.reasoning_effort!r}; valid={spec.valid_efforts}")

    ds_dir = Path(args.ds_dir)
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"

    plan = build_nine_benchmark_plan(
        ds_dir,
        splits_csv=args.splits,
        no_signature=args.no_signature,
        include_param_regs=args.include_param_regs,
        track_b_include_asm=args.track_b_include_asm,
        other_include_asm=args.other_include_asm,
        drop_rodata=args.drop_rodata,
        asm_only=args.asm_only,
    )
    missing_rows = _plan_needs_live_sampling(
        plan, out_dir=out_dir, no_cache=args.no_cache, k=args.k, max_rows=args.max_rows
    )
    total_rows = sum(len(_select_sharded_rows(j.jsonl_path, max_rows=args.max_rows)) for j in plan)

    print(
        f"[eval_glm53_max_parallel] tag={args.tag} tier={tier} model={spec.base_model} "
        f"init_state={args.init_state} rank={args.lora_rank}/{args.lora_alpha} "
        f"effort={args.reasoning_effort} max_tokens={args.max_tokens} bf={args.budget_forcing}/{args.bf_max_tokens} "
        f"splits={len(plan)} total_rows={total_rows} uncached_rows={missing_rows} "
        f"max_inflight={args.max_inflight} workers={args.workers} auto_wait={args.auto_wait_free_slot}",
        flush=True,
    )

    if args.dry_run:
        for j in plan:
            nr = len(_select_sharded_rows(j.jsonl_path, max_rows=args.max_rows))
            print(
                f"  [dry_run] {j.name:<18} rows={nr:4d} no_sig={j.no_signature} "
                f"param_regs={j.include_param_regs} asm={j.include_asm}",
                flush=True,
            )
        print("[eval_glm53_max_parallel] DRY RUN PASS (0 API calls).", flush=True)
        return

    summary_doc: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {"tag": args.tag, "splits": {}, "aggregates": {}}
    )
    summary_doc.update(
        {
            "tag": args.tag,
            "model": spec.base_model,
            "model_name": spec.name,
            "reasoning_effort": args.reasoning_effort,
            "direct_mode": args.direct_mode,
            "init_state": args.init_state.strip(),
            "training_tier": tier,
            "max_tokens": args.max_tokens,
            "bf_max_tokens": args.bf_max_tokens,
            "max_inflight": args.max_inflight,
            "workers": args.workers,
            "args": vars(args),
        }
    )

    if missing_rows == 0:
        print("[eval_glm53_max_parallel] All rows cached in _gens.jsonl; running local verification only.", flush=True)
        asyncio.run(
            evaluate_all_splits_parallel_async(
                plan,
                sampler=None,
                tokenizer=None,
                model_spec=spec,
                reasoning_effort=args.reasoning_effort,
                direct_mode=args.direct_mode,
                budget_forcing=args.budget_forcing,
                bf_max_tokens=args.bf_max_tokens,
                max_tokens=args.max_tokens,
                k=args.k,
                max_rows=args.max_rows,
                max_inflight=args.max_inflight,
                workers=args.workers,
                http_timeout=args.http_timeout,
                sample_retries=args.sample_retries,
                out_dir=out_dir,
                no_cache=args.no_cache,
                init_state=args.init_state.strip(),
                training_tier=tier,
                summary_doc=summary_doc,
                summary_path=summary_path,
            )
        )
        print(f"[eval_glm53_max_parallel] COMPLETE -> {summary_path}", flush=True)
        return

    api_key = ensure_fireworks_key()
    tokenizer = load_hf_tokenizer(spec.hf_tokenizer_id)

    for attempt in range(1, max(1, int(args.max_session_restarts)) + 1):
        rem = _plan_needs_live_sampling(
            plan, out_dir=out_dir, no_cache=args.no_cache, k=args.k, max_rows=args.max_rows
        )
        if rem == 0:
            break

        if args.auto_wait_free_slot:
            wait_for_free_session_slot(
                api_key,
                base_model=spec.base_model,
                poll_seconds=args.poll_seconds,
                max_wait_seconds=args.max_wait_seconds,
            )

        try:
            with asyncio.Runner() as runner, FireworksServerlessSession(
                base_model=spec.base_model,
                tokenizer=tokenizer,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                training_tier=tier,
                init_state=args.init_state.strip(),
                with_optimizer=False,
                keep_session=args.keep_session,
                max_concurrency=args.max_inflight,
                api_key=api_key,
            ) as session:
                sampler, snap_path = session.publish_sampler("eval0", max_concurrency=args.max_inflight)
                summary_doc["session_name"] = session.session_name
                summary_doc["snapshot_path"] = snap_path
                _write_json_atomic(summary_path, summary_doc)

                runner.run(
                    evaluate_all_splits_parallel_async(
                        plan,
                        sampler=sampler,
                        tokenizer=tokenizer,
                        model_spec=spec,
                        reasoning_effort=args.reasoning_effort,
                        direct_mode=args.direct_mode,
                        budget_forcing=args.budget_forcing,
                        bf_max_tokens=args.bf_max_tokens,
                        max_tokens=args.max_tokens,
                        k=args.k,
                        max_rows=args.max_rows,
                        max_inflight=args.max_inflight,
                        workers=args.workers,
                        http_timeout=args.http_timeout,
                        sample_retries=args.sample_retries,
                        out_dir=out_dir,
                        no_cache=args.no_cache,
                        init_state=args.init_state.strip(),
                        training_tier=tier,
                        summary_doc=summary_doc,
                        summary_path=summary_path,
                    )
                )

                rem_after = _plan_needs_live_sampling(
                    plan, out_dir=out_dir, no_cache=args.no_cache, k=args.k, max_rows=args.max_rows
                )
                if rem_after == 0:
                    break
                print(
                    f"[eval_glm53_max_parallel] {rem_after} rows had transient gen_errors in attempt {attempt}; "
                    "re-running missing rows...",
                    flush=True,
                )
        except FreeTierError as e:
            if args.auto_wait_free_slot and getattr(e, "reason", "") == "FREE_TIER_CONCURRENCY_LIMIT":
                print(
                    f"[eval_glm53_max_parallel] Free-tier slot race ({e.reason}); returning to slot poll...",
                    flush=True,
                )
                time.sleep(args.poll_seconds)
                continue
            raise
        except Exception as e:
            if attempt >= args.max_session_restarts:
                raise
            print(
                f"[eval_glm53_max_parallel] Session attempt {attempt}/{args.max_session_restarts} interrupted "
                f"({type(e).__name__}: {str(e)[:160]}); sleeping 15s and resuming from _gens.jsonl...",
                flush=True,
            )
            time.sleep(15.0)

    print(f"\n[eval_glm53_max_parallel] ALL SPLITS COMPLETE -> {summary_path}", flush=True)
    print(json.dumps(summary_doc.get("aggregates", {}), indent=2), flush=True)


if __name__ == "__main__":
    main()

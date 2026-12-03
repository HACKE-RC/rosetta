"""Blind pass@1 frontier model evaluator via `omp --mode rpc` (e.g. Claude Opus 5.5, GPT-6.2 Astra).

Reuses the EXACT prompt builder (`eval.eval_suite._build_row_cleanup_messages`),
code extractor (`decomp_verify.signatures.extract_c_code`), verifier
(`eval.eval_suite._eval_one_row_worker`), and summarizer (`eval.eval_suite.summarize_results`)
so every metric in `summary.json` and `<split>_records.jsonl` is 100% apples-to-apples with Rosetta.

Features:
- Persistent `omp --mode rpc --no-session --no-tools --no-lsp --no-ui --no-extensions --offline`
  worker pool with `new_session` reset between tasks (zero startup overhead per function, zero
  context leakage between functions, zero tool/file access).
- Bounded concurrency + exponential backoff on transient 429 / network / timeout errors ONLY
  (strictly zero test-time retries or CEGAR; strictly pass@1, k=1).
- Incremental JSONL checkpointing (`<split>_gens.jsonl`) for lossless resume.
- Local parallel C compilation + fuzz + shipped-test verification via ProcessPoolExecutor.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import random
import select
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from eval.eval_suite import (
    BENCH_FILES,
    _build_row_cleanup_messages,
    _eval_one_row_worker,
    summarize_results,
)
from train.prompts import SYSTEM_PROMPT
from train.task_io import load_jsonl


_ISOLATED_OMP_CONFIG = """\
hindsight:
  mentalModelsEnabled: false
  mentalModelAutoSeed: false
includeModelInPrompt: false
compaction:
  enabled: false
"""


class OmpRpcWorker:
    """Single persistent `omp --mode rpc` worker bound to one model and one system prompt."""

    def __init__(
        self,
        *,
        worker_id: int,
        model: str,
        thinking: str,
        system_prompt: str,
        cfg_path: str,
        cwd: str,
        omp_bin: str = "omp",
    ) -> None:
        self.worker_id = worker_id
        self.model = model
        self.thinking = thinking
        self.system_prompt = system_prompt
        self.cfg_path = cfg_path
        self.cwd = cwd
        self.omp_bin = omp_bin
        self.proc: subprocess.Popen[bytes] | None = None
        self._buf = bytearray()
        self._req_seq = 0
        self._has_used_session = False
        self.resolved_model: str = model

    def start(self) -> None:
        self.close()
        cmd = [
            self.omp_bin,
            "--mode",
            "rpc",
            "--no-session",
            "--no-tools",
            "--no-lsp",
            "--no-ui",
            "--no-extensions",
            "--offline",
            "--config",
            self.cfg_path,
            "--cwd",
            self.cwd,
            "--model",
            self.model,
            "--thinking",
            self.thinking,
            "--system-prompt",
            self.system_prompt,
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._buf = bytearray()
        self._has_used_session = False
        ready = self._read_frame(timeout_s=30.0)
        if not ready or ready.get("type") != "ready":
            err = self._drain_stderr()
            self.close()
            raise RuntimeError(f"omp worker {self.worker_id} failed to send ready frame: {ready!r} stderr={err[:300]}")

        # Confirm resolved model via get_state
        st_id = self._next_id("st")
        self._send({"id": st_id, "type": "get_state"})
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            f = self._read_frame(timeout_s=max(0.5, deadline - time.monotonic()))
            if f is None:
                continue
            if f.get("type") == "response" and f.get("id") == st_id:
                data = f.get("data") or {}
                m = data.get("model") or {}
                if m.get("provider") and m.get("id"):
                    self.resolved_model = f"{m['provider']}/{m['id']}"
                break

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    def _next_id(self, prefix: str) -> str:
        self._req_seq += 1
        return f"w{self.worker_id}_{prefix}_{self._req_seq}"

    def _send(self, frame: dict[str, Any]) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        payload = (json.dumps(frame) + "\n").encode("utf-8")
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()

    def _drain_stderr(self) -> str:
        if self.proc is None or self.proc.stderr is None:
            return ""
        try:
            r, _, _ = select.select([self.proc.stderr], [], [], 0.05)
            if r:
                return os.read(self.proc.stderr.fileno(), 4096).decode("utf-8", errors="ignore")
        except Exception:
            pass
        return ""

    def _readline_raw(self, timeout_s: float) -> str:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                raw_line = bytes(self._buf[:nl])
                del self._buf[: nl + 1]
                return raw_line.decode("utf-8", errors="replace")
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"omp rpc read timed out after {timeout_s:.1f}s")
            ready, _, _ = select.select([fd], [], [], min(rem, 1.0))
            if not ready:
                if self.proc.poll() is not None:
                    err = self._drain_stderr()
                    raise RuntimeError(f"omp worker exited unexpectedly (rc={self.proc.returncode}): {err[:300]}")
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                err = self._drain_stderr()
                raise RuntimeError(f"omp worker EOF (rc={self.proc.poll()}): {err[:300]}")
            self._buf.extend(chunk)

    def _read_frame(self, timeout_s: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"omp rpc read timed out after {timeout_s:.1f}s")
            line = self._readline_raw(timeout_s=rem).strip()
            if not line:
                continue
            frame = json.loads(line)
            if frame.get("type") == "extension_ui_request" and frame.get("id"):
                # Never block on UI dialogs
                self._send({"type": "extension_ui_response", "id": frame["id"], "cancelled": True})
                continue
            return frame

    def _reset_session(self) -> None:
        ns_id = self._next_id("ns")
        self._send({"id": ns_id, "type": "new_session"})
        deadline = time.monotonic() + 15.0
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("new_session timed out")
            f = self._read_frame(timeout_s=rem)
            if f and f.get("type") == "response" and f.get("id") == ns_id:
                if not f.get("success", False):
                    raise RuntimeError(f"new_session failed: {f.get('error')}")
                return

    def prompt_once(self, user_message: str, *, timeout_s: float = 180.0) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        if self._has_used_session:
            self._reset_session()
        self._has_used_session = True

        t0 = time.perf_counter()
        pid = self._next_id("p")
        self._send({"id": pid, "type": "prompt", "message": user_message})

        text_chunks: list[str] = []
        final_msg_text: str | None = None
        thinking_chars = 0
        usage: dict[str, Any] = {}
        stop_reason: str = ""
        deadline = time.monotonic() + timeout_s
        prompt_done = False
        settled = False

        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"prompt {pid} timed out after {timeout_s:.1f}s")
            f = self._read_frame(timeout_s=rem)
            if f is None:
                continue
            kind = f.get("type")
            if kind == "response" and f.get("id") == pid:
                if not f.get("success", False):
                    raise RuntimeError(f"prompt command rejected: {f.get('error')}")
            elif kind == "message_update":
                ev = f.get("assistantMessageEvent") or {}
                etype = ev.get("type")
                if etype == "text_delta":
                    text_chunks.append(ev.get("delta", ""))
                elif etype == "thinking_delta":
                    thinking_chars += len(ev.get("delta", ""))
            elif kind == "message_end":
                msg = f.get("message") or {}
                if msg.get("role") == "assistant":
                    if msg.get("usage"):
                        usage = msg["usage"]
                    if msg.get("stopReason"):
                        stop_reason = str(msg["stopReason"])
                    content = msg.get("content") or []
                    if isinstance(content, list):
                        parts = [
                            str(blk.get("text", ""))
                            for blk in content
                            if isinstance(blk, dict) and blk.get("type") == "text"
                        ]
                        if parts:
                            final_msg_text = "".join(parts)
            elif kind == "prompt_result" and f.get("id") == pid:
                status = f.get("status")
                if status != "completed":
                    err = f.get("error") or {}
                    raise RuntimeError(
                        f"prompt_result status={status} http={err.get('httpStatus')} "
                        f"retryable={err.get('retryable')} msg={err.get('message', '')}"
                    )
                prompt_done = True
                if f.get("sessionSettled", True):
                    settled = True
                    break
            elif kind == "session_settled" and prompt_done:
                settled = True
                break

        raw_text = final_msg_text if final_msg_text is not None else "".join(text_chunks)
        cost_obj = usage.get("cost") if isinstance(usage.get("cost"), dict) else {}
        return {
            "text": raw_text,
            "input_tokens": int(usage.get("input", 0) or 0),
            "output_tokens": int(usage.get("output", 0) or 0),
            "cache_read_tokens": int(usage.get("cacheRead", 0) or 0),
            "cache_write_tokens": int(usage.get("cacheWrite", 0) or 0),
            "total_tokens": int(usage.get("totalTokens", 0) or 0),
            "cost_usd": float(cost_obj.get("total", 0.0) or 0.0),
            "thinking_chars": thinking_chars,
            "stop_reason": stop_reason,
            "latency_s": round(time.perf_counter() - t0, 2),
            "resolved_model": self.resolved_model,
            "settled": settled,
        }


def _load_gen_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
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
            if tid and rec.get("status") == "ok":
                done[tid] = rec
    return done


def evaluate_split_omp(
    split_name: str,
    jsonl_path: Path,
    *,
    out_dir: Path,
    model: str,
    thinking: str,
    no_signature: bool,
    include_param_regs: bool,
    include_asm: bool,
    drop_rodata: bool,
    asm_only: bool,
    concurrency: int,
    verify_workers: int,
    req_timeout: float,
    max_retries: int,
    max_rows: int,
    omp_bin: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = load_jsonl(jsonl_path)
    if max_rows > 0:
        rows = rows[:max_rows]

    gen_ckpt_path = out_dir / f"{split_name}_gens.jsonl"
    cached = _load_gen_checkpoint(gen_ckpt_path)

    # Verify all rows use the exact same SYSTEM_PROMPT
    prompts_by_tid: dict[str, str] = {}
    pending_items: list[tuple[int, str, str]] = []
    sys_prompt_ref: str | None = None
    for idx, row in enumerate(rows):
        msgs = _build_row_cleanup_messages(
            row,
            no_signature=no_signature,
            include_param_regs=include_param_regs,
            include_asm=include_asm,
            drop_rodata=drop_rodata,
            asm_only=asm_only,
        )
        assert len(msgs) == 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        if sys_prompt_ref is None:
            sys_prompt_ref = msgs[0]["content"]
        else:
            assert msgs[0]["content"] == sys_prompt_ref, "Expected uniform SYSTEM_PROMPT across rows"
        tid = row["task_id"]
        prompts_by_tid[tid] = msgs[1]["content"]
        if tid not in cached:
            pending_items.append((idx, tid, msgs[1]["content"]))

    sys_prompt = sys_prompt_ref or SYSTEM_PROMPT
    print(
        f"\n--- [{model} | thinking={thinking}] {split_name}: {len(rows)} rows "
        f"(cached={len(cached)}, pending={len(pending_items)}, conc={concurrency}, "
        f"no_sig={no_signature}, param_regs={include_param_regs}, asm={include_asm}) ---",
        flush=True,
    )

    t0 = time.perf_counter()
    results_by_tid: dict[str, dict[str, Any]] = dict(cached)
    write_lock = threading.Lock()
    rate_lock = threading.Lock()
    rate_limit_until = 0.0
    progress_done = len(cached)
    errors_count = 0
    resolved_model_seen = model

    if pending_items:
        work_q: queue.Queue[tuple[int, str, str] | None] = queue.Queue()
        for item in pending_items:
            work_q.put(item)
        n_workers = min(concurrency, len(pending_items))
        for _ in range(n_workers):
            work_q.put(None)

        tmp_root = tempfile.TemporaryDirectory(prefix="omp_eval_")
        cfg_path = os.path.join(tmp_root.name, "omp_isolated.yml")
        empty_cwd = os.path.join(tmp_root.name, "empty_cwd")
        os.makedirs(empty_cwd, exist_ok=True)
        Path(cfg_path).write_text(_ISOLATED_OMP_CONFIG, encoding="utf-8")

        def _worker_loop(wid: int) -> None:
            nonlocal progress_done, errors_count, resolved_model_seen, rate_limit_until
            if wid > 0:
                time.sleep(min(wid * 0.75, 6.0))
            worker = OmpRpcWorker(
                worker_id=wid,
                model=model,
                thinking=thinking,
                system_prompt=sys_prompt,
                cfg_path=cfg_path,
                cwd=empty_cwd,
                omp_bin=omp_bin,
            )
            try:
                while True:
                    item = work_q.get()
                    if item is None:
                        break
                    idx, tid, user_msg = item
                    res: dict[str, Any] | None = None
                    last_err = ""
                    for attempt in range(max_retries):
                        with rate_lock:
                            wait_s = rate_limit_until - time.monotonic()
                        if wait_s > 0:
                            time.sleep(wait_s + random.uniform(0.1, 0.8))
                        try:
                            res = worker.prompt_once(user_msg, timeout_s=req_timeout)
                            break
                        except Exception as exc:
                            last_err = str(exc)
                            # Restart worker process on any error/timeout to guarantee clean state
                            worker.close()
                            is_rate = any(
                                k in last_err.lower()
                                for k in ("429", "rate", "capacity", "overloaded", "529", "503", "502", "timeout")
                            )
                            backoff = min(60.0, (2.0 ** attempt) * (2.0 if is_rate else 1.0) + random.uniform(0.5, 2.0))
                            if is_rate and "timeout" not in last_err.lower():
                                with rate_lock:
                                    rate_limit_until = max(rate_limit_until, time.monotonic() + min(backoff, 20.0))
                            print(
                                f"  [WARN w{wid}] {split_name}[{idx}] {tid} attempt {attempt+1}/{max_retries} "
                                f"failed ({last_err[:140]}), sleeping {backoff:.1f}s",
                                flush=True,
                            )
                            time.sleep(backoff)

                    if res is not None:
                        rec = {"idx": idx, "task_id": tid, "status": "ok", **res}
                        resolved_model_seen = res.get("resolved_model", resolved_model_seen)
                    else:
                        rec = {
                            "idx": idx,
                            "task_id": tid,
                            "status": "error",
                            "error": last_err[:400],
                            "text": "",
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cache_read_tokens": 0,
                            "cache_write_tokens": 0,
                            "total_tokens": 0,
                            "cost_usd": 0.0,
                            "thinking_chars": 0,
                            "stop_reason": "error",
                            "latency_s": 0.0,
                            "resolved_model": model,
                        }

                    with write_lock:
                        results_by_tid[tid] = rec
                        if rec["status"] == "ok":
                            with gen_ckpt_path.open("a", encoding="utf-8") as gf:
                                gf.write(json.dumps(rec) + "\n")
                        else:
                            errors_count += 1
                        progress_done += 1
                        if progress_done % 16 == 0 or progress_done == len(rows):
                            dt = time.perf_counter() - t0
                            gen_done = progress_done - len(cached)
                            rate = gen_done / max(dt, 1e-3)
                            eta_s = (len(rows) - progress_done) / max(rate, 1e-6) if gen_done > 0 else 0.0
                            tot_out = sum(r.get("output_tokens", 0) for r in results_by_tid.values())
                            tot_cost = sum(r.get("cost_usd", 0.0) for r in results_by_tid.values())
                            print(
                                f"  [GEN {split_name}] {progress_done}/{len(rows)} ({dt:.1f}s, {rate:.2f} fn/s, "
                                f"ETA {eta_s/60:.1f}m) | avg_out={tot_out/max(progress_done,1):.0f} tok | "
                                f"cost=${tot_cost:.2f} | errs={errors_count}",
                                flush=True,
                            )
            finally:
                worker.close()

        threads = [threading.Thread(target=_worker_loop, args=(i,), daemon=True) for i in range(n_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        tmp_root.cleanup()

    gen_wall_s = time.perf_counter() - t0
    print(f"  [VERIFY {split_name}] Verifying {len(rows)} rows with {verify_workers} local workers...", flush=True)
    t_ver = time.perf_counter()

    records: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=verify_workers) as pool:
        futs = [
            pool.submit(
                _eval_one_row_worker,
                row,
                [results_by_tid.get(row["task_id"], {}).get("text", "")],
                is_raw_ghidra=False,
            )
            for row in rows
        ]
        for i, fut in enumerate(futs, 1):
            rec = fut.result()
            gmeta = results_by_tid.get(rec["task_id"], {})
            rec["omp_output_tokens"] = gmeta.get("output_tokens", 0)
            rec["omp_input_tokens"] = gmeta.get("input_tokens", 0)
            rec["omp_cost_usd"] = gmeta.get("cost_usd", 0.0)
            rec["omp_latency_s"] = gmeta.get("latency_s", 0.0)
            rec["omp_status"] = gmeta.get("status", "missing")
            records.append(rec)
            if i % 64 == 0 or i == len(rows):
                cur_m = sum(1 for x in records if x["greedy"]["fuzz_all_match"])
                cur_f = max(sum(1 for x in records if x["greedy"]["fuzz_applicable"]), 1)
                cur_s_rows = [x for x in records if x["greedy"]["ship_err"] != "no_shipped_test"]
                ship_str = (
                    f" ship_re_exe={100.0*sum(x['greedy']['ship_passed'] for x in cur_s_rows)/len(cur_s_rows):.1f}%"
                    if cur_s_rows
                    else ""
                )
                print(
                    f"  [VERIFY {split_name}] {i}/{len(rows)} ({time.perf_counter()-t_ver:.1f}s) | "
                    f"fuzz_matched={100.0*cur_m/cur_f:.1f}%{ship_str}",
                    flush=True,
                )

    summary = summarize_results(records, split_name)
    total_out_tok = sum(int(results_by_tid.get(r["task_id"], {}).get("output_tokens", 0)) for r in rows)
    total_in_tok = sum(int(results_by_tid.get(r["task_id"], {}).get("input_tokens", 0)) for r in rows)
    total_cache_read = sum(int(results_by_tid.get(r["task_id"], {}).get("cache_read_tokens", 0)) for r in rows)
    total_cache_write = sum(int(results_by_tid.get(r["task_id"], {}).get("cache_write_tokens", 0)) for r in rows)
    total_cost_usd = sum(float(results_by_tid.get(r["task_id"], {}).get("cost_usd", 0.0)) for r in rows)
    avg_tok = round(total_out_tok / max(len(rows), 1), 1)

    summary["wall_s"] = round(time.perf_counter() - t0, 1)
    summary["gen_wall_s"] = round(gen_wall_s, 1)
    summary["verify_wall_s"] = round(time.perf_counter() - t_ver, 1)
    summary["model"] = resolved_model_seen
    summary["requested_model"] = model
    summary["thinking_level"] = thinking
    summary["shard_idx"] = 0
    summary["num_shards"] = 1
    summary["best_of_n"] = 1
    summary["cegar_turns"] = 1
    summary["cegar_branch_k"] = 1
    summary["no_signature"] = no_signature
    summary["include_param_regs"] = include_param_regs
    summary["include_asm"] = include_asm
    summary["drop_rodata"] = drop_rodata
    summary["total_tokens_t1"] = total_out_tok
    summary["total_tokens_cegar"] = 0
    summary["total_input_tokens"] = total_in_tok
    summary["total_cache_read_tokens"] = total_cache_read
    summary["total_cache_write_tokens"] = total_cache_write
    summary["total_output_tokens"] = total_out_tok
    summary["total_cost_usd"] = round(total_cost_usd, 4)
    summary["avg_gen_tokens"] = avg_tok
    summary["mean_tokens_per_row"] = avg_tok
    summary["gen_errors"] = errors_count
    summary["cegar_calls"] = 0
    summary["cegar_repaired"] = 0
    summary["cegar_newly_matched"] = 0
    summary["best_of_n_non_greedy_picked"] = 0
    print(json.dumps(summary, indent=2), flush=True)
    return summary, records


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Evaluate frontier models via omp RPC on DecompVerify-RL blind pass@1")
    ap.add_argument("--tag", type=str, required=True, help="Output directory tag under runs/evals/")
    ap.add_argument("--model", type=str, required=True, help="Exact omp model selector, e.g. anthropic/claude-opus-5-5 or openai-codex/gpt-6.2-astra")
    ap.add_argument("--thinking", type=str, default="medium", choices=["off", "minimal", "low", "medium", "high", "xhigh", "max", "auto"])
    ap.add_argument("--splits", type=str, default="humaneval_track_b")
    ap.add_argument("--no_signature", action="store_true", help="Zero-signature mode (blind ABI recovery)")
    ap.add_argument("--include_param_regs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--no_param_regs", action="store_true")
    ap.add_argument("--include_asm", action="store_true")
    ap.add_argument("--asm_only", action="store_true")
    ap.add_argument("--drop_rodata", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8, help="Concurrent persistent omp RPC workers")
    ap.add_argument("--workers", type=int, default=4, help="Local ProcessPoolExecutor workers for C verification")
    ap.add_argument("--req_timeout", type=float, default=240.0, help="Per-prompt timeout in seconds")
    ap.add_argument("--max_retries", type=int, default=5, help="Retries for transient API/RPC errors only")
    ap.add_argument("--max_rows", "--limit", dest="max_rows", type=int, default=0, help="0 = full split")
    ap.add_argument("--omp_bin", type=str, default="omp")
    ap.add_argument("--ds_dir", type=str, default=str(repo_root / "datasets_built"))
    ap.add_argument("--out_dir", type=str, default=str(repo_root / "runs/evals"))
    args = ap.parse_args()

    include_param_regs = bool(args.include_param_regs and not args.no_param_regs)
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dir = Path(args.ds_dir)
    split_map = {name: ds_dir / Path(rel_path).name for name, rel_path in BENCH_FILES.items()}

    summary_path = out_dir / "summary.json"
    all_summaries: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {
            "tag": args.tag,
            "model": args.model,
            "thinking": args.thinking,
            "shard_idx": 0,
            "num_shards": 1,
            "args": vars(args),
            "splits": {},
        }
    )

    for sp_name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        if sp_name not in split_map:
            raise ValueError(f"Unknown split '{sp_name}'. Available splits: {sorted(split_map.keys())}")
        p = split_map[sp_name]
        if not p.exists():
            print(f"Skipping missing split {p}", flush=True)
            continue
        summary, recs = evaluate_split_omp(
            sp_name,
            p,
            out_dir=out_dir,
            model=args.model,
            thinking=args.thinking,
            no_signature=args.no_signature,
            include_param_regs=include_param_regs,
            include_asm=args.include_asm,
            drop_rodata=args.drop_rodata,
            asm_only=args.asm_only,
            concurrency=args.concurrency,
            verify_workers=args.workers,
            req_timeout=args.req_timeout,
            max_retries=args.max_retries,
            max_rows=args.max_rows,
            omp_bin=args.omp_bin,
        )
        all_summaries["splits"][sp_name] = summary
        with (out_dir / f"{sp_name}_records.jsonl").open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summary_path.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")

    print(f"\nSaved full evaluation summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()

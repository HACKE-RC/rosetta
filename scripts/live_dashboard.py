#!/usr/bin/env python3
"""Lightweight live web dashboard server for DecompVerify-RL / Rosetta training & benchmarks.

Zero external dependencies (Python stdlib ThreadingHTTPServer). Reads live `runs/*/metrics.jsonl`,
`checkpoints.json`, `config.json`, `runs/evals/*/summary.json`, and active local training/eval
process state without touching any credentials or slowing down bwrap workers.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
EVALS_DIR = RUNS_DIR / "evals"
UI_HTML_PATH = Path(__file__).resolve().parent / "dashboard_ui.html"

OOD_SPLITS = ("realworld_cve", "arm64_cross_isa", "zerocontam", "crash_parity")
ALL8_SPLITS = (
    "humaneval_fullabi",
    "mbpp",
    "github2025",
    "exebench_test",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
    "realworld_cve",
)

# Featured eval tags in logical presentation order; any newly created v5/v6/sdpo/sota evals auto-appear too!
FEATURED_EVAL_TAGS = [
    "base_plus_track_b_e35",
    "base_plus_track_b_e95",
    "base_plus_ood_e95",
    "rosetta_plus_track_b_e35",
    "rosetta_plus_track_b_e55",
    "rosetta_plus_track_b_e95",
    "rosetta_plus_8bench_e55",
    "rosetta_plus_8bench_e95",
    "rosetta_v6_s30_track_b_e55",
    "rosetta_v6_s30_ood_e55",
    "rosetta_sdpo_s60_track_b_e55",
    "rosetta_sdpo_s60_ood_e55",
    "rosetta_v7_s15_track_b_e55",
    "rosetta_v7_s15_ood_e55",
    "rosetta_v8_s45_track_b_e35",
    "rosetta_v8_s45_track_b_e55",
    "rosetta_v8_s45_track_b_e95",
    "rosetta_v8_s45_8bench_e55",
    "rosetta_v8_s45_8bench_e95",
    "omp_astra_track_b_nosig_1shot",
    "omp_astra_ood_nosig_1shot",
    "omp_opus55_track_b_nosig_1shot",
    "omp_opus55_ood_nosig_1shot",
]

AUTO_INCLUDE_PREFIXES = (
    "rosetta_v5",
    "rosetta_v6",
    "rosetta_v7",
    "rosetta_v8",
    "rosetta_sdpo",
    "decomp_sdpo",
    "base_plus",
    "rosetta_plus",
    "omp_astra",
    "omp_opus55",
)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rows.append(json.loads(s))
                except Exception:
                    continue
    except Exception:
        pass
    return rows


def _active_processes() -> list[dict[str, Any]]:
    """Detect active local RL training / eval processes in this repo (never leaks secrets)."""
    procs: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,ppid,etime,cmd"],
            text=True,
            timeout=3.0,
        )
    except Exception:
        return procs

    seen_runs: set[str] = set()
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid, ppid, etime, cmd = parts
        if "live_dashboard.py" in cmd or "grep" in cmd:
            continue
        kind = None
        run_name = ""
        if "train/train_sdpo.py" in cmd:
            kind = "sdpo"
        elif "train/train_rl.py" in cmd:
            kind = "rl"
        elif "eval/eval_suite.py" in cmd:
            kind = "eval"
        else:
            continue
        toks = cmd.split()
        for flag in ("--run_name", "--tag"):
            if flag in toks:
                idx = toks.index(flag)
                if idx + 1 < len(toks):
                    run_name = toks[idx + 1]
                    break
        key = f"{kind}:{run_name}"
        if key in seen_runs:
            continue
        seen_runs.add(key)
        procs.append({"pid": int(pid), "etime": etime, "kind": kind, "name": run_name or kind})
    return procs


def _normalize_step(row: dict[str, Any]) -> dict[str, Any]:
    """Unify train/* and sdpo/* metric names so charts work across GSPO and Decomp-SDPO."""
    is_sdpo = any(k.startswith("sdpo/") for k in row)
    p = "sdpo" if is_sdpo else "train"
    step = row.get("step", 0)
    out: dict[str, Any] = {
        "step": step,
        "mode": "sdpo" if is_sdpo else "rl",
        "reward": row.get(f"{p}/train_reward" if is_sdpo else f"{p}/reward"),
        "compile_rate": row.get(f"{p}/compile_rate"),
        "all_match_rate": row.get(f"{p}/all_match_rate"),
        "mean_pass_rate": row.get(f"{p}/mean_pass_rate"),
        "readability_gain": row.get(f"{p}/readability_gain"),
        "asan_crash_rate": row.get(f"{p}/asan_crash_rate"),
        "sig_ok_rate": row.get(f"{p}/sig_ok_rate"),
        "crash_parity_rate": row.get(f"{p}/crash_parity_rate"),
        "mean_gen_tokens": row.get(f"{p}/mean_gen_tokens"),
        "budget_forced": row.get(f"{p}/budget_forced"),
        "n_datums": row.get(f"{p}/n_datums"),
        "degenerate_group_frac": row.get("train/degenerate_group_frac"),
        "active_groups": row.get("train/active_groups"),
        "topup_groups": row.get("train/topup_groups"),
        "n_fail_priv": row.get("sdpo/n_fail_priv"),
        "n_dirty_priv": row.get("sdpo/n_dirty_priv"),
        "n_clean_anchor": row.get("sdpo/n_clean_anchor"),
        "teacher_entropy": row.get("sdpo/mean_teacher_entropy"),
        "gspo_clipped_frac": row.get("loss/gspo_clipped_fraction:mean"),
        "loss_sum": row.get("loss/loss:sum"),
        "lr": row.get("optim/lr"),
        "step_s": row.get("time/step_s"),
    }
    if "dev/reward" in row or "dev/combined_reward" in row:
        out["dev"] = {
            "combined_reward": row.get("dev/combined_reward"),
            "reward": row.get("dev/reward"),
            "compile_rate": row.get("dev/compile_rate"),
            "all_match_rate": row.get("dev/all_match_rate"),
            "mean_pass_rate": row.get("dev/mean_pass_rate"),
            "mean_r2i": row.get("dev/mean_r2i"),
            "asan_crash_rate": row.get("dev/asan_crash_rate"),
            "forbidden_rate": row.get("dev/forbidden_rate"),
            "crash_parity_rate": row.get("dev/crash_parity_rate"),
            "nosig_reward": row.get("dev_nosig/reward"),
            "nosig_compile_rate": row.get("dev_nosig/compile_rate"),
            "nosig_all_match_rate": row.get("dev_nosig/all_match_rate"),
            "nosig_mean_pass_rate": row.get("dev_nosig/mean_pass_rate"),
            "nosig_mean_r2i": row.get("dev_nosig/mean_r2i"),
            "nosig_asan_crash_rate": row.get("dev_nosig/asan_crash_rate"),
            "nosig_forbidden_rate": row.get("dev_nosig/forbidden_rate"),
            "nosig_crash_parity_rate": row.get("dev_nosig/crash_parity_rate"),
        }
    return out


def _collect_runs(active_procs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    active_by_name = {p["name"]: p for p in active_procs if p["kind"] in ("rl", "sdpo")}
    runs: list[dict[str, Any]] = []
    if not RUNS_DIR.exists():
        return runs

    for d in RUNS_DIR.iterdir():
        if not d.is_dir() or d.name == "evals":
            continue
        mpath = d / "metrics.jsonl"
        if not mpath.exists():
            continue
        if "smoke" in d.name:
            continue
        raw_rows = _read_jsonl(mpath)
        if not raw_rows:
            continue
        cfg = _read_json(d / "config.json") or {}
        ckpts = _read_json(d / "checkpoints.json") or []
        steps = [_normalize_step(r) for r in raw_rows]
        dev_points = [s for s in steps if "dev" in s]
        train_points = [s for s in steps if s["step"] > 0]
        proc = active_by_name.get(d.name)
        mtime = mpath.stat().st_mtime
        runs.append(
            {
                "name": d.name,
                "is_active": proc is not None,
                "pid": proc["pid"] if proc else None,
                "etime": proc["etime"] if proc else None,
                "mtime": mtime,
                "algo": "Decomp-SDPO" if any(s["mode"] == "sdpo" for s in train_points) or "sdpo" in d.name else "GSPO RLVR",
                "max_steps": cfg.get("max_steps", steps[-1]["step"]),
                "current_step": steps[-1]["step"],
                "lr": cfg.get("lr"),
                "effort": cfg.get("effort"),
                "effort_choices": cfg.get("effort_choices", ""),
                "batch_size": cfg.get("batch_size"),
                "group_size": cfg.get("group_size", 1 if "sdpo" in d.name else None),
                "init_checkpoint": cfg.get("init_checkpoint", ""),
                "teacher_checkpoint": cfg.get("teacher_checkpoint", ""),
                "steps": steps,
                "dev_points": dev_points,
                "checkpoints": ckpts,
            }
        )

    runs.sort(key=lambda r: (0 if r["is_active"] else 1, -r["mtime"]))
    return runs


def _classify_eval_family(tag: str) -> str:
    if tag.startswith("base_plus") or tag.startswith("base_"):
        return "Base+"
    if tag.startswith("omp_astra"):
        return "GPT-6 Astra"
    if tag.startswith("omp_opus55"):
        return "Claude Opus 5.5"
    if "sdpo" in tag:
        return "Decomp-SDPO"
    if tag.startswith("rosetta_v6"):
        return "Rosetta v6"
    if tag.startswith("rosetta_v5"):
        return "Rosetta v5"
    if tag.startswith("rosetta_plus"):
        return "Rosetta+ v4"
    return "Other"


def _pretty_eval_label(tag: str) -> str:
    known = {
        "base_plus_track_b_e35": "Base+ (e=0.35)",
        "base_plus_track_b_e95": "Base+ (e=0.95)",
        "base_plus_ood_e95": "Base+ OOD (e=0.95)",
        "rosetta_plus_track_b_e35": "Rosetta+ v4 (e=0.35)",
        "rosetta_plus_track_b_e55": "Rosetta+ v4 (e=0.55)",
        "rosetta_plus_track_b_e95": "Rosetta+ v4 (e=0.95)",
        "rosetta_plus_8bench_e55": "Rosetta+ v4 8-Bench (e=0.55)",
        "rosetta_plus_8bench_e95": "Rosetta+ v4 8-Bench (e=0.95)",
        "rosetta_v6_s30_track_b_e55": "Rosetta v6 s30 (e=0.55)",
        "rosetta_v6_s30_ood_e55": "Rosetta v6 s30 OOD (e=0.55)",
        "omp_astra_track_b_nosig_1shot": "GPT-6 Astra (med)",
        "omp_astra_ood_nosig_1shot": "GPT-6 Astra OOD (med)",
        "omp_opus55_track_b_nosig_1shot": "Claude Opus 5.5 (med)",
        "omp_opus55_ood_nosig_1shot": "Claude Opus 5.5 OOD (med)",
    }
    return known.get(tag, tag.replace("_", " "))


def _weighted_agg(splits: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any] | None:
    present = [splits[s] for s in names if s in splits]
    if len(present) != len(names):
        return None
    n_tot = sum(m.get("n_total", 0) for m in present)
    if n_tot <= 0:
        return None
    fuzz_num = sum((m.get("fuzz_matched_pct") or 0.0) * m.get("n_total", 0) for m in present)
    r2i_num = sum((m.get("mean_r2i") or 0.0) * m.get("n_total", 0) for m in present)
    tok_vals = [(m.get("avg_gen_tokens"), m.get("n_total", 0)) for m in present if m.get("avg_gen_tokens") is not None]
    avg_tok = (
        round(sum(t * n for t, n in tok_vals) / sum(n for _, n in tok_vals), 1)
        if tok_vals and sum(n for _, n in tok_vals) > 0
        else None
    )
    cp_items = [(m.get("crash_absence_pct"), m.get("n_crash_parity") or 0) for m in present if m.get("crash_absence_pct") is not None and (m.get("n_crash_parity") or 0) > 0]
    ca_pct = (
        round(sum(v * n for v, n in cp_items) / sum(n for _, n in cp_items), 2)
        if cp_items
        else None
    )
    return {
        "n_total": n_tot,
        "fuzz_matched_pct": round(fuzz_num / n_tot, 2),
        "mean_r2i": round(r2i_num / n_tot, 2),
        "avg_gen_tokens": avg_tok,
        "crash_absence_pct": ca_pct,
    }


def _collect_evals() -> list[dict[str, Any]]:
    if not EVALS_DIR.exists():
        return []
    found_tags: list[str] = []
    for t in FEATURED_EVAL_TAGS:
        if (EVALS_DIR / t / "summary.json").exists():
            found_tags.append(t)
    for d in sorted(EVALS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or d.name in found_tags:
            continue
        if not (d / "summary.json").exists():
            continue
        if "7bench" in d.name:
            continue
        if any(d.name.startswith(pfx) for pfx in AUTO_INCLUDE_PREFIXES):
            found_tags.append(d.name)

    results: list[dict[str, Any]] = []
    for tag in found_tags:
        sp = EVALS_DIR / tag / "summary.json"
        data = _read_json(sp)
        if not isinstance(data, dict) or not data.get("splits"):
            continue
        splits = data["splits"]
        args = data.get("args") or {}
        ood_agg = _weighted_agg(splits, OOD_SPLITS)
        all8_agg = _weighted_agg(splits, ALL8_SPLITS)

        compact_splits: dict[str, Any] = {}
        for sname, sm in splits.items():
            compact_splits[sname] = {
                "n_total": sm.get("n_total"),
                "ship_re_com_pct": sm.get("ship_re_com_pct"),
                "ship_re_exe_pct": sm.get("ship_re_exe_pct"),
                "fuzz_build_pct": sm.get("fuzz_build_pct"),
                "fuzz_matched_pct": sm.get("fuzz_matched_pct"),
                "mean_r2i": sm.get("mean_r2i"),
                "asan_crash_pct": sm.get("asan_crash_pct"),
                "crash_parity_pct": sm.get("crash_parity_pct"),
                "crash_absence_pct": sm.get("crash_absence_pct"),
                "avg_gen_tokens": sm.get("avg_gen_tokens"),
                "budget_forced_count": sm.get("budget_forced_count"),
                "by_opt": sm.get("by_opt"),
            }
        results.append(
            {
                "tag": tag,
                "label": _pretty_eval_label(tag),
                "family": _classify_eval_family(tag),
                "effort": args.get("effort"),
                "mtime": sp.stat().st_mtime,
                "splits": compact_splits,
                "ood_454": ood_agg,
                "all_8bench": all8_agg,
            }
        )
    return results


def build_state_payload() -> dict[str, Any]:
    procs = _active_processes()
    runs = _collect_runs(procs)
    evals = _collect_evals()
    return {
        "generated_at": time.time(),
        "active_processes": procs,
        "runs": runs,
        "evals": evals,
        "frontier_notes": {
            "astra_ood_dedup_pct": 91.41,
            "opus55_ood_dedup_pct": 94.93,
        },
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # quiet access logs

    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            if not UI_HTML_PATH.exists():
                self._send_bytes(b"dashboard_ui.html missing", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                return
            self._send_bytes(UI_HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/state":
            payload = json.dumps(build_state_payload()).encode("utf-8")
            self._send_bytes(payload, "application/json; charset=utf-8")
            return
        self._send_bytes(b"Not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description="Live RL & Benchmark Telemetry Dashboard")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8088)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"[live_dashboard] Serving on http://{args.host}:{args.port} (repo={REPO_ROOT})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()

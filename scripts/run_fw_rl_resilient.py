#!/usr/bin/env python3
"""Auto-resuming supervisor for Fireworks Serverless RLVR (`train/train_rl_fireworks.py`).

Handles transient Wi-Fi drops / laptop sleep / Fireworks 10-minute session expiries:
- Watches live child logs for fatal dead-session errors (`trainer route not found`, `EXPIRED`)
  or non-zero exit codes.
- Waits for `api.fireworks.ai` connectivity to return, deletes any lingering non-expired session,
  reads the latest saved resumable training state (`last_state` + step) from `run_info.json`,
  and automatically restarts `train_rl_fireworks.py --init_state ... --resume_optimizer --start_step ...`
  until `max_steps` completes cleanly!
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def wait_for_fireworks(api_key: str, poll_s: float = 15.0) -> str:
    """Block until Fireworks control plane responds; return account ID."""
    url = "https://api.fireworks.ai/v1/accounts"
    while True:
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                accts = data.get("accounts") or []
                if accts:
                    return str(accts[0]["name"]).split("/")[-1]
        except Exception as e:
            print(f"[supervisor] Waiting for Fireworks API connectivity ({type(e).__name__})...", flush=True)
        time.sleep(poll_s)


def cleanup_active_sessions(api_key: str, account_id: str, base_model: str) -> None:
    """Delete any non-EXPIRED sessions for `base_model` so free-tier slot is guaranteed free."""
    url = f"https://api.fireworks.ai/v1/accounts/{account_id}/trainingSessions"
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for s in data.get("trainingSessions") or []:
            if s.get("state") != "EXPIRED" and s.get("baseModel") == base_model:
                sname = str(s["name"]).lstrip("/")
                print(f"[supervisor] Cleaning up leftover session {sname} (state={s.get('state')})...", flush=True)
                dreq = urllib.request.Request(
                    f"https://api.fireworks.ai/v1/{sname}",
                    method="DELETE",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                try:
                    urllib.request.urlopen(dreq, timeout=20).read()
                except Exception:
                    pass
    except Exception as e:
        print(f"[supervisor] cleanup_active_sessions warning: {e}", flush=True)


def find_latest_state(run_dir: Path, fallback_state: str, fallback_step: int) -> tuple[str, int, float, str]:
    """Read latest saved training state, step, and best dev checkpoint from run_dir/run_info.json."""
    ri_path = run_dir / "run_info.json"
    best_dev = -1.0
    best_state = ""
    if not ri_path.exists():
        return fallback_state, fallback_step, best_dev, best_state
    try:
        ri = json.loads(ri_path.read_text(encoding="utf-8"))
    except Exception:
        return fallback_state, fallback_step, best_dev, best_state

    if ri.get("best_dev_score") is not None:
        best_dev = float(ri["best_dev_score"])
    best_state = str(ri.get("best_state") or "")

    latest_state = fallback_state
    latest_step = fallback_step
    for ck in ri.get("checkpoints") or []:
        st = str(ck.get("state_path") or "").strip()
        stp = int(ck.get("step") or 0)
        if st and stp >= latest_step:
            latest_state = st
            latest_step = stp
    return latest_state, latest_step, best_dev, best_state


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-resuming supervisor for train_rl_fireworks.py")
    ap.add_argument("--base_run_name", required=True)
    ap.add_argument("--init_state", default="", help="Optional initial resumable state (empty = fresh base weights)")
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--max_steps", type=int, required=True)
    ap.add_argument("--skip_initial_step0_eval", action="store_true", help="Skip step-0 dev eval even on fresh attempt 1")
    ap.add_argument(
        "--fresh_initial_optimizer",
        action="store_true",
        help="When starting a new stage from --init_state at --start_step, load weights-only (no --resume_optimizer) until progress is saved",
    )
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--base_model", default="accounts/fireworks/models/glm-5p3-flash")
    ap.add_argument("--max_restarts", type=int, default=15)
    ap.add_argument("--python", default=sys.executable)
    args, extra_args = ap.parse_known_args()

    api_key = os.environ.get("FIREWORKS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is not set")

    out_root = Path(args.out_dir)
    cur_state = args.init_state
    cur_step = args.start_step
    overall_best_dev = -1.0
    overall_best_state = ""

    child: subprocess.Popen[str] | None = None

    def _forward_sig(signum: int, _frame) -> None:
        print(f"\n[supervisor] Caught signal {signum}; terminating child cleanly...", flush=True)
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _forward_sig)
    signal.signal(signal.SIGINT, _forward_sig)

    for attempt in range(1, args.max_restarts + 1):
        if cur_step >= args.max_steps:
            print(f"[supervisor] Reached target max_steps={args.max_steps}! Done.", flush=True)
            break

        acct = wait_for_fireworks(api_key)
        cleanup_active_sessions(api_key, acct, args.base_model)

        run_name = f"{args.base_run_name}_a{attempt}"
        run_dir = out_root / run_name

        cmd = [
            args.python,
            "-u",
            "train/train_rl_fireworks.py",
            "--run_name",
            run_name,
            "--out_dir",
            args.out_dir,
            "--start_step",
            str(cur_step),
            "--max_steps",
            str(args.max_steps),
        ]
        is_initial_stage_start = cur_step == args.start_step
        if cur_state:
            cmd.extend(["--init_state", cur_state])
            if not (args.fresh_initial_optimizer and is_initial_stage_start):
                cmd.append("--resume_optimizer")
        if (not is_initial_stage_start) or args.skip_initial_step0_eval:
            cmd.append("--skip_step0_eval")
        cmd.extend(extra_args)
        # Wrap in systemd-inhibit if available and permitted so laptop idle sleep doesn't kill the session
        inhibit = shutil.which("systemd-inhibit")
        if inhibit:
            probe = subprocess.run(
                [inhibit, "--what=idle:sleep", "--who=rosetta-rl", "--why=probe", "--mode=block", "true"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if probe.returncode == 0:
                cmd = [inhibit, "--what=idle:sleep", "--who=rosetta-rl", "--why=Fireworks RLVR training", "--mode=block", *cmd]

        print(
            f"\n[supervisor] Attempt {attempt}/{args.max_restarts}: launching {run_name} "
            f"from step={cur_step} state={cur_state} -> max_steps={args.max_steps}",
            flush=True,
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = "."
        child = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        dead_session_hits = 0
        assert child.stdout is not None
        for line in child.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if "trainer route not found" in line or "training session expired" in line:
                dead_session_hits += 1
                if dead_session_hits >= 2:
                    print(
                        "[supervisor] Detected expired Fireworks session (`trainer route not found`); "
                        "terminating stale worker for instant auto-resume!",
                        flush=True,
                    )
                    child.terminate()
                    break

        try:
            rc = child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            rc = child.wait()

        # Check latest saved checkpoint in this attempt's run_dir
        new_state, new_step, att_best_dev, att_best_state = find_latest_state(run_dir, cur_state, cur_step)
        if att_best_dev > overall_best_dev and att_best_state:
            overall_best_dev = att_best_dev
            overall_best_state = att_best_state

        print(
            f"[supervisor] Attempt {attempt} exited rc={rc} | latest_step={new_step} latest_state={new_state} "
            f"| best_dev={overall_best_dev:.4f} best_state={overall_best_state}",
            flush=True,
        )
        cur_state = new_state
        cur_step = new_step

        if rc == 0 and cur_step >= args.max_steps:
            print(f"[supervisor] Training completed cleanly at step {cur_step}!", flush=True)
            break

        # Also check if final_state was written cleanly
        ri_p = run_dir / "run_info.json"
        if ri_p.exists():
            try:
                ri = json.loads(ri_p.read_text(encoding="utf-8"))
                if ri.get("status") == "completed":
                    print(f"[supervisor] Run marked completed! final_state={ri.get('final_state')}", flush=True)
                    break
            except Exception:
                pass

        print("[supervisor] Sleeping 10s before auto-resuming...", flush=True)
        time.sleep(10.0)


if __name__ == "__main__":
    main()

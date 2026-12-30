"""Unit tests for `scripts/eval_glm53_max_parallel.py` (offline, zero API calls)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.eval_glm53_max_parallel import (
    ALL_NINE_SPLITS,
    DEFAULT_ROSETTA_S90_STATE,
    EIGHT_BENCH_ALL_SPLITS,
    OOD_454_SPLITS,
    SplitJobSpec,
    assert_strict_free_tier,
    build_arg_parser,
    build_nine_benchmark_plan,
    compute_rosetta_aggregates,
    evaluate_all_splits_parallel_async,
    find_active_model_sessions,
    wait_for_free_session_slot,
)
from tests.test_fireworks_rl import FakeGLMTokenizer
from train.fireworks_utils import SampledTrajectory, resolve_model_spec

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_strict_free_tier_guard() -> None:
    assert assert_strict_free_tier("free") == "free"
    assert assert_strict_free_tier("FREE") == "free"
    with pytest.raises(ValueError, match="Refusing non-free"):
        assert_strict_free_tier("paid")
    assert assert_strict_free_tier("paid", allow_paid=True) == "paid"


def test_build_nine_benchmark_plan_track_b_asm_routing() -> None:
    ds_dir = REPO_ROOT / "datasets_built"
    plan = build_nine_benchmark_plan(ds_dir)
    assert [p.name for p in plan] == list(ALL_NINE_SPLITS)
    by_name = {p.name: p for p in plan}
    assert by_name["humaneval_track_b"].include_asm is True
    for name, spec in by_name.items():
        assert spec.no_signature is True
        assert spec.include_param_regs is True
        if name != "humaneval_track_b":
            assert spec.include_asm is False


def test_find_active_model_sessions_and_read_only_slot_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    sessions_busy = [
        {
            "name": "accounts/rcx86/trainingSessions/ts-orphan",
            "state": "TRAINING_SESSION_STATE_UNSPECIFIED",
            "baseModel": "",
        },
        {
            "name": "accounts/rcx86/trainingSessions/ts-dead",
            "state": "DELETED",
            "baseModel": "accounts/fireworks/models/glm-5p3-flash",
        },
        {
            "name": "accounts/rcx86/trainingSessions/ts-live",
            "state": "READY",
            "baseModel": "accounts/fireworks/models/glm-5p3-flash",
        },
    ]
    act = find_active_model_sessions(sessions_busy, "accounts/fireworks/models/glm-5p3-flash")
    assert len(act) == 1 and act[0]["name"].endswith("ts-live")

    calls = 0

    def fake_get_acct(_k: str) -> str:
        return "rcx86"

    def fake_list(_k: str, _acct: str) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        return sessions_busy if calls < 3 else [sessions_busy[0], sessions_busy[1]]

    monkeypatch.setattr("scripts.eval_glm53_max_parallel.get_account_id", fake_get_acct)
    monkeypatch.setattr("scripts.eval_glm53_max_parallel.list_training_sessions", fake_list)
    sleeps: list[float] = []
    acct = wait_for_free_session_slot(
        "dummy_key",
        base_model="accounts/fireworks/models/glm-5p3-flash",
        poll_seconds=5.0,
        sleep_fn=sleeps.append,
    )
    assert acct == "rcx86"
    assert calls == 3
    assert sleeps == [5.0, 5.0]


def test_compute_rosetta_aggregates_exact_counts() -> None:
    splits: dict[str, dict[str, Any]] = {}
    for sp in OOD_454_SPLITS:
        splits[sp] = {
            "n_total": 100,
            "n_fuzz": 100,
            "fuzz_matched_pct": 90.0,
            "fuzz_build_pct": 95.0,
            "n_shipped": 0,
            "n_crash_parity": 10,
            "crash_parity_pct": 80.0,
            "total_tokens_t1": 500000,
            "budget_forced_count": 2,
            "gen_errors": 0,
        }
    for sp in EIGHT_BENCH_ALL_SPLITS:
        if sp not in splits:
            splits[sp] = {
                "n_total": 50,
                "n_fuzz": 50,
                "fuzz_matched_pct": 80.0,
                "fuzz_build_pct": 90.0,
                "n_shipped": 50,
                "ship_re_exe_pct": 84.0,
                "ship_re_com_pct": 92.0,
                "n_crash_parity": 0,
                "total_tokens_t1": 200000,
                "budget_forced_count": 1,
                "gen_errors": 0,
            }
    splits["humaneval_track_b"] = {
        "n_total": 656,
        "n_fuzz": 656,
        "fuzz_matched_pct": 92.68,
        "fuzz_build_pct": 98.0,
        "n_shipped": 656,
        "ship_re_exe_pct": 94.21,
        "ship_re_com_pct": 98.5,
        "n_crash_parity": 0,
        "total_tokens_t1": 3268848,
        "budget_forced_count": 5,
        "gen_errors": 0,
    }
    agg = compute_rosetta_aggregates(splits)
    assert agg["ood_454"]["n_total"] == 400
    assert agg["ood_454"]["fuzz_matched_count"] == 360
    assert agg["ood_454"]["fuzz_matched_pct"] == 90.0
    assert agg["ood_454"]["crash_parity_kept_count"] == 32
    assert agg["eight_bench_1481"]["n_total"] == 600
    assert agg["eight_bench_1481"]["fuzz_matched_count"] == 520
    assert agg["track_b_656"]["ship_re_exe_pct"] == 94.21


def _module_fake_worker(row: dict[str, Any], cands: list[str], **kwargs: Any) -> dict[str, Any]:
    ok = "return x + 1" in cands[0]
    g = {
        "task_id": row["task_id"],
        "opt": "O2",
        "code": cands[0],
        "ship_err": "",
        "ship_compiled": ok,
        "ship_passed": ok,
        "fuzz_applicable": True,
        "fuzz_compiled": ok,
        "fuzz_all_match": ok,
        "fuzz_reward": 1.0 if ok else 0.0,
        "asan_crash": False,
        "n_crash_cases": 0,
        "crash_absence": False,
        "crash_parity_rate": 1.0,
        "r2i": 92.0,
        "inventions": 0,
        "inv_fields": 0,
        "inv_types": 0,
        "inv_callees": 0,
    }
    return {
        "task_id": row["task_id"],
        "opt": "O2",
        "greedy": g,
        "pass_at_k_ship": ok,
        "pass_at_k_fuzz": ok,
    }


def test_parallel_split_runner_caches_and_runs_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tok = FakeGLMTokenizer()
    spec = resolve_model_spec("glm-5p3-flash")

    sp_a = tmp_path / "eval_realworld_cve.jsonl"
    sp_b = tmp_path / "eval_humaneval_track_b.jsonl"
    sp_c = tmp_path / "eval_mbpp.jsonl"
    row_template = {
        "func_name": "add_one",
        "signature": "int add_one(int x)",
        "ghidra_pseudo": "int add_one(int param_1) { return param_1 + 1; }",
        "asm": "lea eax, [rdi+1]\nret",
        "param_regs": ["rdi:int"],
    }
    sp_a.write_text(json.dumps({**row_template, "task_id": "a1"}) + "\n", encoding="utf-8")
    sp_b.write_text(json.dumps({**row_template, "task_id": "b1"}) + "\n", encoding="utf-8")
    sp_c.write_text(json.dumps({**row_template, "task_id": "c1"}) + "\n", encoding="utf-8")

    # Pass Tier-2 mbpp FIRST in `plan` to verify priority-tier scheduling dispatches OOD-454 -> Track B -> 8-Bench rest!
    plan = [
        SplitJobSpec("mbpp", sp_c, no_signature=True, include_param_regs=True, include_asm=False),
        SplitJobSpec("humaneval_track_b", sp_b, no_signature=True, include_param_regs=True, include_asm=True),
        SplitJobSpec("realworld_cve", sp_a, no_signature=True, include_param_regs=True, include_asm=False),
    ]

    sample_order: list[int] = []

    async def fake_sample_prompt_async(sampler: Any, prompt_ids: list[int], **kwargs: Any) -> list[SampledTrajectory]:
        sample_order.append(len(prompt_ids))
        await asyncio.sleep(0.01)
        c_toks = tok.encode("<think>plan</think>int add_one(int x) { return x + 1; }<|endoftext|>")
        return [SampledTrajectory(tokens=c_toks, logprobs=[-0.1] * len(c_toks), finish_reason="stop")]

    monkeypatch.setattr("scripts.eval_glm53_max_parallel.sample_prompt_async", fake_sample_prompt_async)
    monkeypatch.setattr("scripts.eval_glm53_max_parallel._eval_one_row_worker", _module_fake_worker)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    summary_path = out_dir / "summary.json"
    summary_doc: dict[str, Any] = {"tag": "unit", "splits": {}, "aggregates": {}}

    res = asyncio.run(
        evaluate_all_splits_parallel_async(
            plan,
            sampler=object(),
            tokenizer=tok,
            model_spec=spec,
            reasoning_effort="max",
            direct_mode=False,
            budget_forcing=True,
            bf_max_tokens=1600,
            max_tokens=24576,
            k=1,
            max_rows=0,
            max_inflight=1,
            workers=1,
            http_timeout=30.0,
            sample_retries=1,
            out_dir=out_dir,
            no_cache=False,
            init_state=DEFAULT_ROSETTA_S90_STATE,
            training_tier="free",
            summary_doc=summary_doc,
            summary_path=summary_path,
        )
    )
    assert set(res.keys()) == {"realworld_cve", "humaneval_track_b", "mbpp"}
    assert len(sample_order) == 3
    assert sample_order[1] > sample_order[0] and sample_order[1] > sample_order[2]
    assert res["realworld_cve"]["fuzz_matched_pct"] == 100.0
    assert res["humaneval_track_b"]["ship_re_exe_pct"] == 100.0
    assert (out_dir / "realworld_cve_gens.jsonl").exists()
    assert (out_dir / "humaneval_track_b_gens.jsonl").exists()
    saved = json.loads(summary_path.read_text(encoding="utf-8"))
    assert saved["splits"]["humaneval_track_b"]["include_asm"] is True
    assert saved["splits"]["realworld_cve"]["include_asm"] is False

    ap = build_arg_parser()
    parsed = ap.parse_args([])
    assert parsed.reasoning_effort == "max"
    assert parsed.max_tokens == 24576
    assert parsed.bf_max_tokens == 1600
    assert parsed.max_inflight == 20
    assert parsed.http_timeout == 1200.0
    assert parsed.training_tier == "free"
    assert parsed.lora_rank == 32 and parsed.lora_alpha == 32


def test_bf_pass2_holds_same_semaphore_lease_and_finishes_before_later_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for #260: pass-2 Budget Forcing MUST execute under the same `sem` lease
    immediately after pass-1 (never pushed behind queued tasks in the same or later tiers!).
    """
    tok = FakeGLMTokenizer()
    spec = resolve_model_spec("glm-5p3-flash")

    sp_ood = tmp_path / "eval_realworld_cve.jsonl"
    sp_tb = tmp_path / "eval_humaneval_track_b.jsonl"
    row_base = {
        "func_name": "add_one",
        "signature": "int add_one(int x)",
        "ghidra_pseudo": "int add_one(int param_1) { return param_1 + 1; }",
        "asm": "lea eax, [rdi+1]\nret",
        "param_regs": ["rdi:int"],
    }
    # 2 rows in OOD Tier 0 (first row triggers unclosed <think> >= 32 tokens -> BF pass-2!) + 1 row in Track B Tier 1
    sp_ood.write_text(
        json.dumps({**row_base, "task_id": "ood_bf_1"}) + "\n"
        + json.dumps({**row_base, "task_id": "ood_clean_2", "ghidra_pseudo": "int add_one(int p) { return p + 1 + 0; }"}) + "\n",
        encoding="utf-8",
    )
    sp_tb.write_text(json.dumps({**row_base, "task_id": "tb_1"}) + "\n", encoding="utf-8")

    plan = [
        SplitJobSpec("realworld_cve", sp_ood, no_signature=True, include_param_regs=True, include_asm=False),
        SplitJobSpec("humaneval_track_b", sp_tb, no_signature=True, include_param_regs=True, include_asm=True),
    ]

    call_log: list[str] = []

    async def fake_sample_prompt_async(sampler: Any, prompt_ids: list[int], **kwargs: Any) -> list[SampledTrajectory]:
        await asyncio.sleep(0.01)
        decoded_prompt = tok.decode(prompt_ids)
        # Detect BF pass-2 continuation prompt (contains GLM53_THINK_CLOSE_ID from bf_close_tokens)
        if spec.think_close_id in prompt_ids:
            call_log.append("ood_bf_1_pass2")
            c2 = tok.encode("int add_one(int x) { return x + 1; }<|endoftext|>")
            return [SampledTrajectory(tokens=c2, logprobs=[-0.1] * len(c2), finish_reason="stop")]
        if len(call_log) == 0:
            call_log.append("ood_bf_1_pass1")
            # Unclosed <think> with >= 32 tokens triggers BF pass-2!
            long_think = " ".join(["thinking"] * 40)
            c1 = tok.encode(f"<think>{long_think}")
            assert len(c1) >= 32 and spec.think_close_id not in c1
            return [SampledTrajectory(tokens=c1, logprobs=[-0.1] * len(c1), finish_reason="length")]
        if "lea eax" in decoded_prompt:
            call_log.append("tb_1_pass1")
        else:
            call_log.append("ood_clean_2_pass1")
        c_ok = tok.encode("<think>ok</think>int add_one(int x) { return x + 1; }<|endoftext|>")
        return [SampledTrajectory(tokens=c_ok, logprobs=[-0.1] * len(c_ok), finish_reason="stop")]

    monkeypatch.setattr("scripts.eval_glm53_max_parallel.sample_prompt_async", fake_sample_prompt_async)
    monkeypatch.setattr("scripts.eval_glm53_max_parallel._eval_one_row_worker", _module_fake_worker)

    out_dir = tmp_path / "out_bf"
    out_dir.mkdir()
    summary_path = out_dir / "summary.json"
    summary_doc: dict[str, Any] = {"tag": "bf_unit", "splits": {}, "aggregates": {}}

    res = asyncio.run(
        evaluate_all_splits_parallel_async(
            plan,
            sampler=object(),
            tokenizer=tok,
            model_spec=spec,
            reasoning_effort="max",
            direct_mode=False,
            budget_forcing=True,
            bf_max_tokens=1600,
            max_tokens=24576,
            k=1,
            max_rows=0,
            max_inflight=1,
            workers=1,
            http_timeout=30.0,
            sample_retries=1,
            out_dir=out_dir,
            no_cache=False,
            init_state=DEFAULT_ROSETTA_S90_STATE,
            training_tier="free",
            summary_doc=summary_doc,
            summary_path=summary_path,
        )
    )
    # With single-lease `sem` + sequential tier barrier:
    # `ood_bf_1_pass2` MUST run immediately as call_log[1], BEFORE `ood_clean_2_pass1` AND BEFORE `tb_1_pass1`!
    assert call_log == ["ood_bf_1_pass1", "ood_bf_1_pass2", "ood_clean_2_pass1", "tb_1_pass1"], call_log
    assert res["realworld_cve"]["budget_forced_count"] == 1
    assert res["realworld_cve"]["fuzz_matched_pct"] == 100.0
    assert res["humaneval_track_b"]["fuzz_matched_pct"] == 100.0

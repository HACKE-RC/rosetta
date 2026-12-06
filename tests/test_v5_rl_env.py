"""Unit tests for DecompVerify-RL v5 reward shaping, binary dict inputs, and trainer helpers."""

from __future__ import annotations

import pytest
from tinker import types

from decomp_verify.reward import RewardBreakdown, RewardConfig, TaskSpec, _build_eval_inputs, score_candidate, score_group
from decomp_verify.signatures import parse_c_signature
from train.train_rl import (
    _select_group_effort,
    apply_kl_anchor_to_datums,
    build_bf_gspo_datum,
    compute_concise_bonuses,
    compute_initial_task_weight,
    scale_seq_normalized_advantages,
    split_groups_into_substeps,
)


def _make_sample_task() -> TaskSpec:
    ref_code = """
int count_pos(int *arr, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] > 0) s += arr[i];
    }
    return s;
}
""".strip()
    ghidra_code = """
int count_pos(int *param_1, int param_2) {
    int local_10 = 0;
    int local_14 = 0;
    while (local_14 < param_2) {
        if (0 < *(int *)((long)param_1 + (long)local_14 * 4)) {
            local_10 = local_10 + *(int *)((long)param_1 + (long)local_14 * 4);
        }
        local_14 = local_14 + 1;
    }
    return local_10;
}
""".strip()
    sig = parse_c_signature(ref_code, target_name="count_pos")
    assert sig is not None
    return TaskSpec(
        task_id="test_count_pos",
        func_name="count_pos",
        signature=sig,
        ref_code=ref_code,
        ghidra_code=ghidra_code,
        opt_level="O0",
    )


def test_v4_defaults_unchanged():
    cfg = RewardConfig()
    assert cfg.exact_match_bonus == 0.0
    assert cfg.asan_normal_crash_penalty == 0.0
    assert cfg.strict_artifact_decay is False
    assert cfg.graded_same_tu_sig is False
    assert cfg.use_dict_train_inputs is False


def test_v5_graded_same_tu_sig_vs_clean():
    task = _make_sample_task()
    v5_cfg = RewardConfig(
        compile_bonus=0.10,
        behaviour_weight=0.55,
        exact_match_bonus=0.18,
        readability_weight=0.17,
        asan_normal_crash_penalty=0.10,
        strict_artifact_decay=True,
        enforce_same_tu_sig=True,
        graded_same_tu_sig=True,
        n_fuzz_inputs=6,
        n_fresh_inputs=6,
    )
    # Wrong ABI signature (long instead of int *), yet matches runtime logic
    wrong_sig = """
int count_pos(long arr, int n) {
    int s = 0;
    int *p = (int *)arr;
    for (int i = 0; i < n; i++) {
        if (p[i] > 0) s += p[i];
    }
    return s;
}
"""
    clean_sig = """
int count_pos(const int *arr, int n) {
    int s = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] > 0) s += arr[i];
    }
    return s;
}
"""
    rb_wrong = score_candidate(wrong_sig, task, step_seed=1, cfg=v5_cfg, split="train", is_raw_code=True)
    rb_clean = score_candidate(clean_sig, task, step_seed=1, cfg=v5_cfg, split="train", is_raw_code=True)

    assert rb_wrong.compiled is True
    assert rb_wrong.sig_ok is False
    assert rb_wrong.all_match is False
    assert 0.10 <= rb_wrong.total_reward <= 0.55

    assert rb_clean.compiled is True
    assert rb_clean.sig_ok is True
    assert rb_clean.all_match is True
    assert rb_clean.total_reward > 0.90


def test_v5_strict_artifact_decay_and_dict_inputs():
    task = _make_sample_task()
    v5_cfg = RewardConfig(
        compile_bonus=0.10,
        behaviour_weight=0.55,
        exact_match_bonus=0.18,
        readability_weight=0.17,
        strict_artifact_decay=True,
        use_dict_train_inputs=True,
        n_dict_inputs=8,
        n_fuzz_inputs=4,
        n_fresh_inputs=4,
    )
    all_inps, n_norm = _build_eval_inputs(task, step_seed=42, cfg=v5_cfg, split="train")
    assert n_norm >= 8
    assert len(all_inps) == n_norm

    dirty = """
int count_pos(int *param_1, int param_2) {
    int local_10 = 0;
    for (int i = 0; i < param_2; i++) {
        if (param_1[i] > 0) local_10 += param_1[i];
    }
    return local_10;
}
"""
    clean = """
int count_pos(int *arr, int n) {
    int total = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] > 0) total += arr[i];
    }
    return total;
}
"""
    rbs = score_group([dirty, clean], task, step_seed=42, cfg=v5_cfg, split="train")
    assert rbs[0].all_match and rbs[1].all_match
    assert rbs[0].cand_ghidra_artifacts >= 3
    assert rbs[1].cand_ghidra_artifacts == 0
    assert rbs[1].total_reward > rbs[0].total_reward + 0.08


def test_v5_asan_normal_crash_penalty():
    task = _make_sample_task()
    v5_cfg = RewardConfig(
        compile_bonus=0.10,
        behaviour_weight=0.55,
        exact_match_bonus=0.18,
        readability_weight=0.17,
        asan_normal_crash_penalty=0.10,
        n_fuzz_inputs=6,
        n_fresh_inputs=6,
    )
    crashy = """
int count_pos(int *arr, int n) {
    volatile int *bad = (int *)0;
    return *bad + arr[0] + n;
}
"""
    rb = score_candidate(crashy, task, step_seed=7, cfg=v5_cfg, split="train", is_raw_code=True)
    assert rb.compiled is True
    assert rb.n_cand_crashes > 0
    assert rb.total_reward == 0.0  # 0.10 compile_bonus - 0.10 asan_normal_crash_penalty = 0.0


def test_bf_gspo_datum_masks_cue_tokens():
    prompt = types.ModelInput.from_ints([1, 2, 3, 4])
    full_tokens = [10, 11, 12, 999, 200004, 20, 21]
    full_logprobs = [-0.1, -0.2, -0.3, 0.0, 0.0, -0.4, -0.5]
    token_mask = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]

    datum = build_bf_gspo_datum(prompt, full_tokens, full_logprobs, token_mask, 0.5, loss_fn="gspo")
    ob_len = prompt.length - 1
    assert datum.model_input.length == ob_len + len(full_tokens)
    mask_t = datum.loss_fn_inputs["sequence_ratio_mask"].to_torch().tolist()
    adv_t = datum.loss_fn_inputs["advantages"].to_torch().tolist()
    assert len(mask_t) == len(adv_t) == datum.model_input.length
    assert mask_t[:ob_len] == [0.0] * ob_len
    assert mask_t[ob_len:] == token_mask
    assert adv_t[ob_len + 3] == 0.0 and adv_t[ob_len + 4] == 0.0
    assert adv_t[ob_len] == pytest.approx(0.5)
    assert adv_t[ob_len + 5] == pytest.approx(0.5)


def test_concise_bonus_and_effort_selection():
    rb_clean = RewardBreakdown(total_reward=0.95, compiled=True, all_match=True, sig_ok=True, readability_gain=0.98)
    rb_dirty = RewardBreakdown(total_reward=0.90, compiled=True, all_match=True, sig_ok=True, readability_gain=0.50)
    bonuses = compute_concise_bonuses(
        [rb_clean, rb_clean, rb_dirty],
        [[1] * 200, [1] * 600, [1] * 100],
        [False, False, False],
        concise_bonus=0.04,
    )
    assert bonuses[0] == pytest.approx(0.04)
    assert bonuses[1] == pytest.approx(0.0)
    assert bonuses[2] == pytest.approx(0.0)  # excluded because readability_gain < 0.85

    e1 = _select_group_effort(0.45, [0.35, 0.55], seed=42, step=1, task_id="t1")
    assert e1 in (0.35, 0.55)
    assert e1 == _select_group_effort(0.45, [0.35, 0.55], seed=42, step=1, task_id="t1")


def test_stage2_arch_rodata_boost_weights():
    arm_cp = {"arch": "aarch64", "source_slice": "crash_parity", "rodata": {}}
    arm_plain = {"arch": "aarch64", "source_slice": "synth_algo_v3", "rodata": {}}
    rodata_row = {"arch": "x86_64", "source_slice": "zerocontam", "rodata": {"DAT_001": "0x12"}}
    plain_easy = {"arch": "x86_64", "source_slice": "synth_algo_v3", "rodata": {}}

    # Default off preserves exact v5 behavior
    assert compute_initial_task_weight(arm_cp, True, arch_rodata_boost=False) == 2.0
    assert compute_initial_task_weight(plain_easy, False, arch_rodata_boost=False) == 1.0

    # Stage-2 boost prioritizes ARM64 + CrashParity + rodata
    assert compute_initial_task_weight(arm_cp, True, arch_rodata_boost=True) == 3.5
    assert compute_initial_task_weight(arm_plain, False, arch_rodata_boost=True) == 3.0
    assert compute_initial_task_weight(rodata_row, False, arch_rodata_boost=True) == 2.5
    assert compute_initial_task_weight(plain_easy, True, arch_rodata_boost=True) == 2.0
    assert compute_initial_task_weight(plain_easy, False, arch_rodata_boost=True) == 1.0


def test_v6_seq_norm_advantages_and_substep_splitting():
    # Long failing rollout (400 tokens) vs short passing rollout (100 tokens)
    advs = [0.4, -0.4]
    masks = [[1.0] * 100, [1.0] * 400]
    scaled = scale_seq_normalized_advantages(advs, masks)
    # Total token-weighted gradient should be balanced instead of 4x skewed toward the long failure!
    pos_grad = scaled[0] * 100
    neg_grad = abs(scaled[1]) * 400
    assert pos_grad == pytest.approx(neg_grad, rel=1e-5)
    assert scaled[0] > advs[0]
    assert abs(scaled[1]) < abs(advs[1])

    # Intact group splitting across 2 substeps
    g1, g2, g3 = ["a1", "a2"], ["b1", "b2"], ["c1", "c2"]
    subs = split_groups_into_substeps([g1, g2, g3], num_substeps=2)  # type: ignore[arg-type]
    assert len(subs) == 2
    assert subs[0] == ["a1", "a2", "c1", "c2"]
    assert subs[1] == ["b1", "b2"]


def test_kl_anchor_penalizes_drifted_tokens_and_respects_mask():
    prompt = types.ModelInput.from_ints([1, 2, 3])  # ob_len = 2
    toks = [10, 11, 999, 12]
    lps = [-0.1, -2.0, 0.0, -0.5]
    mask = [1.0, 1.0, 0.0, 1.0]  # token idx=2 masked (e.g., BF cue)
    d = build_bf_gspo_datum(prompt, toks, lps, mask, 0.2, loss_fn="gspo")
    # ref_lps length = (ob_len + len(toks)) + 1 = 7 (index 0 is None)
    # token 0 drifted UP (samp=-0.1 > ref=-2.1 => diff=+2.0)
    # token 1 drifted DOWN (samp=-2.0 < ref=-0.5 => diff=-1.5)
    # token 3 matched ref (samp=-0.5 == ref=-0.5 => diff=0.0)
    ref_lps = [None, 0.0, 0.0, -2.1, -0.5, 0.0, -0.5]
    m = apply_kl_anchor_to_datums([d], [ref_lps], kl_coef=0.1)
    assert "kl/policy_ref" in m
    adv = d.loss_fn_inputs["advantages"].to_torch().tolist()
    # Prompt and masked BF cue must remain strictly 0.0
    assert adv[0] == 0.0 and adv[1] == 0.0 and adv[4] == 0.0
    # Upward-drifted token 0 (pos=2) gets NEGATIVE KL push; downward token 1 (pos=3) gets POSITIVE KL push
    assert adv[2] < 0.2
    assert adv[3] > 0.2

"""Unit tests for Decomp-SDPO privileged self-distillation datum construction and curriculum."""

from __future__ import annotations

import pytest
from tinker import types

from decomp_verify.reward import TaskSpec
from decomp_verify.signatures import parse_c_signature
from train.train_sdpo import (
    build_privileged_teacher_messages,
    build_sdpo_topk_datum,
    compute_sdpo_task_weight,
)


def test_sdpo_privileged_teacher_prompt_preserves_student():
    ref = "int f(int x) { return x / 2; }"
    sig = parse_c_signature(ref, target_name="f")
    assert sig is not None
    ts = TaskSpec(task_id="t1", func_name="f", signature=sig, ref_code=ref, ghidra_code=ref, crash_inputs=[b"\x00"])
    s_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "ghidra prompt"}]
    t_msgs = build_privileged_teacher_messages(s_msgs, {"sig_proto": "int f(int x)"}, ts, failure_diag="ASAN crash")

    # Student messages must NEVER be mutated
    assert s_msgs[1]["content"] == "ghidra prompt"
    assert ref in t_msgs[1]["content"]
    assert "ASAN crash" in t_msgs[1]["content"]
    assert "vulnerability/crash" in t_msgs[1]["content"]


def test_sdpo_topk_datum_exact_alignment_and_bf_masking():
    student_prompt = types.ModelInput.from_ints([10, 11, 12, 13])  # P = 4, ob_len = 3
    full_tokens = [100, 101, 102, 103, 999, 200004, 104, 105]      # L = 8
    token_mask = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]          # cue tokens at j=4,5 masked!
    teacher_prompt_len = 7

    # Construct distinct top-K entries at each teacher position so we verify exact 1-to-1 alignment!
    topk_all = [None] * teacher_prompt_len
    for j in range(len(full_tokens)):
        topk_all.append([(500 + j, -0.1), (600 + j, -2.0)])

    datum, stats = build_sdpo_topk_datum(
        student_prompt,
        full_tokens,
        token_mask,
        teacher_prompt_len,
        topk_all,
        topk=4,
        rollout_weight=1.0,
        skip_first_n=2,
        seq_norm_ref_len=64,
    )
    assert datum is not None
    assert datum.model_input.length == 3 + 8
    tgt = datum.loss_fn_inputs["target_tokens"].to_torch()
    wts = datum.loss_fn_inputs["weights"].to_torch()
    assert tgt.shape == (11, 4)
    assert wts.shape == (11, 4)

    # Prompt positions (0..2) and first 2 completion tokens (j=0,1 => pos=3,4) must be 0
    assert wts[:5].sum().item() == 0.0
    # j=2 (pos=5) and j=3 (pos=6) must align to teacher j=2, j=3
    assert tgt[5, 0].item() == 502
    assert tgt[6, 0].item() == 503
    assert wts[5].sum().item() == pytest.approx(1.0, rel=1e-4)
    # BF cue positions j=4,5 (pos=7,8) must be strictly 0!
    assert wts[7].sum().item() == 0.0
    assert wts[8].sum().item() == 0.0
    # Post-cue continuation j=6,7 (pos=9,10) must align to teacher j=6, j=7
    assert tgt[9, 0].item() == 506
    assert tgt[10, 0].item() == 507
    assert stats["positions"] == 4.0


def test_sdpo_hard_curriculum_weights():
    arm_cp_o2 = {"opt": "O2", "arch": "aarch64", "source_slice": "crash_parity", "ghidra_pseudo": "x", "rodata": {}}
    rodata_o2 = {"opt": "O2", "arch": "x86_64", "source_slice": "zerocontam", "ghidra_pseudo": "x", "rodata": {"a": "1"}}
    easy_o0 = {"opt": "O0", "arch": "x86_64", "source_slice": "synth_algo_v3", "ghidra_pseudo": "int f(int x){return x;}", "rodata": {}}

    assert compute_sdpo_task_weight(arm_cp_o2) == 5.0
    assert compute_sdpo_task_weight(rodata_o2) == 4.0
    assert compute_sdpo_task_weight(easy_o0) == 0.5

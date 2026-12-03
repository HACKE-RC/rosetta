"""Unit and integration tests for v3 prompt upgrades, mixed-prompt RL, and joint CEGAR-RL."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decomp_verify.reward import RewardConfig, TaskSpec
from decomp_verify.signatures import parse_c_signature
from train.prompts import (
    apply_ghidra_dialect_augmentation,
    build_cegar_repair_messages,
    build_cleanup_messages,
)
from train.train_cegar_rl import (
    _probe_t1_worker,
    _score_group_worker as cegar_score_group_worker,
)
from train.train_rl import (
    PromptMixConfig,
    _score_group_worker as rl_score_group_worker,
    build_mixed_cleanup_messages,
)


def _make_sample_row_and_task() -> tuple[dict, TaskSpec]:
    ref_code = (
        "float func0(const float *arr, int n) {\n"
        "    float s = 0.0f;\n"
        "    for (int i = 0; i < n; i++) s += arr[i];\n"
        "    return s;\n"
        "}\n"
    )
    ghidra_pseudo = (
        "undefined4 func0(long param_1, int param_2)\n"
        "{\n"
        "  float fVar1;\n"
        "  int iVar2;\n"
        "  fVar1 = 0.0;\n"
        "  for (iVar2 = 0; iVar2 < param_2; iVar2 = iVar2 + 1) {\n"
        "    fVar1 = fVar1 + *(float *)(param_1 + (long)iVar2 * 4);\n"
        "  }\n"
        "  return fVar1;\n"
        "}\n"
    )
    sig = parse_c_signature(ref_code, target_name="func0")
    assert sig is not None and sig.supported
    row = {
        "task_id": "test_v3_sum_O2",
        "func_name": "func0",
        "sig_proto": "float func0(const float *arr, int n)",
        "ref_code": ref_code,
        "ghidra_pseudo": ghidra_pseudo,
        "extra_deps": "",
        "rodata": {"DAT_00102000": "0.0f"},
        "param_regs": ["param_1 (long) @ RDI:8", "param_2 (int) @ ESI:4"],
        "stack_layout": ["local_10 (4B) @ -0x10"],
        "asm": "00101140: xorps xmm0, xmm0\n00101143: ret",
        "arch": "x86_64",
        "opt": "O2",
    }
    task = TaskSpec(
        task_id=row["task_id"],
        func_name="func0",
        signature=sig,
        ref_code=ref_code,
        ghidra_code=ghidra_pseudo,
        extra_deps="",
        opt_level="O2",
        rodata=dict(row["rodata"]),
    )
    return row, task


def test_build_cleanup_messages_all_combinations():
    row, _ = _make_sample_row_and_task()

    # 1. Full sig + rodata + param_regs + asm
    m_full = build_cleanup_messages(
        row["ghidra_pseudo"],
        target_signature=row["sig_proto"],
        rodata=row["rodata"],
        stack_layout=row["stack_layout"],
        arch="x86_64",
        asm_snippet=row["asm"],
        param_regs=row["param_regs"],
    )
    u_full = m_full[1]["content"]
    assert "Target C signature (must match exactly):" in u_full
    assert "Referenced .rodata constants:" in u_full
    assert "Binary ABI parameter register storage" in u_full
    assert "param_1 (long) @ RDI:8" in u_full
    assert "Disassembly snippet (x86_64)" in u_full
    assert "xorps xmm0, xmm0" in u_full
    assert "Target function name:" not in u_full

    # 2. Zero-signature + target_func_name + param_regs (no target_signature)
    m_nosig = build_cleanup_messages(
        row["ghidra_pseudo"],
        target_signature=None,
        arch="x86_64",
        param_regs=row["param_regs"],
        target_func_name="func0",
    )
    u_nosig = m_nosig[1]["content"]
    assert "zero-signature mode" in u_nosig
    assert "Target function name: func0 (infer the exact C return type and parameter types/order from the binary)" in u_nosig
    assert "Binary ABI parameter register storage" in u_nosig
    assert "Target C signature" not in u_nosig

    # 3. Legacy args only (100% backward compatible)
    m_legacy = build_cleanup_messages(
        "int f(int param_1) { return param_1; }",
        target_signature="int f(int x)",
    )
    u_legacy = m_legacy[1]["content"]
    assert len(m_legacy) == 2
    assert "Target C signature" in u_legacy
    assert "Binary ABI parameter register storage" not in u_legacy
    assert "Disassembly snippet" not in u_legacy

    # 4. Asm snippet capped at ~6000 chars (Rosetta+ unclipped -O2/-O3 cap)
    long_asm = "nop\n" * 2000
    m_cap = build_cleanup_messages(row["ghidra_pseudo"], target_signature=row["sig_proto"], asm_snippet=long_asm)
    asm_block = m_cap[1]["content"].split("```asm\n", 1)[1].split("\n```", 1)[0]
    assert len(asm_block) <= 6200

    # 5. CEGAR repair messages backward compatibility
    rep = build_cegar_repair_messages(m_nosig, "```c\nint func0(void) { return 0; }\n```", "ABI Mismatch")
    assert len(rep) == 4
    assert "ABI Mismatch" in rep[-1]["content"]


def test_apply_ghidra_dialect_augmentation():
    src = (
        "/* WARNING: helper func0(x) comment */\n"
        "undefined8 func0(undefined4 param_1, undefined2 param_2, undefined1 param_3, undefined param_4)\n"
        "{\n"
        "  int8_t a = 1;\n"
        "  uint8_t b = 2;\n"
        "  undefined16 big;\n"
        "  int my_undefined8 = 0;\n"
        "  if (param_1 > 0) return func0(param_1 - 1, param_2, param_3, param_4);\n"
        "  return (undefined8)(a + b + my_undefined8);\n"
        "}\n"
    )
    # Test type replacements & preservation of int8_t / uint8_t / undefined16 / my_undefined8
    aug_no_part = apply_ghidra_dialect_augmentation(src, "func0", random.Random(0), allow_part0=False)
    assert "int8 func0(int4 param_1, int2 param_2, int1 param_3, int1 param_4)" in aug_no_part
    assert "(int8)(a + b + my_undefined8)" in aug_no_part
    assert "int8_t a = 1;" in aug_no_part
    assert "uint8_t b = 2;" in aug_no_part
    assert "undefined16 big;" in aug_no_part
    assert "my_undefined8" in aug_no_part
    assert "func0_part_0" not in aug_no_part

    # Test ~20% _part_0 header rename rate and ensure ONLY the header is renamed (not comments or recursive calls!)
    part0_hits = 0
    for s in range(200):
        aug = apply_ghidra_dialect_augmentation(src, "func0", random.Random(s))
        if "func0_part_0(" in aug:
            part0_hits += 1
            assert "int8 func0_part_0(int4 param_1" in aug
            # Comment and recursive call inside body must NOT be renamed!
            assert "/* WARNING: helper func0(x) comment */" in aug
            assert "return func0(param_1 - 1" in aug
    assert 20 <= part0_hits <= 65, f"Expected ~40/200 (~20%) _part_0 renames, got {part0_hits}"


def test_build_mixed_cleanup_messages_determinism_and_modes():
    row, task = _make_sample_row_and_task()

    # Default v2 mix config: never drops sig/rodata, includes param_regs if present, no asm, no hf dialect
    v2_cfg = PromptMixConfig()
    msgs_v2, meta_v2 = build_mixed_cleanup_messages(row, task, v2_cfg, seed=42, step=1)
    assert meta_v2.drop_sig is False
    assert meta_v2.drop_rodata is False
    assert meta_v2.include_param_regs is True
    assert meta_v2.include_asm is False
    assert meta_v2.apply_hf_dialect is False
    assert "Target C signature" in msgs_v2[1]["content"]
    assert "Referenced .rodata constants:" in msgs_v2[1]["content"]
    assert "Binary ABI parameter register storage" in msgs_v2[1]["content"]
    assert "Disassembly snippet" not in msgs_v2[1]["content"]

    # Deterministic per (seed, step, tag, task_id)
    v3_cfg = PromptMixConfig(
        nosig_prob=0.45,
        rodata_drop_prob=0.30,
        param_regs_prob=0.75,
        asm_prob=0.45,
        hf_dialect_prob=0.30,
    )
    m_a, meta_a = build_mixed_cleanup_messages(row, task, v3_cfg, seed=7, step=3, tag="train")
    m_b, meta_b = build_mixed_cleanup_messages(row, task, v3_cfg, seed=7, step=3, tag="train")
    assert m_a == m_b and meta_a == meta_b

    # All-enabled extreme config: drops sig + rodata, includes param_regs + asm, applies HF dialect
    all_on = PromptMixConfig(
        nosig_prob=1.0,
        rodata_drop_prob=1.0,
        param_regs_prob=1.0,
        asm_prob=1.0,
        hf_dialect_prob=1.0,
    )
    msgs_on, meta_on = build_mixed_cleanup_messages(row, task, all_on, seed=42, step=5)
    assert meta_on.drop_sig is True
    assert meta_on.drop_rodata is True
    assert meta_on.include_param_regs is True
    assert meta_on.include_asm is True
    assert meta_on.apply_hf_dialect is True
    u_on = msgs_on[1]["content"]
    assert "Target C signature" not in u_on
    assert "Target function name: func0" in u_on
    assert "Referenced .rodata constants:" not in u_on
    assert "Binary ABI parameter register storage" in u_on
    assert "Disassembly snippet (x86_64)" in u_on
    assert "int4 func0" in u_on  # undefined4 -> int4


def test_process_pool_workers_enforce_same_tu_sig_and_cegar_probes():
    _, task = _make_sample_row_and_task()
    cfg = RewardConfig(n_fuzz_inputs=8, n_fresh_inputs=8)

    # Scalar-as-pointer hack: passes ABI on 64-bit without same-TU check, MUST fail when enforce_same_tu_sig=True!
    bad_scalar_ptr = (
        "```c\n"
        "float func0(long param_1, int n) {\n"
        "    float s = 0.0f;\n"
        "    for (int i = 0; i < n; i++) s += ((const float *)param_1)[i];\n"
        "    return s;\n"
        "}\n"
        "```"
    )
    good_ptr = (
        "```c\n"
        "float func0(const float *arr, int n) {\n"
        "    float s = 0.0f;\n"
        "    for (int i = 0; i < n; i++) s += arr[i];\n"
        "    return s;\n"
        "}\n"
        "```"
    )
    buggy_logic = (
        "```c\n"
        "float func0(const float *arr, int n) {\n"
        "    float s = 1.0f;\n"
        "    for (int i = 0; i < n; i++) s += arr[i];\n"
        "    return s;\n"
        "}\n"
        "```"
    )

    with ProcessPoolExecutor(max_workers=2) as pool:
        # 1. train_rl worker: enforce_same_tu_sig=True rejects `long param_1`, accepts `const float *arr`
        rbs_strict = pool.submit(rl_score_group_worker, [bad_scalar_ptr, good_ptr], task, 101, cfg, True).result()
        assert not rbs_strict[0].compiled and "same_tu_sig" in rbs_strict[0].compile_error
        assert rbs_strict[1].compiled and rbs_strict[1].all_match

        # 2. train_cegar_rl worker: enforce_same_tu_sig=True works identically across ProcessPoolExecutor
        rbs_cegar = pool.submit(cegar_score_group_worker, [bad_scalar_ptr, good_ptr], task, 102, cfg, True).result()
        assert not rbs_cegar[0].compiled and "same_tu_sig" in rbs_cegar[0].compile_error
        assert rbs_cegar[1].compiled and rbs_cegar[1].all_match

        # 3. _probe_t1_worker with drop_sig=False (split="cegar_probe"): catches buggy logic with rich counterexample
        rb_probe_sig = pool.submit(_probe_t1_worker, buggy_logic, task, 103, cfg, False).result()
        assert rb_probe_sig.compiled and not rb_probe_sig.all_match
        assert "Mismatch on input" in rb_probe_sig.counterexample_desc

        # 4. _probe_t1_worker with drop_sig=True (score_candidate_nosig_binary_only):
        #    catches ABI Mismatch on unconditional deref AND differential mismatch on valid sig!
        deref_ref = "int func0(const int *arr) { return arr[0] + arr[1]; }\n"
        deref_sig = parse_c_signature(deref_ref, target_name="func0")
        assert deref_sig is not None
        deref_task = TaskSpec(
            task_id="test_v3_deref_O2",
            func_name="func0",
            signature=deref_sig,
            ref_code=deref_ref,
            ghidra_code="int func0(long param_1) { return *(int *)param_1 + *(int *)(param_1 + 4); }\n",
            opt_level="O2",
        )
        wrong_abi_cand = "```c\nint func0(long param_1) { return (int)param_1; }\n```"
        rb_probe_nosig_abi = pool.submit(_probe_t1_worker, wrong_abi_cand, deref_task, 104, cfg, True).result()
        assert rb_probe_nosig_abi.compiled and not rb_probe_nosig_abi.all_match
        assert "ABI Mismatch" in rb_probe_nosig_abi.counterexample_desc

        rb_probe_nosig_diff = pool.submit(_probe_t1_worker, buggy_logic, task, 105, cfg, True).result()
        assert rb_probe_nosig_diff.compiled and not rb_probe_nosig_diff.all_match
        assert "Mismatch on input" in rb_probe_nosig_diff.counterexample_desc


def test_cli_help_flags_backward_compat_and_v3():
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))

    r_rl = subprocess.run(
        [sys.executable, str(REPO_ROOT / "train/train_rl.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert r_rl.returncode == 0, r_rl.stderr
    for flag in (
        "--run_name",
        "--init_checkpoint",
        "--warm_start_state",
        "--loss_fn",
        "--max_tokens",
        "--nosig_prob",
        "--rodata_drop_prob",
        "--param_regs_prob",
        "--asm_prob",
        "--hf_dialect_prob",
        "--dev_nosig_eval",
        "--no_readability",
        "--no_crash_parity",
    ):
        assert flag in r_rl.stdout, f"Missing {flag} in train_rl.py --help"

    r_cegar = subprocess.run(
        [sys.executable, str(REPO_ROOT / "train/train_cegar_rl.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert r_cegar.returncode == 0, r_cegar.stderr
    for flag in (
        "--run_name",
        "--init_checkpoint",
        "--warm_start_state",
        "--t1_batch_size",
        "--batch_size",
        "--group_size",
        "--max_tokens",
        "--cegar_max_tokens",
        "--nosig_prob",
        "--rodata_drop_prob",
        "--param_regs_prob",
        "--asm_prob",
        "--hf_dialect_prob",
        "--dev_nosig_eval",
    ):
        assert flag in r_cegar.stdout, f"Missing {flag} in train_cegar_rl.py --help"

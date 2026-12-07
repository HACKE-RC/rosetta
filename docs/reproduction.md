# Reproduction Guide

Exact commands to reproduce evaluations, multi-stage training, independent audits, weight export, and paper artifacts from the repository root.

## Prerequisites

- Python 3.11+ virtual environment at `.venv/` with `tinker`, `tinker-cookbook`, `tree-sitter`, `tree-sitter-c`, `pytest`, `matplotlib`, and `numpy`.
- System tools: `clang` + `llvm-symbolizer` (with ASan/UBSan runtime), `gcc`, `bwrap` (bubblewrap), `aarch64-linux-gnu-gcc`, `qemu-aarch64`, `typst` (for `PAPER.pdf`), and headless `Ghidra 12.2` (only needed to rebuild Track B binaries from scratch).
- Environment variable `TINKER_API_KEY` exported in your shell (never commit API keys to git).

Verify the verifier, sandbox, and prompt test suite pass cleanly (`59/59` tests):
```bash
PYTHONPATH=. .venv/bin/pytest -q tests/
```

## 1. Single-Pass & Blind Repair Evaluation (`Rosetta`, `Rosetta-Fast`, `Rosetta-Repair`)

Set Tinker sampler checkpoint environment variables (or load the exported SafeTensors adapter for `Rosetta`):
- `ROSETTA_CKPT`: flagship `Rosetta` sampler weights (`rl_v8_he_sota_s60_best_s0045`)
- `ROSETTA_FAST_CKPT`: zero-thinking `Rosetta-Fast` sampler weights (`rl_v4_direct_s140_best_s0040`)
- `ROSETTA_STATE_CKPT`: flagship `Rosetta` training state checkpoint (for weight export)

### `Rosetta` on HumanEval Track B (stripped ELF + asm, blind `pass@1`)
```bash
# Medium effort (e=0.55)
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag rosetta_v8_s45_track_b_e55 \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b \
  --workers 4 --max_inflight 16 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240

# High effort (e=0.95)
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag rosetta_v8_s45_track_b_e95 \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b \
  --workers 4 --max_inflight 12 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.95 --max_tokens 16384
```

### `Rosetta` across All 8 Benchmarks (`1,481` funcs, blind `pass@1`)
```bash
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag rosetta_v8_s45_8bench_e95 \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_fullabi,mbpp,github2025,exebench_test,zerocontam,crash_parity,arm64_cross_isa,realworld_cve \
  --workers 4 --max_inflight 12 \
  --no_signature --include_param_regs \
  --thinking_mode --budget_forcing --effort 0.95 --max_tokens 16384
```

### `Rosetta-Repair` (strictly blind `--no_signature` 3-turn CEGAR, same `Rosetta` weights)
```bash
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag rosetta_v8_s45_8bench_repair3_blind \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_fullabi,mbpp,github2025,exebench_test,zerocontam,crash_parity,arm64_cross_isa,realworld_cve \
  --workers 4 --max_inflight 10 \
  --no_signature --include_param_regs \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240 \
  --cegar_turns 3 --hybrid_cegar_effort 0.55 --hybrid_cegar_max_tokens 6144 \
  --seed_turn1_dir runs/evals/rosetta_v8_s45_8bench_e55
```

### `Rosetta-Fast` (fast zero-thinking companion, ~250–320 tok)
```bash
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag v4_direct_s40_track_b_nosig_1shot \
  --checkpoint "$ROSETTA_FAST_CKPT" \
  --splits humaneval_track_b \
  --workers 4 --max_inflight 24 \
  --no_signature --include_param_regs --include_asm \
  --effort 0.0 --max_tokens 1600
```

## 2. Frontier API Evaluation (`Claude Opus 5.5` & `GPT-6 Astra`)

Uses identical prompts, code extraction, and verification via `omp --mode rpc --no-tools --no-session`:
```bash
PYTHONPATH=. .venv/bin/python -u eval/eval_omp_frontier.py \
  --tag omp_astra_ood_nosig_1shot \
  --model openai-codex/gpt-6-astra --thinking medium \
  --splits realworld_cve,zerocontam,crash_parity,arm64_cross_isa \
  --no_signature --include_param_regs --workers 8
```

## 3. Multi-Stage RL Training Pipeline (`v4 → Decomp-SDPO → v7 → v8`)

```bash
# Stage 0a: Thinking GSPO (100 steps, 5,059 tasks)
PYTHONPATH=. .venv/bin/python -u train/train_rl.py \
  --run_name rl_v4_think_s100 \
  --train_jsonl datasets_built/train_rl_v4.jsonl \
  --dev_jsonl datasets_built/dev_rl_v4.jsonl \
  --init_checkpoint "$V3_INIT_STATE" \
  --loss_fn gspo --lora_rank 32 --lr 2e-5 --cosine_lr --min_lr_ratio 0.2 \
  --batch_size 12 --group_size 8 --max_steps 100 --max_tokens 4096 \
  --temperature 0.7 --effort 0.35 --thinking_mode --think_len_penalty 0.06 \
  --nosig_prob 0.65 --rodata_drop_prob 0.35 --param_regs_prob 0.80 \
  --asm_prob 0.50 --hf_dialect_prob 0.45 --hard_boost --dev_nosig_eval \
  --eval_every 10 --eval_subset 64 --adv_fuzz_every 20 --workers 8 --seed 42

# Stage 0b: Direct GSPO (Rosetta-Fast, 140 steps)
PYTHONPATH=. .venv/bin/python -u train/train_rl.py \
  --run_name rl_v4_direct_s140 \
  --train_jsonl datasets_built/train_rl_v4.jsonl \
  --dev_jsonl datasets_built/dev_rl_v4.jsonl \
  --init_checkpoint "$V3_INIT_STATE" \
  --loss_fn gspo --lora_rank 32 --lr 2e-5 --cosine_lr --min_lr_ratio 0.2 \
  --batch_size 16 --group_size 8 --max_steps 140 --max_tokens 1600 \
  --temperature 1.0 --effort 0.0 \
  --nosig_prob 0.65 --rodata_drop_prob 0.35 --param_regs_prob 0.80 \
  --asm_prob 0.50 --hf_dialect_prob 0.45 --hard_boost --dev_nosig_eval \
  --eval_every 20 --eval_subset 64 --adv_fuzz_every 20 --workers 8 --seed 77

# Stage 1: Privileged-Teacher Decomp-SDPO (80 steps, student init from rl_v4_think_s100_final_state)
PYTHONPATH=. .venv/bin/python -u train/train_sdpo.py \
  --run_name decomp_sdpo_rplus_s80 \
  --train_jsonl datasets_built/train_rl_v4.jsonl \
  --dev_jsonl datasets_built/dev_rl_v4.jsonl \
  --init_checkpoint "$V4_FINAL_STATE" --teacher_checkpoint "$V4_BEST_SAMPLER"

# Stages 2–3: KL-anchored GSPO with v5_reward + 52-input oracle (v7 on 5,059 tasks, v8 on 5,908 tasks)
PYTHONPATH=. .venv/bin/python -u train/train_rl.py \
  --run_name rl_v8_he_sota_s60 \
  --train_jsonl datasets_built/train_rl_v8.jsonl \
  --dev_jsonl datasets_built/dev_rl_v4.jsonl \
  --init_checkpoint "$V7_BEST_STATE" --kl_ref_checkpoint "$V4_BEST_SAMPLER" \
  --loss_fn gspo --kl_coef 0.035 --v5_reward --v5_hard_oracle \
  --seq_norm_adv --dynamic_resample --adaptive_sampling --train_budget_forcing \
  --concise_bonus 0.08 --bf_penalty 0.10 --max_steps 60 --max_tokens 8192
```

## 4. Independent Audits, Adapter Export, and Paper Artifacts

```bash
# Anti-hacking audit (including passing_stub_k check)
PYTHONPATH=. .venv/bin/python eval/audit_hacking.py \
  --v3_audit_out runs/evals/audit_hacking_v8.json \
  --v3_tags "rosetta_v8_s45_8bench_e55,rosetta_v8_s45_8bench_e95,rosetta_v8_s45_track_b_e35,rosetta_v8_s45_track_b_e55,rosetta_v8_s45_track_b_e95,rosetta_v8_s45_8bench_repair3_blind"

# Independent cross-family security audit (Qwen/Qwen3.8-27B, no_sig_proto, stripped comments, symbolized func0)
PYTHONPATH=. .venv/bin/python eval/security_audit_study.py \
  --auditor_model Qwen/Qwen3.8-27B --no_sig_proto --strip_spoiler_comments \
  --systems ground_truth_ref,raw_ghidra,sk2decompile_6.7b_full,autodecompiler_6.7b_pscode_full,llm4decompile_6.7b_v2_full,base_plus_ood_e95,omp_opus55_ood_nosig_1shot,omp_astra_ood_nosig_1shot,rosetta_v8_s45_8bench_e55,rosetta_v8_s45_8bench_e95,rosetta_v8_s45_8bench_repair3_blind \
  --out_json runs/evals/security_audit_qwen38.json --workers 4

# Independent cross-family readability judge (Qwen/Qwen3.8-27B, 60 unique stratified matched pairs, strict AB/BA)
PYTHONPATH=. .venv/bin/python eval/llm_judge.py \
  --judge_model Qwen/Qwen3.8-27B --eval_dir runs/evals \
  --tag_a rosetta_v8_s45_8bench_e95 --tag_b sk2decompile_6.7b_full \
  --name_a "Rosetta (e=0.95)" --name_b "SK2Decompile-6.7B" \
  --n_pairs 60 --only_matched --unique_functions --strict_ab \
  --out_json runs/evals/judge_qwen38_v8_vs_sk2.json

# Export standalone LoRA SafeTensors adapter weights
PYTHONPATH=. .venv/bin/python scripts/export_weights.py \
  --from_state_path "$ROSETTA_STATE_CKPT" \
  --export_name rosetta_v8_ext \
  --output_dir exported_adapter_rosetta_v8

# Sync canonical paper_data.json, rebuild all 12 paper SVGs + 6 repo PNGs, and compile PAPER.pdf
PYTHONPATH=. .venv/bin/python scripts/sync_v8_paper_data.py
PYTHONPATH=. .venv/bin/python scripts/paper_figures/build.py
PYTHONPATH=. .venv/bin/python scripts/make_plots.py
.venv/bin/python -c 'import typst; typst.compile("PAPER.typ", output="PAPER.pdf")'
```

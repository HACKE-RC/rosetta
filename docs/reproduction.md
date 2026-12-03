# Reproduction Guide

Exact commands to reproduce evaluations, training, audits, weight export, and paper artifacts from `/home/rc/decomp-rl`.

## Prerequisites

- Python 3.11+ virtual environment at `.venv/` (`pip install -r requirements.txt` / Tinker SDK + `tree-sitter-c` + `pytest` + `matplotlib` + `numpy`).
- System tools: `clang` (with ASan/UBSan runtime), `gcc`, `bwrap` (bubblewrap), `aarch64-linux-gnu-gcc`, `qemu-aarch64`, and headless `Ghidra 12.2` (only needed to rebuild Track B binaries from scratch).
- Environment variable `TINKER_API_KEY` exported in your shell (never commit API keys to git).

Verify the verifier and prompt suite pass cleanly (`42/42` tests):
```bash
PYTHONPATH=. .venv/bin/pytest -q tests/
```

## 1. Single-Pass Evaluation (`Rosetta+`, `Rosetta`, `Rosetta-Fast`)

Checkpoints (Tinker sampler & state paths):
- `Rosetta` / `Rosetta+` (`$ROSETTA_CKPT`): `tinker://2e75f351-2174-598e-a75d-617275dd3381:train:0/sampler_weights/rl_v4_think_s100_best_s0060`
- `Rosetta-Fast` (`$ROSETTA_FAST_CKPT`): `tinker://d443a532-ded5-574a-ae26-a257db46e736:train:0/sampler_weights/rl_v4_direct_s140_best_s0040`
- `Rosetta-Repair` init state (`$ROSETTA_REPAIR_STATE_CKPT`): `tinker://a2bdbd45-19d8-5d27-af0c-aaf00c75a0c1:train:0/weights/cegar_rl_v3_warm_s50_final_state`

### `Rosetta+` on HumanEval Track B (stripped ELF + asm, blind `pass@1`)
```bash
# Pareto sweet spot (effort=0.55 -> 85.37% Re-exe, ~2.7K tok)
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag rosetta_plus_track_b_e55 \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b \
  --workers 8 --max_inflight 24 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240

# High-effort ceiling (effort=0.95 -> 85.52% Re-exe, -O0 94.51%)
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag rosetta_plus_track_b_e95 \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b \
  --workers 8 --max_inflight 24 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.95 --max_tokens 16384
```

### `Rosetta+` across All 8 Benchmarks (`1,481` funcs, blind `pass@1`)
```bash
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag rosetta_plus_8bench_e95 \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_fullabi,mbpp,github2025,exebench_test,zerocontam,crash_parity,arm64_cross_isa,realworld_cve \
  --workers 8 --max_inflight 24 \
  --no_signature --include_param_regs \
  --thinking_mode --budget_forcing --effort 0.95 --max_tokens 16384
```

### `Rosetta-Fast` (fast zero-thinking companion, ~250–315 tok)
```bash
PYTHONPATH=. .venv/bin/python -u eval/eval_suite.py \
  --tag scalpel_track_b \
  --checkpoint "$ROSETTA_FAST_CKPT" \
  --splits humaneval_track_b \
  --workers 8 --max_inflight 32 \
  --no_signature --include_param_regs --include_asm \
  --effort 0.0 --max_tokens 1600
```

### Sharded Parallel Boat Execution (`scripts/run_boat_sharded_eval.py`)
Splits any large eval across `N` ephemeral Boat `large` VMs, syncs code + shard outputs, merges records/summaries automatically, and deletes every VM on exit:
```bash
PYTHONPATH=. .venv/bin/python -u scripts/run_boat_sharded_eval.py \
  --tag rosetta_plus_track_b_e95 \
  --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b \
  --num_shards 4 --workers 8 --ttl 7200 \
  --extra_files datasets_built/eval_humaneval_track_b.jsonl \
  --extra_args "--no_signature --include_param_regs --include_asm --thinking_mode --budget_forcing --effort 0.95 --max_tokens 16384 --max_inflight 24"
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

## 3. RL Training (`Rosetta` and `Rosetta-Fast`)

```bash
# Rosetta (Thinking RL, 100 steps, best at Step 60)
PYTHONPATH=. .venv/bin/python -u train/train_rl.py \
  --run_name rl_v4_think_s100 \
  --train_jsonl datasets_built/train_rl_v4.jsonl \
  --dev_jsonl datasets_built/dev_rl_v4.jsonl \
  --init_checkpoint "$ROSETTA_REPAIR_STATE_CKPT" \
  --loss_fn gspo --lora_rank 32 --lr 2e-5 --cosine_lr --min_lr_ratio 0.2 \
  --batch_size 12 --group_size 8 --max_steps 100 --max_tokens 4096 \
  --temperature 0.7 --effort 0.35 --thinking_mode --think_len_penalty 0.06 \
  --nosig_prob 0.65 --rodata_drop_prob 0.35 --param_regs_prob 0.80 \
  --asm_prob 0.50 --hf_dialect_prob 0.45 --hard_boost --dev_nosig_eval \
  --eval_every 10 --eval_subset 64 --adv_fuzz_every 20 --workers 8 --seed 42

# Rosetta-Fast (Direct RL, 140 steps, best at Step 40)
PYTHONPATH=. .venv/bin/python -u train/train_rl.py \
  --run_name rl_v4_direct_s140 \
  --train_jsonl datasets_built/train_rl_v4.jsonl \
  --dev_jsonl datasets_built/dev_rl_v4.jsonl \
  --init_checkpoint "$ROSETTA_REPAIR_STATE_CKPT" \
  --loss_fn gspo --lora_rank 32 --lr 2e-5 --cosine_lr --min_lr_ratio 0.2 \
  --batch_size 16 --group_size 8 --max_steps 140 --max_tokens 1600 \
  --temperature 1.0 --effort 0.0 \
  --nosig_prob 0.65 --rodata_drop_prob 0.35 --param_regs_prob 0.80 \
  --asm_prob 0.50 --hf_dialect_prob 0.45 --hard_boost --dev_nosig_eval \
  --eval_every 20 --eval_subset 64 --adv_fuzz_every 20 --workers 8 --seed 77
```

## 4. Audits, Adapter Export, and Paper Artifacts

```bash
# Anti-hacking audit across v4 runs
PYTHONPATH=. .venv/bin/python eval/audit_hacking.py \
  --v3_audit_out runs/evals/audit_hacking_v4.json \
  --v3_tags "rosetta_plus_track_b_e95,rosetta_plus_8bench_e95,rosetta_plus_track_b_e55,rosetta_plus_8bench_e55,rosetta_8bench_nosig_1shot,v4_think_s60_track_b_nosig_1shot_think8k,v4_flagship_8bench_sig_1shot_think8k,v4_direct_s40_8bench_nosig_1shot,v4_direct_s40_track_b_nosig_1shot"

# Live ASan-verified security PoC study
PYTHONPATH=. .venv/bin/python eval/security_audit_study.py \
  --systems rosetta_plus_7bench_e95,omp_opus55_ood_nosig_1shot,omp_astra_ood_nosig_1shot \
  --out_json runs/evals/security_audit_rosetta_plus_and_frontier.json --workers 4

# Export standalone LoRA SafeTensors adapter weights
PYTHONPATH=. .venv/bin/python scripts/export_weights.py \
  --from_state_path "$ROSETTA_STATE_CKPT" \
  --export_name rosetta_v4_ext \
  --out_dir exported_adapter_rosetta

# Regenerate exact McNemar stats, paper_data.json, site_data.js, and all figures
PYTHONPATH=. .venv/bin/python eval/stat_tests.py
PYTHONPATH=. .venv/bin/python scripts/build_paper_tables.py
PYTHONPATH=. .venv/bin/python scripts/make_plots.py
```

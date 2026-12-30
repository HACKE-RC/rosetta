# Rosetta Reference Documentation

Technical reference for the **Rosetta** models, multi-stage training pipeline, hardened behavioral verifier, benchmark protocols, and verified results. All numbers in this folder are derived directly from raw evaluation records (`paper_data.json`, `runs/evals/security_audit_qwen38.json`, and `runs/evals/judge_qwen38_*.json`).

## Model Family & Repair Loop

All models are LoRA-rank-32 adapters trained on **Inkling-2-Mini** (26.4B total / 3.4B active Looped-MoE) via Tinker (`65.44M` thinking / `69.81M` total rollout tokens) using **free Ghidra 12.2** decompilation inputs.

| System | Type / Mode | Role | Typical Tokens / Func | Primary Benchmark Highlights (Free Ghidra 12.2) |
| --- | --- | --- | --- | --- |
| **`Rosetta`** | LoRA adapter (`rl_v8_he_sota_s60_best_s0045`, `e=0.35/0.55/0.95` + budget forcing) | Flagship single-pass reasoning decompiler | `2,048` (`low`)<br>`2,115–2,942` (`med`)<br>`6,704–9,508` (`high`) | Track B: **86.59%** Re-exe / **83.54%** strict fuzz (`high`)<br>Track A: **78.20%** Re-exe; 8-Bench (`1,481`): **81.09%** fuzz (+7.90 pts over BF `Base` `73.19%`)<br>OOD-454: **91.41%** (`415/454`), tying struct-dedup `GPT-6 Astra` (`91.41%`); **78/108** `Qwen3.8-27B` verified PoCs |
| **`Rosetta-Fast`** | LoRA adapter (`rl_v4_direct_s140_best_s0040`, `e=0.00`, direct mode) | Fast zero-thinking companion | `252–315` | Track B: **73.63%** Re-exe (beats single-pass DeepSeek-V4 on IDA Pro); 8-Bench: **69.95%** fuzz; OOD-454: **83.48%** |
| *`Rosetta-Repair`* | *Strictly blind `--no_signature` 3-turn CEGAR loop on the **same `Rosetta` weights*** | *Optional symmetric-ASan binary-probe repair loop* | *`2,228` (CVE)<br>`3,555` (8-Bench)* | *8-Bench (`1,481`): **90.48%** fuzz (`1,340/1,481`); OOD-454: **95.59%** (`434/454`, `48/48` CVE crashes kept); **76/108** verified PoCs* |

Exported standalone adapter weights for `Rosetta` live in `exported_adapter_rosetta_v8/` (`434` tensors, `1,415.75 MB`, SafeTensors format).

## Document Index

- **[glm53_flash.md](glm53_flash.md)** - Full benchmark breakdown, paired clustered CIs, training recipe, Fireworks Serverless RLVR invariants, and `shared_outer_v1` adapter layout for **Rosetta-GLM-5.3-Flash** (`Stage-2 s90`, `94.97%` Track B Re-exe at `max` / `94.21%` at `high`, `93.61%` OOD-454 at `max` / `92.51%` at `high`).
- **[hf_model_card_glm53.md](hf_model_card_glm53.md)** - Ready-to-upload Hugging Face model card for the 8-shard SafeTensors adapter.
- **[definitions.md](definitions.md)** — Exact definitions of tracks (A/B/C), metrics (Re-com, Re-exe, Fuzz Exact Match, `Div|Pass`, Crash Parity/Absence, AST-Read, Inventions), and inference regimes.
- **[grading.md](grading.md)** — Hardened `bwrap` compilation + execution sandbox, symmetric ASan/UBSan differential fuzzing oracle, Gate-1 AST anti-cheat filter, and `v4`/`v5` composite RL reward equations.
- **[training.md](training.md)** — 5-layer leak-free training corpus (`5,908` train / `232` dev, zero overlap across all 10 eval files), four-stage training pipeline (`GSPO → Decomp-SDPO → KL-GSPO`), and exact compute counts.
- **[results.md](results.md)** — Complete verified tables: effort-scaling curve, uniform `1,481`-function 8-benchmark breakdown, HumanEval Track A/B vs. published SOTA, OOD-454 head-to-head vs. `Claude Opus 5.5` and `GPT-6 Astra`, memorization probe, independent `Qwen3.8-27B` readability judge & security audit, and anti-hacking audit.
- **[reproduction.md](reproduction.md)** — Exact CLI commands to run tests (`59/59`), evaluations, frontier comparisons, independent audits, training, weight export, and paper/figure regeneration.

## Key Source Files

- `verifier/` — Core verifier (`reward.py`, `harness.py`, `sandbox.py`, `ast_audit.py`, `r2i.py`, `signatures.py`, `fuzzer.py`)
- `train/` — Prompts (`prompts.py`), RL trainer (`train_rl.py`), Decomp-SDPO trainer (`train_sdpo.py`), CEGAR trainer (`train_cegar_rl.py`), Tinker client (`tinker_utils.py`), task I/O (`task_io.py`)
- `eval/` — Main eval harness (`eval_suite.py`), frontier API harness (`eval_omp_frontier.py`), local llama.cpp evaluator (`eval_llamacpp.py`), statistical tests (`stat_tests.py`), security audit (`security_audit_study.py`), readability judge (`llm_judge.py`), anti-hacking audit (`audit_hacking.py`)
- `data/` — Ghidra 12.2 export (`GhidraExport.java`, `batch_ghidra.py`), Track B builder (`build_humaneval_track_b.py`), leak-free v3/v8 corpus builders (`build_v3_corpus.py`, `build_v8_corpus.py`, `crash_parity_gen.py`, `synth_algo_v3_gen.py`, `synth_mutated_gen.py`, `synth_v8_he_targeted.py`)
- `scripts/` — Standalone PEFT LoRA adapter exporter (`export_weights.py`)

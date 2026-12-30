# Rosetta Reference Documentation

Technical reference for the **Rosetta** models (`Inkling-2-Mini` and `GLM-5.3-Flash`), multi-stage training pipelines, hardened behavioral verifier, benchmark protocols, and verified results. All numbers in this folder are derived directly from raw evaluation records (`paper_data.json`, `runs/evals/`, `runs/evals/security_audit_qwen38.json`, and `runs/evals/judge_qwen38_*.json`).

## Model Family & Repair Loop

All models are LoRA-rank-32 adapters evaluated with **free Ghidra 12.2** decompilation inputs:

| System | Backbone / Mode | Role | Typical Tokens / Func | Primary Benchmark Highlights (Free Ghidra 12.2) |
| --- | --- | --- | --- | --- |
| **`Rosetta-GLM-5.3-Flash`** | `zai-org/GLM-5.3-Flash` (`320B` total / `18B` active MoE, `st-best-s0030`, `low`/`high`/`max` + budget forcing) | Flagship larger-backbone single-pass decompiler | `3,909-5,030` (`high`)<br>`14,723-16,026` (`max`) | Track B: **94.97%** Re-exe (`max`) / **94.21%** Re-exe & **92.68%** fuzz (`high`)<br>Track A: **87.20%** Re-exe (`high`); 8-Bench (`1,481`): **86.43%** fuzz (`high`)<br>OOD-454: **93.61%** (`425/454`, `max`) / **92.51%** (`high`); **129/136** crashes kept (`max`) |
| **`Rosetta`** | `Inkling-2-Mini` (`26.4B` total / `3.4B` active MoE, `rl_v8_he_sota_s60_best_s0045`, `e=0.35/0.55/0.95` + budget forcing) | Compact single-pass reasoning decompiler | `2,048` (`low`)<br>`2,115-2,942` (`med`)<br>`6,704-9,508` (`high`) | Track B: **86.59%** Re-exe / **83.54%** strict fuzz (`high`)<br>Track A: **78.20%** Re-exe; 8-Bench (`1,481`): **81.09%** fuzz (+7.90 pts over BF `Base` `73.19%`)<br>OOD-454: **91.41%** (`415/454`), tying `GLM-5.4` & `GPT-6 Astra`; **78/108** `Qwen3.8-27B` verified PoCs |
| **`Rosetta-Fast`** | `Inkling-2-Mini` (`rl_v4_direct_s140_best_s0040`, `e=0.00`, direct mode) | Fast zero-thinking companion | `252-315` | Track B: **73.63%** Re-exe (beats single-pass DeepSeek-V4 on IDA Pro); 8-Bench: **69.95%** fuzz; OOD-454: **83.48%** |
| *`Rosetta-Repair`* | *Strictly blind `--no_signature` 3-turn CEGAR loop on the **same `Rosetta` (3.4B) weights*** | *Optional symmetric-ASan binary-probe repair loop* | *`2,228` (CVE)<br>`3,555` (8-Bench)* | *8-Bench (`1,481`): **90.48%** fuzz (`1,340/1,481`); OOD-454: **95.59%** (`434/454`, `48/48` CVE crashes kept); **76/108** verified PoCs* |

Standalone SafeTensors weights are published on Hugging Face ([`rexion-ai/rosetta-glm53-flash`](https://huggingface.co/rexion-ai/rosetta-glm53-flash) for `GLM-5.3-Flash`, `4.8 GB`, mirrored at [`rosetta-glm53-s2-s90-best-s0030.tar.zst`](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-glm53-s2-s90-best-s0030.tar.zst) / `accounts/rcx86/models/rosetta-glm53-s2-s90-best-s0030`; and [`rexion-ai/rosetta`](https://huggingface.co/rexion-ai/rosetta) for `Inkling-2-Mini`, `1.48 GB`).

## Document Index

- **[glm53_flash.md](glm53_flash.md)** - Full benchmark breakdown, paired clustered CIs, training recipe, Fireworks Serverless RLVR invariants, and `shared_outer_v1` adapter layout for **Rosetta-GLM-5.3-Flash** (`Stage-2 s90`, `94.97%` Track B Re-exe at `max` / `94.21%` at `high`, `93.61%` OOD-454 at `max` / `92.51%` at `high`).
- **[hf_model_card_glm53.md](hf_model_card_glm53.md)** - Ready-to-upload Hugging Face model card for the 8-shard SafeTensors adapter.
- **[definitions.md](definitions.md)** - Exact definitions of tracks (A/B/C), metrics (Re-com, Re-exe, Fuzz Exact Match, `Div|Pass`, Crash Parity/Absence, AST-Read, Inventions), and inference regimes.
- **[grading.md](grading.md)** - Hardened `bwrap` compilation + execution sandbox, symmetric ASan/UBSan differential fuzzing oracle, Gate-1 AST anti-cheat filter, and `v4`/`v5` composite RL reward equations.
- **[training.md](training.md)** - 5-layer leak-free training corpus (`5,908` train / `232` dev, zero overlap across all 10 eval files), four-stage training pipeline (`GSPO -> Decomp-SDPO -> KL-GSPO`), and exact compute counts.
- **[results.md](results.md)** - Complete verified tables for `Inkling-2-Mini`: effort-scaling curve, uniform `1,481`-function 8-benchmark breakdown, HumanEval Track A/B vs. published SOTA, OOD-454 head-to-head vs. frontier APIs, memorization probe, independent `Qwen3.8-27B` readability judge & security audit, and anti-hacking audit.
- **[reproduction.md](reproduction.md)** - Exact CLI commands to run tests, evaluations, frontier comparisons, independent audits, training, weight export, and paper/figure regeneration.

## Key Source Files

- `verifier/` - Core verifier (`reward.py`, `harness.py`, `sandbox.py`, `ast_audit.py`, `r2i.py`, `signatures.py`, `fuzzer.py`)
- `train/` - Prompts (`prompts.py`), Tinker RL/SDPO/CEGAR trainers (`train_rl.py`, `train_sdpo.py`, `train_cegar_rl.py`, `tinker_utils.py`, `task_io.py`), and Fireworks R3 trainer (`train_rl_fireworks.py`, `fireworks_utils.py`)
- `eval/` - Main eval harness (`eval_suite.py`), Fireworks evaluator (`eval_fireworks.py`), frontier API harness (`eval_omp_frontier.py`), local llama.cpp evaluator (`eval_llamacpp.py`), statistical tests (`stat_tests.py`), security audit (`security_audit_study.py`), readability judge (`llm_judge.py`), anti-hacking audit (`audit_hacking.py`)
- `data/` - Ghidra 12.2 export (`GhidraExport.java`, `batch_ghidra.py`), Track B builder (`build_humaneval_track_b.py`), leak-free v3/v8 corpus builders (`build_v3_corpus.py`, `build_v8_corpus.py`, `crash_parity_gen.py`, `synth_algo_v3_gen.py`, `synth_mutated_gen.py`, `synth_v8_he_targeted.py`)
- `scripts/` - Parallel 9-benchmark evaluator (`eval_glm53_max_parallel.py`), resilient Fireworks supervisor (`run_fw_rl_resilient.py`), PEFT LoRA adapter exporter (`export_weights.py`), and README chart builder (`make_readme_figures.py`)

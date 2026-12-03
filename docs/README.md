# DecompVerify-RL Reference Documentation

Technical reference for the **DecompVerify-RL v4** models, training pipeline, behavioral verifier, benchmark protocols, and verified results. All numbers in this folder are derived directly from raw evaluation records (`paper_data.json` and `runs/evals/stat_tests.json`).

## Model Family

All v4 models are LoRA-rank-32 adapters trained on **Inkling-2-Mini** (3.4B active parameters MoE) via the free Tinker RL tier (`$0` RL GPU cost) using **free Ghidra 12.2** decompilation inputs.

| Model | Checkpoint / Mode | Role | Typical Tokens / Func | Primary Benchmark Highlights (Blind `pass@1`) |
| --- | --- | --- | --- | --- |
| **`Rosetta`** | `rl_v4_think_s100_best_s0060` (`effort=0.35`) | Single-pass reasoning decompiler | ~1,130–1,460 | Track B: **81.86%** Re-exe; 8-Bench: **74.34%** fuzz |
| **`Rosetta+`** | Same `Rosetta` weights + zero-retrain inference upgrades (budget forcing, unclipped 6K-char asm, ABI prompt rules, `effort=0.55` or `0.95`) | Flagship single-pass reasoning decompiler | ~1,790–2,660 (`e=0.55`)<br>~5,680–8,540 (`e=0.95`) | Track B: **85.37%** (`e=0.55`) / **85.52%** (`e=0.95`) Re-exe<br>Track A: **77.13%** Re-exe; 8-Bench: **80.42%** fuzz (`80.65%` c1437)<br>OOD-454: **92.29%** (`419/454`), beating Opus 5.5 (`82.82%`) and GPT-6 Astra (`88.55%`) |
| **`Rosetta-Fast`** | `rl_v4_direct_s140_best_s0040` (`effort=0.00`, direct mode) | Fast zero-thinking companion | ~250–320 | Track B: **73.63%** Re-exe (beats DeepSeek-V4 on IDA Pro); 8-Bench: **69.95%** fuzz |
| **`Rosetta-Repair`** | `cegar_rl_v3_warm_s50_final` (`Hybrid-3` CEGAR) | Multi-turn binary-oracle self-correcting repair model (v3 companion) | ~760–1,100 (multi-turn) | 8-Bench: **87.31%** fuzz (`87.40%` c1437); OOD-454: **93.83%** |

Exported standalone adapter weights for `Rosetta` live in `exported_adapter_rosetta/` (`434` tensors, `1,415.75 MB`, SafeTensors format).

## Document Index

- **[definitions.md](definitions.md)** — Exact definitions of tracks (A/B/C), metrics (Re-com, Re-exe, Fuzz Exact Match, `Div|Pass`, Crash Parity/Absence, R2I, Inventions), and inference regimes (blind `pass@1`, budget forcing, effort dial, CEGAR).
- **[grading.md](grading.md)** — Verifier pipeline, `bwrap` + ASan/UBSan sandboxing, differential fuzzing oracle (x86-64 native + ARM64 QEMU), AST anti-cheat and anti-invention checks, R2I implementation, and the composite RL reward equation.
- **[training.md](training.md)** — 5-layer leak-free v4 training corpus (`5,059` train / `232` dev, zero overlap across all 10 eval files), binary feature extraction, RL algorithms, exact hyperparameters, and dev convergence curves.
- **[results.md](results.md)** — Complete verified tables: effort-scaling curve, 8-benchmark (`1,481` funcs) breakdown, HumanEval Track A/B/C vs. published SOTA, OOD-454 head-to-head vs. `Claude Opus 5.5` and `GPT-6 Astra`, forensic memorization audit, blind readability judge, live ASan PoC audit, and anti-hacking audit.
- **[reproduction.md](reproduction.md)** — Exact CLI commands to run inference, full evaluations, frontier comparisons, audits, training, weight export, and paper table/plot regeneration.

## Key Source Files

- `decomp_verify/` — Core verifier (`reward.py`, `harness.py`, `sandbox.py`, `ast_audit.py`, `r2i.py`, `signatures.py`)
- `train/` — Prompts (`prompts.py`), RL trainer (`train_rl.py`), Tinker client (`tinker_utils.py`), task I/O (`task_io.py`)
- `eval/` — Main eval harness (`eval_suite.py`), frontier API harness (`eval_omp_frontier.py`), significance tests (`stat_tests.py`), security audit (`security_audit_study.py`), anti-hacking audit (`audit_hacking.py`)
- `scripts/` — Table builder (`build_paper_tables.py`), plot generator (`make_plots.py`), adapter exporter (`export_weights.py`), sharded Boat launcher (`run_boat_sharded_eval.py`)
- `paper_data.json` — Machine-readable canonical results backing all tables, plots, and documents

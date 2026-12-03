# Rosetta

**Behaviour-verified reinforcement learning and test-time effort scaling for faithful blind decompilation on free Ghidra.**

> **Recompiles != Preserves.** `Rosetta` is a family of rank-32 PEFT LoRA adapters trained on `Inkling-2-Mini` (`26.4B` total / `3.4B` active looped-MoE) at **`$0` RL GPU cost** via GSPO against a sandboxed differential fuzzing + `ASan/UBSan` + `Crash-Parity` binary oracle (`decomp_verify/`), using free **Ghidra 12.2** inputs.

**Documentation:** [Overview](docs/README.md) · [Definitions](docs/definitions.md) · [Grading & Verifier](docs/grading.md) · [Training & Corpus](docs/training.md) · [Full Results](docs/results.md) · [Reproduction](docs/reproduction.md)  
**Downloads:** [Paper (PDF)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v4/PAPER.pdf) · [Rosetta LoRA Weights (1.42 GB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v4/rosetta-adapter/exported_adapter_rosetta/adapter_model.safetensors) · [v4 Datasets (18.4 MB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v4/rosetta-v4-datasets.tar.gz) · [Citation](CITATION.bib) · [License](LICENSE)

---

## Model Family

All v4 models are rank-32 PEFT LoRA adapters (`434` SafeTensors tensors, `1,415.75 MB`, Apache-2.0) trained over our 5-layer leak-free corpus (`5,059` train / `232` dev; `0` overlap across all 10 eval files — [v4_leakage_audit.json](datasets_built/v4_leakage_audit.json)). Multi-turn `Rosetta-Repair` is reported separately from single-pass (`pass@1`) models.

| Model | Mode / Effort | Role | Avg Tok / Func | Blind `pass@1` Highlights (Free Ghidra 12.2) |
| --- | --- | --- | ---: | --- |
| **`Rosetta+`** | `Rosetta` weights + budget forcing, unclipped `6K`-char `asm`, ABI prompt rules (`e=0.55` / `0.95`) | Flagship single-pass reasoning decompiler | `1,790–2,664` (`e=0.55`)<br>`5,684–8,544` (`e=0.95`) | Track B: **85.37%** (`e=0.55`) / **85.52%** (`e=0.95`, `-O0: 94.51%`) Re-exe<br>Track A (text only): **77.13%** Re-exe; 8-Bench: **80.42%** fuzz (**80.65%** `c1437`)<br>OOD-454: **92.29%** (`419/454`), beating `Claude Opus 5.5` (`82.82%`) & `GPT-6 Astra` (`88.55%`) |
| **`Rosetta`** | Single-pass thinking (`e=0.35`) | Default single-pass reasoning decompiler | `1,128–1,457` | Track B: **81.86%** Re-exe; 8-Bench: **74.34%** fuzz (`75.23%` `c1437`) |
| **`Rosetta-Fast`** | Single-pass direct (`e=0.00`, zero thinking) | Fast low-latency companion | `252–315` | Track B: **73.63%** Re-exe (beats `DeepSeek-V4` on paid IDA Pro); 8-Bench: **69.95%** fuzz |
| **`Rosetta-Repair`** | Multi-turn binary-oracle CEGAR (`Hybrid-3`) | Multi-turn self-correcting companion | `1,162` | 8-Bench: **87.31%** fuzz (**87.40%** `c1437`); OOD-454: **93.83%**; **45/108** live ASan PoCs |

---

## Key Results

All single-pass (`pass@1`) runs use greedy decoding (`temperature=0.0`), zero retries, zero best-of-N reranking, zero runtime oracle feedback, and zero ground-truth prototypes (`--no_signature`). Full per-split tables, confidence intervals, and exact paired McNemar $p$-values are in [docs/results.md](docs/results.md).

- **HumanEval-Decompile Track B (`N = 656`, stripped ELF + free Ghidra 12.2):** Blind single-pass `Rosetta+` hits **85.37%** (`e=0.55`, `2,664` tok, `97.41%` compile) and **85.52%** (`e=0.95`, `-O0: 94.51%`, `-O3: 79.27%`, `0` invented callees) Re-exe — outperforming `DeepSeek-V4` on paid IDA Pro (`71.95%`) by **+13.57%**, `SK2Decompile-6.7B` on IDA Pro (`69.0%`) by **+16.52%**, `SK2Decompile-6.7B` on Ghidra (`58.99%`) by **+26.52%** (`p = 4.43e-36`), and untrained `Base Thinking` (`56.86%`) by **+28.66%** (`p = 1.72e-46`). Even frozen HF text alone (**Track A**, no binary/asm) reaches **77.13%** (+5.18% over `DeepSeek-V4` on paid IDA Pro).
- **Full 8-Benchmark Suite (`N = 1,481`, `x86_64` + `AArch64`):** Blind single-pass `Rosetta+` (`e=0.95`) reaches **80.42%** strict fuzz exact match (`1,191/1,481`; **80.65%** on common-`1,437`, **+23.17%** over `SK2Decompile-6.7B` `57.48%`, `p = 9.89e-62`), surpassing signature-assisted `Rosetta Sig` (`80.08%`) completely blind.
- **Unseen, Real-World Security & Cross-ISA Suite (`OOD-454` vs. Frontier APIs):** Under identical blind prompts and verifiers across `RealWorld-CVE` (96) + `Zero-Contam` (118) + `Crash-Parity` (60) + `ARM64` (180), `Rosetta+` (`e=0.95`, 3.4B active) achieves **92.29%** (`419/454`, `0` invented callees) — significantly outperforming both **`Claude Opus 5.5`** (`82.82%`, **+9.47%**, `p = 8.91e-07`) and **`GPT-6 Astra`** (`88.55%`, **+3.74%**, `p = 0.0115`, `52` invented callees on `OOD-454` / `115` total). On `RealWorld-CVE`, `Rosetta+` reaches **93.75%** (`-O0: 100.0%`) vs. `GPT-6 Astra` `83.33%` and `Claude Opus 5.5` `40.62%`.
- **HumanEval Contamination Forensics & `2.07x` Live ASan PoC Recovery:** On stripped `-O0` HumanEval (`N = 164`), `Claude Opus 5.5` (`99.85%` Track B) reproduces **133/164 (81.10%)** of exact original parameter-name tuples verbatim (**41/57, 71.93%** rare multi-arg tuples) vs. **35/164 (21.34%)** (**1/57, 1.75%** rare) for `Rosetta+`. In a blind 186-function downstream security audit (`108` vulnerable, `78` benign), blind single-pass `Rosetta+` (`e=0.95`) yields **29/108 (26.85%)** live ASan-verified crashing exploit PoCs on original vulnerable binaries — **2.07x** both `Claude Opus 5.5` (`14/108`) and `GPT-6 Astra` (`14/108`), and **5.80x** Raw Ghidra (`5/108`).
- **Audits:** Automated anti-hacking audit across 9 v4 runs (`10,029` functions) finds **`0` passing forbidden constructs** (`CLEAN_ALL_BLOCKED_BY_GUARD`); position-swapped 12-criterion blind readability judge scores `Rosetta` **60–0–0** vs. Raw Ghidra (`8.13` vs. `2.42`) and **37–8–15** (`82.2%` non-tie) vs. `SK2Decompile-6.7B` (`7.62` vs. `6.30`).

![Effort Scaling and Frontier OOD-454 Comparison](figures/v4_effort_and_frontier.png)

![Forensic Memorization Probe and Live ASan PoC Recovery](figures/v4_memorization_and_pocs.png)

### Effort-Scaling Summary (Blind Single-Pass `pass@1`, Free Ghidra)

| Model / Effort | Track B (`656`, Re-exe) | Track B Tok | Track A (`656`, Re-exe) | 8-Bench (`1,481` Fuzz) | `c1437` Fuzz | OOD-454 (`454` Fuzz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base Thinking` (`e=0.35`, 0 RL) | 56.86% | 4,674 | 50.91% | 67.12% | 67.78% | 83.70% |
| `Rosetta-Fast` (`e=0.00`, direct) | 73.63% | 315 | 64.18% | 69.95% | 70.42% | 83.48% |
| `Rosetta` (`e=0.35`) | 81.86% | 1,457 | 69.51% | 74.34% | 75.23% | 88.11% |
| `Rosetta+` (`e=0.55`) | **85.37%** | 2,664 | 75.91% | 77.31% | 77.38% | 88.11% |
| **`Rosetta+` (`e=0.95`)** | **85.52%** | 8,544 | **77.13%** | **80.42%** | **80.65%** | **92.29%** |
| *`Rosetta Sig` (`e=0.35`, Track C)* | — | — | *75.76%* | *80.08%* | *80.24%* | *90.53%* |
| *`Rosetta-Repair` (`Hybrid-3`, multi-turn)* | — | — | *81.25%* | *87.31%* | *87.40%* | *93.83%* |

---

## Repository Structure

```text
rosetta/
├── docs/                 # Definitions, verifier/grading spec, training setup, full tables, reproduction
├── decomp_verify/        # Sandboxed 4-gate behavioral verifier (bwrap + ASan/UBSan + differential fuzzer + R2I + AST audit)
├── train/                # Prompts, GSPO RL trainer, CEGAR trainer, Tinker utilities
├── eval/                 # Evaluation suite, frontier API harness, McNemar stats, security & anti-hacking audits
├── data/                 # Ghidra 12.2 export, Track B stripped-ELF pipeline, leak-free corpus builders
├── datasets_built/       # v4_leakage_audit.json (JSONL splits distributed via R2 / HuggingFace)
├── demo/                 # Headless Ghidra plugin & ZathuraDbg Unicorn Engine integration
├── scripts/              # Table aggregation, figure generation, standalone LoRA weight export
├── figures/              # Core v4 evaluation & training figures
└── tests/                # 42 verifier, prompt, and zero-leakage unit tests
```

---

## Quickstart

### 1. Run the Verifier & Prompt Test Suite (No API Key Required)
```bash
# Download the frozen v4 datasets + eval splits (18.4 MB)
mkdir -p datasets_built
curl -fL https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v4/rosetta-v4-datasets.tar.gz | tar -xz -C datasets_built

PYTHONPATH=. pytest -q tests/
# 42 passed
```

### 2. Evaluate `Rosetta+` and `Rosetta-Fast` (Blind Single-Pass `pass@1`)
```bash
export TINKER_API_KEY="<YOUR_TINKER_API_KEY>"
ROSETTA_CKPT="tinker://2e75f351-2174-598e-a75d-617275dd3381:train:0/sampler_weights/rl_v4_think_s100_best_s0060"
ROSETTA_FAST_CKPT="tinker://d443a532-ded5-574a-ae26-a257db46e736:train:0/sampler_weights/rl_v4_direct_s140_best_s0040"

# Rosetta+ Track B Pareto knee (effort=0.55 -> 85.37% Re-exe, ~2,664 tok)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_plus_track_b_e55 --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 24 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240

# Rosetta-Fast Track B (effort=0.00 -> 73.63% Re-exe, ~315 tok)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_fast_track_b --checkpoint "$ROSETTA_FAST_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 32 \
  --no_signature --include_param_regs --include_asm \
  --effort 0.0 --max_tokens 1600
```

See [docs/reproduction.md](docs/reproduction.md) for full 8-benchmark commands, RL training, frontier API runs, security audits, and standalone LoRA weight export.

---

## Citation & License

See [CITATION.bib](CITATION.bib). Code, verifier, standalone LoRA adapters, synthetic benchmarks, and documentation are released under **Apache-2.0** ([LICENSE](LICENSE)). Upstream `LLM4Binary/decompile-eval` splits are CC0-1.0; `jordiae/exebench` wrappers are MIT.

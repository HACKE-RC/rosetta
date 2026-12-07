# Rosetta

**Recompiles ≠ Preserves: Behaviour-Verified Reinforcement Learning for Faithful Blind Decompilation**

<p align="left">
  <a href="PAPER.pdf">Paper (PDF)</a>
  &nbsp;|&nbsp; <a href="https://decomp.rcx86.me/">Project Page</a>
  &nbsp;|&nbsp; <a href="https://huggingface.co/rexion-ai/rosetta">Model (HF)</a>
  &nbsp;|&nbsp; <a href="https://huggingface.co/datasets/rexion-ai/rosetta-datasets">Datasets (HF)</a>
  &nbsp;|&nbsp; <a href="#results">Results</a>
  &nbsp;|&nbsp; <a href="#quick-start">Quick Start</a>
  &nbsp;|&nbsp; <a href="#citation">Citation</a>
</p>

---

## Overview

**Rosetta** is an open-weight decompiler refiner trained with behaviour-verified reinforcement learning on free **Ghidra 12.2** inputs. Standard neural decompilers optimize for recompilability and sparse unit tests, which hides semantic divergence on unseen inputs and silently erases real security vulnerabilities (*Crash Absence*).

- **Four-gate sandboxed verifier (`verifier/`):** Compiles and executes untrusted C inside `bubblewrap` (`bwrap`) under `ASan+UBSan`, enforcing byte-exact differential fuzzing, explicit **Crash Parity** on vulnerable inputs, behaviour-gated readability, and AST anti-invention checks.
- **Four-stage post-training (`train/`):** Trains rank-32 LoRA adapters on `Inkling-2-Mini` (`26.4B` total / `3.4B` active Looped-MoE) via `GSPO` → privileged-teacher `Decomp-SDPO` → KL-anchored `GSPO` → length-calibrated `KL-GSPO` over `5,908` leak-audited tasks (`0` overlaps across all 10 eval files).
- **Single-checkpoint test-time effort scaling:** One adapter scales cleanly across `e = 0.35 / 0.55 / 0.95` with single-trajectory budget forcing (`pass@1`, zero retries, zero ground-truth signatures).
- **Optional blind repair loop (`Rosetta-Repair`):** Runs up to 2 strictly blind (`--no_signature`) binary-probe CEGAR turns on the **exact same `Rosetta` weights** without separate model weights.

---

## Models & Datasets

| Artifact | Base / Scope | Format & Size | Link |
| --- | --- | --- | --- |
| **`Rosetta`** | `Inkling-2-Mini` (`3.4B` active) · rank-32 LoRA · thinking (`e = 0.35 / 0.55 / 0.95`) | SafeTensors (`1.42 GB`, Apache-2.0) | [HuggingFace](https://huggingface.co/rexion-ai/rosetta) · [R2 Mirror](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-adapter/adapter_model.safetensors) |
| **`Rosetta-Fast`** | `Inkling-2-Mini` (`3.4B` active) · rank-32 LoRA · direct (`e = 0.00`, ~250–315 tok) | Tinker checkpoint | See [Quick Start](#quick-start) |
| **`Rosetta-Datasets`** | `5,908` train / `232` dev (`CLEAN_ZERO_OVERLAP`) + `10` frozen eval splits | JSONL (`20.7 MB`) | [HuggingFace](https://huggingface.co/datasets/rexion-ai/rosetta-datasets) · [Leakage Audit](audits/v8_leakage_audit.json) |
| **`PAPER.pdf`** | Full 16-page technical report & evaluation audits | PDF (`680 KB`) | [PAPER.pdf](PAPER.pdf) · [Project Page](https://decomp.rcx86.me/) |

---

## Results

All primary (non-italic) rows are **strictly blind (`--no_signature`) single-pass (`pass@1`, `temperature = 0`)** on free Ghidra with identical budget forcing (`BF`). Multi-turn `Rosetta-Repair` uses the exact same `Rosetta` weights with `--no_signature` across all 3 turns and is separated in italics. Full tables, clustered 95% CIs, and ablations are in [docs/results.md](docs/results.md).

### 1. Effort Scaling & Eight-Benchmark Suite

| Model / Effort | Track B (`656`, Re-exe / Fuzz) | Track B Tok | Track A (`656`, Re-exe) | 8-Bench (`1,481`, Fuzz) | OOD-454 (`454`, Fuzz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | 49.85% / 66.01% | — | 28.66% | 57.12% | 88.99% |
| `LLM4Decompile-6.7B` | — | — | 47.26% | 46.66% | 37.44% |
| `SK2Decompile-6.7B` | — | — | 58.99% | 57.60% | 50.44% |
| `Base` (`e = 0.35`, BF, no RL) | 76.83% / 77.74% | 5,423 | 63.41% | 73.19% | 86.56% |
| `Base` (`e = 0.95`, BF, no RL) | 72.87% / 75.61% | 14,402 | — | — | 87.67% |
| `Rosetta-Fast` (`e = 0.00`) | 73.63% / 69.05% | 315 | 64.18% | 69.95% | 83.48% |
| `Rosetta` (`e = 0.35`, low) | 85.37% / 81.55% | 2,048 | — | — | — |
| `Rosetta` (`e = 0.55`, med) | **86.59%** / 81.40% | 2,942 | 76.98% | 79.47% | 89.87% |
| **`Rosetta` (`e = 0.95`, high)** | **86.59% / 83.54%** | 8,783 | **78.20%** | **81.09%** | **91.41%** |
| *`Rosetta-Repair` (blind 3-turn)* | — | — | *88.87%* | *90.48%* | *95.59%* |

- **HumanEval Track B (`N = 656`):** At identical effort (`e = 0.35`), `Rosetta` reaches **85.37%** vs. **76.83%** for `Base` (`+8.54` pts, clustered 95% CI `[+4.88, +12.35]`) in **2.65× fewer tokens** (`2,048` vs. `5,423`). At `e = 0.95`, `Rosetta` reaches **86.59% Re-exe** (`-O3: 86.6%`) and **83.54% strict fuzz**, beating published single-pass `DeepSeek-V4` on paid IDA Pro (`71.95%`).
- **OOD-454 vs. Frontier APIs (`N = 454`, `169` unique functions):** Blind `Rosetta` (`e = 0.95`, `3.4B` active) reaches **91.41%** (`+3.74` pts over `Base`, clustered 95% CI `[+0.66, +6.77]`, `p_cluster = 0.0190`), matching typedef-deduplicated `GPT-6 Astra` (`91.41%`, system-as-run) and trailing typedef-deduplicated `Claude Opus 5.5` (`94.93%`).

<p align="center">
  <img src="figures/v4_effort_and_frontier.png" alt="Effort Scaling and OOD-454 Frontier Comparison" width="100%">
</p>

### 2. Independent Security Audit & Memorization Forensics

Evaluated with an independent cross-family auditor (`Qwen/Qwen3.8-27B`, `--no_sig_proto`, comments stripped, symbolized `func0` ASan PoC verification, `N = 186`: `108` vulnerable + `78` benign):

| System | Detection F1 | Exact CWE | Verified PoCs (`func0`) | HumanEval `-O0` Rare Tuple Recall |
| --- | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | 80.0% | 61.1% | 23 / 108 (21.3%) | — |
| `LLM4Decompile-6.7B` | 83.4% | 54.6% | 50 / 108 (46.3%) | — |
| `SK2Decompile-6.7B` | 87.0% | 63.9% | 56 / 108 (51.9%) | — |
| `Base` (`e = 0.95`, no RL) | 87.5% | 65.7% | 71 / 108 (65.7%) | 3.5% (`e = 0.35`) |
| **`Rosetta` (`e = 0.95`, blind)** | **91.6%** | **74.1%** | **78 / 108 (72.2%)** | 5.3% (3/57) |
| `GPT-6 Astra` (medium) | 90.5% | 65.7% | 82 / 108 (75.9%) | 3.5% (2/57) |
| `Claude Opus 5.5` (medium) | 93.8% | 73.1% | 82 / 108 (75.9%) | **71.9% (41/57)** |
| *`Ground-Truth Source C`* | *93.8%* | *75.0%* | *75 / 108 (69.4%)* | — |

- **Independent readability judge (`Qwen/Qwen3.8-27B`, `60` unique behaviour-matched functions, strict AB/BA agreement):** `Rosetta` beats Raw Ghidra **59–1–0 (98.3%)** and `SK2Decompile-6.7B` **44–13–3 (73.3% vs. 5.0%)**.
- **Anti-hacking audit (`6,411` outputs):** `0` passing forbidden constructs, `0` `#define` aliases, `0` unmatched `exit()` calls (`CLEAN_ZERO_CHEATING`).

<p align="center">
  <img src="figures/v4_memorization_and_pocs.png" alt="Forensic Memorization Probe and Live ASan PoC Recovery" width="100%">
</p>

---

## Quick Start

### 1. Install & Run the Verifier Test Suite (No API Key Required)

```bash
pip install -e ".[dev]"

# Download frozen datasets + 10 eval splits (20.7 MB)
mkdir -p datasets_built
curl -fL https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-v8-datasets.tar.gz | tar -xz -C datasets_built
# (or via HuggingFace: hf download rexion-ai/rosetta-datasets --repo-type dataset --local-dir datasets_built)

PYTHONPATH=. pytest -q tests/
# 59 passed
```

### 2. Evaluate `Rosetta`, `Rosetta-Fast`, and `Rosetta-Repair`

```bash
export TINKER_API_KEY="<YOUR_TINKER_API_KEY>"
ROSETTA_CKPT="tinker://d4af99c8-4b02-5a72-b0cb-4183b58439b6:train:0/sampler_weights/rl_v8_he_sota_s60_best_s0045"
ROSETTA_FAST_CKPT="tinker://d443a532-ded5-574a-ae26-a257db46e736:train:0/sampler_weights/rl_v4_direct_s140_best_s0040"

# Rosetta on HumanEval Track B (e=0.55 -> 86.59% Re-exe; e=0.95 -> 86.59% Re-exe / 83.54% fuzz)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_track_b_e55 --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 24 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240

# Rosetta-Fast on HumanEval Track B (e=0.00 -> 73.63% Re-exe, ~315 tok)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_fast_track_b --checkpoint "$ROSETTA_FAST_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 32 \
  --no_signature --include_param_regs --include_asm \
  --effort 0.0 --max_tokens 1600

# Rosetta-Repair (strictly blind --no_signature 3-turn CEGAR on the same Rosetta weights)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_repair3_blind --checkpoint "$ROSETTA_CKPT" \
  --splits realworld_cve,crash_parity,zerocontam,arm64_cross_isa \
  --no_signature --include_param_regs --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240 \
  --cegar_turns 3 --hybrid_cegar_effort 0.55 --hybrid_cegar_max_tokens 6144 \
  --workers 4 --max_inflight 20
```

See [docs/reproduction.md](docs/reproduction.md) for full 8-benchmark evaluation, multi-stage RL/SDPO training, security/readability audits, and SafeTensors export.

---

## Repository Structure

```text
rosetta/
├── PAPER.pdf         # Full 16-page technical report
├── verifier/         # Sandboxed 4-gate verifier (bwrap + ASan/UBSan + differential fuzzer + AST audit)
├── train/            # Prompts, GSPO RL, Decomp-SDPO, and CEGAR-RL trainers
├── eval/             # Evaluation suite, frontier harness, stats, security & anti-hacking audits
├── data/             # Ghidra 12.2 export, Track B stripped-ELF pipeline, leak-free corpus builders
├── audits/           # 5-layer anti-leakage audit reports (v4 & v8)
├── docs/             # Definitions, grading spec, training details, full results, reproduction
├── scripts/          # Standalone PEFT LoRA weight exporter
├── figures/          # Headline charts
└── tests/            # 59 unit & anti-cheat tests
```

**Documentation:** [Overview](docs/README.md) · [Definitions](docs/definitions.md) · [Verifier Spec](docs/grading.md) · [Training](docs/training.md) · [Full Results](docs/results.md) · [Reproduction](docs/reproduction.md)

---

## Citation

```bibtex
@misc{chandelkar2026rosetta,
  title  = {Recompiles $\neq$ Preserves: Behaviour-Verified Reinforcement Learning for Faithful Blind Decompilation},
  author = {Chandelkar, Rahul},
  year   = {2026},
  month  = dec,
  note   = {Rosetta technical report (Rosetta, Rosetta-Fast, and Rosetta-Repair)},
  url    = {https://decomp.rcx86.me/}
}
```

Additional entries for the weights and datasets are in [CITATION.bib](CITATION.bib).

## License

Code, verifier, LoRA adapters, synthetic benchmarks, and documentation are released under **Apache-2.0** ([LICENSE](LICENSE)). Upstream `LLM4Binary/decompile-eval` splits are CC0-1.0; `jordiae/exebench` wrappers are MIT.

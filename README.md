# Rosetta

**Behaviour-verified reinforcement learning and test-time effort scaling for faithful blind decompilation on free Ghidra.**

> **Recompiles != Preserves.** `Rosetta` releases **two** rank-32 PEFT LoRA adapters on `Inkling-2-Mini` (`26.4B` total / `3.4B` active looped-MoE) — **`Rosetta`** (thinking model with an effort dial) and **`Rosetta-Fast`** (no-thinking direct companion) — plus **`Rosetta-Repair`**, an optional 3-turn binary-probe repair loop running on the **exact same `Rosetta` weights**. All models are post-trained against a sandboxed differential fuzzing + `ASan/UBSan` + `Crash-Parity` binary oracle (`decomp_verify/`) over free **Ghidra 12.2** inputs.

**Documentation:** [Overview](docs/README.md) · [Definitions](docs/definitions.md) · [Grading & Verifier](docs/grading.md) · [Training & Corpus](docs/training.md) · [Full Results](docs/results.md) · [Reproduction](docs/reproduction.md)  
**Downloads:** [Paper (PDF)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/PAPER.pdf) · [Rosetta LoRA Weights (1.48 GB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-adapter/adapter_model.safetensors) · [Datasets (20.7 MB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-v8-datasets.tar.gz) · [Citation](CITATION.bib) · [License](LICENSE)

---

## Models & Test-Time Repair Loop

Two rank-32 PEFT LoRA adapters (`434` SafeTensors tensors, `1,415.75 MiB`, Apache-2.0) on `Inkling-2-Mini`, plus an optional multi-turn repair loop that reuses the flagship `Rosetta` weights without separate weights. `Rosetta` is trained across three post-training stages (`Decomp-SDPO` → KL-anchored `GSPO` → length-calibrated `GSPO`) on our `5,908`-task leak-free corpus (`5,059` base + `849` fresh synthetic Ghidra-decompiled tasks, audited at `0` overlaps and `0.2857` max shingle Jaccard across all 10 eval files — [v8_leakage_audit.json](datasets_built/v8_leakage_audit.json)).

| System | Type & Mode | Role | Avg Tok / Func | Key Results (Free Ghidra 12.2) |
| --- | --- | --- | ---: | --- |
| **`Rosetta`** | LoRA adapter · blind single-pass thinking (`e=0.35 / 0.55 / 0.95`, `rl_v8_he_sota_s60_best_s0045`) | Flagship single-pass reasoning decompiler | `2,048` (`low`)<br>`2,115–2,942` (`med`)<br>`6,704–8,783` (`high`) | Track B: **86.59%** Re-exe / **83.54%** strict fuzz (`high`, `-O3: 86.59%`); **85.37%** at `low`<br>Track A: **78.20%** Re-exe / **74.09%** fuzz; 8-Bench: **81.09%** fuzz (**81.21%** `c1437`), **90.50%** MBPP Re-exe<br>OOD-454: **91.41%** (`415/454`, `0` invented callees), matching struct-dedup `GPT-6 Astra` (`91.41%`); **#1 single-pass F1 (91.07%)** & **22/108** live PoCs (`1.57×` frontier) |
| **`Rosetta-Fast`** | LoRA adapter · blind single-pass direct (`e=0.00`, zero thinking) | Fast low-latency companion | `252–315` | Track B: **73.63%** Re-exe (beats `DeepSeek-V4` on paid IDA Pro); 8-Bench: **69.95%** fuzz; OOD-454: **83.48%** |
| *`Rosetta-Repair`* | *Test-time repair loop · 3-turn CEGAR on the **same `Rosetta` weights*** | *Optional binary-probe self-correcting loop* | *`2,105` (OOD)<br>`3,282` (8-Bench)* | *8-Bench: **94.73%** fuzz (**95.20%** `c1437`, **93.60%** HE fuzz); OOD-454: **97.58%** (`443/454`, **98.96%** CVE with `48/48` crashes kept); **27/108** live PoCs (`1.93×` frontier)* |

---

## Key Results

All single-pass (`pass@1`) runs use greedy decoding (`temperature=0.0`), zero retries, zero best-of-N reranking, zero runtime oracle feedback, and zero ground-truth prototypes (`--no_signature`). Multi-turn `Rosetta-Repair` runs on the exact same `Rosetta` weights using a disjoint 32-input binary probe (`seed = 77777`, zero overlap with held-out eval inputs or unit tests) and is always reported separately. Full per-split tables, struct-deduplicated frontier ablations, confidence intervals, and exact paired McNemar $p$-values are in [docs/results.md](docs/results.md).

- **HumanEval-Decompile Track B (`N = 656`, stripped ELF + free Ghidra 12.2):** Blind single-pass **`Rosetta`** reaches **86.59% Re-exe / 83.54% strict fuzz** (`high`, `-O3: 86.59%`, `0` invented callees) and **86.59% Re-exe** at `medium` (`2,942` tok) — beating the untrained backbone with the exact same prompt and budget forcing (**`Base high`, `72.87%` Re-exe / `75.61%` fuzz**) by **+13.72 pts Re-exe (`p = 1.40e-13`)** and **+7.93 pts strict fuzz (`p = 3.39e-06`)**, **`Base low` (`76.83%`)** by **+9.76 pts (`p = 2.23e-08`)**, and `DeepSeek-V4` on paid IDA Pro (`71.95%`) by **+14.64 pts**. From frozen HF text alone (**Track A**, no binary/asm), `Rosetta` reaches **78.20% Re-exe / 74.09% strict fuzz** (`+19.21 pts` Re-exe over `SK2Decompile-6.7B` `58.99%`, `p = 3.95e-24`).
- **Full 8-Benchmark Suite (`N = 1,481`, `x86_64` + `AArch64`):** Blind single-pass **`Rosetta`** (`high`) reaches **81.09%** strict fuzz exact match (`1,201/1,481`; **81.21%** on common-`1,437`, **+23.73 pts** over `SK2Decompile-6.7B` `57.48%`, `p = 3.02e-66`; **+13.98 pts** over untrained `Base` `67.12%`, `p = 6.74e-39`) and **90.50% Re-exe** on MBPP, and hits **79.47%** (`79.75%` `c1437`) at `medium` effort in a quarter of the tokens. Adding the optional 3-turn **`Rosetta-Repair`** loop on the same weights pushes all 8 benchmarks to **94.73%** (`1,403/1,481`; **95.20%** `c1437`, `3,282` avg tok).
- **Unseen Security & Cross-ISA Suite (`OOD-454` vs. Frontier APIs — Raw & Struct-Dedup):** Across `RealWorld-CVE` (96) + `Zero-Contam` (118) + `Crash-Parity` (60) + `ARM64` (180), blind single-pass **`Rosetta`** (`high`, 3.4B active) scores **91.41%** (`415/454`, `0` invented callees), beating untrained **`Base` (`87.67%`)** by **`+3.74 pts` (`p = 0.0095`)** and raw single-pass `GPT-6 Astra` (`88.55%`, `+2.86 pts`, `p = 0.066`) and `Claude Opus 5.5` (`82.82%`, `+8.59 pts`, `p = 9.78e-06`). Because `57/96` of Opus 5.5's raw CVE misses were duplicate `typedef`/`struct` re-declarations of task-provided headers, we also report **struct-deduplicated** frontier scores: `GPT-6 Astra` rises to **`91.41%`** (tied with `Rosetta`, while still inventing `52` non-existent helper callees vs. `0` for `Rosetta`) and `Claude Opus 5.5` reaches **`94.93%`**. Across the `136` crashing OOD binaries, single-pass `Rosetta` preserves **`127/136`** (`47/48` CVE, `54/54` medium Crash-Parity, `28/34` ARM64). With the optional 3-turn **`Rosetta-Repair`** loop on the same weights, OOD-454 climbs to **97.58%** (`443/454`, `2,105` avg tok, `134/136` crashes kept, `48/48` CVE crashes kept).
- **HumanEval Contamination Forensics & Downstream Security Audit:** On stripped `-O0` HumanEval (`N = 164`), `Claude Opus 5.5` (`99.85%` Track B) reproduces **133/164 (81.10%)** of exact original parameter-name tuples verbatim (**41/57, 71.93%** rare multi-arg tuples) vs. **37/164 (22.56%)** (**3/57, 5.26%** rare) for `Rosetta` and **35/164 (21.34%)** (**1/57, 1.75%** rare) for `Rosetta-Fast`. In a blind 186-function downstream security audit (`108` vulnerable, `78` benign, uniform `N = 186` denominator), blind single-pass `Rosetta (high)` achieves the **highest single-pass detection F1 (91.07%; 91.48% non-empty)** and yields **22/108 (20.37%)** live ASan-verified crashing exploit PoCs — **1.57×** both `Claude Opus 5.5` (`14/108`) and `GPT-6 Astra` (`14/108`) — while the 3-turn `Rosetta-Repair` loop reaches **27/108 (25.00%, 1.93× frontier)**.
- **Audits:** Automated AST anti-hacking audits across **18,206 outputs** (`10,029` v4 in `audit_hacking_v4.json` + `8,177` current across 9 runs including `Rosetta-Repair` in `audit_hacking_v8.json`) find **`0` passing forbidden constructs, `0` `#define` aliases, `0` unmatched `exit()` calls, and `0` passing stubs** (`CLEAN_ZERO_CHEATING`). Position-swapped 12-criterion blind readability judge scores `Rosetta` **59–1–0 (98.3%)** vs. Raw Ghidra (`8.27` vs. `2.39`) and **43–5–12 (71.7% overall / 89.6% non-tie)** vs. `SK2Decompile-6.7B` (`7.83` vs. `6.34`).

![Effort Scaling and Frontier OOD-454 Comparison](figures/v4_effort_and_frontier.png)

![Forensic Memorization Probe and Live ASan PoC Recovery](figures/v4_memorization_and_pocs.png)

### Effort-Scaling Summary (Blind Single-Pass `pass@1`, Free Ghidra)

| Model / Effort | Track B (`656`, Re-exe / Fuzz) | Track B Tok | Track A (`656`, Re-exe) | 8-Bench (`1,481` Fuzz) | `c1437` Fuzz | OOD-454 (`454` Fuzz) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` (`low`, 0 RL) | 76.83% / 77.74% | 5,423 | — | 67.12%* | 67.78%* | — |
| `Base` (`high`, 0 RL) | 72.87% / 75.61% | 14,402 | — | — | — | 87.67% |
| `Rosetta-Fast` (`no thinking`) | 73.63% / 69.05% | 315 | 64.18% | 69.95% | 70.42% | 83.48% |
| `Rosetta` (`low`, `e=0.35`) | 85.37% / 81.55% | 2,048 | — | — | — | — |
| `Rosetta` (`medium`, `e=0.55`) | **86.59%** / 81.40% | 2,942 | 76.98% | 79.47% | 79.75% | 89.87% |
| **`Rosetta` (`high`, `e=0.95`)** | **86.59% / 83.54%** | 8,783 | **78.20%** | **81.09%** | **81.21%** | **91.41%** |
| *`Rosetta-Repair` (3-turn loop, same weights)* | — | — | *92.53%* | *94.73%* | *95.20%* | *97.58%* |

<sub>*8-Bench `Base` row uses the low-effort thinking backbone control (`50.91%` Track A, `83.70%` OOD-454). Prior v4 release numbers (`92.29%` OOD-454, `80.42%` 8-Bench, `85.52%` Track B) are archived in [docs/results.md](docs/results.md).</sub>

---

## Repository Structure

```text
rosetta/
├── docs/                 # Definitions, verifier/grading spec, training setup, full tables, reproduction
├── decomp_verify/        # Sandboxed 4-gate behavioral verifier (bwrap + ASan/UBSan + differential fuzzer + R2I + AST audit)
├── train/                # Prompts, GSPO RL trainer, Decomp-SDPO trainer, CEGAR trainer, Tinker utilities
├── eval/                 # Evaluation suite, frontier API harness, McNemar stats, security & anti-hacking audits
├── data/                 # Ghidra 12.2 export, Track B stripped-ELF pipeline, leak-free corpus builders
├── datasets_built/       # v4_leakage_audit.json & v8_leakage_audit.json (JSONL splits distributed via R2 / HuggingFace)
├── demo/                 # Headless Ghidra plugin & ZathuraDbg Unicorn Engine integration
├── scripts/              # Table aggregation, figure generation, live dashboard, standalone LoRA weight export
├── figures/              # Core evaluation & training figures (vector SVGs + high-DPI PNGs)
└── tests/                # 55 verifier, prompt, SDPO/KL, and zero-leakage unit tests
```

---

## Quickstart

### 1. Run the Verifier & Prompt Test Suite (No API Key Required)
```bash
# Download the frozen datasets + 10 eval splits (20.7 MB)
mkdir -p datasets_built
curl -fL https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-v8-datasets.tar.gz | tar -xz -C datasets_built

PYTHONPATH=. pytest -q tests/
# 55 passed
```

### 2. Evaluate `Rosetta`, `Rosetta-Fast`, and `Rosetta-Repair`
```bash
export TINKER_API_KEY="<YOUR_TINKER_API_KEY>"
ROSETTA_CKPT="tinker://d4af99c8-4b02-5a72-b0cb-4183b58439b6:train:0/sampler_weights/rl_v8_he_sota_s60_best_s0045"
ROSETTA_FAST_CKPT="tinker://d443a532-ded5-574a-ae26-a257db46e736:train:0/sampler_weights/rl_v4_direct_s140_best_s0040"

# Rosetta Track B (effort=0.55 -> 86.59% Re-exe, ~2,942 tok; effort=0.95 -> 86.59% Re-exe / 83.54% fuzz)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_track_b_e55 --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 24 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240

# Rosetta-Fast Track B (effort=0.00 -> 73.63% Re-exe, ~315 tok)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_fast_track_b --checkpoint "$ROSETTA_FAST_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 32 \
  --no_signature --include_param_regs --include_asm \
  --effort 0.0 --max_tokens 1600

# Rosetta-Repair (optional 3-turn binary-probe CEGAR loop on the exact same Rosetta weights)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_repair3 --checkpoint "$ROSETTA_CKPT" \
  --splits realworld_cve,crash_parity,zerocontam,arm64_cross_isa \
  --include_param_regs --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240 \
  --cegar_turns 3 --hybrid_cegar_effort 0.55 --hybrid_cegar_max_tokens 6144 \
  --workers 4 --max_inflight 20
```

See [docs/reproduction.md](docs/reproduction.md) for full 8-benchmark commands, RL training, frontier API runs, security audits, and standalone LoRA weight export.

---

## Citation & License

See [CITATION.bib](CITATION.bib). Code, verifier, standalone LoRA adapters, synthetic benchmarks, and documentation are released under **Apache-2.0** ([LICENSE](LICENSE)). Upstream `LLM4Binary/decompile-eval` splits are CC0-1.0; `jordiae/exebench` wrappers are MIT.

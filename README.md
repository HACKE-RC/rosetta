# Rosetta

**Behaviour-verified reinforcement learning and test-time effort scaling for faithful blind decompilation on free Ghidra.**

> **Recompiles != Preserves.** `Rosetta` releases **two** rank-32 PEFT LoRA adapters on `Inkling-2-Mini` (`26.4B` total / `3.4B` active looped-MoE) — **`Rosetta`** (thinking model with an effort dial) and **`Rosetta-Fast`** (no-thinking direct companion) — plus **`Rosetta-Repair`**, an optional 3-turn binary-probe repair loop running on the **exact same `Rosetta` weights**. All models are post-trained against a sandboxed differential fuzzing + `ASan/UBSan` + `Crash-Parity` binary oracle (`decomp_verify/`) over free **Ghidra 12.2** inputs.

**Documentation:** [Overview](docs/README.md) · [Definitions](docs/definitions.md) · [Grading & Verifier](docs/grading.md) · [Training & Corpus](docs/training.md) · [Full Results](docs/results.md) · [Reproduction](docs/reproduction.md)  
**Downloads:** [Paper (PDF)](PAPER.pdf) · [Project Page](https://decomp.rcx86.me/) · [HuggingFace Model (`rexion-ai/rosetta`)](https://huggingface.co/rexion-ai/rosetta) · [HuggingFace Datasets (`rexion-ai/rosetta-datasets`)](https://huggingface.co/datasets/rexion-ai/rosetta-datasets) · [R2 Weights Mirror (1.48 GB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-adapter/adapter_model.safetensors) · [Citation](CITATION.bib) · [License](LICENSE)

---

## Models & Test-Time Repair Loop

Two rank-32 PEFT LoRA adapters (`434` SafeTensors tensors, `1,415.75 MB`, Apache-2.0) on `Inkling-2-Mini`, plus an optional strictly blind multi-turn repair loop that reuses the flagship `Rosetta` weights without separate weights. `Rosetta` is trained across four stages (`GSPO` → privileged-teacher `Decomp-SDPO` → KL-anchored `GSPO` → length-calibrated `KL-GSPO`, `65.44M` thinking / `69.81M` total rollout tokens) on our `5,908`-task leak-free corpus (`5,059` base + `849` fresh synthetic domain-gap tasks, audited at `0` overlaps across all 10 eval files: `0.2857` max 5-gram Jaccard on the 849 added tasks, `0.6825` across all `5,908` — [v8_leakage_audit.json](datasets_built/v8_leakage_audit.json)).

| System | Type & Mode | Role | Avg Tok / Func | Key Results (Free Ghidra 12.2) |
| --- | --- | --- | ---: | --- |
| **`Rosetta`** | LoRA adapter · blind single-pass thinking (`e=0.35 / 0.55 / 0.95`) | Flagship single-pass reasoning decompiler | `2,048` (`low`)<br>`2,115–2,942` (`med`)<br>`6,704–9,508` (`high`) | Track B: **86.59%** Re-exe / **83.54%** strict fuzz (`high`, 164-problem clustered CI `[82.8%, 90.1%]`); **85.37%** at `low`<br>Track A: **78.20%** Re-exe / **74.09%** fuzz; 8-Bench (`1,481`): **81.09%** fuzz (+7.90 pts over BF `Base` `73.19%`), **90.50%** MBPP Re-exe<br>OOD-454: **91.41%** (`415/454`, `0` invented callees), tying struct-dedup `GPT-6 Astra` (`91.41%`); **78/108** (`72.2%`) `Qwen3.8-27B` symbolized-`func0` ASan PoCs (**3.39×** Raw Ghidra, **91.6%** F1, **74.1%** CWE) |
| **`Rosetta-Fast`** | LoRA adapter · blind single-pass direct (`e=0.00`, zero thinking) | Fast low-latency companion | `252–315` | Track B: **73.63%** Re-exe (beats `DeepSeek-V4` single-pass on paid IDA Pro); 8-Bench: **69.95%** fuzz; OOD-454: **83.48%** |
| *`Rosetta-Repair`* | *Test-time repair loop · strictly blind `--no_signature` 3-turn CEGAR on the **same `Rosetta` weights*** | *Optional symmetric-ASan binary-probe repair loop* | *`2,228` (CVE)<br>`3,555` (8-Bench)* | *8-Bench (`1,481`): **90.48%** fuzz (`1,340/1,481`, **88.87%** HE Track A Re-exe); OOD-454: **95.59%** (`434/454`, **97.92%** CVE with `48/48` crashes kept, `0.0%` CA); **76/108** verified PoCs* |

---

## Key Results

All single-pass (`pass@1`) runs use greedy decoding (`temperature=0.0`), zero retries, zero best-of-N reranking, zero runtime oracle feedback, and zero ground-truth prototypes (`--no_signature`). Multi-turn `Rosetta-Repair` runs on the exact same `Rosetta` weights with `--no_signature` enforced across all 3 turns using a disjoint 48-input symmetric-ASan binary-only probe (`seed = 77777`, zero overlap with held-out eval inputs or unit tests) and is always reported separately. Full per-split tables, clustered 95% CIs, Holm-Bonferroni corrections, and stage ablations are in [docs/results.md](docs/results.md) and [PAPER.pdf](PAPER.pdf).

- **HumanEval-Decompile Track B (`N = 656`, stripped ELF + free Ghidra 12.2):** Blind single-pass **`Rosetta`** reaches **86.59% Re-exe / 83.54% strict fuzz** (`high`, clustered 95% CI `[82.8%, 90.1%]`, `-O3: 86.6%`, `0` invented callees), **86.59% Re-exe** at `medium` (`2,942` tok), and **85.37% Re-exe** at `low` (`2,048` tok vs. `5,423` tok for `Base low`) — beating the untrained backbone with identical budget forcing (**`Base high`, `72.87%` Re-exe / `75.61%` fuzz**) by **+13.72 pts Re-exe (`p = 1.40e-13`)**, **`Base low` (`76.83%`)** by **+9.76 pts (`p = 2.23e-08`)**, and `DeepSeek-V4` single-pass on paid IDA Pro (`71.95%`) by **+14.64 pts**. From frozen HF text alone (**Track A**), `Rosetta` reaches **78.20% Re-exe / 74.09% strict fuzz** (`+19.21 pts` Re-exe over `SK2Decompile-6.7B` `58.99%`, `p = 3.95e-24`).
- **Full 8-Benchmark Suite (`N = 1,481` uniform across all systems; `494` unique functions):** Blind single-pass **`Rosetta`** (`high`) reaches **81.09%** strict fuzz exact match (`1,201/1,481`; clustered CI `[78.0%, 83.9%]`), beating `SK2Decompile-6.7B` (`57.60%`) by **+23.49 pts** and budget-forced untrained **`Base` (`e=0.35`, `73.19%`)** by **+7.90 pts (`p = 3.63e-18`, Holm-adjusted `p < 1e-17`)**, and hits **79.47%** at `medium` effort in 40% fewer tokens than `Base`. Adding strictly blind 3-turn **`Rosetta-Repair`** on the same weights pushes all 8 benchmarks to **90.48%** (`1,340/1,481`, `3,555` avg tok, `p = 2.10e-43` vs. Turn 1).
- **Unseen Security & Cross-ISA Suite (`OOD-454`, `169` unique functions — Raw & Struct-Dedup):** Across `RealWorld-CVE` (96 CVE-modeled & library-derived) + `Zero-Contam` (118) + `Crash-Parity` (60) + `ARM64` (180), blind single-pass **`Rosetta`** (`high`, 3.4B active) scores **91.41%** (`415/454`, `0` invented callees), beating untrained **`Base` (`87.67%`)** by **`+3.74 pts` (paired 169-function clustered 95% CI `[+0.66, +6.77]`, `p_cluster = 0.0190`)**, `Raw Ghidra` (`88.99%`), and raw `Claude Opus 5.5` (`82.82%`, clustered CI `[+3.03, +14.16]`, `p_cluster = 0.0038`), while leading raw `GPT-6 Astra` (`88.55%`, clustered CI `[-0.66, +6.32]`, `p_cluster = 0.145`, n.s.). After stripping duplicate `typedef`/`struct` re-declarations from frontier outputs, `GPT-6 Astra` rises to **`91.41%`** (matching `Rosetta` numerically; `0` invented callees under our fixed AST counter) and `Claude Opus 5.5` reaches **`94.93%`** (`p = 0.0052`). Across the `136` crashing OOD binaries, single-pass `Rosetta (high)` preserves **`127/136`** (`47/48` CVE, `52/54` Crash-Parity, `28/34` ARM64). Strictly blind 3-turn **`Rosetta-Repair`** pushes OOD-454 to **95.59%** (`434/454`, `48/48` CVE crashes kept, `0.0%` CA).
- **HumanEval Contamination Forensics & Independent `Qwen3.8-27B` Security Audit:** On stripped `-O0` HumanEval (`N = 164`), `Claude Opus 5.5` (`99.85%` Track B) reproduces **133/164 (81.10%)** of exact original parameter-name tuples verbatim (**41/57, 71.93%** rare multi-arg tuples) vs. **37/164 (22.56%)** (**3/57, 5.26%** rare) for `Rosetta`, **23/164 (14.02%)** (**2/57, 3.51%** rare) for `Base`, and **17/164 (10.37%)** (**2/57, 3.51%** rare) for `GPT-6 Astra`. Under an independent cross-family `Qwen/Qwen3.8-27B` security auditor (`--no_sig_proto`, comments stripped, symbolized `func0` crash-frame verification, `N = 186`), blind single-pass `Rosetta (high)` yields **78/108 (72.2%)** verified ASan PoCs (**3.39×** Raw Ghidra `23/108`, **+22** over `SK2Decompile-6.7B` & `AutoDecompiler-6.7B` `56/108`, **+7** over `Base` `71/108`, highest CWE exact-match **74.1%**, **91.6%** F1; frontier APIs `82/108`), and blind `Rosetta-Repair` yields **76/108 (70.4%)**.
- **Audits:** Automated AST anti-hacking audits across **6,411 current outputs** (`audit_hacking_v8.json`) confirm **`0` passing forbidden constructs, `0` `#define` aliases, and `0` unmatched `exit()` calls** (`CLEAN_ZERO_CHEATING`). An independent cross-family `Qwen/Qwen3.8-27B` readability judge (`60` unique behaviour-matched functions stratified across 7 non-duplicate splits, strict AB/BA swap agreement) scores `Rosetta` **59–1–0 (98.3%)** vs. Raw Ghidra (`9.36` vs. `3.45`) and **44–13–3 (73.3% vs. 5.0%)** vs. `SK2Decompile-6.7B` (`8.98` vs. `7.89`).

![Effort Scaling and Frontier OOD-454 Comparison](figures/v4_effort_and_frontier.png)

![Forensic Memorization Probe and Live ASan PoC Recovery](figures/v4_memorization_and_pocs.png)

### Effort-Scaling Summary (Blind Single-Pass `pass@1`, Free Ghidra)

| Model / Effort | Track B (`656`, Re-exe / Fuzz) | Track B Tok | Track A (`656`, Re-exe) | 8-Bench (`1,481` Fuzz) | OOD-454 (`454` Fuzz) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Base` (`low`, BF, 0 RL) | 76.83% / 77.74% | 5,423 | 63.41% | 73.19% | 86.56% |
| `Base` (`high`, BF, 0 RL) | 72.87% / 75.61% | 14,402 | — | — | 87.67% |
| `Rosetta-Fast` (`no thinking`) | 73.63% / 69.05% | 315 | 64.18% | 69.95% | 83.48% |
| `Rosetta` (`low`, `e=0.35`) | 85.37% / 81.55% | 2,048 | — | — | — |
| `Rosetta` (`medium`, `e=0.55`) | **86.59%** / 81.40% | 2,942 | 76.98% | 79.47% | 89.87% |
| **`Rosetta` (`high`, `e=0.95`)** | **86.59% / 83.54%** | 8,783 | **78.20%** | **81.09%** | **91.41%** |
| *`Rosetta-Repair` (blind 3-turn, same weights)* | — | — | *88.87%* | *90.48%* | *95.59%* |

<sub>All 8-Bench rows use the uniform `1,481`-function denominator. `Base` uses identical budget forcing (`BF`). Stage-by-stage ablations (`v4 → SDPO → v6 → v7 → v8`) are in [PAPER.pdf](PAPER.pdf) and [docs/results.md](docs/results.md).</sub>

---

## Repository Structure

```text
rosetta/
├── PAPER.pdf             # Full 16-page technical report & preprint
├── docs/                 # Definitions, verifier/grading spec, training setup, full tables, reproduction
├── decomp_verify/        # Sandboxed 4-gate behavioral verifier (bwrap + ASan/UBSan + differential fuzzer + AST-Read + AST audit)
├── train/                # Prompts, GSPO RL trainer, Decomp-SDPO trainer, CEGAR trainer, Tinker utilities
├── eval/                 # Evaluation suite, frontier API harness, clustered/McNemar stats, security & anti-hacking audits
├── data/                 # Ghidra 12.2 export, Track B stripped-ELF pipeline, leak-free corpus builders
├── datasets_built/       # v4_leakage_audit.json & v8_leakage_audit.json (JSONL splits on HuggingFace / R2)
├── demo/                 # Headless Ghidra plugin & ZathuraDbg Unicorn Engine integration
├── scripts/              # Table aggregation, figure generation, live dashboard, standalone LoRA weight export
├── figures/              # Core evaluation & training figures
├── paper_iclr/           # 9-page conference LaTeX source bundle + vector SVGs
└── tests/                # 59 verifier, sandbox, AST bypass, SDPO/KL, and zero-leakage unit tests
```

---

## Quickstart

### 1. Run the Verifier & Prompt Test Suite (No API Key Required)
```bash
pip install -e ".[dev]"

# Download the frozen datasets + 10 eval splits (from HuggingFace or R2 mirror)
mkdir -p datasets_built
curl -fL https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-v8-datasets.tar.gz | tar -xz -C datasets_built
# (or: hf download rexion-ai/rosetta-datasets --repo-type dataset --local-dir datasets_built)

PYTHONPATH=. pytest -q tests/
# 59 passed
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

# Rosetta-Repair (strictly blind --no_signature 3-turn binary-probe CEGAR loop on the exact same Rosetta weights)
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_repair3_blind --checkpoint "$ROSETTA_CKPT" \
  --splits realworld_cve,crash_parity,zerocontam,arm64_cross_isa \
  --no_signature --include_param_regs --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240 \
  --cegar_turns 3 --hybrid_cegar_effort 0.55 --hybrid_cegar_max_tokens 6144 \
  --workers 4 --max_inflight 20
```

See [docs/reproduction.md](docs/reproduction.md) for full 8-benchmark commands, RL training, frontier API runs, security audits, and standalone LoRA weight export.

---

## Citation & License

See [CITATION.bib](CITATION.bib). Code, verifier, standalone LoRA adapters, synthetic benchmarks, and documentation are released under **Apache-2.0** ([LICENSE](LICENSE)). Upstream `LLM4Binary/decompile-eval` splits are CC0-1.0; `jordiae/exebench` wrappers are MIT.

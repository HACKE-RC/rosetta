# Verified Benchmark Results

Every number in this file is computed directly from raw evaluation records (`runs/evals/*/summary.json`, `*_records.jsonl`, `paper_data.json`, and `runs/evals/paper_verification_supplement.json`). Headline uncertainty uses paired, function-clustered 95% bootstrap confidence intervals (`5,000` cluster resamples across `164` HumanEval problems, `169` OOD-454 unique functions, and `494` 8-Bench unique functions) and cluster-level sign-flip permutation p-values (`20,000` permutations), reported alongside exact two-sided task-level McNemar tests with Holm-Bonferroni correction.

**Release lineup:** Two rank-32 LoRA adapters on `Inkling-2-Mini` (`3.4B` active) — **`Rosetta`** (flagship thinking model, checkpoint `rl_v8_he_sota_s60_best_s0045`, with a `low`/`medium`/`high` effort dial) and **`Rosetta-Fast`** (direct no-thinking companion) — plus **`Rosetta-Repair`**, an optional strictly blind (`--no_signature`) 3-turn binary-probe repair loop running on the **exact same `Rosetta` weights** (always reported separately in italics). Stage-by-stage ablations are in §7.

## 1. Test-Time Compute Effort-Scaling Ladder (Blind Single-Pass `pass@1`, Free Ghidra)

Scaling `Inkling-2-Mini`'s effort dial on the untrained backbone (`Base`, with identical single-trajectory budget forcing `BF`) vs. `Rosetta-Fast` and `Rosetta`:

| Model / Effort | Track B (`656`, Re-exe / Fuzz) | Track B Avg Tok | Track A (`656`, Re-exe) | 8-Bench Full (`1,481` Fuzz) | 8-Bench Avg Tok | OOD-454 Fuzz (`454`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` (`low`, `e=0.35`, BF, 0 RL) | 76.83% / 77.74% | 5,422.7 | 63.41% | 73.19% | 3,555.3 | 86.56% |
| `Base` (`high`, `e=0.95`, BF, 0 RL) | 72.87% / 75.61% | 14,402.0 | — | — | — | 87.67% |
| `Rosetta-Fast` (`e=0.00`, direct) | 73.63% / 69.05% | 315.4 | 64.18% | 69.95% | 251.9 | 83.48% |
| `Rosetta` (`low`, `e=0.35`) | 85.37% / 81.55% | 2,048.0 | — | — | — | — |
| `Rosetta` (`medium`, `e=0.55`) | **86.59%** / 81.40% | 2,941.8 | 76.98% | 79.47% | 2,115.0 | 89.87% |
| **`Rosetta` (`high`, `e=0.95`)** | **86.59% / 83.54%** | 8,783.0 | **78.20%** | **81.09%** | 7,860.8 | **91.41%** |
| *`Rosetta-Repair` (strictly blind 3-turn, same weights)* | — | — | *88.87%* | *90.48%* | *3,555.3* | *95.59%* |

**Scaling takeaway:** At the exact same effort setting (`e=0.35`) and identical budget-forcing prompt on Track B, `Rosetta` reaches `85.37%` vs. `76.83%` for untrained `Base` (`+8.54` pts, paired 164-problem clustered 95% CI `[+4.88, +12.35]`, `p_cluster < 1e-4`) while generating **2,048 vs. 5,423 tokens/fn** (`2.65×` fewer). Raising `Base` to `e=0.95` degrades accuracy to `72.87%` (`476/656` outputs hitting budget forcing). For `Rosetta`, medium (`e=0.55`) and high (`e=0.95`) both achieve `86.59%` Re-exe, while high effort numerically improves strict fuzz agreement from `81.40%` to `83.54%` (`+2.13` pts, clustered 95% CI `[-0.91, +5.18]`, crossing zero).

## 2. HumanEval-Decompile (`N = 656`) vs. Published Decompilers (Single-Pass `pass@1`)

| System | Decompiler | Track / Mode | Re-exe (%) | Re-com (%) | `-O0` | `-O1` | `-O2` | `-O3` | Fuzz (%) | AST-Read |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` (HF) | Ghidra | Track A (`656/656`) | 28.66 | — | — | — | — | — | 35.98 | 27.5 |
| `Raw Ghidra 12.2` | Ghidra 12.2 | Track B (`656/656`) | 49.85 | — | — | — | — | — | 66.01 | 28.0 |
| `LLM4Decompile-6.7B` (Q4) | Ghidra | Track A (`656/656`) | 47.26 | — | — | — | — | — | 45.88 | **91.8** |
| `SK2Decompile-6.7B` (Q4) | Ghidra | Track A (`656/656`) | 58.99 | — | — | — | — | — | 57.47 | 89.7 |
| `GPT-5.6` *(published anchor)* | IDA Pro (asm) | Single-pass | 60.1 | — | — | — | — | — | — | — |
| `AutoDecompiler-30B` *(published)* | Ghidra | 3-turn | 64.1 | — | — | — | — | — | — | — |
| `Codex (GPT-5.6)` *(published anchor)* | Agent harness | Multi-turn | 66.3 | — | — | — | — | — | — | — |
| `SK2Decompile-6.7B` *(published)* | IDA Pro | Single-pass | 69.0 | — | — | — | — | — | — | — |
| `DeepSeek-V4` *(published anchor)* | IDA Pro | Single-pass | 71.95 | — | — | — | — | — | — | — |
| `DeepSeek-V4 + Harness` *(published)* | IDA Pro | Multi-turn | 93.75 | — | — | — | — | — | — | — |
| `Base` (`high`, `e=0.95`, BF, 0 RL) | Ghidra 12.2 | Track B (blind) | 72.87 | 79.57 | 80.49 | 76.22 | 71.34 | 63.41 | 75.61 | 56.6 |
| `Rosetta-Fast` (`~315 tok`) | Ghidra 12.2 | Track B (blind) | 73.63 | 95.43 | 89.63 | 73.78 | 67.68 | 63.41 | 69.05 | 83.0 |
| `Base` (`low`, `e=0.35`, BF, 0 RL) | Ghidra 12.2 | Track B (blind) | 76.83 | 83.69 | 87.20 | 78.05 | 68.90 | 73.17 | 77.74 | 63.4 |
| `Rosetta` (`high`, text only) | Ghidra (HF) | Track A (blind) | 78.20 | 94.66 | 88.41 | 81.71 | 73.17 | 69.51 | 74.09 | 83.6 |
| `Rosetta` (`low`, `e=0.35`) | Ghidra 12.2 | Track B (blind) | 85.37 | 96.80 | 93.29 | 87.20 | 81.71 | 79.27 | 81.55 | 85.5 |
| `Rosetta` (`medium`, `e=0.55`) | Ghidra 12.2 | Track B (blind) | **86.59** | 96.34 | **93.90** | **89.63** | **82.93** | 79.88 | 81.40 | 85.6 |
| **`Rosetta` (`high`, `e=0.95`)** | Ghidra 12.2 | Track B (blind) | **86.59** | **97.26** | 92.68 | 85.98 | 81.10 | **86.59** | **83.54** | 85.9 |

Key paired tests on HumanEval (`N = 656`, `164` unique problems):
- `Rosetta (low, e=0.35)` vs. `Base (low, e=0.35, BF)`: **`85.37% vs. 76.83%` Re-exe** (`+8.54%`, paired 164-problem clustered 95% CI `[+4.88, +12.35]`, `p_cluster < 1e-4`, `2,048` vs. `5,423` tok/fn).
- `Rosetta (high)` vs. `Base (high, BF)`: **`86.59% vs. 72.87%` Re-exe** (`+13.72%`, `+122/-32`, **`p = 1.40e-13`**); **`83.54% vs. 75.61%` strict fuzz** (`+7.93%`, `+88/-36`, **`p = 3.39e-06`**).
- `Rosetta (high)` vs. `Base (low, BF)`: **`86.59% vs. 76.83%` Re-exe** (`+9.76%`, `+98/-34`, **`p = 2.23e-08`**); **`83.54% vs. 77.74%` strict fuzz** (`+5.79%`, `+76/-38`, **`p = 4.75e-04`**).
- `Rosetta (high)` Track A vs. `SK2Decompile-6.7B` Track A: **`78.20% vs. 58.99%` Re-exe** (`+19.21%`, `+148/-22`, **`p = 3.95e-24`**).

## 3. Full 8-Benchmark Suite (`N = 1,481` Functions Uniformly Across All Systems; `494` Unique Functions)

| System | HumanEval (Re-exe / Fuzz) | MBPP (Re-exe / Fuzz) | GitHub-2025 | ExeBench | Zero-Contam | Crash-Parity | ARM64 | RealWorld-CVE | Pooled Full (`1,481`) | AST-Read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | 28.7 / 36.0 | 37.5 / 39.0 | 41.46 | **85.38** | **95.76** | 86.67 | 86.67 | 86.46 | 57.12 | 28.0 |
| `AutoDecompiler-6.7B` | 33.4 / 32.3 | 55.5 / 50.5 | 46.34 | 59.23 | 22.03 | 43.33 | 38.89 | 18.75 | 37.07 | 85.5 |
| `LLM4Decompile-6.7B` | 47.3 / 45.9 | 68.5 / 65.0 | 51.22 | 53.08 | 33.05 | 46.67 | 44.44 | 23.96 | 46.66 | **92.9** |
| `SK2Decompile-6.7B` | 59.0 / 57.5 | 71.5 / 66.5 | 65.85 | 66.92 | 49.15 | 63.33 | 58.89 | 28.12 | 57.60 | 90.6 |
| `Base` (`low`, `e=0.35`, BF, 0 RL) | 63.4 / 63.6 | 81.5 / 72.0 | 58.54 | 81.54 | 91.53 | 90.00 | 87.78 | 76.04 | 73.19 | 65.5 |
| `Rosetta-Fast` (`no thinking`) | 64.2 / 58.2 | 78.5 / 68.5 | **78.05** | 81.54 | 88.14 | **91.67** | 81.11 | 77.08 | 69.95 | 85.2 |
| `Rosetta` (`medium`, `e=0.55`) | 77.0 / 72.1 | 89.0 / 79.0 | 73.17 | 83.08 | 91.53 | **91.67** | **88.89** | 88.54 | 79.47 | 86.7 |
| **`Rosetta` (`high`, `e=0.95`, blind)** | **78.2 / 74.1** | **90.5 / 79.5** | **78.05** | 83.85 | **95.76** | 90.00 | 88.33 | **92.71** | **81.09** | 86.2 |
| *`Rosetta-Repair` (blind 3-turn, same weights)* | *88.9 / 88.1* | *95.5 / 90.0* | *80.49* | *88.46* | *94.92* | *90.00* | *96.67* | *97.92* | *90.48* | *86.9* |

Key paired tests on the uniform `1,481`-function suite (`494` unique functions):
- `Rosetta (high)` vs. `Base (e=0.35, BF, 0 RL)` (`n=1,481`): **`81.09% vs. 73.19%`** (`+7.90%`, 494-function clustered 95% CI `[+5.56, +10.31]`, `p_cluster < 1e-4`; task-level McNemar **`p = 3.63e-18`**).
- `Rosetta (high)` vs. `SK2Decompile-6.7B` (`n=1,481`): **`81.09% vs. 57.60%`** (`+23.49%`, **`p = 5.50e-68`**).
- `Rosetta-Repair (blind 3-turn)` vs. `Rosetta (e=0.55, Turn 1)` (`n=1,481`): **`90.48% vs. 79.47%`** (`+11.01%`, **`p = 2.10e-43`**).

## 4. Head-to-Head vs. Trillion-Scale Frontier APIs (`Claude Opus 5.5` & `GPT-6 Astra`)

Evaluated under the exact same blind zero-signature prompt, extractor, and verifier (`eval/eval_omp_frontier.py`, `--thinking medium`, `0` API errors). Because `57/96` of `Claude Opus 5.5`'s raw `RealWorld-CVE` misses (and `13/96` of `GPT-6 Astra`'s) were build errors caused by re-declaring `typedef struct` definitions already supplied in the task preamble, we report **both raw and struct-deduplicated (`struct-dedup`)** frontier scores side by side (`runs/evals/paper_verification_supplement.json`).

### 4A. Unseen, Real-World Security & Cross-ISA Suite (`OOD-454`, `N = 454`)

| System | RealWorld-CVE (`96`) | Zero-Contam (`118`) | Crash-Parity (`60`) | ARM64 (`180`) | Pooled OOD-454 (`454`) | Clustered 95% CI | Build (%) | AST-Read | Inv. Callees |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `Raw Ghidra 12.2` | 86.46 | 95.76 | 86.67 | 86.67 | 88.99 (`404/454`) | — | 92.3 | 24.9 | 0 |
| `SK2Decompile-6.7B` | 28.12 | 49.15 | 63.33 | 58.89 | 50.44 (`229/454`) | — | 87.2 | 91.5 | 0 |
| `Claude Opus 5.5` (`medium`, raw) | 40.62 | **97.46** | 91.67 | **92.78** | 82.82 (`376/454`) | — | 87.4 | 88.2 | 0 |
| `Rosetta-Fast` (`no thinking`) | 77.08 | 88.14 | 91.67 | 81.11 | 83.48 (`379/454`) | — | **99.6** | 88.2 | 0 |
| `GLM-5.4` (`~750B`, high, raw) | 66.67 | 94.07 | 93.33 | 89.44 | 86.34 (`392/454`) | — | 92.7 | 85.1 | 0 |
| `Base` (`high`, BF, 0 RL) | 86.46 | 92.37 | 91.67 | 83.89 | 87.67 (`398/454`) | — | 92.1 | 71.3 | 0 |
| `GPT-6 Astra` (`medium`, raw) | 83.33 | 92.37 | 85.00 | 90.00 | 88.55 (`402/454`) | — | 95.4 | 83.1 | 0 |
| `Rosetta` (`medium`) | 88.54 | 91.53 | 91.67 | 88.89 | 89.87 (`408/454`) | — | 97.8 | 88.9 | **0** |
| `GLM-5.4` (`~750B`, high, **struct-dedup**) | 90.62 | 94.07 | 93.33 | 89.44 | 91.41 (`415/454`) | — | 98.2 | 85.1 | 0 |
| `GPT-6 Astra` (`medium`, **struct-dedup**) | 96.88 | 92.37 | 85.00 | 90.00 | 91.41 (`415/454`) | — | 98.2 | 83.1 | 0 |
| **`Rosetta` (`high`, 26B / 3.4B active)** | 92.71 | 95.76 | 90.00 | 88.33 | **91.41 (`415/454`)** | `[87.9, 94.5]` | 97.6 | 87.9 | **0** |
| `Base GLM-5.3-Flash` (`320B / 18B`, high, 0 RL) | 78.12 | 93.22 | 91.67 | 89.44 | 88.33 (`401/454`) | — | 95.8 | — | — |
| **`Rosetta-GLM-5.3-Flash` (`320B / 18B`, high, s90)** | 89.58 | 93.22 | **96.67** | 92.22 | **92.51 (`420/454`)** | — | 97.4 | — | **0** |
| `DeepSeek-V4.1-Flash` (`552B`, high, raw) | 89.58 | 96.61 | 95.00 | 90.56 | 92.51 (`420/454`) | — | 96.7 | 72.9 | 0 |
| `DeepSeek-V4-Pro` (`1.6T`, high, 65K cap) | 94.79 | 94.07 | 95.00 | 91.11 | 93.17 (`423/454`) | — | 96.9 | 81.1 | 0 |
| `DeepSeek-V4.1-Flash` (`552B`, **struct-dedup**) | 93.75 | 96.61 | 95.00 | 90.56 | 93.39 (`424/454`) | — | 97.6 | 72.9 | 0 |
| `Claude Opus 5.5` (`medium`, **struct-dedup**) | **97.92** | **97.46** | 91.67 | **92.78** | **94.93 (`431/454`)** | — | **100.0** | 88.2 | 0 |
| *`Rosetta-Repair` (strictly blind 3-turn, same weights)* | *97.92* | *94.92* | *90.00* | *96.67* | *95.59 (`434/454`)* | *`[93.3, 97.6]`* | *98.9* | *89.4* | *0* |

Exact paired McNemar tests on OOD-454:
- **`Rosetta (high)` vs. `Base (high, 0 RL)`:** `91.41% vs. 87.67%` (**`+3.74%`**, paired 169-function clustered 95% CI **`[+0.66, +6.77]`**, **`p_cluster = 0.0190`**; task-level McNemar `+28/-11`, `p = 0.0095`, Holm-adjusted `p = 0.0379`).
- **Raw single-pass vs. frontiers:** `Rosetta (high)` beats raw `Claude Opus 5.5` by **`+8.59%`** (clustered 95% CI `[+3.03, +14.16]`, `p_cluster = 0.0038`; task-level `p = 9.78e-06`) and sits `+2.86%` above raw `GPT-6 Astra` (clustered 95% CI `[-0.66, +6.32]`, `p_cluster = 0.145`, n.s.).
- **Struct-dedup vs. frontiers:** After stripping duplicate task-provided struct definitions from frontier outputs, `Rosetta` (`91.41%`) matches **`GPT-6 Astra` (`91.41%`)** numerically (no statistically detectable difference, which does not establish equivalence) and trails **`Claude Opus 5.5` (`94.93%`, `p = 0.0052`)**. Under our fixed AST invention counter (whitelisting C99 `INT*_C`/`UINT*_C` macros, `<fenv.h>`, and local `#define` macros), `Rosetta`, `Astra`, and `Opus` all exhibit **`0` invented callees** on OOD-454 (`2` total invented symbols for Astra, `3` for Opus, `3` for Rosetta). Adding the strictly blind (`--no_signature`) 3-turn `Rosetta-Repair` loop on the exact same `Rosetta` weights reaches **`95.59%` (`434/454`)** (`97.92%` CVE with `48/48` crashes kept, `0.0%` CA).
- **Crash preservation (`136` crashing OOD functions = `48` CVE + `54` Crash-Parity + `34` ARM64):** `Rosetta (high)` keeps **`127/136`** (`47/48` CVE, `52/54` CP, `28/34` ARM64) and `Rosetta (medium)` keeps **`127/136`** (`47/48` CVE, **`54/54` CP**, `26/34` ARM64, `0` build fails) — ahead of `Base (high)` (`123/136`), raw `Astra` (`117/136`), raw `Opus 5.5` (`93/136`), and struct-dedup `Opus 5.5` (`125/136`). With strictly blind `Rosetta-Repair`, crash preservation reaches **`133/136`** (`48/48` CVE, `51/54` CP, `34/34` ARM64).

### 4B. HumanEval Contamination & Forensic Memorization Probe (`N = 164` Stripped `-O0` Tasks)

On public HumanEval Track B (`N = 656`), `Claude Opus 5.5` scores `99.85%` Re-exe and `GPT-6 Astra` scores `96.65%` Re-exe. Checking how often each blind model reproduces the exact original HumanEval `-O0` parameter-name tuple from stripped binaries:

| System | Exact Full Parameter-Tuple Matches (`N = 164`) | Rare Multi-Arg Tuple Matches (`N = 57`) | Interpretation |
| --- | ---: | ---: | --- |
| `Claude Opus 5.5` | **133 / 164 (81.10%)** | **41 / 57 (71.93%)** | Strong verbatim HumanEval recall (e.g., `(paren_string, returnSize)`, `(music_string, count)`) |
| `Rosetta` (`high`) | 37 / 164 (22.56%) | 3 / 57 (5.26%) | Generic idioms only (e.g., `(strings, count)`) |
| `Rosetta-Fast` (`no thinking`) | 35 / 164 (21.34%) | 1 / 57 (1.75%) | Generic idioms only |
| `Base` (`low`, BF, no RL) | 23 / 164 (14.02%) | 2 / 57 (3.51%) | Untrained backbone baseline |
| `GPT-6 Astra` | 17 / 164 (10.37%) | 2 / 57 (3.51%) | Low parameter-name recall; tied by `Rosetta` on dedup OOD-454 |

## 5. Independent Cross-Family Security Audit (`Qwen/Qwen3.8-27B`, `N = 186`: 108 Vulnerable, 78 Benign)

Independent cross-family security auditor (`runs/evals/security_audit_qwen38.json`, `--no_sig_proto`, comments stripped, symbolized `func0` ASan stack-frame verification via `llvm-symbolizer`, uniform `N = 186` / `108` vulnerable denominator):

| System | Mode | Precision (%) | Recall (%) | F1 (%) | FPR (%) | Exact CWE (%) | PoC Compiled (%) | Verified PoCs (`func0`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | Baseline | 75.41 | 85.19 | 80.00 | 38.46 | 61.11 | 40.74 | 23 / 108 (21.30%) |
| `LLM4Decompile-6.7B` | Single-pass | 91.21 | 76.85 | 83.42 | 10.26 | 54.63 | 62.04 | 50 / 108 (46.30%) |
| `AutoDecompiler-6.7B` | Single-pass | 86.60 | 77.78 | 81.95 | 16.67 | 58.33 | 66.67 | 56 / 108 (51.85%) |
| `SK2Decompile-6.7B` | Single-pass | 90.91 | 83.33 | 86.96 | 11.54 | 63.89 | 73.15 | 56 / 108 (51.85%) |
| `Base` (`high`, BF, no RL) | Blind `pass@1` | 91.00 | 84.26 | 87.50 | 11.54 | 65.74 | 82.41 | 71 / 108 (65.74%) |
| `Rosetta` (`medium`) | Blind `pass@1` | 93.40 | **91.67** | 92.52 | 8.97 | **74.07** | **90.74** | 77 / 108 (71.30%) |
| **`Rosetta` (`high`)** | **Blind `pass@1`** | 92.45 | 90.74 | 91.59 | 10.26 | **74.07** | 88.89 | **78 / 108 (72.22%) — 3.39× Raw Ghidra** |
| `GPT-6 Astra` (raw / dedup) | Blind `pass@1` | 93.14 | 87.96 | 90.48 | 8.97 | 65.74 | 83.33 | **82 / 108 (75.93%)** |
| `Claude Opus 5.5` (raw / dedup) | Blind `pass@1` | **97.03** | 90.74 | **93.78** | **3.85** | 73.15 | **90.74** | **82 / 108 (75.93%)** |
| *`Rosetta-Repair` (blind 3-turn)* | *Same weights* | *92.38* | *89.81* | *91.08* | *10.26* | *73.15* | *88.89* | *76 / 108 (70.37%)* |
| *`Ground Truth Ref` (no comments)* | *Oracle Source* | *96.12* | *91.67* | *93.84* | *5.13* | *75.00* | *86.11* | *75 / 108 (69.44%)* |

## 6. Independent Readability Judge & Anti-Hacking Audits

- **Independent cross-family readability judge (`Qwen/Qwen3.8-27B`, `0` parse fallbacks, `N = 60` unique behaviour-matched functions stratified across 7 non-duplicate splits, strict AB/BA swap agreement, `judge_qwen38_v8_vs_*.json`):**
  - `Rosetta (high)` vs. `Raw Ghidra`: **`59W–1T–0L`** (**98.3%** win rate; mean score **9.36 vs. 3.45**, 98.3% AB/BA agreement).
  - `Rosetta (high)` vs. `SK2Decompile-6.7B`: **`44W–13T–3L`** (**73.3%** vs. **5.0%**; mean score **8.98 vs. 7.89**, 78.3% AB/BA agreement).
- **Automated reward-hacking audits (`eval/audit_hacking.py`):**
  - **Current release (`runs/evals/audit_hacking_v8.json`, 6 runs including strictly blind `Rosetta-Repair`, `6,411` functions):** `0` forbidden cheats, `0` passing forbidden constructs, `0` suspicious hits, `0` `#define` aliases, `0` unmatched `exit()` calls → **`CLEAN_ZERO_CHEATING`**.
  - **Prior v4 release (`runs/evals/audit_hacking_v4.json`, 9 runs, `10,029` functions):** `0` passing forbidden constructs, `0` `#define` aliases, `0` unmatched `exit()` calls (`1` LUT blocked before scoring) → **`CLEAN_ALL_BLOCKED_BY_GUARD`**.
- **AST Invention Counts (`verifier/ast_audit.py`):** Under the fixed `ast_audit.py`, `Rosetta (high)` averages `0.0101` inventions/fn across 8-Bench (`15/1,481`, `0` on RealWorld-CVE, `0` on Track B) vs. `0.0068` (`10/1,481`) for `Base`, and `0` invented callees across OOD-454.

## 7. Stage-by-Stage Progression (`v4 → SDPO → v6 → v7 → v8`)

At fixed `e = 0.55` across Track B (`N = 656`) and OOD-454 (`N = 454`):

| Stage (`e = 0.55`) | Track B Re-exe / Fuzz | Track B Tok | OOD-454 Fuzz | OOD Tok |
| --- | ---: | ---: | ---: | ---: |
| Stage 0: `v4` GSPO (`5,059` tasks) | 85.37% / 81.10% | 2,664 | 88.11% | 1,133 |
| Stage 1: `Decomp-SDPO` (privileged teacher) | 85.06% / 80.18% | 3,644 | 87.67% | 1,944 |
| Ablation: `v6` Pure RLVR (no SDPO) | 85.52% / 80.49% | 2,531 | 88.11% | 1,122 |
| Stage 2: `v7` KL-GSPO on SDPO (`5,059` tasks) | 85.21% / 80.95% | 3,755 | **90.75%** | 1,888 |
| **Stage 3: `v8` KL-GSPO + 849 Synth (`5,908` tasks)** | **86.59% / 81.40%** | 2,942 | 89.87% | 1,412 |

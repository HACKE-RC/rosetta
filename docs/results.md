# Verified Benchmark Results

Every number in this file is computed directly from raw evaluation records (`paper_data.json` and `runs/evals/stat_tests.json`). All p-values are exact two-sided paired McNemar tests; confidence intervals are 95% bootstrap CIs (2,000 resamples).

## 1. Test-Time Compute Effort-Scaling Ladder (Blind Single-Pass `pass@1`, Free Ghidra)

Scaling `Inkling-2-Mini`'s effort dial on identical `Rosetta` weights (with `Rosetta-Fast` at `e=0.00` and `Base Thinking` as the untrained control):

| Model / Effort | Track B (`656`, Re-exe) | Track B Avg Tok | Track A (`656`, Re-exe) | 8-Bench Full (`1,481` Fuzz) | 8-Bench `c1437` Fuzz | 8-Bench Primary (`1,481`) | 8-Bench Avg Tok | OOD-454 Fuzz (`454`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base Thinking` (`e=0.35`, 0 RL) | 56.86% | 4,673.7 | 50.91% | 67.12% | 67.78% | 67.32% | 3,254.4 | 83.70% |
| `Rosetta-Fast` (`e=0.00`, direct) | 73.63% | 315.4 | 64.18% | 69.95% | 70.42% | 73.94% | 251.9 | 83.48% |
| `Rosetta` (`e=0.35`) | 81.86% | 1,457.1 | 69.51% | 74.34% | 75.23% | 77.58% | 1,128.0 | 88.11% |
| `Rosetta+` (`e=0.35`) | 82.77% | 1,592.9 | 72.56% | — | — | — | — | — |
| `Rosetta+` (`e=0.55`) | **85.37%** | 2,664.2 | 75.91% | 77.31% | 77.38% | 81.77% | 1,790.5 | 88.11% |
| **`Rosetta+` (`e=0.95`)** | **85.52%** | 8,543.5 | **77.13%** | **80.42%** | **80.65%** | **84.06%** | 7,075.9 | **92.29%** |

**Scaling takeaway:** When raw disassembly is present (Track B), `e=0.55` (`85.37%`, `2,664` tok) captures essentially the full gain (`e=0.95` is `85.52%`, McNemar `p = 1.00 ns`, with `-O0` peaking at `94.51%`). When reasoning purely from lossy Ghidra pseudo-C without assembly (Track A and all 7 other splits), scaling to `e=0.95` adds substantial accuracy (`+3.11%` across 8-Bench, `+4.18%` across OOD-454) and surpasses signature-assisted `Rosetta Sig` (`80.08%`) completely blind (`80.42%`).

## 2. HumanEval-Decompile (`N = 656`) vs. Published Decompilers (Single-Pass `pass@1`)

| System | Decompiler | Track / Mode | Re-exe (%) | Re-com (%) | `-O0` | `-O1` | `-O2` | `-O3` | Fuzz (%) | R2I |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` (HF) | Ghidra | Track A | 28.66 | — | — | — | — | — | 35.46 | 28.0 |
| `LLM4Decompile-6.7B` | Ghidra | Track A | 47.26 | — | — | — | — | — | 46.73 | 92.9 |
| `Base Thinking` (`e=0.35`) | Ghidra 12.2 | Track B (blind) | 56.86 | 57.93 | 70.73 | 56.71 | 55.49 | 44.51 | 62.50 | 45.7 |
| `SK2Decompile-6.7B` | Ghidra | Track A | 58.99 | — | — | — | — | — | 57.19 | 90.6 |
| `GPT-5.6` *(published anchor)* | IDA Pro (asm) | Single-pass | 60.1 | — | — | — | — | — | — | — |
| `AutoDecompiler-30B` *(published)* | Ghidra | 3-turn | 64.1 | — | — | — | — | — | — | — |
| `Codex` *(published anchor)* | IDA Pro (asm) | Single-pass | 66.3 | — | — | — | — | — | — | — |
| `SK2Decompile-6.7B` *(published)* | IDA Pro | Single-pass | 69.0 | — | — | — | — | — | — | — |
| `DeepSeek-V4` *(published anchor)* | IDA Pro | Single-pass | 71.95 | — | — | — | — | — | — | — |
| `Rosetta-Fast` (`e=0.00`, ~315 tok) | Ghidra 12.2 | Track B (blind) | 73.63 | 95.43 | 89.63 | 73.78 | 67.68 | 63.41 | 69.05 | 83.0 |
| `Rosetta+` (`e=0.95`, text only) | Ghidra (HF) | Track A (blind) | 77.13 | 94.66 | 87.20 | 81.71 | 70.12 | 69.51 | 71.34 | 82.8 |
| `Rosetta` (`e=0.35`) | Ghidra 12.2 | Track B (blind) | 81.86 | 93.45 | 92.07 | 82.32 | 77.44 | 75.61 | 77.59 | 82.3 |
| `Rosetta+` (`e=0.55`) | Ghidra 12.2 | Track B (blind) | **85.37** | **97.41** | 92.07 | **89.02** | 81.10 | **79.27** | **81.10** | 85.7 |
| **`Rosetta+` (`e=0.95`)** | Ghidra 12.2 | Track B (blind) | **85.52** | 97.26 | **94.51** | 86.59 | **81.71** | **79.27** | 80.79 | **86.1** |

- `Rosetta+` Track B (`85.52%`, 95% CI `[82.93, 88.11]`) beats `DeepSeek-V4` on paid IDA Pro (`71.95%`) by **`+13.57%`**, `SK2Decompile-6.7B` on IDA Pro (`69.0%`) by **`+16.52%`**, `SK2Decompile-6.7B` on Ghidra (`58.99%`) by **`+26.52%`** (`p = 4.43e-36`), and `Base Thinking` (`56.86%`) by **`+28.66%`** (`p = 1.72e-46`).
- Even **without assembly or binary access** (Track A frozen HF text), `Rosetta+` (`77.13%`) beats `DeepSeek-V4` on paid IDA Pro by **`+5.18%`**.

## 3. Full 8-Benchmark Suite (`N = 1,481` Functions; Strict Fuzz Exact Match, with Re-exe / Fuzz for HE & MBPP)

| System | HumanEval (Re-exe / Fuzz) | MBPP (Re-exe / Fuzz) | GitHub-2025 | ExeBench | Zero-Contam | Crash-Parity | ARM64 | RealWorld-CVE | Pooled Full (`1,481`) | Pooled `c1437` | R2I |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | 28.7 / 35.5 | 37.5 / 39.0 | 41.46 | 85.38 | 95.76 | 86.67 | 86.67 | 86.46 | — | 57.55 | 28.0 |
| `AutoDecompiler-6.7B` | 33.2 / 31.9 | 55.5 / 50.5 | 46.34 | 59.23 | 22.03 | 43.33 | 38.89 | 18.75 | — | 37.02 | 85.5 |
| `LLM4Decompile-6.7B` | 47.3 / 46.7 | 68.5 / 65.0 | 51.22 | 53.08 | 33.05 | 46.67 | 44.44 | 23.96 | — | 47.04 | 92.9 |
| `SK2Decompile-6.7B` | 59.0 / 57.2 | 71.5 / 66.5 | 65.85 | 66.92 | 49.15 | 63.33 | 58.89 | 28.12 | — | 57.48 | 90.6 |
| `Base Thinking` (`e=0.35`) | 50.9 / 52.1 | 75.0 / 69.5 | 56.10 | 84.62 | 87.29 | 91.67 | 83.33 | 75.00 | 67.12 | 67.78 | 58.4 |
| `Rosetta-Fast` (`e=0.00`) | 64.2 / 58.2 | 78.5 / 68.5 | 78.05 | 81.54 | 88.14 | 91.67 | 81.11 | 77.08 | 69.95 | 70.42 | 85.2 |
| `Rosetta` (`e=0.35`) | 69.5 / 64.8 | 82.0 / 73.5 | 63.41 | 79.23 | 91.53 | 91.67 | 83.89 | 89.58 | 74.34 | 75.23 | 83.9 |
| `Rosetta+` (`e=0.55`) | 75.9 / 68.6 | 86.5 / 77.5 | 80.49 | 82.31 | 90.68 | 83.33 | 86.67 | 90.62 | 77.31 | 77.38 | 86.7 |
| **`Rosetta+` (`e=0.95`, blind)** | **77.1 / 71.3** | **88.0 / 80.0** | **80.49** | **85.38** | **95.76** | **91.67** | **89.44** | **93.75** | **80.42** | **80.65** | 86.1 |
| *`Rosetta Sig` (`e=0.35`, Track C)* | *75.8 / 71.0* | *89.5 / 79.5* | *80.49* | *90.00* | *91.53* | *93.33* | *88.89* | *90.62* | *80.08* | *80.24* | *85.8* |
| *`Rosetta-Repair` (`v3 Hybrid-3`, multi-turn)* | *81.3 / 81.0* | *93.0 / 87.5* | *87.80* | *96.15* | *92.37* | *98.33* | *94.44* | *91.67* | *87.31* | *87.40* | *87.4* |

Key paired McNemar tests (strict fuzz exact match):
- `Rosetta+ (e=0.95)` vs. `SK2Decompile-6.7B` (`n=1,437`): **80.65% vs. 57.48%** (`+23.17%`, `p = 9.89e-62`)
- `Rosetta+ (e=0.95)` vs. `Base Thinking` (`n=1,481`): **80.42% vs. 67.12%** (`+13.30%`, `p = 3.03e-38`)
- `Rosetta+ (e=0.95)` vs. `Rosetta (e=0.35)` (`n=1,481`): **80.42% vs. 74.34%** (`+6.08%`, `p = 6.61e-10`)
- `Rosetta-Fast (e=0.00)` vs. `Base Thinking` (`n=1,481`): **69.95% vs. 67.12%** (`+2.84%`, `p = 1.38e-02`, at **12.9× fewer tokens**: `251.9` vs. `3,254.4`)

## 4. Head-to-Head vs. Trillion-Scale Frontier APIs (`Claude Opus 5.5` & `GPT-6 Astra`)

Evaluated under the exact same blind zero-signature prompt, extractor, and verifier (`eval/eval_omp_frontier.py`, `--thinking medium`, `0` API errors).

### 4A. Unseen, Real-World Security & Cross-ISA Suite (`OOD-454`, `N = 454`)

| System | RealWorld-CVE (`96`) | Zero-Contam (`118`) | Crash-Parity (`60`) | ARM64 (`180`) | Pooled OOD-454 (`454`) | 95% CI | Build (%) | R2I | Inv. Callees |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `SK2Decompile-6.7B` | 28.12 | 49.15 | 63.33 | 58.89 | 50.44 (`229/454`) | `[46.0, 54.9]` | 87.2 | 91.5 | 0 |
| `Claude Opus 5.5` (`medium`) | 40.62 | **97.46** | 91.67 | **92.78** | 82.82 (`376/454`) | `[79.3, 86.3]` | 87.4 | 88.2 | 2 |
| `Rosetta-Fast` (`e=0.00`) | 77.08 | 88.14 | 91.67 | 81.11 | 83.48 (`379/454`) | `[80.0, 86.8]` | **99.6** | 88.2 | 0 |
| `Base Thinking` (`e=0.35`) | 75.00 | 87.29 | 91.67 | 83.33 | 83.70 (`380/454`) | `[80.4, 87.0]` | 90.1 | 64.6 | 0 |
| `Rosetta` (`e=0.35`) | 89.58 | 91.53 | 91.67 | 83.89 | 88.11 (`400/454`) | `[85.0, 91.0]` | 96.9 | 88.1 | 0 |
| `GPT-6 Astra` (`medium`) | 83.33 | 92.37 | 85.00 | 90.00 | 88.55 (`402/454`) | `[85.5, 91.4]` | 95.4 | 83.1 | 52 |
| **`Rosetta+` (`e=0.95`, 3.4B active)** | **93.75** | 95.76 | **91.67** | 89.44 | **92.29 (`419/454`)** | **`[89.9, 94.7]`** | 98.5 | **88.6** | **0** |

Exact McNemar tests on OOD-454:
- **`Rosetta+ (e=0.95)` vs. `Claude Opus 5.5`:** `92.29% vs. 82.82%` (**`+9.47%`**, `60` wins vs. `17` losses, **`p = 8.91e-07`**). On `RealWorld-CVE`: `93.75% vs. 40.62%` (`+53.12%`, `p = 4.29e-13`; Opus failed 57/96 builds by re-declaring `extra_deps` `typedef struct` definitions).
- **`Rosetta+ (e=0.95)` vs. `GPT-6 Astra`:** `92.29% vs. 88.55%` (**`+3.74%`**, `29` wins vs. `12` losses, **`p = 0.0115`**). On `RealWorld-CVE`: `93.75% vs. 83.33%` (`+10.42%`, `p = 0.0213`). `Astra` also invented `52` non-existent helper callees across OOD-454 (`63` more on Track B = `115` total) vs. `0` for `Rosetta+`.
- **Crash Parity on ARM64 / Crash-Parity / CVE:** `Rosetta+ (e=0.95)` achieves `82.4%` ARM64 CP (beating `Astra` `79.4%` and `Opus 5.5` `76.5%`), `98.1%` Crash-Parity CP (beating both `96.3%`), and `97.9%` CVE CP.

### 4B. HumanEval Contamination & Forensic Memorization Probe (`N = 164` Stripped `-O0` Tasks)

On public HumanEval Track B (`N = 656`), `Claude Opus 5.5` scores `99.85%` Re-exe (`98.17%` Track A) and `GPT-6 Astra` scores `96.65%` Re-exe (`96.80%` Re-com, `80.7` R2I — below `Rosetta+`'s `97.41%` compile and `86.1` R2I). Checking how often each blind model reproduces the exact original HumanEval `-O0` parameter-name tuple from stripped binaries (`runs/evals/frontier_memorization_audit.json`):

| System | Exact Full Parameter-Tuple Matches (`N = 164`) | Rare Multi-Arg Tuple Matches (`N = 57`) | Interpretation |
| --- | ---: | ---: | --- |
| `Claude Opus 5.5` | **133 / 164 (81.10%)** | **41 / 57 (71.93%)** | Strong verbatim HumanEval recall (e.g., `(paren_string, returnSize)`, `(music_string, count)`) |
| `Rosetta` (`e=0.35`) | 38 / 164 (23.17%) | 3 / 57 (5.26%) | Generic idioms only (e.g., `(strings, count)`) |
| `Rosetta+` (`e=0.95`) | 35 / 164 (21.34%) | 1 / 57 (1.75%) | Generic idioms only |
| `Rosetta-Fast` (`e=0.00`) | 35 / 164 (21.34%) | 1 / 57 (1.75%) | Generic idioms only |
| `GPT-6 Astra` | 17 / 164 (10.37%) | 2 / 57 (3.51%) | Genuine reasoning on HumanEval; still beaten by `Rosetta+` on OOD-454 |

## 5. Downstream Security Auditing & Live ASan PoC Recovery (`N = 186`: 108 Vulnerable, 78 Benign)

Fixed blind security auditor (`runs/evals/security_audit_study.json`):

| System | Mode | Precision (%) | Recall (%) | F1 (%) | FPR (%) | Exact CWE (%) | PoC Compiled (%) | Live ASan-Verified PoCs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | Baseline | 67.76 | 95.37 | 79.23 | 62.82 | 69.44 | 6.48 | 5 / 108 (4.63%) |
| `SK2Decompile-6.7B` | Single-pass | 80.33 | 90.74 | 85.22 | 30.77 | 74.07 | 17.59 | 12 / 108 (11.11%) |
| `Claude Opus 5.5` | Blind `pass@1` | 89.19 | 91.67 | 90.41 | 15.38 | 74.07 | 18.52 | 14 / 108 (12.96%) |
| `GPT-6 Astra` | Blind `pass@1` | 81.10 | 95.37 | 87.66 | 30.77 | 75.93 | 13.89 | 14 / 108 (12.96%) |
| `Rosetta` (`e=0.35`) | Blind `pass@1` | 86.61 | 90.65 | 88.58 | 19.74 | 69.16 | 22.43 | 19 / 107 (17.76%) |
| **`Rosetta+` (`e=0.95`)** | **Blind `pass@1`** | 84.75 | 92.59 | 88.50 | 23.08 | 72.22 | **29.63** | **29 / 108 (26.85%) — 2.07× Frontier** |
| `Rosetta Sig` (`e=0.35`) | Sig `pass@1` | **89.29** | 93.46 | **91.32** | **15.38** | 71.03 | 50.47 | 43 / 107 (40.19%) |
| `Rosetta-Repair` (`v3 Hybrid-3`) | Multi-turn CEGAR | 87.93 | 94.44 | 91.07 | 17.95 | 75.00 | 51.85 | **45 / 108 (41.67%)** |
| *`Ground Truth Ref`* | *Oracle Source* | *91.53* | *100.00* | *95.58* | *12.82* | *83.33* | *34.26* | *31 / 108 (28.70%)* |

## 6. Blind Readability Judge & Anti-Hacking Audit

- **Position-swapped 12-criterion blind readability judge (`0` parse fallbacks, `N = 60` pairs each):**
  - `Rosetta` vs. `Raw Ghidra`: **`60–0–0`** (**100.0%** win rate; mean score **8.13 vs. 2.42**).
  - `Rosetta` vs. `SK2Decompile-6.7B`: **`37–8–15`** (**82.2%** non-tie win rate, 61.7% overall; mean score **7.62 vs. 6.30**).
- **Automated reward-hacking audit (`runs/evals/audit_hacking_v4.json`, 9 v4 runs, `10,029` functions):**
  - Passing forbidden constructs: **`0 / 10,029`**.
  - `#define` symbol aliasing: **`0`**. Unmatched `exit()` calls: **`0`**.
  - Verdict: **`CLEAN_ALL_BLOCKED_BY_GUARD`**.

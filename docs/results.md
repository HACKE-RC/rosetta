# Verified Benchmark Results

Every number in this file is computed directly from raw evaluation records (`runs/evals/*/summary.json`, `*_records.jsonl`, `paper_data.json`, and `runs/evals/paper_verification_supplement.json`). All p-values are exact two-sided paired McNemar tests; confidence intervals are 95% bootstrap CIs (2,000 resamples).

**Release lineup:** Two rank-32 LoRA adapters on `Inkling-2-Mini` (`3.4B` active) — **`Rosetta`** (flagship thinking model, checkpoint `rl_v8_he_sota_s60_best_s0045`, with a `low`/`medium`/`high` effort dial) and **`Rosetta-Fast`** (direct no-thinking companion) — plus **`Rosetta-Repair`**, an optional 3-turn binary-probe repair loop running on the **exact same `Rosetta` weights** (always reported separately in italics). Prior v4 release numbers (`rl_v4_think_s100_best_s0060`) are archived in §7.

## 1. Test-Time Compute Effort-Scaling Ladder (Blind Single-Pass `pass@1`, Free Ghidra)

Scaling `Inkling-2-Mini`'s effort dial on the untrained backbone (`Base`) vs. `Rosetta-Fast` and `Rosetta`:

| Model / Effort | Track B (`656`, Re-exe / Fuzz) | Track B Avg Tok | Track A (`656`, Re-exe) | 8-Bench Full (`1,481` Fuzz) | 8-Bench `c1437` Fuzz | 8-Bench Primary (`1,481`) | 8-Bench Avg Tok | OOD-454 Fuzz (`454`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base` (`low`, 0 RL, same prompt) | 76.83% / 77.74% | 5,422.7 | — | 67.12%* | 67.78%* | 67.32%* | 3,254.4* | 83.70%* |
| `Base` (`high`, 0 RL, same prompt) | 72.87% / 75.61% | 14,402.0 | — | — | — | — | — | 87.67% |
| `Rosetta-Fast` (`e=0.00`, direct) | 73.63% / 69.05% | 315.4 | 64.18% | 69.95% | 70.42% | 73.94% | 251.9 | 83.48% |
| `Rosetta` (`low`, `e=0.35`) | 85.37% / 81.55% | 2,048.0 | — | — | — | — | — | — |
| `Rosetta` (`medium`, `e=0.55`) | **86.59%** / 81.40% | 2,941.8 | 76.98% | 79.47% | 79.75% | 82.98% | 2,115.0 | 89.87% |
| **`Rosetta` (`high`, `e=0.95`)** | **86.59% / 83.54%** | 8,783.0 | **78.20%** | **81.09%** | **81.21%** | **84.40%** | 7,860.8 | **91.41%** |
| *`Rosetta-Repair` (3-turn loop, same weights)* | — | — | *92.53%* | *94.73%* | *95.20%* | *94.80%* | *3,282.2* | *97.58%* |

<sub>*8-Bench / OOD-454 `low` Base columns come from the low-effort Base Thinking run (`50.91%` Track A, `56.86%` Track B without budget forcing/ABI rules).</sub>

**Scaling takeaway:** Without RL, raising test-time thinking effort **hurts** `Base` on Track B (`76.83% → 72.87%` Re-exe as tokens surge `5,423 → 14,402` and `476/656` outputs hit budget forcing). With RL, effort scales cleanly across a single checkpoint: `Rosetta` reaches `85.37%` Re-exe at `low` (`2,048` tok), `86.59%` Re-exe at `medium` (`2,942` tok), and `86.59%` Re-exe / **`83.54%`** strict fuzz at `high`.

## 2. HumanEval-Decompile (`N = 656`) vs. Published Decompilers (Single-Pass `pass@1`)

| System | Decompiler | Track / Mode | Re-exe (%) | Re-com (%) | `-O0` | `-O1` | `-O2` | `-O3` | Fuzz (%) | R2I |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` (HF) | Ghidra | Track A | 28.66 | — | — | — | — | — | 35.46 | 28.0 |
| `LLM4Decompile-6.7B` | Ghidra | Track A | 47.26 | — | — | — | — | — | 46.73 | 92.9 |
| `SK2Decompile-6.7B` | Ghidra | Track A | 58.99 | — | — | — | — | — | 57.19 | 90.6 |
| `GPT-5.6` *(published anchor)* | IDA Pro (asm) | Single-pass | 60.1 | — | — | — | — | — | — | — |
| `AutoDecompiler-30B` *(published)* | Ghidra | 3-turn | 64.1 | — | — | — | — | — | — | — |
| `Codex` *(published anchor)* | IDA Pro (asm) | Single-pass | 66.3 | — | — | — | — | — | — | — |
| `SK2Decompile-6.7B` *(published)* | IDA Pro | Single-pass | 69.0 | — | — | — | — | — | — | — |
| `DeepSeek-V4` *(published anchor)* | IDA Pro | Single-pass | 71.95 | — | — | — | — | — | — | — |
| `Base` (`high`, 0 RL) | Ghidra 12.2 | Track B (blind) | 72.87 | 79.57 | 80.49 | 76.22 | 71.34 | 63.41 | 75.61 | 56.6 |
| `Rosetta-Fast` (`~315 tok`) | Ghidra 12.2 | Track B (blind) | 73.63 | 95.43 | 89.63 | 73.78 | 67.68 | 63.41 | 69.05 | 83.0 |
| `Base` (`low`, 0 RL) | Ghidra 12.2 | Track B (blind) | 76.83 | 83.69 | 87.20 | 78.05 | 68.90 | 73.17 | 77.74 | 63.4 |
| `Rosetta` (`high`, text only) | Ghidra (HF) | Track A (blind) | 78.20 | 94.66 | 88.41 | 81.71 | 73.17 | 69.51 | 74.09 | 83.6 |
| `Rosetta` (`low`, `e=0.35`) | Ghidra 12.2 | Track B (blind) | 85.37 | 96.80 | 93.29 | 87.20 | 81.71 | 79.27 | 81.55 | 85.5 |
| `Rosetta` (`medium`, `e=0.55`) | Ghidra 12.2 | Track B (blind) | **86.59** | 96.34 | **93.90** | **89.63** | **82.93** | 79.88 | 81.40 | 85.6 |
| **`Rosetta` (`high`, `e=0.95`)** | Ghidra 12.2 | Track B (blind) | **86.59** | **97.26** | 92.68 | 85.98 | 81.10 | **86.59** | **83.54** | **85.9** |

Key paired McNemar tests on HumanEval (`N = 656`):
- `Rosetta (high)` vs. `Base (high, 0 RL)`: **`86.59% vs. 72.87%` Re-exe** (`+13.72%`, `+122/-32`, **`p = 1.40e-13`**); **`83.54% vs. 75.61%` strict fuzz** (`+7.93%`, `+88/-36`, **`p = 3.39e-06`**).
- `Rosetta (high)` vs. `Base (low, 0 RL)`: **`86.59% vs. 76.83%` Re-exe** (`+9.76%`, `+98/-34`, **`p = 2.23e-08`**); **`83.54% vs. 77.74%` strict fuzz** (`+5.79%`, `+76/-38`, **`p = 4.75e-04`**).
- `Rosetta (high)` Track A vs. `SK2Decompile-6.7B` Track A: **`78.20% vs. 58.99%` Re-exe** (`+19.21%`, `+148/-22`, **`p = 3.95e-24`**).

## 3. Full 8-Benchmark Suite (`N = 1,481` Functions; Strict Fuzz Exact Match, with Re-exe / Fuzz for HE & MBPP)

| System | HumanEval (Re-exe / Fuzz) | MBPP (Re-exe / Fuzz) | GitHub-2025 | ExeBench | Zero-Contam | Crash-Parity | ARM64 | RealWorld-CVE | Pooled Full (`1,481`) | Pooled `c1437` | R2I |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | 28.7 / 35.5 | 37.5 / 39.0 | 41.46 | **85.38** | **95.76** | 86.67 | 86.67 | 86.46 | — | 57.55 | 28.0 |
| `AutoDecompiler-6.7B` | 33.2 / 31.9 | 55.5 / 50.5 | 46.34 | 59.23 | 22.03 | 43.33 | 38.89 | 18.75 | — | 37.02 | 85.5 |
| `LLM4Decompile-6.7B` | 47.3 / 46.7 | 68.5 / 65.0 | 51.22 | 53.08 | 33.05 | 46.67 | 44.44 | 23.96 | — | 47.04 | 92.9 |
| `SK2Decompile-6.7B` | 59.0 / 57.2 | 71.5 / 66.5 | 65.85 | 66.92 | 49.15 | 63.33 | 58.89 | 28.12 | — | 57.48 | 90.6 |
| `Base` (`low`, 0 RL) | 50.9 / 52.1 | 75.0 / 69.5 | 56.10 | 84.62 | 87.29 | **91.67** | 83.33 | 75.00 | 67.12 | 67.78 | 58.4 |
| `Rosetta-Fast` (`no thinking`) | 64.2 / 58.2 | 78.5 / 68.5 | **78.05** | 81.54 | 88.14 | **91.67** | 81.11 | 77.08 | 69.95 | 70.42 | 85.2 |
| `Rosetta` (`medium`) | 77.0 / 72.1 | 89.0 / 79.0 | 73.17 | 83.08 | 91.53 | **91.67** | **88.89** | 88.54 | 79.47 | 79.75 | **86.7** |
| **`Rosetta` (`high`, blind)** | **78.2 / 74.1** | **90.5 / 79.5** | **78.05** | 83.85 | **95.76** | 90.00 | 88.33 | **92.71** | **81.09** | **81.21** | 86.2 |
| *`Rosetta-Repair` (3-turn loop, same weights)* | *92.5 / 93.6* | *95.5 / 91.5* | *90.24* | *96.92* | *94.92* | *98.33* | *98.33* | *98.96* | *94.73* | *95.20* | *87.0* |

Key paired McNemar tests (strict fuzz exact match):
- `Rosetta (high)` vs. `SK2Decompile-6.7B` (`n=1,437`): **81.21% vs. 57.48%** (`+23.73%`, `+392/-51`, **`p = 3.02e-66`**)
- `Rosetta (high)` vs. `Base (0 RL)` (`n=1,481`): **81.09% vs. 67.12%** (`+13.98%`, `+243/-36`, **`p = 6.74e-39`**)
- `Rosetta-Fast` vs. `Base (0 RL)` (`n=1,481`): **69.95% vs. 67.12%** (`+2.84%`, `p = 1.38e-02`, at **12.9× fewer tokens**: `251.9` vs. `3,254.4`)

## 4. Head-to-Head vs. Trillion-Scale Frontier APIs (`Claude Opus 5.5` & `GPT-6 Astra`)

Evaluated under the exact same blind zero-signature prompt, extractor, and verifier (`eval/eval_omp_frontier.py`, `--thinking medium`, `0` API errors). Because `57/96` of `Claude Opus 5.5`'s raw `RealWorld-CVE` misses (and `13/96` of `GPT-6 Astra`'s) were build errors caused by re-declaring `typedef struct` definitions already supplied in the task preamble, we report **both raw and struct-deduplicated (`struct-dedup`)** frontier scores side by side (`runs/evals/paper_verification_supplement.json`).

### 4A. Unseen, Real-World Security & Cross-ISA Suite (`OOD-454`, `N = 454`)

| System | RealWorld-CVE (`96`) | Zero-Contam (`118`) | Crash-Parity (`60`) | ARM64 (`180`) | Pooled OOD-454 (`454`) | 95% CI | Build (%) | R2I | Inv. Callees |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `SK2Decompile-6.7B` | 28.12 | 49.15 | 63.33 | 58.89 | 50.44 (`229/454`) | `[46.0, 54.9]` | 87.2 | 91.5 | 0 |
| `Claude Opus 5.5` (`medium`, raw) | 40.62 | **97.46** | **91.67** | **92.78** | 82.82 (`376/454`) | `[79.3, 86.3]` | 87.4 | 88.2 | 2 |
| `Rosetta-Fast` (`no thinking`) | 77.08 | 88.14 | **91.67** | 81.11 | 83.48 (`379/454`) | `[80.0, 86.8]` | **99.6** | 88.2 | 0 |
| `Base` (`high`, 0 RL) | 86.46 | 92.37 | **91.67** | 83.89 | 87.67 (`398/454`) | `[84.8, 90.7]` | 92.1 | 71.3 | 0 |
| `GPT-6 Astra` (`medium`, raw) | 83.33 | 92.37 | 85.00 | 90.00 | 88.55 (`402/454`) | `[85.5, 91.4]` | 95.4 | 83.1 | 52 |
| `Rosetta` (`medium`) | 88.54 | 91.53 | **91.67** | 88.89 | 89.87 (`408/454`) | `[87.0, 92.7]` | 97.8 | **88.9** | **0** |
| `GPT-6 Astra` (`medium`, **struct-dedup**) | 96.88 | 92.37 | 85.00 | 90.00 | 91.41 (`415/454`) | — | 98.2 | 83.1 | 52 |
| **`Rosetta` (`high`, 3.4B active)** | 92.71 | 95.76 | 90.00 | 88.33 | **91.41 (`415/454`)** | `[88.8, 93.8]` | 97.6 | 87.9 | **0** |
| `Claude Opus 5.5` (`medium`, **struct-dedup**) | **97.92** | **97.46** | **91.67** | **92.78** | **94.93 (`431/454`)** | — | **100.0** | 88.2 | 2 |
| *`Rosetta-Repair` (3-turn loop, same weights)* | *98.96* | *94.92* | *98.33* | *98.33* | *97.58 (`443/454`)* | *`[96.0, 98.9]`* | *99.1* | *88.8* | *0* |

Exact paired McNemar tests on OOD-454:
- **`Rosetta (high)` vs. `Base (high, 0 RL)`:** `91.41% vs. 87.67%` (**`+3.74%`**, `+28/-11`, **`p = 0.0095`**).
- **Raw single-pass vs. frontiers:** `Rosetta (high)` beats raw `Claude Opus 5.5` by **`+8.59%`** (`+58/-19`, **`p = 9.78e-06`**) and leads raw `GPT-6 Astra` by `+2.86%` (`+28/-15`, `p = 0.066`).
- **Struct-dedup vs. frontiers:** After stripping duplicate task-provided struct definitions from frontier outputs, `Rosetta` (`91.41%`) ties **`GPT-6 Astra` (`91.41%`)** while inventing **`0` helper callees** (vs. `52` for `Astra` on OOD-454 / `115` total), and trails **`Claude Opus 5.5` (`94.93%`)**. Adding the optional 3-turn `Rosetta-Repair` binary-probe loop on the exact same `Rosetta` weights reaches **`97.58%` (`443/454`)** at `2,105` avg tok/fn.
- **Crash preservation (`136` crashing OOD functions = `48` CVE + `54` Crash-Parity + `34` ARM64):** `Rosetta (high)` keeps **`127/136`** (`47/48` CVE, `52/54` CP, `28/34` ARM64) and `Rosetta (medium)` keeps **`127/136`** (`47/48` CVE, **`54/54` CP**, `26/34` ARM64, `0` build fails) — ahead of `Base (high)` (`123/136`), raw `Astra` (`117/136`), raw `Opus 5.5` (`93/136`), and struct-dedup `Opus 5.5` (`125/136`). With `Rosetta-Repair`, crash preservation reaches **`134/136`** (`48/48` CVE, `53/54` CP, `33/34` ARM64).

### 4B. HumanEval Contamination & Forensic Memorization Probe (`N = 164` Stripped `-O0` Tasks)

On public HumanEval Track B (`N = 656`), `Claude Opus 5.5` scores `99.85%` Re-exe and `GPT-6 Astra` scores `96.65%` Re-exe. Checking how often each blind model reproduces the exact original HumanEval `-O0` parameter-name tuple from stripped binaries:

| System | Exact Full Parameter-Tuple Matches (`N = 164`) | Rare Multi-Arg Tuple Matches (`N = 57`) | Interpretation |
| --- | ---: | ---: | --- |
| `Claude Opus 5.5` | **133 / 164 (81.10%)** | **41 / 57 (71.93%)** | Strong verbatim HumanEval recall (e.g., `(paren_string, returnSize)`, `(music_string, count)`) |
| `Rosetta` (`high`) | 37 / 164 (22.56%) | 3 / 57 (5.26%) | Generic idioms only (e.g., `(strings, count)`) |
| `Rosetta-Fast` (`no thinking`) | 35 / 164 (21.34%) | 1 / 57 (1.75%) | Generic idioms only |
| `GPT-6 Astra` | 17 / 164 (10.37%) | 2 / 57 (3.51%) | Genuine reasoning on HumanEval; tied by `Rosetta` on dedup OOD-454 |

## 5. Downstream Security Auditing & Live ASan PoC Recovery (`N = 186`: 108 Vulnerable, 78 Benign)

Fixed blind security auditor (`runs/evals/security_audit_study.json`, uniform `N = 186` / `108` vulnerable denominator from `paper_verification_supplement.json["security_audit_n108_exact"]`):

| System | Mode | Precision (%) | Recall (%) | F1 (%) | FPR (%) | Exact CWE (%) | PoC Compiled (%) | Live ASan-Verified PoCs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Raw Ghidra` | Baseline | 67.76 | **95.37** | 79.23 | 62.82 | 69.44 | 6.48 | 5 / 108 (4.63%) |
| `SK2Decompile-6.7B` | Single-pass | 80.33 | 90.74 | 85.22 | 30.77 | 74.07 | 17.59 | 12 / 108 (11.11%) |
| `Claude Opus 5.5` | Blind `pass@1` | **89.19** | 91.67 | 90.41 | **15.38** | 74.07 | 18.52 | 14 / 108 (12.96%) |
| `GPT-6 Astra` | Blind `pass@1` | 81.10 | **95.37** | 87.66 | 30.77 | **75.93** | 13.89 | 14 / 108 (12.96%) |
| `Rosetta` (`medium`) | Blind `pass@1` | 83.47 | 93.52 | 88.21 | 25.64 | 75.00 | **25.93** | 20 / 108 (18.52%) |
| **`Rosetta` (`high`)** | **Blind `pass@1`** | 87.93 | 94.44 | **91.07*** | 17.95 | **75.93** | 24.07 | **22 / 108 (20.37%) — 1.57× Frontier** |
| *`Rosetta-Repair` (3-turn loop)* | *Same weights* | *86.32* | *93.52* | *89.78* | *20.51* | *75.93* | *30.56* | ***27 / 108 (25.00%) — 1.93× Frontier*** |
| *`Ground Truth Ref`* | *Oracle Source* | *91.53* | *100.00* | *95.58* | *12.82* | *83.33* | *34.26* | *31 / 108 (28.70%)* |

<sub>*On `185` non-empty outputs (`1` empty output treated as miss under uniform `N=186`), `Rosetta (high)` achieves `91.48%` F1 (`95.33%` recall, `76.64%` CWE).</sub>

## 6. Blind Readability Judge & Anti-Hacking Audits

- **Position-swapped 12-criterion blind readability judge (`0` parse fallbacks, `N = 60` pairs each on `eval_humaneval_fullabi.jsonl`, `judge_rosetta_v8_vs_*.json`):**
  - `Rosetta (high)` vs. `Raw Ghidra`: **`59–1–0`** (**98.3%** win rate; mean score **8.27 vs. 2.39**).
  - `Rosetta (high)` vs. `SK2Decompile-6.7B`: **`43–5–12`** (**71.7%** overall / **89.6%** non-tie win rate; mean score **7.83 vs. 6.34**; `+10.0 pts` over v4's `37–8–15`).
- **Automated reward-hacking audits (`eval/audit_hacking.py`):**
  - **Current release (`runs/evals/audit_hacking_v8.json`, 9 runs including `Rosetta-Repair`, `8,177` functions):** `0` forbidden cheats, `0` passing forbidden constructs, `0` suspicious hits, `0` `#define` aliases, `0` unmatched `exit()` calls, `0` passing stubs → **`CLEAN_ZERO_CHEATING`**.
  - **Prior v4 release (`runs/evals/audit_hacking_v4.json`, 9 runs, `10,029` functions; `18,206` total audited):** `0` passing forbidden constructs, `0` `#define` aliases, `0` unmatched `exit()` calls → **`CLEAN_ALL_BLOCKED_BY_GUARD`**.
- **AST Invention Parity (`decomp_verify/ast_audit.py`):** Under the exact same current `ast_audit.py`, `Rosetta` achieves lower invention rates than both `Base` (`0.1951`) and prior v4 (`0.0115` vs. `0.0196` on 8-Bench `high`; `0.0015` vs. `0.0046–0.0122` on Track B `low`/`medium`; `0` inventions on all `96` RealWorld-CVE functions). `Rosetta-Repair` totals only `16` inventions across `1,481` functions (`1` callee across 8-Bench, `0` callees across OOD-454).

## 7. Checkpoint Progression Archive (v4 → v7 → Current v8)

For reproducibility against earlier runs and `paper_data.json`:

| Checkpoint | Stage | Track B (`high`, Re-exe / Fuzz) | 8-Bench (`med` / `high`) | OOD-454 (`med` / `high`) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `rl_v4_think_s100_best_s0060` (`v4`) | Stage 0 GSPO (`5,059` tasks) | 85.52% / 80.79% | 77.31% / 80.42% (`c1437: 80.65%`) | 88.11% / **92.29%** (`128/136` crashes) | Prior `Rosetta+` checkpoint; `p = 0.48` vs current on OOD-454; v4 security audit: `29/108` PoCs (`88.50%` F1) |
| `rl_v7_sdpo_kl_rlvr_s60_best_s0015` (`v7`) | Stage 2 `SDPO → KL-GSPO` | — | — | **90.75%** / 90.09% | Intermediate OOD-454 `med` peak (`94.79%` CVE) |
| **`rl_v8_he_sota_s60_best_s0045` (`Rosetta`)** | Stage 3 `5,908`-task `KL-GSPO` | **86.59% / 83.54%** | **79.47% / 81.09%** (`c1437: 81.21%`) | 89.87% / 91.41% (`127/136` crashes) | Current flagship: `+2.16 pts` 8-Bench `med` (`p = 0.019`), `+2.74 pts` Track B & Track A fuzz (`p = 0.060` / `0.025`), `#1` single-pass F1 (`91.07%`), `+10 pts` judge vs SK2 |
| *`Rosetta-Repair` (`v3` legacy vs `v8` current)* | *3-turn CEGAR loop* | — | *87.31% → **94.73%*** | *93.83% → **97.58%*** | *Upgraded onto flagship `Rosetta` weights (`48/48` CVE crashes kept, `27/108` PoCs; legacy v3 reached `45/108` PoCs with signature-seeded Turn 1)* |

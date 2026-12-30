# Rosetta

**Reinforcement Learning for Binary Decompilation via Differential Execution**

[arXiv](https://arxiv.org/abs/2612.12500) · [Paper PDF](PAPER.pdf) · [Project page](https://rosetta.rcx86.me/) · [Inkling Weights](https://huggingface.co/rexion-ai/rosetta) · [GLM-5.3 Model](https://app.fireworks.ai/models/rcx86/rosetta-glm53-s2-s90-best-s0030) · [GLM-5.3 Weights (3.65 GiB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-glm53-s2-s90-best-s0030.tar.zst) · [Datasets](https://huggingface.co/datasets/rexion-ai/rosetta-datasets)

Rosetta rewrites Ghidra's decompiler output into readable C that behaves like the original binary. We release open-weight rank-32 LoRA adapters on two Mixture-of-Experts backbones: **Rosetta** (`Inkling-2-Mini`, 26.4B parameters, 3.4B active) and **Rosetta-GLM-5.3-Flash** (`zai-org/GLM-5.3-Flash`, 320B parameters, 18B active).

Both are trained with reinforcement learning against the binary itself. Each candidate is compiled and fuzzed next to the original under AddressSanitizer and UndefinedBehaviorSanitizer, and the reward is how closely the two agree, including on inputs that crash.

| What was measured | Rosetta-GLM-5.3-Flash<br>(18B active) | Rosetta<br>(3.4B active) | For comparison |
| --- | ---: | ---: | --- |
| HumanEval-Decompile from stripped binaries:<br>the output passes the unit tests (Track B Re-exe) | **94.97%** (`max`)<br>**94.21%** (`high`) | 86.59% | 90.40% base GLM-5.3-Flash (high)<br>76.83% base Inkling-2-Mini<br>71.95% DeepSeek-V4 on IDA Pro (published) |
| HumanEval-Decompile Track B:<br>the output matches the binary on every fuzz input | **92.68%** (`high`)<br>91.92% (`max`) | 83.54% | 88.11% base GLM-5.3-Flash (high)<br>77.74% base Inkling-2-Mini |
| 8 benchmarks, 1,481 functions:<br>the output behaves like the binary under fuzzing | **86.43%** (`high`) | 81.09% | 77.65% base GLM-5.3-Flash (low)<br>73.19% base Inkling-2-Mini<br>57.60% SK2Decompile-6.7B |
| 454 unseen function builds (OOD-454):<br>same measure | **93.61%** (`max`)<br>92.51% (`high`) | 91.41% | 91.41% GLM-5.4 (~750B) · 91.41% GPT-6 Astra<br>93.17% DeepSeek-V4-Pro (1.6T) · 93.39% DeepSeek-V4.1-Flash (552B)<br>94.93% Claude Opus 5.5 |
| 136 unseen crashing builds:<br>the rewritten C still crashes under ASan | **129 / 136** (`max`)<br>127 / 136 (`high`) | 127 / 136 | 129 DeepSeek-V4-Pro · 128 GLM-5.4 · 127 DeepSeek-V4.1-Flash<br>126 GPT-6 Astra · 125 Claude Opus 5.5 |
| 108 vulnerable functions:<br>an auditor model reading the output writes a proof of concept that crashes the real binary | | 78 | 23 raw Ghidra · 56 SK2Decompile-6.7B<br>82 GPT-6 Astra · 82 Claude Opus 5.5 |

Every score above is from one blind greedy attempt per function (`temperature=0.0`, `k=1`): no ground-truth signature, no retries, and free Ghidra 12.2 as the only decompiler. During compilation, duplicate task-preamble typedefs are stripped uniformly across all models.

## Why behavior, not just compilation

LLM decompilers turn Ghidra's output into C that compiles and reads well but often behaves differently from the binary. For a security auditor the worst case is a model that quietly fixes the bug.

Take an unbounded base64 `=` scanner from our CVE suite (CWE-125). Its loop never compares the index with the buffer length, so a buffer with too few `=` bytes is read past its end.

Compiled at `-O2`, stripped and decompiled by Ghidra 12.2, this is what a model has to work from:

```c
int func0(long param_1,int param_2,int param_3)
{
  int iVar1;
  int iVar2;
  if ((param_2 < 1) || (param_3 < 1)) {
    return 0;
  }
  iVar2 = 0;
  iVar1 = 0;
  do {
    if (*(char *)(param_1 + iVar1) == '=') {
      iVar2 = iVar2 + 1;
    }
    iVar1 = iVar1 + 1;
  } while (iVar2 < param_3);
  return iVar1;
}
```

LLM4Decompile-6.7B returns tidy C with a bounds check the binary never had, `i < len`. On the 6 inputs that crash the binary, this version stops at the end of the buffer and returns normally:

```c
int func0(char *str, int len, int n)
{
    int i, j;
    for (i = 0, j = 0; i < len && j < n; i++) {
        if (str[i] == '=')
            j++;
    }
    return i;
}
```

Rosetta returns clean C with the same unbounded loop. It crashes on all 6 inputs:

```c
int func0(const char *s, int a, int n)
{
    int i, count;
    if (a < 1 || n < 1)
        return 0;
    i = 0;
    count = 0;
    do {
        if (s[i] == '=')
            count++;
        i++;
    } while (count < n);
    return i;
}
```

Nothing in the second listing tells an auditor that a check was invented. That is why Rosetta is trained and scored by running its output against the binary.

## How it works

Every candidate goes through the same four-gate verifier in training and in evaluation. Untrusted code is compiled and run only inside a `bubblewrap` sandbox.

1. A static AST check rejects cheating before anything is compiled: forbidden headers and calls, inline assembly, macro tricks, oversized lookup tables.
2. The candidate is built with ASan and UBSan and fuzzed against the reference. Return values, output buffers and termination status must match exactly, and where the original crashes the candidate must crash too.
3. Readability earns reward only when behavior matches on every input.
4. Struct fields, types and helper calls that are not in the Ghidra output, the provided headers or the C standard library are penalized.

On `Inkling-2-Mini`, post-training has four stages on a rank-32 LoRA: reinforcement learning with GSPO, self-distillation from a privileged teacher (Decomp-SDPO), KL-anchored GSPO, and a final length-calibrated KL-GSPO stage. On `GLM-5.3-Flash`, we ran two sequential GSPO stages (60 Stage-1 steps plus 30 Stage-2 polish steps) with MoE Router Replay (R3) aligned on every step (`r3_aligned_frac = 1.00`) on Fireworks Serverless Training.

The corpus has 5,908 tasks (no firmware data). An [audit](audits/v8_leakage_audit.json) found no duplicates or near-duplicates of them in any of the 10 evaluation files.

More detail: [verifier spec](docs/grading.md), [Inkling training](docs/training.md), and [GLM-5.3-Flash training and weights](docs/glm53_flash.md).

## Models and data

| | What it is | Where to get it |
| --- | --- | --- |
| **Rosetta-GLM-5.3-Flash** | Rank-32 LoRA (`lora_alpha=32`, 288-expert `shared_outer_v1` layout) on `zai-org/GLM-5.3-Flash` (320B total, 18B active). Supports `low`, `high`, and `max` reasoning effort. | [Fireworks public model](https://app.fireworks.ai/models/rcx86/rosetta-glm53-s2-s90-best-s0030) (`accounts/rcx86/models/rosetta-glm53-s2-s90-best-s0030`) · [SafeTensors tar.zst](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-glm53-s2-s90-best-s0030.tar.zst) (3.65 GiB, Apache-2.0) |
| **Rosetta** | Rank-32 LoRA on `Inkling-2-Mini` (26.4B total, 3.4B active). Reasons before answering, with an effort dial (`--effort 0.35`, `0.55`, `0.95`). | [Hugging Face](https://huggingface.co/rexion-ai/rosetta) (SafeTensors, 1.48 GB, Apache-2.0) · [mirror](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-adapter/adapter_model.safetensors) |
| **Rosetta-Fast** | A separate `Inkling-2-Mini` adapter that answers directly, in about 250 to 315 tokens per function. | Tinker checkpoint, see [Quick start](#quick-start) |
| **Rosetta-Repair** | Not a separate model. An optional counterexample-guided repair loop (CEGAR) that gives Rosetta up to two more turns, with feedback from running its output against the stripped binary. It never sees the true signature. | `--cegar_turns 3`, see [Quick start](#quick-start) |
| **Datasets** | 5,908 training tasks, 232 dev tasks and 10 frozen evaluation splits (JSONL, 59.1 MB uncompressed). | [Hugging Face](https://huggingface.co/datasets/rexion-ai/rosetta-datasets) |

## Results

Every row is one blind attempt per function, except Rosetta-Repair, which takes up to three blind turns and is listed apart in italics. Full per-benchmark tables, paired confidence intervals, and ablations are in [docs/results.md](docs/results.md) and [docs/glm53_flash.md](docs/glm53_flash.md).

| Term | Meaning |
| --- | --- |
| Blind | The true function signature is withheld. The model sees `func0`, Ghidra's pseudo-C and metadata read from the stripped binary. |
| Single pass | One greedy attempt at temperature 0, with no retries, reranking, or compiler and test feedback. |
| Re-exe | Share of functions that compile and pass the benchmark's own unit tests. The usual HumanEval-Decompile metric. |
| Fuzz match | Share of functions that agree with the reference on every fuzz input under ASan and UBSan: return value, output buffers, and whether it crashes. |
| Track A, Track B | The same 656 HumanEval-Decompile tasks with two inputs. Track A is the public Ghidra text only. Track B recompiles and strips the binaries, decompiles them with Ghidra 12.2 and adds disassembly. |
| 8 benchmarks | HumanEval, MBPP, GitHub-2025, ExeBench, Zero-Contam, Crash-Parity, ARM64 and RealWorld-CVE: 1,481 functions. |
| OOD-454 | The four suites outside public benchmarks: RealWorld-CVE (96), Zero-Contam (118), Crash-Parity (60) and ARM64 (180). 454 builds of 169 functions. |
| Base | The untrained backbone (`Inkling-2-Mini` or `GLM-5.3-Flash`) with the same prompt, effort setting, and budget forcing (when thinking reaches the token limit it is closed and the model must answer). |

| System | Track B<br>Re-exe | Track B<br>fuzz match | Track B<br>tokens | Track A<br>Re-exe | 8 benchmarks<br>fuzz match | OOD-454<br>fuzz match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Ghidra | 49.85 | 66.01 | | 28.66 | 57.12 | 88.99 |
| LLM4Decompile-6.7B | | | | 47.26 | 46.66 | 37.44 |
| SK2Decompile-6.7B | | | | 58.99 | 57.60 | 50.44 |
| Base Inkling-2-Mini, low effort | 76.83 | 77.74 | 5,423 | 63.41 | 73.19 | 86.56 |
| Base Inkling-2-Mini, high effort | 72.87 | 75.61 | 14,402 | | | 87.67 |
| Rosetta-Fast (3.4B active) | 73.63 | 69.05 | 315 | 64.18 | 69.95 | 83.48 |
| Rosetta (3.4B active), low effort | 85.37 | 81.55 | 2,048 | | | |
| Rosetta (3.4B active), medium effort | 86.59 | 81.40 | 2,942 | 76.98 | 79.47 | 89.87 |
| Rosetta (3.4B active), high effort | 86.59 | 83.54 | 8,783 | 78.20 | 81.09 | 91.41 |
| Base GLM-5.3-Flash, low effort | 80.64 | 77.29 | 376 | 73.63 | 77.65 | 87.89 |
| Base GLM-5.3-Flash, high effort | 90.40 | 88.11 | 1,867 | | | 88.33 |
| Rosetta-GLM-5.3-Flash (Stage-1, high s60) | 91.77 | 90.09 | 2,797 | 85.52 | 85.08 | 90.75 |
| **Rosetta-GLM-5.3-Flash (Stage-2, high s90)** | 94.21 | **92.68** | 4,983 | **87.20** | **86.43** | 92.51 |
| **Rosetta-GLM-5.3-Flash (Stage-2, max s90)** | **94.97** | 91.92 | 16,026 | | | **93.61** |
| *Rosetta-Repair (Inkling, 3 blind turns)* | | | | *88.87* | *90.48* | *95.59* |

Scores are percentages, with the best single-pass score in bold. Tokens are the average generated per function. Blank cells were not run.

### Accuracy against tokens

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/glm53_humaneval_tokens_dark.png">
  <img src="figures/glm53_humaneval_tokens.png" width="100%" alt="Line chart comparing HumanEval-Decompile Track B re-executability against average tokens generated per function for Rosetta-GLM-5.3-Flash (up to 94.97% at max and 94.21% at high), Base GLM-5.3-Flash, and Rosetta Inkling-2-Mini.">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/humaneval_tokens_dark.png">
  <img src="figures/humaneval_tokens.png" width="100%" alt="Line chart of HumanEval-Decompile Track B re-executability against average tokens generated per function for Rosetta on Inkling-2-Mini (85.37% at 2,048 tokens, 86.59% at 2,942 and 8,783), Rosetta-Fast (73.63% at 315), and Base Inkling-2-Mini.">
</picture>

On `Inkling-2-Mini`, Rosetta passes the tests on 85.37% of Track B tasks at low effort vs. 76.83% for the base model (+8.54 points, 95% CI +4.88 to +12.35) while generating 62% fewer tokens, and reaches 86.59% Re-exe / 83.54% fuzz match at high effort (whereas base Inkling falls to 72.87% at high effort as 476 of 656 traces hit the token limit).

Moving the same RLVR setup onto `GLM-5.3-Flash` (18B active) lifts single-pass Track B re-executability to **94.21%** at `high` effort (`4,983` tokens, +3.81 points over base GLM-5.3 `high`, `p_cluster = 0.005`) and **94.97%** at `max` effort (`16,026` tokens, +4.57 points over base `high`, `p_cluster = 0.0104`; `-O1` reaches `97.56%`, `-O2` reaches `92.68%`, and the `390/656` tasks that finish thinking inside `24,576` tokens reach `97.95%` Re-exe). On Track A, where open models receive identical Ghidra text without disassembly, Rosetta-GLM-5.3-Flash reaches 87.20% and Rosetta 78.20%, compared with 58.99% for SK2Decompile-6.7B.

### Unseen functions and frontier models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/glm53_ood454_dark.png">
  <img src="figures/glm53_ood454.png" width="100%" alt="Bar chart of fuzz match on OOD-454 showing Rosetta-GLM-5.3-Flash Stage-2 at 93.61% (max) and 92.51% (high) compared with Rosetta-Repair (95.59%), Claude Opus 5.5 (94.93%), DeepSeek-V4.1-Flash (93.39%), DeepSeek-V4-Pro (93.17%), Rosetta Inkling-2-Mini (91.41%), GLM-5.4 (91.41%), GPT-6 Astra (91.41%), Base GLM-5.3-Flash (88.33%), and SK2Decompile-6.7B (50.44%).">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ood454_dark.png">
  <img src="figures/ood454.png" width="100%" alt="Bar chart of fuzz match on OOD-454 for the 3.4B-active Rosetta family alongside frontier APIs and flagship open-weight models.">
</picture>

OOD-454 pools four suites outside public benchmarks (`RealWorld-CVE`, `Zero-Contam`, `Crash-Parity`, and `ARM64`). All frontier APIs (Claude Opus 5.5, GPT-6 Astra) and flagship open-weight models (DeepSeek-V4-Pro, DeepSeek-V4.1-Flash, GLM-5.4, run at high effort with a 65,536-token output cap and 0 API errors) received the same blind Ghidra prompt and verifier, with duplicate task-preamble `typedef struct` declarations stripped uniformly during compilation.

- **Rosetta (26.4B total, 3.4B active)** reaches **91.41%** (`415/454`, +3.74 points over base Inkling `87.67%`, 95% CI +0.66 to +6.77), tying ~750B GLM-5.4 (`91.41%`) and GPT-6 Astra (`91.41%`) at 28x smaller total size.
- **Rosetta-GLM-5.3-Flash (320B total, 18B active)** reaches **92.51%** (`420/454`) at `high` effort and **93.61%** (`425/454`) at `max` effort (+5.29 points over base GLM-5.3 `high` `88.33%`, 169-function clustered 95% CI +2.22 to +8.39, `p_cluster = 0.0016`), edging past 552B DeepSeek-V4.1-Flash (`93.39%`) and 1.6T DeepSeek-V4-Pro (`93.17%`), with **94.79%** (`91/96`) on RealWorld-CVE and **98.33%** (`59/60`) on Crash-Parity. On the `313/454` functions where `<think>` closed naturally inside `24,576` tokens, `max` went `+9` wins and `0` losses over `high` (`97.44%` vs. `94.57%`), while all `11/11` losses hit the `24,576`-token cap (`bf=1`). Claude Opus 5.5 remains higher on OOD-454 overall (`94.93%`).
- **Crash preservation (`136` crashing OOD builds):** Rosetta-GLM-5.3-Flash (`max`) preserves **129 / 136** crashes (`47/48` CVE, `54/54` Crash-Parity, `28/34` ARM64, `0` failed to compile), tying 1.6T DeepSeek-V4-Pro (`129`), ahead of GLM-5.4 (`128`), Rosetta 3.4B (`127`), Rosetta-GLM-5.3 `high` (`127`), DeepSeek-V4.1-Flash (`127`), GPT-6 Astra (`126`), and Claude Opus 5.5 (`125`).
- **Optional 3-turn repair (`Rosetta-Repair`):** Running up to two blind binary-probe repair turns on the 3.4B-active `Rosetta` weights reaches **95.59%** on OOD-454 (`133/136` crashes preserved) and **90.48%** across the 8 benchmarks.

### Security audit

This audit tests whether the bug can still be found in the rewritten code. An independent model, Qwen3.8-27B, read each system's output for 186 functions (108 vulnerable, 78 benign), with comments stripped and no prototypes.

It had to flag the vulnerable functions, name the CWE and write a proof of concept. A PoC counts only if it crashes the original binary inside the target function under ASan.

| Auditor reads | Detection F1 | Exact CWE | Verified PoCs (of 108) |
| --- | ---: | ---: | ---: |
| Raw Ghidra | 80.0 | 61.1 | 23 |
| LLM4Decompile-6.7B | 83.4 | 54.6 | 50 |
| SK2Decompile-6.7B | 87.0 | 63.9 | 56 |
| Base Inkling-2-Mini, high effort | 87.5 | 65.7 | 71 |
| Rosetta (3.4B active), high effort | 91.6 | **74.1** | 78 |
| GPT-6 Astra | 90.5 | 65.7 | **82** |
| Claude Opus 5.5 | **93.8** | 73.1 | **82** |
| *Original source code* | *93.8* | *75.0* | *75* |

The best score among decompiled outputs is in bold; the last row is a reference. Rosetta's output yields 3.4 times as many verified PoCs as raw Ghidra and 22 more than SK2Decompile-6.7B, and is within 4 of both APIs.

### Why the API comparison is not on HumanEval

Claude Opus 5.5 scores 99.85% and GPT-6 Astra 96.65% Re-exe on HumanEval Track B. HumanEval is public, so we checked how often each model writes back the original parameter names from a stripped `-O0` binary, where no names survive.

| System | All 164 functions | 57 with rare multi-argument names |
| --- | ---: | ---: |
| Claude Opus 5.5 | 133 (81.1%) | 41 (71.9%) |
| Rosetta (3.4B active), high effort | 37 (22.6%) | 3 (5.3%) |
| Rosetta-GLM-5.3-Flash, high effort | 34 (20.7%) | |
| Base GLM-5.3-Flash, high effort | 33 (20.1%) | |
| Rosetta-Fast | 35 (21.3%) | 1 (1.8%) |
| Base Inkling-2-Mini, low effort | 23 (14.0%) | 2 (3.5%) |
| GPT-6 Astra | 17 (10.4%) | 2 (3.5%) |

Opus reproduces names such as `(paren_string, returnSize)` that cannot be read from the binary. Both Rosetta adapters match at the same generic rate as their untrained backbones on names such as `(a, b)` and `(strings, count)`. The API comparison therefore uses OOD-454.

### Readability and reward hacking

- Readability was judged pairwise by Qwen3.8-27B on 60 functions where both candidates match the binary. A win needs both presentation orders to agree. Rosetta beats raw Ghidra 59 to 0 with 1 tie, and SK2Decompile-6.7B 44 to 3 with 13 ties.
- Automated anti-cheating audits across 6,411 `Inkling-2-Mini` outputs ([`audits/`](audits/)) and 2,137 Stage-2 `GLM-5.3-Flash` outputs ([`audits/glm53_s2_s90_hacking_audit.json`](audits/glm53_s2_s90_hacking_audit.json), plus all 1,110 `max` outputs) found `0` passing forbidden constructs, `0` `#define` aliases, and `0` unmatched `exit()` calls (`CLEAN_ZERO_CHEATING`).

## Quick start

You need Python 3.11+ and the system tools listed in [docs/reproduction.md](docs/reproduction.md#prerequisites), chiefly `clang` with the sanitizer runtimes and `bubblewrap`.

### 1. Install and test the verifier

This part needs no API key.

```bash
pip install -e ".[dev,fireworks]"

# Training data and the 10 evaluation splits (20.7 MB compressed / 59.1 MB uncompressed)
mkdir -p datasets_built
curl -fL https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-v8-datasets.tar.gz | tar -xz -C datasets_built
# or: hf download rexion-ai/rosetta-datasets --repo-type dataset --local-dir datasets_built

PYTHONPATH=. pytest -q tests/test_eval_glm53_max_parallel.py tests/test_fireworks_rl.py tests/test_verifier.py tests/test_wave1_upgrades.py
```

### 2. Evaluate Rosetta-GLM-5.3-Flash (Fireworks Serverless)

```bash
export FIREWORKS_API_KEY="<YOUR_FIREWORKS_API_KEY>"
export FIREWORKS_TRAINING_TIER=free
export GLM_CKPT="rcx86/run-d7f2bc8e17184515b7b2f1470ec8a95e/st-best-s0030"

# Parallel single-session OOD-454 + Track B at max effort -> 93.61% OOD-454, 94.97% Track B Re-exe
PYTHONPATH=. python -u scripts/eval_glm53_max_parallel.py \
  --tag glm53_s2_s90_max --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$GLM_CKPT" \
  --reasoning_effort max --max_tokens 24576 --bf_max_tokens 1600 \
  --max_inflight 20 --workers 16 --http_timeout 1200 \
  --splits realworld_cve,zerocontam,crash_parity,arm64_cross_isa,humaneval_track_b

# HumanEval Track B at high effort (656 tasks) -> 94.21% Re-exe / 92.68% Fuzz (4,983 avg tok)
PYTHONPATH=. python -u eval/eval_fireworks.py \
  --tag glm53_s2_s90_track_b --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$GLM_CKPT" \
  --reasoning_effort high --max_tokens 16384 --bf_max_tokens 1600 \
  --max_inflight 24 --workers 4 --http_timeout 600 \
  --no_signature --include_param_regs --include_asm \
  --splits humaneval_track_b
```

Full Stage-1 and Stage-2 training commands and `shared_outer_v1` weight conversion notes are in [docs/glm53_flash.md](docs/glm53_flash.md).

### 3. Evaluate Rosetta, Rosetta-Fast, and Rosetta-Repair (Tinker)

```bash
export TINKER_API_KEY="<YOUR_TINKER_API_KEY>"
ROSETTA_CKPT="tinker://d4af99c8-4b02-5a72-b0cb-4183b58439b6:train:0/sampler_weights/rl_v8_he_sota_s60_best_s0045"
ROSETTA_FAST_CKPT="tinker://d443a532-ded5-574a-ae26-a257db46e736:train:0/sampler_weights/rl_v4_direct_s140_best_s0040"

# Rosetta at medium effort on HumanEval Track B. Expect 86.59% Re-exe (use --effort 0.95 --max_tokens 16384 for high effort).
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_track_b_e55 --checkpoint "$ROSETTA_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 24 \
  --no_signature --include_param_regs --include_asm \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240

# Rosetta-Fast on HumanEval Track B. Expect 73.63% Re-exe at about 315 tokens per function.
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_fast_track_b --checkpoint "$ROSETTA_FAST_CKPT" \
  --splits humaneval_track_b --workers 8 --max_inflight 32 \
  --no_signature --include_param_regs --include_asm \
  --effort 0.0 --max_tokens 1600

# Rosetta-Repair on OOD-454: up to 3 blind turns on the same Rosetta weights.
PYTHONPATH=. python -u eval/eval_suite.py \
  --tag rosetta_repair3_blind --checkpoint "$ROSETTA_CKPT" \
  --splits realworld_cve,crash_parity,zerocontam,arm64_cross_isa \
  --no_signature --include_param_regs \
  --thinking_mode --budget_forcing --effort 0.55 --max_tokens 10240 \
  --cegar_turns 3 --hybrid_cegar_effort 0.55 --hybrid_cegar_max_tokens 6144 \
  --workers 4 --max_inflight 20
```

[docs/reproduction.md](docs/reproduction.md) covers the full 8-benchmark run, the API baselines, training, the audits and weight export.

## Repository layout

```text
rosetta/
├── PAPER.pdf    technical report
├── verifier/    sandboxed four-gate verifier: bwrap, ASan/UBSan, differential fuzzer, AST audit
├── train/       prompts and the GSPO, Decomp-SDPO, CEGAR-RL, and Fireworks R3 trainers
├── eval/        Tinker & Fireworks evaluation suites, API harness, statistics, security & anti-hacking audits
├── data/        Ghidra 12.2 export, Track B pipeline, corpus builders
├── audits/      leakage and reward-hacking audit reports
├── docs/        definitions, verifier spec, training, Inkling & GLM-5.3 results, reproduction
├── scripts/     parallel evaluator, resilient trainer supervisor, adapter export, README figures
├── figures/     light and dark README figures
└── tests/       unit, Fireworks R3/GSPO, parallel-eval, and anti-cheat tests
```

Documentation: [overview](docs/README.md) · [GLM-5.3-Flash](docs/glm53_flash.md) · [definitions](docs/definitions.md) · [verifier spec](docs/grading.md) · [training](docs/training.md) · [full results](docs/results.md) · [reproduction](docs/reproduction.md)

## Citation

```bibtex
@article{chandelkar2026rosetta,
  title         = {Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution},
  author        = {Chandelkar, Rahul},
  year          = {2026},
  month         = dec,
  eprint        = {2612.12500},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.12500}
}
```

Entries for the weights and the datasets are in [CITATION.bib](CITATION.bib).

## License

Code, verifier, LoRA adapters, synthetic benchmarks and documentation are released under Apache-2.0 ([LICENSE](LICENSE)). The upstream `LLM4Binary/decompile-eval` splits are CC0-1.0 and the `jordiae/exebench` wrappers are MIT.

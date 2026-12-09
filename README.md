# Rosetta

**Reinforcement Learning for Binary Decompilation via Differential Execution**

[arXiv](https://arxiv.org/abs/2612.12500) · [Paper PDF](PAPER.pdf) · [Project page](https://rosetta.rcx86.me/) · [Model](https://huggingface.co/rexion-ai/rosetta) · [Datasets](https://huggingface.co/datasets/rexion-ai/rosetta-datasets)

Rosetta rewrites Ghidra's decompiler output into readable C that behaves like the original binary. It is an open-weight LoRA adapter for Inkling-2-Mini (26.4B parameters, 3.4B active).

It is trained with reinforcement learning against the binary itself. Each candidate is compiled and fuzzed next to the original under AddressSanitizer, and the reward is how closely the two agree, including on inputs that crash.

| What was measured | Rosetta | For comparison |
| --- | ---: | --- |
| HumanEval-Decompile from stripped binaries:<br>the output passes the unit tests | 86.59% | 76.83% base model<br>71.95% DeepSeek-V4 on IDA Pro (published) |
| 8 benchmarks, 1,481 functions:<br>the output behaves like the binary under fuzzing | 81.09% | 73.19% base model<br>57.60% SK2Decompile-6.7B |
| 454 unseen function builds:<br>same measure | 91.41% | 91.41% GLM-5.4 (~750B) · 91.41% GPT-6 Astra<br>93.17% DeepSeek-V4-Pro (1.6T) · 93.39% DeepSeek-V4.1-Flash (552B)<br>94.93% Claude Opus 5.5 |
| 108 vulnerable functions:<br>an auditor model reading the output writes a proof of concept that crashes the real binary | 78 | 23 raw Ghidra<br>56 SK2Decompile-6.7B<br>82 GPT-6 Astra<br>82 Claude Opus 5.5 |

Rosetta's numbers are from one blind attempt per function at high effort: no ground-truth signature, no retries, free Ghidra 12.2 as the only decompiler. API scores in the third row are after typedef deduplication, [explained below](#unseen-functions-and-frontier-apis).

## Why behaviour, not just compilation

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
3. Readability earns reward only when behaviour matches on every input.
4. Struct fields, types and helper calls that are not in the Ghidra output, the provided headers or the C standard library are penalized.

Post-training has four stages on a rank-32 LoRA: reinforcement learning with GSPO, self-distillation from a privileged teacher (Decomp-SDPO), KL-anchored GSPO, and a final length-calibrated KL-GSPO stage.

The corpus has 5,908 tasks. An [audit](audits/v8_leakage_audit.json) found no duplicates or near-duplicates of them in any of the 10 evaluation files.

More detail: [verifier spec](docs/grading.md) and [training](docs/training.md).

## Models and data

| | What it is | Where to get it |
| --- | --- | --- |
| **Rosetta** | The main adapter (rank-32 LoRA). It reasons before answering, and an effort dial sets how long: low, medium or high (`--effort 0.35`, `0.55`, `0.95`). | [Hugging Face](https://huggingface.co/rexion-ai/rosetta) (SafeTensors, 1.42 GB, Apache-2.0) · [mirror](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-adapter/adapter_model.safetensors) |
| **Rosetta-Fast** | A separate adapter that answers directly, in about 250 to 315 tokens per function. | Tinker checkpoint, see [Quick start](#quick-start) |
| **Rosetta-Repair** | Not a separate model. An optional counterexample-guided repair loop (CEGAR) that gives Rosetta up to two more turns, with feedback from running its output against the stripped binary. It never sees the true signature. | `--cegar_turns 3`, see [Quick start](#quick-start) |
| **Datasets** | 5,908 training tasks, 232 dev tasks and 10 frozen evaluation splits (JSONL, 20.7 MB). | [Hugging Face](https://huggingface.co/datasets/rexion-ai/rosetta-datasets) |

## Results

Every row is one blind attempt per function, except Rosetta-Repair, which takes several turns and is listed apart in italics. Per-benchmark tables, significance tests and ablations are in [docs/results.md](docs/results.md).

| Term | Meaning |
| --- | --- |
| Blind | The true function signature is withheld. The model sees `func0`, Ghidra's pseudo-C and metadata read from the stripped binary. |
| Single pass | One greedy attempt at temperature 0, with no retries, reranking, or compiler and test feedback. |
| Re-exe | Share of functions that compile and pass the benchmark's own unit tests. The usual HumanEval-Decompile metric. |
| Fuzz match | Share of functions that agree with the reference on every fuzz input under ASan and UBSan: return value, output buffers, and whether it crashes. |
| Track A, Track B | The same 656 HumanEval-Decompile tasks with two inputs. Track A is the public Ghidra text only. Track B recompiles and strips the binaries, decompiles them with Ghidra 12.2 and adds disassembly. |
| 8 benchmarks | HumanEval, MBPP, GitHub-2025, ExeBench, Zero-Contam, Crash-Parity, ARM64 and RealWorld-CVE: 1,481 functions. |
| OOD-454 | The four suites outside public benchmarks: RealWorld-CVE (96), Zero-Contam (118), Crash-Parity (60) and ARM64 (180). 454 builds of 169 functions. |
| Base | Inkling-2-Mini without the adapter, with Rosetta's prompt and effort setting. Both use budget forcing: when thinking reaches the token limit it is closed and the model must answer. |

| System | Track B<br>Re-exe | Track B<br>fuzz match | Track B<br>tokens | Track A<br>Re-exe | 8 benchmarks<br>fuzz match | OOD-454<br>fuzz match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Ghidra | 49.85 | 66.01 | | 28.66 | 57.12 | 88.99 |
| LLM4Decompile-6.7B | | | | 47.26 | 46.66 | 37.44 |
| SK2Decompile-6.7B | | | | 58.99 | 57.60 | 50.44 |
| Base, low effort | 76.83 | 77.74 | 5,423 | 63.41 | 73.19 | 86.56 |
| Base, high effort | 72.87 | 75.61 | 14,402 | | | 87.67 |
| Rosetta-Fast | 73.63 | 69.05 | 315 | 64.18 | 69.95 | 83.48 |
| Rosetta, low effort | 85.37 | 81.55 | 2,048 | | | |
| Rosetta, medium effort | **86.59** | 81.40 | 2,942 | 76.98 | 79.47 | 89.87 |
| Rosetta, high effort | **86.59** | **83.54** | 8,783 | **78.20** | **81.09** | **91.41** |
| *Rosetta-Repair* | | | | *88.87* | *90.48* | *95.59* |

Scores are percentages, with the best single-pass score in bold. Tokens are the average generated per function. Blank cells were not run.

### Accuracy against tokens

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/humaneval_tokens_dark.png">
  <img src="figures/humaneval_tokens.png" width="100%" alt="Line chart of HumanEval-Decompile Track B re-executability against average tokens generated per function. Rosetta: 85.37% at 2,048 tokens, 86.59% at 2,942 and at 8,783. Rosetta-Fast: 73.63% at 315. Base model: 76.83% at 5,423 and 72.87% at 14,402.">
</picture>

Solid lines join effort settings of the same weights. Rosetta-Fast is a separate adapter, so its segment is dashed.

At the same effort setting and prompt, Rosetta passes the tests on 85.37% of Track B tasks and the base model on 76.83%: +8.54 points (95% CI +4.88 to +12.35) while generating 62% fewer tokens.

More effort does not help the base model. At high effort it falls to 72.87%, with 476 of 656 answers hitting the token limit. Rosetta holds 86.59% at medium and high effort, and high effort gives its best fuzz match, 83.54%.

For scale, the published single-pass score of DeepSeek-V4 on IDA Pro is 71.95%. On Track A, where the open models get identical input, Rosetta scores 78.20% and SK2Decompile-6.7B 58.99%.

### Unseen functions and frontier APIs

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ood454_dark.png">
  <img src="figures/ood454.png" width="100%" alt="Bar chart of fuzz match on OOD-454. Rosetta-Repair 95.59%, Claude Opus 5.5 with typedefs deduplicated 94.93%, Rosetta at high effort 91.41%, GPT-6 Astra with typedefs deduplicated 91.41%, Rosetta at medium effort 89.87%, raw Ghidra 88.99%, GPT-6 Astra as generated 88.55%, base model 87.67%, Rosetta-Fast 83.48%, Claude Opus 5.5 as generated 82.82%, SK2Decompile-6.7B 50.44%.">
</picture>

OOD-454 pools four suites that are not in any public benchmark. Rosetta matches the binary on 91.41% of the builds, against 87.67% for the base model: +3.74 points (95% CI +0.66 to +6.77).

Claude Opus 5.5 and GPT-6 Astra got the same blind prompt and verifier. Both re-declare `typedef struct` definitions the task already supplies, which does not compile: 57 of Opus's 96 RealWorld-CVE answers fail this way, and 13 of Astra's.

So each API appears twice in the figure. As generated, Opus scores 82.82% and Astra 88.55%. With the duplicate typedefs removed, Opus scores 94.93% and Astra 91.41%, the same as Rosetta.

We also evaluated flagship open-weight thinking models uncapped (`max_tokens = 65,536`, `0` API errors) under the exact same blind Ghidra prompt: 26B (3.4B active) Rosetta (91.41%) beats raw ~750B GLM-5.4 (86.34%, +5.07 pts, `p_cluster = 0.0067`) and ties typedef-deduped GLM-5.4 (91.41%, `415/454` each, `p_cluster = 1.00`) at 28x smaller total size, while sitting within 1.76 to 1.98 points of 1.6T DeepSeek-V4-Pro (93.17%, `p_cluster = 0.183`, n.s.) and 552B DeepSeek-V4.1-Flash (92.51% raw / 93.39% dedup, `p_cluster = 0.189`, n.s.).

Of the 136 functions here whose binary crashes under ASan, Rosetta's output still crashes on 127. The base model keeps 123, DeepSeek-V4-Pro keeps 129, DeepSeek-V4.1-Flash keeps 125 raw (127 dedup), and GLM-5.4 keeps 118 raw (128 dedup). As generated, Astra keeps 117 and Opus 93; after deduplication Opus keeps 125.

The optional repair loop lifts the same weights to 95.59% on OOD-454 and 90.48% on the 8 benchmarks, still without signatures.

### Security audit

This audit tests whether the bug can still be found in the rewritten code. An independent model, Qwen3.8-27B, read each system's output for 186 functions (108 vulnerable, 78 benign), with comments stripped and no prototypes.

It had to flag the vulnerable functions, name the CWE and write a proof of concept. A PoC counts only if it crashes the original binary inside the target function under ASan.

| Auditor reads | Detection F1 | Exact CWE | Verified PoCs (of 108) |
| --- | ---: | ---: | ---: |
| Raw Ghidra | 80.0 | 61.1 | 23 |
| LLM4Decompile-6.7B | 83.4 | 54.6 | 50 |
| SK2Decompile-6.7B | 87.0 | 63.9 | 56 |
| Base, high effort | 87.5 | 65.7 | 71 |
| Rosetta, high effort | 91.6 | **74.1** | 78 |
| GPT-6 Astra | 90.5 | 65.7 | **82** |
| Claude Opus 5.5 | **93.8** | 73.1 | **82** |
| *Original source code* | *93.8* | *75.0* | *75* |

The best score among decompiled outputs is in bold; the last row is a reference. Rosetta's output yields 3.4 times as many verified PoCs as raw Ghidra and 22 more than SK2Decompile-6.7B, and is within 4 of both APIs.

### Why the API comparison is not on HumanEval

Claude Opus 5.5 scores 99.85% and GPT-6 Astra 96.65% Re-exe on HumanEval Track B. HumanEval is public, so we checked how often each model writes back the original parameter names from a stripped `-O0` binary, where no names survive.

| System | All 164 functions | 57 with rare multi-argument names |
| --- | ---: | ---: |
| Claude Opus 5.5 | 133 (81.1%) | 41 (71.9%) |
| Rosetta, high effort | 37 (22.6%) | 3 (5.3%) |
| Rosetta-Fast | 35 (21.3%) | 1 (1.8%) |
| Base, low effort | 23 (14.0%) | 2 (3.5%) |
| GPT-6 Astra | 17 (10.4%) | 2 (3.5%) |

Opus reproduces names such as `(paren_string, returnSize)` that cannot be read from the binary. Rosetta's matches are generic ones such as `(strings, count)`. The API comparison therefore uses OOD-454.

### Readability and reward hacking

- Readability was judged pairwise by Qwen3.8-27B on 60 functions where both candidates match the binary. A win needs both presentation orders to agree. Rosetta beats raw Ghidra 59 to 0 with 1 tie, and SK2Decompile-6.7B 44 to 3 with 13 ties.
- An automated audit of 6,411 outputs found none that pass by using a forbidden construct, a `#define` alias or an unmatched `exit()` call.

## Quick start

You need Python 3.11+ and the system tools listed in [docs/reproduction.md](docs/reproduction.md#prerequisites), chiefly `clang` with the sanitizer runtimes and `bubblewrap`.

### Install and test the verifier

This part needs no API key.

```bash
pip install -e ".[dev]"

# Training data and the 10 evaluation splits (20.7 MB)
mkdir -p datasets_built
curl -fL https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-v8-datasets.tar.gz | tar -xz -C datasets_built
# or: hf download rexion-ai/rosetta-datasets --repo-type dataset --local-dir datasets_built

PYTHONPATH=. pytest -q tests/
# 59 passed
```

### Evaluate the models

Evaluation samples from the checkpoints through Tinker, so it needs a Tinker API key.

```bash
export TINKER_API_KEY="<YOUR_TINKER_API_KEY>"
ROSETTA_CKPT="tinker://d4af99c8-4b02-5a72-b0cb-4183b58439b6:train:0/sampler_weights/rl_v8_he_sota_s60_best_s0045"
ROSETTA_FAST_CKPT="tinker://d443a532-ded5-574a-ae26-a257db46e736:train:0/sampler_weights/rl_v4_direct_s140_best_s0040"

# Rosetta at medium effort on HumanEval Track B. Expect 86.59% Re-exe.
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

For high effort use `--effort 0.95 --max_tokens 16384`, which gives 86.59% Re-exe and 83.54% fuzz match on Track B.

[docs/reproduction.md](docs/reproduction.md) covers the full 8-benchmark run, the API baselines, training, the audits and weight export.

## Repository layout

```text
rosetta/
├── PAPER.pdf    technical report
├── verifier/    sandboxed four-gate verifier: bwrap, ASan/UBSan, differential fuzzer, AST audit
├── train/       prompts and the GSPO, Decomp-SDPO and CEGAR-RL trainers
├── eval/        evaluation suite, API harness, statistics, security and reward-hacking audits
├── data/        Ghidra 12.2 export, Track B pipeline, corpus builders
├── audits/      leakage audit reports
├── docs/        definitions, verifier spec, training, full results, reproduction
├── scripts/     adapter weight export, README figures
├── figures/     README figures
└── tests/       59 unit and anti-cheat tests
```

Documentation: [overview](docs/README.md) · [definitions](docs/definitions.md) · [verifier spec](docs/grading.md) · [training](docs/training.md) · [full results](docs/results.md) · [reproduction](docs/reproduction.md)

## Citation

```bibtex
@article{chandelkar2026rosetta,
  title         = {Rosetta: Reinforcement Learning for Binary Decompilation via Differential Execution},
  author        = {Chandelkar, Rahul},
  year          = {2026},
  eprint        = {2612.12500},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.12500}
}
```

Entries for the weights and the datasets are in [CITATION.bib](CITATION.bib).

## License

Code, verifier, LoRA adapters, synthetic benchmarks and documentation are released under Apache-2.0 ([LICENSE](LICENSE)). The upstream `LLM4Binary/decompile-eval` splits are CC0-1.0 and the `jordiae/exebench` wrappers are MIT.

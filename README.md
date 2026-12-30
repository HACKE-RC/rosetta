# Rosetta-GLM-5.3-Flash

**Reinforcement Learning for Binary Decompilation on GLM-5.3-Flash**

[arXiv](https://arxiv.org/abs/2612.12500) · [Paper PDF](PAPER.pdf) · [Project page](https://rosetta.rcx86.me/) · [Fireworks Model](https://app.fireworks.ai/models/rcx86/rosetta-glm53-s2-s90-best-s0030) · [Weights (tar.zst, 3.65 GiB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-glm53-s2-s90-best-s0030.tar.zst) · [Datasets](https://huggingface.co/datasets/rexion-ai/rosetta-datasets)

This branch adds **Rosetta-GLM-5.3-Flash**, a rank-32 LoRA adapter for `zai-org/GLM-5.3-Flash` (320B total parameters, 18B active MoE) trained on the Rosetta binary decompilation corpus with no firmware data. It uses the same sandboxed differential-execution verifier as the `Inkling-2-Mini` release on `main`: every candidate C function is compiled with ASan and UBSan and fuzzed next to the original binary, including on inputs that crash.

| What was measured | Rosetta-GLM-5.3-Flash<br>(Stage-2, high / max*) | For comparison |
| --- | ---: | --- |
| HumanEval-Decompile from stripped binaries:<br>passes the unit tests (Track B Re-exe) | **94.97%** (`max`)<br>**94.21%** (`high`) | 90.40% base GLM-5.3-Flash (high)<br>86.59% Rosetta Inkling-2-Mini (high) |
| HumanEval-Decompile Track B:<br>matches the binary on every fuzz input | **92.68%** (`high`)<br>**91.92%** (`max`) | 88.11% base GLM-5.3-Flash (high)<br>83.54% Rosetta Inkling-2-Mini (high) |
| 8 benchmarks, 1,481 functions:<br>matches the binary under fuzzing | **86.43%** (`high`) | 77.65% base GLM-5.3-Flash (low)<br>81.09% Rosetta Inkling-2-Mini (high)<br>57.60% SK2Decompile-6.7B |
| 454 unseen function builds (OOD-454):<br>same measure | **93.61%** (`max`)<br>**92.51%** (`high`) | 88.33% base GLM-5.3-Flash (high)<br>91.41% Rosetta Inkling-2-Mini (high) · 91.41% GLM-5.4 (~750B) · 91.41% GPT-6 Astra<br>93.17% DeepSeek-V4-Pro (1.6T) · 93.39% DeepSeek-V4.1-Flash (552B)<br>94.93% Claude Opus 5.5 (typedefs deduped) |
| 136 unseen crashing builds:<br>the rewritten C still crashes under ASan | **129 / 136** (`max`)<br>**127 / 136** (`high`) | 118 base GLM-5.3-Flash (high)<br>127 Rosetta Inkling-2-Mini (high) · 127 DeepSeek-V4.1-Flash · 129 DeepSeek-V4-Pro<br>126 GPT-6 Astra · 125 Claude Opus 5.5 (typedefs deduped) |

*\*`high` was evaluated across all 9 benchmarks (`2,137` rows); `max` (`xhigh`, `max_tokens=24576`) is reported on completed HumanEval Track B (`656` rows) and OOD-454 (`454` rows) with `0` API errors.*

All Rosetta-GLM-5.3-Flash numbers come from one blind greedy attempt per function (`temperature=0.0`, `k=1`): no ground-truth signature, no retries, and free Ghidra 12.2 as the only decompiler. The full training run (60 Stage-1 steps plus 40 Stage-2 steps, checkpoint selected at cumulative step 90) ran on Fireworks Serverless Training.

## Why a larger backbone

The `Inkling-2-Mini` adapter on `main` (26.4B total, 3.4B active) already reaches 86.59% on HumanEval Track B and 91.41% on OOD-454. Where it struggles is long `-O2` and `-O3` functions with tangled control flow, multi-pointer ABIs, and ARM64 disassembly where one misread register breaks the whole function.

Moving the same RLVR setup onto `GLM-5.3-Flash` (320B total, 18B active) at `high` effort lifts single-pass Track B re-executability from 86.59% to 94.21% (+7.62 points) while generating 43% fewer tokens per function (4,983 vs. 8,783). On the 1,481-function 8-benchmark suite it goes from 81.09% to 86.43% (+5.34 points, 1.56x fewer tokens). On OOD-454 at `high` effort it reaches 92.51% (420/454), pulling past base GLM-5.3-Flash by +4.19 points (169-function clustered 95% CI +1.77 to +6.79, `p_cluster = 0.0019`), raw Claude Opus 5.5 (82.82%), and GPT-6 Astra even after duplicate-typedef cleanup (91.41%), while trailing the smaller Inkling adapter on RealWorld-CVE (`89.58%` vs. `92.71%`).

Turning inference reasoning up to `max` (`xhigh`) on the same `s90` weights lifts Track B re-executability to **94.97%** (`623/656`, `16,026` tokens/function, `99.54%` fuzz build; `-O1` reaches `97.56%` and `-O2` rises to `92.68%`), while strict Track B fuzz match is `91.92%` (`603/656`, down 0.76 points from `high` due to `266/656` traces hitting the `24,576`-token cap; on the `390/656` natural-stop tasks `max` reaches `97.95%` Re-exe and ties `high` at `95.90%` Fuzz). On OOD-454 (`14,723` tokens/function), `max` reaches **93.61%** (`425/454`, +5.29 points over base `high`, clustered 95% CI +2.22 to +8.39, `p_cluster = 0.0016`), edging past 552B DeepSeek-V4.1-Flash (`93.39%`), 1.6T DeepSeek-V4-Pro (`93.17%`), and ~750B GLM-5.4 (`91.41%`). RealWorld-CVE climbs from 89.58% to **94.79%** (`91/96`), Crash-Parity reaches **98.33%** (`59/60`), and crash preservation reaches **129/136** (`47/48` CVE, `54/54` Crash-Parity, `28/34` ARM64, `0` compile failures), tying 1.6T DeepSeek-V4-Pro. On OOD-454, `max` went **+9 wins and 0 losses** over `high` on the `313/454` natural-stop functions (`97.44%` vs. `94.57%`) and `+7` wins / `11` losses on the `141/454` cap-truncated functions (`85.11%` vs. `87.94%`). Claude Opus 5.5 after typedef deduplication remains higher on OOD-454 overall (`94.93%`).

## Checkpoints and weights

The adapter is a rank-32 LoRA (`lora_alpha=32`, 1,244 bfloat16 tensors across 8 SafeTensors shards, 4.8 GB uncompressed, Apache-2.0) covering attention, dense MLP, and MoE expert layers (`w1`, `w2`, `w3`).

| Artifact | Location | Notes |
| --- | --- | --- |
| **Fireworks public model** | `accounts/rcx86/models/rosetta-glm53-s2-s90-best-s0030` | Public serverless LoRA on Fireworks AI, ready to call directly |
| **Raw SafeTensors tarball** | [rosetta-glm53-s2-s90-best-s0030.tar.zst](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-glm53-s2-s90-best-s0030.tar.zst) | 3.65 GiB, SHA-256 `c0bb8d4da0354fb99458901a2f388c6edb203ee749973b6dd1e821316dc25b5f` |
| **Resumable DCP state (Stage-2 s90)** | `rcx86/run-d7f2bc8e17184515b7b2f1470ec8a95e/st-best-s0030` | Fireworks `--init_state` path for evaluation or downstream RLVR |
| **Resumable DCP state (Stage-1 s60)** | `rcx86/run-2fbb2f419260496b9f4faf27945ef5fc/st-best-s0060` | Shorter-thinking companion (2,797 tok/fn on Track B, 91.77% Re-exe) |
| **Datasets** | [rexion-ai/rosetta-datasets](https://huggingface.co/datasets/rexion-ai/rosetta-datasets) | Same 5,908-task leak-audited training corpus and 10 frozen eval splits |

**MoE adapter format note:** Fireworks exports MoE expert LoRAs in its `shared_outer_v1` layout (`adapter_config.json`), where `w1.lora_A`, `w3.lora_A`, and `w2.lora_B` are shared across all 288 experts rather than duplicated 288 times. Attention and dense MLP weights use standard 2D PEFT shapes. See [docs/glm53_flash.md](docs/glm53_flash.md#checkpoint-layout) for exact tensor shapes and conversion notes before loading outside Fireworks.

## Results

Every row below is one blind greedy attempt per function with budget forcing (`bf_max_tokens=1600`), except `Rosetta-Repair`, which takes up to three blind turns and sits apart in italics. Full per-split numbers, paired confidence intervals, and training curves are in [docs/glm53_flash.md](docs/glm53_flash.md).

### Main benchmarks

| System | Track B (`656`)<br>Re-exe / Fuzz | Track B<br>Avg tok | Track A (`656`)<br>Re-exe / Fuzz | 8-Bench (`1,481`)<br>Fuzz | 8-Bench<br>Avg tok | OOD-454 (`454`)<br>Fuzz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Ghidra 12.2 | 49.85 / 66.01 | | 28.66 / 35.98 | 57.12 | | 88.99 |
| SK2Decompile-6.7B | | | 58.99 / 57.47 | 57.60 | | 50.44 |
| Base GLM-5.3-Flash (low) | 80.64 / 77.29 | 376 | 73.63 / 70.43 | 77.65 | 379 | 87.89 |
| Base GLM-5.3-Flash (high) | 90.40 / 88.11 | 1,867 | | | | 88.33 |
| Rosetta Inkling-2-Mini (high) | 86.59 / 83.54 | 8,783 | 78.20 / 74.09 | 81.09 | 7,861 | 91.41 |
| Rosetta-GLM-5.3-Flash (fast, low s30)* | 82.32 / 79.88 | **155** | 72.71 / 68.75 | 73.33 | **139** | 75.33 |
| Rosetta-GLM-5.3-Flash (Stage-1, high s60) | 91.77 / 90.09 | 2,797 | 85.52 / 82.62 | 85.08 | 2,635 | 90.75 |
| **Rosetta-GLM-5.3-Flash (Stage-2, high s90)** | 94.21 / **92.68** | 4,983 | **87.20 / 84.30** | **86.43** | 5,030 | 92.51 |
| **Rosetta-GLM-5.3-Flash (Stage-2, max s90)** | **94.97** / 91.92 | 16,026 | | | | **93.61** |
| *Rosetta-Repair (Inkling, 3 blind turns)* | | | *88.87 / 88.11* | *90.48* | *3,555* | *95.59* |

*\*The early low-effort run (`s30`) taught us three failure modes that we fixed before Stage-1: Fireworks' `DEFAULT_LORA_ALPHA=32` reload mismatch when training with `alpha=64`, over-penalizing thinking via `--concise_bonus`, and `--seq_norm_adv` crushing reasoning length on harder OOD functions.*

### Accuracy against tokens (Track B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/glm53_humaneval_tokens_dark.png">
  <img src="figures/glm53_humaneval_tokens.png" width="100%" alt="Line chart comparing HumanEval-Decompile Track B re-executability against average tokens generated per function for Rosetta-GLM-5.3-Flash (up to 94.97% at max and 94.21% at high), Base GLM-5.3-Flash, and Rosetta Inkling-2-Mini.">
</picture>

At `high` effort (`4,983` tokens/function), Stage-2 RLVR lifts GLM-5.3-Flash from 90.40% to 94.21% Re-exe (+3.81 points, 164-problem clustered 95% CI +1.37 to +6.40, `p_cluster = 0.005`) and from 88.11% to 92.68% strict fuzz match (+4.57 points, 95% CI +1.98 to +7.16, `p_cluster = 0.0013`). Raising inference effort to `max` (`16,026` tokens/function) reaches **94.97%** Re-exe (`623/656`, +4.57 points over base `high`, 95% CI +1.37 to +7.93, `p_cluster = 0.0104`, and **97.95%** across the `390/656` tasks that finish thinking inside `24,576` tokens), pushing `-O1` to **97.56%** and `-O2` to **92.68%**.

### Unseen functions and frontier APIs (OOD-454)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/glm53_ood454_dark.png">
  <img src="figures/glm53_ood454.png" width="100%" alt="Bar chart of fuzz match on OOD-454 showing Rosetta-GLM-5.3-Flash Stage-2 at 93.61% (max) and 92.51% (high) compared with DeepSeek-V4.1-Flash, DeepSeek-V4-Pro, Rosetta Inkling-2-Mini, GLM-5.4, Base GLM-5.3-Flash, GPT-6 Astra, and Claude Opus 5.5.">
</picture>

| System | RealWorld-CVE (`96`) | Zero-Contam (`118`) | Crash-Parity (`60`) | ARM64 (`180`) | Pooled OOD-454 (`454`) | Crash pres. (`136`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base GLM-5.3-Flash (high) | 78.12 | 93.22 | 91.67 | 89.44 | 88.33 (`401/454`) | 118 / 136 |
| Rosetta-GLM-5.3-Flash Stage-1 (high s60) | 87.50 | 95.76 | 91.67 | 88.89 | 90.75 (`412/454`) | 124 / 136 |
| Rosetta-GLM-5.3-Flash Stage-2 (high s90) | 89.58 | 93.22 | 96.67 | 92.22 | 92.51 (`420/454`) | 127 / 136 |
| **Rosetta-GLM-5.3-Flash Stage-2 (max s90)** | **94.79** | 93.22 | **98.33** | 91.67 | **93.61 (`425/454`)** | **129 / 136** |
| Rosetta Inkling-2-Mini (high) | 92.71 | 95.76 | 90.00 | 88.33 | 91.41 (`415/454`) | 127 / 136 |
| DeepSeek-V4.1-Flash (552B, high) | 93.75 | 96.61 | 95.00 | 90.56 | 93.39 (`424/454`) | 127 / 136 |
| DeepSeek-V4-Pro (1.6T, high) | 94.79 | 94.07 | 95.00 | 91.11 | 93.17 (`423/454`) | **129 / 136** |
| GLM-5.4 (~750B, high) | 90.62 | 94.07 | 93.33 | 89.44 | 91.41 (`415/454`) | 126 / 136 |
| GPT-6 Astra (raw / struct-dedup) | 83.33 / 96.88 | 92.37 | 85.00 | 90.00 | 88.55 / 91.41 | 117 / 126 of 136 |
| Claude Opus 5.5 (raw / struct-dedup) | 40.62 / **97.92** | **97.46** | 91.67 | **92.78** | 82.82 / **94.93** | 93 / 125 of 136 |

### Integrity checks

- **Memorization check (164 stripped `-O0` HumanEval functions):** Stage-2 `s90` matches the exact original parameter-name tuple on 34/164 functions (20.73%), essentially identical to untrained base GLM-5.3-Flash (33/164, 20.12%) and made up of generic names like `(a, b)`, `(a, b, c)`, and `(strings, count)`. For contrast, Claude Opus 5.5 reproduces 133/164 (81.10%).
- **Automated reward-hacking audit ([`audits/glm53_s2_s90_hacking_audit.json`](audits/glm53_s2_s90_hacking_audit.json)):** Across all 2,137 Stage-2 `s90` `high` outputs (Track B + full 8-Bench) and all 1,110 `max` outputs (OOD-454 + Track B), the audit found `0` passing forbidden constructs, `0` `#define` aliases, `0` suspicious tricks, and `0` unmatched `exit()` calls (`CLEAN_ZERO_CHEATING`).

## How it was trained

We kept the reward, verifier, and 5,908-task leak-audited corpus (`train_rl_v8.jsonl`, `dev_rl_v4.jsonl`) from `main`, and ran two sequential RLVR stages on Fireworks Serverless Training (`train/train_rl_fireworks.py`, `train/fireworks_utils.py`):

1. **Stage 1 (steps 0 to 60, best at step 60):** GSPO (`clip=[0.9997, 1.0004]`) with MoE Router Replay (R3) aligned on every single step (`r3_aligned_frac = 1.00` across all 100 cumulative steps), DAPO dynamic resampling, 2-pass budget forcing, `lora_rank=32`, `lora_alpha=32`, `kl_coef=0.0`, `lr=1.5e-5` cosine, `B=12 x G=8`, `v5_reward + v5_hard_oracle`.
2. **Stage 2 polish (steps 60 to 100, best at step 30 / cumulative step 90):** Warm-started from Stage-1 `st-best-s0060` with a fresh optimizer, lower learning rate (`5e-6` cosine), harder blind prompt mixing (`nosig_prob=0.85`, `param_regs_prob=0.90`, `asm_prob=0.45`), adversarial diff-fuzz mining every 5 steps, and a soft length threshold above 3,000 thinking tokens.

The training stack and the Fireworks Serverless RLVR invariants we had to learn the hard way (the `lora_alpha=32` reload rule, in-session checkpoint sampling, single persistent `asyncio` loop for `FixedConcurrencyController`, and `<=17`-char checkpoint naming) are all documented in [docs/glm53_flash.md](docs/glm53_flash.md).

## Quick start

### 1. Install and run offline tests

No API key needed for the verifier and Fireworks unit tests.

```bash
pip install -e ".[dev,fireworks]"

# Training data and the 10 evaluation splits (20.7 MB compressed / 59.1 MB uncompressed)
mkdir -p datasets_built
curl -fL https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-v8/rosetta-v8-datasets.tar.gz | tar -xz -C datasets_built

PYTHONPATH=. pytest -q tests/test_eval_glm53_max_parallel.py tests/test_fireworks_rl.py tests/test_verifier.py tests/test_wave1_upgrades.py
```

### 2. Evaluate on Fireworks Serverless

```bash
export FIREWORKS_API_KEY="<YOUR_FIREWORKS_API_KEY>"
export FIREWORKS_TRAINING_TIER=free
export CKPT="rcx86/run-d7f2bc8e17184515b7b2f1470ec8a95e/st-best-s0030"

# Parallel single-session OOD-454 + Track B at max effort -> 93.61% OOD-454, 94.97% Track B Re-exe
PYTHONPATH=. python -u scripts/eval_glm53_max_parallel.py \
  --tag glm53_s2_s90_max --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$CKPT" \
  --reasoning_effort max --max_tokens 24576 --bf_max_tokens 1600 \
  --max_inflight 20 --workers 16 --http_timeout 1200 \
  --splits realworld_cve,zerocontam,crash_parity,arm64_cross_isa,humaneval_track_b

# HumanEval Track B at high effort (656 tasks) -> 94.21% Re-exe / 92.68% Fuzz (4,983 avg tok)
PYTHONPATH=. python -u eval/eval_fireworks.py \
  --tag glm53_s2_s90_track_b --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$CKPT" \
  --reasoning_effort high --max_tokens 16384 --bf_max_tokens 1600 \
  --max_inflight 24 --workers 4 --http_timeout 600 \
  --no_signature --include_param_regs --include_asm \
  --splits humaneval_track_b
```

### 3. Reproduce training

Full Stage-1 and Stage-2 commands (using the auto-resuming supervisor `scripts/run_fw_rl_resilient.py`) are in [docs/glm53_flash.md](docs/glm53_flash.md#reproducing-training-and-evaluation).

## What this branch adds

```text
rosetta/ (branch: glm-5.3-flash)
├── train/
│   ├── fireworks_utils.py              Fireworks Serverless SDK wrapper, GLM-5.3 chat template, R3 alignment, GSPO datums, session guards
│   └── train_rl_fireworks.py           GSPO + R3 + 2-pass budget-forcing RLVR trainer (zero Tinker dependency)
├── eval/
│   ├── eval_fireworks.py               Fireworks Serverless benchmark evaluator with incremental JSONL caching & blind CEGAR
│   ├── eval_suite.py                   optional Tinker import so Fireworks-only installs work cleanly
│   └── security_audit_study.py         optional Tinker import so verifier tests pass without Tinker
├── scripts/
│   ├── eval_glm53_max_parallel.py      resumable single-session parallel 9-benchmark evaluator (--reasoning_effort max)
│   ├── run_fw_rl_resilient.py          auto-resuming supervisor for Fireworks session timeouts / network drops
│   └── make_readme_figures.py          updated to also render the GLM-5.3-Flash README charts
├── verifier/
│   └── harness.py                      PR_SET_DUMPABLE=0 on Linux forkserver child to suppress core-dump pipes on expected crashes
├── audits/
│   └── glm53_s2_s90_hacking_audit.json 2,137-function reward-hacking audit (CLEAN_ZERO_CHEATING)
├── docs/
│   ├── glm53_flash.md                  full GLM-5.3-Flash results, training recipe, Fireworks invariants, and adapter layout
│   └── hf_model_card_glm53.md          ready-to-upload Hugging Face model card for the 8-shard SafeTensors release
└── tests/
    ├── test_eval_glm53_max_parallel.py unit tests for single-lease BF semaphore, tier barriers, and session polling
    └── test_fireworks_rl.py            unit tests for Fireworks utilities, R3 routing, GSPO datums, and billing guards
```

For the original `Inkling-2-Mini` release (`Rosetta`, `Rosetta-Fast`, `Rosetta-Repair`), see [docs/README.md](docs/README.md) and the `main` branch.

## Citation and license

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

Additional BibTeX entries for the weights and datasets are in [CITATION.bib](CITATION.bib). Code, verifier, LoRA adapters, synthetic benchmarks, and documentation are released under Apache-2.0 ([LICENSE](LICENSE)). Upstream `LLM4Binary/decompile-eval` splits are CC0-1.0 and `jordiae/exebench` wrappers are MIT.

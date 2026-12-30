---
base_model: zai-org/GLM-5.3-Flash
library_name: peft
license: apache-2.0
tags:
  - lora
  - peft
  - rlvr
  - gspo
  - decompilation
  - reverse-engineering
  - binary-analysis
  - rosetta
  - glm-5.3-flash
pipeline_tag: text-generation
---

# Rosetta-GLM-5.3-Flash (Stage-2 `s90`, LoRA `r=32, alpha=32`)

Rosetta-GLM-5.3-Flash is a rank-32 LoRA adapter on `zai-org/GLM-5.3-Flash` (320B total, 18B active MoE) for blind binary decompilation. Given stripped x86-64 or ARM64 output from free Ghidra 12.2 (plus optional disassembly), it rewrites the function into clean C that matches the original binary under ASan/UBSan differential fuzzing, including on crashing inputs.

It was trained purely on the 5,908-task leak-audited Rosetta decompilation corpus (no firmware data) for 90 cumulative GSPO + R3 RLVR steps (60 Stage-1 steps + 30 Stage-2 polish steps) on Fireworks Serverless Training.

- **Hugging Face weights:** [rexion-ai/rosetta-glm53-flash](https://huggingface.co/rexion-ai/rosetta-glm53-flash)
- **Code, verifier, and training scripts:** `https://github.com/HACKE-RC/rosetta`
- **Public Fireworks model:** `accounts/rcx86/models/rosetta-glm53-s2-s90-best-s0030`
- **Datasets:** [rexion-ai/rosetta-datasets](https://huggingface.co/datasets/rexion-ai/rosetta-datasets)
- **Project page:** [rosetta.rcx86.me](https://rosetta.rcx86.me/)

## Benchmark results (blind single-pass `pass@1`)

Every score below is one greedy attempt (`temperature=0.0`, `k=1`) with ground-truth signatures withheld (`--no_signature --include_param_regs`), budget forcing (`bf_max_tokens=1600`), and free Ghidra 12.2. Track B adds stripped disassembly (`--include_asm`).

| System | Track B (`656`)<br>Re-exe / Fuzz (%) | Track A (`656`)<br>Re-exe / Fuzz (%) | 8-Bench (`1,481`)<br>Fuzz (%) | OOD-454 (`454`)<br>Fuzz (%) | OOD-454<br>Build (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base GLM-5.3-Flash (`low`, 0 RL) | 80.64 / 77.29 | 73.63 / 70.43 | 77.65 (`1,150/1,481`) | 87.89 (`399/454`) | 96.92 |
| Base GLM-5.3-Flash (`high`, 0 RL) | 90.40 / 88.11 | | | 88.33 (`401/454`) | 95.81 |
| Stage-1 RLVR (`s60`, `high`) | 91.77 / 90.09 | 85.52 / 82.62 | 85.08 (`1,260/1,481`) | 90.75 (`412/454`) | 97.36 |
| **Rosetta-GLM-5.3-Flash Stage-2 (`s90`, `high`)** | 94.21 / **92.68** | **87.20 / 84.30** | **86.43 (`1,280/1,481`)** | 92.51 (`420/454`) | 97.36 |
| **Rosetta-GLM-5.3-Flash Stage-2 (`s90`, `max`)**\* | **94.97** / 91.92 | | | **93.61 (`425/454`)** | **97.80** |
| Rosetta `Inkling-2-Mini` (`high`) | 86.59 / 83.54 | 78.20 / 74.09 | 81.09 (`1,201/1,481`) | 91.41 (`415/454`) | 97.60 |
| DeepSeek-V4.1-Flash (`552B`, `high`) | | | | 93.39 (`424/454`) | |
| DeepSeek-V4-Pro (`1.6T`, `high`) | | | | 93.17 (`423/454`) | |
| GLM-5.4 (`~750B`, `high`) | | | | 91.41 (`415/454`) | |
| GPT-6 Astra (`medium`, raw / struct-dedup) | 96.65 / n/a | | | 88.55 / 91.41 | 95.4 / 98.2 |
| Claude Opus 5.5 (`medium`, raw / struct-dedup) | 99.85 / n/a | | | 82.82 / **94.93** | 87.4 / 100.0 |

*\*`max` (`xhigh`, `max_tokens=24576`) is reported on completed HumanEval Track B (`656` rows, `16,026.3` avg tok, `99.54%` fuzz build, `-O0/-O1/-O2/-O3` Re-exe `96.95 / 97.56 / 92.68 / 92.68`) and OOD-454 (`454` rows, `14,722.7` avg tok) with `0` API errors.*

### OOD-454 breakdown (`N = 454`)

| Split | `N` | Base GLM-5.3 (`high`) | Stage-1 (`s60`, `high`) | Stage-2 (`s90`, `high`) | **Stage-2 (`s90`, `max`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| RealWorld-CVE | 96 | 78.12% (`75/96`) | 87.50% (`84/96`) | 89.58% (`86/96`) | **94.79% (`91/96`)** |
| Zero-Contam | 118 | 93.22% (`110/118`) | **95.76% (`113/118`)** | 93.22% (`110/118`) | 93.22% (`110/118`) |
| Crash-Parity | 60 | 91.67% (`55/60`) | 91.67% (`55/60`) | 96.67% (`58/60`) | **98.33% (`59/60`)** |
| ARM64 | 180 | 89.44% (`161/180`) | 88.89% (`160/180`) | **92.22% (`166/180`)** | 91.67% (`165/180`) |
| **Pooled OOD-454** | **454** | **88.33% (`401/454`)** | **90.75% (`412/454`)** | **92.51% (`420/454`)** | **93.61% (`425/454`)** |
| **Crashes kept** | **136** | 118 / 136 | 124 / 136 | 127 / 136 | **129 / 136** (`0` uncompiled) |

Over Base GLM-5.3-Flash (`high`), Stage-2 adds +3.81 points on Track B Re-exe at `high` effort (164-problem clustered 95% CI `[+1.37, +6.40]`, `p_cluster = 0.005`) and **+4.57 points at `max` effort** (`[+1.37, +7.93]`, `p_cluster = 0.0104`, `+51 / -21`; +3.20 points over Stage-1 `s60`, `p_cluster = 0.0366`), plus +4.19 points on OOD-454 at `high` effort (`[+1.77, +6.79]`, `p_cluster = 0.0019`) and **+5.29 points at `max` effort** (`[+2.22, +8.39]`, `p_cluster = 0.0016`, `+34 / -10`, McNemar `p = 0.00039`; +2.86 points over Stage-1 `s60`, `p_cluster = 0.0453`). On natural-stop outputs that finish `<think>` within `24,576` tokens, `max` reaches `97.95%` Re-exe (`382/390`) on Track B (`95.90%` Fuzz) and goes `+9` wins / `0` losses over `high` on OOD-454 (`97.44%` vs. `94.57%`), while cap-truncated (`bf=1`) traces account for the `-0.76 pt` Track B strict-fuzz dip and all `11 / 11` OOD-454 losses.

Across all 136 OOD builds whose binary crashes under ASan, Stage-2 `max` preserves **`129/136` crashes** (`47/48` RealWorld-CVE, `54/54` Crash-Parity, `28/34` ARM64, `0` failed to compile) and Stage-2 `high` preserves `127/136` (`45/48` CVE, `54/54` Crash-Parity, `28/34` ARM64). Automated AST audits found `0` passing forbidden constructs, `0` `#define` aliases, and `0` unmatched `exit()` calls (`5` total AST inventions across 454 outputs at `max`, `0` on RealWorld-CVE and ARM64).

## Training summary

- **Base model:** `zai-org/GLM-5.3-Flash` (`accounts/fireworks/models/glm-5p3-flash`)
- **Adapter:** LoRA `r=32`, `lora_alpha=32`, `lora_dropout=0.0`, `bfloat16` (`1,244` tensors across 8 SafeTensors shards, ~4.8 GB uncompressed)
- **Objective:** Two-stage GSPO (`clip=[0.9997, 1.0004]`) + MoE Router Replay (`r3_aligned_frac = 1.00` on every step) + DAPO dynamic resampling + 2-pass budget forcing (`kl_coef=0.0`, `B=12 x G=8`)
  - **Stage 1 (`s0 -> s60`):** `lr=1.5e-5` cosine, `reasoning_effort=high`, `max_tokens=6144`, `v5_reward + v5_hard_oracle`
  - **Stage 2 polish (`s60 -> s90`, best @ `s30`):** fresh optimizer, `lr=5.0e-6` cosine, `think_len_threshold=3000`, `adv_fuzz_every=5`, `nosig_prob=0.85`, `param_regs_prob=0.90`

## Loading and adapter format

### Fireworks AI (ready to call)

The adapter is published publicly on Fireworks with serverless LoRA enabled:

```text
accounts/rcx86/models/rosetta-glm53-s2-s90-best-s0030
```

### Local merging / custom runtimes (`shared_outer_v1`)

This checkpoint is exported directly from Fireworks' MoE LoRA trainer (`"fw_lora_layout": "shared_outer_v1"` in `adapter_config.json`):

- **Attention and dense MLP layers** use standard PEFT 2D shapes (`[32, in]` / `[out, 32]`).
- **MoE expert layers (`w1`, `w2`, `w3`, 288 experts)** share the outer factor across all 288 experts:
  - `w1.lora_A.weight`: `[4096, 32]` (shared), `w1.lora_B.weight`: `[288, 32, 2048]`
  - `w3.lora_A.weight`: `[4096, 32]` (shared), `w3.lora_B.weight`: `[288, 32, 2048]`
  - `w2.lora_A.weight`: `[288, 2048, 32]`, `w2.lora_B.weight`: `[32, 4096]` (shared)

Expert factors use the `x @ A @ B` layout (`alpha / r = 1.0`). When merging into `zai-org/GLM-5.3-Flash` or converting to per-expert PEFT/vLLM/SGLang format, broadcast the shared outer factor across the 288 experts and transpose to match your runtime's `gate_proj` (`w1`), `up_proj` (`w3`), and `down_proj` (`w2`) convention.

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

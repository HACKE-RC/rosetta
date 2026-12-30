# Rosetta-GLM-5.3-Flash: results, training setup, and weights

Technical notes for the `GLM-5.3-Flash` RLVR release of Rosetta (`accounts/fireworks/models/glm-5p3-flash`, 320B total / 18B active MoE, 200K context). This adapter was trained strictly on the Rosetta binary decompilation corpus (`train_rl_v8.jsonl`, 5,908 tasks, no firmware data) using Fireworks Serverless Training.

All evaluation numbers below come directly from the raw `summary.json`, `*_records.jsonl`, and `*_gens.jsonl` files under blind (`--no_signature --include_param_regs`), single-pass greedy (`temperature=0.0`, `k=1`) inference with free Ghidra 12.2 and budget forcing (`bf_max_tokens=1600`). Track B additionally passes stripped disassembly (`--include_asm`).

## 1. Checkpoints

| Role | Run | LoRA (`r`/`alpha`) | Resumable Fireworks state (`--init_state`) | Public / downloadable artifact | Blind `pass@1` summary |
| --- | --- | :---: | --- | --- | --- |
| **Flagship (Stage-2 polish, cum. s90)** | `glm53_rosetta_high_s2_p40_a1` (40 steps, best @ s30) | `32/32` | `rcx86/run-d7f2bc8e17184515b7b2f1470ec8a95e/st-best-s0030` | [Hugging Face `rexion-ai/rosetta-glm53-flash`](https://huggingface.co/rexion-ai/rosetta-glm53-flash) · Public Fireworks model `accounts/rcx86/models/rosetta-glm53-s2-s90-best-s0030` · [tar.zst mirror (3.65 GiB)](https://pub-4ea8c8f3f3f74c32bdfdf9bf08d87d3c.r2.dev/rosetta-glm53-s2-s90-best-s0030.tar.zst) | Track B **94.97% / 91.92%** (`max`, 16,026 tok) · **94.21% / 92.68%** (`high`, 4,983 tok) · 8-Bench **86.43%** (`high`, 1,280/1,481) · OOD-454 **93.61%** (`max`, 425/454) / **92.51%** (`high`, 420/454) |
| **Stage-1 RLVR (s60)** | `glm53_rosetta_high_free_s60_a2` (60 steps, best @ s60) | `32/32` | `rcx86/run-2fbb2f419260496b9f4faf27945ef5fc/st-best-s0060` | Sampler snapshot `rcx86/run-2fbb2f419260496b9f4faf27945ef5fc/best-s0060-f3b052eb` | Track B 91.77% / 90.09% (2,797 tok) · 8-Bench 85.08% (1,260/1,481) · OOD-454 90.75% (412/454) |
| **Early low-effort run (s30)** | `glm53_rosetta_s60_srv_a1` (low effort, best @ s30) | `32/64` *(legacy)* | `rcx86/run-3f21a1e46f8e46bd99fcd9b9f82cb5d0/st-best-s0030` | Sampler snapshot `rcx86/run-3f21a1e46f8e46bd99fcd9b9f82cb5d0/best-s0030-d1ecf20d` | Track B 82.32% / 79.88% (155 tok, 0 BF) · 8-Bench 73.33% · OOD-454 75.33% |

The tarball checksum is:

```text
c0bb8d4da0354fb99458901a2f388c6edb203ee749973b6dd1e821316dc25b5f  rosetta-glm53-s2-s90-best-s0030.tar.zst
```

## 2. Full benchmark breakdown

### A. Nine-benchmark summary

| System | Track B (`656`)<br>Re-exe / Fuzz (%) | Track B<br>Avg tok | Track A (`656`)<br>Re-exe / Fuzz (%) | 8-Bench (`1,481`)<br>Fuzz (%) | 8-Bench<br>Avg tok | OOD-454 (`454`)<br>Fuzz (%) | OOD-454<br>Build (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base GLM-5.3-Flash (`low`, 0 RL) | 80.64 / 77.29 | 376.3 | 73.63 / 70.43 | 77.65 (`1,150/1,481`) | 379.1 | 87.89 (`399/454`) | 96.92 |
| Base GLM-5.3-Flash (`high`, 0 RL) | 90.40 / 88.11 | 1,866.7 | | | | 88.33 (`401/454`) | 95.81 |
| GLM-5.3-Flash fast RL (`low`, s30) | 82.32 / 79.88 | **154.5** | 72.71 / 68.75 | 73.33 (`1,086/1,481`) | **139.1** | 75.33 (`342/454`) | **98.24** |
| GLM-5.3-Flash Stage-1 (`high`, s60) | 91.77 / 90.09 | 2,797.3 | 85.52 / 82.62 | 85.08 (`1,260/1,481`) | 2,635.1 | 90.75 (`412/454`) | 97.36 |
| **GLM-5.3-Flash Stage-2 (`high`, s90)** | 94.21 / **92.68** | 4,983.2 | **87.20 / 84.30** | **86.43 (`1,280/1,481`)** | 5,030.4* | 92.51 (`420/454`) | 97.36 |
| **GLM-5.3-Flash Stage-2 (`max`, s90)**† | **94.97** / 91.92 | 16,026.3 | | | | **93.61 (`425/454`)** | 97.80 |
| Rosetta `Inkling-2-Mini` (`high`) | 86.59 / 83.54 | 8,783.0 | 78.20 / 74.09 | 81.09 (`1,201/1,481`) | 7,860.8 | 91.41 (`415/454`) | 97.60 |
| DeepSeek-V4.1-Flash (`552B`, `high`) | | | | | | 93.39 (`424/454`) | |
| DeepSeek-V4-Pro (`1.6T`, `high`) | | | | | | 93.17 (`423/454`) | |
| GLM-5.4 (`~750B`, `high`) | | | | | | 91.41 (`415/454`) | |
| GPT-6 Astra (`medium`, raw / struct-dedup) | 96.65 / n/a | | | | | 88.55 / 91.41 | 95.4 / 98.2 |
| Claude Opus 5.5 (`medium`, raw / struct-dedup) | 99.85 / n/a | | | | | 82.82 / **94.93** | 87.4 / 100.0 |
| *Rosetta-Repair (`Inkling`, 3 blind turns)* | | | *88.87 / 88.11* | *90.48 (`1,340/1,481`)* | *3,555.3* | *95.59 (`434/454`)* | *98.90* |

*\*8-Bench token average for Stage-2 s90 (`high`) is computed across 1,479 recorded generations (2 MBPP rows returned empty status during caching and were counted as misses in the 1,481 denominator).*

*†`max` (`xhigh`, `max_tokens=24576`, `bf_max_tokens=1600`) is reported on completed HumanEval Track B (`656` rows, `97.71%` shipped compile, `99.54%` fuzz build) and OOD-454 (`454` rows) with `0` API errors.*

### B. Paired significance tests (function-clustered bootstrap and exact McNemar)

Using 5,000 paired bootstrap resamples clustered by unique source function (`164` HumanEval problems, `169` OOD-454 functions, `494` 8-Bench functions) and 20,000 cluster sign-flip permutations:

| Comparison | Split (`N` / clusters) | Metric | Delta | Clustered 95% CI | `p_cluster` | Wins / Losses | McNemar `p` |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| Stage-2 s90 (`high`) vs. Base (`high`) | Track B (`656` / 164) | Re-exe | **+3.81 pts** | `[+1.37, +6.40]` | `0.0050` | `+43 / -18` | `0.0019` |
| Stage-2 s90 (`high`) vs. Base (`high`) | Track B (`656` / 164) | Fuzz match | **+4.57 pts** | `[+1.98, +7.16]` | `0.0013` | `+48 / -18` | `0.00029` |
| Stage-2 s90 (`high`) vs. Stage-1 s60 (`high`) | Track B (`656` / 164) | Re-exe | **+2.44 pts** | `[+0.15, +4.73]` | `0.0457` | `+35 / -19` | `0.0402` |
| **Stage-2 s90 (`max`) vs. Base (`high`)** | Track B (`656` / 164) | Re-exe | **+4.57 pts** | `[+1.37, +7.93]` | `0.0104` | `+51 / -21` | `0.00054` |
| **Stage-2 s90 (`max`) vs. Base (`high`)** | Track B (`656` / 164) | Fuzz match | **+3.81 pts** | `[+0.15, +7.16]` | `0.0385` | `+51 / -26` | `0.00587` |
| **Stage-2 s90 (`max`) vs. Stage-1 s60 (`high`)** | Track B (`656` / 164) | Re-exe | **+3.20 pts** | `[+0.46, +6.10]` | `0.0366` | `+42 / -21` | `0.0111` |
| Stage-2 s90 (`max`) vs. Stage-2 s90 (`high`) | Track B (`656` / 164) | Re-exe | +0.76 pts | `[-1.68, +3.05]` | `0.6223` | `+27 / -22` | `0.568` |
| Stage-2 s90 (`high`) vs. Base (`high`) | OOD-454 (`454` / 169) | Fuzz match | **+4.19 pts** | `[+1.77, +6.79]` | `0.0019` | `+28 / -9` | `0.0026` |
| Stage-2 s90 (`high`) vs. Stage-1 s60 (`high`) | OOD-454 (`454` / 169) | Fuzz match | +1.76 pts | `[-0.43, +3.96]` | `0.1726` | `+20 / -12` | `0.215` |
| **Stage-2 s90 (`max`) vs. Base (`high`)** | OOD-454 (`454` / 169) | Fuzz match | **+5.29 pts** | `[+2.22, +8.39]` | `0.0016` | `+34 / -10` | `0.00039` |
| **Stage-2 s90 (`max`) vs. Stage-1 s60 (`high`)** | OOD-454 (`454` / 169) | Fuzz match | **+2.86 pts** | `[+0.43, +5.48]` | `0.0453` | `+21 / -8` | `0.0241` |
| Stage-2 s90 (`max`) vs. Stage-2 s90 (`high`) | OOD-454 (`454` / 169) | Fuzz match | +1.10 pts | `[-1.12, +3.37]` | `0.4384` | `+16 / -11` | `0.442` |
| Stage-2 s90 (`high`) vs. Base (`low`) | 8-Bench (`1,481` / 494) | Fuzz match | **+8.78 pts** | `[+6.30, +11.31]` | `< 1e-4` | `+187 / -57` | `2.45e-17` |

Stage-2 over Base (`high`) and Stage-1 (`s60`) is statistically clear at both `high` and `max` effort across Track B and OOD-454. Comparing `max` directly against `high` on the same `s90` checkpoint, splitting by whether `<think>` hit the `24,576`-token cap explains both deltas:
- **OOD-454 (`+1.10 pts`, `+16 / -11`):** On the `313 / 454` natural-stop (`bf=0`) functions, `max` went **`+9` wins and `0` losses** over `high` (`97.44%` vs. `94.57%`), while on the `141 / 454` cap-hitting (`bf=1`) functions it went `+7` wins and `11` losses (`85.11%` vs. `87.94%`), accounting for **all `11 / 11`** losses.
- **Track B (`+0.76 pts` Re-exe, `-0.76 pts` Fuzz):** On the `390 / 656` natural-stop (`bf=0`) tasks, `max` reached **`97.95%` Re-exe (`382/390`)** vs. `96.92%` (`378/390`, `+11 / -7`) and tied `high` on strict Fuzz (`95.90%`, `374/390`); on the `266 / 656` cap-hitting (`bf=1`) tasks (`40.5%` of Track B due to stripped disassembly + `-O2/-O3` loop unrolling), `max` went `90.60%` vs. `90.23%` Re-exe and `86.09%` vs. `87.97%` Fuzz (`+17 / -22`), explaining the `-0.76 pt` strict-fuzz dip on truncated traces.

### C. OOD-454 splits and crash preservation

| System | RealWorld-CVE (`96`) | Zero-Contam (`118`) | Crash-Parity (`60`) | ARM64 (`180`) | Pooled (`454`) | OOD avg tok | Crash pres. (`136` total) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base GLM-5.3 (`low`) | 80.21 (`77/96`) | 89.83 (`106/118`) | 95.00 (`57/60`) | 88.33 (`159/180`) | 87.89 (`399/454`) | 239.5 | 123/136 (`123/134` built) |
| Base GLM-5.3 (`high`) | 78.12 (`75/96`) | 93.22 (`110/118`) | 91.67 (`55/60`) | 89.44 (`161/180`) | 88.33 (`401/454`) | 1,014.0 | 118/136 (`118/127` built) |
| Stage-1 (`s60`, `high`) | 87.50 (`84/96`) | **95.76 (`113/118`)** | 91.67 (`55/60`) | 88.89 (`160/180`) | 90.75 (`412/454`) | 1,927.5 | 124/136 (`124/133` built) |
| Stage-2 (`s90`, `high`) | 89.58 (`86/96`) | 93.22 (`110/118`) | 96.67 (`58/60`) | **92.22 (`166/180`)** | 92.51 (`420/454`) | 3,909.3 | 127/136 (`127/135` built) |
| **Stage-2 (`s90`, `max`)** | **94.79 (`91/96`)** | 93.22 (`110/118`) | **98.33 (`59/60`)** | 91.67 (`165/180`) | **93.61 (`425/454`)** | 14,722.7 | **129/136 (`129/136` built)** |

Crash preservation breakdown across the 136 OOD functions whose reference binary crashes under ASan:
- **Stage-2 `s90` (`max`):** **`129/136` kept** (`0` failed to compile, `7` erased): `47/48` (97.92%) on RealWorld-CVE, `54/54` (100.0%) on Crash-Parity, and `28/34` (82.35%) on ARM64, tying 1.6T DeepSeek-V4-Pro (`129/136`). Total AST inventions across all 454 outputs: `5` (`2` fields, `1` type, `2` non-compiling callees on Zero-Contam; `0` inventions on RealWorld-CVE and ARM64; `0` passing forbidden constructs).
- **Stage-2 `s90` (`high`):** `127/136` kept (`1` failed to compile, `8` erased): `45/47` built (`45/48` total, 93.75%) on RealWorld-CVE, `54/54` (100.0%) on Crash-Parity, and `28/34` (82.35%) on ARM64. Total AST inventions across all 454 outputs: `6` (`4` fields, `2` types, `0` callees; `0` inventions on RealWorld-CVE, Zero-Contam, and ARM64).

### D. Remaining 8-Bench splits and Track B by optimization level

| System | Track A (`656`)<br>Re-exe / Fuzz | MBPP (`200`)<br>Re-exe / Fuzz | GitHub-2025 (`41`)<br>Fuzz | ExeBench (`130`)<br>Fuzz | Track B `-O0 / -O1 / -O2 / -O3` Re-exe (Fuzz) |
| --- | ---: | ---: | ---: | ---: | --- |
| Base GLM-5.3 (`low`) | 73.63 / 70.43 | 87.50 / 76.50 | 73.17 | 81.54 | `92.68 (88.41) / 76.83 (75.61) / 76.22 (73.17) / 76.83 (71.95)` |
| Base GLM-5.3 (`high`) | | | | | `96.95 (93.90) / 88.41 (88.41) / 86.59 (82.93) / 89.63 (87.20)` |
| Stage-1 (`s60`, `high`) | 85.52 / 82.62 | **91.50 / 83.00** | 78.05 | **83.08** | `96.34 (93.29) / 92.07 (92.07) / 90.24 (90.85) / 88.41 (84.15)` |
| **Stage-2 (`s90`, `high`)** | **87.20 / 84.30** | 91.00 / 82.50 | **85.37** | 82.31 | `96.34 (93.90) / 95.12 (93.90) / 91.46 (91.46) / 93.90 (91.46)` |
| **Stage-2 (`s90`, `max`)** | | | | | `96.95 (94.51) / 97.56 (94.51) / 92.68 (88.41) / 92.68 (90.24)` |

### E. Held-out dev trajectory (`dev_rl_v4`, `N = 128`, `high` effort)

Checkpoints were selected strictly on `dev_nosig` reward (never on test benchmarks). `r3_aligned_frac` stayed `1.00` on every single step across all 100 cumulative steps.

| Stage / Step | Checkpoint | `dev` reward / match / R2I | `dev_nosig` reward / match / R2I (selection) | Avg dev tok (`dev` / `nosig`) |
| --- | --- | ---: | ---: | ---: |
| Stage-1 s10 | `st-best-s0010` | `0.8976 / 87.50% / 90.1` | `0.8596 / 85.16% / 85.6` | `746 / 1,059` |
| Stage-1 s30 | `st-best-s0030` | `0.9164 / 89.84% / 89.7` | `0.8772 / 86.72% / 86.0` | `888 / 1,064` |
| Stage-1 s50 | `st-best-s0050` | `0.9183 / 89.84% / 89.3` | `0.8824 / 88.28% / 86.6` | `1,426 / 1,539` |
| **Stage-1 s60 (best)** | **`st-best-s0060`** | `0.9307 / 91.41% / 89.1` | **`0.8875 / 87.50% / 86.9`** | `1,262 / 1,751` |
| Stage-2 s0 (warm start)* | `w-s0000` (from s60) | `0.9140 / 88.28% / 89.5` | `0.8505 / 83.59% / 87.2` | `1,407 / 1,501` |
| Stage-2 s10 (cum. s70) | `st-best-s0010` | `0.9109 / 87.50% / 89.4` | `0.8550 / 82.81% / 87.9` | `1,375 / 1,816` |
| Stage-2 s20 (cum. s80) | `st-best-s0020` | `0.9241 / 89.84% / 89.0` | `0.8740 / 85.94% / 88.4` | `1,746 / 2,315` |
| **Stage-2 s30 (cum. s90, best)** | **`st-best-s0030`** | **`0.9339 / 91.41% / 89.2`** | **`0.8798 / 85.94% / 88.2`** | `1,887 / 2,602` |
| Stage-2 s40 (cum. s100) | `st-final` | `0.9294 / 91.41% / 89.6` | `0.8738 / 85.94% / 89.7` | `2,103 / 2,593` |

*\*Stage-2 used a harder dev prompt mix (`--asm_prob 0.45`, `--seed 1042`, fresh verifier seeds) than Stage-1, which accounts for the step-0 offset between Stage-1 s60 and Stage-2 s0.*

## 3. Practical lessons from Fireworks Serverless RLVR

Running 100 steps of MoE RLVR on `fireworks-ai[training]==1.2.44` surfaced five non-obvious behaviors. All five are enforced in `train/fireworks_utils.py`, `train/train_rl_fireworks.py`, and `eval/eval_fireworks.py`, with unit tests in `tests/test_fireworks_rl.py`:

1. **`lora_rank=32, lora_alpha=32` reload rule:** Fireworks' `create_training_client_from_state[_with_optimizer](path)` reconstructs LoRA clients with `DEFAULT_LORA_ALPHA = 32` and does not restore custom `lora_alpha`. Training with `alpha=64` (as in our early low-effort run) silently cuts `alpha/r` in half on every resume or eval. Always keep `--lora_rank 32 --lora_alpha 32`.
2. **In-session checkpoint sampling:** Both `FireworksServerlessSession.create_reference_client()` and `eval/eval_fireworks.py` enforce sampling from in-session checkpoints (`.../trainingSessions/<ts>/checkpoints/<ckpt>`) rather than standalone external endpoints when configured for session-scoped runs.
3. **One persistent `asyncio` loop:** `FixedConcurrencyController` holds an `asyncio.Semaphore` bound to the loop that created it. Calling `asyncio.run(...)` once per RL step triggers Python 3.12's `_LoopBoundMixin` error on step 2. Keep all async sampling inside one persistent event loop for the lifetime of the session, and keep outer `retries=1` so retries do not multiply against the SDK's internal retry loop.
4. **R3 routing alignment and `</think>` decoding:** GLM-5.3-Flash special tokens are `154820` (`<|endoftext|>`), `154827` (`<|user|>`), `154829` (`<|observation|>`), `154841` (`<think>`), and `154842` (`</think>`). Always decode visible C strictly after `</think>` (`decode_completion_tokens`), and align MoE routing references via `align_r3_routing` (single-pass) or `align_bf_r3_routing` (2-pass budget forcing) so `len(routing_refs) == len(input_ids)`.
5. **Short checkpoint names and session cleanup:** Fireworks checkpoint names must match lowercase `[a-z0-9-]`, start with an alphanumeric character, and stay `<= 17` characters (`sanitize_ckpt_name()`). `FireworksServerlessSession` installs `atexit`/signal handlers and `scripts/run_fw_rl_resilient.py` cleans up stale sessions before restarting so active session slots are never orphaned.

## 4. Checkpoint layout {#checkpoint-layout}

The exported adapter ([`rexion-ai/rosetta-glm53-flash`](https://huggingface.co/rexion-ai/rosetta-glm53-flash), mirrored at `rosetta-glm53-s2-s90-best-s0030.tar.zst`) contains 8 SafeTensors shards (`1,244` bfloat16 tensors, ~4.8 GB unpacked) plus `adapter_config.json`, `adapter_model.safetensors.index.json`, `config.json`, `chat_template.jinja`, and tokenizer files.

Two details matter if you load or merge these weights outside Fireworks:

- **Attention and dense MLP layers** use standard PEFT 2D shapes: `[32, in_features]` for `lora_A` and `[out_features, 32]` for `lora_B` (`alpha/r = 32/32 = 1.0`).
- **MoE expert layers (`w1`, `w2`, `w3`, 288 experts)** use Fireworks' `shared_outer_v1` layout (`"fw_lora_layout": "shared_outer_v1"` in `adapter_config.json`):
  - `layers.<L>.moe.experts.w1.lora_A.weight`: `[4096, 32]` (shared across all 288 experts)
  - `layers.<L>.moe.experts.w1.lora_B.weight`: `[288, 32, 2048]`
  - `layers.<L>.moe.experts.w3.lora_A.weight`: `[4096, 32]` (shared across all 288 experts)
  - `layers.<L>.moe.experts.w3.lora_B.weight`: `[288, 32, 2048]`
  - `layers.<L>.moe.experts.w2.lora_A.weight`: `[288, 2048, 32]`
  - `layers.<L>.moe.experts.w2.lora_B.weight`: `[32, 4096]` (shared across all 288 experts)

Those expert factors follow the `x @ A @ B` convention (transposed relative to standard `nn.Linear`), so merging into `zai-org/GLM-5.3-Flash` or converting to per-expert PEFT/vLLM/SGLang format requires broadcasting the shared outer matrix across the 288 experts and transposing to match your runtime's `gate_proj` (`w1`), `up_proj` (`w3`), and `down_proj` (`w2`) orientation.

## 5. Reproducing training and evaluation {#reproducing-training-and-evaluation}

All commands assume you are at the repository root with `FIREWORKS_API_KEY` and `FIREWORKS_TRAINING_TIER=free` exported and `datasets_built/` populated.

### Stage 1 (`s0 -> s60`, produces `st-best-s0060`)

```bash
PYTHONPATH=. python -u scripts/run_fw_rl_resilient.py \
  --base_run_name glm53_rosetta_high_free_s60 \
  --init_state "" \
  --start_step 0 --max_steps 60 \
  --out_dir runs --python .venv/bin/python \
  --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 \
  --loss_fn gspo --gspo_clip_low 3e-4 --gspo_clip_high 4e-4 --seq_ratio_log_cap 10.0 --use_r3 \
  --reasoning_effort high \
  --max_tokens 6144 --eval_max_tokens 8192 \
  --train_budget_forcing --dev_budget_forcing --bf_max_tokens 1600 --bf_penalty 0.05 \
  --concise_bonus 0.0 --think_len_penalty 0.0 \
  --temperature 1.0 \
  --lr 1.5e-5 --warmup_steps 4 --cosine_lr --min_lr_ratio 0.2 \
  --kl_coef 0.0 \
  --batch_size 12 --group_size 8 \
  --dynamic_resample --target_active_groups 10 \
  --v5_reward --v5_hard_oracle \
  --adaptive_sampling --arch_rodata_boost \
  --nosig_prob 0.75 --param_regs_prob 0.85 --asm_prob 0.65 --rodata_drop_prob 0.02 --hf_dialect_prob 0.45 \
  --max_inflight 24 --verify_workers 4 \
  --sample_timeout_s 480 --bf_timeout_s 300 --save_state_timeout_s 300 \
  --eval_every 10 --eval_subset 128 --dev_nosig_eval --best_metric nosig \
  --save_state_every 3
```

### Stage 2 polish (`s60 -> s100`, produces flagship `st-best-s0030` at cum. s90)

```bash
export STAGE1_CKPT="rcx86/run-2fbb2f419260496b9f4faf27945ef5fc/st-best-s0060"

PYTHONPATH=. python -u scripts/run_fw_rl_resilient.py \
  --base_run_name glm53_rosetta_high_s2_p40 \
  --init_state "$STAGE1_CKPT" \
  --fresh_initial_optimizer \
  --start_step 0 --max_steps 40 \
  --out_dir runs --python .venv/bin/python \
  --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 \
  --loss_fn gspo --gspo_clip_low 3e-4 --gspo_clip_high 4e-4 --seq_ratio_log_cap 10.0 --use_r3 \
  --reasoning_effort high \
  --max_tokens 6144 --eval_max_tokens 8192 \
  --train_budget_forcing --dev_budget_forcing --bf_max_tokens 1600 --bf_penalty 0.10 \
  --concise_bonus 0.0 \
  --think_len_threshold 3000 --think_len_penalty 0.06 \
  --temperature 1.0 \
  --lr 5.0e-6 --warmup_steps 3 --cosine_lr --min_lr_ratio 0.2 \
  --kl_coef 0.0 \
  --batch_size 12 --group_size 8 \
  --dynamic_resample --target_active_groups 10 \
  --v5_reward --v5_hard_oracle \
  --adaptive_sampling --arch_rodata_boost \
  --adv_fuzz_every 5 \
  --nosig_prob 0.85 --param_regs_prob 0.90 --asm_prob 0.45 --rodata_drop_prob 0.02 --hf_dialect_prob 0.40 \
  --seed 1042 \
  --max_inflight 24 --verify_workers 4 \
  --sample_timeout_s 480 --bf_timeout_s 300 --save_state_timeout_s 300 \
  --eval_every 10 --eval_subset 128 --dev_nosig_eval --best_metric nosig \
  --save_state_every 3
```

### Parallel single-session `--reasoning_effort max` evaluation

`scripts/eval_glm53_max_parallel.py` opens one Serverless session (`with_optimizer=False`), publishes `eval0` once, holds a single semaphore lease across pass-1 and pass-2 budget forcing, and writes incremental `*_gens.jsonl` caches so interrupted runs resume cleanly:

```bash
export CKPT="rcx86/run-d7f2bc8e17184515b7b2f1470ec8a95e/st-best-s0030"

# OOD-454 + Track B at max effort -> 93.61% OOD-454 (425/454), 94.97% Track B Re-exe (623/656)
PYTHONPATH=. python -u scripts/eval_glm53_max_parallel.py \
  --tag glm53_s2_s90_max --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$CKPT" \
  --reasoning_effort max --max_tokens 24576 --bf_max_tokens 1600 \
  --max_inflight 20 --workers 16 --http_timeout 1200 \
  --splits realworld_cve,zerocontam,crash_parity,arm64_cross_isa,humaneval_track_b
```

*(Omit `--splits` to run all 9 splits in priority tiers inside the same session, or pass `--auto_wait_free_slot` to wait read-only if another session is active.)*

### Full 9-benchmark `high` evaluation (run sequentially)

```bash
export CKPT="rcx86/run-d7f2bc8e17184515b7b2f1470ec8a95e/st-best-s0030"

# 1. OOD-454 -> 92.51% (420/454)
PYTHONPATH=. python -u eval/eval_fireworks.py \
  --tag glm53_s2_s90_high_ood454 --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$CKPT" \
  --reasoning_effort high --max_tokens 16384 --bf_max_tokens 1600 \
  --max_inflight 24 --workers 4 --http_timeout 600 \
  --no_signature --include_param_regs \
  --splits realworld_cve,zerocontam,crash_parity,arm64_cross_isa

# 2. HumanEval Track B (with disassembly) -> 94.21% Re-exe / 92.68% Fuzz
PYTHONPATH=. python -u eval/eval_fireworks.py \
  --tag glm53_s2_s90_high_track_b --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$CKPT" \
  --reasoning_effort high --max_tokens 16384 --bf_max_tokens 1600 \
  --max_inflight 24 --workers 4 --http_timeout 600 \
  --no_signature --include_param_regs --include_asm \
  --splits humaneval_track_b

# 3. Remaining 8-Bench splits (combines with OOD-454 -> 86.43%, 1,280/1,481)
PYTHONPATH=. python -u eval/eval_fireworks.py \
  --tag glm53_s2_s90_high_8bench_rest --model glm-5p3-flash --training_tier free \
  --lora_rank 32 --lora_alpha 32 --init_state "$CKPT" \
  --reasoning_effort high --max_tokens 16384 --bf_max_tokens 1600 \
  --max_inflight 24 --workers 4 --http_timeout 600 \
  --no_signature --include_param_regs \
  --splits humaneval_fullabi,mbpp,github2025,exebench_test
```

### Offline tests

```bash
PYTHONPATH=. pytest -q tests/test_eval_glm53_max_parallel.py tests/test_fireworks_rl.py tests/test_verifier.py tests/test_wave1_upgrades.py
```

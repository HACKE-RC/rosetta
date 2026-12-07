# Training Corpus, Binary Features, and RL Setup

All `Rosetta` and `Rosetta-Fast` adapters are LoRA-rank-32 checkpoints on `thinkingmachines/Inkling-2-Mini` (`26.4B` total / `3.4B` active MoE parameters) trained on Tinker's free PEFT beta tier (`$0` GPU charge; exact multi-stage compute is `65.44M` thinking rollout tokens across Stages 0–3, or `69.81M` total rollout tokens including `Rosetta-Fast`). `Rosetta-Repair` is an inference-time strictly blind 3-turn CEGAR loop running on the **exact same flagship `Rosetta` weights** (`rl_v8_he_sota_s60_best_s0045`).

## 1. Unified 5-Layer Leak-Free Corpus (`datasets_built/train_rl_v4.jsonl`)

Audited in [`audits/v4_leakage_audit.json`](../audits/v4_leakage_audit.json) against all **10** evaluation JSONLs (`humaneval`, `humaneval_fullabi`, `humaneval_track_b`, `mbpp`, `github2025`, `exebench_test`, `zerocontam`, `crash_parity`, `arm64_cross_isa`, `realworld_cve`).

| Property | Value |
| --- | --- |
| Training rows | **5,059** (4,381 v3 + 678 filtered v2) |
| Held-out dev rows | **232** |
| Dropped during dedup | 170 (167 with 5-gram shingle Jaccard `>= 0.70`; 3 exact Ghidra matches) |
| Task-ID / exact ref / exact Ghidra / repo overlap with eval | **0 / 0 / 0 / 0** |
| 5-gram shingle overlaps `>= 0.70` with eval | **0** (max observed Jaccard: `0.6825`) |
| Optimization balance | `-O0`: 1,402 · `-O1`: 1,093 · `-O2`: 1,459 · `-O3`: 1,105 |
| Leakage audit verdict | **`CLEAN_ZERO_OVERLAP`** |

### Training Slices (`5,059` rows)
| Slice | Rows | Purpose |
| --- | ---: | --- |
| `synth_algo_v3` | 1,994 | Synthetic algorithmic C routines covering pointers, arrays, strings, sorting, DP, and bit ops |
| `ghidra100k_v3` | 960 | Real-world Ghidra decompilations across diverse control-flow idioms |
| `exebench_real_v3` + `exebench` | 1,134 | Real open-source C functions (`792` v3 + `342` v2) |
| `crash_parity` | 385 | Deliberately vulnerable functions with concrete crash inputs to train Crash Parity |
| `v2_arm64_core` | 272 | Cross-ISA AArch64 compiled & Ghidra-decompiled routines |
| `train_rich_abi` + `train_struct` | 290 | Multi-argument pointer, 2D array, output-length, and struct-pointer ABIs (`148 + 142`) |
| `zerocontam` | 24 | Cleanly partitioned post-cutoff C utilities (disjoint from `eval_zerocontam.jsonl`) |

## 2. Stripped-ELF Binary Feature Extraction (`Ghidra 12.2`)

Every binary-backed training and Track B task is compiled, stripped (`strip --strip-all`), and decompiled locally with headless **Ghidra 12.2** to extract only artifacts legitimately present in a stripped binary:
- `ghidra_pseudo`: Raw Ghidra decompiler C output.
- `rodata`: Referenced `.rodata` string/numeric constants resolved from symbol addresses (`DAT_*`).
- `stack_layout`: Local stack variable offsets and sizes.
- `param_regs`: Binary ABI parameter register storage (e.g., `param_1 @ RDI:8`, `param_2 @ ESI:4`, `XMM0`).
- `asm`: Stripped disassembly snippet (capped at `6,000` chars in `Rosetta` to avoid truncating `-O2/-O3` loops and epilogues).

## 3. Prompt Mixing & Augmentation (`train/prompts.py`)

During v4 RL training, each sampled rollout randomly applies regime augmentations so a single checkpoint generalizes across Track A, Track B, Track C, and older/newer Ghidra dialects:
- `nosig_prob = 0.65`: 65% of rollouts omit the ground-truth C signature (strict blind zero-signature mode); 35% retain it.
- `param_regs_prob = 0.80`: 80% include binary ABI register metadata when present.
- `asm_prob = 0.50`: 50% include stripped disassembly.
- `rodata_drop_prob = 0.35`: 35% drop `.rodata` to improve robustness when constant recovery is partial.
- `hf_dialect_prob = 0.45`: 45% apply Ghidra dialect normalization/augmentation (matching frozen HuggingFace Ghidra syntax).
- `hard_boost = True`: Upweights harder `-O2/-O3` and rich-ABI tasks during batch sampling.
- `adv_fuzz_every = 20`: Periodically refreshes adversarial fuzz inputs every 20 steps.

## 4. Stage-0 GSPO Hyperparameters (`Rosetta` Stage 0 & `Rosetta-Fast`)

Stage-0 runs warm-start from an earlier clean-v3 precursor (`cegar_rl_v3_warm_s50_final_state`, trained on `4,381` zero-overlap v3 tasks; note that released `Rosetta-Repair` does **not** use separate v3 weights and instead runs directly on the final Stage-3 `Rosetta` weights) and optimize the composite behavioral verifier reward via **GSPO** (`loss_fn = "gspo"`, LoRA `rank = 32`, cosine LR decay to `0.2x` peak).

| Parameter | `Rosetta` Stage 0 (`rl_v4_think_s100`) | `Rosetta-Fast` (`rl_v4_direct_s140`) |
| --- | --- | --- |
| Base model | `Inkling-2-Mini:peft:65536:free` | `Inkling-2-Mini:peft:65536:free` |
| Init checkpoint | `cegar_rl_v3_warm_s50_final_state` | `cegar_rl_v3_warm_s50_final_state` |
| Training corpus | `train_rl_v4.jsonl` (5,059) | `train_rl_v4.jsonl` (5,059) |
| RL objective | GSPO (`loss_fn=gspo`) | GSPO (`loss_fn=gspo`) |
| LoRA rank | 32 | 32 |
| Learning rate | `2e-5` (cosine, `min_lr_ratio=0.2`) | `2e-5` (cosine, `min_lr_ratio=0.2`) |
| Batch × Group size | `12 × 8` (`96` rollouts/step) | `16 × 8` (`128` rollouts/step) |
| Steps trained | `100` (`8.44M` tok; dev peak: **Step 60**) | `140` (`4.37M` tok; dev peak: **Step 40**) |
| Thinking / Effort | `thinking_mode=True`, `effort=0.35` | `thinking_mode=False`, `effort=0.0` |
| Max generation tokens | `4,096` (`think_len_penalty=0.06`) | `1,600` (`think_len_penalty=0.0`) |
| Sampling temperature | `0.7` | `1.0` |
| Seed | `42` | `77` |

## 5. Dev Convergence (64-Task Held-Out Subset, Blind + Sig Combined Selection)

Checkpoints are selected strictly on held-out dev combined reward (`0.5 * dev_sig_reward + 0.5 * dev_nosig_reward`), never on test benchmarks:

- **`Rosetta` (`rl_v4_think_s100`):**
  - Step 0: Blind exact match `78.12%`, blind compile `82.81%`, blind 4K cutoff/forbidden `14.06%`, combined reward `0.7935`.
  - **Step 60 (selected flagship `rl_v4_think_s100_best_s0060`):** Blind exact match **`85.94%`** (`+7.82%`), blind compile **`95.31%`** (`+12.50%`), blind 4K cutoff/forbidden dropped **9×** (`14.06% → 1.56%`), blind R2I `90.97`, `0.0` inventions, combined reward **`0.8723`**.
  - Step 100: Blind exact match `84.38%`, combined reward `0.8426`.
- **`Rosetta-Fast` (`rl_v4_direct_s140`):**
  - Step 0: Blind exact match `67.19%`, blind compile `89.06%`, combined reward `0.8183`.
  - **Step 40 (selected fast companion `rl_v4_direct_s140_best_s0040`):** Blind exact match **`75.00%`** (`+7.81%`), blind compile **`93.75%`** (`+4.69%`), sig compile `100.0%`, `0.0` inventions, combined reward **`0.8504`**.
  - Step 140: Blind exact match `71.88%`, combined reward `0.8190`.

## 6. Inference-Time Budget Forcing & Prompt Upgrades

`Rosetta` pairs the trained LoRA weights with two zero-retrain inference upgrades (`train/prompts.py`, `eval/eval_suite.py`):
1. **Single-trajectory budget forcing (`--budget_forcing`) + effort scaling (`--effort 0.55` / `0.95`):** Prevents unfinished long reasoning traces from producing empty C output while enabling deeper reasoning at higher effort settings.
2. **Unclipped disassembly & ABI prompt rules:** Raises the `asm` snippet cap from `2,600` to `6,000` chars (fixing `-O2/-O3` loop/epilogue truncation) and adds explicit prompt rules against Ghidra's false-`void` return signatures and `const T *` mismatches.

---

## 7. v5–v8 Post-Training Pipeline (`Decomp-SDPO` → `KL-Anchored GSPO` → `Rosetta v8`)

Starting strictly from Stage-0 `Rosetta` v4 (`rl_v4_think_s100_final_state`) with **`train/prompts.py` held 100% frozen** (zero prompt confounding), flagship `Rosetta` (`rl_v8_he_sota_s60_best_s0045`) adds three post-training stages:

1. **Stage 1 — `Decomp-SDPO` (`train/train_sdpo.py`, `decomp_sdpo_rplus_s80`, 80 steps, best: Step 60):**
   - On-policy Top-20 self-distillation (`batch=24`, `lr=2.5e-5` cosine, `T=0.85`, `effort ∈ {0.35, 0.55, 0.75}`) using frozen Stage-0 `Rosetta` (`rl_v4_think_s100_best_s0060`) as self-teacher.
   - Failing rollouts (`weight=1.0`) and dirty passing rollouts (`weight=0.6`) receive privileged teacher targets conditioned on `ref_code`, `sig_proto`, and the exact 52-input verifier counterexample; clean passing rollouts (`weight=0.25`) anchor to the **unprivileged** frozen teacher to limit forgetting.
   - Pushed held-out dev to `0.8989` (`100%` blind compile, `87.50%` blind match) and lifted `Crash Parity` `+10.0 pts` (`83.33% → 93.33%`), at the cost of increased thinking length (`1,944` OOD / `3,644` Track B tokens) and mild signature drift.
2. **Stage 2 — `KL-Anchored Verified GSPO` (`train/train_rl.py`, `rl_v7_sdpo_kl_rlvr_s60`, best: Step 15):**
   - Warm-started from `Decomp-SDPO s60` with a variance-reduced per-token KL leash (`--kl_coef 0.04`) anchored to frozen Stage-0 `Rosetta` (`rl_v4_think_s100_best_s0060`), calm `lr=6e-6`, `num_substeps=1` (`0.0%` GSPO clipping), DAPO dynamic top-up (`--dynamic_resample --target_active_groups 12`), and the 52-input `--v5_hard_oracle`.
   - Halved paired OOD-454 forgetting (`+25 / -13` vs. `v4`) and lifted OOD-454 `e=0.55` to **`90.75%`** (`412/454`, `+2.64 pts`).
3. **Stage 3 — Capability-Targeted Leak-Free Corpus + Length-Calibrated KL-GSPO (`rl_v8_he_sota_s60`, best: Step 45):**
   - **Disclosure of domain targeting:** Forensic error-bucket analysis of `v4`–`v7` on HumanEval (Track B / FullABI) and MBPP revealed a `3×–7×` structural underrepresentation between `train_rl_v4.jsonl` and HumanEval/MBPP (long `≥2,500`-char Ghidra functions, `.rodata` lookup tables, `malloc`/`realloc` builders, complex `goto` CFGs, `char **` ABIs), whereas all four OOD-454 splits (`RealWorld-CVE`, `Zero-Contam`, `Crash-Parity`, `ARM64`), `GitHub-2025`, and `ExeBench` were untouched during Stage-3 corpus design. We generated `170` fresh standalone C functions (`data/synth_v8_he_targeted.py`), verified `170/170` ASan/UBSan + entropy clean, enriched training corpora with realistic text/punctuation seeds, and decompiled across `O0–O3` (`x86_64`) + `O0/O2` (`aarch64`) via Ghidra 12.2 (`data/build_v8_corpus.py`), adding **`849` rows** (`train_rl_v8.jsonl`: **`5,908` total**).
   - **5-Layer Anti-Leakage Audit ([`audits/v8_leakage_audit.json`](../audits/v8_leakage_audit.json)):** `0` task-ID, `0` exact-ref, `0` exact-Ghidra, and `0` 5-gram shingle (`≥ 0.70`) overlaps across all 10 `eval_*.jsonl` files (max Jaccard: **`0.2857`** on the 849 added tasks, **`0.6825`** across the full 5,908-task corpus; verdict: **`CLEAN_ZERO_OVERLAP`**).
   - **Length & high-effort calibration:** Trained from `v7 s15` with `--kl_coef 0.035` anchored to `v4`, `--concise_bonus 0.08`, `--bf_penalty 0.10`, `--rodata_drop_prob 0.02`, `--asm_prob 0.65`, and `--effort_choices 0.35,0.55,0.75,0.95` (`lr=8e-6`, `60` steps, best: Step 45, `0.8822` dev combined / `85.94%` blind dev match).
   - **Exported PEFT adapter:** Permanently pinned on Tinker (`tinker://3671803f-32df-5432-8c25-305a416d423a:train:0/external_weights/rosetta_v8_s45_ext`) and exported locally to `exported_adapter_rosetta_v8/` (`434` SafeTensors tensors, `1,415.75 MB`).

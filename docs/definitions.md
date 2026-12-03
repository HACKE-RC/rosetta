# Definitions and Protocols

Crisp definitions for every evaluation track, metric, and inference mode used across DecompVerify-RL.

## Evaluation Protocols

- **Single-Pass (`pass@1`):** Exactly one candidate C function is generated per task with greedy decoding (`temperature=0.0`), zero retries, zero best-of-N reranking, and zero execution/compiler feedback at inference time. This is the primary benchmark regime for `Rosetta`, `Rosetta+`, and `Rosetta-Fast`.
- **Blind (Zero-Signature, `--no_signature`):** The ground-truth C function prototype is withheld from the prompt. The model sees only the stripped function name (e.g., `func0`), Ghidra pseudo-C, and whatever binary-extractable metadata belongs to that track (`.rodata`, `stack_layout`, `param_regs`, and optionally stripped `asm`). It must infer exact return and parameter types, pointer depths, signedness, and ABI ordering from the binary artifacts alone.
- **Signature-Assisted (Track C):** The target C signature is provided in the prompt (`no_signature=False`). Reported separately as an upper-bound reference and for direct comparison against signature-conditioned baselines.
- **Multi-Turn CEGAR (`Rosetta-Repair` / `Hybrid-3`):** Counterexample-Guided Abstraction Refinement. Turn 1 generates a fast direct candidate; if a blind binary-only probe detects a compile error, ABI mismatch, or behavioral counterexample on generated inputs, Turns 2–3 feed the diagnostic back to repair the candidate with strictly non-regressing selection. Never mixes with `pass@1` numbers.

## HumanEval-Decompile Tracks (`N = 656`, 164 tasks × `-O0/-O1/-O2/-O3`)

| Track | Input Source | Target Signature? | Disassembly (`asm`)? | Binary Features (`.rodata`, `stack_layout`, `param_regs`)? | What It Measures |
| --- | --- | --- | --- | --- | --- |
| **Track A** (`humaneval_fullabi`) | Frozen HuggingFace Ghidra pseudo-C text | No (blind) | No | Only what exists in frozen dataset | Pure text-only cleanup from frozen public Ghidra output |
| **Track B** (`humaneval_track_b`) | Recompiled stripped ELF binaries decompiled locally with free Ghidra 12.2 | No (blind) | Yes (up to 6,000 chars in `Rosetta+`) | Yes (extracted strictly from stripped ELF + Ghidra) | Realistic reverse-engineering workflow on stripped binaries |
| **Track C** (`humaneval_fullabi` sig) | Frozen HuggingFace Ghidra pseudo-C text | Yes | No | Same as Track A | Controlled signature-assisted comparison |

## Correctness and Safety Metrics

- **Re-com (`ship_re_com_pct`):** Percentage of functions whose generated C compiles cleanly with `clang -O0 -w -fwrapv -lm` against the benchmark's shipped test harness.
- **Re-exe (`ship_re_exe_pct`):** Percentage of functions that compile and pass all shipped `assert()` unit tests inside a sandboxed subprocess. Standard metric on HumanEval-Decompile and MBPP for direct comparison with published decompilers.
- **Fuzz Build (`fuzz_build_pct`):** Percentage of functions that compile and link into the ASan+UBSan differential fuzzing harness (`clang -O1 -fsanitize=address,undefined`).
- **Fuzz Exact Match (`fuzz_matched_pct`):** Percentage of functions whose compiled candidate matches the reference binary byte-for-byte on return value, mutated pointer/array/struct outputs, and termination/crash status across **all** differential fuzzing inputs (deterministic boundary corpus + fresh seeded inputs, under ASan+UBSan, with zero timeouts or unintended sanitizer faults).
- **Divergence Given Shipped Pass (`Div|Pass`, `div_given_shipped_pass_pct`):** Percentage of candidates that pass a benchmark's shipped unit tests (`Re-exe = True`) yet fail strict differential fuzzing (`Fuzz Exact Match = False`). Measures how often weak unit tests miss real semantic bugs.
- **Common-1,437 (`c1437`):** The exact 1,437-function subset across all 8 benchmarks where `raw_ghidra` and all external 6.7B baselines (`LLM4Decompile-6.7B`, `AutoDecompiler-6.7B`, `SK2Decompile-6.7B`) are fuzz-applicable (44 of 656 HumanEval tasks use rich pointer/2D/struct ABIs unsupported by the legacy baseline harness; v4 supports all `1,481/1,481`). Reported alongside full-`1,481` for exact apples-to-apples paired comparisons.
- **Primary Pooled (`1,481`):** Pooled accuracy using `Re-exe` on shipped-test benchmarks (`HumanEval`, `MBPP`) and `Fuzz Exact Match` on binary-oracle benchmarks (remaining 6 splits). Strict `Fuzz Exact Match` across all 1,481 functions is always reported as the stricter headline metric.
- **Crash Parity (`CP`, `crash_parity_pct`):** On vulnerable functions with concrete crash-triggering inputs (OOB read/write, divide-by-zero), the percentage of vulnerable functions where the decompiled C **preserves** the crash under ASan+UBSan rather than silently patching it out.
- **Crash Absence (`CA`, `crash_absence_pct`):** `100% - CP` at the function level. Measures "vulnerability erasure," where an LLM inserts defensive bounds/null/zero checks that were not in the binary, hiding real bugs from security auditors.
- **ASan Crash Rate (`asan_crash_pct`):** Percentage of compiling candidates that trigger an unintended AddressSanitizer/UBSan fault on valid (non-crashing) inputs.

## Code Quality and Hallucination Metrics

- **R2I (`mean_r2i`, `[0, 100]`):** Tree-sitter-c structural readability index (higher = cleaner), penalizing Ghidra artifacts (`param_N`, `uVar`, `DAT_`, `CONCAT`, `SUB`), casts, `goto`s, labels, raw pointer arithmetic, bitwise density, deep nesting, and long expressions.
- **Inventions (`inv_fields`, `inv_types`, `inv_callees`):** AST count of struct fields, user types, or helper function calls introduced by the candidate that appear neither in the Ghidra pseudo-C, `extra_deps`, nor standard C/libc headers. `inv_callees = 0` means zero hallucinated helper calls.
- **Blind Readability Judge:** Position-swapped (AB and BA orderings to cancel position bias) 12-criterion pairwise evaluation comparing candidate readability without revealing model identity.

## Inference-Time Mechanisms (`Rosetta+`)

- **Effort Dial (`--effort e`, `e in [0.0, 1.0)`):** Native `Inkling-2-Mini` (`TmlV0Renderer`) reasoning-budget control. `0.00` skips thinking (`Rosetta-Fast`); `0.35`, `0.55`, and `0.95` allocate monotonically deeper single-trajectory reasoning chains using identical `Rosetta` weights.
- **Single-Trajectory Budget Forcing (`--budget_forcing`):** Zero-oracle, zero-retry s1-style closure. If a reasoning chain hits `max_tokens` before emitting the end-of-thinking token (`200004`), the partial chain is appended with a fixed transition phrase plus token `200004` and continued deterministically (`temperature=0.0`, `max_tokens=1600`) to emit the final C function.
- **OOD-454 Suite:** The 454 unseen, real-world security, and cross-ISA functions (`RealWorld-CVE` 96 + `Zero-Contam` 118 + `Crash-Parity` 60 + `ARM64 Cross-ISA` 180) used to measure out-of-distribution generalization free from public HumanEval memorization.

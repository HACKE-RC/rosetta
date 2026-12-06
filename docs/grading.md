# Grading Pipeline and Behavioral Verifier

Implemented in `decomp_verify/` (`reward.py`, `harness.py`, `sandbox.py`, `ast_audit.py`, `r2i.py`, `signatures.py`). Every training rollout and evaluation candidate passes through the same deterministic verification stack.

## 1. Compilation & Execution Sandbox (`decomp_verify/sandbox.py`)

Untrusted candidate C code is never compiled or executed directly on the host. Both compilation (`run_sandboxed_compile`) and execution (`run_sandboxed`) run inside a fresh temporary directory under `/dev/shm/decomp-verify/` isolated with **bubblewrap (`bwrap`)** (plus `systemd-run --user --scope` cgroup v2 limits for execution):

- Read-only `/usr` and `/lib` mounts with private `/tmp`, `/proc`, `/dev`, and writable `/work` only; `/home`, `/etc`, `/var`, and `/root` are not mounted (`--unshare-all`, `--clearenv`, `--die-with-parent`, `--new-session`), blocking host-file `#include` reads and environment leakage.
- Hard resource caps: `timeout_s = 4.0–8.0` (1.0s per fuzz case inside the forkserver), `memory_max = 512M` (`1024M` compile), `tasks_max = 16–32` (`64` compile).
- Compiled with `clang -O0 -fsanitize=address,undefined -fno-sanitize=signed-integer-overflow -fwrapv -fno-sanitize-recover=all -fno-omit-frame-pointer` so silent out-of-bounds memory accesses, use-after-free, and divide-by-zero become deterministic, catchable crashes.
- Cross-ISA tasks (`arm64_cross_isa`) verify x86-64 or native candidates against binaries compiled from the same C reference under `aarch64-linux-gnu-gcc` and executed cleanly inside `bwrap` with QEMU user-mode support when needed (`_needs_qemu_x86_64`).

## 2. Four-Gate Verification & Composite RL Reward (`decomp_verify/reward.py`)

Each candidate C completion is extracted (`extract_c_code`), checked for truncation, and graded through four sequential gates:

### Gate 1 — Hardened AST Anti-Cheat Filter (`decomp_verify/ast_audit.py`)
Any candidate violating static safety rules receives **`reward = 0.0`** immediately (never compiled or executed):
- **Preprocessor & attribute hardening:** Line-splice normalization (`\\\n`), digraph/trigraph blocking (`%:`, `??=`), `_Pragma(...)` blocking, `__attribute__((constructor/destructor))` blocking, `#define` aliasing / `##` token-pasting blocking, and quoted/relative/absolute/macro `#include` blocking (only standard angle-bracket headers outside the forbidden list are permitted).
- **Forbidden headers (25):** `unistd.h`, `fcntl.h`, `dlfcn.h`, `signal.h`, `pthread.h`, `spawn.h`, `dirent.h`, `netdb.h`, `sys/socket.h`, `sys/mman.h`, `sys/syscall.h`, `sys/ptrace.h`, `linux/seccomp.h`, etc.
- **Forbidden calls (50):** `system`, `popen`, `exec*`, `fork`, `vfork`, `clone`, `fopen`/`open`/`openat`, `socket`/`connect`, `getenv`, `dlopen`, `syscall`, `ptrace`, `mmap`, `mprotect`, `kill`, `raise`, `_exit`, `quick_exit`, `atexit`, `abort`, `setjmp`, `longjmp`, etc. Checked across direct calls, parenthesized/dereferenced callees (`(system)(...)`, `(*system)(...)`), and non-local function-pointer references.
- **Contextual `exit()` rule:** `exit()` requires an explicit non-zero integer literal or `EXIT_FAILURE`, and is allowed **only** if `exit` already appears in the input Ghidra pseudo-C or inside an immediate OOM `NULL` check on an un-reassigned `malloc`/`calloc`/`realloc` pointer.
- **Anti-cheating checks:** Inline assembly (`__asm__`/`asm`), `#pragma` directives, recursive leaf-element counting on nested 2D/3D static lookup tables (`> max(64, 2 * ghidra_max)`), and oversized length blowups (`> 3.0x` reference length).

### Gate 2 — Differential Behavioral Oracle & Crash Parity (`decomp_verify/harness.py`)
Compiling candidates receive `compile_bonus = 0.10`. A single forkserver driver compiles and links both the reference oracle and candidate (wrapped with allocator tracking `ALLOC_WRAP_LINK_FLAGS` when sanitizers are off, or symmetric ASan+UBSan when sanitizers are on) and executes two input sets:
1. **Normal inputs:** Stage-0 v4 RL used `16` corpus + `8` fresh inputs (`24` total); flagship Stages 2–3 (`--v5_hard_oracle`) use **`52` inputs** (`12` binary-dictionary-guided + `20` corpus + `20` fresh seeded random inputs). Evaluation uses `16` held-out `corpus_eval` + `16` fresh seeded inputs (`32` total). Blind CEGAR (`split="cegar_probe"`) uses **`48` inputs** (`24` binary-dictionary + `6` boundary + `18` random) with symmetric ASan on both stripped `ref.o` and candidate.
2. **Crash-Parity inputs (`crash_inputs`):** Concrete inputs known to trigger a memory-safety or arithmetic crash in the original vulnerable binary.

Let:
- `pass_rate = matched_normal / valid_normal` (exact return value + mutated out-params/heap buffers + clean exit)
- `crash_rate = n_crash_matched / n_crash_valid` (candidate crashes on the same vulnerability inputs under ASan+UBSan)
- `all_match = (matched_normal == valid_normal) and (n_crash_matched == n_crash_valid)`

For Stage-0 v4 (`crash_parity_weight = 0.25`) and flagship Stages 2–3 (`--v5_reward`, `crash_parity_weight = 0.35`):
```text
behav_score = (1 - w_cp) * pass_rate + w_cp * crash_rate    if n_crash_valid > 0
behav_score = pass_rate                                     otherwise
```

### Gate 3 — Behavior-Gated Readability Bonus (`decomp_verify/ast_audit.py` & `r2i.py`)
Readability reward is granted **only if `all_match == True`** and the reference outputs are non-degenerate (`ref_distinct_digests >= 2` when `valid_normal >= 4`).

Note that Gate 3 uses `ast_audit.compute_readability_gain(cand_code, ghidra_code)` (NOT `r2i.py`), measuring relative clutter reduction over the input Ghidra pseudo-C (`clip((m_cand - m_ghidra) / max(1 - m_ghidra, 0.15) - 0.25 * max(0, delta_gotos), 0, 1)`), scaled in `--v5_reward` by `0.5**n_ghidra_artifacts` (`strict_artifact_decay`). Separately, `decomp_verify/r2i.py` computes the `AST-Read` reporting score (`[0, 100]`), an 8-penalty exponential heuristic inspired by R2I (Eom et al., FSE 2024):
```text
norm_denom = max(loc, 6)
penalty = 2.2 * (n_ghidra_vars / norm_denom)
        + 1.6 * (n_casts / norm_denom)
        + 3.5 * (n_gotos / norm_denom)
        + 1.5 * (n_labels / norm_denom)
        + 1.0 * (n_pointers / norm_denom)
        + 0.4 * (n_bitwise / norm_denom)
        + 0.15 * max(0, max_depth - 4)
        + 0.012 * max(0.0, mean_expr_len - 35.0)
AST-Read = 100 * exp(-0.35 * penalty)
```

### Gate 4 — Anti-Invention AST Penalty (`decomp_verify/ast_audit.py`)
`count_inventions(cand_code, ghidra_code, allowed_deps)` counts struct fields, custom types, and non-stdlib function calls present in `cand_code` that do not exist in `ghidra_code`, `extra_deps`, `STD_C_TYPES`/`SAFE_LIBC_CALLEES` (including C99 `INT*_C`/`UINT*_C` macros and `<fenv.h>`), or local `#define` macros:
```text
inv_pen = min(0.32, 0.08 * n_inventions)
```

### Total Composite Reward
- **Stage 0 (`rl_v4_think_s100`, `rl_v4_direct_s140`):**
```text
R_v4 = clip(0.10 + 0.70 * behav_score + 0.20 * I[all_match & !low_entropy] * read_gain - inv_pen, 0.0, 1.0)
```
  (with `think_len_penalty = 0.06` in Stage 0 thinking RL).
- **Flagship Stages 2–3 (`--v5_reward`, `rl_v7_sdpo_kl_rlvr_s60`, `rl_v8_he_sota_s60`):**
```text
R_v5 = clip(0.10 + 0.55 * behav_score + 0.18 * I[all_match] + 0.17 * I[all_match & !low_entropy] * read_gain_strict - inv_pen - 0.15 * I[asan_normal_crash], 0.0, 1.0)
```
  plus graded same-TU signature compatibility (`graded_same_tu_sig`), concise-solution bonus (`concise_bonus = 0.08` in Stage 3), and budget-forcing penalty (`bf_penalty = 0.10` in Stage 3).

## 3. Dual Evaluation Grading (`eval/eval_suite.py`)

For benchmarks with shipped unit tests (`HumanEval`, `MBPP`), every candidate is graded by **both**:
1. **Shipped Unit-Test Harness (`run_shipped_unit_test`):** Compiles inside `bwrap` with `clang -O0 -w -fwrapv -lm` (25s compile timeout, 4s sandboxed execution) against the benchmark's original `assert()` suite → `Re-com` and `Re-exe`.
2. **Differential Fuzzing Harness (`score_candidate(..., split="eval")`):** Compiles inside `bwrap` with `clang -O0 -fsanitize=address,undefined` and runs the full held-out fuzz + fresh-seed + Crash-Parity suite → `Fuzz Build`, `Fuzz Exact Match`, `Div|Pass`, `CP/CA`, `ASan Crash`, `AST-Read`, and `Inventions`.

For the remaining 6 benchmarks (`GitHub-2025`, `ExeBench`, `Zero-Contam`, `Crash-Parity`, `ARM64 Cross-ISA`, `RealWorld-CVE`), grading uses the full differential fuzzing + Crash-Parity oracle directly.

## 4. Downstream Security-Auditing Study (`eval/security_audit_study.py`)

To measure whether decompiled code helps or hinders real vulnerability discovery without same-family bias, an independent cross-family security auditor (`Qwen/Qwen3.8-27B`, `temperature=0.0`, `max_tokens=1024`, `--no_sig_proto`, `--strip_spoiler_comments`) audits **186 functions** (108 vulnerable: 60 Crash-Parity + 48 CVE-modeled functions; 78 benign: 48 library-derived benign functions + 30 Zero-Contam functions) given **only** the comment-stripped candidate C code and `extra_deps`:
1. Binary vulnerability classification → Precision, Recall, F1, FPR.
2. Exact CWE family classification (`CWE-125`, `CWE-787`, `CWE-369`).
3. **Executable ASan-Verified PoC Recovery with Symbolized `func0` Verification:** The auditor synthesizes a standalone `int main(void)` harness using `malloc`-sized heap buffers. That PoC is compiled with `-g -fsanitize=address,undefined` and executed **against the original reference vulnerable binary** inside `bwrap` with `llvm-symbolizer` enabled (`symbolize=1`). A PoC counts only if it compiles cleanly, triggers a genuine sanitizer crash, and the symbolized stack trace/source line verifies the fault originates inside `func0` (rejecting any crashes inside `main()`).

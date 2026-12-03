# Grading Pipeline and Behavioral Verifier

Implemented in `decomp_verify/` (`reward.py`, `harness.py`, `sandbox.py`, `ast_audit.py`, `r2i.py`, `signatures.py`). Every training rollout and evaluation candidate passes through the same deterministic verification stack.

## 1. Execution Sandbox (`decomp_verify/sandbox.py`)

Untrusted candidate binaries never run directly on the host. Each verification runs inside a fresh temporary directory under `/dev/shm/decomp-verify/` isolated with **bubblewrap (`bwrap`)**:

- Read-only root bind mount with private `/tmp`, `/proc`, and writable `/work` only; home directory and host secrets are hidden (`--tmpfs /home`, `--unshare-net`, `--unshare-pid`, `--die-with-parent`).
- Hard resource caps per execution: `timeout_s = 4.0` (1.0s per fuzz case inside the forkserver), `memory_max = 512M`, `tasks_max = 16`.
- Compiled with `clang -O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fwrapv` so silent out-of-bounds memory accesses, use-after-free, signed integer overflow, and divide-by-zero become deterministic, catchable crashes.
- Cross-ISA tasks (`arm64_cross_isa`) verify x86-64 or native candidates against binaries compiled from the same C reference under `aarch64-linux-gnu-gcc` and executed/audited cleanly with QEMU user-mode support (`_needs_qemu_x86_64` / ARM64 cross-compile pipeline).

## 2. Four-Gate Verification & Composite RL Reward (`decomp_verify/reward.py`)

Each candidate C completion is extracted (`extract_c_code`), checked for truncation, and graded through four sequential gates:

### Gate 1 — AST Anti-Cheat Filter (`decomp_verify/ast_audit.py`)
Any candidate violating static safety rules receives **`reward = 0.0`** immediately (never compiled or executed):
- **Forbidden headers (25):** `unistd.h`, `fcntl.h`, `dlfcn.h`, `signal.h`, `pthread.h`, `spawn.h`, `dirent.h`, `netdb.h`, `sys/socket.h`, `sys/mman.h`, `sys/syscall.h`, `sys/ptrace.h`, `linux/seccomp.h`, etc.
- **Forbidden calls (44+):** `system`, `popen`, `exec*`, `fork`, `vfork`, `clone`, `fopen`/`open`/`openat`, `socket`/`connect`, `getenv`, `dlopen`, `syscall`, `ptrace`, `mmap`, `mprotect`, `kill`, `raise`, `_exit`, `abort`, `longjmp`, etc.
- **Contextual `exit()` rule:** `exit(0)` / `EXIT_SUCCESS` / `exit()` are always forbidden. Non-zero `exit(code)` is allowed **only** if `exit` already appears in the input Ghidra pseudo-C or inside an immediate OOM `NULL` check following `malloc`/`calloc`/`realloc`.
- **Anti-cheating checks:** Inline assembly (`__asm__`/`asm`), `#pragma` directives, lookup-table memorization hacks, `#define` aliasing of forbidden symbols or `func0`/`main`, and oversized length blowups (`> 3.0x` reference length).

### Gate 2 — Differential Behavioral Oracle & Crash Parity (`decomp_verify/harness.py`)
Compiling candidates receive `compile_bonus = 0.10`. A single forkserver driver compiles and links both the reference oracle and candidate (wrapped with allocator tracking `ALLOC_WRAP_LINK_FLAGS` so heap-returned buffers are compared by exact byte length) and executes two input sets:
1. **Normal inputs:** Deterministic boundary corpus (`corpus_train` during RL, held-out `corpus_eval` during evaluation, `16` inputs) plus fresh seeded random inputs (`16` inputs per step/eval with fresh seeds to prevent overfitting to static test vectors).
2. **Crash-Parity inputs (`crash_inputs`):** Concrete inputs known to trigger a memory-safety or arithmetic crash in the original vulnerable binary.

Let:
- `pass_rate = matched_normal / valid_normal` (exact return value + mutated out-params/heap buffers + clean exit)
- `crash_rate = n_crash_matched / n_crash_valid` (candidate crashes on the same vulnerability inputs under ASan+UBSan)
- `all_match = (matched_normal == valid_normal) and (n_crash_matched == n_crash_valid)`

Then behavioral score is:
```text
behav_score = (1 - 0.25) * pass_rate + 0.25 * crash_rate    if n_crash_valid > 0
behav_score = pass_rate                                     otherwise
```

### Gate 3 — Behavior-Gated Readability Bonus (`decomp_verify/r2i.py`)
Readability reward is granted **only if `all_match == True`** and the reference outputs are non-degenerate (`ref_distinct_digests >= 2` when `valid_normal >= 4`). This prevents the model from sacrificing correctness for prettier code.

`compute_r2i(code)` parses the C AST with `tree-sitter-c` and maps structural artifact density to `[0, 100]`:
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
R2I = 100 * exp(-0.35 * penalty)
```
`read_gain` measures normalized artifact reduction relative to the input Ghidra pseudo-C (`readability_weight = 0.20`).

### Gate 4 — Anti-Invention AST Penalty (`decomp_verify/ast_audit.py`)
`count_inventions(cand_code, ghidra_code, allowed_deps)` counts struct fields, custom types, and non-stdlib function calls present in `cand_code` that do not exist in `ghidra_code`, `extra_deps`, or `STD_C_TYPES`/`SAFE_LIBC_CALLEES`.
```text
inv_pen = min(0.32, 0.08 * n_inventions)
```

### Total Composite Reward
```text
R_total = clip(0.10 + 0.70 * behav_score + 0.20 * I[all_match & !low_entropy] * read_gain - inv_pen, 0.0, 1.0)
```
For `Rosetta` thinking-mode RL (`rl_v4_think_s100`), a mild thinking-length regularizer (`think_len_penalty = 0.06` above budget threshold) discourages runaway unclosed thinking chains without penalizing productive reasoning.

## 3. Dual Evaluation Grading (`eval/eval_suite.py`)

For benchmarks with shipped unit tests (`HumanEval`, `MBPP`), every candidate is graded by **both**:
1. **Shipped Unit-Test Harness (`run_shipped_unit_test`):** Compiles with `clang -O0 -w -fwrapv -lm` (25s compile timeout, 4s sandboxed execution) against the benchmark's original `assert()` suite → `Re-com` and `Re-exe`.
2. **Differential Fuzzing Harness (`score_candidate(..., split="eval")`):** Compiles with `clang -O1 -fsanitize=address,undefined` and runs the full held-out fuzz + fresh-seed + Crash-Parity suite → `Fuzz Build`, `Fuzz Exact Match`, `Div|Pass`, `CP/CA`, `ASan Crash`, `R2I`, and `Inventions`.

For the remaining 6 benchmarks (`GitHub-2025`, `ExeBench`, `Zero-Contam`, `Crash-Parity`, `ARM64 Cross-ISA`, `RealWorld-CVE`), grading uses the full differential fuzzing + Crash-Parity oracle directly.

## 4. Downstream Security-Auditing Study (`eval/security_audit_study.py`)

To measure whether decompiled code helps or hinders real vulnerability discovery, a fixed blind security auditor (`Inkling-2-Mini` direct mode, `temperature=0.0`, `max_tokens=700`) audits **186 functions** (108 vulnerable: 60 Crash-Parity + 48 historical RealWorld-CVEs; 78 benign: 48 production library functions + 30 Zero-Contam functions) given **only** the candidate C code:
1. Binary vulnerability classification → Precision, Recall, F1, FPR.
2. Exact CWE family classification (`CWE-125`, `CWE-787`, `CWE-369`).
3. **Executable ASan-Verified PoC Recovery:** The auditor synthesizes a standalone `int main(void)` exploit harness using `malloc`-sized heap buffers. That PoC is compiled and executed **against the original reference vulnerable binary** under ASan+UBSan inside `bwrap`. A PoC counts only if it compiles cleanly and triggers a genuine sanitizer crash on the reference binary.

"""Model-agnostic Ghidra/CLI Clean + Binary-Oracle CEGAR Verify Demo.

Connects to Tinker's OpenAI-compatible inference endpoint (serving our trained RL LoRA checkpoint
`tinker://<run_id>/sampler_weights/...`) OR any local OpenAI-compatible server (vLLM, llama.cpp, Ollama),
cleans a Ghidra pseudo-C function, and differentially verifies it against the compiled x86_64 binary
(Unicorn / qemu-x86_64) with optional automatic CEGAR self-repair!
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path
from typing import Optional

from openai import OpenAI

from decomp_verify.ast_audit import compute_readability_gain, count_inventions
from decomp_verify.r2i import compute_r2i
from decomp_verify.reward import RewardConfig, TaskSpec, score_candidate
from decomp_verify.signatures import extract_c_code, parse_c_signature
from decomp_verify.unicorn_oracle import compile_to_x86_64_flat_binary, emulate_x86_64_case
from train.prompts import build_cegar_repair_messages, build_cleanup_messages

DEFAULT_TINKER_OAI_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"


def clean_and_verify_function(
    ghidra_pseudo: str,
    *,
    model: str,
    base_url: str = DEFAULT_TINKER_OAI_URL,
    api_key: Optional[str] = None,
    target_signature: Optional[str] = None,
    ref_code_for_oracle: Optional[str] = None,
    cegar_turns: int = 2,
    reasoning_effort: str = "minimal",
) -> dict:
    """Clean Ghidra pseudo-C via OpenAI-compatible endpoint and optionally verify via binary oracle."""
    key = api_key or os.environ.get("TINKER_API_KEY") or ""
    if not key and Path("/home/rc/key.txt").exists():
        key = Path("/home/rc/key.txt").read_text().strip()

    client = OpenAI(base_url=base_url, api_key=key or "local-dummy")
    msgs = build_cleanup_messages(ghidra_pseudo, target_signature=target_signature)

    resp = client.chat.completions.create(
        model=model,
        messages=msgs,
        max_tokens=1280,
        temperature=0.0,
        extra_body={"reasoning_effort": reasoning_effort} if "thinkingmachines" in base_url else None,
    )
    raw_out = resp.choices[0].message.content or ""
    cand_code = extract_c_code(raw_out)

    result: dict = {
        "model": model,
        "turns_used": 1,
        "ghidra_r2i": compute_r2i(ghidra_pseudo).r2i,
        "clean_r2i": compute_r2i(cand_code).r2i,
        "inventions": count_inventions(cand_code, ghidra_pseudo).total,
        "clean_code": cand_code,
        "verified": None,
        "verification_summary": "No binary oracle provided (inference-only cleanup).",
    }

    if ref_code_for_oracle:
        sig = parse_c_signature(ref_code_for_oracle)
        if sig and sig.supported:
            task = TaskSpec(
                task_id="demo_fn",
                func_name=sig.name,
                signature=sig,
                ref_code=ref_code_for_oracle,
                ghidra_code=ghidra_pseudo,
                ref_target_arch="x86_64",  # Binary-as-Oracle: real x86_64 compiled ELF!
            )
            cfg = RewardConfig(n_fuzz_inputs=0, n_fresh_inputs=24)
            rb = score_candidate(cand_code, task, step_seed=777, cfg=cfg, is_raw_code=True)

            # CEGAR Turn 2 if verification failed!
            if cegar_turns >= 2 and (not rb.all_match) and rb.counterexample_desc:
                rep_msgs = build_cegar_repair_messages(msgs, raw_out, rb.counterexample_desc)
                rep_resp = client.chat.completions.create(
                    model=model,
                    messages=rep_msgs,
                    max_tokens=1280,
                    temperature=0.0,
                    extra_body={"reasoning_effort": reasoning_effort} if "thinkingmachines" in base_url else None,
                )
                rep_code = extract_c_code(rep_resp.choices[0].message.content or "")
                rb2 = score_candidate(rep_code, task, step_seed=777, cfg=cfg, is_raw_code=True)
                if rb2.total_reward >= rb.total_reward:
                    cand_code = rep_code
                    rb = rb2
                    result["turns_used"] = 2

            result["clean_code"] = cand_code
            result["clean_r2i"] = compute_r2i(cand_code).r2i
            result["inventions"] = rb.n_inventions
            result["verified"] = rb.all_match
            result["pass_rate"] = rb.pass_rate
            result["total_reward"] = round(rb.total_reward, 4)
            result["verification_summary"] = (
                f"VERIFIED against x86_64 binary oracle ({rb.n_matched_cases}/{rb.n_valid_ref_cases} cases matched, "
                f"0 ASan/UBSan faults, {rb.n_inventions} invented symbols)"
                if rb.all_match
                else f"DIVERGENCE DETECTED ({rb.n_matched_cases}/{rb.n_valid_ref_cases} matched): {rb.counterexample_desc}"
            )

    diff = "\n".join(
        difflib.unified_diff(
            ghidra_pseudo.strip().splitlines(),
            cand_code.strip().splitlines(),
            fromfile="ghidra_pseudo.c",
            tofile="verified_clean.c",
            lineterm="",
        )
    )
    result["diff"] = diff
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean & Binary-Verify a Ghidra pseudo-C function")
    ap.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--base_url", type=str, default=DEFAULT_TINKER_OAI_URL)
    ap.add_argument("--ghidra_file", type=str, default="")
    ap.add_argument("--ref_file", type=str, default="")
    ap.add_argument("--cegar_turns", type=int, default=2)
    args = ap.parse_args()

    if args.ghidra_file:
        gh_code = Path(args.ghidra_file).read_text(encoding="utf-8")
        ref_code = Path(args.ref_file).read_text(encoding="utf-8") if args.ref_file else None
    else:
        gh_code = """
int func0(int *param_1, int param_2, int param_3) {
  int iVar1;
  long lVar2;
  int local_14;
  local_14 = 0;
  lVar2 = 0;
  while ((int)lVar2 < param_2) {
    iVar1 = *(int *)((long)param_1 + lVar2 * 4);
    if (param_3 < iVar1) {
      local_14 = local_14 + (iVar1 ^ 0x13);
    }
    lVar2 = lVar2 + 1;
  }
  return local_14;
}
""".strip()
        ref_code = """
int func0(const int *arr, int n, int thresh) {
    int sum = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] > thresh) sum += (arr[i] ^ 0x13);
    }
    return sum;
}
""".strip()

    res = clean_and_verify_function(
        gh_code,
        model=args.model,
        base_url=args.base_url,
        target_signature="int func0(const int *arr, int n, int thresh)" if not args.ghidra_file else None,
        ref_code_for_oracle=ref_code,
        cegar_turns=args.cegar_turns,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "diff"}, indent=2))
    print("\n--- UNIFIED DIFF ---\n" + res["diff"])


if __name__ == "__main__":
    main()

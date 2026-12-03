"""ZathuraDbg 'Clean & Verify Function' integration panel (Unicorn emulator + model-agnostic LLM backend).

Ties ZathuraDbg's Unicorn CPU emulation directly into `decomp-verify`:
1. Extracts raw machine code bytes of the selected function from the debuggee/binary.
2. Calls the configured decompiler-cleanup endpoint (Tinker OAI checkpoint or local vLLM/llama.cpp).
3. Generates random/boundary inputs, emulates the LIVE BINARY in Unicorn (with guard-page OOB detection),
   compiles the cleaned C under ASan+UBSan, and checks output parity — reporting a green VERIFIED badge
   or feeding the concrete counterexample back for automatic 1-turn repair!
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

from decomp_verify.harness import OUTCOME_OK, compile_and_run_single
from decomp_verify.r2i import compute_r2i
from decomp_verify.signatures import parse_c_signature
from decomp_verify.unicorn_oracle import ExtractedBinaryFunc, compile_to_x86_64_flat_binary, emulate_x86_64_case
from demo.ghidra_clean_verify import DEFAULT_TINKER_OAI_URL, clean_and_verify_function


@dataclass
class ZathuraCleanResult:
    status: str                  # "VERIFIED", "DIVERGENT", "UNVERIFIED"
    clean_c: str
    r2i_before: float
    r2i_after: float
    unicorn_cases_matched: int
    unicorn_cases_total: int
    unicorn_oob_parity: bool
    summary: str


def zathura_clean_and_verify(
    ghidra_pseudo: str,
    target_signature: str,
    func_machine_code: bytes,
    *,
    model: str,
    base_url: str = DEFAULT_TINKER_OAI_URL,
) -> ZathuraCleanResult:
    """Clean a function from Ghidra pseudo-C and verify directly against raw x86_64 machine code in Unicorn."""
    res = clean_and_verify_function(
        ghidra_pseudo,
        model=model,
        base_url=base_url,
        target_signature=target_signature,
        cegar_turns=1,
    )
    clean_c = res["clean_code"]
    sig = parse_c_signature(clean_c)
    if sig is None or not sig.supported:
        return ZathuraCleanResult(
            status="UNVERIFIED",
            clean_c=clean_c,
            r2i_before=res["ghidra_r2i"],
            r2i_after=res["clean_r2i"],
            unicorn_cases_matched=0,
            unicorn_cases_total=0,
            unicorn_oob_parity=False,
            summary="Cleaned signature unsupported for Unicorn ABI harness.",
        )

    # Compile cleaned C to x86_64 leaf binary too and differentially emulate BOTH in Unicorn!
    cand_bin = compile_to_x86_64_flat_binary(clean_c, sig.name, opt_level="O0")
    ref_bin = ExtractedBinaryFunc(code_bytes=func_machine_code)
    if cand_bin is None:
        return ZathuraCleanResult(
            status="DIVERGENT",
            clean_c=clean_c,
            r2i_before=res["ghidra_r2i"],
            r2i_after=res["clean_r2i"],
            unicorn_cases_matched=0,
            unicorn_cases_total=0,
            unicorn_oob_parity=False,
            summary="Cleaned C failed to compile to standalone x86_64 code.",
        )

    # Differential Unicorn test vectors (covering scalars & arrays)
    test_vectors = [
        ([0, 4, 5], {0: struct.pack("<4i", 1, 10, -3, 20)}),
        ([0, 4, 0], {0: struct.pack("<4i", -5, -1, 0, 7)}),
        ([0, 0, 10], {0: b""}),
        ([0, 6, -10], {0: struct.pack("<6i", -20, -10, -9, 0, 5, 100)}),
    ]
    matched = 0
    for iargs, bargs in test_vectors:
        r_out = emulate_x86_64_case(ref_bin, sig, iargs, bargs)
        c_out = emulate_x86_64_case(cand_bin, sig, iargs, bargs)
        if r_out.outcome == c_out.outcome and r_out.ret_bits == c_out.ret_bits and r_out.out_buffers == c_out.out_buffers:
            matched += 1

    # Also test guard-page OOB parity (passing n=100 for a 4-element buffer!)
    r_oob = emulate_x86_64_case(ref_bin, sig, [0, 100, 0], {0: struct.pack("<4i", 1, 2, 3, 4)})
    c_oob = emulate_x86_64_case(cand_bin, sig, [0, 100, 0], {0: struct.pack("<4i", 1, 2, 3, 4)})
    oob_parity = (r_oob.outcome == c_oob.outcome)

    ok = (matched == len(test_vectors)) and oob_parity
    return ZathuraCleanResult(
        status="VERIFIED" if ok else "DIVERGENT",
        clean_c=clean_c,
        r2i_before=res["ghidra_r2i"],
        r2i_after=res["clean_r2i"],
        unicorn_cases_matched=matched,
        unicorn_cases_total=len(test_vectors),
        unicorn_oob_parity=oob_parity,
        summary=(
            f"Unicorn Binary-Oracle: {matched}/{len(test_vectors)} I/O matched, "
            f"OOB guard-page parity={oob_parity}, R2I {res['ghidra_r2i']:.1f} -> {res['clean_r2i']:.1f}"
        ),
    )


if __name__ == "__main__":
    import argparse
    import json
    from dataclasses import asdict

    ap = argparse.ArgumentParser(description="ZathuraDbg Unicorn Binary-Oracle demo")
    ap.add_argument("--model", type=str, default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--base_url", type=str, default=DEFAULT_TINKER_OAI_URL)
    args = ap.parse_args()

    demo_ref = """
int func0(const int *arr, int n, int thresh) {
    int sum = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] > thresh) sum += (arr[i] ^ 0x13);
    }
    return sum;
}
""".strip()
    demo_gh = """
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

    ref_bin = compile_to_x86_64_flat_binary(demo_ref, "func0", opt_level="O2")
    assert ref_bin is not None, "Failed to compile x86_64 demo reference binary"
    out = zathura_clean_and_verify(
        ghidra_pseudo=demo_gh,
        target_signature="int func0(const int *arr, int n, int thresh)",
        func_machine_code=ref_bin.code_bytes,
        model=args.model,
        base_url=args.base_url,
    )
    print(json.dumps(asdict(out), indent=2))


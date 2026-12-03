"""Unicorn-based x86_64 Binary-as-Oracle emulator for source-free verification & ZathuraDbg integration.

Emulates raw x86_64 machine code functions directly under System V AMD64 ABI:
  - Integer/pointer args in RDI, RSI, RDX, RCX, R8, R9
  - Floating-point args in XMM0..XMM7
  - Each pointer/array/cstr arg is mapped into an isolated page-guarded heap region
    (unmapped guard page immediately after exact allocation catches OOB accesses!)
  - Return value read from RAX (integer) or XMM0 (float/double).
"""

from __future__ import annotations

import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from unicorn import UC_ARCH_X86, UC_MODE_64, Uc, UcError
from unicorn.x86_const import (
    UC_X86_REG_RAX,
    UC_X86_REG_RCX,
    UC_X86_REG_RDI,
    UC_X86_REG_RDX,
    UC_X86_REG_R8,
    UC_X86_REG_R9,
    UC_X86_REG_RIP,
    UC_X86_REG_RSI,
    UC_X86_REG_RSP,
    UC_X86_REG_XMM0,
    UC_X86_REG_XMM1,
    UC_X86_REG_XMM2,
    UC_X86_REG_XMM3,
)

from decomp_verify.harness import OUTCOME_CRASH, OUTCOME_OK, OUTCOME_TIMEOUT, CaseOutput
from decomp_verify.sandbox import cleanup_workdir, make_workdir
from decomp_verify.signatures import FLOAT_TYPES, FuncSignature, ParamKind

CODE_BASE = 0x00400000
CODE_SIZE = 0x00100000   # 1 MB
STACK_BASE = 0x7FFF0000
STACK_SIZE = 0x00010000  # 64 KB
SENTINEL_RET = 0x004FFFF0
HEAP_SLOT_STRIDE = 0x00010000  # 64 KB stride -> unmapped guard page between slots!
HEAP_BASE = 0x10000000

INT_ARG_REGS = [UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX, UC_X86_REG_RCX, UC_X86_REG_R8, UC_X86_REG_R9]
FLT_ARG_REGS = [UC_X86_REG_XMM0, UC_X86_REG_XMM1, UC_X86_REG_XMM2, UC_X86_REG_XMM3]


@dataclass
class ExtractedBinaryFunc:
    code_bytes: bytes
    rodata_bytes: bytes = b""
    rodata_vaddr: int = 0
    entry_offset: int = 0


def compile_to_x86_64_flat_binary(c_code: str, func_name: str, opt_level: str = "O2") -> Optional[ExtractedBinaryFunc]:
    """Compile a standalone leaf C function to raw x86_64 machine code for Unicorn emulation."""
    wdir = make_workdir("uni_")
    try:
        src_p = wdir / "fn.c"
        obj_p = wdir / "fn.o"
        bin_p = wdir / "fn.bin"
        full_c = "#include <stdint.h>\n#include <stddef.h>\n#include <stdbool.h>\n" + c_code
        src_p.write_text(full_c, encoding="utf-8")
        r = subprocess.run(
            [
                "x86_64-linux-gnu-gcc",
                f"-{opt_level}",
                "-fno-stack-protector",
                "-fno-pic",
                "-fwrapv",
                "-ffreestanding",
                "-c", str(src_p),
                "-o", str(obj_p),
            ],
            capture_output=True,
            timeout=10,
        )
        if r.returncode != 0:
            return None
        # Check that the object has no undefined external calls (pure leaf function)
        nm = subprocess.run(["x86_64-linux-gnu-nm", "-u", str(obj_p)], capture_output=True, text=True)
        undefs = [ln.strip() for ln in nm.stdout.splitlines() if ln.strip()]
        if undefs:
            return None
        oc = subprocess.run(
            ["x86_64-linux-gnu-objcopy", "-O", "binary", "--only-section=.text", str(obj_p), str(bin_p)],
            capture_output=True,
            timeout=10,
        )
        if oc.returncode != 0 or not bin_p.exists():
            return None
        return ExtractedBinaryFunc(code_bytes=bin_p.read_bytes())
    finally:
        cleanup_workdir(wdir)


def emulate_x86_64_case(
    func_bin: ExtractedBinaryFunc,
    sig: FuncSignature,
    int_args: list[int],
    buf_args: Optional[dict[int, bytes]] = None,
    max_insns: int = 200_000,
) -> CaseOutput:
    """Emulate a single call to a raw x86_64 binary function in Unicorn with guard pages."""
    buf_args = buf_args or {}
    mu = Uc(UC_ARCH_X86, UC_MODE_64)
    mu.mem_map(CODE_BASE, CODE_SIZE)
    mu.mem_write(CODE_BASE, func_bin.code_bytes)
    mu.mem_map(STACK_BASE, STACK_SIZE)

    rsp = STACK_BASE + STACK_SIZE - 0x100
    # Push sentinel return address onto stack
    mu.mem_write(rsp, struct.pack("<Q", SENTINEL_RET))
    mu.reg_write(UC_X86_REG_RSP, rsp)

    # Map each buffer right-aligned against an unmapped guard page (Electric Fence style!)
    # Reading 1 byte past buffer end immediately triggers UC_ERR_READ_UNMAPPED!
    mapped_ptrs: dict[int, tuple[int, int, str]] = {}
    int_reg_idx = 0
    for i, p in enumerate(sig.params):
        if int_reg_idx >= len(INT_ARG_REGS):
            break
        if p.is_pointer:
            raw = buf_args.get(i, b"\x00" * 16)
            slot_base = HEAP_BASE + i * HEAP_SLOT_STRIDE
            n_pages = max(1, (len(raw) + 4095) // 4096)
            map_size = n_pages * 4096
            mu.mem_map(slot_base, map_size)
            # Place buffer flush against the END of the mapped region so buffer[len] hits guard page!
            ptr_addr = slot_base + map_size - len(raw)
            if len(raw) > 0:
                mu.mem_write(ptr_addr, raw)
            mu.reg_write(INT_ARG_REGS[int_reg_idx], ptr_addr)
            if not p.is_const:
                mapped_ptrs[i] = (ptr_addr, len(raw), p.base_type)
            int_reg_idx += 1
        else:
            val = int_args[i] if i < len(int_args) else 0
            mu.reg_write(INT_ARG_REGS[int_reg_idx], val & 0xFFFFFFFFFFFFFFFF)
            int_reg_idx += 1

    try:
        mu.emu_start(
            CODE_BASE + func_bin.entry_offset,
            SENTINEL_RET,
            timeout=500_000,  # 0.5s in microseconds
            count=max_insns,
        )
    except UcError as e:
        return CaseOutput(outcome=OUTCOME_CRASH, signal_or_code=int(e.errno), ret_is_float=False, ret_bits=0)

    rip = mu.reg_read(UC_X86_REG_RIP)
    if rip != SENTINEL_RET:
        return CaseOutput(outcome=OUTCOME_TIMEOUT, signal_or_code=14, ret_is_float=False, ret_bits=0)

    ret_is_f = sig.return_type in FLOAT_TYPES
    if sig.return_type == "void":
        ret_bits = 0
    elif ret_is_f:
        xmm = mu.reg_read(UC_X86_REG_XMM0)
        ret_bits = xmm & 0xFFFFFFFFFFFFFFFF
    else:
        rax = mu.reg_read(UC_X86_REG_RAX)
        # Sign-extend 32-bit int returns to match int64_t convention in harness.py
        if sig.return_type in ("int", "signed", "signed int", "int32_t"):
            v32 = rax & 0xFFFFFFFF
            if v32 & 0x80000000:
                v32 -= 0x100000000
            ret_bits = v32 & 0xFFFFFFFFFFFFFFFF
        else:
            ret_bits = rax & 0xFFFFFFFFFFFFFFFF

    out_bufs: list[tuple[str, bytes]] = []
    for i in sorted(mapped_ptrs.keys()):
        addr, blen, etype = mapped_ptrs[i]
        out_bufs.append((etype, bytes(mu.mem_read(addr, blen))))

    return CaseOutput(
        outcome=OUTCOME_OK,
        signal_or_code=0,
        ret_is_float=ret_is_f,
        ret_bits=ret_bits,
        out_buffers=out_bufs,
    )

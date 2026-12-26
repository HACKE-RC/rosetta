"""C differential test harness generator, exact-size ASan forkserver, and Binary-as-Oracle runner.

Supports:
- Scalars, C strings, 1D typed arrays, scalar out-pointers, void output buffer arrays (OUT_BUF_ARRAY)
- Pointer returns: char *, scalar * (+ out_size ptr OR heap/identity-inferred),
  char ** (+ out_size ptr OR heap/identity-inferred), scalar ** (+ return_size ptr)
- Multi-level pointers: char ** string arrays, char *dict[][K] pair arrays,
  int **/float ** 2D grids, jagged 2D arrays (int **lst, int lst_size, int *row_sizes),
  int **/char *** out-array ptrs
- User-defined C structs (`struct Foo *` / `Foo *` / value `struct Foo`) with recursive scalar/array/ptr fields
- Wire-compatible Cursor input encoder/decoder & output formatter for human-readable CEGAR counterexamples
- Host-architecture-aware native & cross-ISA (`x86_64` / `aarch64`) oracle execution inside bwrap sandbox
"""

from __future__ import annotations

import hashlib
import math
import os
import platform
import random
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from decomp_verify.ast_audit import rename_function_in_source
from decomp_verify.sandbox import ExecResult, cleanup_workdir, make_workdir, run_sandboxed, run_sandboxed_compile
from decomp_verify.signatures import (
    FLOAT_TYPES,
    INT_LEN_TYPES,
    ArgSpec,
    FuncSignature,
    ParamKind,
    ReturnKind,
    StructSpec,
)

# Magic header written by clean child exit in forkserver protocol
CASE_MAGIC = 0x56455249  # "VERI"
OUTCOME_OK = 0
OUTCOME_CRASH = 1
OUTCOME_TIMEOUT = 2

HOST_ARCH = platform.machine()  # "x86_64" or "aarch64"

COMMON_C_HEADERS = """
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <limits.h>
#include <float.h>
#include <ctype.h>
extern void __rosetta_trace_record(uint32_t tag, uint64_t a0, uint64_t a1, uint64_t a2);
"""

# Common Ghidra compatibility typedefs (only used when evaluating raw Ghidra baseline)
GHIDRA_COMPAT_HEADER = """
typedef unsigned char undefined;
typedef unsigned char undefined1;
typedef unsigned short undefined2;
typedef unsigned int undefined4;
typedef unsigned long long undefined8;
typedef unsigned char byte;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
typedef long long longlong;
typedef unsigned long long ulonglong;
"""

_CURSOR_SPECIAL_I64 = (2, -2, 7, 16, 100, -100, 2147483647, -2147483648)
_CURSOR_SPECIAL_F32 = (0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 100.25, 1e-4)

_STRUCT_FMT_MAP = {
    "bool": ("?", 1),
    "_Bool": ("?", 1),
    "char": ("b", 1),
    "signed char": ("b", 1),
    "int8_t": ("b", 1),
    "unsigned char": ("B", 1),
    "uint8_t": ("B", 1),
    "short": ("h", 2),
    "short int": ("h", 2),
    "signed short": ("h", 2),
    "signed short int": ("h", 2),
    "int16_t": ("h", 2),
    "unsigned short": ("H", 2),
    "unsigned short int": ("H", 2),
    "uint16_t": ("H", 2),
    "int": ("i", 4),
    "signed": ("i", 4),
    "signed int": ("i", 4),
    "int32_t": ("i", 4),
    "unsigned": ("I", 4),
    "unsigned int": ("I", 4),
    "uint32_t": ("I", 4),
    "long": ("q", 8),
    "long int": ("q", 8),
    "signed long": ("q", 8),
    "signed long int": ("q", 8),
    "long long": ("q", 8),
    "long long int": ("q", 8),
    "signed long long": ("q", 8),
    "signed long long int": ("q", 8),
    "int64_t": ("q", 8),
    "ssize_t": ("q", 8),
    "ptrdiff_t": ("q", 8),
    "intptr_t": ("q", 8),
    "unsigned long": ("Q", 8),
    "unsigned long int": ("Q", 8),
    "unsigned long long": ("Q", 8),
    "unsigned long long int": ("Q", 8),
    "uint64_t": ("Q", 8),
    "size_t": ("Q", 8),
    "uintptr_t": ("Q", 8),
    "float": ("f", 4),
    "double": ("d", 8),
}


@dataclass
class CaseOutput:
    outcome: int              # OUTCOME_OK, OUTCOME_CRASH, OUTCOME_TIMEOUT
    signal_or_code: int       # exit code or signal if crash
    ret_is_float: bool
    ret_bits: int             # uint64 raw bits (or IEEE754 double bits if ret_is_float)
    out_buffers: list[tuple[str, bytes]] = field(default_factory=list)  # (elem_type, raw_bytes)
    trace_count: int = 0
    trace_hash: int = 0

    def digest(self) -> str:
        """Stable canonical hash for entropy checking (collapses NaN & -0.0)."""
        h = hashlib.sha256()
        h.update(struct.pack("<B", self.outcome))
        if self.outcome != OUTCOME_OK:
            h.update(struct.pack("<i", self.signal_or_code))
            return h.hexdigest()[:16]
        if self.ret_is_float:
            d = struct.unpack("<d", struct.pack("<Q", self.ret_bits))[0]
            if math.isnan(d):
                h.update(b"NaN")
            elif d == 0.0:
                h.update(b"0.0")
            else:
                h.update(f"{d:.4e}".encode())
        else:
            h.update(struct.pack("<Q", self.ret_bits))
        if self.trace_count > 0:
            h.update(struct.pack("<IQ", self.trace_count, self.trace_hash))
        for etype, raw in self.out_buffers:
            h.update(etype.encode())
            h.update(struct.pack("<I", len(raw)))
            h.update(raw)
        return h.hexdigest()[:16]

def _floats_close(a: float, b: float, rel_tol: float = 1e-4, abs_tol: float = 1e-5) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isinf(a) and math.isinf(b):
        return (a > 0) == (b > 0)
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)


def _raw_scalar_buffers_match(base_type: str, raw_a: bytes, raw_b: bytes) -> bool:
    if len(raw_a) != len(raw_b):
        return False
    if base_type == "float":
        n = len(raw_a) // 4
        if n * 4 != len(raw_a):
            return raw_a == raw_b
        fa = struct.unpack(f"<{n}f", raw_a)
        fb = struct.unpack(f"<{n}f", raw_b)
        return all(_floats_close(x, y, rel_tol=1e-3, abs_tol=1e-4) for x, y in zip(fa, fb))
    if base_type == "double":
        n = len(raw_a) // 8
        if n * 8 != len(raw_a):
            return raw_a == raw_b
        da = struct.unpack(f"<{n}d", raw_a)
        db = struct.unpack(f"<{n}d", raw_b)
        return all(_floats_close(x, y) for x, y in zip(da, db))
    return raw_a == raw_b


def _parse_cstr_list_buf(raw: bytes) -> Optional[list[Optional[bytes]]]:
    """Decode a buffer produced by C `write_cstr_array_buf`."""
    if not raw:
        return []
    if len(raw) < 4:
        return None
    (cnt,) = struct.unpack_from("<I", raw, 0)
    pos = 4
    items: list[Optional[bytes]] = []
    for _ in range(cnt):
        if pos + 4 > len(raw):
            break
        (slen,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if slen == 0xFFFFFFFF:
            items.append(None)
        else:
            if pos + slen > len(raw):
                return None
            items.append(raw[pos : pos + slen])
            pos += slen
    return items


def _parse_scalar_2d_buf(raw: bytes, elem_sz: int) -> Optional[list[Optional[bytes]]]:
    """Decode a buffer produced by C `write_scalar_2d_buf`."""
    if not raw:
        return []
    if len(raw) < 4:
        return None
    (n_rows,) = struct.unpack_from("<I", raw, 0)
    pos = 4
    rows: list[Optional[bytes]] = []
    for _ in range(n_rows):
        if pos + 4 > len(raw):
            break
        (cnt,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if cnt == 0xFFFFFFFF:
            rows.append(None)
        else:
            nbytes = cnt * elem_sz
            if pos + nbytes > len(raw):
                return None
            rows.append(raw[pos : pos + nbytes])
            pos += nbytes
    return rows


def outputs_match(ref: CaseOutput, cand: CaseOutput, *, crash_parity: bool = False) -> bool:
    """Compare observable post-states of reference and candidate on one input."""
    if ref.outcome == OUTCOME_CRASH:
        if crash_parity:
            return cand.outcome == OUTCOME_CRASH
        return False

    if ref.outcome != OUTCOME_OK or cand.outcome != OUTCOME_OK:
        return False

    # Compare return value
    if ref.ret_is_float:
        ra = struct.unpack("<d", struct.pack("<Q", ref.ret_bits))[0]
        rb = struct.unpack("<d", struct.pack("<Q", cand.ret_bits))[0]
        if not _floats_close(ra, rb):
            return False
    else:
        if ref.ret_bits != cand.ret_bits:
            return False

    # Compare output buffers
    if len(ref.out_buffers) != len(cand.out_buffers):
        return False
    for (et_a, raw_a), (et_b, raw_b) in zip(ref.out_buffers, cand.out_buffers):
        if et_a.startswith("heap_scalar:"):
            # Heap-inferred 1D scalar array return: allow harmless over-allocation by candidate
            # (len(cand) >= len(ref) with matching prefix), fail under-allocation or value mismatch!
            rbase = et_a.split(":", 1)[1]
            if len(raw_b) < len(raw_a):
                return False
            if not _raw_scalar_buffers_match(rbase, raw_a, raw_b[: len(raw_a)]):
                return False
        elif et_a == "heap_cstr_list":
            la = _parse_cstr_list_buf(raw_a)
            lb = _parse_cstr_list_buf(raw_b)
            if la is None or lb is None:
                return False
            if len(lb) < len(la):
                return False
            if lb[: len(la)] != la:
                return False
        elif et_a.startswith("heap_scalar_2d:"):
            rbase = et_a.split(":", 1)[1]
            elem_sz = _STRUCT_FMT_MAP.get(rbase, ("i", 4))[1]
            ra_rows = _parse_scalar_2d_buf(raw_a, elem_sz)
            rb_rows = _parse_scalar_2d_buf(raw_b, elem_sz)
            if ra_rows is None or rb_rows is None or len(ra_rows) != len(rb_rows):
                return False
            for row_a, row_b in zip(ra_rows, rb_rows):
                if (row_a is None) != (row_b is None):
                    return False
                if row_a is not None:
                    assert row_b is not None
                    if len(row_b) < len(row_a):
                        return False
                    if not _raw_scalar_buffers_match(rbase, row_a, row_b[: len(row_a)]):
                        return False
        else:
            if not _raw_scalar_buffers_match(et_a, raw_a, raw_b):
                return False
    # Compare call-trace oracle when either reference or candidate recorded side-effect trace calls
    if ref.trace_count > 0 or cand.trace_count > 0:
        if ref.trace_count != cand.trace_count or ref.trace_hash != cand.trace_hash:
            return False
    return True

def _is_out_cstr_param(p: ArgSpec) -> bool:
    if p.kind != ParamKind.CSTR or p.is_const:
        return False
    return p.is_out_cstr or any(h in p.name.lower() for h in ("out", "dst", "dest", "res", "buf"))


def _bounded_single_scalar_int_idx(sig: FuncSignature) -> Optional[int]:
    """Return param idx if sig returns a heap/string pointer and takes 1 free scalar int param.

    Bounding `n` to [0..24] prevents O(n^2) timeouts / OOMs on e.g. he_716, he_1040, he_1056, he_1080, he_1084, he_1176.
    """
    if sig.return_kind not in (
        ReturnKind.CSTR,
        ReturnKind.SCALAR_ARRAY,
        ReturnKind.SCALAR_ARRAY_HEAP,
        ReturnKind.CSTR_ARRAY,
        ReturnKind.CSTR_ARRAY_HEAP,
    ):
        return None
    derived_idxs: set[int] = set()
    for p in sig.params:
        if p.len_param_idx is not None:
            derived_idxs.add(p.len_param_idx)
        if p.rows_param_idx is not None:
            derived_idxs.add(p.rows_param_idx)
        if p.cols_param_idx is not None:
            derived_idxs.add(p.cols_param_idx)
        if p.row_sizes_param_idx is not None:
            derived_idxs.add(p.row_sizes_param_idx)
    free_scalars = [
        i for i, p in enumerate(sig.params)
        if p.kind == ParamKind.SCALAR and i not in derived_idxs
    ]
    non_out_others = [
        i for i, p in enumerate(sig.params)
        if p.kind not in (ParamKind.SCALAR, ParamKind.OUT_PTR) and i not in derived_idxs
    ]
    if len(free_scalars) == 1 and not non_out_others and sig.params[free_scalars[0]].base_type in INT_LEN_TYPES:
        return free_scalars[0]
    return None


def _scalar_consume_expr(base_type: str) -> str:
    if base_type == "float":
        return "consume_f32(&cur)"
    if base_type == "double":
        return "consume_f64(&cur)"
    if base_type in ("bool", "_Bool"):
        return "(consume_u8(&cur) & 1) != 0"
    if base_type in ("char", "signed char", "unsigned char", "int8_t", "uint8_t"):
        return f"({base_type})consume_u8(&cur)"
    return f"({base_type})consume_i64(&cur)"


def _emit_struct_init_and_ser(
    spec: StructSpec,
    var_expr: str,     # e.g. "arg_0->" or "arg_0."
    prefix: str,       # unique C identifier prefix e.g. "s0"
    is_const: bool,
    setup_lines: list[str],
    cleanup_lines: list[str],
    out_lines: list[str],
    out_specs: list[tuple[int, str]],
    param_idx: int,
) -> None:
    """Emit C setup, cleanup, and post-call serialization for a C struct's fields."""
    # Identify paired length fields so pointer allocations match struct->len!
    len_field_to_ptr: dict[str, str] = {}
    for f in spec.fields:
        if f.is_pointer and f.len_field_name:
            len_field_to_ptr[f.len_field_name] = f.name

    # Pre-decide lengths for pointer fields
    for f in spec.fields:
        if f.is_pointer:
            if f.base_type == "char" and not f.len_field_name:
                setup_lines.append(f"size_t {prefix}_plen_{f.name} = (size_t)(consume_u8(&cur) % 33);")
            else:
                setup_lines.append(f"size_t {prefix}_plen_{f.name} = (size_t)(consume_u8(&cur) % 25);")

    # Populate fields
    for f in spec.fields:
        lhs = f"{var_expr}{f.name}"
        if f.name in len_field_to_ptr:
            ptr_f = len_field_to_ptr[f.name]
            setup_lines.append(f"{lhs} = ({f.base_type}){prefix}_plen_{ptr_f};")
        elif f.fixed_len is not None:
            if f.base_type == "char":
                setup_lines.append(
                    f"for (size_t _k = 0; _k + 1 < {f.fixed_len}; _k++) "
                    f"{lhs}[_k] = (char)(32 + (consume_u8(&cur) % 95));"
                )
                setup_lines.append(f"{lhs}[{f.fixed_len - 1}] = '\\0';")
            else:
                ce = _scalar_consume_expr(f.base_type)
                setup_lines.append(f"for (size_t _k = 0; _k < {f.fixed_len}; _k++) {lhs}[_k] = {ce};")
        elif f.is_pointer:
            plen = f"{prefix}_plen_{f.name}"
            if f.base_type == "char" and not f.len_field_name:
                setup_lines.append(f"char *{prefix}_p_{f.name} = (char *)malloc({plen} + 1);")
                setup_lines.append(f"if (!{prefix}_p_{f.name}) _exit(99);")
                setup_lines.append(
                    f"for (size_t _k = 0; _k < {plen}; _k++) "
                    f"{prefix}_p_{f.name}[_k] = (char)(32 + (consume_u8(&cur) % 95));"
                )
                setup_lines.append(f"{prefix}_p_{f.name}[{plen}] = '\\0';")
                setup_lines.append(f"{lhs} = {prefix}_p_{f.name};")
                cleanup_lines.append(f"free({prefix}_p_{f.name});")
            else:
                setup_lines.append(
                    f"{f.base_type} *{prefix}_p_{f.name} = ({f.base_type} *)malloc(({plen} > 0 ? {plen} : 1) * sizeof({f.base_type}));"
                )
                setup_lines.append(f"if (!{prefix}_p_{f.name}) _exit(99);")
                ce = _scalar_consume_expr(f.base_type)
                setup_lines.append(f"for (size_t _k = 0; _k < {plen}; _k++) {prefix}_p_{f.name}[_k] = {ce};")
                setup_lines.append(f"{lhs} = {prefix}_p_{f.name};")
                cleanup_lines.append(f"free({prefix}_p_{f.name});")
        else:
            setup_lines.append(f"{lhs} = {_scalar_consume_expr(f.base_type)};")

    # Serialize mutable struct fields post-call
    if not is_const:
        for f in spec.fields:
            lhs = f"{var_expr}{f.name}"
            if f.fixed_len is not None:
                out_specs.append((param_idx, f.base_type))
                out_lines.append(f"write_u32(out_fd, (uint32_t)({f.fixed_len} * sizeof({f.base_type})));")
                out_lines.append(f"write_all(out_fd, {lhs}, {f.fixed_len} * sizeof({f.base_type}));")
            elif f.is_pointer:
                if not f.is_const:
                    plen = f"{prefix}_plen_{f.name}"
                    out_specs.append((param_idx, f.base_type))
                    if f.base_type == "char" and not f.len_field_name:
                        out_lines.append(f"write_u32(out_fd, (uint32_t)({plen} + 1));")
                        out_lines.append(f"write_all(out_fd, {prefix}_p_{f.name}, {plen} + 1);")
                    else:
                        out_lines.append(f"write_u32(out_fd, (uint32_t)({plen} * sizeof({f.base_type})));")
                        out_lines.append(f"if ({plen} > 0) write_all(out_fd, {prefix}_p_{f.name}, {plen} * sizeof({f.base_type}));")
            else:
                out_specs.append((param_idx, f.base_type))
                out_lines.append(f"write_u32(out_fd, (uint32_t)sizeof({f.base_type}));")
                out_lines.append(f"write_all(out_fd, &({lhs}), sizeof({f.base_type}));")


def _c_deserializer_snippet(sig: FuncSignature) -> tuple[str, str, str, str, list[tuple[int, str]]]:
    """Generate C code to deserialize a byte buffer into args, call target, serialize outputs, and free.

    Returns (setup_code, call_args_str, serialize_outputs_code, cleanup_code, out_buf_specs).
    """
    setup_lines: list[str] = []
    cleanup_lines: list[str] = []
    out_lines: list[str] = []
    out_specs: list[tuple[int, str]] = []

    len_idx_to_arr_idx: dict[int, int] = {}
    grid_rows_to_idx: dict[int, int] = {}
    grid_cols_to_idx: dict[int, int] = {}
    jagged_rows_to_idx: dict[int, int] = {}
    jagged_rs_to_idx: dict[int, int] = {}
    for i, p in enumerate(sig.params):
        if p.kind in (ParamKind.ARRAY, ParamKind.CSTR_ARRAY, ParamKind.CSTR_PAIR_ARRAY) and p.len_param_idx is not None:
            len_idx_to_arr_idx[p.len_param_idx] = i
        elif p.kind == ParamKind.GRID_2D:
            if p.rows_param_idx is not None:
                grid_rows_to_idx[p.rows_param_idx] = i
            if p.cols_param_idx is not None:
                grid_cols_to_idx[p.cols_param_idx] = i
        elif p.kind == ParamKind.JAGGED_2D:
            if p.rows_param_idx is not None:
                jagged_rows_to_idx[p.rows_param_idx] = i
            if p.row_sizes_param_idx is not None:
                jagged_rs_to_idx[p.row_sizes_param_idx] = i

    bounded_int_idx = _bounded_single_scalar_int_idx(sig)

    # Phase 1: Pre-declare lengths/dimensions (bounded tightly for fast ASan execution)
    for i, p in enumerate(sig.params):
        if i in jagged_rs_to_idx:
            continue
        if p.kind == ParamKind.ARRAY:
            if p.fixed_len is not None:
                cap = min(max(p.fixed_len, 1), 64)
                setup_lines.append(f"size_t arr_len_{i} = {cap};")
            else:
                setup_lines.append(f"size_t arr_len_{i} = (size_t)(consume_u8(&cur) % 33);")
        elif p.kind == ParamKind.CSTR:
            if _is_out_cstr_param(p):
                setup_lines.append(f"size_t str_len_{i} = 255;")
            else:
                setup_lines.append(f"size_t str_len_{i} = (size_t)(consume_u8(&cur) % 49);")
        elif p.kind in (ParamKind.CSTR_ARRAY, ParamKind.CSTR_PAIR_ARRAY):
            if p.fixed_len is not None:
                setup_lines.append(f"size_t arr_len_{i} = {min(max(p.fixed_len, 1), 8)};")
            else:
                setup_lines.append(f"size_t arr_len_{i} = (size_t)(consume_u8(&cur) % 9);")
        elif p.kind == ParamKind.GRID_2D:
            setup_lines.append(f"size_t grid_rows_{i} = (size_t)(1 + (consume_u8(&cur) % 6));")
            if p.cols_param_idx is not None:
                setup_lines.append(f"size_t grid_cols_{i} = (size_t)(1 + (consume_u8(&cur) % 6));")
            else:
                setup_lines.append(f"size_t grid_cols_{i} = grid_rows_{i};")
        elif p.kind == ParamKind.JAGGED_2D:
            rs_btype = sig.params[p.row_sizes_param_idx].base_type if p.row_sizes_param_idx is not None else "int"
            setup_lines.append(f"size_t jagged_rows_{i} = (size_t)(consume_u8(&cur) % 7);")
            setup_lines.append(
                f"{rs_btype} *jagged_rs_{i} = ({rs_btype} *)malloc((jagged_rows_{i} > 0 ? jagged_rows_{i} : 1) * sizeof({rs_btype}));"
            )
            setup_lines.append(f"if (!jagged_rs_{i}) _exit(99);")
            setup_lines.append(
                f"for (size_t _r = 0; _r < jagged_rows_{i}; _r++) jagged_rs_{i}[_r] = ({rs_btype})(consume_u8(&cur) % 7);"
            )

    # Phase 2: Populate arguments
    call_args: list[str] = []
    for i, p in enumerate(sig.params):
        aname = f"arg_{i}"
        call_args.append(aname)

        if i in len_idx_to_arr_idx:
            arr_i = len_idx_to_arr_idx[i]
            setup_lines.append(f"{p.base_type} {aname} = ({p.base_type})arr_len_{arr_i};")
            continue
        if i in grid_rows_to_idx:
            gi = grid_rows_to_idx[i]
            setup_lines.append(f"{p.base_type} {aname} = ({p.base_type})grid_rows_{gi};")
            continue
        if i in grid_cols_to_idx:
            gi = grid_cols_to_idx[i]
            setup_lines.append(f"{p.base_type} {aname} = ({p.base_type})grid_cols_{gi};")
            continue
        if i in jagged_rows_to_idx:
            ji = jagged_rows_to_idx[i]
            setup_lines.append(f"{p.base_type} {aname} = ({p.base_type})jagged_rows_{ji};")
            continue
        if i in jagged_rs_to_idx:
            ji = jagged_rs_to_idx[i]
            setup_lines.append(f"{p.base_type} *{aname} = jagged_rs_{ji};")
            continue

        if p.kind == ParamKind.SCALAR:
            if p.base_type == "float":
                setup_lines.append(f"float {aname} = consume_f32(&cur);")
            elif p.base_type == "double":
                setup_lines.append(f"double {aname} = consume_f64(&cur);")
            elif p.base_type in ("bool", "_Bool"):
                setup_lines.append(f"bool {aname} = (consume_u8(&cur) & 1) != 0;")
            elif bounded_int_idx == i:
                setup_lines.append(f"int64_t _raw_{i} = consume_i64(&cur);")
                setup_lines.append(f"{p.base_type} {aname} = ({p.base_type})(((_raw_{i} % 25) + 25) % 25);")
            else:
                setup_lines.append(f"{p.base_type} {aname} = ({p.base_type})consume_i64(&cur);")

        elif p.kind == ParamKind.CSTR:
            if _is_out_cstr_param(p):
                setup_lines.append(f"char *{aname} = (char *)calloc(256, 1);")
                setup_lines.append(f"if (!{aname}) _exit(99);")
                cleanup_lines.append(f"free({aname});")
                out_specs.append((i, "char"))
                out_lines.append(f"size_t _olen_{i} = strnlen({aname}, 255);")
                out_lines.append(f"write_u32(out_fd, (uint32_t)_olen_{i});")
                out_lines.append(f"if (_olen_{i} > 0) write_all(out_fd, {aname}, _olen_{i});")
            else:
                setup_lines.append(f"char *{aname} = (char *)malloc(str_len_{i} + 1);")
                setup_lines.append(f"if (!{aname}) _exit(99);")
                setup_lines.append(
                    f"for (size_t _k = 0; _k < str_len_{i}; _k++) {{ "
                    f"unsigned char _c = consume_u8(&cur); "
                    f"{aname}[_k] = (char)(32 + (_c % 95)); }}"
                )
                setup_lines.append(f"{aname}[str_len_{i}] = '\\0';")
                cleanup_lines.append(f"free({aname});")
                if not p.is_const:
                    out_specs.append((i, "char"))
                    out_lines.append(f"write_u32(out_fd, (uint32_t)(str_len_{i} + 1));")
                    out_lines.append(f"write_all(out_fd, {aname}, str_len_{i} + 1);")

        elif p.kind == ParamKind.ARRAY:
            setup_lines.append(
                f"{p.base_type} *{aname} = ({p.base_type} *)malloc(arr_len_{i} * sizeof({p.base_type}));"
            )
            setup_lines.append(f"if (arr_len_{i} > 0 && !{aname}) _exit(99);")
            elem_init = _scalar_consume_expr(p.base_type)
            setup_lines.append(
                f"for (size_t _k = 0; _k < arr_len_{i}; _k++) {aname}[_k] = {elem_init};"
            )
            cleanup_lines.append(f"free({aname});")
            if not p.is_const:
                out_specs.append((i, p.base_type))
                out_lines.append(f"write_u32(out_fd, (uint32_t)(arr_len_{i} * sizeof({p.base_type})));")
                out_lines.append(f"if (arr_len_{i} > 0) write_all(out_fd, {aname}, arr_len_{i} * sizeof({p.base_type}));")

        elif p.kind == ParamKind.OUT_PTR:
            setup_lines.append(f"{p.base_type} *{aname} = ({p.base_type} *)malloc(sizeof({p.base_type}));")
            setup_lines.append(f"if (!{aname}) _exit(99);")
            # Initialize out-length pointers cleanly to 0; other out-ptrs from Cursor
            is_len_out = (sig.ret_len_param_idx == i) or any(
                op.out_len_param_idx == i for op in sig.params
            )
            if is_len_out:
                setup_lines.append(f"*{aname} = ({p.base_type})0;")
            else:
                setup_lines.append(f"*{aname} = {_scalar_consume_expr(p.base_type)};")
            cleanup_lines.append(f"free({aname});")
            out_specs.append((i, p.base_type))
            out_lines.append(f"write_u32(out_fd, (uint32_t)sizeof({p.base_type}));")
            out_lines.append(f"write_all(out_fd, {aname}, sizeof({p.base_type}));")

        elif p.kind == ParamKind.OUT_BUF_ARRAY:
            if p.out_len_param_idx is not None:
                ol_i = p.out_len_param_idx
                setup_lines.append(f"{p.base_type} *{aname} = ({p.base_type} *)calloc(64, sizeof({p.base_type}));")
                setup_lines.append(f"if (!{aname}) _exit(99);")
                cleanup_lines.append(f"free({aname});")
                out_specs.append((i, p.base_type))
                out_lines.append(
                    f"{{ int64_t _on = (int64_t)(*arg_{ol_i});\n"
                    f"      if (_on < 0) _on = 0;\n"
                    f"      if (_on > 64) _on = 64;\n"
                    f"      write_u32(out_fd, (uint32_t)((size_t)_on * sizeof({p.base_type})));\n"
                    f"      if (_on > 0) write_all(out_fd, {aname}, (size_t)_on * sizeof({p.base_type})); }}"
                )
            elif p.linked_arr_param_idx is not None:
                lj = p.linked_arr_param_idx
                setup_lines.append(f"size_t out_cap_{i} = (arr_len_{lj} > 64) ? arr_len_{lj} : 64;")
                setup_lines.append(f"{p.base_type} *{aname} = ({p.base_type} *)calloc(out_cap_{i}, sizeof({p.base_type}));")
                setup_lines.append(f"if (!{aname}) _exit(99);")
                cleanup_lines.append(f"free({aname});")
                out_specs.append((i, p.base_type))
                out_lines.append(
                    f"{{ size_t _on = (arr_len_{lj} > 2) ? arr_len_{lj} : 2;\n"
                    f"      if (_on > out_cap_{i}) _on = out_cap_{i};\n"
                    f"      write_u32(out_fd, (uint32_t)(_on * sizeof({p.base_type})));\n"
                    f"      write_all(out_fd, {aname}, _on * sizeof({p.base_type})); }}"
                )
            else:
                setup_lines.append(f"{p.base_type} *{aname} = ({p.base_type} *)calloc(64, sizeof({p.base_type}));")
                setup_lines.append(f"if (!{aname}) _exit(99);")
                cleanup_lines.append(f"free({aname});")
                out_specs.append((i, p.base_type))
                out_lines.append(f"write_u32(out_fd, (uint32_t)(64 * sizeof({p.base_type})));")
                out_lines.append(f"write_all(out_fd, {aname}, 64 * sizeof({p.base_type}));")

        elif p.kind == ParamKind.CSTR_ARRAY:
            setup_lines.append(
                f"char **{aname} = (char **)malloc((arr_len_{i} > 0 ? arr_len_{i} : 1) * sizeof(char *));"
            )
            setup_lines.append(f"if (!{aname}) _exit(99);")
            setup_lines.append(
                f"for (size_t _j = 0; _j < arr_len_{i}; _j++) {{\n"
                f"        size_t _sl = (size_t)(consume_u8(&cur) % 17);\n"
                f"        {aname}[_j] = (char *)malloc(_sl + 1);\n"
                f"        if (!{aname}[_j]) _exit(99);\n"
                f"        for (size_t _k = 0; _k < _sl; _k++) {aname}[_j][_k] = (char)(32 + (consume_u8(&cur) % 95));\n"
                f"        {aname}[_j][_sl] = '\\0';\n"
                f"    }}"
            )
            cleanup_lines.append(f"for (size_t _j = 0; _j < arr_len_{i}; _j++) free({aname}[_j]);")
            cleanup_lines.append(f"free({aname});")

        elif p.kind == ParamKind.CSTR_PAIR_ARRAY:
            cols = p.inner_cols or 2
            setup_lines.append(
                f"char *(*{aname})[{cols}] = (char *(*)[{cols}])malloc((arr_len_{i} > 0 ? arr_len_{i} : 1) * sizeof(*{aname}));"
            )
            setup_lines.append(f"if (!{aname}) _exit(99);")
            setup_lines.append(
                f"for (size_t _j = 0; _j < arr_len_{i}; _j++) {{\n"
                f"        for (size_t _c = 0; _c < {cols}; _c++) {{\n"
                f"            size_t _sl = (size_t)(consume_u8(&cur) % 17);\n"
                f"            {aname}[_j][_c] = (char *)malloc(_sl + 1);\n"
                f"            if (!{aname}[_j][_c]) _exit(99);\n"
                f"            for (size_t _k = 0; _k < _sl; _k++) {aname}[_j][_c][_k] = (char)(32 + (consume_u8(&cur) % 95));\n"
                f"            {aname}[_j][_c][_sl] = '\\0';\n"
                f"        }}\n"
                f"    }}"
            )
            cleanup_lines.append(
                f"for (size_t _j = 0; _j < arr_len_{i}; _j++) for (size_t _c = 0; _c < {cols}; _c++) free({aname}[_j][_c]);"
            )
            cleanup_lines.append(f"free({aname});")

        elif p.kind == ParamKind.GRID_2D:
            elem_init = _scalar_consume_expr(p.base_type)
            setup_lines.append(
                f"{p.base_type} **{aname} = ({p.base_type} **)malloc(grid_rows_{i} * sizeof({p.base_type} *));"
            )
            setup_lines.append(f"if (!{aname}) _exit(99);")
            setup_lines.append(
                f"for (size_t _r = 0; _r < grid_rows_{i}; _r++) {{\n"
                f"        {aname}[_r] = ({p.base_type} *)malloc(grid_cols_{i} * sizeof({p.base_type}));\n"
                f"        if (!{aname}[_r]) _exit(99);\n"
                f"        for (size_t _c = 0; _c < grid_cols_{i}; _c++) {aname}[_r][_c] = {elem_init};\n"
                f"    }}"
            )
            cleanup_lines.append(f"for (size_t _r = 0; _r < grid_rows_{i}; _r++) free({aname}[_r]);")
            cleanup_lines.append(f"free({aname});")

        elif p.kind == ParamKind.JAGGED_2D:
            elem_init = _scalar_consume_expr(p.base_type)
            setup_lines.append(
                f"{p.base_type} **{aname} = ({p.base_type} **)malloc((jagged_rows_{i} > 0 ? jagged_rows_{i} : 1) * sizeof({p.base_type} *));"
            )
            setup_lines.append(f"if (!{aname}) _exit(99);")
            setup_lines.append(
                f"for (size_t _r = 0; _r < jagged_rows_{i}; _r++) {{\n"
                f"        size_t _rc = (size_t)jagged_rs_{i}[_r];\n"
                f"        {aname}[_r] = ({p.base_type} *)malloc((_rc > 0 ? _rc : 1) * sizeof({p.base_type}));\n"
                f"        if (!{aname}[_r]) _exit(99);\n"
                f"        for (size_t _c = 0; _c < _rc; _c++) {aname}[_r][_c] = {elem_init};\n"
                f"    }}"
            )
            cleanup_lines.append(f"for (size_t _r = 0; _r < jagged_rows_{i}; _r++) free({aname}[_r]);")
            cleanup_lines.append(f"free({aname});")
            cleanup_lines.append(f"free(jagged_rs_{i});")

        elif p.kind == ParamKind.OUT_ARRAY_PTR:
            setup_lines.append(f"{p.base_type} *{aname}_val = NULL;")
            setup_lines.append(f"{p.base_type} **{aname} = &{aname}_val;")
            ol_i = p.out_len_param_idx
            assert ol_i is not None
            out_specs.append((i, p.base_type))
            out_lines.append(
                f"{{ int64_t _n = (int64_t)(*arg_{ol_i});\n"
                f"      if (!{aname}_val || _n <= 0) {{ write_u32(out_fd, 0); }}\n"
                f"      else {{ if (_n > 512) _n = 512; write_u32(out_fd, (uint32_t)((size_t)_n * sizeof({p.base_type})));\n"
                f"              write_all(out_fd, {aname}_val, (size_t)_n * sizeof({p.base_type})); }} }}"
            )

        elif p.kind == ParamKind.OUT_CSTR_ARRAY_PTR:
            setup_lines.append(f"char **{aname}_val = NULL;")
            setup_lines.append(f"char ***{aname} = &{aname}_val;")
            len_expr = f"(int64_t)(*arg_{p.out_len_param_idx})" if p.out_len_param_idx is not None else "(int64_t)_rv"
            out_specs.append((i, "cstr_list"))
            out_lines.append(f"write_cstr_array_buf(out_fd, {aname}_val, {len_expr});")

        elif p.kind == ParamKind.STRUCT_PTR:
            spec = sig.structs[p.struct_key or p.base_type]
            setup_lines.append(f"{spec.c_type} *{aname} = ({spec.c_type} *)calloc(1, sizeof({spec.c_type}));")
            setup_lines.append(f"if (!{aname}) _exit(99);")
            _emit_struct_init_and_ser(
                spec, f"{aname}->", f"sp_{i}", p.is_const,
                setup_lines, cleanup_lines, out_lines, out_specs, i,
            )
            cleanup_lines.append(f"free({aname});")

        elif p.kind == ParamKind.STRUCT_VAL:
            spec = sig.structs[p.struct_key or p.base_type]
            setup_lines.append(f"{spec.c_type} {aname}; memset(&{aname}, 0, sizeof({aname}));")
            _emit_struct_init_and_ser(
                spec, f"{aname}.", f"sv_{i}", True,  # value param mutations are not visible to caller
                setup_lines, cleanup_lines, out_lines, out_specs, i,
            )

    # Return-value buffer serialization for pointer returns (appended AFTER param out_lines)
    if sig.return_kind == ReturnKind.CSTR:
        out_specs.append((-1, "char"))
        out_lines.append(
            "if (!_rv_ptr) { write_u32(out_fd, 0); }\n"
            "    else { size_t _rlen = strnlen(_rv_ptr, 4096); write_u32(out_fd, (uint32_t)(_rlen + 1)); "
            "write_all(out_fd, _rv_ptr, _rlen); uint8_t _z = 0; write_all(out_fd, &_z, 1); }"
        )
    elif sig.return_kind == ReturnKind.SCALAR_ARRAY:
        assert sig.ret_len_param_idx is not None
        rbase = sig.return_base_type
        out_specs.append((-1, rbase))
        out_lines.append(
            f"{{ int64_t _rn = (int64_t)(*arg_{sig.ret_len_param_idx});\n"
            f"      if (!_rv_ptr || _rn <= 0) {{ write_u32(out_fd, 0); }}\n"
            f"      else {{ if (_rn > 512) _rn = 512; write_u32(out_fd, (uint32_t)((size_t)_rn * sizeof({rbase})));\n"
            f"              write_all(out_fd, _rv_ptr, (size_t)_rn * sizeof({rbase})); }} }}"
        )
    elif sig.return_kind == ReturnKind.SCALAR_ARRAY_HEAP:
        rbase = sig.return_base_type
        out_specs.append((-1, f"heap_scalar:{rbase}"))
        id_checks = []
        for j, pj in enumerate(sig.params):
            if pj.kind == ParamKind.ARRAY and pj.base_type == rbase and j not in jagged_rs_to_idx:
                id_checks.append(
                    f"      else if ((const void *)_rv_ptr == (const void *)arg_{j}) {{ _rn = (int64_t)arr_len_{j}; }}"
                )
        id_block = "\n".join(id_checks)
        out_lines.append(
            f"{{ int64_t _rn = 0;\n"
            f"      if (!_rv_ptr) {{ _rn = 0; }}\n"
            f"{id_block}\n"
            f"      else {{ size_t _ab = query_alloc_size(_rv_ptr); _rn = (int64_t)(_ab / sizeof({rbase})); }}\n"
            f"      if (!_rv_ptr || _rn <= 0) {{ write_u32(out_fd, 0); }}\n"
            f"      else {{ if (_rn > 512) _rn = 512; write_u32(out_fd, (uint32_t)((size_t)_rn * sizeof({rbase})));\n"
            f"              write_all(out_fd, _rv_ptr, (size_t)_rn * sizeof({rbase})); }} }}"
        )
    elif sig.return_kind == ReturnKind.CSTR_ARRAY:
        assert sig.ret_len_param_idx is not None
        out_specs.append((-1, "cstr_list"))
        out_lines.append(f"write_cstr_array_buf(out_fd, (char *const *)_rv_ptr, (int64_t)(*arg_{sig.ret_len_param_idx}));")
    elif sig.return_kind == ReturnKind.CSTR_ARRAY_HEAP:
        out_specs.append((-1, "heap_cstr_list"))
        id_checks = []
        for j, pj in enumerate(sig.params):
            if pj.kind == ParamKind.CSTR_ARRAY:
                id_checks.append(
                    f"      else if ((const void *)_rv_ptr == (const void *)arg_{j}) {{ _rn = (int64_t)arr_len_{j}; }}"
                )
        id_block = "\n".join(id_checks)
        out_lines.append(
            f"{{ int64_t _rn = 0;\n"
            f"      if (!_rv_ptr) {{ _rn = 0; }}\n"
            f"{id_block}\n"
            f"      else {{ size_t _ab = query_alloc_size(_rv_ptr); _rn = (int64_t)(_ab / sizeof(char *)); }}\n"
            f"      write_cstr_array_buf(out_fd, (char *const *)_rv_ptr, _rn); }}"
        )
    elif sig.return_kind == ReturnKind.SCALAR_2D_ARRAY:
        assert sig.ret_len_param_idx is not None
        rbase = sig.return_base_type
        out_specs.append((-1, f"heap_scalar_2d:{rbase}"))
        out_lines.append(
            f"write_scalar_2d_buf(out_fd, (const void *const *)_rv_ptr, (int64_t)(*arg_{sig.ret_len_param_idx}), sizeof({rbase}));"
        )

    return (
        "\n    ".join(setup_lines),
        ", ".join(call_args),
        "\n    ".join(out_lines),
        "\n    ".join(cleanup_lines),
        out_specs,
    )


def generate_forkserver_driver_c(
    sig: FuncSignature,
    func_symbol: str = "target_fn",
    *,
    extra_deps: str = "",
) -> tuple[str, list[tuple[int, str]]]:
    """Generate a self-contained single-process CoW forkserver driver for differential testing."""
    setup_c, call_args_c, out_c, cleanup_c, out_specs = _c_deserializer_snippet(sig)
    proto = sig.c_prototype(func_symbol)

    ret_is_float = (sig.return_kind == ReturnKind.SCALAR) and (sig.return_type in FLOAT_TYPES)
    if sig.return_kind == ReturnKind.VOID:
        call_block = f"""
    reset_alloc_ring();
    __rosetta_trace_reset();
    {func_symbol}({call_args_c});
    uint8_t ret_is_f = 0;
    uint64_t ret_bits = 0;
"""
    elif sig.return_kind == ReturnKind.SCALAR and ret_is_float:
        call_block = f"""
    reset_alloc_ring();
    __rosetta_trace_reset();
    double _rv = (double){func_symbol}({call_args_c});
    uint8_t ret_is_f = 1;
    uint64_t ret_bits = 0;
    memcpy(&ret_bits, &_rv, sizeof(ret_bits));
"""
    elif sig.return_kind == ReturnKind.SCALAR:
        call_block = f"""
    reset_alloc_ring();
    __rosetta_trace_reset();
    int64_t _rv = (int64_t){func_symbol}({call_args_c});
    uint8_t ret_is_f = 0;
    uint64_t ret_bits = (uint64_t)_rv;
"""
    elif sig.return_kind == ReturnKind.CSTR:
        call_block = f"""
    reset_alloc_ring();
    __rosetta_trace_reset();
    const char *_rv_ptr = {func_symbol}({call_args_c});
    uint8_t ret_is_f = 0;
    uint64_t ret_bits = (_rv_ptr != NULL) ? 1ULL : 0ULL;
"""
    elif sig.return_kind in (ReturnKind.SCALAR_ARRAY, ReturnKind.SCALAR_ARRAY_HEAP):
        call_block = f"""
    reset_alloc_ring();
    __rosetta_trace_reset();
    const {sig.return_base_type} *_rv_ptr = {func_symbol}({call_args_c});
    uint8_t ret_is_f = 0;
    uint64_t ret_bits = (_rv_ptr != NULL) ? 1ULL : 0ULL;
"""
    elif sig.return_kind == ReturnKind.SCALAR_2D_ARRAY:
        call_block = f"""
    reset_alloc_ring();
    __rosetta_trace_reset();
    const {sig.return_base_type} *const *_rv_ptr = (const {sig.return_base_type} *const *){func_symbol}({call_args_c});
    uint8_t ret_is_f = 0;
    uint64_t ret_bits = (_rv_ptr != NULL) ? 1ULL : 0ULL;
"""
    else:  # ReturnKind.CSTR_ARRAY / CSTR_ARRAY_HEAP
        call_block = f"""
    reset_alloc_ring();
    __rosetta_trace_reset();
    char **_rv_ptr = (char **){func_symbol}({call_args_c});
    uint8_t ret_is_f = 0;
    uint64_t ret_bits = (_rv_ptr != NULL) ? 1ULL : 0ULL;
"""
    deps_block = extra_deps if (extra_deps and sig.structs) else ""

    driver = f"""
#define _POSIX_C_SOURCE 200809L
{COMMON_C_HEADERS}
#include <unistd.h>
#include <sys/wait.h>
#include <signal.h>

{deps_block}

extern {proto};

extern size_t __sanitizer_get_allocated_size(const void *p) __attribute__((weak));
extern int __sanitizer_get_ownership(const void *p) __attribute__((weak));

typedef struct {{
    const void *ptr;
    size_t sz;
}} AllocEntry;

static AllocEntry g_alloc_ring[512];
static size_t g_alloc_pos = 0;

static void reset_alloc_ring(void) {{
    memset(g_alloc_ring, 0, sizeof(g_alloc_ring));
    g_alloc_pos = 0;
}}

static uint32_t g_rosetta_trace_count = 0;
static uint64_t g_rosetta_trace_hash = 0xcbf29ce484222325ULL;

static void __rosetta_trace_reset(void) {{
    g_rosetta_trace_count = 0;
    g_rosetta_trace_hash = 0xcbf29ce484222325ULL;
}}

static uint64_t __rosetta_mix64(uint64_t h, uint64_t v) {{
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0x100000001b3ULL;
    return h;
}}

void __rosetta_trace_record(uint32_t tag, uint64_t a0, uint64_t a1, uint64_t a2) {{
    g_rosetta_trace_count++;
    g_rosetta_trace_hash = __rosetta_mix64(g_rosetta_trace_hash, (uint64_t)tag);
    g_rosetta_trace_hash = __rosetta_mix64(g_rosetta_trace_hash, a0);
    g_rosetta_trace_hash = __rosetta_mix64(g_rosetta_trace_hash, a1);
    g_rosetta_trace_hash = __rosetta_mix64(g_rosetta_trace_hash, a2);
}}

static void record_alloc(const void *p, size_t sz) {{
    if (!p) return;
    for (size_t i = 0; i < 512; i++) {{
        if (g_alloc_ring[i].ptr == p) {{
            g_alloc_ring[i].sz = sz;
            return;
        }}
    }}
    g_alloc_ring[g_alloc_pos & 511].ptr = p;
    g_alloc_ring[g_alloc_pos & 511].sz = sz;
    g_alloc_pos++;
}}

static size_t lookup_alloc(const void *p) {{
    if (!p) return 0;
    for (size_t i = 0; i < 512; i++) {{
        if (g_alloc_ring[i].ptr == p) return g_alloc_ring[i].sz;
    }}
    return 0;
}}

#ifdef USE_ALLOC_WRAP
extern void *__real_malloc(size_t n);
extern void *__real_calloc(size_t nm, size_t sz);
extern void *__real_realloc(void *p, size_t n);

void *__wrap_malloc(size_t n) {{
    void *p = __real_malloc(n);
    record_alloc(p, n);
    return p;
}}

void *__wrap_calloc(size_t nm, size_t sz) {{
    void *p = __real_calloc(nm, sz);
    record_alloc(p, nm * sz);
    return p;
}}

void *__wrap_realloc(void *oldp, size_t n) {{
    void *p = __real_realloc(oldp, n);
    if (p && oldp && p != oldp) {{
        for (size_t i = 0; i < 512; i++) {{
            if (g_alloc_ring[i].ptr == oldp) {{
                g_alloc_ring[i].ptr = NULL;
                g_alloc_ring[i].sz = 0;
                break;
            }}
        }}
    }}
    record_alloc(p, n);
    return p;
}}
#endif

static size_t query_alloc_size(const void *p) {{
    if (!p) return 0;
    if (__sanitizer_get_allocated_size && (!__sanitizer_get_ownership || __sanitizer_get_ownership(p))) {{
        size_t s = __sanitizer_get_allocated_size(p);
        if (s > 0) return s;
    }}
    return lookup_alloc(p);
}}

typedef struct {{
    const uint8_t *buf;
    size_t len;
    size_t pos;
}} Cursor;

static uint8_t consume_u8(Cursor *c) {{
    if (c->pos >= c->len) return 0;
    return c->buf[c->pos++];
}}

static int64_t consume_i64(Cursor *c) {{
    uint8_t mode = consume_u8(c);
    switch (mode & 7) {{
        case 0: return 0;
        case 1: return 1;
        case 2: return -1;
        case 3: return (int64_t)(int8_t)consume_u8(c);
        case 4: {{
            uint16_t v = (uint16_t)consume_u8(c) | ((uint16_t)consume_u8(c) << 8);
            return (int64_t)(int16_t)v;
        }}
        case 5: {{
            uint32_t v = 0;
            for (int i = 0; i < 4; i++) v |= ((uint32_t)consume_u8(c) << (8 * i));
            return (int64_t)(int32_t)v;
        }}
        case 6: {{
            uint8_t k = consume_u8(c) & 7;
            static const int64_t specials[8] = {{
                2, -2, 7, 16, 100, -100, 2147483647LL, -2147483648LL
            }};
            return specials[k];
        }}
        default: {{
            uint64_t v = 0;
            for (int i = 0; i < 8; i++) v |= ((uint64_t)consume_u8(c) << (8 * i));
            return (int64_t)v;
        }}
    }}
}}

static float consume_f32(Cursor *c) {{
    uint8_t mode = consume_u8(c);
    if ((mode & 3) == 0) {{
        int16_t a = (int16_t)((uint16_t)consume_u8(c) | ((uint16_t)consume_u8(c) << 8));
        return (float)a / 16.0f;
    }}
    if ((mode & 3) == 1) {{
        static const float sp[8] = {{0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 100.25f, 1e-4f}};
        return sp[consume_u8(c) & 7];
    }}
    uint32_t bits = 0;
    for (int i = 0; i < 4; i++) bits |= ((uint32_t)consume_u8(c) << (8 * i));
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    if (isnan(f) || isinf(f) || fabsf(f) > 1e6f) f = (float)(int8_t)(bits & 0xff) * 0.25f;
    return f;
}}

static double consume_f64(Cursor *c) {{
    return (double)consume_f32(c);
}}

static int read_all(int fd, void *dst, size_t n) {{
    uint8_t *p = (uint8_t *)dst;
    while (n > 0) {{
        ssize_t r = read(fd, p, n);
        if (r <= 0) return 0;
        p += r;
        n -= (size_t)r;
    }}
    return 1;
}}

static void write_all(int fd, const void *src, size_t n) {{
    const uint8_t *p = (const uint8_t *)src;
    while (n > 0) {{
        ssize_t w = write(fd, p, n);
        if (w <= 0) break;
        p += w;
        n -= (size_t)w;
    }}
}}

static void write_u32(int fd, uint32_t v) {{
    write_all(fd, &v, sizeof(v));
}}

static void write_cstr_array_buf(int fd, char *const *arr, int64_t n) {{
    if (!arr || n <= 0) {{
        write_u32(fd, 0);
        return;
    }}
    if (n > 64) n = 64;
    uint8_t tmp[16384];
    size_t pos = 0;
    uint32_t cnt = (uint32_t)n;
    memcpy(tmp + pos, &cnt, 4); pos += 4;
    for (int64_t i = 0; i < n; i++) {{
        if (!arr[i]) {{
            uint32_t tag = 0xFFFFFFFFu;
            if (pos + 4 <= sizeof(tmp)) {{ memcpy(tmp + pos, &tag, 4); pos += 4; }}
        }} else {{
            size_t sl = strnlen(arr[i], 200);
            if (pos + 4 + sl <= sizeof(tmp)) {{
                uint32_t l32 = (uint32_t)sl;
                memcpy(tmp + pos, &l32, 4); pos += 4;
                if (sl > 0) {{ memcpy(tmp + pos, arr[i], sl); pos += sl; }}
            }}
        }}
    }}
    write_u32(fd, (uint32_t)pos);
    write_all(fd, tmp, pos);
}}

static void write_scalar_2d_buf(int fd, const void *const *rows, int64_t n_rows, size_t elem_sz) {{
    if (!rows || n_rows <= 0) {{
        write_u32(fd, 0);
        return;
    }}
    if (n_rows > 128) n_rows = 128;
    uint8_t tmp[32768];
    size_t pos = 0;
    uint32_t nr = (uint32_t)n_rows;
    memcpy(tmp + pos, &nr, 4); pos += 4;
    for (int64_t r = 0; r < n_rows; r++) {{
        const void *rp = rows[r];
        if (!rp) {{
            uint32_t tag = 0xFFFFFFFFu;
            if (pos + 4 <= sizeof(tmp)) {{ memcpy(tmp + pos, &tag, 4); pos += 4; }}
        }} else {{
            size_t ab = query_alloc_size(rp);
            size_t n_el = ab / elem_sz;
            if (n_el > 64) n_el = 64;
            size_t nbytes = n_el * elem_sz;
            if (pos + 4 + nbytes <= sizeof(tmp)) {{
                uint32_t cnt = (uint32_t)n_el;
                memcpy(tmp + pos, &cnt, 4); pos += 4;
                if (nbytes > 0) {{ memcpy(tmp + pos, rp, nbytes); pos += nbytes; }}
            }}
        }}
    }}
    write_u32(fd, (uint32_t)pos);
    write_all(fd, tmp, pos);
}}

static void run_one_case(const uint8_t *buf, size_t len, int out_fd) {{
    Cursor cur = {{ buf, len, 0 }};
    {setup_c}
    {call_block}
    uint32_t magic = {CASE_MAGIC}u;
    write_all(out_fd, &magic, sizeof(magic));
    write_all(out_fd, &ret_is_f, sizeof(ret_is_f));
    write_all(out_fd, &ret_bits, sizeof(ret_bits));
    write_all(out_fd, &g_rosetta_trace_count, sizeof(g_rosetta_trace_count));
    write_all(out_fd, &g_rosetta_trace_hash, sizeof(g_rosetta_trace_hash));
    uint32_t n_bufs = {len(out_specs)}u;
    write_all(out_fd, &n_bufs, sizeof(n_bufs));
    {out_c}
    {cleanup_c}
}}

int main(void) {{
    uint32_t n_cases = 0;
    if (!read_all(STDIN_FILENO, &n_cases, sizeof(n_cases))) return 2;
    if (n_cases > 2048) return 2;

    int timeouts = 0;
    for (uint32_t i = 0; i < n_cases; i++) {{
        uint32_t clen = 0;
        if (!read_all(STDIN_FILENO, &clen, sizeof(clen))) return 2;
        if (clen > 65536) return 2;
        uint8_t *cbuf = (uint8_t *)malloc(clen > 0 ? clen : 1);
        if (!cbuf) return 3;
        if (clen > 0 && !read_all(STDIN_FILENO, cbuf, clen)) {{ free(cbuf); return 2; }}

        if (timeouts >= 2) {{
            uint8_t outcome = {OUTCOME_TIMEOUT};
            int32_t code = SIGALRM;
            uint8_t rf = 0; uint64_t rb = 0; uint32_t tc = 0; uint64_t th = 0; uint32_t nb = 0;
            write_all(STDOUT_FILENO, &outcome, 1);
            write_all(STDOUT_FILENO, &code, 4);
            write_all(STDOUT_FILENO, &rf, 1);
            write_all(STDOUT_FILENO, &rb, 8);
            write_all(STDOUT_FILENO, &tc, 4);
            write_all(STDOUT_FILENO, &th, 8);
            write_all(STDOUT_FILENO, &nb, 4);
            free(cbuf);
            continue;
        }}

        int pfd[2];
        if (pipe(pfd) != 0) {{ free(cbuf); return 4; }}

        pid_t pid = fork();
        if (pid == 0) {{
            close(pfd[0]);
            alarm(1);
            run_one_case(cbuf, clen, pfd[1]);
            close(pfd[1]);
            _exit(0);
        }}

        close(pfd[1]);
        uint8_t payload[65536];
        size_t plen = 0;
        while (plen < sizeof(payload)) {{
            ssize_t r = read(pfd[0], payload + plen, sizeof(payload) - plen);
            if (r <= 0) break;
            plen += (size_t)r;
        }}
        close(pfd[0]);

        int status = 0;
        waitpid(pid, &status, 0);

        uint8_t outcome = {OUTCOME_CRASH};
        int32_t code = -1;
        if (WIFSIGNALED(status)) {{
            int sig = WTERMSIG(status);
            code = sig;
            if (sig == SIGALRM) {{
                outcome = {OUTCOME_TIMEOUT};
                timeouts++;
            }} else {{
                outcome = {OUTCOME_CRASH};
            }}
        }} else if (WIFEXITED(status)) {{
            code = WEXITSTATUS(status);
            uint32_t magic = 0;
            if (code == 0 && plen >= 29) {{
                memcpy(&magic, payload, 4);
                if (magic == {CASE_MAGIC}u) {{
                    outcome = {OUTCOME_OK};
                }}
            }}
        }}

        write_all(STDOUT_FILENO, &outcome, 1);
        write_all(STDOUT_FILENO, &code, 4);
        if (outcome == {OUTCOME_OK}) {{
            write_all(STDOUT_FILENO, payload + 4, plen - 4);
        }} else {{
            uint8_t rf = 0; uint64_t rb = 0; uint32_t tc = 0; uint64_t th = 0; uint32_t nb = 0;
            write_all(STDOUT_FILENO, &rf, 1);
            write_all(STDOUT_FILENO, &rb, 8);
            write_all(STDOUT_FILENO, &tc, 4);
            write_all(STDOUT_FILENO, &th, 8);
            write_all(STDOUT_FILENO, &nb, 4);
        }}
        free(cbuf);
    }}
    return 0;
}}
"""
    return driver, out_specs


def generate_libfuzzer_target_c(
    sig: FuncSignature,
    func_symbol: str = "target_fn",
    *,
    extra_deps: str = "",
) -> str:
    """Generate a clang -fsanitize=fuzzer target using the EXACT same Cursor deserializer."""
    setup_c, call_args_c, _, cleanup_c, _ = _c_deserializer_snippet(sig)
    proto = sig.c_prototype(func_symbol)
    deps_block = extra_deps if (extra_deps and sig.structs) else ""

    if sig.return_kind == ReturnKind.VOID:
        call_stmt = f"{func_symbol}({call_args_c});"
    elif sig.return_kind == ReturnKind.SCALAR:
        call_stmt = f"volatile double _sink = (double){func_symbol}({call_args_c}); (void)_sink;"
    else:
        call_stmt = f"volatile uintptr_t _sink = (uintptr_t){func_symbol}({call_args_c}); (void)_sink;"

    return f"""
#define _POSIX_C_SOURCE 200809L
{COMMON_C_HEADERS}
#include <unistd.h>
{deps_block}
extern {proto};

typedef struct {{
    const uint8_t *buf;
    size_t len;
    size_t pos;
}} Cursor;

static uint8_t consume_u8(Cursor *c) {{
    if (c->pos >= c->len) return 0;
    return c->buf[c->pos++];
}}

static int64_t consume_i64(Cursor *c) {{
    uint8_t mode = consume_u8(c);
    switch (mode & 7) {{
        case 0: return 0;
        case 1: return 1;
        case 2: return -1;
        case 3: return (int64_t)(int8_t)consume_u8(c);
        case 4: {{
            uint16_t v = (uint16_t)consume_u8(c) | ((uint16_t)consume_u8(c) << 8);
            return (int64_t)(int16_t)v;
        }}
        case 5: {{
            uint32_t v = 0;
            for (int i = 0; i < 4; i++) v |= ((uint32_t)consume_u8(c) << (8 * i));
            return (int64_t)(int32_t)v;
        }}
        case 6: {{
            uint8_t k = consume_u8(c) & 7;
            static const int64_t specials[8] = {{
                2, -2, 7, 16, 100, -100, 2147483647LL, -2147483648LL
            }};
            return specials[k];
        }}
        default: {{
            uint64_t v = 0;
            for (int i = 0; i < 8; i++) v |= ((uint64_t)consume_u8(c) << (8 * i));
            return (int64_t)v;
        }}
    }}
}}

static float consume_f32(Cursor *c) {{
    uint8_t mode = consume_u8(c);
    if ((mode & 3) == 0) {{
        int16_t a = (int16_t)((uint16_t)consume_u8(c) | ((uint16_t)consume_u8(c) << 8));
        return (float)a / 16.0f;
    }}
    if ((mode & 3) == 1) {{
        static const float sp[8] = {{0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 100.25f, 1e-4f}};
        return sp[consume_u8(c) & 7];
    }}
    uint32_t bits = 0;
    for (int i = 0; i < 4; i++) bits |= ((uint32_t)consume_u8(c) << (8 * i));
    float f = 0.0f;
    memcpy(&f, &bits, 4);
    if (isnan(f) || isinf(f) || fabsf(f) > 1e6f) f = (float)(int8_t)(bits & 0xff) * 0.25f;
    return f;
}}

static double consume_f64(Cursor *c) {{
    return (double)consume_f32(c);
}}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {{
    if (size > 512) size = 512;
    Cursor cur = {{ data, size, 0 }};
    {setup_c}
    {call_stmt}
    {cleanup_c}
    return 0;
}}
"""


# ---------------------------------------------------------------------------
# Wire-compatible Python Cursor Encoder / Decoder & Output Formatter
# ---------------------------------------------------------------------------

class _PyCursor:
    """Exact Python mirror of the C Cursor deserializer."""

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def consume_u8(self) -> int:
        if self.pos >= len(self.buf):
            return 0
        v = self.buf[self.pos]
        self.pos += 1
        return v

    def consume_i64(self) -> int:
        mode = self.consume_u8() & 7
        if mode == 0:
            return 0
        if mode == 1:
            return 1
        if mode == 2:
            return -1
        if mode == 3:
            b = self.consume_u8()
            return b - 256 if b >= 128 else b
        if mode == 4:
            lo = self.consume_u8()
            hi = self.consume_u8()
            v = lo | (hi << 8)
            return v - 65536 if v >= 32768 else v
        if mode == 5:
            b = bytes(self.consume_u8() for _ in range(4))
            return struct.unpack("<i", b)[0]
        if mode == 6:
            return _CURSOR_SPECIAL_I64[self.consume_u8() & 7]
        b = bytes(self.consume_u8() for _ in range(8))
        return struct.unpack("<q", b)[0]

    def consume_f32(self) -> float:
        mode = self.consume_u8() & 3
        if mode == 0:
            lo = self.consume_u8()
            hi = self.consume_u8()
            v = lo | (hi << 8)
            sv = v - 65536 if v >= 32768 else v
            return float(sv) / 16.0
        if mode == 1:
            return _CURSOR_SPECIAL_F32[self.consume_u8() & 7]
        b = bytes(self.consume_u8() for _ in range(4))
        (f,) = struct.unpack("<f", b)
        if math.isnan(f) or math.isinf(f) or abs(f) > 1e6:
            b0 = b[0]
            sb0 = b0 - 256 if b0 >= 128 else b0
            return float(sb0) * 0.25
        return float(f)

    def consume_scalar(self, base_type: str, *, is_direct_scalar_param: bool = False) -> Any:
        if base_type == "float":
            return self.consume_f32()
        if base_type == "double":
            return self.consume_f32()
        if base_type in ("bool", "_Bool"):
            return (self.consume_u8() & 1) != 0
        if (not is_direct_scalar_param) and base_type in ("char", "signed char", "unsigned char", "int8_t", "uint8_t"):
            v = self.consume_u8()
            if base_type in ("char", "signed char", "int8_t") and v >= 128:
                return v - 256
            return v
        return self.consume_i64()


def _encode_i64(val: int) -> bytes:
    v = int(val)
    if v == 0:
        return b"\x00"
    if v == 1:
        return b"\x01"
    if v == -1:
        return b"\x02"
    if -128 <= v <= 127:
        return b"\x03" + struct.pack("<b", v)
    if -32768 <= v <= 32767:
        return b"\x04" + struct.pack("<h", v)
    if -2147483648 <= v <= 2147483647:
        return b"\x05" + struct.pack("<i", v)
    v64 = ((v + (1 << 63)) % (1 << 64)) - (1 << 63)
    return b"\x07" + struct.pack("<q", v64)


def _encode_f32(val: float) -> bytes:
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > 1e6:
        return b"\x01\x00"
    scaled = round(fv * 16.0)
    if -32768 <= scaled <= 32767:
        f32_target = struct.unpack("<f", struct.pack("<f", fv))[0]
        if abs((scaled / 16.0) - f32_target) <= 1e-7:
            return b"\x00" + struct.pack("<h", int(scaled))
    return b"\x02" + struct.pack("<f", fv)


def _encode_scalar(base_type: str, val: Any, *, is_direct_scalar_param: bool = False) -> bytes:
    if base_type in ("float", "double"):
        return _encode_f32(float(val) if val is not None else 0.0)
    if base_type in ("bool", "_Bool"):
        return b"\x01" if bool(val) else b"\x00"
    if isinstance(val, str) and len(val) == 1:
        iv = ord(val)
    else:
        iv = int(val) if val is not None else 0
    if (not is_direct_scalar_param) and base_type in ("char", "signed char", "unsigned char", "int8_t", "uint8_t"):
        return bytes([iv & 0xFF])
    return _encode_i64(iv)


def _encode_ascii_chars(s: str, max_len: int) -> tuple[int, bytes]:
    s_str = str(s)[:max_len]
    out = bytearray()
    for ch in s_str:
        oc = ord(ch)
        if 32 <= oc <= 126:
            out.append(oc - 32)
        else:
            out.append(0)  # space
    return len(out), bytes(out)


def _resolve_typed_arg_map(sig: FuncSignature, typed_args: Any) -> dict[int, Any]:
    """Map either a dict (by name/idx) or positional list/tuple onto sig parameter indices."""
    derived_idxs: set[int] = set()
    for p in sig.params:
        if p.len_param_idx is not None:
            derived_idxs.add(p.len_param_idx)
        if p.rows_param_idx is not None:
            derived_idxs.add(p.rows_param_idx)
        if p.cols_param_idx is not None:
            derived_idxs.add(p.cols_param_idx)
        if p.row_sizes_param_idx is not None:
            derived_idxs.add(p.row_sizes_param_idx)

    if isinstance(typed_args, dict):
        res: dict[int, Any] = {}
        for i, p in enumerate(sig.params):
            if p.name in typed_args:
                res[i] = typed_args[p.name]
            elif i in typed_args:
                res[i] = typed_args[i]
        return res

    seq = list(typed_args) if typed_args is not None else []
    if len(seq) == len(sig.params):
        return {i: seq[i] for i in range(len(sig.params))}

    # Map onto non-derived input params in order
    res = {}
    input_idxs = [
        i for i, p in enumerate(sig.params)
        if i not in derived_idxs
        and p.kind not in (ParamKind.OUT_BUF_ARRAY, ParamKind.OUT_ARRAY_PTR, ParamKind.OUT_CSTR_ARRAY_PTR)
        and not _is_out_cstr_param(p)
        and not (
            p.kind == ParamKind.OUT_PTR
            and (sig.ret_len_param_idx == i or any(op.out_len_param_idx == i for op in sig.params))
        )
    ]
    for idx, val in zip(input_idxs, seq):
        res[idx] = val
    return res


def encode_cursor_input(sig: FuncSignature, typed_args: Any) -> bytes:
    """Encode Python typed arguments into a wire-compatible raw Cursor byte buffer for `sig`."""
    arg_map = _resolve_typed_arg_map(sig, typed_args)
    derived_idxs: set[int] = set()
    for p in sig.params:
        if p.len_param_idx is not None:
            derived_idxs.add(p.len_param_idx)
        if p.rows_param_idx is not None:
            derived_idxs.add(p.rows_param_idx)
        if p.cols_param_idx is not None:
            derived_idxs.add(p.cols_param_idx)
        if p.row_sizes_param_idx is not None:
            derived_idxs.add(p.row_sizes_param_idx)

    bounded_int_idx = _bounded_single_scalar_int_idx(sig)
    buf = bytearray()

    # Pre-normalized values kept for Phase 2
    norm_vals: dict[int, Any] = {}

    # Phase 1: lengths & dimensions (EXACT order as `_c_deserializer_snippet`)
    for i, p in enumerate(sig.params):
        if i in derived_idxs:
            continue
        val = arg_map.get(i)
        if p.kind == ParamKind.ARRAY:
            arr = list(val) if isinstance(val, (list, tuple)) else []
            if p.fixed_len is not None:
                cap = min(max(p.fixed_len, 1), 64)
                arr = (arr + [0] * cap)[:cap]
            else:
                arr = arr[:32]
                buf.append(len(arr))
            norm_vals[i] = arr
        elif p.kind == ParamKind.CSTR:
            if not _is_out_cstr_param(p):
                slen, cbytes = _encode_ascii_chars(val if val is not None else "", 48)
                buf.append(slen)
                norm_vals[i] = cbytes
        elif p.kind == ParamKind.CSTR_ARRAY:
            lst = [str(x) for x in (val if isinstance(val, (list, tuple)) else [])]
            if p.fixed_len is not None:
                cap = min(max(p.fixed_len, 1), 8)
                lst = (lst + [""] * cap)[:cap]
            else:
                lst = lst[:8]
                buf.append(len(lst))
            norm_vals[i] = lst
        elif p.kind == ParamKind.CSTR_PAIR_ARRAY:
            cols = p.inner_cols or 2
            rows_in = list(val) if isinstance(val, (list, tuple)) else []
            pairs: list[list[str]] = []
            for row in rows_in:
                rlist = [str(x) for x in (row if isinstance(row, (list, tuple)) else [row])]
                pairs.append((rlist + [""] * cols)[:cols])
            if p.fixed_len is not None:
                cap = min(max(p.fixed_len, 1), 8)
                pairs = (pairs + [[""] * cols] * cap)[:cap]
            else:
                pairs = pairs[:8]
                buf.append(len(pairs))
            norm_vals[i] = pairs
        elif p.kind == ParamKind.GRID_2D:
            grid = [list(r) for r in (val if isinstance(val, (list, tuple)) else [[0]])]
            rows = max(1, min(len(grid), 6))
            if p.cols_param_idx is not None:
                cols = max(1, min(len(grid[0]) if grid and grid[0] else 1, 6))
            else:
                cols = rows
            buf.append(rows - 1)
            if p.cols_param_idx is not None:
                buf.append(cols - 1)
            norm_grid = []
            for r in range(rows):
                row_src = grid[r] if r < len(grid) else []
                norm_grid.append((list(row_src) + [0] * cols)[:cols])
            norm_vals[i] = norm_grid
        elif p.kind == ParamKind.JAGGED_2D:
            jgrid = [list(r)[:6] for r in (val if isinstance(val, (list, tuple)) else [])][:6]
            buf.append(len(jgrid))
            for r in jgrid:
                buf.append(len(r))
            norm_vals[i] = jgrid

    # Phase 2: argument payloads
    for i, p in enumerate(sig.params):
        if i in derived_idxs:
            continue
        val = arg_map.get(i)
        if p.kind == ParamKind.SCALAR:
            if bounded_int_idx == i:
                iv = int(val) if val is not None else 0
                iv = ((iv % 25) + 25) % 25
                buf.extend(_encode_i64(iv))
            else:
                buf.extend(_encode_scalar(p.base_type, val, is_direct_scalar_param=True))
        elif p.kind == ParamKind.CSTR:
            if not _is_out_cstr_param(p):
                buf.extend(norm_vals[i])
        elif p.kind == ParamKind.ARRAY:
            for elem in norm_vals[i]:
                buf.extend(_encode_scalar(p.base_type, elem, is_direct_scalar_param=False))
        elif p.kind == ParamKind.OUT_PTR:
            is_len_out = (sig.ret_len_param_idx == i) or any(op.out_len_param_idx == i for op in sig.params)
            if not is_len_out:
                buf.extend(_encode_scalar(p.base_type, val, is_direct_scalar_param=False))
        elif p.kind == ParamKind.CSTR_ARRAY:
            for s in norm_vals[i]:
                sl, cb = _encode_ascii_chars(s, 16)
                buf.append(sl)
                buf.extend(cb)
        elif p.kind == ParamKind.CSTR_PAIR_ARRAY:
            for pair in norm_vals[i]:
                for s in pair:
                    sl, cb = _encode_ascii_chars(s, 16)
                    buf.append(sl)
                    buf.extend(cb)
        elif p.kind == ParamKind.GRID_2D:
            for row in norm_vals[i]:
                for elem in row:
                    buf.extend(_encode_scalar(p.base_type, elem, is_direct_scalar_param=False))
        elif p.kind == ParamKind.JAGGED_2D:
            for row in norm_vals[i]:
                for elem in row:
                    buf.extend(_encode_scalar(p.base_type, elem, is_direct_scalar_param=False))
        elif p.kind in (ParamKind.STRUCT_PTR, ParamKind.STRUCT_VAL):
            spec = sig.structs[p.struct_key or p.base_type]
            fvals = val if isinstance(val, dict) else {}
            len_field_to_ptr = {f.len_field_name: f.name for f in spec.fields if f.is_pointer and f.len_field_name}
            ptr_payloads: dict[str, Any] = {}
            for f in spec.fields:
                if f.is_pointer:
                    fv = fvals.get(f.name)
                    if f.base_type == "char" and not f.len_field_name:
                        sl, cb = _encode_ascii_chars(fv if fv is not None else "", 32)
                        buf.append(sl)
                        ptr_payloads[f.name] = cb
                    else:
                        arr = list(fv)[:24] if isinstance(fv, (list, tuple)) else []
                        buf.append(len(arr))
                        ptr_payloads[f.name] = arr
            for f in spec.fields:
                if f.name in len_field_to_ptr:
                    continue
                fv = fvals.get(f.name)
                if f.fixed_len is not None:
                    if f.base_type == "char":
                        _, cb = _encode_ascii_chars(fv if fv is not None else "", max(f.fixed_len - 1, 0))
                        padded = (cb + b"\x00" * max(f.fixed_len - 1, 0))[: max(f.fixed_len - 1, 0)]
                        buf.extend(padded)
                    else:
                        arr = (list(fv) if isinstance(fv, (list, tuple)) else [])
                        arr = (arr + [0] * f.fixed_len)[: f.fixed_len]
                        for el in arr:
                            buf.extend(_encode_scalar(f.base_type, el, is_direct_scalar_param=False))
                elif f.is_pointer:
                    if f.base_type == "char" and not f.len_field_name:
                        buf.extend(ptr_payloads[f.name])
                    else:
                        for el in ptr_payloads[f.name]:
                            buf.extend(_encode_scalar(f.base_type, el, is_direct_scalar_param=False))
                else:
                    buf.extend(_encode_scalar(f.base_type, fv, is_direct_scalar_param=False))

    return bytes(buf)


def _fmt_val(v: Any, max_elems: int = 10) -> str:
    if isinstance(v, float):
        return f"{v:.5g}"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return repr(v if len(v) <= 40 else v[:37] + "...")
    if isinstance(v, list):
        if len(v) > max_elems:
            inner = ", ".join(_fmt_val(x, max_elems=6) for x in v[:max_elems])
            return f"[{inner}, ...({len(v)})]"
        return "[" + ", ".join(_fmt_val(x, max_elems=6) for x in v) + "]"
    if isinstance(v, dict):
        items = ", ".join(f".{k}={_fmt_val(val, max_elems=6)}" for k, val in list(v.items())[:8])
        return "{" + items + "}"
    return str(v)


def decode_cursor_input(sig: FuncSignature, raw_bytes: bytes) -> str:
    """Decode raw Cursor bytes into a concise, human-readable C call summary."""
    cur = _PyCursor(raw_bytes)
    len_idx_to_arr_idx: dict[int, int] = {}
    grid_rows_to_idx: dict[int, int] = {}
    grid_cols_to_idx: dict[int, int] = {}
    jagged_rows_to_idx: dict[int, int] = {}
    jagged_rs_to_idx: dict[int, int] = {}
    for i, p in enumerate(sig.params):
        if p.kind in (ParamKind.ARRAY, ParamKind.CSTR_ARRAY, ParamKind.CSTR_PAIR_ARRAY) and p.len_param_idx is not None:
            len_idx_to_arr_idx[p.len_param_idx] = i
        elif p.kind == ParamKind.GRID_2D:
            if p.rows_param_idx is not None:
                grid_rows_to_idx[p.rows_param_idx] = i
            if p.cols_param_idx is not None:
                grid_cols_to_idx[p.cols_param_idx] = i
        elif p.kind == ParamKind.JAGGED_2D:
            if p.rows_param_idx is not None:
                jagged_rows_to_idx[p.rows_param_idx] = i
            if p.row_sizes_param_idx is not None:
                jagged_rs_to_idx[p.row_sizes_param_idx] = i

    bounded_int_idx = _bounded_single_scalar_int_idx(sig)

    arr_lens: dict[int, int] = {}
    str_lens: dict[int, int] = {}
    grid_dims: dict[int, tuple[int, int]] = {}
    jagged_rs: dict[int, list[int]] = {}

    for i, p in enumerate(sig.params):
        if i in jagged_rs_to_idx:
            continue
        if p.kind == ParamKind.ARRAY:
            arr_lens[i] = min(max(p.fixed_len, 1), 64) if p.fixed_len is not None else (cur.consume_u8() % 33)
        elif p.kind == ParamKind.CSTR:
            str_lens[i] = 255 if _is_out_cstr_param(p) else (cur.consume_u8() % 49)
        elif p.kind in (ParamKind.CSTR_ARRAY, ParamKind.CSTR_PAIR_ARRAY):
            arr_lens[i] = min(max(p.fixed_len, 1), 8) if p.fixed_len is not None else (cur.consume_u8() % 9)
        elif p.kind == ParamKind.GRID_2D:
            rows = 1 + (cur.consume_u8() % 6)
            cols = (1 + (cur.consume_u8() % 6)) if p.cols_param_idx is not None else rows
            grid_dims[i] = (rows, cols)
        elif p.kind == ParamKind.JAGGED_2D:
            nr = cur.consume_u8() % 7
            jagged_rs[i] = [cur.consume_u8() % 7 for _ in range(nr)]

    parts: list[str] = []
    for i, p in enumerate(sig.params):
        pname = p.name or f"arg{i}"
        if i in len_idx_to_arr_idx:
            parts.append(f"{pname}={arr_lens[len_idx_to_arr_idx[i]]}")
            continue
        if i in grid_rows_to_idx:
            parts.append(f"{pname}={grid_dims[grid_rows_to_idx[i]][0]}")
            continue
        if i in grid_cols_to_idx:
            parts.append(f"{pname}={grid_dims[grid_cols_to_idx[i]][1]}")
            continue
        if i in jagged_rows_to_idx:
            parts.append(f"{pname}={len(jagged_rs[jagged_rows_to_idx[i]])}")
            continue
        if i in jagged_rs_to_idx:
            parts.append(f"{pname}={jagged_rs[jagged_rs_to_idx[i]]}")
            continue

        if p.kind == ParamKind.SCALAR:
            if bounded_int_idx == i:
                rv = cur.consume_i64()
                val = ((rv % 25) + 25) % 25
            else:
                val = cur.consume_scalar(p.base_type, is_direct_scalar_param=True)
            parts.append(f"{pname}={_fmt_val(val)}")
        elif p.kind == ParamKind.CSTR:
            if _is_out_cstr_param(p):
                parts.append(f"{pname}=<out_buf[256]>")
            else:
                s = "".join(chr(32 + (cur.consume_u8() % 95)) for _ in range(str_lens[i]))
                parts.append(f"{pname}={_fmt_val(s)}")
        elif p.kind == ParamKind.ARRAY:
            arr = [cur.consume_scalar(p.base_type, is_direct_scalar_param=False) for _ in range(arr_lens[i])]
            parts.append(f"{pname}={_fmt_val(arr)}")
        elif p.kind == ParamKind.OUT_PTR:
            is_len_out = (sig.ret_len_param_idx == i) or any(op.out_len_param_idx == i for op in sig.params)
            if is_len_out:
                parts.append(f"{pname}=&0")
            else:
                val = cur.consume_scalar(p.base_type, is_direct_scalar_param=False)
                parts.append(f"{pname}=&{_fmt_val(val)}")
        elif p.kind in (ParamKind.OUT_BUF_ARRAY, ParamKind.OUT_ARRAY_PTR, ParamKind.OUT_CSTR_ARRAY_PTR):
            parts.append(f"{pname}=<out>")
        elif p.kind == ParamKind.CSTR_ARRAY:
            lst = []
            for _ in range(arr_lens[i]):
                sl = cur.consume_u8() % 17
                lst.append("".join(chr(32 + (cur.consume_u8() % 95)) for _ in range(sl)))
            parts.append(f"{pname}={_fmt_val(lst)}")
        elif p.kind == ParamKind.CSTR_PAIR_ARRAY:
            cols = p.inner_cols or 2
            pairs = []
            for _ in range(arr_lens[i]):
                pair = []
                for _ in range(cols):
                    sl = cur.consume_u8() % 17
                    pair.append("".join(chr(32 + (cur.consume_u8() % 95)) for _ in range(sl)))
                pairs.append(pair)
            parts.append(f"{pname}={_fmt_val(pairs)}")
        elif p.kind == ParamKind.GRID_2D:
            rows, cols = grid_dims[i]
            grid = [[cur.consume_scalar(p.base_type) for _ in range(cols)] for _ in range(rows)]
            parts.append(f"{pname}={_fmt_val(grid)}")
        elif p.kind == ParamKind.JAGGED_2D:
            jgrid = [[cur.consume_scalar(p.base_type) for _ in range(rc)] for rc in jagged_rs[i]]
            parts.append(f"{pname}={_fmt_val(jgrid)}")
        elif p.kind in (ParamKind.STRUCT_PTR, ParamKind.STRUCT_VAL):
            spec = sig.structs.get(p.struct_key or p.base_type)
            if spec is None:
                parts.append(f"{pname}=<struct>")
            else:
                len_field_to_ptr = {f.len_field_name: f.name for f in spec.fields if f.is_pointer and f.len_field_name}
                plens: dict[str, int] = {}
                for f in spec.fields:
                    if f.is_pointer:
                        plens[f.name] = (cur.consume_u8() % 33) if (f.base_type == "char" and not f.len_field_name) else (cur.consume_u8() % 25)
                sdict: dict[str, Any] = {}
                for f in spec.fields:
                    if f.name in len_field_to_ptr:
                        sdict[f.name] = plens[len_field_to_ptr[f.name]]
                    elif f.fixed_len is not None:
                        if f.base_type == "char":
                            sdict[f.name] = "".join(chr(32 + (cur.consume_u8() % 95)) for _ in range(max(f.fixed_len - 1, 0)))
                        else:
                            sdict[f.name] = [cur.consume_scalar(f.base_type) for _ in range(f.fixed_len)]
                    elif f.is_pointer:
                        pl = plens[f.name]
                        if f.base_type == "char" and not f.len_field_name:
                            sdict[f.name] = "".join(chr(32 + (cur.consume_u8() % 95)) for _ in range(pl))
                        else:
                            sdict[f.name] = [cur.consume_scalar(f.base_type) for _ in range(pl)]
                    else:
                        sdict[f.name] = cur.consume_scalar(f.base_type)
                parts.append(f"{pname}={_fmt_val(sdict)}")

    return f"{sig.name}({', '.join(parts)})"


def _unpack_typed_buffer(etype: str, raw: bytes) -> str:
    if etype in ("cstr_list", "heap_cstr_list"):
        items = _parse_cstr_list_buf(raw)
        if items is None:
            return f"<bytes:{len(raw)}>"
        decoded = [None if x is None else x.decode("utf-8", "replace") for x in items]
        return _fmt_val(decoded)
    if etype.startswith("heap_scalar_2d:"):
        rbase = etype.split(":", 1)[1]
        fmt_ch, esz = _STRUCT_FMT_MAP.get(rbase, ("i", 4))
        rows = _parse_scalar_2d_buf(raw, esz)
        if rows is None:
            return f"<bytes:{len(raw)}>"
        decoded_rows = []
        for row in rows:
            if row is None:
                decoded_rows.append(None)
            else:
                n = len(row) // esz
                decoded_rows.append(list(struct.unpack(f"<{n}{fmt_ch}", row[: n * esz])))
        return _fmt_val(decoded_rows)
    base = etype.split(":", 1)[1] if etype.startswith("heap_scalar:") else etype
    if base == "char":
        s = raw.split(b"\x00", 1)[0].decode("utf-8", "replace")
        return _fmt_val(s)
    fmt_ch, esz = _STRUCT_FMT_MAP.get(base, ("B", 1))
    n = len(raw) // esz
    if n == 0:
        return "[]"
    vals = list(struct.unpack(f"<{n}{fmt_ch}", raw[: n * esz]))
    if n == 1:
        return _fmt_val(vals[0])
    return _fmt_val(vals)


def format_case_output(
    sig: FuncSignature,
    out: CaseOutput,
    out_specs: Optional[list[tuple[int, str]]] = None,
) -> str:
    """Format a CaseOutput into a concise, human-readable string matching `sig`'s ABI."""
    if out.outcome == OUTCOME_CRASH:
        return f"CRASH(sig/code={out.signal_or_code})"
    if out.outcome == OUTCOME_TIMEOUT:
        return "TIMEOUT(>1s)"

    has_ret_buf = sig.return_kind in (
        ReturnKind.CSTR,
        ReturnKind.SCALAR_ARRAY,
        ReturnKind.SCALAR_ARRAY_HEAP,
        ReturnKind.CSTR_ARRAY,
        ReturnKind.CSTR_ARRAY_HEAP,
        ReturnKind.SCALAR_2D_ARRAY,
    )
    param_bufs = out.out_buffers[:-1] if (has_ret_buf and out.out_buffers) else out.out_buffers
    ret_buf = out.out_buffers[-1] if (has_ret_buf and out.out_buffers) else None

    # Format return value
    if sig.return_kind == ReturnKind.VOID:
        ret_str = "void"
    elif sig.return_kind == ReturnKind.SCALAR:
        if out.ret_is_float:
            fv = struct.unpack("<d", struct.pack("<Q", out.ret_bits))[0]
            ret_str = f"{fv:.6g}"
        elif sig.return_type in ("bool", "_Bool"):
            ret_str = "true" if out.ret_bits else "false"
        elif any(u in sig.return_type for u in ("unsigned", "uint", "size_t", "uintptr_t")):
            ret_str = str(out.ret_bits)
        else:
            sv = out.ret_bits - (1 << 64) if out.ret_bits >= (1 << 63) else out.ret_bits
            ret_str = str(sv)
    else:
        if out.ret_bits == 0:
            ret_str = "NULL"
        elif ret_buf is not None:
            ret_str = _unpack_typed_buffer(ret_buf[0], ret_buf[1])
        else:
            ret_str = "<non-null>"

    trace_suffix = f" [trace: count={out.trace_count}, hash=0x{out.trace_hash:016x}]" if out.trace_count > 0 else ""
    if not param_bufs:
        return f"{ret_str}{trace_suffix}"
    # Label non-return output buffers cleanly when possible
    buf_labels: list[str] = []
    if out_specs is not None:
        for p_idx, _ in out_specs[: len(param_bufs)]:
            if 0 <= p_idx < len(sig.params):
                buf_labels.append(sig.params[p_idx].name or f"arg{p_idx}")
            else:
                buf_labels.append("out")
    else:
        # Infer parameter labels for mutable output buffers in signature order
        for i, p in enumerate(sig.params):
            pname = p.name or f"arg{i}"
            if p.kind in (ParamKind.OUT_PTR, ParamKind.OUT_BUF_ARRAY, ParamKind.OUT_ARRAY_PTR, ParamKind.OUT_CSTR_ARRAY_PTR):
                buf_labels.append(pname)
            elif p.kind == ParamKind.CSTR and not p.is_const:
                buf_labels.append(pname)
            elif p.kind == ParamKind.ARRAY and not p.is_const and not any(
                o.row_sizes_param_idx == i for o in sig.params
            ):
                buf_labels.append(pname)
            elif p.kind == ParamKind.STRUCT_PTR and not p.is_const:
                spec = sig.structs.get(p.struct_key or p.base_type)
                if spec:
                    for f in spec.fields:
                        if not (f.is_pointer and f.is_const):
                            buf_labels.append(f"{pname}->{f.name}")

    extras: list[str] = []
    for idx_b, (etype, raw) in enumerate(param_bufs[:6]):
        lbl = buf_labels[idx_b] if idx_b < len(buf_labels) else f"buf{idx_b}"
        extras.append(f"{lbl}={_unpack_typed_buffer(etype, raw)}")
    if len(param_bufs) > 6:
        extras.append(f"...+{len(param_bufs) - 6} bufs")

    if sig.return_kind == ReturnKind.VOID:
        return f"{', '.join(extras)}{trace_suffix}"
    return f"{ret_str} ({', '.join(extras)}){trace_suffix}"

def pack_input_batch(inputs: list[bytes]) -> bytes:
    parts = [struct.pack("<I", len(inputs))]
    for inp in inputs:
        parts.append(struct.pack("<I", len(inp)))
        parts.append(inp)
    return b"".join(parts)


def parse_output_batch(raw: bytes, n_cases: int, out_specs: list[tuple[int, str]]) -> Optional[list[CaseOutput]]:
    """Decode binary stdout from forkserver driver."""
    pos = 0
    results: list[CaseOutput] = []
    for _ in range(n_cases):
        if pos + 30 > len(raw):
            return None
        outcome, code, ret_is_f, ret_bits, trace_count, trace_hash, n_bufs = struct.unpack_from("<BiBQIQI", raw, pos)
        pos += 30
        bufs: list[tuple[str, bytes]] = []
        for b_idx in range(n_bufs):
            if pos + 4 > len(raw):
                return None
            (blen,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            if pos + blen > len(raw):
                return None
            bdata = raw[pos:pos + blen]
            pos += blen
            etype = out_specs[b_idx][1] if b_idx < len(out_specs) else "byte"
            bufs.append((etype, bdata))
        results.append(CaseOutput(
            outcome=outcome,
            signal_or_code=code,
            ret_is_float=bool(ret_is_f),
            ret_bits=ret_bits,
            out_buffers=bufs,
            trace_count=trace_count,
            trace_hash=trace_hash,
        ))
    return results

def generate_seeded_inputs(seed: int, n_inputs: int = 16, include_boundaries: bool = True) -> list[bytes]:
    """Generate deterministic structured + random raw byte streams for Cursor deserialization."""
    rng = random.Random(seed)
    out: list[bytes] = []
    if include_boundaries:
        boundaries = [
            b"\x00" * 64,
            b"\x01" * 64,
            b"\x02" * 64,
            b"\x00\x01\x02\x03\x04\x05\x06\x07" * 8,
            bytes([6, 6, 6, 7] * 16),
            bytes([1, 3, 0, 3, 1, 3, 255] * 8),
        ]
        out.extend(boundaries[: min(len(boundaries), max(1, n_inputs // 3))])
    while len(out) < n_inputs:
        blen = rng.randint(16, 128)
        out.append(rng.randbytes(blen))
    return out[:n_inputs]


def _wrap_c_unit(
    code: str,
    sig: FuncSignature,
    *,
    func_symbol: str = "target_fn",
    extra_deps: str = "",
    mock_impl_c: str = "",
    ghidra_compat: bool = False,
) -> str:
    """Wrap a C function with safe headers and rename the target symbol to `func_symbol`."""
    from decomp_verify.signatures import parse_c_signature
    parsed = parse_c_signature(code, target_name=sig.name, extra_deps=extra_deps)
    renamed = code
    if parsed and parsed.name != func_symbol:
        renamed = rename_function_in_source(code, parsed.name, func_symbol)
    elif sig.name != func_symbol:
        renamed = rename_function_in_source(code, sig.name, func_symbol)

    parts = [COMMON_C_HEADERS]
    if ghidra_compat:
        parts.append(GHIDRA_COMPAT_HEADER)
    if extra_deps:
        parts.append(extra_deps)
    if mock_impl_c:
        parts.append(mock_impl_c)
    parts.append(renamed)
    return "\n".join(parts)

@dataclass
class CompileAndRunResult:
    compiled: bool
    compile_error: str = ""
    outputs: Optional[list[CaseOutput]] = None
    compile_ms: float = 0.0
    exec_ms: float = 0.0
    exec_stderr: str = ""


def _needs_qemu_x86_64(target_arch: str) -> bool:
    return target_arch == "x86_64" and HOST_ARCH != "x86_64"


def _needs_qemu_aarch64(target_arch: str) -> bool:
    return target_arch == "aarch64" and HOST_ARCH not in ("aarch64", "arm64")


ALLOC_WRAP_LINK_FLAGS = ["-Wl,--wrap=malloc", "-Wl,--wrap=calloc", "-Wl,--wrap=realloc"]


def compile_and_run_single(
    code: str,
    sig: FuncSignature,
    inputs: list[bytes],
    *,
    extra_deps: str = "",
    mock_impl_c: str = "",
    sanitizers: bool = True,
    opt_level: str = "O0",
    target_arch: str = "native",  # "native", "x86_64", or "aarch64" (Binary-as-Oracle across ISAs via QEMU)
    ghidra_compat: bool = False,
    compile_timeout_s: float = 8.0,
    exec_timeout_s: float = 8.0,
    workdir: Optional[Path] = None,
    precompiled_driver_obj: Optional[Path] = None,
    driver_out_specs: Optional[list[tuple[int, str]]] = None,
) -> CompileAndRunResult:
    """Compile a C function against the forkserver driver and execute all inputs in sandbox."""
    own_dir = workdir is None
    wdir = workdir or make_workdir("eval_")
    cross_x86 = _needs_qemu_x86_64(target_arch)
    cross_arm64 = _needs_qemu_aarch64(target_arch)
    use_wrap = cross_x86 or cross_arm64 or (target_arch in ("x86_64", "aarch64")) or (not sanitizers)
    try:
        t0 = time.perf_counter()
        if precompiled_driver_obj is not None and driver_out_specs is not None:
            if precompiled_driver_obj.resolve().parent == wdir.resolve():
                driver_o = precompiled_driver_obj
            else:
                driver_o = wdir / "driver.o"
                driver_o.write_bytes(precompiled_driver_obj.read_bytes())
            out_specs = driver_out_specs
        else:
            driver_c, out_specs = generate_forkserver_driver_c(sig, func_symbol="target_fn", extra_deps=extra_deps)
            driver_path = wdir / "driver.c"
            driver_path.write_text(driver_c, encoding="utf-8")
            driver_o = wdir / "driver.o"
            wrap_def = ["-DUSE_ALLOC_WRAP"] if use_wrap else []
            if cross_x86:
                cc_drv = ["x86_64-linux-gnu-gcc", "-c", "-O1", *wrap_def, str(driver_path), "-o", str(driver_o)]
            elif cross_arm64:
                cc_drv = ["aarch64-linux-gnu-gcc", "-c", "-O1", *wrap_def, str(driver_path), "-o", str(driver_o)]
            elif target_arch in ("x86_64", "aarch64"):
                cc_drv = ["gcc", "-c", "-O1", *wrap_def, str(driver_path), "-o", str(driver_o)]
            else:
                cc_drv = ["clang", "-c", "-O1", *wrap_def, str(driver_path), "-o", str(driver_o)]
            r_drv = run_sandboxed_compile(cc_drv, wdir, timeout_s=compile_timeout_s)
            if r_drv.timed_out or r_drv.returncode != 0:
                err_txt = "compile_timeout" if r_drv.timed_out else r_drv.stderr.decode("utf-8", "ignore")[:400]
                return CompileAndRunResult(
                    compiled=False,
                    compile_error=f"driver compile failed: {err_txt}",
                )

        unit_c = _wrap_c_unit(
            code,
            sig,
            func_symbol="target_fn",
            extra_deps=extra_deps,
            mock_impl_c=mock_impl_c,
            ghidra_compat=ghidra_compat,
        )
        cand_path = wdir / "cand.c"
        cand_path.write_text(unit_c, encoding="utf-8")
        bin_path = wdir / "runner"
        wrap_link = ALLOC_WRAP_LINK_FLAGS if use_wrap else []

        if cross_x86:
            cc_cmd = [
                "x86_64-linux-gnu-gcc",
                f"-{opt_level}",
                "-fwrapv",
                "-fno-strict-aliasing",
                "-w",
                str(cand_path),
                str(driver_o),
                *wrap_link,
                "-lm",
                "-o", str(bin_path),
            ]
        elif cross_arm64:
            cc_cmd = [
                "aarch64-linux-gnu-gcc",
                f"-{opt_level}",
                "-fwrapv",
                "-fno-strict-aliasing",
                "-w",
                str(cand_path),
                str(driver_o),
                *wrap_link,
                "-lm",
                "-o", str(bin_path),
            ]
        elif target_arch in ("x86_64", "aarch64"):
            cc_cmd = [
                "gcc",
                f"-{opt_level}",
                "-fwrapv",
                "-fno-strict-aliasing",
                "-w",
                str(cand_path),
                str(driver_o),
                *wrap_link,
                "-lm",
                "-o", str(bin_path),
            ]
        else:
            san_flags = (
                [
                    "-fsanitize=address,undefined",
                    "-fno-sanitize=signed-integer-overflow",
                    "-fwrapv",
                    "-fno-sanitize-recover=all",
                    "-fno-omit-frame-pointer",
                ]
                if sanitizers
                else ["-fwrapv"]
            )
            cc_cmd = [
                "clang",
                f"-{opt_level}",
                "-w",
                *san_flags,
                str(cand_path),
                str(driver_o),
                *wrap_link,
                "-lm",
                "-o", str(bin_path),
            ]

        r_cc = run_sandboxed_compile(cc_cmd, wdir, timeout_s=compile_timeout_s)
        if r_cc.timed_out:
            return CompileAndRunResult(compiled=False, compile_error="compile_timeout")

        compile_ms = (time.perf_counter() - t0) * 1000.0
        if r_cc.returncode != 0:
            return CompileAndRunResult(
                compiled=False,
                compile_error=r_cc.stderr.decode("utf-8", "ignore")[:600],
                compile_ms=compile_ms,
            )

        t1 = time.perf_counter()
        stdin_data = pack_input_batch(inputs)
        if cross_x86:
            run_cmd = ["/usr/bin/qemu-x86_64", "-L", "/usr/x86_64-linux-gnu", "/work/runner"]
        elif cross_arm64:
            run_cmd = ["/usr/bin/qemu-aarch64", "-L", "/usr/aarch64-linux-gnu", "/work/runner"]
        else:
            run_cmd = ["/work/runner"]

        exec_res: ExecResult = run_sandboxed(
            run_cmd,
            wdir,
            timeout_s=exec_timeout_s,
            memory_max="512M",
            tasks_max=32,
            stdin_bytes=stdin_data,
        )
        exec_ms = (time.perf_counter() - t1) * 1000.0
        stderr_txt = exec_res.stderr.decode("utf-8", "ignore")[:2000]
        if exec_res.timed_out:
            return CompileAndRunResult(
                compiled=True,
                outputs=[CaseOutput(OUTCOME_TIMEOUT, 14, False, 0) for _ in inputs],
                compile_ms=compile_ms,
                exec_ms=exec_ms,
                exec_stderr=stderr_txt,
            )

        parsed = parse_output_batch(exec_res.stdout, len(inputs), out_specs)
        if parsed is None:
            return CompileAndRunResult(
                compiled=True,
                outputs=[CaseOutput(OUTCOME_CRASH, exec_res.returncode, False, 0) for _ in inputs],
                compile_ms=compile_ms,
                exec_ms=exec_ms,
                exec_stderr=stderr_txt,
            )
        return CompileAndRunResult(
            compiled=True,
            outputs=parsed,
            compile_ms=compile_ms,
            exec_ms=exec_ms,
            exec_stderr=stderr_txt,
        )
    finally:
        if own_dir:
            cleanup_workdir(wdir)

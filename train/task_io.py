"""JSONL dataset loader turning built dataset rows into TaskSpec instances."""

from __future__ import annotations

import json
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

from decomp_verify.reward import TaskSpec
from decomp_verify.signatures import FuncSignature, ReturnKind, parse_c_signature

_TASK_SPEC_FIELD_NAMES = {f.name for f in dataclass_fields(TaskSpec)}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _normalize_rodata(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items() if k is not None and v is not None}


def _normalize_stack_layout(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if str(item).strip()]


def _normalize_arch(raw: Any) -> str:
    return str(raw).strip() if raw else ""


def _build_task_spec(
    *,
    task_id: str,
    func_name: str,
    signature: FuncSignature,
    ref_code: str,
    ghidra_code: str,
    extra_deps: str,
    opt_level: str,
    corpus_train: list[bytes],
    corpus_eval: list[bytes],
    crash_inputs: list[bytes],
    ref_target_arch: str,
    source_repo: str,
    license_str: str,
    rodata: dict[str, str],
    stack_layout: list[str],
    arch: str,
    mock_impl_c: str = "",
) -> TaskSpec:
    kwargs: dict[str, Any] = {
        "task_id": task_id,
        "func_name": func_name,
        "signature": signature,
        "ref_code": ref_code,
        "ghidra_code": ghidra_code,
        "extra_deps": extra_deps,
        "opt_level": opt_level,
        "corpus_train": corpus_train,
        "corpus_eval": corpus_eval,
        "crash_inputs": crash_inputs,
        "ref_target_arch": ref_target_arch,
        "source_repo": source_repo,
        "license": license_str,
    }
    if "rodata" in _TASK_SPEC_FIELD_NAMES:
        kwargs["rodata"] = rodata
    if "mock_impl_c" in _TASK_SPEC_FIELD_NAMES:
        kwargs["mock_impl_c"] = mock_impl_c
    if "stack_layout" in _TASK_SPEC_FIELD_NAMES:
        kwargs["stack_layout"] = stack_layout
    if "arch" in _TASK_SPEC_FIELD_NAMES:
        kwargs["arch"] = arch

    ts = TaskSpec(**kwargs)
    if "rodata" not in _TASK_SPEC_FIELD_NAMES:
        setattr(ts, "rodata", rodata)
    if "mock_impl_c" not in _TASK_SPEC_FIELD_NAMES:
        setattr(ts, "mock_impl_c", mock_impl_c)
    if "stack_layout" not in _TASK_SPEC_FIELD_NAMES:
        setattr(ts, "stack_layout", stack_layout)
    if "arch" not in _TASK_SPEC_FIELD_NAMES:
        setattr(ts, "arch", arch)
    return ts

def row_to_task_spec(row: dict[str, Any], *, ref_target_arch: str = "native") -> TaskSpec | None:
    sig = parse_c_signature(row["ref_code"], target_name=row.get("func_name"), extra_deps=row.get("extra_deps", ""))
    if sig is None or not sig.supported:
        return None
    corpus_train = [bytes.fromhex(h) for h in (row.get("corpus_train_hex") or [])]
    corpus_eval = [bytes.fromhex(h) for h in (row.get("corpus_eval_hex") or [])]
    crash_inputs = [bytes.fromhex(h) for h in (row.get("crash_inputs_hex") or [])]
    return _build_task_spec(
        task_id=row["task_id"],
        func_name=row.get("func_name") or sig.name,
        signature=sig,
        ref_code=row["ref_code"],
        ghidra_code=row["ghidra_pseudo"],
        extra_deps=row.get("extra_deps", ""),
        opt_level=str(row.get("opt") or row.get("opt_level") or "O2"),
        corpus_train=corpus_train,
        corpus_eval=corpus_eval,
        crash_inputs=crash_inputs,
        ref_target_arch=ref_target_arch,
        source_repo=row.get("source_repo", ""),
        license_str=row.get("license", ""),
        rodata=_normalize_rodata(row.get("rodata")),
        stack_layout=_normalize_stack_layout(row.get("stack_layout")),
        arch=_normalize_arch(row.get("arch")),
        mock_impl_c=str(row.get("mock_impl_c") or ""),
    )

def row_to_nosig_task_spec(row: dict[str, Any], *, ref_target_arch: str = "native") -> TaskSpec:
    """Build a minimal zero-leakage TaskSpec for `--no_signature` binary-only CEGAR.

    STRICT INVARIANT:
    - NEVER calls `parse_c_signature(row["ref_code"])` or reads `sig_proto`.
    - NEVER reads `corpus_train_hex`, `corpus_eval_hex`, `crash_inputs_hex`, or `shipped_test`.
    - Supplies only stripped-binary metadata (`ghidra_code`, `rodata`, `stack_layout`, `arch`,
      `extra_deps`, `opt_level`, `func_name`) plus `ref_code` strictly for compiling stripped `ref.o`
      inside `score_candidate_nosig_binary_only()`.
    """
    func_name = str(row.get("func_name") or "func0")
    placeholder_sig = FuncSignature(
        name=func_name,
        return_type="void",
        return_kind=ReturnKind.VOID,
        params=[],
        supported=False,
        unsupported_reason="nosig_blind_probe_placeholder",
    )
    return _build_task_spec(
        task_id=row["task_id"],
        func_name=func_name,
        signature=placeholder_sig,
        ref_code=row["ref_code"],
        ghidra_code=row["ghidra_pseudo"],
        extra_deps=row.get("extra_deps", ""),
        opt_level=str(row.get("opt") or row.get("opt_level") or "O2"),
        corpus_train=[],
        corpus_eval=[],
        crash_inputs=[],
        ref_target_arch=ref_target_arch,
        source_repo=row.get("source_repo", ""),
        license_str=row.get("license", ""),
        rodata=_normalize_rodata(row.get("rodata")),
        stack_layout=_normalize_stack_layout(row.get("stack_layout")),
        arch=_normalize_arch(row.get("arch")),
        mock_impl_c=str(row.get("mock_impl_c") or ""),
    )

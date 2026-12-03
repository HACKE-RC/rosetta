"""decomp_verify: Behaviour-verified differential testing & RLVR reward engine for C decompilation."""

from decomp_verify.signatures import ArgSpec, FuncSignature, ParamKind, extract_c_code, parse_c_signature
from decomp_verify.ast_audit import (
    InventionReport,
    ReadabilityMetrics,
    check_forbidden,
    compute_readability,
    compute_readability_gain,
    count_inventions,
    rename_function_in_source,
)

__all__ = [
    "ArgSpec",
    "FuncSignature",
    "ParamKind",
    "extract_c_code",
    "parse_c_signature",
    "InventionReport",
    "ReadabilityMetrics",
    "check_forbidden",
    "compute_readability",
    "compute_readability_gain",
    "count_inventions",
    "rename_function_in_source",
]

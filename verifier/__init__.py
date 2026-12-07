"""verifier: Behaviour-verified differential testing & RLVR reward engine for C decompilation."""

from verifier.signatures import ArgSpec, FuncSignature, ParamKind, extract_c_code, parse_c_signature
from verifier.ast_audit import (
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

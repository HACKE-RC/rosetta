"""AST-Read: lightweight 8-penalty exponential readability heuristic inspired by R2I (Eom et al., FSE 2024).

Implemented directly on tree-sitter-c so it reliably parses Ghidra pseudo-C, C99/C11,
and LLM-refined C without failing on missing headers or preprocessor quirks.
Note: unlike Eom et al.'s 31-feature survey-calibrated relative R2I model, this metric
uses 8 deterministic AST/Ghidra-clutter penalties mapped onto [0, 100] (higher = cleaner).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

from decomp_verify.ast_audit import GHIDRA_ARTIFACT_PATTERNS, _strip_comments_and_strings

C_LANGUAGE = Language(tsc.language())
_PARSER = Parser(C_LANGUAGE)


@dataclass
class R2IScore:
    r2i: float                # Normalized [0, 100] readability index (higher = more readable)
    loc: int
    n_tokens: int
    n_vars: int
    n_ghidra_vars: int
    n_casts: int
    n_gotos: int
    n_pointers: int
    n_bitwise: int
    n_branches: int
    n_loops: int
    max_depth: int
    n_dead_labels: int
    mean_expr_len: float


def compute_r2i(code: str) -> R2IScore:
    """Compute a standardized [0, 100] R2I-style structural readability index from AST features."""
    stripped = _strip_comments_and_strings(code)
    lines = [ln for ln in stripped.splitlines() if ln.strip()]
    loc = max(len(lines), 1)
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)

    n_tokens = 0
    n_casts = 0
    n_gotos = 0
    n_pointers = 0
    n_bitwise = 0
    n_branches = 0
    n_loops = 0
    n_labels = 0
    max_depth = 0
    expr_lens: list[int] = []
    vars_seen: set[str] = set()

    bitwise_ops = {"&", "|", "^", "~", "<<", ">>", "&=", "|=", "^=", "<<=", ">>="}

    def walk(n, depth: int):
        nonlocal n_tokens, n_casts, n_gotos, n_pointers, n_bitwise, n_branches, n_loops, n_labels, max_depth
        t = n.type
        if n.child_count == 0:
            n_tokens += 1
        if t == "cast_expression":
            n_casts += 1
        elif t == "goto_statement":
            n_gotos += 1
        elif t == "labeled_statement":
            n_labels += 1
        elif t == "pointer_expression":
            n_pointers += 1
        elif t == "if_statement" or t == "conditional_expression" or t == "switch_statement":
            n_branches += 1
        elif t in ("for_statement", "while_statement", "do_statement"):
            n_loops += 1
        elif t == "binary_expression" or t == "assignment_expression":
            op = n.child_by_field_name("operator")
            if op and src[op.start_byte:op.end_byte].decode("utf-8", "ignore") in bitwise_ops:
                n_bitwise += 1
        elif t == "expression_statement":
            expr_lens.append(n.end_byte - n.start_byte)
        elif t == "identifier":
            vars_seen.add(src[n.start_byte:n.end_byte].decode("utf-8", "ignore"))

        next_d = depth + (1 if t in ("compound_statement", "if_statement", "for_statement", "while_statement", "do_statement") else 0)
        if next_d > max_depth:
            max_depth = next_d
        for c in n.children:
            walk(c, next_d)

    walk(tree.root_node, 0)

    n_ghidra_vars = sum(len(p.findall(stripped)) for p in GHIDRA_ARTIFACT_PATTERNS)
    mean_expr = sum(expr_lens) / max(len(expr_lens), 1)

    # Weighted negative complexity density calibrated to [0, 100] (higher = cleaner, like AutoDecompiler Table III)
    norm_denom = max(loc, 6)
    penalty = (
        2.2 * (n_ghidra_vars / norm_denom)
        + 1.6 * (n_casts / norm_denom)
        + 3.5 * (n_gotos / norm_denom)
        + 1.5 * (n_labels / norm_denom)
        + 1.0 * (n_pointers / norm_denom)
        + 0.4 * (n_bitwise / norm_denom)
        + 0.15 * max(0, max_depth - 4)
        + 0.012 * max(0.0, mean_expr - 35.0)
    )
    score = 100.0 * math.exp(-0.35 * penalty)
    return R2IScore(
        r2i=round(max(0.0, min(100.0, score)), 2),
        loc=loc,
        n_tokens=n_tokens,
        n_vars=len(vars_seen),
        n_ghidra_vars=n_ghidra_vars,
        n_casts=n_casts,
        n_gotos=n_gotos,
        n_pointers=n_pointers,
        n_bitwise=n_bitwise,
        n_branches=n_branches,
        n_loops=n_loops,
        max_depth=max_depth,
        n_dead_labels=n_labels,
        mean_expr_len=round(mean_expr, 1),
    )

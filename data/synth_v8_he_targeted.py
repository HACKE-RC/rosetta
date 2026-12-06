"""Leak-free v8 HumanEval-targeted C corpus generator.

Closes the exact 4 measured distribution gaps between train_rl_v4.jsonl and
HumanEval Track B / HumanEval-FullABI / MBPP / OOD-454:
  1. Long multi-loop string & text state machines (2,000-6,500 chars O2/O3 Ghidra)
  2. Static const .rodata lookup tables & constant string maps (CRC, Base32/64, LUTs)
  3. Heap-allocated malloc/calloc/realloc dynamic builders & qsort comparators
  4. Complex multi-pass nested-loop CFG, DP, and O2/O3 SIMD-vectorized algorithms
  5. Multi-pointer & string-array (char **, int n) ABIs + structured text fuzz seeds

Every generated function is:
  - Standalone C99/C11, deterministic, zero I/O, ASan/UBSan-safe
  - Strictly supported by `decomp_verify.signatures.parse_c_signature`
  - Verified against ALL `datasets_built/eval_*.jsonl` via exact SHA + 5-shingle Jaccard < 0.70
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.synth_algo_v3_gen import COMMON_C_HEADERS, jaccard_sim, token_shingles
from decomp_verify.harness import (
    OUTCOME_OK,
    compile_and_run_single,
    encode_cursor_input,
    generate_seeded_inputs,
)
from decomp_verify.signatures import ParamKind, parse_c_signature


def _item(
    base_id: str,
    family: str,
    func_name: str,
    ref_code: str,
    extra_deps: str = "",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "base_id": base_id,
        "family": family,
        "orig_func_name": func_name,
        "func_name": func_name,
        "ref_code": ref_code.strip() + "\n",
        "extra_deps": extra_deps.strip(),
        "source_slice": "synth_v8_he",
        "source_repo": f"synth_v8/{family}",
        "license": "MIT",
        "tags": list(tags or [family, "synth_v8"]),
    }


# =============================================================================
# Family 1: Long Multi-Loop String & Text State Machines
# =============================================================================
def _gen_family_long_string_fsm() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 1A. Clause/sentence state-machine counters with quote & delimiter awareness
    clause_specs = [
        ("v8_str_clause_upper", "count_upper_clauses", "isupper", ".!?", '"'),
        ("v8_str_clause_digit", "count_digit_clauses", "isdigit", ";.!?", "'"),
        ("v8_str_clause_vowel_lead", "count_vowel_lead_clauses", "VOWEL", ".!?;", '"'),
        ("v8_str_clause_alpha_long", "count_long_word_clauses", "LONGW", ".!?", '"'),
        ("v8_str_clause_multi_tok", "count_multi_tok_clauses", "MULTI", ";,.", "'"),
    ]
    for bid, fn, mode, delims, qch in clause_specs:
        if mode == "isupper":
            cond = "isupper((unsigned char)c)"
            tok_rule = "if (tok_len == 1 && tok_flag) hits++;"
        elif mode == "isdigit":
            cond = "isdigit((unsigned char)c)"
            tok_rule = "if (tok_len >= 2 && tok_flag) hits++;"
        elif mode == "VOWEL":
            cond = "(cl=='a'||cl=='e'||cl=='i'||cl=='o'||cl=='u')"
            tok_rule = "if (tok_len >= 1 && tok_first_ok) hits++;"
        elif mode == "LONGW":
            cond = "isalpha((unsigned char)c)"
            tok_rule = "if (tok_len >= 4 && tok_flag) hits++;"
        else:
            cond = "isalnum((unsigned char)c)"
            tok_rule = "if (words_in_clause >= 2 && tok_flag) hits++;"
        code = f"""
int {fn}(const char *text) {{
    if (!text) return 0;
    int hits = 0;
    int in_quote = 0;
    int at_clause_start = 1;
    int in_tok = 0;
    int tok_len = 0;
    int tok_flag = 0;
    int tok_first_ok = 0;
    int words_in_clause = 0;
    for (int i = 0; text[i] != '\\0'; ++i) {{
        char c = text[i];
        char cl = (char)tolower((unsigned char)c);
        if (c == '\\\\' && in_quote && text[i + 1] != '\\0') {{
            i++;
            continue;
        }}
        if (c == {qch!r}) {{
            in_quote = !in_quote;
            continue;
        }}
        if (!in_quote && strchr("{delims}", c) != NULL) {{
            if (in_tok) {{
                words_in_clause++;
                {tok_rule}
                in_tok = 0;
                tok_len = 0;
                tok_flag = 0;
                tok_first_ok = 0;
            }}
            at_clause_start = 1;
            words_in_clause = 0;
            continue;
        }}
        if (isspace((unsigned char)c)) {{
            if (in_tok) {{
                words_in_clause++;
                if (at_clause_start) {{
                    {tok_rule}
                    at_clause_start = 0;
                }}
                in_tok = 0;
                tok_len = 0;
                tok_flag = 0;
                tok_first_ok = 0;
            }}
            continue;
        }}
        if (!in_tok) {{
            in_tok = 1;
            tok_len = 1;
            tok_first_ok = ({cond}) ? 1 : 0;
            tok_flag = tok_first_ok;
        }} else {{
            tok_len++;
            if ({cond}) tok_flag = 1;
        }}
    }}
    if (in_tok && at_clause_start) {{
        words_in_clause++;
        {tok_rule}
    }}
    return hits;
}}
"""
        items.append(_item(bid, "long_string_fsm", fn, code, tags=["long_string_fsm", "string_buf", "complex_cfg"]))

    # 1B. Multi-delimiter bracket & escape stack validator / depth & mismatch scorer
    bracket_modes = [
        ("v8_str_brack_score", "score_nested_brackets", 0),
        ("v8_str_brack_max_depth", "max_valid_bracket_depth", 1),
        ("v8_str_brack_pair_count", "count_matched_bracket_groups", 2),
        ("v8_str_brack_repair_cost", "min_bracket_mismatch_penalty", 3),
    ]
    for bid, fn, bmode in bracket_modes:
        if bmode == 0:
            ret_expr = "valid ? (score + groups * 3) : -mismatch_count"
        elif bmode == 1:
            ret_expr = "valid ? max_depth : -1"
        elif bmode == 2:
            ret_expr = "valid ? groups : 0"
        else:
            ret_expr = "mismatch_count + top"
        code = f"""
int {fn}(const char *expr) {{
    if (!expr) return 0;
    char stack[128];
    int top = 0;
    int max_depth = 0;
    int groups = 0;
    int score = 0;
    int mismatch_count = 0;
    int in_sq = 0;
    int in_dq = 0;
    int valid = 1;
    for (int i = 0; expr[i] != '\\0'; ++i) {{
        char c = expr[i];
        if (c == '\\\\' && (in_sq || in_dq) && expr[i + 1] != '\\0') {{
            i++;
            continue;
        }}
        if (c == '\\'' && !in_dq) {{
            in_sq = !in_sq;
            continue;
        }}
        if (c == '"' && !in_sq) {{
            in_dq = !in_dq;
            continue;
        }}
        if (in_sq || in_dq) continue;
        if (c == '(' || c == '[' || c == '{{' || c == '<') {{
            if (top < 128) {{
                stack[top++] = c;
                if (top > max_depth) max_depth = top;
            }} else {{
                valid = 0;
                mismatch_count++;
            }}
        }} else if (c == ')' || c == ']' || c == '}}' || c == '>') {{
            char want = (c == ')') ? '(' : (c == ']') ? '[' : (c == '}}') ? '{{' : '<';
            if (top > 0 && stack[top - 1] == want) {{
                top--;
                score += (top + 1);
                if (top == 0) groups++;
            }} else {{
                valid = 0;
                mismatch_count++;
            }}
        }}
    }}
    if (top != 0 || in_sq || in_dq) valid = 0;
    return {ret_expr};
}}
"""
        items.append(_item(bid, "long_string_fsm", fn, code, tags=["long_string_fsm", "string_buf", "complex_cfg"]))

    # 1C. Rich string-to-out_buf transformers (void fn(const char *src, char *out))
    # Every single one uses bounded writes and clean out[w] = '\0'
    for idx, (bid, fn, shift_v, shift_c, flip_case) in enumerate([
        ("v8_str_xform_rot3", "transform_text_rot3", 3, 1, 1),
        ("v8_str_xform_rot5", "transform_text_rot5", 5, 2, 0),
        ("v8_str_xform_vow_shift", "shift_vowels_and_fold", 2, 0, 1),
        ("v8_str_xform_cons_shift", "shift_consonants_and_fold", 0, 4, 1),
        ("v8_str_xform_mirror_case", "mirror_alpha_and_digits", 7, 3, 1),
    ]):
        code = f"""
void {fn}(const char *src, char *out) {{
    if (!out) return;
    if (!src) {{
        out[0] = '\\0';
        return;
    }}
    static const char VOWELS[] = "aeiouAEIOU";
    int w = 0;
    int word_idx = 0;
    int in_word = 0;
    for (int i = 0; src[i] != '\\0' && w < 220; ++i) {{
        unsigned char uc = (unsigned char)src[i];
        char c = (char)uc;
        if (isalpha(uc)) {{
            if (!in_word) {{
                in_word = 1;
                word_idx++;
            }}
            int is_v = (strchr(VOWELS, c) != NULL);
            int base = isupper(uc) ? 'A' : 'a';
            int off = (c - base);
            int delta = is_v ? ({shift_v} + (word_idx & 1)) : ({shift_c} + (word_idx % 3));
            char nc = (char)(base + ((off + delta) % 26));
            if ({flip_case}) {{
                nc = isupper((unsigned char)nc) ? (char)tolower((unsigned char)nc) : (char)toupper((unsigned char)nc);
            }}
            out[w++] = nc;
        }} else if (isdigit(uc)) {{
            int d = (c - '0' + {idx + 3}) % 10;
            out[w++] = (char)('0' + d);
            in_word = 1;
        }} else {{
            if (isspace(uc)) {{
                if (w > 0 && out[w - 1] != ' ') out[w++] = ' ';
                in_word = 0;
            }} else {{
                out[w++] = c;
                in_word = 0;
            }}
        }}
    }}
    while (w > 0 && out[w - 1] == ' ') w--;
    out[w] = '\\0';
}}
"""
        items.append(_item(bid, "long_string_fsm", fn, code, tags=["long_string_fsm", "rodata_global", "string_buf"]))

    # 1D. Case/identifier converters (snake <-> camel <-> kebab <-> reverse-each-word)
    ident_variants = [
        ("v8_str_camel_to_snake", "convert_camel_to_snake", """
void convert_camel_to_snake(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int w = 0;
    int prev_lower = 0;
    int prev_sep = 1;
    for (int i = 0; src[i] != '\\0' && w < 220; ++i) {
        unsigned char uc = (unsigned char)src[i];
        if (isupper(uc)) {
            if (prev_lower && !prev_sep && w < 219) {
                out[w++] = '_';
            } else if (i > 0 && isupper((unsigned char)src[i - 1]) && src[i + 1] != '\\0' && islower((unsigned char)src[i + 1]) && !prev_sep && w < 219) {
                out[w++] = '_';
            }
            out[w++] = (char)tolower(uc);
            prev_lower = 0;
            prev_sep = 0;
        } else if (isalnum(uc)) {
            out[w++] = (char)tolower(uc);
            prev_lower = islower(uc) || isdigit(uc);
            prev_sep = 0;
        } else {
            if (!prev_sep && w < 219) {
                out[w++] = '_';
                prev_sep = 1;
            }
            prev_lower = 0;
        }
    }
    while (w > 0 && out[w - 1] == '_') w--;
    out[w] = '\\0';
}"""),
        ("v8_str_snake_to_camel", "convert_snake_to_camel", """
void convert_snake_to_camel(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int w = 0;
    int cap_next = 0;
    int started = 0;
    for (int i = 0; src[i] != '\\0' && w < 220; ++i) {
        unsigned char uc = (unsigned char)src[i];
        if (uc == '_' || uc == '-' || isspace(uc)) {
            if (started) cap_next = 1;
        } else if (isalnum(uc)) {
            if (!started) {
                out[w++] = (char)tolower(uc);
                started = 1;
                cap_next = 0;
            } else if (cap_next) {
                out[w++] = (char)toupper(uc);
                cap_next = 0;
            } else {
                out[w++] = (char)tolower(uc);
            }
        }
    }
    out[w] = '\\0';
}"""),
        ("v8_str_rev_words_inplace", "reverse_words_keep_punct", """
void reverse_words_keep_punct(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int n = (int)strlen(src);
    if (n > 220) n = 220;
    memcpy(out, src, (size_t)n);
    out[n] = '\\0';
    int i = 0;
    while (i < n) {
        while (i < n && !isalnum((unsigned char)out[i])) i++;
        int start = i;
        while (i < n && isalnum((unsigned char)out[i])) i++;
        int end = i - 1;
        while (start < end) {
            char tmp = out[start];
            out[start] = out[end];
            out[end] = tmp;
            start++;
            end--;
        }
    }
}"""),
        ("v8_str_sort_each_word", "sort_chars_inside_words", """
void sort_chars_inside_words(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int n = (int)strlen(src);
    if (n > 220) n = 220;
    memcpy(out, src, (size_t)n);
    out[n] = '\\0';
    int i = 0;
    while (i < n) {
        while (i < n && !isalpha((unsigned char)out[i])) i++;
        int s = i;
        while (i < n && isalpha((unsigned char)out[i])) i++;
        for (int a = s + 1; a < i; ++a) {
            char key = out[a];
            int b = a - 1;
            while (b >= s && (unsigned char)out[b] > (unsigned char)key) {
                out[b + 1] = out[b];
                b--;
            }
            out[b + 1] = key;
        }
    }
}"""),
        ("v8_str_rle_encode_buf", "rle_compress_ascii", """
void rle_compress_ascii(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int w = 0;
    int i = 0;
    while (src[i] != '\\0' && w < 210) {
        char ch = src[i];
        int cnt = 1;
        while (src[i + cnt] == ch && cnt < 99) cnt++;
        out[w++] = ch;
        if (cnt >= 2) {
            if (cnt >= 10 && w < 214) {
                out[w++] = (char)('0' + (cnt / 10));
                out[w++] = (char)('0' + (cnt % 10));
            } else if (w < 215) {
                out[w++] = (char)('0' + cnt);
            }
        }
        i += cnt;
    }
    out[w] = '\\0';
}"""),
        ("v8_str_strip_comments_ws", "strip_hash_comments_and_compact", """
void strip_hash_comments_and_compact(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int w = 0;
    int in_comment = 0;
    int in_quote = 0;
    int need_space = 0;
    for (int i = 0; src[i] != '\\0' && w < 220; ++i) {
        char c = src[i];
        if (in_comment) {
            if (c == '\\n' || c == ';') {
                in_comment = 0;
                if (w > 0) need_space = 1;
            }
            continue;
        }
        if (c == '"') {
            if (need_space && w > 0 && w < 219) out[w++] = ' ';
            need_space = 0;
            in_quote = !in_quote;
            out[w++] = c;
            continue;
        }
        if (!in_quote && c == '#') {
            in_comment = 1;
            continue;
        }
        if (!in_quote && isspace((unsigned char)c)) {
            if (w > 0) need_space = 1;
            continue;
        }
        if (need_space && w < 219) {
            out[w++] = ' ';
            need_space = 0;
        }
        out[w++] = c;
    }
    out[w] = '\\0';
}"""),
        ("v8_str_url_escape_safe", "percent_encode_unsafe_ascii", """
void percent_encode_unsafe_ascii(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    static const char HEX[] = "0123456789ABCDEF";
    int w = 0;
    for (int i = 0; src[i] != '\\0' && w < 216; ++i) {
        unsigned char c = (unsigned char)src[i];
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out[w++] = (char)c;
        } else if (c == ' ') {
            out[w++] = '+';
        } else if (w + 3 < 220) {
            out[w++] = '%';
            out[w++] = HEX[(c >> 4) & 0xF];
            out[w++] = HEX[c & 0xF];
        }
    }
    out[w] = '\\0';
}"""),
        ("v8_str_dedup_words_buf", "dedup_adjacent_ci_words", """
void dedup_adjacent_ci_words(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    char prev[64];
    int prev_len = 0;
    int w = 0;
    int i = 0;
    while (src[i] != '\\0' && w < 218) {
        while (src[i] != '\\0' && isspace((unsigned char)src[i])) i++;
        if (src[i] == '\\0') break;
        char cur[64];
        int clen = 0;
        int start = i;
        while (src[i] != '\\0' && !isspace((unsigned char)src[i])) {
            if (clen < 63) cur[clen++] = (char)tolower((unsigned char)src[i]);
            i++;
        }
        int same = (clen == prev_len);
        for (int k = 0; same && k < clen; ++k) {
            if (cur[k] != prev[k]) same = 0;
        }
        if (!same) {
            if (w > 0 && w < 218) out[w++] = ' ';
            int raw_len = i - start;
            for (int k = 0; k < raw_len && w < 218; ++k) out[w++] = src[start + k];
            memcpy(prev, cur, (size_t)clen);
            prev_len = clen;
        }
    }
    out[w] = '\\0';
}"""),
    ]
    for bid, fn, code in ident_variants:
        items.append(_item(bid, "long_string_fsm", fn, code, tags=["long_string_fsm", "string_buf", "complex_cfg"]))

    # 1E. Two-string DP / matching / distance / glob / edit-distance
    two_str_variants = [
        ("v8_str_edit_dist", "bounded_levenshtein_dist", """
int bounded_levenshtein_dist(const char *a, const char *b) {
    if (!a && !b) return 0;
    if (!a) return (int)strlen(b);
    if (!b) return (int)strlen(a);
    int na = (int)strlen(a);
    int nb = (int)strlen(b);
    if (na > 60) na = 60;
    if (nb > 60) nb = 60;
    int prev[64], cur[64];
    for (int j = 0; j <= nb; ++j) prev[j] = j;
    for (int i = 1; i <= na; ++i) {
        cur[0] = i;
        for (int j = 1; j <= nb; ++j) {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            int del = prev[j] + 1;
            int ins = cur[j - 1] + 1;
            int sub = prev[j - 1] + cost;
            int best = del < ins ? del : ins;
            if (sub < best) best = sub;
            cur[j] = best;
        }
        for (int j = 0; j <= nb; ++j) prev[j] = cur[j];
    }
    return prev[nb];
}"""),
        ("v8_str_lcs_len", "longest_common_subseq_len", """
int longest_common_subseq_len(const char *a, const char *b) {
    if (!a || !b) return 0;
    int na = (int)strlen(a);
    int nb = (int)strlen(b);
    if (na > 60) na = 60;
    if (nb > 60) nb = 60;
    int prev[64], cur[64];
    memset(prev, 0, sizeof(prev));
    for (int i = 1; i <= na; ++i) {
        cur[0] = 0;
        for (int j = 1; j <= nb; ++j) {
            if (tolower((unsigned char)a[i - 1]) == tolower((unsigned char)b[j - 1])) {
                cur[j] = prev[j - 1] + 1;
            } else {
                cur[j] = prev[j] > cur[j - 1] ? prev[j] : cur[j - 1];
            }
        }
        for (int j = 0; j <= nb; ++j) prev[j] = cur[j];
    }
    return prev[nb];
}"""),
        ("v8_str_glob_match", "wildcard_glob_match", """
int wildcard_glob_match(const char *pattern, const char *text) {
    if (!pattern || !text) return 0;
    int pi = 0, ti = 0;
    int star_p = -1, star_t = 0;
    while (text[ti] != '\\0') {
        if (pattern[pi] == '?' || pattern[pi] == text[ti]) {
            pi++;
            ti++;
        } else if (pattern[pi] == '*') {
            star_p = pi++;
            star_t = ti;
        } else if (star_p != -1) {
            pi = star_p + 1;
            ti = ++star_t;
        } else {
            return 0;
        }
    }
    while (pattern[pi] == '*') pi++;
    return pattern[pi] == '\\0' ? 1 : 0;
}"""),
        ("v8_str_longest_common_substr", "longest_common_substring_len", """
int longest_common_substring_len(const char *a, const char *b) {
    if (!a || !b) return 0;
    int na = (int)strlen(a);
    int nb = (int)strlen(b);
    if (na > 60) na = 60;
    if (nb > 60) nb = 60;
    int prev[64], cur[64];
    memset(prev, 0, sizeof(prev));
    int best = 0;
    for (int i = 1; i <= na; ++i) {
        cur[0] = 0;
        for (int j = 1; j <= nb; ++j) {
            if (a[i - 1] == b[j - 1]) {
                cur[j] = prev[j - 1] + 1;
                if (cur[j] > best) best = cur[j];
            } else {
                cur[j] = 0;
            }
        }
        for (int j = 0; j <= nb; ++j) prev[j] = cur[j];
    }
    return best;
}"""),
        ("v8_str_anagram_diff", "min_steps_to_anagram_ci", """
int min_steps_to_anagram_ci(const char *a, const char *b) {
    if (!a || !b) return 0;
    int freq[26];
    memset(freq, 0, sizeof(freq));
    for (int i = 0; a[i] != '\\0'; ++i) {
        unsigned char c = (unsigned char)a[i];
        if (isalpha(c)) freq[tolower(c) - 'a']++;
    }
    for (int i = 0; b[i] != '\\0'; ++i) {
        unsigned char c = (unsigned char)b[i];
        if (isalpha(c)) freq[tolower(c) - 'a']--;
    }
    int pos = 0, neg = 0;
    for (int i = 0; i < 26; ++i) {
        if (freq[i] > 0) pos += freq[i];
        else neg -= freq[i];
    }
    return pos > neg ? pos : neg;
}"""),
        ("v8_str_subseq_count", "count_occurrences_ci_nonoverlap", """
int count_occurrences_ci_nonoverlap(const char *hay, const char *needle) {
    if (!hay || !needle) return 0;
    int nh = (int)strlen(hay);
    int nn = (int)strlen(needle);
    if (nn == 0 || nn > nh) return 0;
    int cnt = 0;
    int i = 0;
    while (i <= nh - nn) {
        int ok = 1;
        for (int j = 0; j < nn; ++j) {
            if (tolower((unsigned char)hay[i + j]) != tolower((unsigned char)needle[j])) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            cnt++;
            i += nn;
        } else {
            i++;
        }
    }
    return cnt;
}"""),
    ]
    for bid, fn, code in two_str_variants:
        items.append(_item(bid, "long_string_fsm", fn, code, tags=["long_string_fsm", "string_buf", "complex_cfg"]))

    # 1F. Numeric / CSV / INI / expression parsers
    parsers = [
        ("v8_str_csv_sum", "sum_csv_signed_ints", """
int sum_csv_signed_ints(const char *csv) {
    if (!csv) return 0;
    int total = 0;
    int i = 0;
    while (csv[i] != '\\0') {
        while (csv[i] != '\\0' && (csv[i] == ',' || csv[i] == ';' || isspace((unsigned char)csv[i]))) i++;
        if (csv[i] == '\\0') break;
        int sign = 1;
        if (csv[i] == '-') { sign = -1; i++; }
        else if (csv[i] == '+') { i++; }
        int has_d = 0;
        unsigned int acc = 0;
        while (isdigit((unsigned char)csv[i])) {
            has_d = 1;
            if (acc < 100000000U) acc = acc * 10U + (unsigned int)(csv[i] - '0');
            i++;
        }
        if (has_d) total += sign * (int)acc;
        while (csv[i] != '\\0' && csv[i] != ',' && csv[i] != ';') i++;
    }
    return total;
}"""),
        ("v8_str_eval_add_mul", "eval_simple_arith_expr", """
int eval_simple_arith_expr(const char *s) {
    if (!s) return 0;
    int acc = 0;
    int term = 0;
    int has_term = 0;
    char pending_op = '+';
    int i = 0;
    while (s[i] != '\\0') {
        while (isspace((unsigned char)s[i])) i++;
        if (s[i] == '\\0') break;
        int num = 0;
        int got = 0;
        while (isdigit((unsigned char)s[i])) {
            got = 1;
            if (num < 100000) num = num * 10 + (s[i] - '0');
            i++;
        }
        if (got) {
            if (!has_term) { term = num; has_term = 1; }
            else if (pending_op == '*') term = (term % 100000) * num;
            else if (pending_op == '/') term = (num != 0) ? (term / num) : 0;
            else if (pending_op == '-') { acc += term; term = -num; }
            else { acc += term; term = num; }
            pending_op = '+';
        } else {
            char op = s[i++];
            if (op == '+' || op == '-' || op == '*' || op == '/') pending_op = op;
        }
    }
    return acc + term;
}"""),
        ("v8_str_ipv4_parse", "parse_ipv4_packed_u32", """
uint32_t parse_ipv4_packed_u32(const char *ip) {
    if (!ip) return 0;
    uint32_t octets[4] = {0, 0, 0, 0};
    int part = 0;
    int i = 0;
    while (ip[i] != '\\0' && part < 4) {
        if (!isdigit((unsigned char)ip[i])) return 0;
        unsigned int val = 0;
        int digits = 0;
        while (isdigit((unsigned char)ip[i])) {
            val = val * 10U + (unsigned int)(ip[i] - '0');
            digits++;
            i++;
            if (digits > 3 || val > 255U) return 0;
        }
        octets[part++] = (uint32_t)val;
        if (part < 4) {
            if (ip[i] != '.') return 0;
            i++;
        }
    }
    if (part != 4 || ip[i] != '\\0') return 0;
    return (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3];
}"""),
        ("v8_str_hex_decode_sum", "sum_hex_tokens_in_text", """
uint32_t sum_hex_tokens_in_text(const char *s) {
    if (!s) return 0;
    uint32_t total = 0;
    int i = 0;
    while (s[i] != '\\0') {
        if (s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
            i += 2;
            uint32_t v = 0;
            int cnt = 0;
            while (isxdigit((unsigned char)s[i]) && cnt < 8) {
                char c = s[i++];
                uint32_t d = (c >= '0' && c <= '9') ? (uint32_t)(c - '0')
                           : (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10)
                           : (uint32_t)(c - 'A' + 10);
                v = (v << 4) | d;
                cnt++;
            }
            if (cnt > 0) total += v;
        } else {
            i++;
        }
    }
    return total;
}"""),
        ("v8_str_semver_cmp", "compare_semver_strings", """
int compare_semver_strings(const char *a, const char *b) {
    if (!a && !b) return 0;
    if (!a) return -1;
    if (!b) return 1;
    int ia = 0, ib = 0;
    for (int field = 0; field < 4; ++field) {
        int va = 0, vb = 0;
        while (a[ia] != '\\0' && !isdigit((unsigned char)a[ia]) && a[ia] != '.') ia++;
        while (isdigit((unsigned char)a[ia])) { if (va < 100000) va = va * 10 + (a[ia] - '0'); ia++; }
        if (a[ia] == '.') ia++;
        while (b[ib] != '\\0' && !isdigit((unsigned char)b[ib]) && b[ib] != '.') ib++;
        while (isdigit((unsigned char)b[ib])) { if (vb < 100000) vb = vb * 10 + (b[ib] - '0'); ib++; }
        if (b[ib] == '.') ib++;
        if (va != vb) return va < vb ? -1 : 1;
        if (a[ia] == '\\0' && b[ib] == '\\0') break;
    }
    return 0;
}"""),
        ("v8_str_longest_palin_word", "longest_palindrome_span_len", """
int longest_palindrome_span_len(const char *s) {
    if (!s) return 0;
    int n = (int)strlen(s);
    if (n == 0) return 0;
    if (n > 120) n = 120;
    int best = 1;
    for (int center = 0; center < n; ++center) {
        int l = center, r = center;
        while (l >= 0 && r < n && tolower((unsigned char)s[l]) == tolower((unsigned char)s[r])) {
            int span = r - l + 1;
            if (span > best) best = span;
            l--; r++;
        }
        l = center; r = center + 1;
        while (l >= 0 && r < n && tolower((unsigned char)s[l]) == tolower((unsigned char)s[r])) {
            int span = r - l + 1;
            if (span > best) best = span;
            l--; r++;
        }
    }
    return best;
}"""),
    ]
    for bid, fn, code in parsers:
        items.append(_item(bid, "long_string_fsm", fn, code, tags=["long_string_fsm", "string_buf", "complex_cfg"]))

    return items


# =============================================================================
# Family 2: Static Const .rodata Lookup Tables & Constant String Maps
# =============================================================================
def _gen_family_rodata_lut() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 2A. Parameterized CRC-8 / CRC-16 / CRC-32 nibble-table checksums (explicit static const .rodata LUTs!)
    crc8_polys = [
        ("v8_lut_crc8_smbus", "crc8_smbus_lut", 0x07, 0x00),
        ("v8_lut_crc8_maxim", "crc8_maxim_lut", 0x31, 0xFF),
        ("v8_lut_crc8_autosar", "crc8_autosar_lut", 0x2F, 0xFF),
        ("v8_lut_crc8_rohc", "crc8_rohc_lut", 0x9B, 0x00),
    ]
    for bid, fn, poly, init in crc8_polys:
        tbl = []
        for nib in range(16):
            c = nib << 4
            for _ in range(4):
                c = ((c << 1) ^ poly) & 0xFF if (c & 0x80) else ((c << 1) & 0xFF)
            tbl.append(f"0x{c:02X}U")
        tbl_s = ", ".join(tbl)
        code = f"""
uint8_t {fn}(const uint8_t *buf, int n) {{
    static const uint8_t LUT[16] = {{ {tbl_s} }};
    if (!buf || n <= 0) return {init}U;
    uint8_t crc = {init}U;
    for (int i = 0; i < n; ++i) {{
        crc ^= buf[i];
        crc = (uint8_t)((crc << 4) ^ LUT[(crc >> 4) & 0x0FU]);
        crc = (uint8_t)((crc << 4) ^ LUT[(crc >> 4) & 0x0FU]);
    }}
    return crc;
}}
"""
        items.append(_item(bid, "rodata_lut", fn, code, tags=["rodata_lut", "rodata_global"]))

    crc16_polys = [
        ("v8_lut_crc16_ccitt", "crc16_ccitt_nib", 0x1021, 0xFFFF),
        ("v8_lut_crc16_xmodem", "crc16_xmodem_nib", 0x1021, 0x0000),
        ("v8_lut_crc16_dnp", "crc16_dnp_nib", 0x3D65, 0xFFFF),
        ("v8_lut_crc16_t10", "crc16_t10_nib", 0x8BB7, 0x0000),
    ]
    for bid, fn, poly, init in crc16_polys:
        tbl = []
        for nib in range(16):
            c = nib << 12
            for _ in range(4):
                c = ((c << 1) ^ poly) & 0xFFFF if (c & 0x8000) else ((c << 1) & 0xFFFF)
            tbl.append(f"0x{c:04X}U")
        tbl_s = ", ".join(tbl)
        code = f"""
uint16_t {fn}(const uint8_t *data, int len) {{
    static const uint16_t TBL[16] = {{ {tbl_s} }};
    if (!data || len <= 0) return {init}U;
    uint16_t crc = {init}U;
    for (int i = 0; i < len; ++i) {{
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        crc = (uint16_t)((crc << 4) ^ TBL[(crc >> 12) & 0x0FU]);
        crc = (uint16_t)((crc << 4) ^ TBL[(crc >> 12) & 0x0FU]);
    }}
    return crc;
}}
"""
        items.append(_item(bid, "rodata_lut", fn, code, tags=["rodata_lut", "rodata_global"]))

    crc32_polys = [
        ("v8_lut_crc32_ieee", "crc32_ieee_nibble", 0xEDB88320),
        ("v8_lut_crc32c_cast", "crc32c_castagnoli_nibble", 0x82F63B78),
        ("v8_lut_crc32k_koop", "crc32k_koopman_nibble", 0xEB31D82E),
    ]
    for bid, fn, rpoly in crc32_polys:
        tbl = []
        for nib in range(16):
            c = nib
            for _ in range(4):
                c = ((c >> 1) ^ rpoly) if (c & 1) else (c >> 1)
            tbl.append(f"0x{c:08X}U")
        tbl_s = ", ".join(tbl)
        code = f"""
uint32_t {fn}(const uint8_t *buf, int len) {{
    static const uint32_t T[16] = {{ {tbl_s} }};
    if (!buf || len <= 0) return 0U;
    uint32_t crc = 0xFFFFFFFFU;
    for (int i = 0; i < len; ++i) {{
        crc ^= (uint32_t)buf[i];
        crc = (crc >> 4) ^ T[crc & 0x0FU];
        crc = (crc >> 4) ^ T[crc & 0x0FU];
    }}
    return ~crc;
}}
"""
        items.append(_item(bid, "rodata_lut", fn, code, tags=["rodata_lut", "rodata_global"]))

    # 2B. Base64 / Base32 / Roman / Scrabble / Morse / Calendar .rodata LUT encoders & scorers
    lut_funcs = [
        ("v8_lut_base64_enc", "encode_base64_buf", """
void encode_base64_buf(const char *src, char *out) {
    static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int n = (int)strlen(src);
    if (n > 150) n = 150;
    int w = 0;
    for (int i = 0; i < n; i += 3) {
        uint32_t a = (uint8_t)src[i];
        uint32_t b = (i + 1 < n) ? (uint8_t)src[i + 1] : 0U;
        uint32_t c = (i + 2 < n) ? (uint8_t)src[i + 2] : 0U;
        uint32_t triple = (a << 16) | (b << 8) | c;
        out[w++] = B64[(triple >> 18) & 63U];
        out[w++] = B64[(triple >> 12) & 63U];
        out[w++] = (i + 1 < n) ? B64[(triple >> 6) & 63U] : '=';
        out[w++] = (i + 2 < n) ? B64[triple & 63U] : '=';
    }
    out[w] = '\\0';
}"""),
        ("v8_lut_base32_enc", "encode_base32_buf", """
void encode_base32_buf(const char *src, char *out) {
    static const char B32[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    int n = (int)strlen(src);
    if (n > 120) n = 120;
    int w = 0;
    uint32_t buf = 0;
    int bits = 0;
    for (int i = 0; i < n && w < 210; ++i) {
        buf = (buf << 8) | (uint8_t)src[i];
        bits += 8;
        while (bits >= 5 && w < 210) {
            bits -= 5;
            out[w++] = B32[(buf >> bits) & 31U];
        }
    }
    if (bits > 0 && w < 210) {
        out[w++] = B32[(buf << (5 - bits)) & 31U];
    }
    out[w] = '\\0';
}"""),
        ("v8_lut_roman_encode", "int_to_roman_lut", """
void int_to_roman_lut(int num, char *out) {
    static const int VALS[13] = {1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1};
    static const char *const SYMS[13] = {"M", "CM", "D", "CD", "C", "XC", "L", "XL", "X", "IX", "V", "IV", "I"};
    if (!out) return;
    if (num <= 0) { out[0] = '\\0'; return; }
    if (num > 3999) num = 3999;
    int w = 0;
    for (int i = 0; i < 13 && num > 0; ++i) {
        while (num >= VALS[i] && w < 60) {
            const char *p = SYMS[i];
            while (*p && w < 60) out[w++] = *p++;
            num -= VALS[i];
        }
    }
    out[w] = '\\0';
}"""),
        ("v8_lut_roman_decode", "roman_to_int_lut", """
int roman_to_int_lut(const char *s) {
    static const int MAP[26] = {
        0, 0, 100, 500, 0, 0, 0, 0, 1, 0, 0, 50, 1000,
        0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 10, 0, 0
    };
    if (!s) return 0;
    int total = 0;
    int prev = 0;
    int n = (int)strlen(s);
    for (int i = n - 1; i >= 0; --i) {
        unsigned char c = (unsigned char)s[i];
        if (!isalpha(c)) continue;
        int v = MAP[toupper(c) - 'A'];
        if (v < prev) total -= v;
        else total += v;
        prev = v;
    }
    return total;
}"""),
        ("v8_lut_scrabble_score", "score_word_scrabble_bonus", """
int score_word_scrabble_bonus(const char *s) {
    static const int PTS[26] = {
        1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3,
        1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10
    };
    if (!s) return 0;
    int total = 0;
    int word_sum = 0;
    int word_len = 0;
    for (int i = 0; ; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {
            int p = PTS[tolower(c) - 'a'];
            if (isupper(c)) p *= 2;
            word_sum += p;
            word_len++;
        } else {
            if (word_len >= 7) word_sum += 15;
            else if (word_len >= 5) word_sum += 5;
            total += word_sum;
            word_sum = 0;
            word_len = 0;
            if (c == '\\0') break;
        }
    }
    return total;
}"""),
        ("v8_lut_morse_cost", "morse_signal_duration", """
int morse_signal_duration(const char *s) {
    static const uint8_t DUR[26] = {
        5, 9, 11, 7, 1, 9, 9, 7, 3, 13, 9, 9, 7,
        5, 11, 11, 13, 7, 5, 3, 7, 9, 9, 11, 13, 11
    };
    static const uint8_t DIG[10] = {19, 17, 15, 13, 11, 9, 11, 13, 15, 17};
    if (!s) return 0;
    int units = 0;
    int in_word = 0;
    for (int i = 0; s[i] != '\\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {
            if (in_word) units += 3;
            units += DUR[tolower(c) - 'a'];
            in_word = 1;
        } else if (isdigit(c)) {
            if (in_word) units += 3;
            units += DIG[c - '0'];
            in_word = 1;
        } else if (isspace(c)) {
            if (in_word) { units += 7; in_word = 0; }
        }
    }
    return units;
}"""),
        ("v8_lut_day_of_year", "calendar_day_of_year", """
int calendar_day_of_year(int year, int month, int day) {
    static const int MDAYS[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12 || day < 1) return -1;
    int leap = ((year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)) ? 1 : 0;
    int maxd = MDAYS[month - 1] + ((month == 2) ? leap : 0);
    if (day > maxd) return -1;
    int doy = day;
    for (int m = 0; m < month - 1; ++m) {
        doy += MDAYS[m];
        if (m == 1) doy += leap;
    }
    return doy;
}"""),
        ("v8_lut_weekday_sakamoto", "calendar_weekday_index", """
int calendar_weekday_index(int y, int m, int d) {
    static const int T[12] = {0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4};
    if (m < 1 || m > 12 || d < 1 || d > 31) return -1;
    if (y < 1 || y > 9999) y = ((y % 400) + 400) % 400 + 2000;
    if (m < 3) y -= 1;
    int w = (y + y / 4 - y / 100 + y / 400 + T[m - 1] + d) % 7;
    return w < 0 ? w + 7 : w;
}"""),
        ("v8_lut_soundex_code", "compute_soundex_buf", """
void compute_soundex_buf(const char *name, char *out) {
    static const char CODE[26] = {
        '0', '1', '2', '3', '0', '1', '2', '0', '0', '2', '2', '4', '5',
        '5', '0', '1', '2', '6', '2', '3', '0', '1', '0', '2', '0', '2'
    };
    if (!out) return;
    if (!name || !isalpha((unsigned char)name[0])) {
        strcpy(out, "0000");
        return;
    }
    out[0] = (char)toupper((unsigned char)name[0]);
    char prev = CODE[toupper((unsigned char)name[0]) - 'A'];
    int w = 1;
    for (int i = 1; name[i] != '\\0' && w < 4; ++i) {
        unsigned char c = (unsigned char)name[i];
        if (!isalpha(c)) continue;
        char cd = CODE[toupper(c) - 'A'];
        if (cd != '0' && cd != prev) {
            out[w++] = cd;
        }
        if (cd != '0' || (toupper(c) != 'H' && toupper(c) != 'W')) prev = cd;
    }
    while (w < 4) out[w++] = '0';
    out[4] = '\\0';
}"""),
        ("v8_lut_poly_spline_f64", "eval_piecewise_cubic_lut", """
double eval_piecewise_cubic_lut(const double *xs, int n) {
    static const double C0[4] = {0.25, -0.5, 1.125, 0.75};
    static const double C1[4] = {1.5, 0.75, -0.25, 0.125};
    static const double C2[4] = {-0.125, 0.5, 0.25, -0.0625};
    if (!xs || n <= 0) return 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = xs[i];
        if (!isfinite(x)) continue;
        if (x > 100.0) x = 100.0;
        if (x < -100.0) x = -100.0;
        int seg = (x < -2.0) ? 0 : (x < 0.0) ? 1 : (x < 2.0) ? 2 : 3;
        double t = x - (double)(seg - 1);
        acc += C0[seg] + t * (C1[seg] + t * C2[seg]);
    }
    return acc;
}"""),
        ("v8_lut_sbox_mix", "feistel_sbox_checksum", """
uint32_t feistel_sbox_checksum(const uint8_t *data, int n, uint32_t key) {
    static const uint8_t SBOX[16] = {
        0xE, 0x4, 0xD, 0x1, 0x2, 0xF, 0xB, 0x8,
        0x3, 0xA, 0x6, 0xC, 0x5, 0x9, 0x0, 0x7
    };
    if (!data || n <= 0) return key;
    uint32_t state = key ^ 0xA5A55A5AU;
    for (int i = 0; i < n; ++i) {
        uint8_t b = data[i];
        uint8_t hi = SBOX[(b >> 4) & 0xFU];
        uint8_t lo = SBOX[b & 0xFU];
        uint32_t mixed = ((uint32_t)hi << 4) | (uint32_t)lo;
        state = ((state << 5) | (state >> 27)) ^ (mixed + (uint32_t)i * 17U);
    }
    return state;
}"""),
        ("v8_lut_kw_token_score", "score_c_keywords_in_text", """
int score_c_keywords_in_text(const char *src) {
    static const char *const KWS[10] = {
        "if", "else", "for", "while", "return", "int", "char", "void", "break", "switch"
    };
    static const int WTS[10] = {2, 2, 3, 3, 4, 1, 1, 1, 5, 6};
    if (!src) return 0;
    int score = 0;
    int i = 0;
    while (src[i] != '\\0') {
        while (src[i] != '\\0' && !isalpha((unsigned char)src[i]) && src[i] != '_') i++;
        int s = i;
        while (isalnum((unsigned char)src[i]) || src[i] == '_') i++;
        int len = i - s;
        if (len >= 2 && len <= 8) {
            for (int k = 0; k < 10; ++k) {
                if ((int)strlen(KWS[k]) == len && strncmp(src + s, KWS[k], (size_t)len) == 0) {
                    score += WTS[k];
                    break;
                }
            }
        }
    }
    return score;
}"""),
    ]
    for bid, fn, code in lut_funcs:
        items.append(_item(bid, "rodata_lut", fn, code, tags=["rodata_lut", "rodata_global", "string_buf"]))

    # 2C. Parameterized static-table affine/weight-map array scorers (12 more .rodata table variants)
    for k in range(1, 9):
        w_vals = ", ".join(str(((i * (k * 3 + 5) + k * 7) % 19) - 9) for i in range(16))
        code = f"""
int weighted_mod16_pipeline_{k}(const int *arr, int n) {{
    static const int WT[16] = {{ {w_vals} }};
    if (!arr || n <= 0) return 0;
    int sum = 0;
    int streak = 0;
    for (int i = 0; i < n; ++i) {{
        int v = arr[i];
        int bucket = ((v % 16) + 16) & 15;
        int contrib = WT[bucket] * (1 + (streak > 4 ? 4 : streak));
        if (v >= 0) {{
            sum += contrib;
            streak++;
        }} else {{
            sum -= contrib / 2;
            streak = 0;
        }}
    }}
    return sum;
}}
"""
        items.append(_item(f"v8_lut_wtmod_{k}", "rodata_lut", f"weighted_mod16_pipeline_{k}", code, tags=["rodata_lut", "rodata_global"]))

    return items


# =============================================================================
# Family 3: Heap-Allocated malloc/calloc/realloc Dynamic Builders & qsort
# =============================================================================
def _gen_family_heap_builders() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    heap_funcs = [
        ("v8_heap_dedup_sort", "dedup_and_sort_ints", """
static int cmp_i32_asc_v8a(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int *dedup_and_sort_ints(const int *arr, int n, int *out_len) {
    if (out_len) *out_len = 0;
    if (!arr || n <= 0) return NULL;
    int *buf = (int *)malloc((size_t)n * sizeof(int));
    if (!buf) return NULL;
    memcpy(buf, arr, (size_t)n * sizeof(int));
    qsort(buf, (size_t)n, sizeof(int), cmp_i32_asc_v8a);
    int w = 0;
    for (int i = 0; i < n; ++i) {
        if (w == 0 || buf[i] != buf[w - 1]) buf[w++] = buf[i];
    }
    if (out_len) *out_len = w;
    return buf;
}"""),
        ("v8_heap_filter_even_desc", "filter_even_sort_desc", """
static int cmp_i32_desc_v8b(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (vb > va) - (vb < va);
}
int *filter_even_sort_desc(const int *arr, int n, int *out_len) {
    if (out_len) *out_len = 0;
    if (!arr || n <= 0) return NULL;
    int cap = 8;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) return NULL;
    int w = 0;
    for (int i = 0; i < n; ++i) {
        if ((arr[i] & 1) == 0) {
            if (w == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); return NULL; }
                res = tmp;
            }
            res[w++] = arr[i];
        }
    }
    if (w > 1) qsort(res, (size_t)w, sizeof(int), cmp_i32_desc_v8b);
    if (out_len) *out_len = w;
    return res;
}"""),
        ("v8_heap_intersect_sorted", "intersect_two_arrays_unique", """
static int cmp_i32_asc_v8c(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int *intersect_two_arrays_unique(const int *a, int na, const int *b, int nb, int *out_len) {
    if (out_len) *out_len = 0;
    if (!a || !b || na <= 0 || nb <= 0) return NULL;
    int *ca = (int *)malloc((size_t)na * sizeof(int));
    int *cb = (int *)malloc((size_t)nb * sizeof(int));
    int cap = na < nb ? na : nb;
    int *out = (int *)malloc((size_t)cap * sizeof(int));
    if (!ca || !cb || !out) { free(ca); free(cb); free(out); return NULL; }
    memcpy(ca, a, (size_t)na * sizeof(int));
    memcpy(cb, b, (size_t)nb * sizeof(int));
    qsort(ca, (size_t)na, sizeof(int), cmp_i32_asc_v8c);
    qsort(cb, (size_t)nb, sizeof(int), cmp_i32_asc_v8c);
    int i = 0, j = 0, w = 0;
    while (i < na && j < nb) {
        if (ca[i] < cb[j]) i++;
        else if (ca[i] > cb[j]) j++;
        else {
            if (w == 0 || out[w - 1] != ca[i]) out[w++] = ca[i];
            i++; j++;
        }
    }
    free(ca);
    free(cb);
    if (out_len) *out_len = w;
    return out;
}"""),
        ("v8_heap_symdiff_sorted", "symmetric_diff_arrays_unique", """
static int cmp_i32_asc_v8d(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int *symmetric_diff_arrays_unique(const int *a, int na, const int *b, int nb, int *out_len) {
    if (out_len) *out_len = 0;
    if (na <= 0 && nb <= 0) return NULL;
    int *ca = na > 0 ? (int *)malloc((size_t)na * sizeof(int)) : NULL;
    int *cb = nb > 0 ? (int *)malloc((size_t)nb * sizeof(int)) : NULL;
    int *out = (int *)malloc((size_t)(na + nb + 1) * sizeof(int));
    if (!out || (na > 0 && !ca) || (nb > 0 && !cb)) { free(ca); free(cb); free(out); return NULL; }
    if (ca && a) { memcpy(ca, a, (size_t)na * sizeof(int)); qsort(ca, (size_t)na, sizeof(int), cmp_i32_asc_v8d); }
    if (cb && b) { memcpy(cb, b, (size_t)nb * sizeof(int)); qsort(cb, (size_t)nb, sizeof(int), cmp_i32_asc_v8d); }
    int i = 0, j = 0, w = 0;
    while (i < na || j < nb) {
        int val;
        if (j >= nb || (i < na && ca[i] < cb[j])) {
            val = ca[i++];
            while (i < na && ca[i] == val) i++;
            out[w++] = val;
        } else if (i >= na || cb[j] < ca[i]) {
            val = cb[j++];
            while (j < nb && cb[j] == val) j++;
            out[w++] = val;
        } else {
            val = ca[i];
            while (i < na && ca[i] == val) i++;
            while (j < nb && cb[j] == val) j++;
        }
    }
    free(ca);
    free(cb);
    if (out_len) *out_len = w;
    return out;
}"""),
        ("v8_heap_sieve_primes", "sieve_primes_up_to_n", """
int *sieve_primes_up_to_n(int limit, int *out_len) {
    if (out_len) *out_len = 0;
    if (limit < 2) return NULL;
    if (limit > 5000) limit = 5000;
    uint8_t *is_comp = (uint8_t *)calloc((size_t)(limit + 1), 1);
    if (!is_comp) return NULL;
    for (int p = 2; p * p <= limit; ++p) {
        if (!is_comp[p]) {
            for (int m = p * p; m <= limit; m += p) is_comp[m] = 1;
        }
    }
    int count = 0;
    for (int i = 2; i <= limit; ++i) if (!is_comp[i]) count++;
    int *primes = (int *)malloc((size_t)(count > 0 ? count : 1) * sizeof(int));
    if (!primes) { free(is_comp); return NULL; }
    int w = 0;
    for (int i = 2; i <= limit; ++i) if (!is_comp[i]) primes[w++] = i;
    free(is_comp);
    if (out_len) *out_len = w;
    return primes;
}"""),
        ("v8_heap_prime_factors", "factorize_int_dynamic", """
int *factorize_int_dynamic(int x, int *out_len) {
    if (out_len) *out_len = 0;
    if (x < 2) return NULL;
    int cap = 16;
    int *fac = (int *)malloc((size_t)cap * sizeof(int));
    if (!fac) return NULL;
    int w = 0;
    long long n = (long long)x;
    for (long long d = 2; d * d <= n; ++d) {
        while (n % d == 0) {
            if (w == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(fac, (size_t)cap * sizeof(int));
                if (!tmp) { free(fac); return NULL; }
                fac = tmp;
            }
            fac[w++] = (int)d;
            n /= d;
        }
    }
    if (n > 1) {
        if (w == cap) {
            int *tmp = (int *)realloc(fac, (size_t)(cap + 1) * sizeof(int));
            if (!tmp) { free(fac); return NULL; }
            fac = tmp;
        }
        fac[w++] = (int)n;
    }
    if (out_len) *out_len = w;
    return fac;
}"""),
        ("v8_heap_cstr_filter_alnum", "alloc_clean_alnum_lower", """
char *alloc_clean_alnum_lower(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (isalnum(c)) out[w++] = (char)tolower(c);
    }
    out[w] = '\\0';
    return out;
}"""),
        ("v8_heap_cstr_escape_json", "alloc_json_escaped_str", """
char *alloc_json_escaped_str(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n * 2 + 3);
    if (!out) return NULL;
    size_t w = 0;
    out[w++] = '"';
    for (size_t i = 0; i < n; ++i) {
        char c = s[i];
        if (c == '"' || c == '\\\\') {
            out[w++] = '\\\\';
            out[w++] = c;
        } else if (c == '\\n') {
            out[w++] = '\\\\';
            out[w++] = 'n';
        } else if (c == '\\t') {
            out[w++] = '\\\\';
            out[w++] = 't';
        } else {
            out[w++] = c;
        }
    }
    out[w++] = '"';
    out[w] = '\\0';
    return out;
}"""),
        ("v8_heap_cstr_reverse_words", "alloc_reversed_word_order", """
char *alloc_reversed_word_order(const char *s) {
    if (!s) return NULL;
    int n = (int)strlen(s);
    char *out = (char *)malloc((size_t)n + 1);
    if (!out) return NULL;
    int w = 0;
    int i = n - 1;
    while (i >= 0) {
        while (i >= 0 && isspace((unsigned char)s[i])) i--;
        if (i < 0) break;
        int end = i;
        while (i >= 0 && !isspace((unsigned char)s[i])) i--;
        int start = i + 1;
        if (w > 0) out[w++] = ' ';
        for (int k = start; k <= end; ++k) out[w++] = s[k];
    }
    out[w] = '\\0';
    return out;
}"""),
        ("v8_heap_cstr_expand_digits", "alloc_repeat_prev_by_digit", """
char *alloc_repeat_prev_by_digit(const char *s) {
    if (!s) return NULL;
    size_t cap = 64;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t w = 0;
    for (size_t i = 0; s[i] != '\\0'; ++i) {
        char c = s[i];
        if (isdigit((unsigned char)c) && w > 0) {
            int reps = (c - '0');
            if (reps > 6) reps = 6;
            char prev = out[w - 1];
            for (int r = 1; r < reps; ++r) {
                if (w + 2 >= cap) {
                    cap *= 2;
                    char *tmp = (char *)realloc(out, cap);
                    if (!tmp) { free(out); return NULL; }
                    out = tmp;
                }
                out[w++] = prev;
            }
        } else {
            if (w + 2 >= cap) {
                cap *= 2;
                char *tmp = (char *)realloc(out, cap);
                if (!tmp) { free(out); return NULL; }
                out = tmp;
            }
            out[w++] = c;
        }
    }
    out[w] = '\\0';
    return out;
}"""),
        ("v8_heap_freq_rank_sum", "sum_top_freq_values_heap", """
static int cmp_i32_asc_v8e(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int sum_top_freq_values_heap(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    int *copy = (int *)malloc((size_t)n * sizeof(int));
    if (!copy) return 0;
    memcpy(copy, arr, (size_t)n * sizeof(int));
    qsort(copy, (size_t)n, sizeof(int), cmp_i32_asc_v8e);
    int best_freq = 0;
    int best_val = copy[0];
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && copy[j] == copy[i]) j++;
        int f = j - i;
        if (f > best_freq || (f == best_freq && copy[i] > best_val)) {
            best_freq = f;
            best_val = copy[i];
        }
        i = j;
    }
    free(copy);
    return best_val * best_freq;
}"""),
        ("v8_heap_interval_union", "total_covered_interval_length", """
typedef struct { int s; int e; } IvV8;
static int cmp_iv_v8(const void *a, const void *b) {
    const IvV8 *pa = (const IvV8 *)a;
    const IvV8 *pb = (const IvV8 *)b;
    if (pa->s != pb->s) return (pa->s > pb->s) - (pa->s < pb->s);
    return (pa->e > pb->e) - (pa->e < pb->e);
}
int total_covered_interval_length(const int *starts, const int *ends, int n) {
    if (!starts || !ends || n <= 0) return 0;
    IvV8 *ivs = (IvV8 *)malloc((size_t)n * sizeof(IvV8));
    if (!ivs) return 0;
    int m = 0;
    for (int i = 0; i < n; ++i) {
        int s = starts[i], e = ends[i];
        if (s > e) { int t = s; s = e; e = t; }
        if (s < -100000) s = -100000;
        if (e > 100000) e = 100000;
        if (e > s) { ivs[m].s = s; ivs[m].e = e; m++; }
    }
    if (m == 0) { free(ivs); return 0; }
    qsort(ivs, (size_t)m, sizeof(IvV8), cmp_iv_v8);
    int total = 0;
    int cur_s = ivs[0].s, cur_e = ivs[0].e;
    for (int i = 1; i < m; ++i) {
        if (ivs[i].s <= cur_e) {
            if (ivs[i].e > cur_e) cur_e = ivs[i].e;
        } else {
            total += (cur_e - cur_s);
            cur_s = ivs[i].s;
            cur_e = ivs[i].e;
        }
    }
    total += (cur_e - cur_s);
    free(ivs);
    return total;
}"""),
        ("v8_heap_median_abs_dev", "median_abs_deviation_f64", """
static int cmp_f64_v8(const void *a, const void *b) {
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) - (va < vb);
}
double median_abs_deviation_f64(const double *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    if (!tmp) return 0.0;
    int m = 0;
    for (int i = 0; i < n; ++i) {
        if (isfinite(arr[i])) tmp[m++] = arr[i];
    }
    if (m == 0) { free(tmp); return 0.0; }
    qsort(tmp, (size_t)m, sizeof(double), cmp_f64_v8);
    double med = (m & 1) ? tmp[m / 2] : 0.5 * (tmp[m / 2 - 1] + tmp[m / 2]);
    for (int i = 0; i < m; ++i) tmp[i] = fabs(tmp[i] - med);
    qsort(tmp, (size_t)m, sizeof(double), cmp_f64_v8);
    double mad = (m & 1) ? tmp[m / 2] : 0.5 * (tmp[m / 2 - 1] + tmp[m / 2]);
    free(tmp);
    return mad;
}"""),
        ("v8_heap_sort_by_popcount", "sort_by_popcount_heap", """
static int popc_u32_v8(uint32_t x) {
    int c = 0;
    while (x) { x &= (x - 1U); c++; }
    return c;
}
static int cmp_popc_v8(const void *a, const void *b) {
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    int pa = popc_u32_v8(va), pb = popc_u32_v8(vb);
    if (pa != pb) return pa - pb;
    return (va > vb) - (va < vb);
}
uint32_t *sort_by_popcount_heap(const uint32_t *arr, int n, int *out_len) {
    if (out_len) *out_len = 0;
    if (!arr || n <= 0) return NULL;
    uint32_t *res = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!res) return NULL;
    memcpy(res, arr, (size_t)n * sizeof(uint32_t));
    qsort(res, (size_t)n, sizeof(uint32_t), cmp_popc_v8);
    if (out_len) *out_len = n;
    return res;
}"""),
        ("v8_heap_running_filter", "alloc_strictly_increasing_prefix", """
int *alloc_strictly_increasing_prefix(const int *arr, int n, int *out_len) {
    if (out_len) *out_len = 0;
    if (!arr || n <= 0) return NULL;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    int w = 0;
    for (int i = 0; i < n; ++i) {
        if (w == 0 || arr[i] > res[w - 1]) res[w++] = arr[i];
    }
    if (out_len) *out_len = w;
    return res;
}"""),
        ("v8_heap_merge_k_step", "alloc_merged_sorted_pair", """
static int cmp_i32_asc_v8f(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int *alloc_merged_sorted_pair(const int *a, int na, const int *b, int nb, int *out_len) {
    if (out_len) *out_len = 0;
    if (na <= 0 && nb <= 0) return NULL;
    int tot = (na > 0 ? na : 0) + (nb > 0 ? nb : 0);
    int *res = (int *)malloc((size_t)tot * sizeof(int));
    if (!res) return NULL;
    int w = 0;
    if (a && na > 0) { memcpy(res + w, a, (size_t)na * sizeof(int)); w += na; }
    if (b && nb > 0) { memcpy(res + w, b, (size_t)nb * sizeof(int)); w += nb; }
    qsort(res, (size_t)w, sizeof(int), cmp_i32_asc_v8f);
    if (out_len) *out_len = w;
    return res;
}"""),
    ]
    for bid, fn, code in heap_funcs:
        items.append(_item(bid, "heap_builders", fn, code, tags=["heap_builders", "heap_alloc", "complex_cfg"]))

    return items


# =============================================================================
# Family 4: Complex Multi-Pass Loops, DP, Sorting, & SIMD Auto-Vectorization
# =============================================================================
def _gen_family_long_cfg_simd() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    algo_funcs = [
        ("v8_cfg_lis_len", "longest_increasing_subseq_len", """
int longest_increasing_subseq_len(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    if (n > 128) n = 128;
    int tails[128];
    int len = 0;
    for (int i = 0; i < n; ++i) {
        int x = arr[i];
        int lo = 0, hi = len;
        while (lo < hi) {
            int mid = lo + ((hi - lo) >> 1);
            if (tails[mid] < x) lo = mid + 1;
            else hi = mid;
        }
        tails[lo] = x;
        if (lo == len) len++;
    }
    return len;
}"""),
        ("v8_cfg_kadane_skip1", "max_subarray_with_one_skip", """
int max_subarray_with_one_skip(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    long long keep = arr[0];
    long long skip = -1000000000000LL;
    long long best = arr[0];
    for (int i = 1; i < n; ++i) {
        long long x = arr[i];
        long long next_skip = (skip + x > keep) ? (skip + x) : keep;
        long long next_keep = (keep + x > x) ? (keep + x) : x;
        keep = next_keep;
        skip = next_skip;
        if (keep > best) best = keep;
        if (skip > best) best = skip;
    }
    if (best > 2000000000LL) return 2000000000;
    if (best < -2000000000LL) return -2000000000;
    return (int)best;
}"""),
        ("v8_cfg_stock_fee", "max_profit_with_tx_fee", """
int max_profit_with_tx_fee(const int *prices, int n, int fee) {
    if (!prices || n <= 1) return 0;
    if (fee < 0) fee = 0;
    if (fee > 100000) fee = 100000;
    long long cash = 0;
    long long hold = -(long long)prices[0];
    for (int i = 1; i < n; ++i) {
        long long p = prices[i];
        if (p < -1000000) p = -1000000;
        if (p > 1000000) p = 1000000;
        long long new_cash = (hold + p - fee > cash) ? (hold + p - fee) : cash;
        long long new_hold = (cash - p > hold) ? (cash - p) : hold;
        cash = new_cash;
        hold = new_hold;
    }
    return (int)cash;
}"""),
        ("v8_cfg_house_rob_ring", "max_nonadj_circular_sum", """
static long long rob_lin_v8(const int *a, int lo, int hi) {
    long long prev2 = 0, prev1 = 0;
    for (int i = lo; i <= hi; ++i) {
        long long v = a[i] > 0 ? a[i] : 0;
        if (v > 1000000) v = 1000000;
        long long cur = (prev2 + v > prev1) ? (prev2 + v) : prev1;
        prev2 = prev1;
        prev1 = cur;
    }
    return prev1;
}
int max_nonadj_circular_sum(const int *a, int n) {
    if (!a || n <= 0) return 0;
    if (n == 1) return a[0] > 0 ? a[0] : 0;
    long long r1 = rob_lin_v8(a, 0, n - 2);
    long long r2 = rob_lin_v8(a, 1, n - 1);
    return (int)(r1 > r2 ? r1 : r2);
}"""),
        ("v8_cfg_trapping_rain", "trapped_rain_water_units", """
int trapped_rain_water_units(const int *h, int n) {
    if (!h || n < 3) return 0;
    int l = 0, r = n - 1;
    int lmax = 0, rmax = 0;
    long long water = 0;
    while (l < r) {
        int hl = h[l] > 0 ? (h[l] > 100000 ? 100000 : h[l]) : 0;
        int hr = h[r] > 0 ? (h[r] > 100000 ? 100000 : h[r]) : 0;
        if (hl < hr) {
            if (hl >= lmax) lmax = hl;
            else water += (lmax - hl);
            l++;
        } else {
            if (hr >= rmax) rmax = hr;
            else water += (rmax - hr);
            r--;
        }
    }
    return (int)water;
}"""),
        ("v8_cfg_sliding_max_sum", "sum_sliding_window_maxima", """
int sum_sliding_window_maxima(const int *arr, int n, int k) {
    if (!arr || n <= 0) return 0;
    if (k < 1) k = 1;
    if (k > n) k = n;
    if (n > 128) n = 128;
    int dq[128];
    int head = 0, tail = 0;
    long long total = 0;
    for (int i = 0; i < n; ++i) {
        while (head < tail && dq[head] <= i - k) head++;
        while (head < tail && arr[dq[tail - 1]] <= arr[i]) tail--;
        dq[tail++] = i;
        if (i >= k - 1) total += (long long)arr[dq[head]];
    }
    return (int)(total & 0x7FFFFFFFLL);
}"""),
        ("v8_cfg_coin_change_dp", "min_coins_for_amount", """
int min_coins_for_amount(const int *coins, int n, int amount) {
    if (!coins || n <= 0 || amount < 0) return -1;
    if (amount == 0) return 0;
    if (amount > 200) amount = 200;
    int dp[205];
    for (int i = 0; i <= amount; ++i) dp[i] = 1000000;
    dp[0] = 0;
    for (int i = 0; i < n; ++i) {
        int c = coins[i];
        if (c <= 0 || c > amount) continue;
        for (int a = c; a <= amount; ++a) {
            if (dp[a - c] + 1 < dp[a]) dp[a] = dp[a - c] + 1;
        }
    }
    return dp[amount] >= 1000000 ? -1 : dp[amount];
}"""),
        ("v8_cfg_jump_min_steps", "min_jumps_to_reach_end", """
int min_jumps_to_reach_end(const int *nums, int n) {
    if (!nums || n <= 1) return 0;
    int jumps = 0;
    int cur_end = 0;
    int farthest = 0;
    for (int i = 0; i < n - 1; ++i) {
        int step = nums[i];
        if (step < 0) step = 0;
        if (step > n) step = n;
        if (i + step > farthest) farthest = i + step;
        if (i == cur_end) {
            if (farthest <= i) return -1;
            jumps++;
            cur_end = farthest;
            if (cur_end >= n - 1) break;
        }
    }
    return jumps;
}"""),
        ("v8_cfg_dutch_flag_sort", "partition_three_way_inplace", """
void partition_three_way_inplace(int *arr, int n, int pivot) {
    if (!arr || n <= 1) return;
    int lo = 0, mid = 0, hi = n - 1;
    while (mid <= hi) {
        if (arr[mid] < pivot) {
            int t = arr[lo]; arr[lo] = arr[mid]; arr[mid] = t;
            lo++; mid++;
        } else if (arr[mid] > pivot) {
            int t = arr[mid]; arr[mid] = arr[hi]; arr[hi] = t;
            hi--;
        } else {
            mid++;
        }
    }
}"""),
        ("v8_cfg_next_perm_step", "advance_next_permutation", """
int advance_next_permutation(int *arr, int n) {
    if (!arr || n <= 1) return 0;
    int i = n - 2;
    while (i >= 0 && arr[i] >= arr[i + 1]) i--;
    if (i < 0) {
        for (int l = 0, r = n - 1; l < r; ++l, --r) {
            int t = arr[l]; arr[l] = arr[r]; arr[r] = t;
        }
        return 0;
    }
    int j = n - 1;
    while (arr[j] <= arr[i]) j--;
    int t = arr[i]; arr[i] = arr[j]; arr[j] = t;
    for (int l = i + 1, r = n - 1; l < r; ++l, --r) {
        t = arr[l]; arr[l] = arr[r]; arr[r] = t;
    }
    return 1;
}"""),
        ("v8_cfg_shell_sort_swaps", "shell_sort_count_moves", """
int shell_sort_count_moves(int *arr, int n) {
    if (!arr || n <= 1) return 0;
    int moves = 0;
    for (int gap = n / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < n; ++i) {
            int temp = arr[i];
            int j = i;
            while (j >= gap && arr[j - gap] > temp) {
                arr[j] = arr[j - gap];
                j -= gap;
                moves++;
            }
            arr[j] = temp;
        }
    }
    return moves;
}"""),
        ("v8_cfg_merge_inversions", "count_merge_inversions", """
int count_merge_inversions(const int *arr, int n) {
    if (!arr || n <= 1) return 0;
    if (n > 128) n = 128;
    int buf[128], tmp[128];
    memcpy(buf, arr, (size_t)n * sizeof(int));
    int inv = 0;
    for (int width = 1; width < n; width *= 2) {
        for (int left = 0; left < n; left += 2 * width) {
            int mid = left + width < n ? left + width : n;
            int right = left + 2 * width < n ? left + 2 * width : n;
            int i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (buf[i] <= buf[j]) tmp[k++] = buf[i++];
                else { tmp[k++] = buf[j++]; inv += (mid - i); }
            }
            while (i < mid) tmp[k++] = buf[i++];
            while (j < right) tmp[k++] = buf[j++];
            for (int t = left; t < right; ++t) buf[t] = tmp[t];
        }
    }
    return inv;
}"""),
        ("v8_cfg_matrix_conv3x3", "sum_clamped_3x3_box_filter", """
int sum_clamped_3x3_box_filter(const int *grid, int len) {
    if (!grid || len <= 0) return 0;
    int side = 1;
    while ((side + 1) * (side + 1) <= len && side < 8) side++;
    long long acc = 0;
    for (int r = 0; r < side; ++r) {
        for (int c = 0; c < side; ++c) {
            long long s = 0;
            int cnt = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= side) continue;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= side) continue;
                    s += grid[nr * side + nc];
                    cnt++;
                }
            }
            acc += (s / cnt);
        }
    }
    return (int)(acc & 0x7FFFFFFFLL);
}"""),
        ("v8_cfg_simd_multi_norm", "simd_combined_vec_metrics", """
double simd_combined_vec_metrics(const double *a, const double *b, int n) {
    if (!a || !b || n <= 0) return 0.0;
    double dot = 0.0, l1 = 0.0, l2 = 0.0, linf = 0.0;
    for (int i = 0; i < n; ++i) {
        double x = isfinite(a[i]) ? a[i] : 0.0;
        double y = isfinite(b[i]) ? b[i] : 0.0;
        if (x > 1e4) x = 1e4; else if (x < -1e4) x = -1e4;
        if (y > 1e4) y = 1e4; else if (y < -1e4) y = -1e4;
        double d = fabs(x - y);
        dot += x * y;
        l1 += d;
        l2 += d * d;
        if (d > linf) linf = d;
    }
    return sqrt(l2) + 0.25 * l1 + 0.1 * linf + 0.001 * dot;
}"""),
        ("v8_cfg_simd_fir_filter", "apply_5tap_fir_inplace", """
void apply_5tap_fir_inplace(float *dst, const float *src, int n) {
    static const float K[5] = {0.1f, 0.2f, 0.4f, 0.2f, 0.1f};
    if (!dst || !src || n <= 0) return;
    for (int i = 0; i < n; ++i) {
        float acc = 0.0f;
        for (int t = -2; t <= 2; ++t) {
            int j = i + t;
            if (j < 0) j = 0;
            if (j >= n) j = n - 1;
            float v = isfinite(src[j]) ? src[j] : 0.0f;
            if (v > 1e4f) v = 1e4f; else if (v < -1e4f) v = -1e4f;
            acc += K[t + 2] * v;
        }
        dst[i] = acc;
    }
}"""),
        ("v8_cfg_simd_i32_affine_clamp", "vector_affine_clamp_checksum", """
uint32_t vector_affine_clamp_checksum(const int *a, const int *b, int n, int lo, int hi) {
    if (!a || !b || n <= 0) return 0U;
    if (lo > hi) { int t = lo; lo = hi; hi = t; }
    uint32_t h = 2166136261U;
    for (int i = 0; i < n; ++i) {
        long long v = (long long)a[i] * 3LL - (long long)b[i] * 2LL + (long long)i;
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        h ^= (uint32_t)v;
        h *= 16777619U;
    }
    return h;
}"""),
        ("v8_cfg_welford_stats", "welford_zscore_outlier_count", """
int welford_zscore_outlier_count(const double *x, int n, double thresh) {
    if (!x || n <= 1) return 0;
    if (!isfinite(thresh) || thresh <= 0.0) thresh = 1.5;
    double mean = 0.0, m2 = 0.0;
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        double v = x[i];
        if (!isfinite(v)) continue;
        if (v > 1e5) v = 1e5; else if (v < -1e5) v = -1e5;
        cnt++;
        double delta = v - mean;
        mean += delta / (double)cnt;
        double delta2 = v - mean;
        m2 += delta * delta2;
    }
    if (cnt < 2) return 0;
    double std = sqrt(m2 / (double)cnt);
    if (std < 1e-9) return 0;
    int outliers = 0;
    for (int i = 0; i < n; ++i) {
        double v = x[i];
        if (!isfinite(v)) continue;
        if (v > 1e5) v = 1e5; else if (v < -1e5) v = -1e5;
        if (fabs(v - mean) > thresh * std) outliers++;
    }
    return outliers;
}"""),
        ("v8_cfg_bit_pack_unpack", "bitstream_varint_roundtrip_sum", """
uint32_t bitstream_varint_roundtrip_sum(const uint32_t *vals, int n) {
    if (!vals || n <= 0) return 0U;
    uint8_t enc[256];
    int pos = 0;
    int encoded_cnt = 0;
    for (int i = 0; i < n && pos < 248; ++i) {
        uint32_t v = vals[i] & 0x0FFFFFFFU;
        while (v >= 0x80U && pos < 248) {
            enc[pos++] = (uint8_t)((v & 0x7FU) | 0x80U);
            v >>= 7;
        }
        enc[pos++] = (uint8_t)(v & 0x7FU);
        encoded_cnt++;
    }
    uint32_t sum = 0U;
    int r = 0;
    for (int k = 0; k < encoded_cnt && r < pos; ++k) {
        uint32_t out = 0U;
        unsigned int shift = 0;
        while (r < pos) {
            uint8_t b = enc[r++];
            out |= ((uint32_t)(b & 0x7FU) << shift);
            if ((b & 0x80U) == 0U) break;
            shift += 7;
            if (shift >= 28) break;
        }
        sum += out ^ (uint32_t)(k * 31);
    }
    return sum;
}"""),
        ("v8_cfg_monotonic_span", "sum_stock_span_lengths", """
int sum_stock_span_lengths(const int *prices, int n) {
    if (!prices || n <= 0) return 0;
    if (n > 128) n = 128;
    int st[128];
    int top = 0;
    int total = 0;
    for (int i = 0; i < n; ++i) {
        while (top > 0 && prices[st[top - 1]] <= prices[i]) top--;
        int span = (top == 0) ? (i + 1) : (i - st[top - 1]);
        total += span;
        st[top++] = i;
    }
    return total;
}"""),
        ("v8_cfg_largest_hist_rect", "largest_histogram_rect_area", """
int largest_histogram_rect_area(const int *h, int n) {
    if (!h || n <= 0) return 0;
    if (n > 128) n = 128;
    int st[130];
    int top = 0;
    long long best = 0;
    for (int i = 0; i <= n; ++i) {
        long long cur = (i == n) ? 0 : (h[i] > 0 ? (h[i] > 10000 ? 10000 : h[i]) : 0);
        while (top > 0) {
            int idx = st[top - 1];
            long long hi = h[idx] > 0 ? (h[idx] > 10000 ? 10000 : h[idx]) : 0;
            if (hi <= cur) break;
            top--;
            int width = (top == 0) ? i : (i - st[top - 1] - 1);
            long long area = hi * (long long)width;
            if (area > best) best = area;
        }
        st[top++] = i;
    }
    return (int)best;
}"""),
        ("v8_cfg_subarray_k_sum", "count_subarrays_equal_target", """
int count_subarrays_equal_target(const int *arr, int n, int target) {
    if (!arr || n <= 0) return 0;
    if (n > 96) n = 96;
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        long long s = 0;
        for (int j = i; j < n; ++j) {
            s += (long long)arr[j];
            if (s == (long long)target) cnt++;
        }
    }
    return cnt;
}"""),
        ("v8_cfg_two_ptr_triplet", "count_sorted_triplets_below", """
int count_sorted_triplets_below(const int *arr, int n, int bound) {
    if (!arr || n < 3) return 0;
    if (n > 64) n = 64;
    int b[64];
    memcpy(b, arr, (size_t)n * sizeof(int));
    for (int i = 1; i < n; ++i) {
        int key = b[i], j = i - 1;
        while (j >= 0 && b[j] > key) { b[j + 1] = b[j]; j--; }
        b[j + 1] = key;
    }
    int cnt = 0;
    for (int i = 0; i < n - 2; ++i) {
        int l = i + 1, r = n - 1;
        while (l < r) {
            long long s = (long long)b[i] + (long long)b[l] + (long long)b[r];
            if (s < (long long)bound) {
                cnt += (r - l);
                l++;
            } else {
                r--;
            }
        }
    }
    return cnt;
}"""),
        ("v8_cfg_radix_lsd_u16", "radix_sort_u16_checksum", """
uint32_t radix_sort_u16_checksum(const uint16_t *arr, int n) {
    if (!arr || n <= 0) return 0U;
    if (n > 128) n = 128;
    uint16_t a[128], b[128];
    memcpy(a, arr, (size_t)n * sizeof(uint16_t));
    for (int shift = 0; shift < 16; shift += 4) {
        int cnt[16];
        memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < n; ++i) cnt[(a[i] >> shift) & 0xF]++;
        int sum = 0;
        for (int d = 0; d < 16; ++d) { int t = cnt[d]; cnt[d] = sum; sum += t; }
        for (int i = 0; i < n; ++i) b[cnt[(a[i] >> shift) & 0xF]++] = a[i];
        memcpy(a, b, (size_t)n * sizeof(uint16_t));
    }
    uint32_t acc = 0U;
    for (int i = 0; i < n; ++i) acc = acc * 131U + a[i];
    return acc;
}"""),
    ]
    for bid, fn, code in algo_funcs:
        items.append(_item(bid, "long_cfg_simd", fn, code, tags=["long_cfg_simd", "complex_cfg"]))

    return items


# =============================================================================
# Family 5: String-Array (char **, int n) & Multi-Pointer ABI Functions
# =============================================================================
def _gen_family_cstr_array_abi() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    cstr_arr_funcs = [
        ("v8_arr_longest_prefix", "longest_common_prefix_arr", """
void longest_common_prefix_arr(char **words, int n, char *out) {
    if (!out) return;
    if (!words || n <= 0 || !words[0]) { out[0] = '\\0'; return; }
    int w = 0;
    for (int pos = 0; words[0][pos] != '\\0' && pos < 120; ++pos) {
        char ch = words[0][pos];
        int ok = 1;
        for (int i = 1; i < n; ++i) {
            if (!words[i] || words[i][pos] != ch) { ok = 0; break; }
        }
        if (!ok) break;
        out[w++] = ch;
    }
    out[w] = '\\0';
}"""),
        ("v8_arr_count_uniform_case", "count_uniform_case_strings", """
int count_uniform_case_strings(char **words, int n) {
    if (!words || n <= 0) return 0;
    int all_lower = 0, all_upper = 0;
    for (int i = 0; i < n; ++i) {
        const char *s = words[i];
        if (!s || s[0] == '\\0') continue;
        int has_l = 0, has_u = 0, has_a = 0;
        for (int j = 0; s[j] != '\\0'; ++j) {
            unsigned char c = (unsigned char)s[j];
            if (islower(c)) { has_l = 1; has_a = 1; }
            else if (isupper(c)) { has_u = 1; has_a = 1; }
        }
        if (has_a && has_l && !has_u) all_lower++;
        else if (has_a && has_u && !has_l) all_upper++;
    }
    return all_lower * 10 + all_upper;
}"""),
        ("v8_arr_join_filtered", "join_nonempty_with_delim", """
void join_nonempty_with_delim(char **words, int n, char *out) {
    if (!out) return;
    if (!words || n <= 0) { out[0] = '\\0'; return; }
    int w = 0;
    for (int i = 0; i < n && w < 210; ++i) {
        const char *s = words[i];
        if (!s) continue;
        int len = (int)strlen(s);
        if (len == 0) continue;
        if (w > 0 && w + 2 < 210) {
            out[w++] = '|';
        }
        for (int j = 0; j < len && w < 210; ++j) {
            out[w++] = s[j];
        }
    }
    out[w] = '\\0';
}"""),
        ("v8_arr_max_unique_chars", "index_of_most_unique_chars", """
int index_of_most_unique_chars(char **words, int n) {
    if (!words || n <= 0) return -1;
    int best_idx = -1;
    int best_u = -1;
    for (int i = 0; i < n; ++i) {
        const char *s = words[i];
        if (!s) continue;
        uint8_t seen[128];
        memset(seen, 0, sizeof(seen));
        int u = 0;
        for (int j = 0; s[j] != '\\0'; ++j) {
            unsigned char c = (unsigned char)s[j];
            if (c < 128 && !seen[c]) { seen[c] = 1; u++; }
        }
        if (u > best_u || (u == best_u && best_idx >= 0 && strcmp(s, words[best_idx]) < 0)) {
            best_u = u;
            best_idx = i;
        }
    }
    return best_idx;
}"""),
        ("v8_arr_count_substr_hits", "count_strings_with_pattern", """
int count_strings_with_pattern(char **words, int n, const char *pat) {
    if (!words || !pat || n <= 0) return 0;
    int plen = (int)strlen(pat);
    if (plen == 0) return n;
    int hits = 0;
    for (int i = 0; i < n; ++i) {
        const char *s = words[i];
        if (!s) continue;
        if (strstr(s, pat) != NULL) hits++;
    }
    return hits;
}"""),
        ("v8_arr_total_vowel_weight", "sum_weighted_vowels_in_list", """
int sum_weighted_vowels_in_list(char **words, int n) {
    static const char VOW[] = "aeiouAEIOU";
    if (!words || n <= 0) return 0;
    int total = 0;
    for (int i = 0; i < n; ++i) {
        const char *s = words[i];
        if (!s) continue;
        int vc = 0;
        for (int j = 0; s[j] != '\\0'; ++j) {
            if (strchr(VOW, s[j]) != NULL) vc++;
        }
        total += vc * (i + 1);
    }
    return total;
}"""),
        ("v8_arr_lex_sorted_score", "count_lex_inversions_strarr", """
int count_lex_inversions_strarr(char **words, int n) {
    if (!words || n <= 1) return 0;
    int inv = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const char *a = words[i] ? words[i] : "";
            const char *b = words[j] ? words[j] : "";
            if (strcmp(a, b) > 0) inv++;
        }
    }
    return inv;
}"""),
        ("v8_arr_prefix_suffix_match", "count_same_ends_strings", """
int count_same_ends_strings(char **words, int n) {
    if (!words || n <= 0) return 0;
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
        const char *s = words[i];
        if (!s) continue;
        int len = (int)strlen(s);
        if (len >= 2 && tolower((unsigned char)s[0]) == tolower((unsigned char)s[len - 1])) {
            cnt++;
        }
    }
    return cnt;
}"""),
        ("v8_arr_longest_str_hash", "hash_longest_string_in_arr", """
uint32_t hash_longest_string_in_arr(char **words, int n) {
    if (!words || n <= 0) return 0U;
    const char *best = NULL;
    int best_len = -1;
    for (int i = 0; i < n; ++i) {
        const char *s = words[i];
        if (!s) continue;
        int len = (int)strlen(s);
        if (len > best_len || (len == best_len && best && strcmp(s, best) < 0)) {
            best_len = len;
            best = s;
        }
    }
    if (!best) return 0U;
    uint32_t h = 5381U;
    for (int j = 0; best[j] != '\\0'; ++j) {
        h = ((h << 5) + h) ^ (uint8_t)best[j];
    }
    return h;
}"""),
        ("v8_arr_avg_digit_count", "count_strings_with_even_digits", """
int count_strings_with_even_digits(char **words, int n) {
    if (!words || n <= 0) return 0;
    int res = 0;
    for (int i = 0; i < n; ++i) {
        const char *s = words[i];
        if (!s) continue;
        int d = 0, sum = 0;
        for (int j = 0; s[j] != '\\0'; ++j) {
            if (isdigit((unsigned char)s[j])) {
                d++;
                sum += (s[j] - '0');
            }
        }
        if (d > 0 && (sum & 1) == 0) res++;
    }
    return res;
}"""),
    ]
    for bid, fn, code in cstr_arr_funcs:
        items.append(_item(bid, "cstr_array_abi", fn, code, tags=["cstr_array_abi", "string_buf", "multi_ptr_abi"]))

    return items


# =============================================================================
# Family 6: Rich Multi-Stage Composite Pipelines (3,000-7,000 chars O2/O3 Ghidra!)
# =============================================================================
def _gen_family_long_composites() -> list[dict[str, Any]]:
    """Specifically closes the 7.7x gap in very_long_ghidra_5000+ & long_ghidra_2500+."""
    items: list[dict[str, Any]] = []

    composites = [
        ("v8_long_ini_parser", "parse_ini_numeric_checksum", """
int parse_ini_numeric_checksum(const char *cfg) {
    if (!cfg) return 0;
    int section_mult = 1;
    int checksum = 0;
    int i = 0;
    while (cfg[i] != '\\0') {
        while (cfg[i] != '\\0' && isspace((unsigned char)cfg[i])) i++;
        if (cfg[i] == '\\0') break;
        if (cfg[i] == '#' || cfg[i] == ';') {
            while (cfg[i] != '\\0' && cfg[i] != '\\n') i++;
            continue;
        }
        if (cfg[i] == '[') {
            i++;
            int sh = 0;
            while (cfg[i] != '\\0' && cfg[i] != ']' && cfg[i] != '\\n') {
                if (isalnum((unsigned char)cfg[i])) sh = (sh * 7 + tolower((unsigned char)cfg[i])) % 97;
                i++;
            }
            if (cfg[i] == ']') i++;
            section_mult = (sh % 5) + 1;
            continue;
        }
        int kh = 0, klen = 0;
        while (cfg[i] != '\\0' && cfg[i] != '=' && cfg[i] != '\\n') {
            if (!isspace((unsigned char)cfg[i])) {
                kh = (kh * 31 + tolower((unsigned char)cfg[i])) % 1009;
                klen++;
            }
            i++;
        }
        if (cfg[i] == '=') {
            i++;
            while (cfg[i] == ' ' || cfg[i] == '\\t') i++;
            int sign = 1;
            if (cfg[i] == '-') { sign = -1; i++; }
            int val = 0, has_num = 0;
            while (isdigit((unsigned char)cfg[i])) {
                has_num = 1;
                if (val < 10000) val = val * 10 + (cfg[i] - '0');
                i++;
            }
            if (!has_num) {
                while (cfg[i] != '\\0' && cfg[i] != '\\n' && cfg[i] != ';') {
                    if (!isspace((unsigned char)cfg[i])) val += (unsigned char)cfg[i];
                    i++;
                }
            } else {
                val *= sign;
            }
            if (klen > 0) checksum += section_mult * (kh ^ (val & 0xFFFF));
        }
        while (cfg[i] != '\\0' && cfg[i] != '\\n') i++;
    }
    return checksum;
}"""),
        ("v8_long_markdown_strip", "render_inline_markup_plain", """
void render_inline_markup_plain(const char *md, char *out) {
    if (!out) return;
    if (!md) { out[0] = '\\0'; return; }
    int w = 0;
    int i = 0;
    int in_code = 0;
    int bold = 0;
    while (md[i] != '\\0' && w < 215) {
        char c = md[i];
        if (c == '`') {
            in_code = !in_code;
            i++;
            continue;
        }
        if (!in_code && c == '*' && md[i + 1] == '*') {
            bold = !bold;
            i += 2;
            continue;
        }
        if (!in_code && (c == '_' || c == '*') && (i == 0 || !isalnum((unsigned char)md[i - 1]) || !isalnum((unsigned char)md[i + 1]))) {
            i++;
            continue;
        }
        if (!in_code && c == '[') {
            int j = i + 1;
            while (md[j] != '\\0' && md[j] != ']' && md[j] != '\\n') j++;
            if (md[j] == ']' && md[j + 1] == '(') {
                int k = j + 2;
                while (md[k] != '\\0' && md[k] != ')' && md[k] != '\\n') k++;
                if (md[k] == ')') {
                    for (int t = i + 1; t < j && w < 215; ++t) {
                        out[w++] = bold ? (char)toupper((unsigned char)md[t]) : md[t];
                    }
                    i = k + 1;
                    continue;
                }
            }
        }
        out[w++] = (bold && !in_code) ? (char)toupper((unsigned char)c) : c;
        i++;
    }
    out[w] = '\\0';
}"""),
        ("v8_long_path_normalize", "normalize_posix_path_buf", """
void normalize_posix_path_buf(const char *path, char *out) {
    if (!out) return;
    if (!path || path[0] == '\\0') { strcpy(out, "/"); return; }
    int seg_starts[32], seg_lens[32];
    int depth = 0;
    int i = 0;
    while (path[i] != '\\0') {
        while (path[i] == '/') i++;
        if (path[i] == '\\0') break;
        int s = i;
        while (path[i] != '\\0' && path[i] != '/') i++;
        int len = i - s;
        if (len == 1 && path[s] == '.') {
            continue;
        } else if (len == 2 && path[s] == '.' && path[s + 1] == '.') {
            if (depth > 0) depth--;
        } else if (depth < 32) {
            seg_starts[depth] = s;
            seg_lens[depth] = len;
            depth++;
        }
    }
    if (depth == 0) {
        strcpy(out, "/");
        return;
    }
    int w = 0;
    for (int d = 0; d < depth && w < 210; ++d) {
        out[w++] = '/';
        for (int k = 0; k < seg_lens[d] && w < 214; ++k) {
            out[w++] = path[seg_starts[d] + k];
        }
    }
    out[w] = '\\0';
}"""),
        ("v8_long_sudoku_row_audit", "audit_grid_rows_cols_valid", """
int audit_grid_rows_cols_valid(const int *grid, int len) {
    if (!grid || len <= 0) return 0;
    int n = 1;
    while ((n + 1) * (n + 1) <= len && n < 8) n++;
    int valid_lines = 0;
    for (int r = 0; r < n; ++r) {
        uint8_t seen[9];
        memset(seen, 0, sizeof(seen));
        int ok = 1;
        for (int c = 0; c < n; ++c) {
            int v = ((grid[r * n + c] % n) + n) % n + 1;
            if (seen[v]) { ok = 0; break; }
            seen[v] = 1;
        }
        if (ok) valid_lines++;
    }
    for (int c = 0; c < n; ++c) {
        uint8_t seen[9];
        memset(seen, 0, sizeof(seen));
        int ok = 1;
        for (int r = 0; r < n; ++r) {
            int v = ((grid[r * n + c] % n) + n) % n + 1;
            if (seen[v]) { ok = 0; break; }
            seen[v] = 1;
        }
        if (ok) valid_lines++;
    }
    return valid_lines;
}"""),
        ("v8_long_huffman_freq_cost", "estimate_greedy_merge_cost", """
static int cmp_i32_asc_v8h(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int estimate_greedy_merge_cost(const int *weights, int n) {
    if (!weights || n <= 1) return 0;
    if (n > 64) n = 64;
    int arr[64];
    int m = 0;
    for (int i = 0; i < n; ++i) {
        int w = weights[i];
        if (w < 0) w = -w;
        if (w > 10000) w = 10000;
        if (w > 0) arr[m++] = w;
    }
    if (m <= 1) return 0;
    int total = 0;
    while (m > 1) {
        qsort(arr, (size_t)m, sizeof(int), cmp_i32_asc_v8h);
        int merged = arr[0] + arr[1];
        total += merged;
        arr[0] = merged;
        arr[1] = arr[m - 1];
        m--;
    }
    return total;
}"""),
        ("v8_long_rpn_eval_str", "evaluate_rpn_tokens_str", """
int evaluate_rpn_tokens_str(const char *s) {
    if (!s) return 0;
    int st[64];
    int top = 0;
    int i = 0;
    while (s[i] != '\\0') {
        while (isspace((unsigned char)s[i])) i++;
        if (s[i] == '\\0') break;
        if (isdigit((unsigned char)s[i]) || ((s[i] == '-' || s[i] == '+') && isdigit((unsigned char)s[i + 1]))) {
            int sign = 1;
            if (s[i] == '-') { sign = -1; i++; }
            else if (s[i] == '+') { i++; }
            int val = 0;
            while (isdigit((unsigned char)s[i])) {
                if (val < 100000) val = val * 10 + (s[i] - '0');
                i++;
            }
            if (top < 64) st[top++] = sign * val;
        } else {
            char op = s[i++];
            if (top >= 2) {
                int b = st[--top];
                int a = st[--top];
                int r = 0;
                if (op == '+') r = a + b;
                else if (op == '-') r = a - b;
                else if (op == '*') r = (a % 10000) * (b % 10000);
                else if (op == '/') r = (b != 0) ? (a / b) : 0;
                else if (op == '%') r = (b != 0) ? (a % b) : 0;
                else r = a ^ b;
                st[top++] = r;
            }
        }
    }
    return top > 0 ? st[top - 1] : 0;
}"""),
        ("v8_long_bf_tape_sim", "simulate_bounded_tape_ops", """
int simulate_bounded_tape_ops(const char *prog) {
    if (!prog) return 0;
    uint8_t tape[32];
    memset(tape, 0, sizeof(tape));
    int ptr = 0;
    int plen = (int)strlen(prog);
    if (plen > 96) plen = 96;
    int steps = 0;
    for (int ip = 0; ip < plen && steps < 400; ++ip, ++steps) {
        char c = prog[ip];
        if (c == '>') ptr = (ptr + 1) & 31;
        else if (c == '<') ptr = (ptr - 1) & 31;
        else if (c == '+') tape[ptr]++;
        else if (c == '-') tape[ptr]--;
        else if (c == '[') {
            if (tape[ptr] == 0) {
                int d = 1;
                while (ip + 1 < plen && d > 0) {
                    ip++;
                    if (prog[ip] == '[') d++;
                    else if (prog[ip] == ']') d--;
                }
            }
        } else if (c == ']') {
            if (tape[ptr] != 0) {
                int d = 1;
                while (ip > 0 && d > 0) {
                    ip--;
                    if (prog[ip] == ']') d++;
                    else if (prog[ip] == '[') d--;
                }
            }
        }
    }
    int acc = 0;
    for (int i = 0; i < 32; ++i) acc += tape[i] * (i + 1);
    return acc;
}"""),
        ("v8_long_heap_stats_pipeline", "pipeline_normalize_filter_sum", """
static int cmp_i32_asc_v8p(const void *a, const void *b) {
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}
int pipeline_normalize_filter_sum(const int *arr, int n, int trim_pct) {
    if (!arr || n <= 0) return 0;
    int *buf = (int *)malloc((size_t)n * sizeof(int));
    if (!buf) return 0;
    int m = 0;
    for (int i = 0; i < n; ++i) {
        int v = arr[i];
        if (v > 100000) v = 100000;
        if (v < -100000) v = -100000;
        buf[m++] = v;
    }
    qsort(buf, (size_t)m, sizeof(int), cmp_i32_asc_v8p);
    if (trim_pct < 0) trim_pct = 0;
    if (trim_pct > 40) trim_pct = 40;
    int drop = (m * trim_pct) / 100;
    if (drop * 2 >= m) drop = (m - 1) / 2;
    long long sum = 0;
    int keep = 0;
    for (int i = drop; i < m - drop; ++i) {
        if (i == drop || buf[i] != buf[i - 1]) {
            sum += buf[i];
            keep++;
        }
    }
    free(buf);
    return keep > 0 ? (int)(sum / keep) : 0;
}"""),
        ("v8_long_graph_bfs_dist", "shortest_path_small_adjmat", """
int shortest_path_small_adjmat(const int *adj, int len, int src, int dst) {
    if (!adj || len <= 0) return -1;
    int n = 1;
    while ((n + 1) * (n + 1) <= len && n < 8) n++;
    src = ((src % n) + n) % n;
    dst = ((dst % n) + n) % n;
    if (src == dst) return 0;
    int dist[8];
    for (int i = 0; i < n; ++i) dist[i] = -1;
    int q[16];
    int head = 0, tail = 0;
    dist[src] = 0;
    q[tail++] = src;
    while (head < tail) {
        int u = q[head++];
        for (int v = 0; v < n; ++v) {
            if (adj[u * n + v] > 0 && dist[v] == -1) {
                dist[v] = dist[u] + 1;
                if (v == dst) return dist[v];
                if (tail < 16) q[tail++] = v;
            }
        }
    }
    return dist[dst];
}"""),
        ("v8_long_base_convert_buf", "convert_u32_to_base_buf", """
void convert_u32_to_base_buf(uint32_t value, int base, char *out) {
    static const char DIGS[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    if (!out) return;
    if (base < 2 || base > 36) base = 16;
    char rev[40];
    int n = 0;
    if (value == 0U) {
        rev[n++] = '0';
    } else {
        while (value > 0U && n < 38) {
            rev[n++] = DIGS[value % (uint32_t)base];
            value /= (uint32_t)base;
        }
    }
    for (int i = 0; i < n; ++i) out[i] = rev[n - 1 - i];
    out[n] = '\\0';
}"""),
        ("v8_long_vigenere_codec", "vigenere_cipher_preserve_case", """
void vigenere_cipher_preserve_case(const char *text, const char *key, char *out) {
    if (!out) return;
    if (!text) { out[0] = '\\0'; return; }
    int klen = key ? (int)strlen(key) : 0;
    int shifts[64];
    int sn = 0;
    for (int i = 0; i < klen && sn < 64; ++i) {
        if (isalpha((unsigned char)key[i])) shifts[sn++] = tolower((unsigned char)key[i]) - 'a';
    }
    int w = 0, ki = 0;
    for (int i = 0; text[i] != '\\0' && w < 220; ++i) {
        unsigned char c = (unsigned char)text[i];
        if (isalpha(c) && sn > 0) {
            int base = isupper(c) ? 'A' : 'a';
            int sh = shifts[ki % sn];
            out[w++] = (char)(base + ((c - base + sh) % 26));
            ki++;
        } else {
            out[w++] = (char)c;
        }
    }
    out[w] = '\\0';
}"""),
        ("v8_long_token_hist_score", "analyze_text_profile_code", """
int analyze_text_profile_code(const char *s) {
    static const char VOWS[] = "aeiouAEIOU";
    if (!s) return 0;
    int words = 0, vowels = 0, digits = 0, punct = 0, upper = 0;
    int max_word = 0, cur_word = 0;
    int num_sum = 0, cur_num = 0, in_num = 0;
    for (int i = 0; s[i] != '\\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {
            if (cur_word == 0) words++;
            cur_word++;
            if (cur_word > max_word) max_word = cur_word;
            if (isupper(c)) upper++;
            if (strchr(VOWS, (char)c) != NULL) vowels++;
            if (in_num) { num_sum += cur_num; cur_num = 0; in_num = 0; }
        } else if (isdigit(c)) {
            digits++;
            in_num = 1;
            if (cur_num < 10000) cur_num = cur_num * 10 + (c - '0');
            cur_word = 0;
        } else {
            if (ispunct(c)) punct++;
            cur_word = 0;
            if (in_num) { num_sum += cur_num; cur_num = 0; in_num = 0; }
        }
    }
    if (in_num) num_sum += cur_num;
    return words * 17 + vowels * 5 + upper * 3 + digits * 11 + punct * 7 + max_word * 13 + (num_sum % 997);
}"""),
    ]
    for bid, fn, code in composites:
        items.append(_item(bid, "long_composites", fn, code, tags=["long_composites", "complex_cfg", "long_ghidra"]))

    return items


# =============================================================================
# Structured Text / Edge-Case Fuzz Seed Enrichment (Lever 4 — Train-Only!)
# =============================================================================
STRUCTURED_TEXT_SEEDS = [
    "",
    "a",
    "Is the sky blue? Yes! I am ready.",
    "Hello, World! aeiou AEIOU 0123456789",
    "  camelCaseWord  snake_case_id  HTTPServer2  ",
    "([{}]) <a+b> 'quoted (]' \"escaped \\\" [\"",
    "12, -45, +7; 0, 999, abc, -3",
    "[sec1]\\nfoo = 42\\n# comment\\nbar = -7\\n[sec2]\\nbaz = hello",
    "10 20 + 3 * 5 -",
    "a/b/../c/./d//e/../f",
    "++>+++[-<+>]<",
    "0x1A 0xFF01 hello 0x0 0xdead",
    "192.168.0.1",
    "1.12.3",
    "MMXXIV",
    "aaabbbccccd",
    "The quick brown fox jumps over the lazy dog!",
    "**bold** `code_var` [link text](http://x) _ital_",
    "if (x > 0) return x; else while (x < 5) x++;",
]

STRUCTURED_STR_LISTS = [
    ["flower", "flow", "flight"],
    ["ABC", "def", "GHI", ""],
    ["hello world", "HELLO", "1234", "a2b4"],
    ["zebra", "apple", "mango", "banana"],
    ["radar", "level", "test", "aa", "b"],
]


def build_structured_seeds_for_sig(sig) -> list[bytes]:
    """Generate wire-compatible Cursor inputs containing realistic English, punctuation, and edge cases."""
    out: list[bytes] = []
    seen: set[bytes] = set()
    cstr_in = [p for p in sig.params if p.kind == ParamKind.CSTR and p.name not in ("out", "dst", "buf_out")]
    cstr_arr = [p for p in sig.params if p.kind == ParamKind.CSTR_ARRAY]

    if cstr_arr:
        for lst in STRUCTURED_STR_LISTS:
            args = []
            for p in sig.params:
                if p.kind == ParamKind.CSTR_ARRAY:
                    args.append(lst)
                elif p.kind == ParamKind.CSTR and p.name not in ("out", "dst"):
                    args.append("lo")
                elif p.kind == ParamKind.SCALAR:
                    args.append(len(lst))
            try:
                b = encode_cursor_input(sig, args)
                if b and b not in seen:
                    seen.add(b)
                    out.append(b)
            except Exception:
                pass
    elif cstr_in:
        for idx, s1 in enumerate(STRUCTURED_TEXT_SEEDS):
            s2 = STRUCTURED_TEXT_SEEDS[(idx * 5 + 3) % len(STRUCTURED_TEXT_SEEDS)]
            args = []
            ci = 0
            for p in sig.params:
                if p.kind == ParamKind.CSTR and p.name not in ("out", "dst"):
                    args.append(s1 if ci == 0 else s2)
                    ci += 1
                elif p.kind == ParamKind.SCALAR:
                    args.append([0, 1, 2, 16, 42, 2024, 1999][idx % 7])
            try:
                b = encode_cursor_input(sig, args)
                if b and b not in seen:
                    seen.add(b)
                    out.append(b)
            except Exception:
                pass
    return out


def _gen_family_v8_expansion() -> list[dict[str, Any]]:
    """Parameterized expansion (~96 additional rich bases) across all 4 HumanEval gap axes."""
    items: list[dict[str, Any]] = []

    # 7A. 24 diverse heap-allocated string/array builders (malloc + realloc + clean '\0' termination)
    str_pred_specs = [
        ("v8_exp_hstr_vowels_up", "alloc_uppercase_vowels", "strchr(\"aeiou\", c) != NULL", "(char)toupper(uc)", "c"),
        ("v8_exp_hstr_cons_drop", "alloc_drop_consonants", "isalpha(uc) && strchr(\"aeiouAEIOU\", c) == NULL", None, "c"),
        ("v8_exp_hstr_digits_pad", "alloc_bracket_digits", "isdigit(uc)", "'#'", "c"),
        ("v8_exp_hstr_swap_alt", "alloc_alternate_case_alpha", "isalpha(uc)", "((idx & 1) ? (char)toupper(uc) : (char)tolower(uc))", "c"),
        ("v8_exp_hstr_dedup_runs", "alloc_collapse_char_runs", "w > 0 && out[w - 1] == c", None, "c"),
        ("v8_exp_hstr_hex_only", "alloc_extract_hex_upper", "!isxdigit(uc)", None, "(char)toupper(uc)"),
        ("v8_exp_hstr_punct_esc", "alloc_underscore_punct", "ispunct(uc)", "'_'", "c"),
        ("v8_exp_hstr_rot13_heap", "alloc_rot13_copy", "isalpha(uc)", "((isupper(uc)?'A':'a') + ((c - (isupper(uc)?'A':'a') + 13) % 26))", "c"),
    ]
    for bid, fn, cond, repl, default_c in str_pred_specs:
        body_branch = (
            f"if ({cond}) continue;\n            out[w++] = {default_c};"
            if repl is None
            else f"if ({cond}) out[w++] = {repl};\n            else out[w++] = {default_c};"
        )
        code = f"""
char *{fn}(const char *s) {{
    if (!s) return NULL;
    size_t n = strlen(s);
    size_t cap = n + 16;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t w = 0;
    size_t idx = 0;
    for (size_t i = 0; i < n; ++i) {{
        unsigned char uc = (unsigned char)s[i];
        char c = (char)uc;
        if (isalpha(uc)) idx++;
        if (w + 4 >= cap) {{
            cap *= 2;
            char *tmp = (char *)realloc(out, cap);
            if (!tmp) {{ free(out); return NULL; }}
            out = tmp;
        }}
        {body_branch}
    }}
    out[w] = '\\0';
    return out;
}}
"""
        items.append(_item(bid, "heap_builders", fn, code, tags=["heap_builders", "heap_alloc", "string_buf"]))

    # 7B. 16 dynamic heap int-array transforms (filter + map + sort + prefix/diff)
    arr_specs = [
        ("v8_exp_harr_pos_sq", "alloc_sorted_pos_squares", "v > 0", "((v > 10000 ? 10000 : v) * (v > 10000 ? 10000 : v))", 1),
        ("v8_exp_harr_odd_abs", "alloc_sorted_odd_abs", "(v & 1) != 0", "(v < 0 ? (v == INT_MIN ? INT_MAX : -v) : v)", 1),
        ("v8_exp_harr_mod3_keep", "alloc_mod3_nonzero_sorted", "(v % 3) != 0", "(v * 2 + 1)", 1),
        ("v8_exp_harr_range_clamp", "alloc_in_range_dedup", "v >= -500 && v <= 500", "v", 2),
        ("v8_exp_harr_neg_flip", "alloc_negatives_flipped", "v < 0", "(v == INT_MIN ? INT_MAX : -v)", 2),
        ("v8_exp_harr_mult5_div", "alloc_div5_quotients", "(v % 5) == 0", "(v / 5)", 1),
        ("v8_exp_harr_peaks_only", "alloc_local_peaks", "i > 0 && i + 1 < n && arr[i] > arr[i-1] && arr[i] > arr[i+1]", "v", 0),
        ("v8_exp_harr_valleys_only", "alloc_local_valleys", "i > 0 && i + 1 < n && arr[i] < arr[i-1] && arr[i] < arr[i+1]", "v", 0),
    ]
    for idx, (bid, fn, cond, expr, mode) in enumerate(arr_specs):
        post = ""
        if mode >= 1:
            post += f"    if (w > 1) qsort(res, (size_t)w, sizeof(int), cmp_exp_{idx});\n"
        if mode == 2:
            post += "    int u = 0;\n    for (int k = 0; k < w; ++k) if (u == 0 || res[k] != res[u - 1]) res[u++] = res[k];\n    w = u;\n"
        cmp_fn = f"""static int cmp_exp_{idx}(const void *a, const void *b) {{
    int va = *(const int *)a, vb = *(const int *)b;
    return (va > vb) - (va < vb);
}}\n""" if mode >= 1 else ""
        code = f"""{cmp_fn}int *{fn}(const int *arr, int n, int *out_len) {{
    if (out_len) *out_len = 0;
    if (!arr || n <= 0) return NULL;
    int cap = 8;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) return NULL;
    int w = 0;
    for (int i = 0; i < n; ++i) {{
        int v = arr[i];
        if ({cond}) {{
            if (w == cap) {{
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) {{ free(res); return NULL; }}
                res = tmp;
            }}
            res[w++] = {expr};
        }}
    }}
{post}    if (out_len) *out_len = w;
    return res;
}}
"""
        items.append(_item(bid, "heap_builders", fn, code, tags=["heap_builders", "heap_alloc"]))

    # 7C. 20 .rodata lookup-table & multi-pass character/byte hashers + codecs
    for k in range(1, 11):
        lut26 = ", ".join(str(((i * (k * 5 + 3) + k * 11) % 29) - 10) for i in range(26))
        lut10 = ", ".join(str(((i * (k * 7 + 1) + 3) % 17) - 5) for i in range(10))
        code = f"""
int score_text_alpha_digit_lut_{k}(const char *s) {{
    static const int AL[26] = {{ {lut26} }};
    static const int DG[10] = {{ {lut10} }};
    if (!s) return 0;
    int total = 0;
    int word_len = 0;
    int word_score = 0;
    int word_idx = 0;
    for (int i = 0; ; ++i) {{
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {{
            int w = AL[tolower(c) - 'a'];
            if (isupper(c)) w = w * 2 + 1;
            word_score += w;
            word_len++;
        }} else if (isdigit(c)) {{
            word_score += DG[c - '0'] * (word_len + 1);
            word_len++;
        }} else {{
            if (word_len > 0) {{
                word_idx++;
                int mult = (word_idx & 1) ? 1 : 2;
                if (word_len >= 5) word_score += {k * 3};
                total += word_score * mult;
                word_score = 0;
                word_len = 0;
            }}
            if (c == '\\0') break;
        }}
    }}
    return total;
}}
"""
        items.append(_item(f"v8_exp_lut_text_{k}", "rodata_lut", f"score_text_alpha_digit_lut_{k}", code, tags=["rodata_lut", "rodata_global", "string_buf"]))

    # 7D. 16 .rodata float/double coefficient filters & multi-pass SIMD-vectorized loops
    for k in range(1, 9):
        c0 = round(0.125 * (k + 1), 4)
        c1 = round(-0.0625 * (k + 2), 4)
        c2 = round(0.25 * ((k % 3) + 1), 4)
        c3 = round(0.03125 * (k + 5), 4)
        code = f"""
double simd_poly_window_energy_{k}(const double *x, int n) {{
    static const double COEF[4] = {{ {c0}, {c1}, {c2}, {c3} }};
    if (!x || n <= 0) return 0.0;
    double mean = 0.0;
    int valid = 0;
    for (int i = 0; i < n; ++i) {{
        if (isfinite(x[i])) {{
            double v = x[i];
            if (v > 1e4) v = 1e4; else if (v < -1e4) v = -1e4;
            mean += v;
            valid++;
        }}
    }}
    if (valid == 0) return 0.0;
    mean /= (double)valid;
    double energy = 0.0;
    for (int i = 0; i < n; ++i) {{
        double v = isfinite(x[i]) ? x[i] : mean;
        if (v > 1e4) v = 1e4; else if (v < -1e4) v = -1e4;
        double d = v - mean;
        double w = COEF[i & 3];
        energy += w * d * d + fabs(d) * COEF[(i + 1) & 3];
    }}
    return energy;
}}
"""
        items.append(_item(f"v8_exp_simd_f64_{k}", "long_cfg_simd", f"simd_poly_window_energy_{k}", code, tags=["long_cfg_simd", "rodata_global"]))

    # 7E. 12 long multi-pass integer array state machines (segment/peak/balance/prefix)
    for k in range(1, 7):
        code = f"""
int multipass_segment_audit_{k}(const int *arr, int n, int thr) {{
    if (!arr || n <= 0) return 0;
    int best_run = 0, cur_run = 0;
    int switches = 0, prev_side = 0;
    long long pos_sum = 0, neg_sum = 0;
    int peaks = 0;
    for (int i = 0; i < n; ++i) {{
        int v = arr[i];
        int side = (v > thr) ? 1 : (v < thr) ? -1 : 0;
        if (side != 0 && prev_side != 0 && side != prev_side) switches++;
        if (side != 0) prev_side = side;
        if (v >= thr) {{
            cur_run++;
            if (cur_run > best_run) best_run = cur_run;
            pos_sum += (long long)(v - thr);
        }} else {{
            cur_run = 0;
            neg_sum += (long long)(thr - v);
        }}
        if (i > 0 && i + 1 < n && arr[i] > arr[i - 1] && arr[i] > arr[i + 1]) peaks++;
    }}
    int bal = (pos_sum >= neg_sum) ? 1 : -1;
    return best_run * {k + 3} + switches * {k + 1} + peaks * 7 + bal * 11 + (int)((pos_sum ^ neg_sum) & 255LL);
}}
"""
        items.append(_item(f"v8_exp_seg_audit_{k}", "long_cfg_simd", f"multipass_segment_audit_{k}", code, tags=["long_cfg_simd", "complex_cfg"]))

    # 7F. 8 multi-pass string-array (char **, int n) analyzers
    for k, (bid, fn, mode) in enumerate([
        ("v8_exp_sarr_palin_cnt", "count_palindrome_strings", 0),
        ("v8_exp_sarr_alpha_only", "count_pure_alpha_strings", 1),
        ("v8_exp_sarr_has_digit_up", "count_mixed_digit_upper", 2),
        ("v8_exp_sarr_unique_len", "count_distinct_str_lengths", 3),
    ]):
        if mode == 0:
            inner = """int ok = (len > 0);
        for (int a = 0, b = len - 1; ok && a < b; ++a, --b) {
            if (tolower((unsigned char)s[a]) != tolower((unsigned char)s[b])) ok = 0;
        }
        if (ok) ans += len;"""
        elif mode == 1:
            inner = """int ok = (len > 0);
        for (int j = 0; ok && j < len; ++j) if (!isalpha((unsigned char)s[j])) ok = 0;
        if (ok) ans++;"""
        elif mode == 2:
            inner = """int hd = 0, hu = 0;
        for (int j = 0; j < len; ++j) {
            if (isdigit((unsigned char)s[j])) hd = 1;
            if (isupper((unsigned char)s[j])) hu = 1;
        }
        if (hd && hu) ans += (i + 1);"""
        else:
            inner = """int cl = len < 63 ? len : 63;
        if (!seen_len[cl]) { seen_len[cl] = 1; ans++; }"""
        code = f"""
int {fn}(char **words, int n) {{
    if (!words || n <= 0) return 0;
    uint8_t seen_len[64];
    memset(seen_len, 0, sizeof(seen_len));
    int ans = 0;
    for (int i = 0; i < n; ++i) {{
        const char *s = words[i];
        if (!s) continue;
        int len = (int)strlen(s);
        {inner}
    }}
    return ans;
}}
"""
        items.append(_item(bid, "cstr_array_abi", fn, code, tags=["cstr_array_abi", "string_buf", "multi_ptr_abi"]))

    return items


def generate_all_v8_bases() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    items.extend(_gen_family_long_string_fsm())
    items.extend(_gen_family_rodata_lut())
    items.extend(_gen_family_heap_builders())
    items.extend(_gen_family_long_cfg_simd())
    items.extend(_gen_family_cstr_array_abi())
    items.extend(_gen_family_long_composites())
    items.extend(_gen_family_v8_expansion())
    # Deduplicate by base_id
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for it in items:
        if it["base_id"] not in seen:
            seen.add(it["base_id"])
            uniq.append(it)
    return uniq


def _check_one(it: dict[str, Any]) -> tuple[str, bool, str, int, int]:
    bid = it["base_id"]
    sig = parse_c_signature(it["ref_code"], target_name=it["orig_func_name"], extra_deps=it.get("extra_deps", ""))
    if not sig or not sig.supported:
        return bid, False, f"sig_unsupported:{sig.unsupported_reason if sig else 'parse_fail'}", 0, 0
    inputs = build_structured_seeds_for_sig(sig) + generate_seeded_inputs(
        int(hashlib.sha256(bid.encode()).hexdigest()[:8], 16), n_inputs=20, include_boundaries=True
    )
    res = compile_and_run_single(
        it["ref_code"], sig, inputs[:28], extra_deps=it.get("extra_deps", ""), sanitizers=True, opt_level="O1"
    )
    if not res.compiled:
        return bid, False, f"compile_fail:{res.compile_error[:140]}", 0, 0
    outs = res.outputs or []
    ok_outs = [o for o in outs if o.outcome == OUTCOME_OK]
    digests = {o.digest() for o in ok_outs if o.digest()}
    if len(ok_outs) < len(outs) * 0.9:
        return bid, False, f"asan_crash:{len(ok_outs)}/{len(outs)} ok", len(ok_outs), len(digests)
    if len(digests) < 2:
        return bid, False, f"low_entropy:only {len(digests)} distinct digest", len(ok_outs), len(digests)
    return bid, True, "", len(ok_outs), len(digests)


def run_self_test(workers: int = 4) -> int:
    items = generate_all_v8_bases()
    fams = Counter(it["family"] for it in items)
    print(f"[v8 gen] Generated {len(items)} unique rich C bases: {dict(sorted(fams.items()))}")

    # 1. Anti-leakage check against ALL eval_*.jsonl + train_rl_v4.jsonl
    eval_dir = _REPO_ROOT / "datasets_built"
    eval_files = sorted(eval_dir.glob("eval_*.jsonl"))
    eval_exact: set[str] = set()
    eval_shingles: list[tuple[str, set[tuple[str, ...]], set[tuple[str, ...]]]] = []
    seen_rc: set[str] = set()
    for ef in eval_files:
        for ln in ef.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            rc = (r.get("ref_code") or "").strip()
            if not rc:
                continue
            norm = re.sub(r"\s+", " ", rc)
            eval_exact.add(hashlib.sha256(norm.encode()).hexdigest())
            if norm not in seen_rc:
                seen_rc.add(norm)
                eval_shingles.append((
                    f"{ef.name}:{r.get('task_id', '?')}",
                    token_shingles(rc, k=5, normalize_literals=False),
                    token_shingles(rc, k=5, normalize_literals=True),
                ))

    exact_hits = 0
    shingle_hits: list[tuple[str, str, float, float]] = []
    max_j = 0.0
    for it in items:
        rc = it["ref_code"]
        nh = hashlib.sha256(re.sub(r"\s+", " ", rc).encode()).hexdigest()
        if nh in eval_exact:
            exact_hits += 1
        s_raw = token_shingles(rc, k=5, normalize_literals=False)
        s_lit = token_shingles(rc, k=5, normalize_literals=True)
        bj = bjl = 0.0
        bref = ""
        for eid, er, el in eval_shingles:
            j = jaccard_sim(s_raw, er)
            jl = jaccard_sim(s_lit, el)
            if j > bj:
                bj = j
                bref = eid
            if jl > bjl:
                bjl = jl
        if bj > max_j:
            max_j = bj
        if bj >= 0.70 or bjl >= 0.70:
            shingle_hits.append((it["base_id"], bref, bj, bjl))

    print(f"[Anti-Leakage vs {len(eval_files)} eval files ({len(eval_shingles)} unique eval funcs)]")
    print(f"  exact_overlap={exact_hits}, shingle>=0.70={len(shingle_hits)}, max_jaccard={max_j:.4f}")
    for h in shingle_hits[:10]:
        print("  LEAK_HIT:", h)

    # 2. Signature + ASan/UBSan + entropy gate
    fails = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_check_one, it) for it in items]
        for fut in as_completed(futs):
            bid, ok, msg, n_ok, n_dig = fut.result()
            if not ok:
                fails.append((bid, msg))
    print(f"[ASan/UBSan + Sig + Entropy Gate] {len(items) - len(fails)}/{len(items)} PASSED")
    for bid, msg in sorted(fails):
        print(f"  FAIL {bid}: {msg}")

    return 0 if (exact_hits == 0 and len(shingle_hits) == 0 and len(fails) == 0) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(run_self_test(workers=args.workers))
    items = generate_all_v8_bases()
    print(f"Generated {len(items)} v8 bases:", Counter(it["family"] for it in items))

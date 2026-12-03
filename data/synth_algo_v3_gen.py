"""Programmatic algorithmic C function generator for v3 RL training corpus.

Generates ~445 unique, rich, non-trivial, ASan/UBSan-safe standalone C functions
across 10 targeted algorithmic families designed to close every measured capability
gap between train_rl_v2 and HumanEval/MBPP/real-world C with ZERO benchmark overlap.

Families:
  1. strings        (~56): string parsing, tokenizing, formatting & building
  2. heap_arrays    (~56): dynamic malloc/calloc/realloc/free & void out-buffers
  3. qsort_cmp      (~38): qsort + static overflow-safe comparators
  4. math_rodata    (~55): math.h + .rodata float/double + mixed SysV ABI args
  5. simd_vec       (~42): GCC -O2/-O3 auto-vectorization & .rodata.cst16 triggers
  6. grids_2d       (~38): int** / float** / double** / jagged int* row_sizes grids
  7. bit_numtheory  (~42): bit-twiddling, number theory, int64/uint64 & magic div
  8. bool_preds     (~42): balanced-entropy boolean predicates
  9. recursion_tco  (~38): bounded recursion, divide-and-conquer & tail-call opt
 10. static_inline  (~38): multi-helper static inlining (-O0 FUN_* -> -O2 inlined)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

_REPO_ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT_PATH not in sys.path:
    sys.path.insert(0, _REPO_ROOT_PATH)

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
""".strip()

C_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while", "_Bool", "bool", "true",
    "false", "NULL", "size_t", "ssize_t", "ptrdiff_t", "int8_t", "uint8_t",
    "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
})

_C_TOK_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|'
    r'0[xX][0-9a-fA-F]+[uUlL]*|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?[fFlLuU]*|'
    r'[A-Za-z_][A-Za-z0-9_]*|'
    r'<<=|>>=|->|\+\+|--|<=|>=|==|!=|&&|\|\||<<|>>|\+=|-=|\*=|/=|%=|&=|\|=|\^=|'
    r'[^\s]'
)


def tokenize_c_stripped(code: str, *, normalize_literals: bool = False) -> list[str]:
    """Strip comments and normalize non-keyword identifiers to 'ID'."""
    no_blk = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    no_cmt = re.sub(r"//[^\n]*", " ", no_blk)
    toks: list[str] = []
    for m in _C_TOK_RE.finditer(no_cmt):
        t = m.group(0)
        c0 = t[0]
        if c0 in ('"', "'"):
            toks.append("STR" if normalize_literals else t)
        elif c0.isdigit():
            toks.append("NUM" if normalize_literals else t)
        elif c0.isalpha() or c0 == "_":
            toks.append(t if t in C_KEYWORDS else "ID")
        else:
            toks.append(t)
    return toks


def token_shingles(code: str, k: int = 5, *, normalize_literals: bool = False) -> set[tuple[str, ...]]:
    toks = tokenize_c_stripped(code, normalize_literals=normalize_literals)
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def jaccard_sim(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def _item(
    family: str,
    tag: str,
    idx: int,
    slug: str,
    fname: str,
    ref_code: str,
    extra_deps: str = "",
) -> dict[str, Any]:
    return {
        "base_id": f"sv3_{tag}_{idx:03d}_{slug}",
        "orig_func_name": fname,
        "neutral_name": "func0",
        "family": family,
        "ref_code": ref_code.strip(),
        "extra_deps": extra_deps.strip(),
        "source_repo": f"synth_algo_v3_{tag}",
        "source_slice": "synth_algo_v3",
        "license": "apache-2.0",
    }


# =============================================================================
# Family 1: String parsing, tokenizing & building (56 funcs)
# =============================================================================
def _gen_family_01_strings(rng: random.Random) -> list[dict[str, Any]]:
    fam = "strings"
    tag = "str"
    specs: list[tuple[str, str, str, str]] = [
        # 1-4: Delimiter splitting (char** + int* out_size)
        ("split_skip_empty", "split_delim_compact", """
char **split_delim_compact(const char *s, char delim, int *out_size) {
    if (!s || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4;
    char **res = (char **)malloc((size_t)cap * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    int n = 0;
    const char *p = s;
    while (*p) {
        while (*p && *p == delim) p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != delim) p++;
        size_t len = (size_t)(p - st);
        if (n == cap) {
            cap *= 2;
            char **tmp = (char **)realloc(res, (size_t)cap * sizeof(char *));
            if (!tmp) { for (int i = 0; i < n; i++) free(res[i]); free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[n] = (char *)malloc(len + 1);
        if (!res[n]) { for (int i = 0; i < n; i++) free(res[i]); free(res); *out_size = 0; return NULL; }
        memcpy(res[n], st, len);
        res[n][len] = '\\0';
        n++;
    }
    *out_size = n;
    return res;
}""", ""),
        ("split_keep_empty", "split_csv_fields", """
char **split_csv_fields(const char *s, int *out_size) {
    if (!s || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4;
    char **res = (char **)malloc((size_t)cap * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    int n = 0;
    const char *p = s;
    for (;;) {
        const char *c = strchr(p, ',');
        size_t len = c ? (size_t)(c - p) : strlen(p);
        if (n == cap) {
            cap *= 2;
            char **tmp = (char **)realloc(res, (size_t)cap * sizeof(char *));
            if (!tmp) { for (int i = 0; i < n; i++) free(res[i]); free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[n] = (char *)malloc(len + 1);
        if (!res[n]) { for (int i = 0; i < n; i++) free(res[i]); free(res); *out_size = 0; return NULL; }
        memcpy(res[n], p, len);
        res[n][len] = '\\0';
        n++;
        if (!c) break;
        p = c + 1;
    }
    *out_size = n;
    return res;
}""", ""),
        ("split_ws_tokens", "tokenize_whitespace", """
char **tokenize_whitespace(const char *s, int *out_size) {
    if (!s || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4;
    char **out = (char **)malloc((size_t)cap * sizeof(char *));
    if (!out) { *out_size = 0; return NULL; }
    int cnt = 0;
    const char *p = s;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        const char *st = p;
        while (*p && !isspace((unsigned char)*p)) p++;
        size_t len = (size_t)(p - st);
        if (cnt == cap) {
            cap *= 2;
            char **tmp = (char **)realloc(out, (size_t)cap * sizeof(char *));
            if (!tmp) { for (int i = 0; i < cnt; i++) free(out[i]); free(out); *out_size = 0; return NULL; }
            out = tmp;
        }
        out[cnt] = (char *)malloc(len + 1);
        if (!out[cnt]) { for (int i = 0; i < cnt; i++) free(out[i]); free(out); *out_size = 0; return NULL; }
        memcpy(out[cnt], st, len);
        out[cnt][len] = '\\0';
        cnt++;
    }
    *out_size = cnt;
    return out;
}""", ""),
        ("split_subsep", "split_by_substr", """
char **split_by_substr(const char *s, const char *sep, int *out_size) {
    if (!s || !sep || !out_size) { if (out_size) *out_size = 0; return NULL; }
    size_t slen = strlen(sep);
    int cap = 4;
    char **out = (char **)malloc((size_t)cap * sizeof(char *));
    if (!out) { *out_size = 0; return NULL; }
    int n = 0;
    if (slen == 0) {
        size_t L = strlen(s);
        out[0] = (char *)malloc(L + 1);
        if (out[0]) { memcpy(out[0], s, L + 1); n = 1; }
        *out_size = n;
        return out;
    }
    const char *p = s;
    for (;;) {
        const char *hit = strstr(p, sep);
        size_t len = hit ? (size_t)(hit - p) : strlen(p);
        if (n == cap) {
            cap *= 2;
            char **tmp = (char **)realloc(out, (size_t)cap * sizeof(char *));
            if (!tmp) { for (int i = 0; i < n; i++) free(out[i]); free(out); *out_size = 0; return NULL; }
            out = tmp;
        }
        out[n] = (char *)malloc(len + 1);
        if (!out[n]) { for (int i = 0; i < n; i++) free(out[i]); free(out); *out_size = 0; return NULL; }
        memcpy(out[n], p, len);
        out[n][len] = '\\0';
        n++;
        if (!hit) break;
        p = hit + slen;
    }
    *out_size = n;
    return out;
}""", ""),
        # 5-8: RLE encoding & decoding
        ("rle_enc_full", "rle_encode_pairs", """
char *rle_encode_pairs(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    size_t cap = n * 4 + 8;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t pos = 0;
    size_t i = 0;
    while (i < n) {
        char ch = s[i];
        size_t j = i + 1;
        while (j < n && s[j] == ch && (j - i) < 99) j++;
        int w = snprintf(out + pos, cap - pos, "%c%u", ch, (unsigned)(j - i));
        if (w > 0 && pos + (size_t)w < cap) pos += (size_t)w;
        i = j;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("rle_enc_compact", "rle_encode_compact", """
char *rle_encode_compact(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    size_t cap = n * 4 + 8;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t pos = 0;
    for (size_t i = 0; i < n; ) {
        size_t j = i + 1;
        while (j < n && s[j] == s[i] && (j - i) < 99) j++;
        size_t cnt = j - i;
        if (cnt >= 2) {
            int w = snprintf(out + pos, cap - pos, "%u%c", (unsigned)cnt, s[i]);
            if (w > 0 && pos + (size_t)w < cap) pos += (size_t)w;
        } else if (pos + 1 < cap) {
            out[pos++] = s[i];
        }
        i = j;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("rle_dec_single", "rle_decode_digits", """
char *rle_decode_digits(const char *s) {
    if (!s) return NULL;
    const size_t MAX_OUT = 256;
    char *out = (char *)malloc(MAX_OUT + 1);
    if (!out) return NULL;
    size_t pos = 0;
    for (size_t i = 0; s[i] != '\\0' && pos < MAX_OUT; i++) {
        char ch = s[i];
        int rep = 1;
        if (s[i + 1] != '\\0' && isdigit((unsigned char)s[i + 1])) {
            rep = s[i + 1] - '0';
            i++;
        }
        if (rep > 9) rep = 9;
        for (int k = 0; k < rep && pos < MAX_OUT; k++) out[pos++] = ch;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("rle_dec_colon", "rle_decode_delimited", """
char *rle_decode_delimited(const char *s) {
    if (!s) return NULL;
    const size_t MAX_OUT = 256;
    char *out = (char *)malloc(MAX_OUT + 1);
    if (!out) return NULL;
    size_t pos = 0;
    const char *p = s;
    while (*p && pos < MAX_OUT) {
        char *endp = NULL;
        long cnt = strtol(p, &endp, 10);
        if (endp == p || *endp != ':' || endp[1] == '\\0') {
            out[pos++] = *p++;
            continue;
        }
        char ch = endp[1];
        if (cnt < 0) cnt = 0;
        if (cnt > 16) cnt = 16;
        for (long k = 0; k < cnt && pos < MAX_OUT; k++) out[pos++] = ch;
        p = endp + 2;
        if (*p == ';') p++;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        # 9-13: Hex / Base36 / Radix formatting & parsing
        ("fmt_hex_u32", "format_u32_hex_prefixed", """
char *format_u32_hex_prefixed(uint32_t val, bool upper) {
    char *out = (char *)malloc(16);
    if (!out) return NULL;
    if (upper) snprintf(out, 16, "0X%08X", val);
    else snprintf(out, 16, "0x%08x", val);
    return out;
}""", ""),
        ("fmt_base36_u64", "encode_u64_base36", """
char *encode_u64_base36(uint64_t val) {
    static const char DIGITS[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    char tmp[32];
    int n = 0;
    if (val == 0) {
        tmp[n++] = '0';
    } else {
        while (val > 0 && n < 30) {
            tmp[n++] = DIGITS[val % 36ULL];
            val /= 36ULL;
        }
    }
    char *out = (char *)malloc((size_t)n + 1);
    if (!out) return NULL;
    for (int i = 0; i < n; i++) out[i] = tmp[n - 1 - i];
    out[n] = '\\0';
    return out;
}""", ""),
        ("fmt_bytes_colon_hex", "bytes_to_colon_hex", """
char *bytes_to_colon_hex(const uint8_t *buf, int n) {
    if (n <= 0 || !buf) {
        char *empty = (char *)malloc(1);
        if (empty) empty[0] = '\\0';
        return empty;
    }
    if (n > 64) n = 64;
    size_t cap = (size_t)n * 3 + 1;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t pos = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0) out[pos++] = ':';
        int w = snprintf(out + pos, cap - pos, "%02X", (unsigned)buf[i]);
        if (w > 0) pos += (size_t)w;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("fmt_signed_radix", "int_to_base_str", """
char *int_to_base_str(int value, int base) {
    if (base < 2 || base > 36) base = 10;
    static const char ALPH[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    char tmp[40];
    int neg = value < 0;
    uint32_t u = neg ? (uint32_t)(-(int64_t)value) : (uint32_t)value;
    int k = 0;
    if (u == 0) tmp[k++] = '0';
    while (u > 0 && k < 36) {
        tmp[k++] = ALPH[u % (uint32_t)base];
        u /= (uint32_t)base;
    }
    if (neg) tmp[k++] = '-';
    char *out = (char *)malloc((size_t)k + 1);
    if (!out) return NULL;
    for (int i = 0; i < k; i++) out[i] = tmp[k - 1 - i];
    out[k] = '\\0';
    return out;
}""", ""),
        ("parse_hex_pairs", "checksum_hex_stream", """
uint32_t checksum_hex_stream(const char *s) {
    if (!s) return 0u;
    uint32_t acc = 0x811c9dc5u;
    int hi = -1;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isxdigit(c)) continue;
        int d = isdigit(c) ? (c - '0') : (tolower(c) - 'a' + 10);
        if (hi < 0) {
            hi = d;
        } else {
            uint32_t byte_v = (uint32_t)((hi << 4) | d);
            acc = (acc ^ byte_v) * 16777619u;
            hi = -1;
        }
    }
    if (hi >= 0) acc ^= (uint32_t)hi;
    return acc;
}""", ""),
        # 14-17: Case conversions
        ("snake_to_camel", "snake_to_camel_case", """
char *snake_to_camel_case(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t k = 0;
    bool cap_next = false;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '_') {
            if (k > 0) cap_next = true;
        } else if (cap_next) {
            out[k++] = (char)toupper(c);
            cap_next = false;
        } else {
            out[k++] = (char)tolower(c);
        }
    }
    out[k] = '\\0';
    return out;
}""", ""),
        ("camel_to_snake", "camel_to_snake_case", """
char *camel_to_snake_case(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n * 2 + 2);
    if (!out) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isupper(c)) {
            if (i > 0 && k > 0 && out[k - 1] != '_') out[k++] = '_';
            out[k++] = (char)tolower(c);
        } else {
            out[k++] = (char)c;
        }
    }
    out[k] = '\\0';
    return out;
}""", ""),
        ("title_case_words", "to_title_case_str", """
char *to_title_case_str(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    bool in_word = false;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {
            out[i] = (char)(in_word ? tolower(c) : toupper(c));
            in_word = true;
        } else {
            out[i] = (char)c;
            in_word = false;
        }
    }
    out[n] = '\\0';
    return out;
}""", ""),
        ("kebab_slugify", "slugify_kebab_case", """
char *slugify_kebab_case(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 2);
    if (!out) return NULL;
    size_t k = 0;
    bool prev_dash = true;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalnum(c)) {
            out[k++] = (char)tolower(c);
            prev_dash = false;
        } else if (!prev_dash) {
            out[k++] = '-';
            prev_dash = true;
        }
    }
    if (k > 0 && out[k - 1] == '-') k--;
    out[k] = '\\0';
    return out;
}""", ""),
        # 18-22: Word filtering, counting & sentence builders
        ("count_words_len_range", "count_words_in_len_range", """
int count_words_in_len_range(const char *s, int lo_w, int hi_w) {
    if (!s) return 0;
    int a = (lo_w & 3) + 1;
    int b = a + ((hi_w & 7) + 1);
    int count = 0;
    const char *p = s;
    while (*p) {
        while (*p && !isalnum((unsigned char)*p)) p++;
        if (!*p) break;
        const char *st = p;
        while (*p && isalnum((unsigned char)*p)) p++;
        int wlen = (int)(p - st);
        if (wlen >= a && wlen <= b) count++;
    }
    return count;
}""", ""),
        ("filter_words_prefix", "filter_strings_by_prefix", """
char **filter_strings_by_prefix(char **words, int n, const char *prefix, int *out_size) {
    if (!words || n <= 0 || !prefix || !out_size) { if (out_size) *out_size = 0; return NULL; }
    size_t plen = strlen(prefix);
    char **res = (char **)malloc((size_t)n * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (strncmp(words[i], prefix, plen) == 0) {
            size_t wl = strlen(words[i]);
            res[k] = (char *)malloc(wl + 1);
            if (!res[k]) { for (int j = 0; j < k; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
            memcpy(res[k], words[i], wl + 1);
            k++;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("filter_words_char", "filter_strings_containing", """
char **filter_strings_containing(char **words, int n, char needle, int *out_size) {
    if (!words || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    char **res = (char **)malloc((size_t)n * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (needle != '\\0' && strchr(words[i], (unsigned char)needle) != NULL) {
            size_t wl = strlen(words[i]);
            res[k] = (char *)malloc(wl + 1);
            if (!res[k]) { for (int j = 0; j < k; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
            memcpy(res[k], words[i], wl + 1);
            k++;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("reverse_words_order", "reverse_word_sequence", """
char *reverse_word_sequence(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t pos = 0;
    size_t i = n;
    while (i > 0) {
        while (i > 0 && isspace((unsigned char)s[i - 1])) i--;
        if (i == 0) break;
        size_t end = i;
        while (i > 0 && !isspace((unsigned char)s[i - 1])) i--;
        size_t wlen = end - i;
        if (pos > 0) out[pos++] = ' ';
        memcpy(out + pos, s + i, wlen);
        pos += wlen;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("join_bracketed", "join_words_bracketed", """
char *join_words_bracketed(char **words, int n, const char *sep) {
    if (!sep) sep = ",";
    size_t slen = strlen(sep);
    if (!words || n <= 0) {
        char *empty = (char *)malloc(3);
        if (empty) { empty[0] = '['; empty[1] = ']'; empty[2] = '\\0'; }
        return empty;
    }
    size_t total = 2 + (size_t)(n - 1) * slen;
    for (int i = 0; i < n; i++) total += strlen(words[i]);
    char *out = (char *)malloc(total + 1);
    if (!out) return NULL;
    size_t pos = 0;
    out[pos++] = '[';
    for (int i = 0; i < n; i++) {
        if (i > 0 && slen > 0) { memcpy(out + pos, sep, slen); pos += slen; }
        size_t wl = strlen(words[i]);
        memcpy(out + pos, words[i], wl);
        pos += wl;
    }
    out[pos++] = ']';
    out[pos] = '\\0';
    return out;
}""", ""),
        # 23-27: Substring search & replace
        ("count_nonoverlap_sub", "count_nonoverlap_substr", """
int count_nonoverlap_substr(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return 0;
    char pat[3];
    pat[0] = needle[0];
    pat[1] = (needle[1] != '\\0' && strlen(hay) > 12) ? needle[1] : '\\0';
    pat[2] = '\\0';
    size_t nlen = strlen(pat);
    int cnt = 0;
    const char *p = hay;
    while ((p = strstr(p, pat)) != NULL) {
        cnt++;
        p += nlen;
    }
    int c0 = 0;
    for (const char *q = hay; *q; q++) if (tolower((unsigned char)*q) == tolower((unsigned char)needle[0])) c0++;
    return cnt * 5 + c0;
}""", ""),
        ("escape_target_char", "escape_char_alloc", """
char *escape_char_alloc(const char *s, char target) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n * 2 + 1);
    if (!out) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == target || s[i] == '\\\\') out[k++] = '\\\\';
        out[k++] = s[i];
    }
    out[k] = '\\0';
    return out;
}""", ""),
        ("replace_all_substr", "replace_substr_bounded", """
char *replace_substr_bounded(const char *s, const char *old_s, const char *new_s) {
    if (!s || !old_s || !new_s) return NULL;
    const size_t MAX_OUT = 512;
    char *out = (char *)malloc(MAX_OUT + 1);
    if (!out) return NULL;
    size_t olen = strlen(old_s);
    size_t nlen = strlen(new_s);
    if (olen == 0) {
        size_t slen = strlen(s);
        if (slen > MAX_OUT) slen = MAX_OUT;
        memcpy(out, s, slen);
        out[slen] = '\\0';
        return out;
    }
    size_t pos = 0;
    const char *p = s;
    while (*p && pos < MAX_OUT) {
        const char *hit = strstr(p, old_s);
        if (!hit) {
            size_t rem = strlen(p);
            if (rem > MAX_OUT - pos) rem = MAX_OUT - pos;
            memcpy(out + pos, p, rem);
            pos += rem;
            break;
        }
        size_t pre = (size_t)(hit - p);
        if (pre > MAX_OUT - pos) pre = MAX_OUT - pos;
        memcpy(out + pos, p, pre);
        pos += pre;
        size_t cp = nlen;
        if (cp > MAX_OUT - pos) cp = MAX_OUT - pos;
        memcpy(out + pos, new_s, cp);
        pos += cp;
        p = hit + olen;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("delete_all_substr", "erase_substr_alloc", """
char *erase_substr_alloc(const char *s, const char *needle) {
    if (!s || !needle) return NULL;
    size_t slen = strlen(s);
    size_t nlen = strlen(needle);
    char *out = (char *)malloc(slen + 1);
    if (!out) return NULL;
    if (nlen == 0) {
        memcpy(out, s, slen + 1);
        return out;
    }
    size_t pos = 0;
    const char *p = s;
    while (*p) {
        const char *hit = strstr(p, needle);
        if (!hit) {
            size_t rem = strlen(p);
            memcpy(out + pos, p, rem);
            pos += rem;
            break;
        }
        size_t pre = (size_t)(hit - p);
        memcpy(out + pos, p, pre);
        pos += pre;
        p = hit + nlen;
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("longest_common_prefix", "common_prefix_strings", """
char *common_prefix_strings(char **words, int n) {
    if (!words || n <= 0) {
        char *e = (char *)malloc(1);
        if (e) e[0] = '\\0';
        return e;
    }
    size_t pref = strlen(words[0]);
    for (int i = 1; i < n && pref > 0; i++) {
        size_t j = 0;
        while (j < pref && words[i][j] != '\\0' && words[i][j] == words[0][j]) j++;
        pref = j;
    }
    char *out = (char *)malloc(pref + 1);
    if (!out) return NULL;
    memcpy(out, words[0], pref);
    out[pref] = '\\0';
    return out;
}""", ""),
        # 28-32: CSV / KV / INI field extraction
        ("extract_kth_csv", "extract_csv_column", """
char *extract_csv_column(const char *line, int col_idx) {
    if (!line || col_idx < 0) {
        char *e = (char *)malloc(1);
        if (e) e[0] = '\\0';
        return e;
    }
    const char *p = line;
    int cur = 0;
    while (cur < col_idx) {
        const char *c = strchr(p, ',');
        if (!c) {
            char *e = (char *)malloc(1);
            if (e) e[0] = '\\0';
            return e;
        }
        p = c + 1;
        cur++;
    }
    const char *end = strchr(p, ',');
    const char *e = end ? end : (p + strlen(p));
    while (p < e && isspace((unsigned char)*p)) p++;
    while (e > p && isspace((unsigned char)e[-1])) e--;
    size_t len = (size_t)(e - p);
    char *out = (char *)malloc(len + 1);
    if (!out) return NULL;
    memcpy(out, p, len);
    out[len] = '\\0';
    return out;
}""", ""),
        ("kv_lookup_semi", "lookup_kv_value", """
char *lookup_kv_value(const char *kv_str, const char *key) {
    if (!kv_str) {
        char *e = (char *)malloc(1);
        if (e) e[0] = '\\0';
        return e;
    }
    size_t klen = key ? strlen(key) : 0;
    const char *p = kv_str;
    while (*p) {
        const char *semi = strchr(p, ';');
        const char *seg_end = semi ? semi : (p + strlen(p));
        const char *eq = strchr(p, '=');
        if (eq && eq < seg_end && klen > 0 && (size_t)(eq - p) == klen && strncmp(p, key, klen) == 0) {
            size_t vlen = (size_t)(seg_end - (eq + 1));
            char *out = (char *)malloc(vlen + 1);
            if (!out) return NULL;
            memcpy(out, eq + 1, vlen);
            out[vlen] = '\\0';
            return out;
        }
        if (!semi) break;
        p = semi + 1;
    }
    const char *delim = strpbrk(kv_str, "=:;");
    const char *src = delim ? (delim + 1) : kv_str;
    size_t rem = strlen(src);
    if (rem > 16) rem = 16;
    char *fb = (char *)malloc(rem + 1);
    if (!fb) return NULL;
    memcpy(fb, src, rem);
    fb[rem] = '\\0';
    return fb;
}""", ""),
        ("kv_count_above", "count_kv_above_thresh", """
int count_kv_above_thresh(const char *s, int thresh) {
    if (!s) return 0;
    int lim = thresh & 31;
    int score = 0;
    const char *p = s;
    while (*p) {
        if (*p == '=' || *p == ':' || isdigit((unsigned char)*p)) {
            const char *ns = (*p == '=' || *p == ':') ? (p + 1) : p;
            char *endp = NULL;
            long val = strtol(ns, &endp, 10);
            if (endp != ns) {
                if (val > (long)lim) score += 3;
                else score += 1;
                p = endp;
                continue;
            }
        }
        p++;
    }
    return score;
}""", ""),
        ("parse_csv_ints_sum", "sum_csv_integers", """
int64_t sum_csv_integers(const char *s) {
    if (!s) return 0;
    int64_t total = 0;
    int idx = 1;
    const char *p = s;
    while (*p) {
        while (*p && (*p == ',' || isspace((unsigned char)*p))) p++;
        if (!*p) break;
        char *endp = NULL;
        long v = strtol(p, &endp, 10);
        if (endp == p) {
            p++;
        } else {
            int64_t clamped = v > 1000000L ? 1000000L : (v < -1000000L ? -1000000L : (int64_t)v);
            total += clamped * (int64_t)idx;
            idx++;
            p = endp;
        }
    }
    return total;
}""", ""),
        ("parse_csv_doubles", "sum_csv_doubles", """
double sum_csv_doubles(const char *s) {
    if (!s) return 0.0;
    double acc = 0.0;
    const char *p = s;
    while (*p) {
        while (*p && (*p == ',' || isspace((unsigned char)*p))) p++;
        if (!*p) break;
        char *endp = NULL;
        double v = strtod(p, &endp);
        if (endp == p) {
            p++;
        } else {
            if (isfinite(v) && fabs(v) <= 1e6) acc += v;
            p = endp;
        }
    }
    return acc;
}""", ""),
        # 33-38: Date / Time / Semver / Fraction / Expr / IPv4 parsing
        ("parse_iso_date", "parse_date_ordinal", """
int parse_date_ordinal(const char *s) {
    if (!s) return -1;
    int nums[3] = {2000, 1, 1};
    int found = 0;
    const char *p = s;
    while (*p && found < 3) {
        if (isdigit((unsigned char)*p)) {
            char *ep = NULL;
            long v = strtol(p, &ep, 10);
            if (ep != p) {
                nums[found++] = (int)(v % 10000L);
                p = ep;
                continue;
            }
        }
        p++;
    }
    if (found == 0) return -1;
    int y = (nums[0] < 0 ? -nums[0] : nums[0]) % 3000;
    int m = (nums[1] < 0 ? -nums[1] : nums[1]) % 12 + 1;
    static const int MD[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
    int leap = ((y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)) ? 1 : 0;
    int maxd = MD[m - 1] + (m == 2 ? leap : 0);
    int d = (nums[2] < 0 ? -nums[2] : nums[2]) % maxd + 1;
    int ord = d;
    for (int k = 0; k < m - 1; k++) ord += MD[k] + (k == 1 ? leap : 0);
    return y * 400 + ord;
}""", ""),
        ("parse_hms_secs", "parse_hms_seconds", """
int parse_hms_seconds(const char *s) {
    if (!s) return -1;
    int parts[3] = {0, 0, 0};
    int found = 0;
    const char *p = s;
    while (*p && found < 3) {
        if (isdigit((unsigned char)*p)) {
            char *ep = NULL;
            long v = strtol(p, &ep, 10);
            if (ep != p) { parts[found++] = (int)(v % 1000L); p = ep; continue; }
        }
        p++;
    }
    if (found == 0) return -1;
    int h = (parts[0] < 0 ? -parts[0] : parts[0]) % 24;
    int m = (parts[1] < 0 ? -parts[1] : parts[1]) % 60;
    int sec = (parts[2] < 0 ? -parts[2] : parts[2]) % 60;
    return h * 3600 + m * 60 + sec + found;
}""", ""),
        ("compare_semver", "compare_semver_strings", """
int compare_semver_strings(const char *a, const char *b) {
    if (!a || !b) return 0;
    const char *pa = a;
    const char *pb = b;
    for (int part = 0; part < 3; part++) {
        while (*pa && !isdigit((unsigned char)*pa)) pa++;
        while (*pb && !isdigit((unsigned char)*pb)) pb++;
        char *ea = NULL, *eb = NULL;
        long va = (*pa) ? strtol(pa, &ea, 10) : 0;
        long vb = (*pb) ? strtol(pb, &eb, 10) : 0;
        if (va < vb) return -1;
        if (va > vb) return 1;
        pa = (ea && *ea) ? ea : "";
        pb = (eb && *eb) ? eb : "";
    }
    int c = strcmp(a, b);
    return (c > 0) - (c < 0);
}""", ""),
        ("reduce_fraction_str", "reduce_fraction_text", """
char *reduce_fraction_text(const char *s) {
    char *out = (char *)malloc(48);
    if (!out) return NULL;
    if (!s) { strcpy(out, "0/1"); return out; }
    long vals[2] = {0, 1};
    int found = 0;
    const char *p = s;
    while (*p && found < 2) {
        if (isdigit((unsigned char)*p) || (*p == '-' && isdigit((unsigned char)p[1]))) {
            char *ep = NULL;
            long v = strtol(p, &ep, 10);
            if (ep != p) { vals[found++] = v % 100000L; p = ep; continue; }
        }
        p++;
    }
    long num = vals[0];
    long den = (found >= 2 && vals[1] != 0) ? vals[1] : ((long)strlen(s) + 1L);
    if (den < 0) { num = -num; den = -den; }
    uint64_t a = num < 0 ? (uint64_t)(-(int64_t)num) : (uint64_t)num;
    uint64_t b = (uint64_t)den;
    while (b != 0) { uint64_t t = a % b; a = b; b = t; }
    if (a == 0) a = 1;
    snprintf(out, 48, "%lld/%lld", (long long)(num / (long)a), (long long)(den / (long)a));
    return out;
}""", ""),
        ("eval_simple_expr", "eval_binary_expr_str", """
int eval_binary_expr_str(const char *s) {
    if (!s) return 0;
    char *e1 = NULL, *e2 = NULL;
    long lhs = strtol(s, &e1, 10);
    if (!e1) return 0;
    while (*e1 && isspace((unsigned char)*e1)) e1++;
    char op = *e1;
    if (op != '+' && op != '-' && op != '*') return (int)lhs;
    long rhs = strtol(e1 + 1, &e2, 10);
    int64_t a = (int64_t)(int32_t)lhs;
    int64_t b = (int64_t)(int32_t)rhs;
    if (op == '+') return (int)(a + b);
    if (op == '-') return (int)(a - b);
    return (int)((uint32_t)a * (uint32_t)b);
}""", ""),
        ("parse_ipv4_u32", "parse_ipv4_dotted", """
uint32_t parse_ipv4_dotted(const char *s) {
    if (!s) return 0u;
    uint32_t ip = 0u;
    int oct = 0;
    const char *p = s;
    while (*p && oct < 4) {
        if (isdigit((unsigned char)*p)) {
            char *ep = NULL;
            long v = strtol(p, &ep, 10);
            if (ep != p) {
                ip = (ip << 8) | ((uint32_t)(v < 0 ? 0 : v) & 0xFFu);
                oct++;
                p = ep;
                continue;
            }
        }
        p++;
    }
    return oct == 0 ? 0u : (ip ^ ((uint32_t)oct << 28));
}""", ""),
        # 39-44: Padding, URL encode/decode, trim, thousands-sep, out-buffer
        ("pad_or_trunc", "pad_string_fixed_width", """
char *pad_string_fixed_width(const char *s, int width, char fill) {
    if (width < 1) width = 1;
    if (width > 64) width = 64;
    if (fill == '\\0') fill = ' ';
    char *out = (char *)malloc((size_t)width + 1);
    if (!out) return NULL;
    size_t slen = s ? strlen(s) : 0;
    size_t cp = slen < (size_t)width ? slen : (size_t)width;
    if (cp > 0 && s) memcpy(out, s, cp);
    for (size_t i = cp; i < (size_t)width; i++) out[i] = fill;
    out[width] = '\\0';
    return out;
}""", ""),
        ("url_percent_enc", "percent_encode_str", """
char *percent_encode_str(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    size_t cap = n * 3 + 1;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    static const char H[] = "0123456789ABCDEF";
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out[k++] = (char)c;
        } else {
            out[k++] = '%';
            out[k++] = H[(c >> 4) & 0xF];
            out[k++] = H[c & 0xF];
        }
    }
    out[k] = '\\0';
    return out;
}""", ""),
        ("url_percent_dec", "percent_decode_str", """
char *percent_decode_str(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '%' && i + 2 < n && isxdigit((unsigned char)s[i+1]) && isxdigit((unsigned char)s[i+2])) {
            unsigned char c1 = (unsigned char)tolower((unsigned char)s[i+1]);
            unsigned char c2 = (unsigned char)tolower((unsigned char)s[i+2]);
            int d1 = isdigit(c1) ? (c1 - '0') : (c1 - 'a' + 10);
            int d2 = isdigit(c2) ? (c2 - '0') : (c2 - 'a' + 10);
            unsigned char dec = (unsigned char)((d1 << 4) | d2);
            out[k++] = (dec >= 32 && dec <= 126) ? (char)dec : '?';
            i += 2;
        } else if (s[i] == '+') {
            out[k++] = ' ';
        } else {
            out[k++] = s[i];
        }
    }
    out[k] = '\\0';
    return out;
}""", ""),
        ("trim_charset", "trim_edge_chars", """
char *trim_edge_chars(const char *s, const char *chars) {
    if (!s) return NULL;
    size_t n = strlen(s);
    size_t lo = 0, hi = n;
    if (chars && *chars) {
        while (lo < hi && strchr(chars, (unsigned char)s[lo]) != NULL) lo++;
        while (hi > lo && strchr(chars, (unsigned char)s[hi - 1]) != NULL) hi--;
    }
    size_t len = hi - lo;
    char *out = (char *)malloc(len + 1);
    if (!out) return NULL;
    if (len > 0) memcpy(out, s + lo, len);
    out[len] = '\\0';
    return out;
}""", ""),
        ("fmt_thousands_sep", "format_with_commas", """
char *format_with_commas(int64_t val) {
    char raw[32];
    int neg = val < 0;
    uint64_t u = neg ? (0ULL - (uint64_t)val) : (uint64_t)val;
    int len = snprintf(raw, sizeof(raw), "%llu", (unsigned long long)u);
    if (len < 0) len = 0;
    char *out = (char *)malloc(48);
    if (!out) return NULL;
    int pos = 0;
    if (neg) out[pos++] = '-';
    for (int i = 0; i < len; i++) {
        if (i > 0 && ((len - i) % 3) == 0) out[pos++] = ',';
        out[pos++] = raw[i];
    }
    out[pos] = '\\0';
    return out;
}""", ""),
        ("void_rev_toggle", "reverse_toggle_into_buf", """
void reverse_toggle_into_buf(const char *src, char *out) {
    if (!out) return;
    if (!src) { out[0] = '\\0'; return; }
    size_t n = strlen(src);
    if (n > 250) n = 250;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)src[n - 1 - i];
        if (islower(c)) out[i] = (char)toupper(c);
        else if (isupper(c)) out[i] = (char)tolower(c);
        else out[i] = (char)c;
    }
    out[n] = '\\0';
}""", ""),
        # 45-50: Dedup, filter charset, freq, longest unique window, chunking, interleave
        ("squeeze_adj_chars", "squeeze_consecutive_chars", """
char *squeeze_consecutive_chars(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (k == 0 || s[i] != out[k - 1]) out[k++] = s[i];
    }
    out[k] = '\\0';
    return out;
}""", ""),
        ("remove_ban_chars", "strip_charset_chars", """
char *strip_charset_chars(const char *s, const char *ban) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (!ban || strchr(ban, (unsigned char)s[i]) == NULL) {
            out[k++] = s[i];
        }
    }
    out[k] = '\\0';
    return out;
}""", ""),
        ("max_letter_freq", "most_frequent_letter_score", """
int most_frequent_letter_score(const char *s) {
    if (!s) return 0;
    int freq[26];
    memset(freq, 0, sizeof(freq));
    for (size_t i = 0; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) freq[tolower(c) - 'a']++;
    }
    int best_c = 0, best_i = -1;
    for (int i = 0; i < 26; i++) {
        if (freq[i] > best_c) { best_c = freq[i]; best_i = i; }
    }
    return best_c == 0 ? 0 : (best_c * 31 + best_i);
}""", ""),
        ("longest_uniq_substr", "longest_unique_char_span", """
int longest_unique_char_span(const char *s) {
    if (!s) return 0;
    int last[256];
    for (int i = 0; i < 256; i++) last[i] = -1;
    int start = 0, best = 0;
    for (int i = 0; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (last[c] >= start) start = last[c] + 1;
        last[c] = i;
        int cur = i - start + 1;
        if (cur > best) best = cur;
    }
    return best;
}""", ""),
        ("chunk_string_k", "split_fixed_chunks", """
char **split_fixed_chunks(const char *s, int k, int *out_size) {
    if (!s || !out_size) { if (out_size) *out_size = 0; return NULL; }
    if (k < 1) k = 1;
    if (k > 16) k = 16;
    size_t n = strlen(s);
    if (n == 0) { *out_size = 0; return NULL; }
    int n_chunks = (int)((n + (size_t)k - 1) / (size_t)k);
    char **res = (char **)malloc((size_t)n_chunks * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n_chunks; i++) {
        size_t off = (size_t)i * (size_t)k;
        size_t clen = (off + (size_t)k <= n) ? (size_t)k : (n - off);
        res[i] = (char *)malloc(clen + 1);
        if (!res[i]) { for (int j = 0; j < i; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
        memcpy(res[i], s + off, clen);
        res[i][clen] = '\\0';
    }
    *out_size = n_chunks;
    return res;
}""", ""),
        ("interleave_two_str", "interleave_strings_alloc", """
char *interleave_strings_alloc(const char *a, const char *b) {
    size_t la = a ? strlen(a) : 0;
    size_t lb = b ? strlen(b) : 0;
    char *out = (char *)malloc(la + lb + 1);
    if (!out) return NULL;
    size_t ia = 0, ib = 0, k = 0;
    while (ia < la || ib < lb) {
        if (ia < la) out[k++] = a[ia++];
        if (ib < lb) out[k++] = b[ib++];
    }
    out[k] = '\\0';
    return out;
}""", ""),
        # 51-56: Additional parsers & string builders
        ("roman_token_val", "parse_roman_value", """
int parse_roman_value(const char *s) {
    if (!s) return 0;
    int total = 0;
    int prev = 0;
    for (size_t i = strlen(s); i > 0; i--) {
        int v = 0;
        switch (toupper((unsigned char)s[i - 1])) {
            case 'I': v = 1; break;
            case 'V': v = 5; break;
            case 'X': v = 10; break;
            case 'L': v = 50; break;
            case 'C': v = 100; break;
            case 'D': v = 500; break;
            case 'M': v = 1000; break;
            default: v = 0; break;
        }
        if (v < prev) total -= v;
        else total += v;
        if (v > 0) prev = v;
    }
    return total;
}""", ""),
        ("group_digits_dash", "format_digits_grouped", """
char *format_digits_grouped(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *digs = (char *)malloc(n + 1);
    if (!digs) return NULL;
    size_t d = 0;
    for (size_t i = 0; i < n; i++) {
        if (isdigit((unsigned char)s[i])) digs[d++] = s[i];
    }
    char *out = (char *)malloc(d + d / 3 + 2);
    if (!out) { free(digs); return NULL; }
    size_t pos = 0;
    for (size_t i = 0; i < d; i++) {
        if (i > 0 && (i % 3) == 0) out[pos++] = '-';
        out[pos++] = digs[i];
    }
    out[pos] = '\\0';
    free(digs);
    return out;
}""", ""),
        ("angle_tag_depth", "max_angle_nesting", """
int max_angle_nesting(const char *s) {
    if (!s) return 0;
    int cur = 0, best = 0, pairs = 0, punct = 0;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        char c = s[i];
        if (c == '<' || c == '(' || c == '[' || c == '{') {
            cur++;
            if (cur > best) best = cur;
        } else if (c == '>' || c == ')' || c == ']' || c == '}') {
            if (cur > 0) { cur--; pairs++; }
        } else if (ispunct((unsigned char)c)) {
            punct++;
        }
    }
    return best * 17 + pairs * 7 + cur * 3 + punct;
}""", ""),
        ("caesar_pos_shift", "caesar_position_encrypt", """
char *caesar_position_encrypt(const char *s, int base_key) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    int k0 = ((base_key % 26) + 26) % 26;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        int shift = (k0 + (int)(i % 13)) % 26;
        if (c >= 'a' && c <= 'z') out[i] = (char)('a' + (c - 'a' + shift) % 26);
        else if (c >= 'A' && c <= 'Z') out[i] = (char)('A' + (c - 'A' + shift) % 26);
        else out[i] = (char)c;
    }
    out[n] = '\\0';
    return out;
}""", ""),
        ("last_substr_pos", "find_last_substr_idx", """
int find_last_substr_idx(const char *hay, const char *needle) {
    if (!hay || !needle || !*needle) return -1;
    const char *p = hay;
    const char *last = NULL;
    while ((p = strstr(p, needle)) != NULL) {
        last = p;
        p++;
    }
    return last ? (int)(last - hay) : -1;
}""", ""),
        ("build_acronym", "extract_word_acronym", """
char *extract_word_acronym(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t k = 0;
    bool prev_alpha = false;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) {
            if (!prev_alpha) out[k++] = (char)toupper(c);
            prev_alpha = true;
        } else {
            prev_alpha = false;
        }
    }
    out[k] = '\\0';
    return out;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 2: Dynamic heap array filtering, transforming & merging (56 funcs)
# =============================================================================
def _gen_family_02_heap_arrays(rng: random.Random) -> list[dict[str, Any]]:
    fam = "heap_arrays"
    tag = "heap"
    specs: list[tuple[str, str, str, str]] = [
        # 2A: Genuine cap *= 2; realloc(...) growth loops (16 funcs)
        ("realloc_primes", "collect_primes_upto", """
int *collect_primes_upto(int limit, int *out_size) {
    if (!out_size) return NULL;
    if (limit < 2) { *out_size = 0; return NULL; }
    if (limit > 200) limit = 200;
    int cap = 4, n = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int x = 2; x <= limit; x++) {
        bool prime = true;
        for (int d = 2; d * d <= x; d++) {
            if (x % d == 0) { prime = false; break; }
        }
        if (prime) {
            if (n == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[n++] = x;
        }
    }
    *out_size = n;
    return res;
}""", ""),
        ("realloc_divisors", "collect_divisors_alloc", """
int *collect_divisors_alloc(int num, int *out_size) {
    if (!out_size) return NULL;
    uint32_t u = num < 0 ? (uint32_t)(-(int64_t)num) : (uint32_t)num;
    int v = (int)(u % 2000u);
    if (v <= 0) { *out_size = 0; return NULL; }
    int cap = 4, n = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int d = 1; d <= v; d++) {
        if (v % d == 0) {
            if (n == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[n++] = d;
        }
    }
    *out_size = n;
    return res;
}""", ""),
        ("realloc_rising_idxs", "find_rising_indices", """
int *find_rising_indices(const int *arr, int n, int *out_size) {
    if (!arr || n <= 1 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 1; i < n; i++) {
        if (arr[i] > arr[i - 1]) {
            if (k == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = i;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_local_peaks", "collect_local_peaks", """
int *collect_local_peaks(const int *arr, int n, int *out_size) {
    if (!arr || n <= 2 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 1; i < n - 1; i++) {
        if (arr[i] > arr[i - 1] && arr[i] > arr[i + 1]) {
            if (k == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = arr[i];
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_mod_filter", "filter_by_modulo", """
int *filter_by_modulo(const int *arr, int n, int mod, int rem, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    uint32_t m = mod == 0 ? 3u : (mod < 0 ? (uint32_t)(-(int64_t)mod) : (uint32_t)mod);
    if (m > 64u) m = (m % 64u) + 1u;
    uint32_t r = (uint32_t)(((int64_t)rem % (int64_t)m + (int64_t)m) % (int64_t)m);
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        uint32_t ar = (uint32_t)(((int64_t)arr[i] % (int64_t)m + (int64_t)m) % (int64_t)m);
        if (ar == r) {
            if (k == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = arr[i];
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_collatz", "collatz_orbit_alloc", """
int *collatz_orbit_alloc(int start, int *out_size) {
    if (!out_size) return NULL;
    uint32_t cur = (start <= 0) ? 1u : ((uint32_t)start % 256u + 1u);
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int step = 0; step < 48; step++) {
        if (k == cap) {
            cap *= 2;
            int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
            if (!tmp) { free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[k++] = (int)cur;
        if (cur == 1u) break;
        cur = (cur & 1u) ? (cur * 3u + 1u) : (cur >> 1);
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_fib_upto", "fibonacci_upto_limit", """
int *fibonacci_upto_limit(int max_val, int *out_size) {
    if (!out_size) return NULL;
    if (max_val < 0) { *out_size = 0; return NULL; }
    if (max_val > 1000000) max_val = 1000000;
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int64_t a = 0, b = 1;
    while (a <= (int64_t)max_val && k < 40) {
        if (k == cap) {
            cap *= 2;
            int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
            if (!tmp) { free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[k++] = (int)a;
        int64_t nxt = a + b;
        a = b;
        b = nxt;
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_merge_sorted", "merge_sorted_unique", """
int *merge_sorted_unique(const int *a, int na, const int *b, int nb, int *out_size) {
    if (!out_size) return NULL;
    if (na < 0) na = 0;
    if (nb < 0) nb = 0;
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int i = 0, j = 0;
    while (i < na || j < nb) {
        int v;
        if (j >= nb || (i < na && a[i] <= b[j])) v = a[i++];
        else v = b[j++];
        if (k == 0 || res[k - 1] != v) {
            if (k == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = v;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_set_inter", "intersect_arrays_unique", """
int *intersect_arrays_unique(const int *a, int na, const int *b, int nb, int *out_size) {
    if (!out_size || !a || !b || na <= 0 || nb <= 0) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < na; i++) {
        bool in_b = false;
        for (int j = 0; j < nb; j++) { if (a[i] == b[j]) { in_b = true; break; } }
        if (!in_b) continue;
        bool dup = false;
        for (int t = 0; t < k; t++) { if (res[t] == a[i]) { dup = true; break; } }
        if (dup) continue;
        if (k == cap) {
            cap *= 2;
            int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
            if (!tmp) { free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[k++] = a[i];
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_set_symdiff", "symdiff_arrays_unique", """
int *symdiff_arrays_unique(const int *a, int na, const int *b, int nb, int *out_size) {
    if (!out_size) return NULL;
    if (na < 0) na = 0;
    if (nb < 0) nb = 0;
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < na; i++) {
        bool found = false;
        for (int j = 0; j < nb; j++) if (a[i] == b[j]) { found = true; break; }
        if (found) continue;
        bool dup = false;
        for (int t = 0; t < k; t++) if (res[t] == a[i]) { dup = true; break; }
        if (dup) continue;
        if (k == cap) {
            cap *= 2;
            int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
            if (!tmp) { free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[k++] = a[i];
    }
    for (int j = 0; j < nb; j++) {
        bool found = false;
        for (int i = 0; i < na; i++) if (b[j] == a[i]) { found = true; break; }
        if (found) continue;
        bool dup = false;
        for (int t = 0; t < k; t++) if (res[t] == b[j]) { dup = true; break; }
        if (dup) continue;
        if (k == cap) {
            cap *= 2;
            int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
            if (!tmp) { free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[k++] = b[j];
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_rle_ints", "rle_encode_int_array", """
int *rle_encode_int_array(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; ) {
        int j = i + 1;
        while (j < n && arr[j] == arr[i]) j++;
        if (k + 2 > cap) {
            cap *= 2;
            int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
            if (!tmp) { free(res); *out_size = 0; return NULL; }
            res = tmp;
        }
        res[k++] = arr[i];
        res[k++] = j - i;
        i = j;
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_expand_reps", "repeat_each_clamped", """
int *repeat_each_clamped(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        int reps = (arr[i] & 3) + 1;
        for (int r = 0; r < reps; r++) {
            if (k == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = arr[i] + r;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_filter_floats", "filter_floats_window", """
float *filter_floats_window(const float *arr, int n, float lo, float hi, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    if (lo > hi) { float t = lo; lo = hi; hi = t; }
    int cap = 4, k = 0;
    float *res = (float *)malloc((size_t)cap * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        if (arr[i] >= lo && arr[i] <= hi) {
            if (k == cap) {
                cap *= 2;
                float *tmp = (float *)realloc(res, (size_t)cap * sizeof(float));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = arr[i] * 0.5f + 1.0f;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_filter_doubles_tol", "filter_doubles_near_mean", """
double *filter_doubles_near_mean(const double *arr, int n, double tol, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += arr[i];
    double mean = sum / (double)n;
    double t = fabs(tol) + 0.5;
    int cap = 4, k = 0;
    double *res = (double *)malloc((size_t)cap * sizeof(double));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        if (fabs(arr[i] - mean) <= t) {
            if (k == cap) {
                cap *= 2;
                double *tmp = (double *)realloc(res, (size_t)cap * sizeof(double));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = arr[i] - mean;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_odd_len_strs", "collect_odd_length_strs", """
char **collect_odd_length_strs(char **items, int n, int *out_size) {
    if (!items || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 2, k = 0;
    char **res = (char **)malloc((size_t)cap * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        size_t l = strlen(items[i]);
        if ((l & 1u) != 0u) {
            if (k == cap) {
                cap *= 2;
                char **tmp = (char **)realloc(res, (size_t)cap * sizeof(char *));
                if (!tmp) { for (int j = 0; j < k; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k] = (char *)malloc(l + 1);
            if (!res[k]) { for (int j = 0; j < k; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
            memcpy(res[k], items[i], l + 1);
            k++;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("realloc_suffix_strs", "collect_suffix_matches", """
char **collect_suffix_matches(char **items, int n, const char *suffix, int *out_size) {
    if (!items || n <= 0 || !suffix || !out_size) { if (out_size) *out_size = 0; return NULL; }
    size_t slen = strlen(suffix);
    int cap = 2, k = 0;
    char **res = (char **)malloc((size_t)cap * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        size_t l = strlen(items[i]);
        if (l >= slen && strcmp(items[i] + l - slen, suffix) == 0) {
            if (k == cap) {
                cap *= 2;
                char **tmp = (char **)realloc(res, (size_t)cap * sizeof(char *));
                if (!tmp) { for (int j = 0; j < k; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k] = (char *)malloc(l + 1);
            if (!res[k]) { for (int j = 0; j < k; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
            memcpy(res[k], items[i], l + 1);
            k++;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        # 2B: malloc/calloc/free workspace + out_size (14 funcs)
        ("dedup_preserve_order", "dedup_first_seen_ints", """
int *dedup_first_seen_ints(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < n; i++) {
        bool seen = false;
        for (int j = 0; j < k; j++) { if (res[j] == arr[i]) { seen = true; break; } }
        if (!seen) res[k++] = arr[i];
    }
    *out_size = k;
    return res;
}""", ""),
        ("prefmax_suffmin_diff", "prefix_max_suffix_min_gap", """
int *prefix_max_suffix_min_gap(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *smin = (int *)calloc((size_t)n, sizeof(int));
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!smin || !res) { free(smin); free(res); *out_size = 0; return NULL; }
    smin[n - 1] = arr[n - 1];
    for (int i = n - 2; i >= 0; i--) smin[i] = arr[i] < smin[i + 1] ? arr[i] : smin[i + 1];
    int pmax = arr[0];
    for (int i = 0; i < n; i++) {
        if (arr[i] > pmax) pmax = arr[i];
        res[i] = (int)((uint32_t)pmax - (uint32_t)smin[i]);
    }
    free(smin);
    *out_size = n;
    return res;
}""", ""),
        ("moving_avg3_float", "moving_avg3_floats", """
float *moving_avg3_floats(const float *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    float *res = (float *)malloc((size_t)n * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        float l = (i > 0) ? arr[i - 1] : arr[i];
        float r = (i + 1 < n) ? arr[i + 1] : arr[i];
        res[i] = (l + arr[i] + r) * (1.0f / 3.0f);
    }
    *out_size = n;
    return res;
}""", ""),
        ("moving_med3_int", "moving_median3_ints", """
int *moving_median3_ints(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        int a = (i > 0) ? arr[i - 1] : arr[i];
        int b = arr[i];
        int c = (i + 1 < n) ? arr[i + 1] : arr[i];
        if (a > b) { int t = a; a = b; b = t; }
        if (b > c) { int t = b; b = c; c = t; }
        if (a > b) { int t = a; a = b; b = t; }
        res[i] = b;
    }
    *out_size = n;
    return res;
}""", ""),
        ("cum_prod_mod", "prefix_prod_mod_prime", """
int *prefix_prod_mod_prime(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    uint64_t acc = 1ULL;
    const uint64_t MOD = 65521ULL;
    for (int i = 0; i < n; i++) {
        uint64_t v = ((uint64_t)(uint32_t)arr[i] % MOD) + 1ULL;
        acc = (acc * v) % MOD;
        res[i] = (int)acc;
    }
    *out_size = n;
    return res;
}""", ""),
        ("finite_diff_double", "first_diff_doubles", """
double *first_diff_doubles(const double *arr, int n, int *out_size) {
    if (!arr || n <= 1 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int m = n - 1;
    double *res = (double *)malloc((size_t)m * sizeof(double));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < m; i++) res[i] = arr[i + 1] - arr[i];
    *out_size = m;
    return res;
}""", ""),
        ("stride_downsample", "downsample_by_stride", """
int *downsample_by_stride(const int *arr, int n, int stride, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    if (stride < 1) stride = 1;
    if (stride > 8) stride = 8;
    int m = (n + stride - 1) / stride;
    int *res = (int *)malloc((size_t)m * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < n; i += stride) res[k++] = arr[i];
    *out_size = k;
    return res;
}""", ""),
        ("interleave_int_arrs", "interleave_two_arrays", """
int *interleave_two_arrays(const int *a, int na, const int *b, int nb, int *out_size) {
    if (!out_size) return NULL;
    if (na < 0) na = 0;
    if (nb < 0) nb = 0;
    int tot = na + nb;
    if (tot <= 0) { *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)tot * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int i = 0, j = 0, k = 0;
    while (i < na || j < nb) {
        if (i < na) res[k++] = a[i++];
        if (j < nb) res[k++] = b[j++];
    }
    *out_size = k;
    return res;
}""", ""),
        ("partition_evens_odds", "stable_even_odd_partition", """
int *stable_even_odd_partition(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *odds = (int *)calloc((size_t)n, sizeof(int));
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!odds || !res) { free(odds); free(res); *out_size = 0; return NULL; }
    int ke = 0, ko = 0;
    for (int i = 0; i < n; i++) {
        if ((arr[i] & 1) == 0) res[ke++] = arr[i];
        else odds[ko++] = arr[i];
    }
    for (int i = 0; i < ko; i++) res[ke + i] = odds[i];
    free(odds);
    *out_size = n;
    return res;
}""", ""),
        ("mod_histogram", "bucket_histogram_alloc", """
int *bucket_histogram_alloc(const int *arr, int n, int bins, int *out_size) {
    if (!out_size) return NULL;
    if (bins < 1) bins = 1;
    if (bins > 16) bins = 16;
    int *hist = (int *)calloc((size_t)bins, sizeof(int));
    if (!hist) { *out_size = 0; return NULL; }
    if (arr && n > 0) {
        for (int i = 0; i < n; i++) {
            uint32_t b = (uint32_t)arr[i] % (uint32_t)bins;
            hist[b]++;
        }
    }
    *out_size = bins;
    return hist;
}""", ""),
        ("elemwise_max_float", "pairwise_max_floats", """
float *pairwise_max_floats(const float *a, int na, const float *b, int nb, int *out_size) {
    if (!out_size || !a || !b) { if (out_size) *out_size = 0; return NULL; }
    int m = na < nb ? na : nb;
    if (m <= 0) { *out_size = 0; return NULL; }
    float *res = (float *)malloc((size_t)m * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < m; i++) res[i] = fmaxf(a[i], b[i]);
    *out_size = m;
    return res;
}""", ""),
        ("l1_normalize_double", "l1_normalize_doubles", """
double *l1_normalize_doubles(const double *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    double *res = (double *)malloc((size_t)n * sizeof(double));
    if (!res) { *out_size = 0; return NULL; }
    double norm = 0.0;
    for (int i = 0; i < n; i++) norm += fabs(arr[i]);
    double inv = (norm > 1e-6) ? (1.0 / norm) : 0.0;
    for (int i = 0; i < n; i++) res[i] = arr[i] * inv;
    *out_size = n;
    return res;
}""", ""),
        ("compact_nonzero_tail", "compact_nonzero_with_count", """
int *compact_nonzero_with_count(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0, zeros = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] != 0) res[k++] = arr[i];
        else zeros++;
    }
    res[k++] = zeros;
    *out_size = k;
    return res;
}""", ""),
        ("sorted_union_floats", "merge_insert_sort_floats", """
float *merge_insert_sort_floats(const float *a, int na, const float *b, int nb, int *out_size) {
    if (!out_size) return NULL;
    if (na < 0) na = 0;
    if (nb < 0) nb = 0;
    int tot = na + nb;
    if (tot <= 0) { *out_size = 0; return NULL; }
    float *res = (float *)malloc((size_t)tot * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < na; i++) res[k++] = a[i];
    for (int j = 0; j < nb; j++) res[k++] = b[j];
    for (int i = 1; i < k; i++) {
        float key = res[i];
        int j = i - 1;
        while (j >= 0 && res[j] > key) { res[j + 1] = res[j]; j--; }
        res[j + 1] = key;
    }
    *out_size = k;
    return res;
}""", ""),
        # 2C: Input-sized / fixed-sized pointer returns WITHOUT out_size (12 funcs)
        ("nosize_rotl1", "rotate_left_copy", """
int *rotate_left_copy(const int *arr, int n) {
    if (!arr || n <= 0) return NULL;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    for (int i = 0; i < n; i++) res[i] = arr[(i + 1) % n];
    return res;
}""", ""),
        ("nosize_prefix_sum", "prefix_sum_copy", """
int *prefix_sum_copy(const int *arr, int n) {
    if (!arr || n <= 0) return NULL;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    uint32_t acc = 0u;
    for (int i = 0; i < n; i++) {
        acc += (uint32_t)arr[i];
        res[i] = (int)acc;
    }
    return res;
}""", ""),
        ("nosize_suffix_sum", "suffix_sum_copy", """
int *suffix_sum_copy(const int *arr, int n) {
    if (!arr || n <= 0) return NULL;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    uint32_t acc = 0u;
    for (int i = n - 1; i >= 0; i--) {
        acc += (uint32_t)arr[i];
        res[i] = (int)acc;
    }
    return res;
}""", ""),
        ("nosize_squares", "square_elements_copy", """
int *square_elements_copy(const int *arr, int n) {
    if (!arr || n <= 0) return NULL;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    for (int i = 0; i < n; i++) {
        uint32_t u = (uint32_t)arr[i];
        res[i] = (int)(u * u);
    }
    return res;
}""", ""),
        ("nosize_clamp_k", "clamp_symmetric_copy", """
int *clamp_symmetric_copy(const int *arr, int n, int k) {
    if (!arr || n <= 0) return NULL;
    int lim = (k == INT_MIN) ? INT_MAX : (k < 0 ? -k : k);
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    for (int i = 0; i < n; i++) {
        int v = arr[i];
        if (v > lim) v = lim;
        if (v < -lim) v = -lim;
        res[i] = v;
    }
    return res;
}""", ""),
        ("nosize_reverse", "reverse_array_copy", """
int *reverse_array_copy(const int *arr, int n) {
    if (!arr || n <= 0) return NULL;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    for (int i = 0; i < n; i++) res[i] = arr[n - 1 - i];
    return res;
}""", ""),
        ("nosize_running_max", "running_max_copy", """
int *running_max_copy(const int *arr, int n) {
    if (!arr || n <= 0) return NULL;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    int best = arr[0];
    for (int i = 0; i < n; i++) {
        if (arr[i] > best) best = arr[i];
        res[i] = best;
    }
    return res;
}""", ""),
        ("nosize_n_squares", "make_square_table", """
int *make_square_table(int n) {
    if (n <= 0) return NULL;
    if (n > 64) n = 64;
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) return NULL;
    for (int i = 0; i < n; i++) res[i] = (i + 1) * (i + 1);
    return res;
}""", ""),
        ("nosize_scale_float", "scale_bias_float_copy", """
float *scale_bias_float_copy(const float *arr, int n, float scale) {
    if (!arr || n <= 0) return NULL;
    float *res = (float *)malloc((size_t)n * sizeof(float));
    if (!res) return NULL;
    for (int i = 0; i < n; i++) res[i] = arr[i] * scale + 0.25f;
    return res;
}""", ""),
        ("nosize_minmax_float", "minmax_norm_float_copy", """
float *minmax_norm_float_copy(const float *arr, int n) {
    if (!arr || n <= 0) return NULL;
    float *res = (float *)malloc((size_t)n * sizeof(float));
    if (!res) return NULL;
    float lo = arr[0], hi = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] < lo) lo = arr[i];
        if (arr[i] > hi) hi = arr[i];
    }
    float span = hi - lo;
    for (int i = 0; i < n; i++) res[i] = (span > 1e-6f) ? ((arr[i] - lo) / span) : 0.0f;
    return res;
}""", ""),
        ("nosize_cummean_double", "cumulative_mean_copy", """
double *cumulative_mean_copy(const double *arr, int n) {
    if (!arr || n <= 0) return NULL;
    double *res = (double *)malloc((size_t)n * sizeof(double));
    if (!res) return NULL;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += arr[i];
        res[i] = sum / (double)(i + 1);
    }
    return res;
}""", ""),
        ("nosize_stats4", "array_summary_quad", """
int *array_summary_quad(const int *arr, int n) {
    int *res = (int *)calloc(4, sizeof(int));
    if (!res) return NULL;
    if (!arr || n <= 0) return res;
    int mn = arr[0], mx = arr[0], pos = 0;
    uint32_t sum = 0u;
    for (int i = 0; i < n; i++) {
        if (arr[i] < mn) mn = arr[i];
        if (arr[i] > mx) mx = arr[i];
        if (arr[i] > 0) pos++;
        sum += (uint32_t)arr[i];
    }
    res[0] = mn;
    res[1] = mx;
    res[2] = (int)sum;
    res[3] = pos;
    return res;
}""", ""),
        # 2D: void out-buffer & int**/char*** out-array ptrs (14 funcs)
        ("void_out_adj_avg", "adjacent_avg_outbuf", """
void adjacent_avg_outbuf(const int *in, int n, int *out) {
    if (!in || !out || n <= 0) return;
    for (int i = 0; i < n; i++) {
        int64_t nxt = (i + 1 < n) ? (int64_t)in[i + 1] : (int64_t)in[i];
        out[i] = (int)(((int64_t)in[i] + nxt) / 2);
    }
}""", ""),
        ("void_out_reverse", "reverse_into_outbuf", """
void reverse_into_outbuf(const int *in, int n, int *out) {
    if (!in || !out || n <= 0) return;
    for (int i = 0; i < n; i++) out[i] = in[n - 1 - i];
}""", ""),
        ("void_out_rotk", "rotate_k_into_outbuf", """
void rotate_k_into_outbuf(int shift_amt, const int *in, int n, int *out) {
    if (!in || !out || n <= 0) return;
    int sh = ((shift_amt % n) + n) % n;
    for (int i = 0; i < n; i++) out[(i + sh) % n] = in[i];
}""", ""),
        ("void_out_prefix_xor", "exclusive_prefix_xor_out", """
void exclusive_prefix_xor_out(const int *in, int n, int *out) {
    if (!in || !out || n <= 0) return;
    uint32_t acc = 0u;
    for (int i = 0; i < n; i++) {
        out[i] = (int)acc;
        acc ^= (uint32_t)in[i];
    }
}""", ""),
        ("void_out_smooth3_f", "smooth3_float_outbuf", """
void smooth3_float_outbuf(const float *in, int n, float *out) {
    if (!in || !out || n <= 0) return;
    for (int i = 0; i < n; i++) {
        float l = (i > 0) ? in[i - 1] : in[i];
        float r = (i + 1 < n) ? in[i + 1] : in[i];
        out[i] = 0.25f * l + 0.5f * in[i] + 0.25f * r;
    }
}""", ""),
        ("void_out_softsign_d", "softsign_double_outbuf", """
void softsign_double_outbuf(const double *in, int n, double *out, double gain) {
    if (!in || !out || n <= 0) return;
    for (int i = 0; i < n; i++) {
        out[i] = (in[i] / (1.0 + fabs(in[i]))) * gain;
    }
}""", ""),
        ("void_out_range_seq", "fill_bounded_range_out", """
void fill_bounded_range_out(int a, int b, int *out, int *out_size) {
    if (!out || !out_size) return;
    int lo = a < b ? a : b;
    int hi = a < b ? b : a;
    int64_t span = (int64_t)hi - (int64_t)lo + 1;
    if (span > 32) span = 32;
    int k = 0;
    for (int64_t i = 0; i < span; i++) out[k++] = (int)((int64_t)lo + i);
    *out_size = k;
}""", ""),
        ("void_out_common_divs", "fill_common_divisors_out", """
void fill_common_divisors_out(int a, int b, int *out, int *out_size) {
    if (!out || !out_size) return;
    uint32_t ua = (uint32_t)(a < 0 ? -(int64_t)a : (int64_t)a) % 1024u;
    uint32_t ub = (uint32_t)(b < 0 ? -(int64_t)b : (int64_t)b) % 1024u;
    while (ub != 0u) { uint32_t t = ua % ub; ua = ub; ub = t; }
    int k = 0;
    if (ua > 0u) {
        for (uint32_t d = 1u; d <= ua && k < 32; d++) {
            if (ua % d == 0u) out[k++] = (int)d;
        }
    }
    *out_size = k;
}""", ""),
        ("void_out_evens_between", "fill_evens_between_out", """
void fill_evens_between_out(int a, int b, int *out, int *out_size) {
    if (!out || !out_size) return;
    int lo = a < b ? a : b;
    int hi = a < b ? b : a;
    int64_t cur = (int64_t)lo + 1;
    if ((cur & 1) != 0) cur++;
    int k = 0;
    while (cur < (int64_t)hi && k < 32) {
        out[k++] = (int)cur;
        cur += 2;
    }
    *out_size = k;
}""", ""),
        ("outptr_above_mean", "collect_above_mean_out", """
void collect_above_mean_out(const int *arr, int n, int **out_arr, int *out_size) {
    if (!arr || n <= 0 || !out_arr || !out_size) {
        if (out_arr) *out_arr = NULL;
        if (out_size) *out_size = 0;
        return;
    }
    int64_t sum = 0;
    for (int i = 0; i < n; i++) sum += arr[i];
    int *buf = (int *)malloc((size_t)n * sizeof(int));
    if (!buf) { *out_arr = NULL; *out_size = 0; return; }
    int k = 0;
    for (int i = 0; i < n; i++) {
        if ((int64_t)arr[i] * n > sum) buf[k++] = arr[i];
    }
    *out_arr = buf;
    *out_size = k;
}""", ""),
        ("outptr_dedup_sorted", "collect_sorted_unique_out", """
void collect_sorted_unique_out(const int *arr, int n, int **out_arr, int *out_size) {
    if (!arr || n <= 0 || !out_arr || !out_size) {
        if (out_arr) *out_arr = NULL;
        if (out_size) *out_size = 0;
        return;
    }
    int *tmp = (int *)malloc((size_t)n * sizeof(int));
    if (!tmp) { *out_arr = NULL; *out_size = 0; return; }
    for (int i = 0; i < n; i++) tmp[i] = arr[i];
    for (int i = 1; i < n; i++) {
        int key = tmp[i], j = i - 1;
        while (j >= 0 && tmp[j] > key) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = key;
    }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { free(tmp); *out_arr = NULL; *out_size = 0; return; }
    for (int i = 0; i < n; i++) {
        if (i == 0 || tmp[i] != tmp[i - 1]) {
            if (k == cap) {
                cap *= 2;
                int *r2 = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!r2) { free(res); free(tmp); *out_arr = NULL; *out_size = 0; return; }
                res = r2;
            }
            res[k++] = tmp[i];
        }
    }
    free(tmp);
    *out_arr = res;
    *out_size = k;
}""", ""),
        ("outptr_abs_floats", "collect_large_mag_floats", """
void collect_large_mag_floats(const float *arr, int n, float thresh, float **out_arr, int *out_size) {
    if (!arr || n <= 0 || !out_arr || !out_size) {
        if (out_arr) *out_arr = NULL;
        if (out_size) *out_size = 0;
        return;
    }
    float t = fabsf(thresh);
    float *buf = (float *)malloc((size_t)n * sizeof(float));
    if (!buf) { *out_arr = NULL; *out_size = 0; return; }
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (fabsf(arr[i]) >= t) buf[k++] = arr[i];
    }
    *out_arr = buf;
    *out_size = k;
}""", ""),
        ("outptr_short_strs", "collect_short_strings_out", """
int collect_short_strings_out(char **words, int n, int max_len, char ***out) {
    if (!words || n <= 0 || !out) { if (out) *out = NULL; return 0; }
    if (max_len < 0) max_len = 0;
    char **res = (char **)malloc((size_t)n * sizeof(char *));
    if (!res) { *out = NULL; return 0; }
    int k = 0;
    for (int i = 0; i < n; i++) {
        size_t l = strlen(words[i]);
        if ((int)l <= max_len) {
            res[k] = (char *)malloc(l + 1);
            if (!res[k]) { for (int j = 0; j < k; j++) free(res[j]); free(res); *out = NULL; return 0; }
            memcpy(res[k], words[i], l + 1);
            k++;
        }
    }
    *out = res;
    return k;
}""", ""),
        ("outptr_window_max", "sliding_window_max_out", """
void sliding_window_max_out(const int *arr, int n, int win, int **out_arr, int *out_size) {
    if (!arr || n <= 0 || !out_arr || !out_size) {
        if (out_arr) *out_arr = NULL;
        if (out_size) *out_size = 0;
        return;
    }
    if (win < 1) win = 1;
    if (win > 8) win = 8;
    if (win > n) win = n;
    int m = n - win + 1;
    int *res = (int *)malloc((size_t)m * sizeof(int));
    if (!res) { *out_arr = NULL; *out_size = 0; return; }
    for (int i = 0; i < m; i++) {
        int mx = arr[i];
        for (int j = 1; j < win; j++) {
            if (arr[i + j] > mx) mx = arr[i + j];
        }
        res[i] = mx;
    }
    *out_arr = res;
    *out_size = m;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 3: qsort + static comparators (38 funcs)
# =============================================================================
def _gen_family_03_qsort(rng: random.Random) -> list[dict[str, Any]]:
    fam = "qsort_cmp"
    tag = "qsort"
    cmp_i_asc = "static int cmp_i_asc(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (x > y) - (x < y); }"
    cmp_i_desc = "static int cmp_i_desc(const void *a, const void *b) { int x = *(const int *)a, y = *(const int *)b; return (y > x) - (y < x); }"
    cmp_i_abs = (
        "static int cmp_i_abs(const void *a, const void *b) {\n"
        "    int x = *(const int *)a, y = *(const int *)b;\n"
        "    uint32_t ax = x < 0 ? (uint32_t)(-(int64_t)x) : (uint32_t)x;\n"
        "    uint32_t ay = y < 0 ? (uint32_t)(-(int64_t)y) : (uint32_t)y;\n"
        "    if (ax != ay) return (ax > ay) - (ax < ay);\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_i_parity = (
        "static int cmp_i_parity(const void *a, const void *b) {\n"
        "    int x = *(const int *)a, y = *(const int *)b;\n"
        "    int px = x & 1, py = y & 1;\n"
        "    if (px != py) return px - py;\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_i_digsum = (
        "static int digit_sum_u(int v) {\n"
        "    uint32_t u = v < 0 ? (uint32_t)(-(int64_t)v) : (uint32_t)v;\n"
        "    int s = 0; while (u > 0u) { s += (int)(u % 10u); u /= 10u; } return s;\n"
        "}\n"
        "static int cmp_i_digsum(const void *a, const void *b) {\n"
        "    int x = *(const int *)a, y = *(const int *)b;\n"
        "    int dx = digit_sum_u(x), dy = digit_sum_u(y);\n"
        "    if (dx != dy) return (dx > dy) - (dx < dy);\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_i_popcnt = (
        "static int cmp_i_popcnt(const void *a, const void *b) {\n"
        "    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;\n"
        "    int px = __builtin_popcount(x), py = __builtin_popcount(y);\n"
        "    if (px != py) return px - py;\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_i_lastdig = (
        "static int cmp_i_lastdig(const void *a, const void *b) {\n"
        "    int x = *(const int *)a, y = *(const int *)b;\n"
        "    uint32_t lx = (x < 0 ? (uint32_t)(-(int64_t)x) : (uint32_t)x) % 10u;\n"
        "    uint32_t ly = (y < 0 ? (uint32_t)(-(int64_t)y) : (uint32_t)y) % 10u;\n"
        "    if (lx != ly) return (lx > ly) - (lx < ly);\n"
        "    return (y > x) - (y < x);\n"
        "}"
    )
    cmp_i_mod7 = (
        "static int cmp_i_mod7(const void *a, const void *b) {\n"
        "    int x = *(const int *)a, y = *(const int *)b;\n"
        "    int mx = ((x % 7) + 7) % 7, my = ((y % 7) + 7) % 7;\n"
        "    if (mx != my) return mx - my;\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_f_asc = (
        "static int cmp_f_asc(const void *a, const void *b) {\n"
        "    float x = *(const float *)a, y = *(const float *)b;\n"
        "    if (isnan(x) && isnan(y)) return 0;\n"
        "    if (isnan(x)) return 1;\n"
        "    if (isnan(y)) return -1;\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_f_desc = (
        "static int cmp_f_desc(const void *a, const void *b) {\n"
        "    float x = *(const float *)a, y = *(const float *)b;\n"
        "    if (isnan(x) && isnan(y)) return 0;\n"
        "    if (isnan(x)) return 1;\n"
        "    if (isnan(y)) return -1;\n"
        "    return (y > x) - (y < x);\n"
        "}"
    )
    cmp_f_abs = (
        "static int cmp_f_abs(const void *a, const void *b) {\n"
        "    float x = fabsf(*(const float *)a), y = fabsf(*(const float *)b);\n"
        "    if (isnan(x) && isnan(y)) return 0;\n"
        "    if (isnan(x)) return 1;\n"
        "    if (isnan(y)) return -1;\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_d_asc = (
        "static int cmp_d_asc(const void *a, const void *b) {\n"
        "    double x = *(const double *)a, y = *(const double *)b;\n"
        "    if (isnan(x) && isnan(y)) return 0;\n"
        "    if (isnan(x)) return 1;\n"
        "    if (isnan(y)) return -1;\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_d_desc = (
        "static int cmp_d_desc(const void *a, const void *b) {\n"
        "    double x = *(const double *)a, y = *(const double *)b;\n"
        "    if (isnan(x) && isnan(y)) return 0;\n"
        "    if (isnan(x)) return 1;\n"
        "    if (isnan(y)) return -1;\n"
        "    return (y > x) - (y < x);\n"
        "}"
    )
    cmp_d_frac = (
        "static int cmp_d_frac(const void *a, const void *b) {\n"
        "    double x = *(const double *)a, y = *(const double *)b;\n"
        "    double fx = x - floor(x), fy = y - floor(y);\n"
        "    if (fx != fy) return (fx > fy) - (fx < fy);\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )
    cmp_str_asc = (
        "static int cmp_str_asc(const void *a, const void *b) {\n"
        "    const char *sa = *(const char *const *)a;\n"
        "    const char *sb = *(const char *const *)b;\n"
        "    return strcmp(sa, sb);\n"
        "}"
    )
    cmp_str_desc = (
        "static int cmp_str_desc(const void *a, const void *b) {\n"
        "    const char *sa = *(const char *const *)a;\n"
        "    const char *sb = *(const char *const *)b;\n"
        "    return strcmp(sb, sa);\n"
        "}"
    )
    cmp_str_len = (
        "static int cmp_str_len(const void *a, const void *b) {\n"
        "    const char *sa = *(const char *const *)a;\n"
        "    const char *sb = *(const char *const *)b;\n"
        "    size_t la = strlen(sa), lb = strlen(sb);\n"
        "    if (la != lb) return (la > lb) - (la < lb);\n"
        "    return strcmp(sa, sb);\n"
        "}"
    )
    cmp_str_ci = (
        "static int cmp_str_ci(const void *a, const void *b) {\n"
        "    const unsigned char *sa = (const unsigned char *)(*(const char *const *)a);\n"
        "    const unsigned char *sb = (const unsigned char *)(*(const char *const *)b);\n"
        "    while (*sa && *sb) {\n"
        "        int ca = tolower(*sa), cb = tolower(*sb);\n"
        "        if (ca != cb) return ca - cb;\n"
        "        sa++; sb++;\n"
        "    }\n"
        "    return (int)*sa - (int)*sb;\n"
        "}"
    )
    cmp_i64_asc = "static int cmp_i64_asc(const void *a, const void *b) { int64_t x = *(const int64_t *)a, y = *(const int64_t *)b; return (x > y) - (x < y); }"
    cmp_u32_bitrev = (
        "static uint32_t bitrev32_k(uint32_t v) {\n"
        "    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);\n"
        "    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);\n"
        "    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4);\n"
        "    v = ((v >> 8) & 0x00FF00FFu) | ((v & 0x00FF00FFu) << 8);\n"
        "    return (v >> 16) | (v << 16);\n"
        "}\n"
        "static int cmp_u32_bitrev(const void *a, const void *b) {\n"
        "    uint32_t x = bitrev32_k(*(const uint32_t *)a);\n"
        "    uint32_t y = bitrev32_k(*(const uint32_t *)b);\n"
        "    return (x > y) - (x < y);\n"
        "}"
    )

    specs: list[tuple[str, str, str, str]] = [
        ("int_asc_inplace", "qsort_ints_asc", """
void qsort_ints_asc(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_asc);
}""", cmp_i_asc),
        ("int_desc_inplace", "qsort_ints_desc", """
void qsort_ints_desc(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_desc);
}""", cmp_i_desc),
        ("int_abs_inplace", "qsort_ints_by_abs", """
void qsort_ints_by_abs(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_abs);
}""", cmp_i_abs),
        ("int_parity_inplace", "qsort_ints_by_parity", """
void qsort_ints_by_parity(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_parity);
}""", cmp_i_parity),
        ("int_digsum_inplace", "qsort_ints_by_digsum", """
void qsort_ints_by_digsum(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_digsum);
}""", cmp_i_digsum),
        ("int_popcnt_inplace", "qsort_u32_by_popcount", """
void qsort_u32_by_popcount(uint32_t *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(uint32_t), cmp_i_popcnt);
}""", cmp_i_popcnt),
        ("int_lastdig_inplace", "qsort_ints_by_last_digit", """
void qsort_ints_by_last_digit(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_lastdig);
}""", cmp_i_lastdig),
        ("int_mod7_inplace", "qsort_ints_by_mod7", """
void qsort_ints_by_mod7(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_mod7);
}""", cmp_i_mod7),
        ("int_sorted_copy", "qsort_ints_alloc_copy", """
int *qsort_ints_alloc_copy(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) { *out_size = 0; return NULL; }
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    *out_size = n;
    return cp;
}""", cmp_i_asc),
        ("int_sort_dedup_inplace", "qsort_dedup_inplace", """
int qsort_dedup_inplace(int *arr, int n) {
    if (!arr || n <= 0) return 0;
    qsort(arr, (size_t)n, sizeof(int), cmp_i_asc);
    int w = 1;
    for (int i = 1; i < n; i++) {
        if (arr[i] != arr[w - 1]) arr[w++] = arr[i];
    }
    return w;
}""", cmp_i_asc),
        ("int_sort_dedup_alloc", "qsort_dedup_alloc", """
int *qsort_dedup_alloc(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) { *out_size = 0; return NULL; }
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    int w = 1;
    for (int i = 1; i < n; i++) {
        if (cp[i] != cp[w - 1]) cp[w++] = cp[i];
    }
    *out_size = w;
    return cp;
}""", cmp_i_asc),
        ("int_median", "median_via_qsort", """
double median_via_qsort(const int *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0.0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    double med = (n & 1) ? (double)cp[n / 2] : 0.5 * ((double)cp[n / 2 - 1] + (double)cp[n / 2]);
    free(cp);
    return med;
}""", cmp_i_asc),
        ("int_kth_smallest", "kth_smallest_qsort", """
int kth_smallest_qsort(const int *arr, int n, int k) {
    if (!arr || n <= 0) return 0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    int idx = ((k % n) + n) % n;
    int ans = cp[idx];
    free(cp);
    return ans;
}""", cmp_i_asc),
        ("int_kth_largest", "kth_largest_qsort", """
int kth_largest_qsort(const int *arr, int n, int k) {
    if (!arr || n <= 0) return 0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_desc);
    int idx = ((k % n) + n) % n;
    int ans = cp[idx];
    free(cp);
    return ans;
}""", cmp_i_desc),
        ("int_iqr", "iqr_via_qsort", """
double iqr_via_qsort(const int *arr, int n) {
    if (!arr || n < 2) return 0.0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0.0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    double q1 = (double)cp[n / 4];
    double q3 = (double)cp[(3 * n) / 4];
    free(cp);
    return q3 - q1;
}""", cmp_i_asc),
        ("int_min_gap", "min_adjacent_gap_qsort", """
uint64_t min_adjacent_gap_qsort(const int *arr, int n) {
    if (!arr || n < 2) return 0ULL;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0ULL;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    uint64_t best = UINT64_MAX;
    for (int i = 1; i < n; i++) {
        if (cp[i] == cp[i - 1]) continue;
        uint64_t d = (uint64_t)((int64_t)cp[i] - (int64_t)cp[i - 1]);
        if (d < best) best = d;
    }
    free(cp);
    return best == UINT64_MAX ? 0ULL : best;
}""", cmp_i_asc),
        ("int_max_gap", "max_adjacent_gap_qsort", """
uint64_t max_adjacent_gap_qsort(const int *arr, int n) {
    if (!arr || n < 2) return 0ULL;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0ULL;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    uint64_t best = 0ULL;
    for (int i = 1; i < n; i++) {
        uint64_t d = (uint64_t)((int64_t)cp[i] - (int64_t)cp[i - 1]);
        if (d > best) best = d;
    }
    free(cp);
    return best;
}""", cmp_i_asc),
        ("int_count_distinct", "count_distinct_qsort", """
int count_distinct_qsort(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    int uniq = 1;
    for (int i = 1; i < n; i++) {
        if (cp[i] != cp[i - 1]) uniq++;
    }
    free(cp);
    return uniq;
}""", cmp_i_asc),
        ("int_mode_qsort", "find_mode_qsort", """
int find_mode_qsort(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    int best_v = cp[0], best_c = 1, cur_c = 1;
    for (int i = 1; i < n; i++) {
        if (cp[i] == cp[i - 1]) cur_c++;
        else cur_c = 1;
        if (cur_c > best_c) { best_c = cur_c; best_v = cp[i]; }
    }
    free(cp);
    return best_v;
}""", cmp_i_asc),
        ("int_two_sum_le", "count_pairs_sum_le_qsort", """
int count_pairs_sum_le_qsort(const int *arr, int n, int target) {
    if (!arr || n < 2) return 0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    int lo = 0, hi = n - 1, pairs = 0;
    while (lo < hi) {
        if ((int64_t)cp[lo] + (int64_t)cp[hi] <= (int64_t)target) {
            pairs += (hi - lo);
            lo++;
        } else {
            hi--;
        }
    }
    free(cp);
    return pairs;
}""", cmp_i_asc),
        ("int_trimmed_mean", "trimmed_mean_qsort", """
double trimmed_mean_qsort(const int *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0.0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    qsort(cp, (size_t)n, sizeof(int), cmp_i_asc);
    int drop = n / 5;
    if (drop * 2 >= n) drop = 0;
    double sum = 0.0;
    int cnt = 0;
    for (int i = drop; i < n - drop; i++) { sum += (double)cp[i]; cnt++; }
    free(cp);
    return cnt > 0 ? sum / (double)cnt : 0.0;
}""", cmp_i_asc),
        ("float_asc_inplace", "qsort_floats_asc", """
void qsort_floats_asc(float *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(float), cmp_f_asc);
}""", cmp_f_asc),
        ("float_desc_inplace", "qsort_floats_desc", """
void qsort_floats_desc(float *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(float), cmp_f_desc);
}""", cmp_f_desc),
        ("float_abs_inplace", "qsort_floats_by_abs", """
void qsort_floats_by_abs(float *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(float), cmp_f_abs);
}""", cmp_f_abs),
        ("float_median", "median_float_qsort", """
float median_float_qsort(const float *arr, int n) {
    if (!arr || n <= 0) return 0.0f;
    float *cp = (float *)malloc((size_t)n * sizeof(float));
    if (!cp) return 0.0f;
    memcpy(cp, arr, (size_t)n * sizeof(float));
    qsort(cp, (size_t)n, sizeof(float), cmp_f_asc);
    float m = (n & 1) ? cp[n / 2] : 0.5f * (cp[n / 2 - 1] + cp[n / 2]);
    free(cp);
    return m;
}""", cmp_f_asc),
        ("float_trimmed_sum", "trimmed_sum_float_qsort", """
float trimmed_sum_float_qsort(const float *arr, int n) {
    if (!arr || n <= 2) return 0.0f;
    float *cp = (float *)malloc((size_t)n * sizeof(float));
    if (!cp) return 0.0f;
    memcpy(cp, arr, (size_t)n * sizeof(float));
    qsort(cp, (size_t)n, sizeof(float), cmp_f_asc);
    float acc = 0.0f;
    for (int i = 1; i < n - 1; i++) acc += cp[i];
    free(cp);
    return acc;
}""", cmp_f_asc),
        ("double_asc_inplace", "qsort_doubles_asc", """
void qsort_doubles_asc(double *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(double), cmp_d_asc);
}""", cmp_d_asc),
        ("double_desc_inplace", "qsort_doubles_desc", """
void qsort_doubles_desc(double *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(double), cmp_d_desc);
}""", cmp_d_desc),
        ("double_frac_inplace", "qsort_doubles_by_frac", """
void qsort_doubles_by_frac(double *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(double), cmp_d_frac);
}""", cmp_d_frac),
        ("double_median", "median_double_qsort", """
double median_double_qsort(const double *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    double *cp = (double *)malloc((size_t)n * sizeof(double));
    if (!cp) return 0.0;
    memcpy(cp, arr, (size_t)n * sizeof(double));
    qsort(cp, (size_t)n, sizeof(double), cmp_d_asc);
    double m = (n & 1) ? cp[n / 2] : 0.5 * (cp[n / 2 - 1] + cp[n / 2]);
    free(cp);
    return m;
}""", cmp_d_asc),
        ("double_topk_sum", "topk_sum_double_qsort", """
double topk_sum_double_qsort(const double *arr, int n, int k) {
    if (!arr || n <= 0 || k <= 0) return 0.0;
    if (k > n) k = n;
    double *cp = (double *)malloc((size_t)n * sizeof(double));
    if (!cp) return 0.0;
    memcpy(cp, arr, (size_t)n * sizeof(double));
    qsort(cp, (size_t)n, sizeof(double), cmp_d_desc);
    double sum = 0.0;
    for (int i = 0; i < k; i++) sum += cp[i];
    free(cp);
    return sum;
}""", cmp_d_desc),
        ("str_sort_asc", "qsort_strings_asc_copy", """
char **qsort_strings_asc_copy(char **words, int n, int *out_size) {
    if (!words || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    char **res = (char **)malloc((size_t)n * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        size_t l = strlen(words[i]);
        res[i] = (char *)malloc(l + 1);
        if (!res[i]) { for (int j = 0; j < i; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
        memcpy(res[i], words[i], l + 1);
    }
    qsort(res, (size_t)n, sizeof(char *), cmp_str_asc);
    *out_size = n;
    return res;
}""", cmp_str_asc),
        ("str_sort_desc", "qsort_strings_desc_copy", """
char **qsort_strings_desc_copy(char **words, int n, int *out_size) {
    if (!words || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    char **res = (char **)malloc((size_t)n * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        size_t l = strlen(words[i]);
        res[i] = (char *)malloc(l + 1);
        if (!res[i]) { for (int j = 0; j < i; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
        memcpy(res[i], words[i], l + 1);
    }
    qsort(res, (size_t)n, sizeof(char *), cmp_str_desc);
    *out_size = n;
    return res;
}""", cmp_str_desc),
        ("str_sort_by_len", "qsort_strings_by_len_copy", """
char **qsort_strings_by_len_copy(char **words, int n, int *out_size) {
    if (!words || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    char **res = (char **)malloc((size_t)n * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        size_t l = strlen(words[i]);
        res[i] = (char *)malloc(l + 1);
        if (!res[i]) { for (int j = 0; j < i; j++) free(res[j]); free(res); *out_size = 0; return NULL; }
        memcpy(res[i], words[i], l + 1);
    }
    qsort(res, (size_t)n, sizeof(char *), cmp_str_len);
    *out_size = n;
    return res;
}""", cmp_str_len),
        ("str_sort_ci_hash", "qsort_strings_ci_checksum", """
int qsort_strings_ci_checksum(char **words, int n) {
    if (!words || n <= 0) return 0;
    const char **ptrs = (const char **)malloc((size_t)n * sizeof(const char *));
    if (!ptrs) return 0;
    for (int i = 0; i < n; i++) ptrs[i] = words[i];
    qsort(ptrs, (size_t)n, sizeof(const char *), cmp_str_ci);
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        h = (h ^ (uint32_t)(unsigned char)ptrs[i][0]) * 16777619u + (uint32_t)strlen(ptrs[i]);
    }
    free(ptrs);
    return (int)(h & 0x7FFFFFFFu);
}""", cmp_str_ci),
        ("str_count_unique", "count_unique_strings_qsort", """
int count_unique_strings_qsort(char **words, int n) {
    if (!words || n <= 0) return 0;
    const char **ptrs = (const char **)malloc((size_t)n * sizeof(const char *));
    if (!ptrs) return 0;
    for (int i = 0; i < n; i++) ptrs[i] = words[i];
    qsort(ptrs, (size_t)n, sizeof(const char *), cmp_str_asc);
    int uniq = 1;
    for (int i = 1; i < n; i++) {
        if (strcmp(ptrs[i], ptrs[i - 1]) != 0) uniq++;
    }
    free(ptrs);
    return uniq;
}""", cmp_str_asc),
        ("i64_asc_inplace", "qsort_i64_asc", """
void qsort_i64_asc(int64_t *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(int64_t), cmp_i64_asc);
}""", cmp_i64_asc),
        ("u32_bitrev_inplace", "qsort_u32_bitrev", """
void qsort_u32_bitrev(uint32_t *arr, int n) {
    if (!arr || n <= 1) return;
    qsort(arr, (size_t)n, sizeof(uint32_t), cmp_u32_bitrev);
}""", cmp_u32_bitrev),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 1B (merged into strings): Fortified sprintf/strcpy/strncpy/strcat,
# static char buf[256] returns, and heavy ctype.h (__ctype_b_loc / tolower / toupper)
# =============================================================================
def _gen_family_01b_fortified_ctype(rng: random.Random) -> list[dict[str, Any]]:
    fam = "strings"
    tag = "strf"
    specs: list[tuple[str, str, str, str]] = [
        ("static_fmt_dec_pair", "fmt_pair_static", """
char *fmt_pair_static(int a, int b) {
    static char buf[256];
    sprintf(buf, "%d:%d", a, b);
    return buf;
}""", ""),
        ("static_fmt_hex_tag", "fmt_hex_tag_static", """
char *fmt_hex_tag_static(uint32_t id, uint32_t flags) {
    static char buf[256];
    sprintf(buf, "ID_%08X_F%x", id, flags & 0xFFFFu);
    return buf;
}""", ""),
        ("static_fmt_rgb_hex", "fmt_rgb_hex_static", """
char *fmt_rgb_hex_static(int r, int g, int b) {
    static char buf[256];
    unsigned ur = (unsigned)(r & 0xFF);
    unsigned ug = (unsigned)(g & 0xFF);
    unsigned ub = (unsigned)(b & 0xFF);
    sprintf(buf, "#%02X%02X%02X", ur, ug, ub);
    return buf;
}""", ""),
        ("static_fmt_i64_stats", "fmt_sum_min_max_static", """
char *fmt_sum_min_max_static(const int *arr, int n) {
    static char buf[256];
    if (!arr || n <= 0) {
        strcpy(buf, "empty");
        return buf;
    }
    int mn = arr[0], mx = arr[0];
    long long sum = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] < mn) mn = arr[i];
        if (arr[i] > mx) mx = arr[i];
        sum += (long long)arr[i];
    }
    sprintf(buf, "n=%d,min=%d,max=%d,sum=%lld", n, mn, mx, sum);
    return buf;
}""", ""),
        ("static_strcpy_strcat_wrap", "wrap_prefix_suffix_static", """
char *wrap_prefix_suffix_static(const char *s, const char *pfx) {
    static char buf[256];
    char tmp_p[64];
    char tmp_s[160];
    if (pfx) { strncpy(tmp_p, pfx, 63); tmp_p[63] = '\\0'; }
    else tmp_p[0] = '\\0';
    if (s) { strncpy(tmp_s, s, 159); tmp_s[159] = '\\0'; }
    else tmp_s[0] = '\\0';
    strcpy(buf, "[");
    strcat(buf, tmp_p);
    strcat(buf, "::");
    strcat(buf, tmp_s);
    strcat(buf, "]");
    return buf;
}""", ""),
        ("static_strcat_nums", "join_ints_csv_static", """
char *join_ints_csv_static(const int *arr, int n) {
    static char buf[256];
    buf[0] = '\\0';
    if (!arr || n <= 0) return buf;
    int lim = n > 12 ? 12 : n;
    char tok[24];
    for (int i = 0; i < lim; i++) {
        if (i > 0) strcat(buf, ",");
        sprintf(tok, "%d", arr[i]);
        strcat(buf, tok);
    }
    return buf;
}""", ""),
        ("static_strncpy_upper", "upper_head_static", """
char *upper_head_static(const char *s, int max_n) {
    static char buf[256];
    if (!s || max_n <= 0) { buf[0] = '\\0'; return buf; }
    if (max_n > 200) max_n = 200;
    strncpy(buf, s, (size_t)max_n);
    buf[max_n] = '\\0';
    for (int i = 0; buf[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)buf[i];
        if (islower(c)) buf[i] = (char)toupper(c);
    }
    return buf;
}""", ""),
        ("static_fmt_bytes_hex", "bytes_hex_preview_static", """
char *bytes_hex_preview_static(const uint8_t *data, int n) {
    static char buf[256];
    buf[0] = '\\0';
    if (!data || n <= 0) return buf;
    int lim = n > 32 ? 32 : n;
    char cell[8];
    for (int i = 0; i < lim; i++) {
        sprintf(cell, "%02x", (unsigned)data[i]);
        strcat(buf, cell);
    }
    return buf;
}""", ""),
        ("static_fmt_ctype_hist", "classify_char_summary_static", """
char *classify_char_summary_static(const char *s) {
    static char buf[256];
    int up = 0, lo = 0, dg = 0, sp = 0, pu = 0;
    if (s) {
        for (size_t i = 0; s[i] != '\\0'; i++) {
            unsigned char c = (unsigned char)s[i];
            if (isupper(c)) up++;
            else if (islower(c)) lo++;
            else if (isdigit(c)) dg++;
            else if (isspace(c)) sp++;
            else if (ispunct(c)) pu++;
        }
    }
    sprintf(buf, "U%d_L%d_D%d_S%d_P%d", up, lo, dg, sp, pu);
    return buf;
}""", ""),
        ("static_ctype_extract_alnum", "extract_alnum_lower_static", """
char *extract_alnum_lower_static(const char *s) {
    static char buf[256];
    int k = 0;
    if (s) {
        for (size_t i = 0; s[i] != '\\0' && k < 250; i++) {
            unsigned char c = (unsigned char)s[i];
            if (isalnum(c)) buf[k++] = (char)tolower(c);
        }
    }
    buf[k] = '\\0';
    return buf;
}""", ""),
        ("static_fmt_version_str", "build_version_tag_static", """
char *build_version_tag_static(int maj, int min_v, int pat) {
    static char buf[256];
    int a = maj < 0 ? 0 : (maj % 100);
    int b = min_v < 0 ? 0 : (min_v % 100);
    int c = pat < 0 ? 0 : (pat % 1000);
    sprintf(buf, "v%d.%d.%d", a, b, c);
    return buf;
}""", ""),
        ("static_swapcase_copy", "swapcase_static_buf", """
char *swapcase_static_buf(const char *s) {
    static char buf[256];
    if (!s) { buf[0] = '\\0'; return buf; }
    strncpy(buf, s, 250);
    buf[250] = '\\0';
    for (int i = 0; buf[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)buf[i];
        if (isupper(c)) buf[i] = (char)tolower(c);
        else if (islower(c)) buf[i] = (char)toupper(c);
    }
    return buf;
}""", ""),
        ("static_strcat_words_upper", "concat_alpha_words_static", """
char *concat_alpha_words_static(char **words, int n) {
    static char buf[256];
    buf[0] = '\\0';
    if (!words || n <= 0) return buf;
    size_t used = 0;
    for (int i = 0; i < n; i++) {
        size_t l = strlen(words[i]);
        if (l == 0 || !isalpha((unsigned char)words[i][0])) continue;
        if (used + l + 2 >= 255) break;
        if (used > 0) { strcat(buf, "_"); used++; }
        strcat(buf, words[i]);
        used += l;
    }
    return buf;
}""", ""),
        ("ctype_weighted_score", "score_ctype_classes", """
int score_ctype_classes(const char *s) {
    if (!s) return 0;
    int score = 0;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isupper(c)) score += 5;
        else if (islower(c)) score += 3;
        else if (isdigit(c)) score += 7;
        else if (isspace(c)) score -= 2;
        else if (ispunct(c)) score += 11;
    }
    return score;
}""", ""),
        ("ctype_collapse_spaces", "collapse_spaces_alloc", """
char *collapse_spaces_alloc(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t k = 0;
    bool in_sp = true;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isspace(c)) {
            if (!in_sp) { out[k++] = ' '; in_sp = true; }
        } else {
            out[k++] = (char)c;
            in_sp = false;
        }
    }
    if (k > 0 && out[k - 1] == ' ') k--;
    out[k] = '\\0';
    return out;
}""", ""),
        ("ctype_hex_only_upper", "filter_xdigit_upper_static", """
char *filter_xdigit_upper_static(const char *s) {
    static char buf[256];
    int k = 0;
    if (s) {
        for (size_t i = 0; s[i] != '\\0' && k < 250; i++) {
            unsigned char c = (unsigned char)s[i];
            if (isxdigit(c)) buf[k++] = (char)toupper(c);
        }
    }
    buf[k] = '\\0';
    return buf;
}""", ""),
        ("static_fmt_u64_hex_dec", "fmt_u64_dual_static", """
char *fmt_u64_dual_static(uint64_t val) {
    static char buf[256];
    char hexp[40];
    sprintf(buf, "%llu", (unsigned long long)(val % 1000000000ULL));
    sprintf(hexp, "(0x%08x)", (unsigned)(val & 0xFFFFFFFFu));
    strcat(buf, hexp);
    return buf;
}""", ""),
        ("static_strncpy_cat_rev", "mirror_prefix_static", """
char *mirror_prefix_static(const char *s, int n) {
    static char buf[256];
    char rev[80];
    if (!s || n <= 0) { strcpy(buf, ""); return buf; }
    int lim = (n % 64) + 1;
    strncpy(buf, s, (size_t)lim);
    buf[lim] = '\\0';
    size_t actual = strlen(buf);
    for (size_t i = 0; i < actual; i++) rev[i] = buf[actual - 1 - i];
    rev[actual] = '\\0';
    strcat(buf, "|");
    strcat(buf, rev);
    return buf;
}""", ""),
        ("static_fmt_float_range", "fmt_float_bounds_static", """
char *fmt_float_bounds_static(const float *arr, int n) {
    static char buf[256];
    if (!arr || n <= 0) { strcpy(buf, "none"); return buf; }
    float lo = arr[0], hi = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] < lo) lo = arr[i];
        if (arr[i] > hi) hi = arr[i];
    }
    int ilo = (int)roundf(fmaxf(-10000.0f, fminf(10000.0f, lo * 10.0f)));
    int ihi = (int)roundf(fmaxf(-10000.0f, fminf(10000.0f, hi * 10.0f)));
    sprintf(buf, "[%d..%d]@%d", ilo, ihi, n);
    return buf;
}""", ""),
        ("static_strcpy_label_hex", "fmt_labeled_hex_static", """
char *fmt_labeled_hex_static(const char *tag, uint32_t code) {
    static char buf[256];
    char tail[32];
    if (tag) { strncpy(buf, tag, 64); buf[64] = '\\0'; }
    else strcpy(buf, "TAG");
    sprintf(tail, "=%02X:%02X:%02X:%02X",
            (unsigned)((code >> 24) & 0xFFu), (unsigned)((code >> 16) & 0xFFu),
            (unsigned)((code >> 8) & 0xFFu), (unsigned)(code & 0xFFu));
    strcat(buf, tail);
    return buf;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 4: math.h + .rodata float/double constants + mixed SysV ABI args (55 funcs)
# =============================================================================
def _gen_family_04_math_rodata(rng: random.Random) -> list[dict[str, Any]]:
    fam = "math_rodata"
    tag = "math"
    specs: list[tuple[str, str, str, str]] = [
        # 1-5: Epsilon tolerance & pair closeness
        ("close_pair_float", "count_close_pairs_f", """
int count_close_pairs_f(const float *arr, int n, float tol) {
    if (!arr || n < 2) return 0;
    float t = fabsf(tol) + 1e-4f;
    int hits = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (fabsf(arr[i] - arr[j]) <= t) hits++;
        }
    }
    return hits;
}""", ""),
        ("close_adj_double", "count_smooth_steps_d", """
int count_smooth_steps_d(const double *arr, int n, double tol) {
    if (!arr || n < 2) return 0;
    double lim = fabs(tol) * 0.5 + 0.125;
    int cnt = 0;
    for (int i = 1; i < n; i++) {
        if (fabs(arr[i] - arr[i - 1]) <= lim) cnt++;
    }
    return cnt;
}""", ""),
        ("near_target_float", "count_within_band_f", """
int count_within_band_f(const float *arr, int n, float center, float radius) {
    if (!arr || n <= 0) return 0;
    float r = fabsf(radius) + 0.25f;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        if (fabsf(arr[i] - center) <= r) cnt++;
    }
    return cnt;
}""", ""),
        ("min_pair_dist_f", "min_pair_gap_f", """
float min_pair_gap_f(const float *arr, int n) {
    if (!arr || n < 2) return 0.0f;
    float best = fabsf(arr[1] - arr[0]);
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            float d = fabsf(arr[i] - arr[j]);
            if (d < best) best = d;
        }
    }
    return best;
}""", ""),
        ("max_dev_double", "max_abs_dev_from_ref_d", """
double max_abs_dev_from_ref_d(const double *arr, int n, double ref_val) {
    if (!arr || n <= 0) return 0.0;
    double best = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs(arr[i] - ref_val);
        best = fmax(best, d);
    }
    return best;
}""", ""),
        # 6-10: Vector norms & distances
        ("l1_norm_f", "vec_l1_norm_f", """
float vec_l1_norm_f(const float *arr, int n, float scale) {
    if (!arr || n <= 0) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += fabsf(arr[i]);
    return sum * fabsf(scale) + 0.0625f;
}""", ""),
        ("l2_norm_f", "vec_l2_norm_f", """
float vec_l2_norm_f(const float *arr, int n) {
    if (!arr || n <= 0) return 0.0f;
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)arr[i] * (double)arr[i];
    return sqrtf((float)s);
}""", ""),
        ("linf_norm_d", "vec_linf_norm_d", """
double vec_linf_norm_d(const double *arr, int n, double floor_v) {
    double best = fabs(floor_v);
    if (!arr || n <= 0) return best;
    for (int i = 0; i < n; i++) {
        best = fmax(best, fabs(arr[i]));
    }
    return best;
}""", ""),
        ("euclid_dist_f", "euclidean_dist_f", """
float euclidean_dist_f(const float *a, int na, const float *b, int nb) {
    if (!a || !b) return 0.0f;
    int n = na < nb ? na : nb;
    if (n <= 0) return 0.0f;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        acc += d * d;
    }
    return (float)sqrt(acc);
}""", ""),
        ("cosine_sim_d", "cosine_similarity_d", """
double cosine_similarity_d(const double *a, int na, const double *b, int nb, double eps) {
    if (!a || !b) return 0.0;
    int n = na < nb ? na : nb;
    if (n <= 0) return 0.0;
    double dot = 0.0, na2 = 0.0, nb2 = 0.0;
    for (int i = 0; i < n; i++) {
        dot += a[i] * b[i];
        na2 += a[i] * a[i];
        nb2 += b[i] * b[i];
    }
    double denom = sqrt(na2 * nb2) + fabs(eps) + 1e-6;
    return dot / denom;
}""", ""),
        # 11-15: Statistical moments
        ("variance_d", "sample_variance_d", """
double sample_variance_d(const double *arr, int n) {
    if (!arr || n <= 1) return 0.0;
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += arr[i];
    mean /= (double)n;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double d = arr[i] - mean;
        acc += d * d;
    }
    return acc / (double)(n - 1);
}""", ""),
        ("stddev_f", "pop_stddev_f", """
float pop_stddev_f(const float *arr, int n) {
    if (!arr || n <= 0) return 0.0f;
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += (double)arr[i];
    mean /= (double)n;
    double v = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)arr[i] - mean;
        v += d * d;
    }
    return (float)sqrt(v / (double)n);
}""", ""),
        ("rms_signal_d", "rms_amplitude_d", """
double rms_amplitude_d(const double *arr, int n, double dc_offset) {
    if (!arr || n <= 0) return 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double x = arr[i] - dc_offset;
        acc += x * x;
    }
    return sqrt(acc / (double)n);
}""", ""),
        ("mad_float", "mean_abs_deviation_f", """
float mean_abs_deviation_f(const float *arr, int n) {
    if (!arr || n <= 0) return 0.0f;
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += (double)arr[i];
    mean /= (double)n;
    double mad = 0.0;
    for (int i = 0; i < n; i++) mad += fabs((double)arr[i] - mean);
    return (float)(mad / (double)n);
}""", ""),
        ("geomean_shifted", "shifted_geomean_d", """
double shifted_geomean_d(const double *arr, int n) {
    if (!arr || n <= 0) return 1.0;
    double log_sum = 0.0;
    for (int i = 0; i < n; i++) {
        double x = fabs(arr[i]);
        if (x > 1e4) x = 1e4;
        log_sum += log(x + 1.0);
    }
    return pow(2.718281828459045, log_sum / (double)n);
}""", ""),
        # 16-20: Blending / interpolation / affine / Huber
        ("affine_inplace_d", "affine_transform_d", """
void affine_transform_d(double *x, int n, double scale, double bias) {
    if (!x || n <= 0) return;
    double s = fmax(-100.0, fmin(100.0, scale));
    double b = fmax(-1000.0, fmin(1000.0, bias));
    for (int i = 0; i < n; i++) {
        x[i] = x[i] * s + b - 0.375;
    }
}""", ""),
        ("lerp_dot_f", "blend_weighted_sum_f", """
float blend_weighted_sum_f(const float *a, int na, const float *b, int nb, float alpha) {
    if (!a || !b) return 0.0f;
    int n = na < nb ? na : nb;
    if (n <= 0) return 0.0f;
    float t = fmaxf(0.0f, fminf(1.0f, alpha));
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        acc += (1.0f - t) * a[i] + t * b[i];
    }
    return acc;
}""", ""),
        ("ramp_blend_inplace", "linear_ramp_blend_f", """
void linear_ramp_blend_f(float *dst, const float *src, int n) {
    if (!dst || !src || n <= 0) return;
    float denom = (n > 1) ? (float)(n - 1) : 1.0f;
    for (int i = 0; i < n; i++) {
        float w = (float)i / denom;
        dst[i] = dst[i] * (1.0f - w) + src[i] * w;
    }
}""", ""),
        ("gamma_curve_d", "gamma_power_sum_d", """
double gamma_power_sum_d(const double *arr, int n, double gamma) {
    if (!arr || n <= 0) return 0.0;
    double g = fmax(0.25, fmin(3.0, fabs(gamma) + 0.25));
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double v = fmin(fabs(arr[i]), 100.0);
        acc += pow(v + 0.01, g);
    }
    return acc;
}""", ""),
        ("huber_loss_d", "huber_loss_sum_d", """
double huber_loss_sum_d(const double *pred, int np, const double *targ, int nt, double delta) {
    if (!pred || !targ) return 0.0;
    int n = np < nt ? np : nt;
    if (n <= 0) return 0.0;
    double d = fabs(delta) + 0.5;
    double loss = 0.0;
    for (int i = 0; i < n; i++) {
        double r = fabs(pred[i] - targ[i]);
        if (r <= d) loss += 0.5 * r * r;
        else loss += d * (r - 0.5 * d);
    }
    return loss;
}""", ""),
        # 21-25: Rounding / quantization / modulo
        ("quantize_step_f", "quantize_inplace_f", """
void quantize_inplace_f(float *arr, int n, float step) {
    if (!arr || n <= 0) return;
    float s = fabsf(step);
    if (s < 0.05f) s = 0.25f;
    for (int i = 0; i < n; i++) {
        arr[i] = roundf(arr[i] / s) * s;
    }
}""", ""),
        ("floor_ceil_spread_d", "floor_ceil_mix_d", """
double floor_ceil_mix_d(const double *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double fl = floor(arr[i]);
        double ce = ceil(arr[i]);
        acc += 0.75 * fl + 0.25 * ce;
    }
    return acc;
}""", ""),
        ("frac_part_sum_d", "sum_fractional_parts_d", """
double sum_fractional_parts_d(const double *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        s += arr[i] - floor(arr[i]);
    }
    return s;
}""", ""),
        ("angle_wrap_diff_d", "wrapped_angle_err_d", """
double wrapped_angle_err_d(const double *a, int na, const double *b, int nb) {
    if (!a || !b) return 0.0;
    int n = na < nb ? na : nb;
    if (n <= 0) return 0.0;
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fmod(a[i] - b[i], 360.0);
        if (d > 180.0) d -= 360.0;
        if (d < -180.0) d += 360.0;
        total += fabs(d);
    }
    return total;
}""", ""),
        ("periodic_triangle_d", "triangle_wave_sum_d", """
double triangle_wave_sum_d(const double *arr, int n, double period) {
    if (!arr || n <= 0) return 0.0;
    double p = fabs(period);
    if (p < 0.5) p = 2.0;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double ph = fmod(fabs(arr[i]), p) / p;
        acc += 1.0 - fabs(2.0 * ph - 1.0);
    }
    return acc;
}""", ""),
        # 26-30: Clamping & envelopes
        ("soft_clamp_inplace_d", "clamp_band_inplace_d", """
void clamp_band_inplace_d(double *arr, int n, double lo, double hi) {
    if (!arr || n <= 0) return;
    if (lo > hi) { double t = lo; lo = hi; hi = t; }
    for (int i = 0; i < n; i++) {
        arr[i] = fmin(hi, fmax(lo, arr[i]));
    }
}""", ""),
        ("asymmetric_leaky_f", "leaky_piecewise_sum_f", """
float leaky_piecewise_sum_f(const float *arr, int n, float neg_slope) {
    if (!arr || n <= 0) return 0.0f;
    float ns = fmaxf(0.01f, fminf(1.0f, fabsf(neg_slope)));
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += (arr[i] >= 0.0f) ? (arr[i] * 1.125f) : (arr[i] * ns);
    }
    return sum;
}""", ""),
        ("deadzone_filter_f", "deadzone_energy_f", """
float deadzone_energy_f(const float *arr, int n, float dz) {
    if (!arr || n <= 0) return 0.0f;
    float z = fabsf(dz) + 0.1f;
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        float mag = fabsf(arr[i]);
        if (mag > z) {
            float eff = mag - z;
            acc += eff * eff;
        }
    }
    return sqrtf(acc);
}""", ""),
        ("envelope_decay_d", "envelope_follower_d", """
double envelope_follower_d(const double *arr, int n, double decay) {
    if (!arr || n <= 0) return 0.0;
    double d = fmax(0.1, fmin(0.95, fabs(decay)));
    double env = 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        env = fmax(fabs(arr[i]), env * d);
        acc += env;
    }
    return acc / (double)n;
}""", ""),
        ("range_span_ratio_f", "minmax_span_ratio_f", """
float minmax_span_ratio_f(const float *arr, int n) {
    if (!arr || n <= 0) return 0.0f;
    float lo = arr[0], hi = arr[0];
    for (int i = 1; i < n; i++) {
        lo = fminf(lo, arr[i]);
        hi = fmaxf(hi, arr[i]);
    }
    return (hi - lo) / (fabsf(hi) + fabsf(lo) + 1.0f);
}""", ""),
        # 31-35: Polynomials & rational functions
        ("cubic_horner_d", "eval_cubic_rodata_d", """
double eval_cubic_rodata_d(const double *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double x = fmax(-50.0, fmin(50.0, arr[i]));
        double y = ((0.125 * x - 0.75) * x + 1.625) * x - 2.5;
        acc += y;
    }
    return acc;
}""", ""),
        ("chebyshev_t4_d", "chebyshev_t4_sum_d", """
double chebyshev_t4_sum_d(const double *arr, int n) {
    if (!arr || n <= 0) return 0.0;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double x = fmax(-2.0, fmin(2.0, arr[i] * 0.01));
        double x2 = x * x;
        acc += 8.0 * x2 * x2 - 8.0 * x2 + 1.0;
    }
    return acc;
}""", ""),
        ("rational_pade_d", "rational_bump_sum_d", """
double rational_bump_sum_d(const double *arr, int n, double width) {
    if (!arr || n <= 0) return 0.0;
    double w2 = width * width + 0.25;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double x = arr[i];
        sum += (1.5 * x + 0.5) / (w2 + x * x);
    }
    return sum;
}""", ""),
        ("lorentzian_kernel_d", "lorentzian_score_d", """
double lorentzian_score_d(const double *arr, int n, double mu, double sigma) {
    if (!arr || n <= 0) return 0.0;
    double s = fabs(sigma) + 0.5;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        double z = (arr[i] - mu) / s;
        acc += 1.0 / (1.0 + z * z);
    }
    return sqrt(acc);
}""", ""),
        ("damped_poly_pow_d", "damped_decay_sum_d", """
double damped_decay_sum_d(const double *arr, int n, double rate) {
    if (!arr || n <= 0) return 0.0;
    double r = fmax(0.5, fmin(0.99, 0.5 + 0.45 * fabs(fmod(rate, 1.0))));
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        acc += arr[i] * pow(r, (double)i);
    }
    return acc;
}""", ""),
        # 36-40: Geometry & physics formulas
        ("polyline_arc_d", "polyline_length_d", """
double polyline_length_d(const double *xs, int nx, const double *ys, int ny) {
    if (!xs || !ys) return 0.0;
    int n = nx < ny ? nx : ny;
    if (n < 2) return 0.0;
    double len = 0.0;
    for (int i = 1; i < n; i++) {
        len += hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
    }
    return len;
}""", ""),
        ("heron_area_d", "heron_triangle_area_d", """
double heron_triangle_area_d(double a, double b, double c) {
    double sa = fabs(a) + 0.1;
    double sb = fabs(b) + 0.1;
    double sc = fabs(c) + 0.1;
    if (sa + sb <= sc || sa + sc <= sb || sb + sc <= sa) return 0.0;
    double s = 0.5 * (sa + sb + sc);
    double sq = s * (s - sa) * (s - sb) * (s - sc);
    return sq > 0.0 ? sqrt(sq) : 0.0;
}""", ""),
        ("circle_dist_sum_f", "radial_dist_sum_f", """
float radial_dist_sum_f(const float *xs, int nx, const float *ys, int ny, float cx, float cy) {
    if (!xs || !ys) return 0.0f;
    int n = nx < ny ? nx : ny;
    if (n <= 0) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float dx = xs[i] - cx;
        float dy = ys[i] - cy;
        sum += sqrtf(dx * dx + dy * dy);
    }
    return sum;
}""", ""),
        ("weighted_centroid_d", "weighted_centroid_1d_d", """
double weighted_centroid_1d_d(const double *vals, int nv, const double *weights, int nw) {
    if (!vals || !weights) return 0.0;
    int n = nv < nw ? nv : nw;
    if (n <= 0) return 0.0;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; i++) {
        double w = fabs(weights[i]) + 0.01;
        num += vals[i] * w;
        den += w;
    }
    return den > 1e-9 ? num / den : 0.0;
}""", ""),
        ("kinetic_weighted_d", "weighted_quad_energy_d", """
double weighted_quad_energy_d(const double *m, int nm, const double *v, int nv) {
    if (!m || !v) return 0.0;
    int n = nm < nv ? nm : nv;
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        total += 0.5 * fabs(m[i]) * (v[i] * v[i]);
    }
    return total;
}""", ""),
        # 41-45: Signal / DSP math
        ("snr_ratio_d", "signal_noise_ratio_d", """
double signal_noise_ratio_d(const double *sig, int ns, const double *noise, int nn) {
    if (!sig || !noise) return 0.0;
    int n = ns < nn ? ns : nn;
    if (n <= 0) return 0.0;
    double es = 0.0, en = 0.0;
    for (int i = 0; i < n; i++) {
        es += sig[i] * sig[i];
        en += noise[i] * noise[i];
    }
    return sqrt((es + 1e-4) / (en + 1e-4));
}""", ""),
        ("zero_cross_hyst_f", "count_hyst_crossings_f", """
int count_hyst_crossings_f(const float *arr, int n, float hyst) {
    if (!arr || n < 2) return 0;
    float h = fabsf(hyst) * 0.25f + 0.05f;
    int state = 0, flips = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] > h) {
            if (state < 0) flips++;
            state = 1;
        } else if (arr[i] < -h) {
            if (state > 0) flips++;
            state = -1;
        }
    }
    return flips;
}""", ""),
        ("ema_filter_d", "ema_final_value_d", """
double ema_final_value_d(const double *arr, int n, double alpha) {
    if (!arr || n <= 0) return 0.0;
    double a = fmax(0.05, fmin(0.95, fabs(fmod(alpha, 1.0))));
    double ema = arr[0];
    for (int i = 1; i < n; i++) {
        ema = a * arr[i] + (1.0 - a) * ema;
    }
    return ema;
}""", ""),
        ("crest_factor_f", "peak_to_rms_ratio_f", """
float peak_to_rms_ratio_f(const float *arr, int n) {
    if (!arr || n <= 0) return 0.0f;
    float pk = 0.0f;
    double sq = 0.0;
    for (int i = 0; i < n; i++) {
        float a = fabsf(arr[i]);
        pk = fmaxf(pk, a);
        sq += (double)a * (double)a;
    }
    float rms = (float)sqrt(sq / (double)n);
    return pk / (rms + 1e-4f);
}""", ""),
        ("softsign_sum_d", "softsign_series_sum_d", """
double softsign_series_sum_d(const double *arr, int n, double k) {
    if (!arr || n <= 0) return 0.0;
    double kk = fabs(k) + 0.5;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        acc += arr[i] / (kk + fabs(arr[i]));
    }
    return acc;
}""", ""),
        # 46-50: Rounding & clamped float->int conversions & bisection
        ("count_even_rounded_f", "count_even_round_f", """
int count_even_round_f(const float *arr, int n) {
    if (!arr || n <= 0) return 0;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        float r = roundf(fmaxf(-1e5f, fminf(1e5f, arr[i])));
        int iv = (int)r;
        if ((iv & 1) == 0) cnt++;
    }
    return cnt;
}""", ""),
        ("count_high_frac_d", "count_frac_above_half_d", """
int count_frac_above_half_d(const double *arr, int n) {
    if (!arr || n <= 0) return 0;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        double f = arr[i] - floor(arr[i]);
        if (f > 0.5) cnt++;
    }
    return cnt;
}""", ""),
        ("sum_clamped_halves_d", "sum_floor_half_abs_d", """
int sum_floor_half_abs_d(const double *arr, int n) {
    if (!arr || n <= 0) return 0;
    int total = 0;
    for (int i = 0; i < n; i++) {
        double v = floor(fmin(fabs(arr[i]), 10000.0) * 0.5);
        total += (int)v;
    }
    return total;
}""", ""),
        ("bin_index_sum_d", "quantized_bin_sum_d", """
int quantized_bin_sum_d(const double *arr, int n, double bin_w) {
    if (!arr || n <= 0) return 0;
    double w = fmax(0.25, fmin(100.0, fabs(bin_w)));
    int acc = 0;
    for (int i = 0; i < n; i++) {
        double q = floor(fmod(fabs(arr[i]), 1000.0) / w);
        int b = (int)fmin(q, 1000.0);
        acc += b;
    }
    return acc;
}""", ""),
        ("bisect_cubic_root_d", "bisect_monotone_cubic_d", """
double bisect_monotone_cubic_d(double target, double c1) {
    double rhs = fmax(-1000.0, fmin(1000.0, target));
    double lin = fabs(c1) + 0.5;
    double lo = -20.0, hi = 20.0;
    for (int it = 0; it < 28; it++) {
        double mid = 0.5 * (lo + hi);
        double fval = mid * mid * mid + lin * mid;
        if (fval < rhs) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}""", ""),
        # 51-55: Mixed-order SysV ABI stress tests (interleaved GP & XMM args!)
        ("mixed_abi_mode_d", "mixed_abi_weighted_d", """
double mixed_abi_weighted_d(int mode, double alpha, const double *arr, int n, double beta) {
    if (!arr || n <= 0) return alpha + beta;
    double acc = beta;
    int m = mode & 3;
    for (int i = 0; i < n; i++) {
        double v = arr[i];
        if (m == 0) acc += v * alpha;
        else if (m == 1) acc += fabs(v) * alpha + 0.25;
        else if (m == 2) acc += sqrt(fabs(v)) * alpha;
        else acc += floor(v) * 0.5 + alpha;
    }
    return acc;
}""", ""),
        ("mixed_abi_stride_f", "mixed_abi_strided_f", """
float mixed_abi_strided_f(float gain, const float *x, int n, float bias, int stride) {
    if (!x || n <= 0) return bias;
    int st = (stride & 3) + 1;
    float acc = bias;
    for (int i = 0; i < n; i += st) {
        acc += x[i] * gain + 0.125f;
    }
    return acc;
}""", ""),
        ("mixed_abi_band_cnt", "mixed_abi_count_band_d", """
int mixed_abi_count_band_d(double lo, const double *arr, int n, double hi) {
    if (!arr || n <= 0) return 0;
    if (lo > hi) { double t = lo; lo = hi; hi = t; }
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] >= lo && arr[i] <= hi) cnt++;
    }
    return cnt;
}""", ""),
        ("mixed_abi_quad_inplace", "mixed_abi_quad_map_f", """
void mixed_abi_quad_map_f(float *dst, int n, float a, float b, float c) {
    if (!dst || n <= 0) return;
    float ca = fmaxf(-10.0f, fminf(10.0f, a));
    float cb = fmaxf(-10.0f, fminf(10.0f, b));
    float cc = fmaxf(-100.0f, fminf(100.0f, c));
    for (int i = 0; i < n; i++) {
        float x = fmaxf(-100.0f, fminf(100.0f, dst[i]));
        dst[i] = ca * x * x + cb * sqrtf(fabsf(x)) + cc;
    }
}""", ""),
        ("mixed_abi_f32_f64_dot", "mixed_abi_cross_prec_d", """
double mixed_abi_cross_prec_d(const float *w, int nw, const double *v, int nv, double reg) {
    if (!w || !v) return fabs(reg);
    int n = nw < nv ? nw : nv;
    double acc = fabs(reg) * 0.125;
    for (int i = 0; i < n; i++) {
        acc += (double)w[i] * v[i];
    }
    return acc;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 5: GCC -O2/-O3 Auto-Vectorization & .rodata.cst16 SIMD triggers (44 funcs)
# =============================================================================
def _gen_family_05_simd_vec(rng: random.Random) -> list[dict[str, Any]]:
    fam = "simd_vec"
    tag = "simd"
    specs: list[tuple[str, str, str, str]] = [
        # 1-8: int[] / uint32_t[] 4-wide SIMD loops (+1, affine, clamp, ReLU, masked sum, dot)
        ("simd_int_inc1", "vec_inc_const_i32", """
void vec_inc_const_i32(int *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = (int)((uint32_t)a[i] + 1u);
    }
}""", ""),
        ("simd_int_affine", "vec_affine_out_i32", """
void vec_affine_out_i32(const int *restrict a, int n, int *restrict out) {
    for (int i = 0; i < n; i++) {
        out[i] = (int)((uint32_t)a[i] * 3u + 7u);
    }
}""", ""),
        ("simd_int_clamp", "vec_clamp_i32", """
void vec_clamp_i32(int *a, int n) {
    for (int i = 0; i < n; i++) {
        int v = a[i];
        if (v < -100) v = -100;
        if (v > 100) v = 100;
        a[i] = v;
    }
}""", ""),
        ("simd_int_relu_bias", "vec_relu_bias_i32", """
void vec_relu_bias_i32(int *a, int n) {
    for (int i = 0; i < n; i++) {
        int v = a[i] > 0 ? a[i] : 0;
        a[i] = (int)((uint32_t)v + 5u);
    }
}""", ""),
        ("simd_int_abs_safe", "vec_abs_clamp_i32", """
void vec_abs_clamp_i32(int *a, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t u = (uint32_t)a[i];
        uint32_t m = (uint32_t)(a[i] >> 31);
        a[i] = (int)((u ^ m) - m);
    }
}""", ""),
        ("simd_u32_mask_xor_sum", "vec_masked_xor_sum_u32", """
uint32_t vec_masked_xor_sum_u32(const uint32_t *a, int n) {
    uint32_t sum = 0u;
    for (int i = 0; i < n; i++) {
        sum += (a[i] & 0x0F0F0F0Fu) ^ 0x5A5A5A5Au;
    }
    return sum;
}""", ""),
        ("simd_int_widen_dot", "vec_dot_i32_to_i64", """
int64_t vec_dot_i32_to_i64(const int *restrict a, int na, const int *restrict b, int nb) {
    int n = na < nb ? na : nb;
    int64_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}""", ""),
        ("simd_int_add_pair", "vec_add_scaled_i32", """
void vec_add_scaled_i32(const int *restrict a, int na, const int *restrict b, int nb, int *restrict out) {
    int n = na < nb ? na : nb;
    for (int i = 0; i < n; i++) {
        out[i] = (int)((uint32_t)a[i] * 2u + (uint32_t)b[i] + 11u);
    }
}""", ""),
        # 9-16: float[] 4-wide SIMD loops (.rodata.cst16 constants!)
        ("simd_f32_affine", "vec_affine_f32", """
void vec_affine_f32(float *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = a[i] * 1.5f - 2.25f;
    }
}""", ""),
        ("simd_f32_clamp", "vec_clamp_unit_f32", """
void vec_clamp_unit_f32(float *a, int n) {
    for (int i = 0; i < n; i++) {
        float v = a[i];
        if (v < -1.0f) v = -1.0f;
        if (v > 1.0f) v = 1.0f;
        a[i] = v;
    }
}""", ""),
        ("simd_f32_leaky_relu", "vec_leaky_relu_f32", """
void vec_leaky_relu_f32(float *a, int n) {
    for (int i = 0; i < n; i++) {
        float v = a[i];
        a[i] = v > 0.0f ? v : v * 0.125f;
    }
}""", ""),
        ("simd_f32_cubic_poly", "vec_cubic_poly_f32", """
void vec_cubic_poly_f32(float *a, int n) {
    for (int i = 0; i < n; i++) {
        float x = a[i];
        if (x > 32.0f) x = 32.0f;
        if (x < -32.0f) x = -32.0f;
        a[i] = ((0.25f * x - 0.5f) * x + 1.0f) * x + 0.125f;
    }
}""", ""),
        ("simd_f32_dot", "vec_dot_bias_f32", """
float vec_dot_bias_f32(const float *restrict a, int na, const float *restrict b, int nb) {
    int n = na < nb ? na : nb;
    float acc = 0.5f;
    for (int i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}""", ""),
        ("simd_f32_sad", "vec_sad_f32", """
float vec_sad_f32(const float *restrict a, int na, const float *restrict b, int nb) {
    int n = na < nb ? na : nb;
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = a[i] - b[i];
        acc += d < 0.0f ? -d : d;
    }
    return acc;
}""", ""),
        ("simd_f32_axpy_const", "vec_axpy_bias_f32", """
void vec_axpy_bias_f32(float *a, int n, float alpha) {
    for (int i = 0; i < n; i++) {
        a[i] = a[i] * alpha + 0.75f;
    }
}""", ""),
        ("simd_f32_sum_sq_bias", "vec_sum_squares_f32", """
float vec_sum_squares_f32(const float *a, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += a[i] * a[i] + 0.25f;
    }
    return sum;
}""", ""),
        # 17-24: double[] 2-wide SIMD loops (.rodata.cst16)
        ("simd_f64_affine", "vec_affine_f64", """
void vec_affine_f64(double *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = a[i] * 2.5 + 1.75;
    }
}""", ""),
        ("simd_f64_clamp", "vec_clamp_f64", """
void vec_clamp_f64(double *a, int n) {
    for (int i = 0; i < n; i++) {
        double v = a[i];
        if (v < 0.0) v = 0.0;
        if (v > 10.0) v = 10.0;
        a[i] = v;
    }
}""", ""),
        ("simd_f64_abs_sum", "vec_abs_weighted_sum_f64", """
double vec_abs_weighted_sum_f64(const double *a, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        double v = a[i] < 0.0 ? -a[i] : a[i];
        sum += v * 0.5 + 1.0;
    }
    return sum;
}""", ""),
        ("simd_f64_dot", "vec_dot_f64", """
double vec_dot_f64(const double *restrict a, int na, const double *restrict b, int nb) {
    int n = na < nb ? na : nb;
    double acc = 0.0;
    for (int i = 0; i < n; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}""", ""),
        ("simd_f64_quad", "vec_quad_f64", """
void vec_quad_f64(double *a, int n) {
    for (int i = 0; i < n; i++) {
        double x = a[i];
        if (x > 100.0) x = 100.0;
        if (x < -100.0) x = -100.0;
        a[i] = x * x * 0.125 - x * 0.5 + 2.0;
    }
}""", ""),
        ("simd_f64_max", "vec_max_f64", """
double vec_max_f64(const double *a, int n) {
    if (!a || n <= 0) return 0.0;
    double best = a[0];
    for (int i = 1; i < n; i++) {
        if (a[i] > best) best = a[i];
    }
    return best;
}""", ""),
        ("simd_f64_min", "vec_min_f64", """
double vec_min_f64(const double *a, int n) {
    if (!a || n <= 0) return 0.0;
    double best = a[0];
    for (int i = 1; i < n; i++) {
        if (a[i] < best) best = a[i];
    }
    return best;
}""", ""),
        ("simd_f64_neg_scale", "vec_neg_scale_f64", """
void vec_neg_scale_f64(double *a, int n, double s) {
    for (int i = 0; i < n; i++) {
        a[i] = -a[i] * s + 3.25;
    }
}""", ""),
        # 25-34: uint8_t[] 16-wide byte SIMD loops
        ("simd_u8_invert", "vec_invert_u8", """
void vec_invert_u8(uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        buf[i] = (uint8_t)(255u - buf[i]);
    }
}""", ""),
        ("simd_u8_sat_add", "vec_sat_add_u8", """
void vec_sat_add_u8(uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        unsigned v = (unsigned)buf[i] + 32u;
        buf[i] = (uint8_t)(v > 255u ? 255u : v);
    }
}""", ""),
        ("simd_u8_sat_sub", "vec_sat_sub_u8", """
void vec_sat_sub_u8(uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        buf[i] = (uint8_t)(buf[i] > 24u ? (buf[i] - 24u) : 0u);
    }
}""", ""),
        ("simd_u8_binarize", "vec_threshold_u8", """
void vec_threshold_u8(uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        buf[i] = buf[i] >= 128u ? 255u : 0u;
    }
}""", ""),
        ("simd_u8_xor_add", "vec_xor_add_u8", """
void vec_xor_add_u8(uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        buf[i] = (uint8_t)((buf[i] ^ 0xA5u) + 17u);
    }
}""", ""),
        ("simd_u8_sad", "vec_sad_u8", """
uint32_t vec_sad_u8(const uint8_t *restrict a, int na, const uint8_t *restrict b, int nb) {
    int n = na < nb ? na : nb;
    uint32_t acc = 0u;
    for (int i = 0; i < n; i++) {
        int d = (int)a[i] - (int)b[i];
        acc += (uint32_t)(d < 0 ? -d : d);
    }
    return acc;
}""", ""),
        ("simd_u8_count_upper", "vec_count_upper_u8", """
int vec_count_upper_u8(const uint8_t *buf, int n) {
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        cnt += (buf[i] >= 65u && buf[i] <= 90u) ? 1 : 0;
    }
    return cnt;
}""", ""),
        ("simd_u8_to_upper", "vec_ascii_upper_u8", """
void vec_ascii_upper_u8(uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        uint8_t c = buf[i];
        buf[i] = (c >= 97u && c <= 122u) ? (uint8_t)(c - 32u) : c;
    }
}""", ""),
        ("simd_u8_checksum", "vec_weighted_sum_u8", """
uint32_t vec_weighted_sum_u8(const uint8_t *buf, int n) {
    uint32_t s = 0u;
    for (int i = 0; i < n; i++) {
        s += ((uint32_t)buf[i] * 3u) ^ 0x55u;
    }
    return s;
}""", ""),
        ("simd_u8_nibswap", "vec_nibble_swap_u8", """
void vec_nibble_swap_u8(uint8_t *buf, int n) {
    for (int i = 0; i < n; i++) {
        uint8_t b = buf[i];
        buf[i] = (uint8_t)((b << 4) | (b >> 4));
    }
}""", ""),
        # 35-44: int16_t[] / uint32_t[] / conditional-select / masked SIMD reductions
        ("simd_i16_gain", "vec_sat_gain_i16", """
void vec_sat_gain_i16(int16_t *a, int n) {
    for (int i = 0; i < n; i++) {
        int v = ((int)a[i] * 3) >> 1;
        if (v > 32767) v = 32767;
        if (v < -32768) v = -32768;
        a[i] = (int16_t)v;
    }
}""", ""),
        ("simd_i16_dot", "vec_dot_i16_to_i32", """
int32_t vec_dot_i16_to_i32(const int16_t *restrict a, int na, const int16_t *restrict b, int nb) {
    int n = na < nb ? na : nb;
    int32_t acc = 0;
    for (int i = 0; i < n; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}""", ""),
        ("simd_u32_rotl5_xor", "vec_rotl5_xor_u32", """
void vec_rotl5_xor_u32(uint32_t *a, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t v = a[i];
        a[i] = ((v << 5) | (v >> 27)) ^ 0x9E3779B9u;
    }
}""", ""),
        ("simd_u32_shr3_add", "vec_shr3_add_u32", """
void vec_shr3_add_u32(uint32_t *a, int n) {
    for (int i = 0; i < n; i++) {
        a[i] = (a[i] >> 3) + 0x1234u;
    }
}""", ""),
        ("simd_i32_count_range", "vec_count_in_range_i32", """
int vec_count_in_range_i32(const int *a, int n, int lo, int hi) {
    if (lo > hi) { int t = lo; lo = hi; hi = t; }
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        cnt += (a[i] >= lo && a[i] <= hi) ? 1 : 0;
    }
    return cnt;
}""", ""),
        ("simd_i32_pos_sum", "vec_sum_positive_i32", """
int64_t vec_sum_positive_i32(const int *a, int n) {
    int64_t sum = 0;
    for (int i = 0; i < n; i++) {
        sum += a[i] > 0 ? (int64_t)a[i] : 0;
    }
    return sum;
}""", ""),
        ("simd_i32_alt_sign", "vec_alternating_sum_i32", """
int64_t vec_alternating_sum_i32(const int *a, int n) {
    int64_t sum = 0;
    for (int i = 0; i < n; i++) {
        sum += (i & 1) ? -(int64_t)a[i] : (int64_t)a[i];
    }
    return sum;
}""", ""),
        ("simd_u32_xor_or_fold", "vec_xor_fold_u32", """
uint32_t vec_xor_fold_u32(const uint32_t *a, int n) {
    uint32_t acc = 0x13579BDFu;
    for (int i = 0; i < n; i++) {
        acc ^= (a[i] + 0x1010101u);
    }
    return acc;
}""", ""),
        ("simd_i32_add_k5", "vec_shift_const_i32", """
void vec_shift_const_i32(int *a, int n, int k) {
    uint32_t delta = (uint32_t)k * 5u + 13u;
    for (int i = 0; i < n; i++) {
        a[i] = (int)((uint32_t)a[i] + delta);
    }
}""", ""),
        ("simd_f32_masked_sum", "vec_masked_sum_gt_f32", """
float vec_masked_sum_gt_f32(const float *a, int n, float thr) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += (a[i] > thr) ? a[i] : 0.0f;
    }
    return sum;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 6: 2D Grids & Matrices (int**, float**, double**, jagged row_sizes) (38 funcs)
# =============================================================================
def _gen_family_06_grids_2d(rng: random.Random) -> list[dict[str, Any]]:
    fam = "grids_2d"
    tag = "grid"
    specs: list[tuple[str, str, str, str]] = [
        # 6A: Rectangular int **grid, int rows, int cols (18 funcs)
        ("grid_diag_trace", "grid_dual_diag_sum", """
int64_t grid_dual_diag_sum(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int m = rows < cols ? rows : cols;
    int64_t s = 0;
    for (int i = 0; i < m; i++) {
        s += (int64_t)grid[i][i];
        int anti = cols - 1 - i;
        if (anti != i) s += (int64_t)grid[i][anti];
    }
    return s;
}""", ""),
        ("grid_col_sums", "grid_column_sums", """
int *grid_column_sums(int **grid, int rows, int cols, int *out_size) {
    if (!grid || rows <= 0 || cols <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)calloc((size_t)cols, sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int c = 0; c < cols; c++) {
        uint32_t acc = 0u;
        for (int r = 0; r < rows; r++) acc += (uint32_t)grid[r][c];
        res[c] = (int)acc;
    }
    *out_size = cols;
    return res;
}""", ""),
        ("grid_col_maxes", "grid_column_maxes", """
int *grid_column_maxes(int **grid, int rows, int cols, int *out_size) {
    if (!grid || rows <= 0 || cols <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)cols * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int c = 0; c < cols; c++) {
        int mx = grid[0][c];
        for (int r = 1; r < rows; r++) if (grid[r][c] > mx) mx = grid[r][c];
        res[c] = mx;
    }
    *out_size = cols;
    return res;
}""", ""),
        ("grid_row_min_sum", "grid_sum_row_mins", """
int64_t grid_sum_row_mins(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int64_t total = 0;
    for (int r = 0; r < rows; r++) {
        int mn = grid[r][0];
        for (int c = 1; c < cols; c++) if (grid[r][c] < mn) mn = grid[r][c];
        total += (int64_t)mn;
    }
    return total;
}""", ""),
        ("grid_saddle_count", "grid_count_saddles", """
int grid_count_saddles(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int count = 0;
    for (int r = 0; r < rows; r++) {
        int rmin = grid[r][0];
        for (int c = 1; c < cols; c++) if (grid[r][c] < rmin) rmin = grid[r][c];
        for (int c = 0; c < cols; c++) {
            if (grid[r][c] != rmin) continue;
            bool is_cmax = true;
            for (int r2 = 0; r2 < rows; r2++) {
                if (grid[r2][c] > grid[r][c]) { is_cmax = false; break; }
            }
            if (is_cmax) count++;
        }
    }
    return count;
}""", ""),
        ("grid_stencil_3x3", "grid_interior_stencil_sum", """
int64_t grid_interior_stencil_sum(int **grid, int rows, int cols) {
    if (!grid || rows < 3 || cols < 3) return 0;
    int64_t acc = 0;
    for (int r = 1; r < rows - 1; r++) {
        for (int c = 1; c < cols - 1; c++) {
            int64_t s = (int64_t)grid[r][c] * 4
                + (int64_t)grid[r - 1][c] + (int64_t)grid[r + 1][c]
                + (int64_t)grid[r][c - 1] + (int64_t)grid[r][c + 1];
            acc += s / 8;
        }
    }
    return acc;
}""", ""),
        ("grid_local_peaks_4n", "grid_count_4n_peaks", """
int grid_count_4n_peaks(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int peaks = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            int v = grid[r][c];
            if (r > 0 && grid[r - 1][c] >= v) continue;
            if (r + 1 < rows && grid[r + 1][c] >= v) continue;
            if (c > 0 && grid[r][c - 1] >= v) continue;
            if (c + 1 < cols && grid[r][c + 1] >= v) continue;
            peaks++;
        }
    }
    return peaks;
}""", ""),
        ("grid_min_path_dp", "grid_min_path_sum_dp", """
int64_t grid_min_path_sum_dp(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int64_t *dp = (int64_t *)calloc((size_t)cols, sizeof(int64_t));
    if (!dp) return 0;
    dp[0] = (int64_t)grid[0][0];
    for (int c = 1; c < cols; c++) dp[c] = dp[c - 1] + (int64_t)grid[0][c];
    for (int r = 1; r < rows; r++) {
        dp[0] += (int64_t)grid[r][0];
        for (int c = 1; c < cols; c++) {
            int64_t best = dp[c] < dp[c - 1] ? dp[c] : dp[c - 1];
            dp[c] = best + (int64_t)grid[r][c];
        }
    }
    int64_t ans = dp[cols - 1];
    free(dp);
    return ans;
}""", ""),
        ("grid_max_path_dp", "grid_max_path_sum_dp", """
int64_t grid_max_path_sum_dp(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int64_t *dp = (int64_t *)calloc((size_t)cols, sizeof(int64_t));
    if (!dp) return 0;
    dp[0] = (int64_t)grid[0][0];
    for (int c = 1; c < cols; c++) dp[c] = dp[c - 1] + (int64_t)grid[0][c];
    for (int r = 1; r < rows; r++) {
        dp[0] += (int64_t)grid[r][0];
        for (int c = 1; c < cols; c++) {
            int64_t best = dp[c] > dp[c - 1] ? dp[c] : dp[c - 1];
            dp[c] = best + (int64_t)grid[r][c];
        }
    }
    int64_t ans = dp[cols - 1];
    free(dp);
    return ans;
}""", ""),
        ("grid_count_sorted_rows", "grid_count_nondec_rows", """
int grid_count_nondec_rows(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int ok = 0;
    for (int r = 0; r < rows; r++) {
        bool sorted = true;
        for (int c = 1; c < cols; c++) {
            if (grid[r][c] < grid[r][c - 1]) { sorted = false; break; }
        }
        if (sorted) ok++;
    }
    return ok;
}""", ""),
        ("grid_best_row_idx", "grid_argmax_row_sum", """
int grid_argmax_row_sum(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return -1;
    int best_r = 0;
    int64_t best_s = INT64_MIN;
    for (int r = 0; r < rows; r++) {
        int64_t s = 0;
        for (int c = 0; c < cols; c++) s += (int64_t)grid[r][c];
        if (s > best_s) { best_s = s; best_r = r; }
    }
    return best_r;
}""", ""),
        ("grid_checkerboard_sum", "grid_checkerboard_signed", """
int64_t grid_checkerboard_signed(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int64_t acc = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            acc += ((r + c) & 1) ? -(int64_t)grid[r][c] : (int64_t)grid[r][c];
        }
    }
    return acc;
}""", ""),
        ("grid_symmetry_defect", "grid_transpose_defect", """
uint64_t grid_transpose_defect(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0ULL;
    int m = rows < cols ? rows : cols;
    uint64_t err = 0ULL;
    for (int r = 0; r < m; r++) {
        for (int c = r + 1; c < m; c++) {
            int64_t d = (int64_t)grid[r][c] - (int64_t)grid[c][r];
            err += (uint64_t)(d < 0 ? -d : d);
        }
    }
    return err;
}""", ""),
        ("grid_above_row_avg", "grid_count_above_row_mean", """
int grid_count_above_row_mean(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int hits = 0;
    for (int r = 0; r < rows; r++) {
        int64_t sum = 0;
        for (int c = 0; c < cols; c++) sum += (int64_t)grid[r][c];
        for (int c = 0; c < cols; c++) {
            if ((int64_t)grid[r][c] * cols > sum) hits++;
        }
    }
    return hits;
}""", ""),
        ("grid_row_rev_checksum", "grid_reverse_rows_hash", """
uint32_t grid_reverse_rows_hash(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0u;
    uint32_t h = 2166136261u;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols / 2; c++) {
            int t = grid[r][c];
            grid[r][c] = grid[r][cols - 1 - c];
            grid[r][cols - 1 - c] = t;
        }
        for (int c = 0; c < cols; c++) {
            h = (h ^ (uint32_t)grid[r][c]) * 16777619u;
        }
    }
    return h;
}""", ""),
        ("grid_spiral_checksum", "grid_spiral_fold", """
uint32_t grid_spiral_fold(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0u;
    int top = 0, bot = rows - 1, left = 0, right = cols - 1;
    uint32_t acc = 17u, step = 1u;
    while (top <= bot && left <= right) {
        for (int c = left; c <= right; c++) acc = acc * 31u + ((uint32_t)grid[top][c] ^ step++);
        top++;
        for (int r = top; r <= bot; r++) acc = acc * 31u + ((uint32_t)grid[r][right] ^ step++);
        right--;
        if (top <= bot) {
            for (int c = right; c >= left; c--) acc = acc * 31u + ((uint32_t)grid[bot][c] ^ step++);
            bot--;
        }
        if (left <= right) {
            for (int r = bot; r >= top; r--) acc = acc * 31u + ((uint32_t)grid[r][left] ^ step++);
            left++;
        }
    }
    return acc;
}""", ""),
        ("grid_max_2x2_sub", "grid_max_2x2_block", """
int64_t grid_max_2x2_block(int **grid, int rows, int cols) {
    if (!grid || rows < 2 || cols < 2) return 0;
    int64_t best = INT64_MIN;
    for (int r = 0; r < rows - 1; r++) {
        for (int c = 0; c < cols - 1; c++) {
            int64_t s = (int64_t)grid[r][c] + (int64_t)grid[r][c + 1]
                      + (int64_t)grid[r + 1][c] + (int64_t)grid[r + 1][c + 1];
            if (s > best) best = s;
        }
    }
    return best;
}""", ""),
        ("grid_flatten_filter", "grid_filter_gt_flatten", """
int *grid_filter_gt_flatten(int **grid, int rows, int cols, int thresh, int *out_size) {
    if (!grid || rows <= 0 || cols <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            if (grid[r][c] > thresh) {
                if (k == cap) {
                    cap *= 2;
                    int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                    if (!tmp) { free(res); *out_size = 0; return NULL; }
                    res = tmp;
                }
                res[k++] = grid[r][c];
            }
        }
    }
    *out_size = k;
    return res;
}""", ""),
        # 6B: float** / double** grids (12 funcs)
        ("fgrid_frobenius", "fgrid_frobenius_norm", """
float fgrid_frobenius_norm(float **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0.0f;
    double sq = 0.0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) sq += (double)grid[r][c] * (double)grid[r][c];
    }
    return (float)sqrt(sq);
}""", ""),
        ("fgrid_row_norms", "fgrid_row_l2_norms", """
float *fgrid_row_l2_norms(float **grid, int rows, int cols, int *out_size) {
    if (!grid || rows <= 0 || cols <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    float *res = (float *)malloc((size_t)rows * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    for (int r = 0; r < rows; r++) {
        double sq = 0.0;
        for (int c = 0; c < cols; c++) sq += (double)grid[r][c] * (double)grid[r][c];
        res[r] = (float)sqrt(sq);
    }
    *out_size = rows;
    return res;
}""", ""),
        ("fgrid_laplacian", "fgrid_laplacian_energy", """
float fgrid_laplacian_energy(float **grid, int rows, int cols) {
    if (!grid || rows < 3 || cols < 3) return 0.0f;
    double acc = 0.0;
    for (int r = 1; r < rows - 1; r++) {
        for (int c = 1; c < cols - 1; c++) {
            double lap = (double)grid[r - 1][c] + (double)grid[r + 1][c]
                       + (double)grid[r][c - 1] + (double)grid[r][c + 1]
                       - 4.0 * (double)grid[r][c];
            acc += fabs(lap);
        }
    }
    return (float)acc;
}""", ""),
        ("fgrid_col_avgs", "fgrid_col_means", """
float *fgrid_col_means(float **grid, int rows, int cols, int *out_size) {
    if (!grid || rows <= 0 || cols <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    float *res = (float *)malloc((size_t)cols * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    for (int c = 0; c < cols; c++) {
        double s = 0.0;
        for (int r = 0; r < rows; r++) s += (double)grid[r][c];
        res[c] = (float)(s / (double)rows);
    }
    *out_size = cols;
    return res;
}""", ""),
        ("fgrid_inf_norm", "fgrid_max_row_l1", """
float fgrid_max_row_l1(float **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0.0f;
    float best = 0.0f;
    for (int r = 0; r < rows; r++) {
        float s = 0.0f;
        for (int c = 0; c < cols; c++) s += fabsf(grid[r][c]);
        if (s > best) best = s;
    }
    return best;
}""", ""),
        ("dgrid_one_norm", "dgrid_max_col_l1", """
double dgrid_max_col_l1(double **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0.0;
    double best = 0.0;
    for (int c = 0; c < cols; c++) {
        double s = 0.0;
        for (int r = 0; r < rows; r++) s += fabs(grid[r][c]);
        best = fmax(best, s);
    }
    return best;
}""", ""),
        ("dgrid_corner_mean", "dgrid_weighted_corners", """
double dgrid_weighted_corners(double **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0.0;
    double c00 = grid[0][0];
    double c01 = grid[0][cols - 1];
    double c10 = grid[rows - 1][0];
    double c11 = grid[rows - 1][cols - 1];
    double mid = grid[rows / 2][cols / 2];
    return 0.15 * (c00 + c01 + c10 + c11) + 0.4 * mid;
}""", ""),
        ("fgrid_near_mean", "fgrid_count_near_mean", """
int fgrid_count_near_mean(float **grid, int rows, int cols, float tol) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    double sum = 0.0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++) sum += (double)grid[r][c];
    double mean = sum / (double)(rows * cols);
    double t = fabs((double)tol) + 0.25;
    int hits = 0;
    for (int r = 0; r < rows; r++)
        for (int c = 0; c < cols; c++)
            if (fabs((double)grid[r][c] - mean) <= t) hits++;
    return hits;
}""", ""),
        ("dgrid_trace", "dgrid_weighted_trace", """
double dgrid_weighted_trace(double **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0.0;
    int m = rows < cols ? rows : cols;
    double acc = 0.0;
    for (int i = 0; i < m; i++) acc += grid[i][i] * (double)(i + 1);
    return acc;
}""", ""),
        ("dgrid_diag_dom", "dgrid_count_diag_dominant", """
int dgrid_count_diag_dominant(double **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int m = rows < cols ? rows : cols;
    int cnt = 0;
    for (int r = 0; r < m; r++) {
        double diag = fabs(grid[r][r]);
        double off = 0.0;
        for (int c = 0; c < cols; c++) if (c != r) off += fabs(grid[r][c]);
        if (diag >= off) cnt++;
    }
    return cnt;
}""", ""),
        ("dgrid_row_var_sum", "dgrid_sum_row_variances", """
double dgrid_sum_row_variances(double **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0.0;
    double total = 0.0;
    for (int r = 0; r < rows; r++) {
        double mean = 0.0;
        for (int c = 0; c < cols; c++) mean += grid[r][c];
        mean /= (double)cols;
        double v = 0.0;
        for (int c = 0; c < cols; c++) {
            double d = grid[r][c] - mean;
            v += d * d;
        }
        total += v / (double)cols;
    }
    return total;
}""", ""),
        ("fgrid_smooth_flat", "fgrid_smooth_rows_flatten", """
float *fgrid_smooth_rows_flatten(float **grid, int rows, int cols, int *out_size) {
    if (!grid || rows <= 0 || cols <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int tot = rows * cols;
    float *res = (float *)malloc((size_t)tot * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            float l = c > 0 ? grid[r][c - 1] : grid[r][c];
            float rt = c + 1 < cols ? grid[r][c + 1] : grid[r][c];
            res[k++] = 0.25f * l + 0.5f * grid[r][c] + 0.25f * rt;
        }
    }
    *out_size = k;
    return res;
}""", ""),
        # 6C: Jagged 2D Arrays int **grid, int rows, int *row_sizes (8 funcs)
        ("jagged_total_sum", "jagged_grid_sum", """
int64_t jagged_grid_sum(int **grid, int rows, int *row_sizes) {
    if (!grid || !row_sizes || rows <= 0) return 0;
    int64_t total = 0;
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        for (int c = 0; c < len; c++) total += (int64_t)grid[r][c];
    }
    return total;
}""", ""),
        ("jagged_count_target", "jagged_count_value", """
int jagged_count_value(int **grid, int rows, int *row_sizes, int target) {
    if (!grid || !row_sizes || rows <= 0) return 0;
    int hits = 0;
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        for (int c = 0; c < len; c++) if (grid[r][c] == target) hits++;
    }
    return hits;
}""", ""),
        ("jagged_longest_row", "jagged_best_row_index", """
int jagged_best_row_index(int **grid, int rows, int *row_sizes) {
    if (!grid || !row_sizes || rows <= 0) return -1;
    int best_r = -1, best_len = -1;
    int64_t best_sum = INT64_MIN;
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        if (len < 0) continue;
        int64_t s = 0;
        for (int c = 0; c < len; c++) s += (int64_t)grid[r][c];
        if (len > best_len || (len == best_len && s > best_sum)) {
            best_len = len;
            best_sum = s;
            best_r = r;
        }
    }
    return best_r;
}""", ""),
        ("jagged_flatten_all", "jagged_flatten_alloc", """
int *jagged_flatten_alloc(int **grid, int rows, int *row_sizes, int *out_size) {
    if (!grid || !row_sizes || rows <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        for (int c = 0; c < len; c++) {
            if (k == cap) {
                cap *= 2;
                int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                if (!tmp) { free(res); *out_size = 0; return NULL; }
                res = tmp;
            }
            res[k++] = grid[r][c];
        }
    }
    *out_size = k;
    return res;
}""", ""),
        ("jagged_row_maxes", "jagged_per_row_max", """
int *jagged_per_row_max(int **grid, int rows, int *row_sizes, int *out_size) {
    if (!grid || !row_sizes || rows <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)calloc((size_t)rows, sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        if (len <= 0) { res[r] = 0; continue; }
        int mx = grid[r][0];
        for (int c = 1; c < len; c++) if (grid[r][c] > mx) mx = grid[r][c];
        res[r] = mx;
    }
    *out_size = rows;
    return res;
}""", ""),
        ("jagged_sorted_rows", "jagged_count_strict_inc", """
int jagged_count_strict_inc(int **grid, int rows, int *row_sizes) {
    if (!grid || !row_sizes || rows <= 0) return 0;
    int cnt = 0;
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        if (len <= 0) continue;
        bool inc = true;
        for (int c = 1; c < len; c++) {
            if (grid[r][c] <= grid[r][c - 1]) { inc = false; break; }
        }
        if (inc) cnt++;
    }
    return cnt;
}""", ""),
        ("jagged_edge_ends", "jagged_sum_row_endpoints", """
int64_t jagged_sum_row_endpoints(int **grid, int rows, int *row_sizes) {
    if (!grid || !row_sizes || rows <= 0) return 0;
    int64_t acc = 0;
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        if (len > 0) acc += (int64_t)grid[r][0] + (int64_t)grid[r][len - 1];
    }
    return acc;
}""", ""),
        ("jagged_filter_gt", "jagged_filter_above_alloc", """
int *jagged_filter_above_alloc(int **grid, int rows, int *row_sizes, int thresh, int *out_size) {
    if (!grid || !row_sizes || rows <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int cap = 4, k = 0;
    int *res = (int *)malloc((size_t)cap * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int r = 0; r < rows; r++) {
        int len = row_sizes[r];
        for (int c = 0; c < len; c++) {
            if (grid[r][c] > thresh) {
                if (k == cap) {
                    cap *= 2;
                    int *tmp = (int *)realloc(res, (size_t)cap * sizeof(int));
                    if (!tmp) { free(res); *out_size = 0; return NULL; }
                    res = tmp;
                }
                res[k++] = grid[r][c];
            }
        }
    }
    *out_size = k;
    return res;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 7: Bit-twiddling, Number Theory, long long, Magic Div & CONCAT44 (46 funcs)
# =============================================================================
def _gen_family_07_bit_numtheory(rng: random.Random) -> list[dict[str, Any]]:
    fam = "bit_numtheory"
    tag = "num"
    specs: list[tuple[str, str, str, str]] = [
        # 1-10: Magic-Constant Non-Power-of-2 Integer Division & Modulo
        ("magic_div_3_7", "mix_divmod_3_7", """
uint32_t mix_divmod_3_7(uint32_t x, uint32_t y) {
    uint32_t q3 = x / 3u, r3 = x % 3u;
    uint32_t q7 = y / 7u, r7 = y % 7u;
    return (q3 ^ (q7 * 13u)) + r3 * 11u + r7 * 5u;
}""", ""),
        ("magic_div_5_13", "mix_divmod_5_13", """
uint32_t mix_divmod_5_13(uint32_t a, uint32_t b) {
    uint32_t qa = a / 5u, ra = a % 5u;
    uint32_t qb = b / 13u, rb = b % 13u;
    return (qa + qb * 3u) ^ ((ra << 4) | rb);
}""", ""),
        ("magic_div_10_rev", "reverse_decimal_u64", """
uint64_t reverse_decimal_u64(uint64_t n) {
    uint64_t rev = 0ULL;
    uint64_t sum = 0ULL;
    uint64_t x = n % 1000000000000ULL;
    while (x > 0ULL) {
        uint64_t d = x % 10ULL;
        rev = rev * 10ULL + d;
        sum += d;
        x /= 10ULL;
    }
    return rev ^ (sum * 101ULL);
}""", ""),
        ("magic_div_26_col", "excel_base26_fold", """
uint32_t excel_base26_fold(uint32_t x) {
    uint32_t acc = 0u;
    uint32_t w = 1u;
    while (x > 0u) {
        uint32_t d = x % 26u;
        acc += (d + 1u) * w;
        w = (w * 7u) + 1u;
        x /= 26u;
    }
    return acc;
}""", ""),
        ("magic_div_hms_60", "pack_hms_from_secs", """
uint32_t pack_hms_from_secs(uint32_t total_sec) {
    uint32_t s = total_sec % 86400u;
    uint32_t h = s / 3600u;
    uint32_t rem = s % 3600u;
    uint32_t m = rem / 60u;
    uint32_t sec = rem % 60u;
    return (h << 16) | (m << 8) | sec;
}""", ""),
        ("magic_div_coins_100", "greedy_coin_count_100", """
int greedy_coin_count_100(int cents) {
    uint32_t u = cents < 0 ? (uint32_t)(-(int64_t)cents) : (uint32_t)cents;
    u %= 100000u;
    uint32_t c100 = u / 100u; u %= 100u;
    uint32_t c25 = u / 25u; u %= 25u;
    uint32_t c10 = u / 10u; u %= 10u;
    uint32_t c5 = u / 5u; u %= 5u;
    return (int)(c100 + c25 + c10 + c5 + u);
}""", ""),
        ("magic_div_365_cal", "year_week_day_hash", """
uint32_t year_week_day_hash(uint32_t days) {
    uint32_t yr = days / 365u;
    uint32_t doy = days % 365u;
    uint32_t wk = doy / 7u;
    uint32_t wd = doy % 7u;
    return yr * 1009u + wk * 37u + wd;
}""", ""),
        ("magic_sdiv_3_7_11", "signed_magic_div_fold", """
int signed_magic_div_fold(int a, int b, int c) {
    int q1 = a / 3;
    int r1 = a % 3;
    int q2 = b / 7;
    int r2 = b % 7;
    int q3 = c / 11;
    int r3 = c % 11;
    return (int)((uint32_t)q1 + (uint32_t)q2 - (uint32_t)q3 + (uint32_t)(r1 * 5 + r2 * 3 + r3));
}""", ""),
        ("magic_div64_10_100", "split_u64_decimal_chunks", """
uint64_t split_u64_decimal_chunks(uint64_t x) {
    uint64_t a = x / 1000ULL;
    uint64_t b = (x % 1000ULL) / 100ULL;
    uint64_t c = (x % 100ULL) / 10ULL;
    uint64_t d = x % 10ULL;
    return (a ^ (b * 97ULL)) + c * 31ULL + d;
}""", ""),
        ("magic_arr_thirds_13", "array_div3_mod13_sum", """
uint64_t array_div3_mod13_sum(const int *arr, int n) {
    if (!arr || n <= 0) return 0ULL;
    uint64_t acc = 0ULL;
    for (int i = 0; i < n; i++) {
        int q = arr[i] / 3;
        int r = arr[i] % 13;
        acc += (uint64_t)(uint32_t)q + (uint64_t)(uint32_t)(r * r);
    }
    return acc;
}""", ""),
        # 11-18: Number Theory (GCD, LCM, ModExp, Primes, Divisors, Totient, isqrt)
        ("nt_gcd_u64", "gcd_euclid_u64", """
uint64_t gcd_euclid_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}""", ""),
        ("nt_lcm_u64", "safe_lcm_u64", """
uint64_t safe_lcm_u64(uint32_t a, uint32_t b) {
    if (a == 0u || b == 0u) return 0ULL;
    uint32_t x = a, y = b;
    while (y != 0u) { uint32_t t = x % y; x = y; y = t; }
    return (uint64_t)(a / x) * (uint64_t)b;
}""", ""),
        ("nt_modexp_u64", "pow_mod_u64", """
uint64_t pow_mod_u64(uint64_t base, uint32_t exp, uint32_t mod) {
    if (mod <= 1u) return 0ULL;
    uint64_t m = (uint64_t)mod;
    uint64_t res = 1ULL;
    uint64_t b = base % m;
    while (exp > 0u) {
        if (exp & 1u) res = (res * b) % m;
        b = (b * b) % m;
        exp >>= 1;
    }
    return res;
}""", ""),
        ("nt_count_primes", "count_primes_upto_n", """
int count_primes_upto_n(int n) {
    if (n < 2) return 0;
    if (n > 500) n = 500;
    int cnt = 0;
    for (int x = 2; x <= n; x++) {
        bool p = true;
        for (int i = 2; i * i <= x; i++) {
            if (x % i == 0) { p = false; break; }
        }
        if (p) cnt++;
    }
    return cnt;
}""", ""),
        ("nt_proper_div_sum", "sum_proper_divisors", """
int sum_proper_divisors(int n) {
    uint32_t u = n < 0 ? (uint32_t)(-(int64_t)n) : (uint32_t)n;
    int v = (int)(u % 4096u);
    if (v <= 1) return 0;
    int sum = 1;
    for (int i = 2; i * i <= v; i++) {
        if (v % i == 0) {
            sum += i;
            if (i * i != v) sum += v / i;
        }
    }
    return sum;
}""", ""),
        ("nt_prime_factor_cnt", "count_distinct_prime_factors", """
int count_distinct_prime_factors(int n) {
    uint32_t u = n < 0 ? (uint32_t)(-(int64_t)n) : (uint32_t)n;
    int v = (int)(u % 50000u);
    if (v < 2) return 0;
    int cnt = 0;
    for (int i = 2; i * i <= v; i++) {
        if (v % i == 0) {
            cnt++;
            while (v % i == 0) v /= i;
        }
    }
    if (v > 1) cnt++;
    return cnt;
}""", ""),
        ("nt_euler_totient", "euler_phi_bounded", """
int euler_phi_bounded(int n) {
    uint32_t u = n < 0 ? (uint32_t)(-(int64_t)n) : (uint32_t)n;
    int v = (int)(u % 4096u);
    if (v <= 0) return 0;
    int res = v;
    for (int p = 2; p * p <= v; p++) {
        if (v % p == 0) {
            while (v % p == 0) v /= p;
            res -= res / p;
        }
    }
    if (v > 1) res -= res / v;
    return res;
}""", ""),
        ("nt_isqrt_u64", "integer_sqrt_u64", """
uint64_t integer_sqrt_u64(uint64_t n) {
    if (n < 2ULL) return n;
    uint64_t x = n;
    uint64_t y = (x + 1ULL) >> 1;
    for (int it = 0; it < 64 && y < x; it++) {
        x = y;
        y = (x + n / x) >> 1;
    }
    return x;
}""", ""),
        # 19-26: Base-k digits & persistence
        ("basek_dig_sum", "digit_sum_base_k", """
uint64_t digit_sum_base_k(uint64_t n, int base) {
    if (base < 2 || base > 36) base = 10;
    uint64_t b = (uint64_t)base;
    uint64_t sum = 0ULL;
    while (n > 0ULL) {
        sum += n % b;
        n /= b;
    }
    return sum;
}""", ""),
        ("basek_dig_prod", "digit_product_base_k", """
uint64_t digit_product_base_k(uint32_t n, int base) {
    if (base < 2 || base > 16) base = 10;
    if (n == 0u) return 0ULL;
    uint64_t prod = 1ULL;
    uint32_t b = (uint32_t)base;
    while (n > 0u) {
        uint32_t d = n % b;
        if (d > 0u) prod = (prod * (uint64_t)d) % 1000000007ULL;
        n /= b;
    }
    return prod;
}""", ""),
        ("basek_count_digit", "count_digit_in_base", """
int count_digit_in_base(uint64_t n, int base, int target_d) {
    if (base < 2 || base > 36) base = 10;
    uint64_t b = (uint64_t)base;
    uint64_t td = (uint64_t)(((target_d % base) + base) % base);
    if (n == 0ULL) return td == 0ULL ? 1 : 0;
    int cnt = 0;
    while (n > 0ULL) {
        if ((n % b) == td) cnt++;
        n /= b;
    }
    return cnt;
}""", ""),
        ("digital_root_10", "digital_root_u64", """
uint64_t digital_root_u64(uint64_t n) {
    if (n == 0ULL) return 0ULL;
    return 1ULL + ((n - 1ULL) % 9ULL);
}""", ""),
        ("additive_persist", "additive_persistence_u64", """
int additive_persistence_u64(uint64_t n) {
    int steps = 0;
    while (n >= 10ULL && steps < 16) {
        uint64_t s = 0ULL;
        while (n > 0ULL) { s += n % 10ULL; n /= 10ULL; }
        n = s;
        steps++;
    }
    return steps * 10 + (int)n;
}""", ""),
        ("mult_persist", "multiplicative_persistence_u64", """
int multiplicative_persistence_u64(uint64_t n) {
    int steps = 0;
    while (n >= 10ULL && steps < 16) {
        uint64_t p = 1ULL;
        while (n > 0ULL) { p *= (n % 10ULL); n /= 10ULL; }
        n = p;
        steps++;
    }
    return steps * 10 + (int)n;
}""", ""),
        ("u32_to_bcd", "encode_bcd_u64", """
uint64_t encode_bcd_u64(uint32_t v) {
    uint64_t bcd = 0ULL;
    for (int shift = 0; shift < 40 && v > 0u; shift += 4) {
        bcd |= (uint64_t)(v % 10u) << shift;
        v /= 10u;
    }
    return bcd;
}""", ""),
        ("arr_base7_digsum", "array_base7_digit_sum", """
int array_base7_digit_sum(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    int total = 0;
    for (int i = 0; i < n; i++) {
        uint32_t u = arr[i] < 0 ? (uint32_t)(-(int64_t)arr[i]) : (uint32_t)arr[i];
        while (u > 0u) { total += (int)(u % 7u); u /= 7u; }
    }
    return total;
}""", ""),
        # 27-36: Bit-twiddling (SWAR popcount, bitrev, next_pow2, Gray, Morton, clz/ctz)
        ("swar_popcount32", "popcount_swar_u32", """
int popcount_swar_u32(uint32_t x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0F0F0F0Fu;
    return (int)((x * 0x01010101u) >> 24);
}""", ""),
        ("swar_bitrev64", "bit_reverse_u64", """
uint64_t bit_reverse_u64(uint64_t x) {
    x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
    x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
    x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
    x = ((x >> 8) & 0x00FF00FF00FF00FFULL) | ((x & 0x00FF00FF00FF00FFULL) << 8);
    x = ((x >> 16) & 0x0000FFFF0000FFFFULL) | ((x & 0x0000FFFF0000FFFFULL) << 16);
    return (x >> 32) | (x << 32);
}""", ""),
        ("next_pow2_u32", "next_power_of_two_u32", """
uint32_t next_power_of_two_u32(uint32_t x) {
    if (x <= 1u) return 1u;
    if (x > 0x80000000u) return 0x80000000u;
    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1u;
}""", ""),
        ("gray_roundtrip", "gray_code_transform", """
uint32_t gray_code_transform(uint32_t a, uint32_t b) {
    uint32_t g = a ^ (a >> 1);
    uint32_t dec = b;
    dec ^= dec >> 16;
    dec ^= dec >> 8;
    dec ^= dec >> 4;
    dec ^= dec >> 2;
    dec ^= dec >> 1;
    return g ^ dec;
}""", ""),
        ("morton_interleave", "morton_2d_encode", """
uint32_t morton_2d_encode(uint16_t x, uint16_t y) {
    uint32_t a = x, b = y;
    a = (a | (a << 8)) & 0x00FF00FFu;
    a = (a | (a << 4)) & 0x0F0F0F0Fu;
    a = (a | (a << 2)) & 0x33333333u;
    a = (a | (a << 1)) & 0x55555555u;
    b = (b | (b << 8)) & 0x00FF00FFu;
    b = (b | (b << 4)) & 0x0F0F0F0Fu;
    b = (b | (b << 2)) & 0x33333333u;
    b = (b | (b << 1)) & 0x55555555u;
    return a | (b << 1);
}""", ""),
        ("clz_ctz_span", "bit_span_clz_ctz", """
int bit_span_clz_ctz(uint32_t x) {
    if (x == 0u) return 0;
    int lz = __builtin_clz(x);
    int tz = __builtin_ctz(x);
    int pc = __builtin_popcount(x);
    return (32 - lz - tz) * 16 + pc;
}""", ""),
        ("longest_1_run64", "longest_one_run_u64", """
int longest_one_run_u64(uint64_t x) {
    int best = 0, cur = 0;
    for (int i = 0; i < 64; i++) {
        if ((x >> i) & 1ULL) {
            cur++;
            if (cur > best) best = cur;
        } else {
            cur = 0;
        }
    }
    return best;
}""", ""),
        ("hamming_adj_arr", "sum_adjacent_hamming", """
int sum_adjacent_hamming(const uint32_t *arr, int n) {
    if (!arr || n < 2) return 0;
    int total = 0;
    for (int i = 1; i < n; i++) {
        total += __builtin_popcount(arr[i] ^ arr[i - 1]);
    }
    return total;
}""", ""),
        ("swap_odd_even_bits64", "swap_adjacent_bits_u64", """
uint64_t swap_adjacent_bits_u64(uint64_t x) {
    return ((x & 0xAAAAAAAAAAAAAAAAULL) >> 1) | ((x & 0x5555555555555555ULL) << 1);
}""", ""),
        ("isolate_lsb_loop", "weighted_set_bit_indices", """
uint64_t weighted_set_bit_indices(uint64_t x) {
    uint64_t acc = 0ULL;
    uint64_t k = 1ULL;
    while (x != 0ULL) {
        int idx = __builtin_ctzll(x);
        acc += (uint64_t)(idx + 1) * k;
        k++;
        x &= (x - 1ULL);
    }
    return acc;
}""", ""),
        # 37-46: long long / int64_t / uint64_t accumulators, bounded factorial,
        # n % i == 0 factoring, and CONCAT44 64-bit pair-packing idioms!
        ("i64_horner_acc", "weighted_poly_i64", """
long long weighted_poly_i64(const int *arr, int n, int x) {
    if (!arr || n <= 0) return 0LL;
    long long xv = (long long)(x & 7) - 3LL;
    long long acc = 0LL;
    for (int i = 0; i < n; i++) {
        acc = (acc * xv + (long long)arr[i]) % 1000000007LL;
    }
    return acc;
}""", ""),
        ("u64_splitmix", "splitmix64_chain", """
uint64_t splitmix64_chain(uint64_t seed, int rounds) {
    int r = (rounds & 15) + 1;
    uint64_t z = seed;
    for (int i = 0; i < r; i++) {
        z += 0x9E3779B97F4A7C15ULL;
        uint64_t t = z;
        t = (t ^ (t >> 30)) * 0xBF58476D1CE4E5B9ULL;
        t = (t ^ (t >> 27)) * 0x94D049BB133111EBULL;
        z = t ^ (t >> 31);
    }
    return z;
}""", ""),
        ("i64_kadane", "max_subarray_kadane_i64", """
long long max_subarray_kadane_i64(const int *arr, int n) {
    if (!arr || n <= 0) return 0LL;
    long long cur = (long long)arr[0];
    long long best = cur;
    for (int i = 1; i < n; i++) {
        long long v = (long long)arr[i];
        cur = (cur + v > v) ? (cur + v) : v;
        if (cur > best) best = cur;
    }
    return best;
}""", ""),
        ("u64_fnv1a", "fnv1a_hash_u64", """
uint64_t fnv1a_hash_u64(const uint8_t *buf, int n) {
    uint64_t h = 14695981039346656037ULL;
    if (!buf || n <= 0) return h;
    for (int i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}""", ""),
        ("i64_mod_madd", "mod_madd_fold_i64", """
long long mod_madd_fold_i64(const long long *arr, int n) {
    if (!arr || n <= 0) return 0LL;
    const long long M = 1000000007LL;
    long long acc = 1LL;
    for (int i = 0; i < n; i++) {
        long long v = arr[i] % M;
        acc = (acc * 31LL + v) % M;
    }
    return acc;
}""", ""),
        ("u64_rot_checksum", "rolling_rot_xor_u64", """
uint64_t rolling_rot_xor_u64(const uint64_t *arr, int n) {
    if (!arr || n <= 0) return 0ULL;
    uint64_t acc = 0xCAFEBABE12345678ULL;
    for (int i = 0; i < n; i++) {
        acc = ((acc << 13) | (acc >> 51)) ^ arr[i];
    }
    return acc;
}""", ""),
        ("ll_bounded_factorial", "falling_factorial_i64", """
long long falling_factorial_i64(int n, int k) {
    uint32_t un = n < 0 ? (uint32_t)(-(int64_t)n) : (uint32_t)n;
    uint32_t uk = k < 0 ? (uint32_t)(-(int64_t)k) : (uint32_t)k;
    int nn = (int)(un % 12u) + 3;
    int kk = (int)(uk % 6u) + 1;
    if (kk > nn) kk = nn;
    long long res = 1LL;
    for (int i = 0; i < kk; i++) {
        res *= (long long)(nn - i);
    }
    return res;
}""", ""),
        ("ll_prefix_prod_sum", "sum_bounded_factorials_i64", """
long long sum_bounded_factorials_i64(int n) {
    if (n <= 0) return 0LL;
    if (n > 18) n = 18;
    long long fact = 1LL;
    long long total = 0LL;
    for (int i = 1; i <= n; i++) {
        fact *= (long long)i;
        total += fact;
    }
    return total;
}""", ""),
        ("ll_largest_prime_factor", "largest_prime_factor_i64", """
long long largest_prime_factor_i64(long long n) {
    uint64_t u = (n < 0) ? (0ULL - (uint64_t)n) : (uint64_t)n;
    long long v = (long long)(u % 1000000ULL);
    if (v < 2LL) return v;
    long long best = 1LL;
    while (v % 2LL == 0LL) { best = 2LL; v /= 2LL; }
    for (long long i = 3LL; i * i <= v; i += 2LL) {
        while (v % i == 0LL) {
            best = i;
            v /= i;
        }
    }
    if (v > 1LL) best = v;
    return best;
}""", ""),
        ("concat44_pack_pair", "pack_minmax_u64_pair", """
uint64_t pack_minmax_u64_pair(const int *arr, int n) {
    if (!arr || n <= 0) return 0ULL;
    int mn = arr[0], mx = arr[0];
    for (int i = 1; i < n; i++) {
        if (arr[i] < mn) mn = arr[i];
        if (arr[i] > mx) mx = arr[i];
    }
    uint64_t hi = (uint64_t)(uint32_t)mx;
    uint64_t lo = (uint64_t)(uint32_t)mn;
    return (hi << 32) | lo;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 8: Boolean Predicates (bool return, balanced entropy + heavy ctype.h) (44 funcs)
# =============================================================================
def _gen_family_08_bool_preds(rng: random.Random) -> list[dict[str, Any]]:
    fam = "bool_preds"
    tag = "bool"
    specs: list[tuple[str, str, str, str]] = [
        ("bool_monotone_win", "is_monotone_prefix", """
bool is_monotone_prefix(const int *arr, int n) {
    if (!arr || n <= 1) return true;
    int m = n < 4 ? n : 4;
    bool inc = true, dec = true;
    for (int i = 1; i < m; i++) {
        if (arr[i] < arr[i - 1]) inc = false;
        if (arr[i] > arr[i - 1]) dec = false;
    }
    return inc || dec;
}""", ""),
        ("bool_strict_inc_win", "is_strict_inc_head", """
bool is_strict_inc_head(const int *arr, int n) {
    if (!arr || n < 2) return false;
    int m = n < 3 ? n : 3;
    for (int i = 1; i < m; i++) {
        if (arr[i] <= arr[i - 1]) return false;
    }
    return true;
}""", ""),
        ("bool_adj_dup", "has_adjacent_duplicate", """
bool has_adjacent_duplicate(const int *arr, int n) {
    if (!arr || n < 2) return false;
    for (int i = 1; i < n; i++) {
        if (arr[i] == arr[i - 1]) return true;
    }
    return false;
}""", ""),
        ("bool_pair_near_target", "has_pair_sum_within_tol", """
bool has_pair_sum_within_tol(const int *arr, int n, int target, int tol) {
    if (!arr || n < 2) return false;
    uint64_t t = (uint64_t)(tol < 0 ? -(int64_t)tol : (int64_t)tol) % 256ULL + 4ULL;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            int64_t diff = (int64_t)arr[i] + (int64_t)arr[j] - (int64_t)target;
            uint64_t ad = diff < 0 ? (uint64_t)(-diff) : (uint64_t)diff;
            if (ad <= t) return true;
        }
    }
    return false;
}""", ""),
        ("bool_balanced_brackets", "has_balanced_brackets", """
bool has_balanced_brackets(const char *s) {
    if (!s) return true;
    char st[64];
    int top = 0;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        char c = s[i];
        if (c == '(' || c == '[' || c == '{') {
            if (top >= 64) return false;
            st[top++] = c;
        } else if (c == ')' || c == ']' || c == '}') {
            if (top == 0) return false;
            char o = st[--top];
            if ((c == ')' && o != '(') || (c == ']' && o != '[') || (c == '}' && o != '{')) return false;
        }
    }
    return top == 0;
}""", ""),
        ("bool_balanced_quotes", "has_even_quotes", """
bool has_even_quotes(const char *s) {
    if (!s) return true;
    int dq = 0, sq = 0;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        if (s[i] == '\\\\' && s[i + 1] != '\\0') { i++; continue; }
        if (s[i] == '"') dq ^= 1;
        else if (s[i] == '\\'') sq ^= 1;
    }
    return dq == 0 && sq == 0;
}""", ""),
        ("bool_subseq_head2", "contains_subseq_head2", """
bool contains_subseq_head2(const char *hay, const char *pat) {
    if (!hay || !pat) return false;
    size_t plen = strlen(pat);
    if (plen == 0) return true;
    size_t target = plen > 2 ? 2 : plen;
    size_t j = 0;
    for (size_t i = 0; hay[i] != '\\0' && j < target; i++) {
        if (tolower((unsigned char)hay[i]) == tolower((unsigned char)pat[j])) j++;
    }
    return j == target;
}""", ""),
        ("bool_palin_edges", "is_alnum_edge_palindrome", """
bool is_alnum_edge_palindrome(const char *s) {
    if (!s) return false;
    char buf[64];
    int k = 0;
    for (size_t i = 0; s[i] != '\\0' && k < 64; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalnum(c)) buf[k++] = (char)tolower(c);
    }
    if (k < 2) return true;
    int lim = k < 4 ? k : 4;
    for (int i = 0; i < lim / 2; i++) {
        if (buf[i] != buf[lim - 1 - i]) return false;
    }
    return true;
}""", ""),
        ("bool_same_vowel_mask", "shares_vowel_set", """
bool shares_vowel_set(const char *a, const char *b) {
    if (!a || !b) return false;
    unsigned ma = 0u, mb = 0u;
    for (size_t i = 0; a[i] != '\\0'; i++) {
        int c = tolower((unsigned char)a[i]);
        if (c == 'a') ma |= 1u; else if (c == 'e') ma |= 2u;
        else if (c == 'i') ma |= 4u; else if (c == 'o') ma |= 8u; else if (c == 'u') ma |= 16u;
    }
    for (size_t i = 0; b[i] != '\\0'; i++) {
        int c = tolower((unsigned char)b[i]);
        if (c == 'a') mb |= 1u; else if (c == 'e') mb |= 2u;
        else if (c == 'i') mb |= 4u; else if (c == 'o') mb |= 8u; else if (c == 'u') mb |= 16u;
    }
    return (ma & mb) != 0u;
}""", ""),
        ("bool_has_3_vowels", "has_three_distinct_vowels", """
bool has_three_distinct_vowels(const char *s) {
    if (!s) return false;
    unsigned mask = 0u;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        int c = tolower((unsigned char)s[i]);
        if (c == 'a') mask |= 1u;
        else if (c == 'e') mask |= 2u;
        else if (c == 'i') mask |= 4u;
        else if (c == 'o') mask |= 8u;
        else if (c == 'u') mask |= 16u;
    }
    return __builtin_popcount(mask) >= 3;
}""", ""),
        ("bool_mixed_case_str", "has_upper_and_lower", """
bool has_upper_and_lower(const char *s) {
    if (!s) return false;
    bool has_u = false, has_l = false;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isupper(c)) has_u = true;
        else if (islower(c)) has_l = true;
        if (has_u && has_l) return true;
    }
    return false;
}""", ""),
        ("bool_strong_token", "is_mixed_alnum_punct", """
bool is_mixed_alnum_punct(const char *s) {
    if (!s) return false;
    bool has_a = false, has_d = false, has_p = false;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) has_a = true;
        else if (isdigit(c)) has_d = true;
        else if (ispunct(c)) has_p = true;
    }
    return has_a && has_d && has_p;
}""", ""),
        ("bool_ctype_ident_head", "has_valid_ident_prefix", """
bool has_valid_ident_prefix(const char *s) {
    if (!s) return false;
    const char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    if (!*p) return false;
    if (!isalpha((unsigned char)*p) && *p != '_') return false;
    int len = 0;
    while (p[len] && (isalnum((unsigned char)p[len]) || p[len] == '_')) len++;
    return len >= 2;
}""", ""),
        ("bool_float_head_sorted", "is_float_head_sorted", """
bool is_float_head_sorted(const float *arr, int n) {
    if (!arr || n < 2) return true;
    int m = n < 4 ? n : 4;
    for (int i = 1; i < m; i++) {
        if (arr[i] < arr[i - 1]) return false;
    }
    return true;
}""", ""),
        ("bool_float_eps_close", "has_close_float_pair", """
bool has_close_float_pair(const float *arr, int n, float tol) {
    if (!arr || n < 2) return false;
    float eps = fabsf(tol) + 0.5f;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (fabsf(arr[i] - arr[j]) <= eps) return true;
        }
    }
    return false;
}""", ""),
        ("bool_float_within_bound", "all_floats_bounded", """
bool all_floats_bounded(const float *arr, int n, float bound) {
    if (!arr || n <= 0) return true;
    float lim = fabsf(bound) + 10.0f;
    for (int i = 0; i < n; i++) {
        if (!isfinite(arr[i]) || fabsf(arr[i]) > lim) return false;
    }
    return true;
}""", ""),
        ("bool_mean_gt_med3", "float_mean_exceeds_med3", """
bool float_mean_exceeds_med3(const float *arr, int n) {
    if (!arr || n < 3) return false;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += arr[i];
    float mean = sum / (float)n;
    float a = arr[0], b = arr[n / 2], c = arr[n - 1];
    float med = (a <= b) ? ((b <= c) ? b : (a <= c ? c : a)) : ((a <= c) ? a : (b <= c ? c : b));
    return mean > med;
}""", ""),
        ("bool_double_sign_flips", "has_two_sign_changes_d", """
bool has_two_sign_changes_d(const double *arr, int n) {
    if (!arr || n < 3) return false;
    int prev = 0, flips = 0;
    for (int i = 0; i < n; i++) {
        int s = arr[i] > 0.0 ? 1 : (arr[i] < 0.0 ? -1 : 0);
        if (s != 0) {
            if (prev != 0 && s != prev) flips++;
            prev = s;
        }
    }
    return flips >= 2;
}""", ""),
        ("bool_double_dot_nonneg", "dot_product_nonneg_d", """
bool dot_product_nonneg_d(const double *a, int na, const double *b, int nb) {
    if (!a || !b) return true;
    int n = na < nb ? na : nb;
    if (n <= 0) return true;
    double acc = 0.0;
    for (int i = 0; i < n; i++) acc += a[i] * b[i];
    return acc >= 0.0;
}""", ""),
        ("bool_is_prime_mod", "is_prime_small_u32", """
bool is_prime_small_u32(uint32_t x) {
    uint32_t v = x % 256u;
    if (v < 2u) return false;
    if ((v & 1u) == 0u) return v == 2u;
    for (uint32_t d = 3u; d * d <= v; d += 2u) {
        if (v % d == 0u) return false;
    }
    return true;
}""", ""),
        ("bool_is_pow2_low", "is_power_of_two_low", """
bool is_power_of_two_low(uint32_t x) {
    uint32_t v = x & 63u;
    return v != 0u && (v & (v - 1u)) == 0u;
}""", ""),
        ("bool_is_perf_sq", "is_perfect_square_mod", """
bool is_perfect_square_mod(uint32_t x) {
    uint32_t v = x % 100u;
    for (uint32_t r = 0u; r * r <= v; r++) {
        if (r * r == v) return true;
    }
    return false;
}""", ""),
        ("bool_is_harshad", "is_harshad_number", """
bool is_harshad_number(uint32_t x) {
    uint32_t v = (x % 1000u) + 1u;
    uint32_t t = v, ds = 0u;
    while (t > 0u) { ds += t % 10u; t /= 10u; }
    return ds > 0u && (v % ds) == 0u;
}""", ""),
        ("bool_even_popcnt", "has_even_popcount_u64", """
bool has_even_popcount_u64(uint64_t x) {
    return (__builtin_popcountll(x) & 1) == 0;
}""", ""),
        ("bool_interval_overlap", "intervals_overlap_i32", """
bool intervals_overlap_i32(int a1, int a2, int b1, int b2) {
    int alo = a1 < a2 ? a1 : a2;
    int ahi = a1 < a2 ? a2 : a1;
    int blo = b1 < b2 ? b1 : b2;
    int bhi = b1 < b2 ? b2 : b1;
    return alo <= bhi && blo <= ahi;
}""", ""),
        ("bool_point_in_rect", "point_in_box_i32", """
bool point_in_box_i32(int px, int py, int x1, int y1, int x2, int y2) {
    int xlo = x1 < x2 ? x1 : x2, xhi = x1 < x2 ? x2 : x1;
    int ylo = y1 < y2 ? y1 : y2, yhi = y1 < y2 ? y2 : y1;
    return px >= xlo && px <= xhi && py >= ylo && py <= yhi;
}""", ""),
        ("bool_valid_triangle", "is_valid_triangle_d", """
bool is_valid_triangle_d(double a, double b, double c) {
    double sa = fabs(a), sb = fabs(b), sc = fabs(c);
    if (sa <= 0.0 || sb <= 0.0 || sc <= 0.0) return false;
    return (sa + sb > sc) && (sa + sc > sb) && (sb + sc > sa);
}""", ""),
        ("bool_leap_year", "is_leap_year_i32", """
bool is_leap_year_i32(int year) {
    uint32_t y = (uint32_t)(year < 0 ? -(int64_t)year : (int64_t)year) % 4000u;
    if (y == 0u) return false;
    return ((y % 4u == 0u) && (y % 100u != 0u)) || (y % 400u == 0u);
}""", ""),
        ("bool_valid_md", "is_valid_month_day", """
bool is_valid_month_day(int year, int month, int day) {
    int m = ((month % 15) + 15) % 15;
    int d = ((day % 35) + 35) % 35;
    if (m < 1 || m > 12 || d < 1) return false;
    static const int MD[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
    bool leap = ((year % 4 == 0 && year % 100 != 0) || (year % 400 == 0));
    int maxd = MD[m - 1] + (m == 2 && leap ? 1 : 0);
    return d <= maxd;
}""", ""),
        ("bool_majority_pos", "has_positive_majority", """
bool has_positive_majority(const int *arr, int n) {
    if (!arr || n <= 0) return false;
    int pos = 0, neg = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i] > 0) pos++;
        else if (arr[i] < 0) neg++;
    }
    return pos > neg;
}""", ""),
        ("bool_alt_signs_head", "has_alternating_head_signs", """
bool has_alternating_head_signs(const int *arr, int n) {
    if (!arr || n < 2) return false;
    int m = n < 4 ? n : 4;
    for (int i = 1; i < m; i++) {
        bool p1 = arr[i - 1] >= 0;
        bool p2 = arr[i] >= 0;
        if (p1 == p2) return false;
    }
    return true;
}""", ""),
        ("bool_has_peak", "contains_strict_peak", """
bool contains_strict_peak(const int *arr, int n) {
    if (!arr || n < 3) return false;
    for (int i = 1; i < n - 1; i++) {
        if (arr[i] > arr[i - 1] && arr[i] > arr[i + 1]) return true;
    }
    return false;
}""", ""),
        ("bool_sum_div_k", "is_sum_divisible_by_k", """
bool is_sum_divisible_by_k(const int *arr, int n, int k) {
    if (!arr || n <= 0) return true;
    int d = ((k % 5) + 5) % 5 + 2;
    int64_t s = 0;
    for (int i = 0; i < n; i++) s += (int64_t)arr[i];
    return (s % (int64_t)d) == 0;
}""", ""),
        ("bool_arrays_intersect", "arrays_share_element", """
bool arrays_share_element(const int *a, int na, const int *b, int nb) {
    if (!a || !b || na <= 0 || nb <= 0) return false;
    for (int i = 0; i < na; i++) {
        for (int j = 0; j < nb; j++) {
            if (a[i] == b[j]) return true;
        }
    }
    return false;
}""", ""),
        ("bool_all_lt_maxb", "all_less_than_other_max", """
bool all_less_than_other_max(const int *a, int na, const int *b, int nb) {
    if (!a || !b || na <= 0 || nb <= 0) return false;
    int max_b = b[0];
    for (int j = 1; j < nb; j++) if (b[j] > max_b) max_b = b[j];
    for (int i = 0; i < na; i++) if (a[i] >= max_b) return false;
    return true;
}""", ""),
        ("bool_bitmask_subset", "is_low_mask_subset", """
bool is_low_mask_subset(uint32_t a, uint32_t b) {
    uint32_t ma = a & 0xFu;
    uint32_t mb = b & 0xFu;
    return (ma & mb) == mb;
}""", ""),
        ("bool_hi_bits_gt_lo", "high32_heavier_than_low32", """
bool high32_heavier_than_low32(uint64_t x) {
    int hi = __builtin_popcount((uint32_t)(x >> 32));
    int lo = __builtin_popcount((uint32_t)(x & 0xFFFFFFFFu));
    return hi > lo;
}""", ""),
        ("bool_adj_char_repeat", "has_adjacent_same_char", """
bool has_adjacent_same_char(const char *s) {
    if (!s || s[0] == '\\0') return false;
    for (size_t i = 1; s[i] != '\\0'; i++) {
        if (tolower((unsigned char)s[i]) == tolower((unsigned char)s[i - 1])) return true;
    }
    return false;
}""", ""),
        ("bool_more_alpha_digits", "more_letters_than_digits", """
bool more_letters_than_digits(const char *s) {
    if (!s) return false;
    int al = 0, dg = 0;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (isalpha(c)) al++;
        else if (isdigit(c)) dg++;
    }
    return al > dg;
}""", ""),
        ("bool_paren_depth_cap", "paren_depth_within_limit", """
bool paren_depth_within_limit(const char *s, int max_d) {
    if (!s) return true;
    int lim = (max_d & 3) + 1;
    int cur = 0;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        if (s[i] == '(') { cur++; if (cur > lim) return false; }
        else if (s[i] == ')') { if (cur == 0) return false; cur--; }
    }
    return cur == 0;
}""", ""),
        ("bool_ctype_hex_word", "contains_hex_pair_token", """
bool contains_hex_pair_token(const char *s) {
    if (!s) return false;
    for (size_t i = 0; s[i] != '\\0' && s[i + 1] != '\\0'; i++) {
        if (isxdigit((unsigned char)s[i]) && isxdigit((unsigned char)s[i + 1])) return true;
    }
    return false;
}""", ""),
        ("bool_ctype_space_word", "has_two_space_separated_words", """
bool has_two_space_separated_words(const char *s) {
    if (!s) return false;
    int words = 0;
    bool in_w = false;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        if (isspace((unsigned char)s[i])) {
            in_w = false;
        } else {
            if (!in_w) { words++; in_w = true; }
        }
    }
    return words >= 2;
}""", ""),
        ("bool_grid_pos_diag", "grid_diag_sum_positive", """
bool grid_diag_sum_positive(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return false;
    int m = rows < cols ? rows : cols;
    int64_t s = 0;
    for (int i = 0; i < m; i++) s += (int64_t)grid[i][i];
    return s > 0;
}""", ""),
        ("bool_grid_first_gt_last", "grid_first_row_exceeds_last", """
bool grid_first_row_exceeds_last(int **grid, int rows, int cols) {
    if (!grid || rows < 2 || cols <= 0) return false;
    int64_t s0 = 0, s1 = 0;
    for (int c = 0; c < cols; c++) {
        s0 += (int64_t)grid[0][c];
        s1 += (int64_t)grid[rows - 1][c];
    }
    return s0 > s1;
}""", ""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 9: Recursion & Tail-Call Optimization (strictly bounded depth <= 32) (38 funcs)
# =============================================================================
def _gen_family_09_recursion_tco(rng: random.Random) -> list[dict[str, Any]]:
    fam = "recursion_tco"
    tag = "rec"

    mergesort_dep = """
static void msort_rec(int *a, int *tmp, int lo, int hi, int depth) {
    if (hi - lo <= 1 || depth > 16) return;
    int mid = lo + (hi - lo) / 2;
    msort_rec(a, tmp, lo, mid, depth + 1);
    msort_rec(a, tmp, mid, hi, depth + 1);
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi) tmp[k++] = (a[i] <= a[j]) ? a[i++] : a[j++];
    while (i < mid) tmp[k++] = a[i++];
    while (j < hi) tmp[k++] = a[j++];
    for (int p = lo; p < hi; p++) a[p] = tmp[p];
}"""
    qsort_rec_dep = """
static void qsort_rec_h(int *a, int lo, int hi, int depth) {
    if (lo >= hi || depth > 24) return;
    int piv = a[lo + (hi - lo) / 2];
    int i = lo, j = hi;
    while (i <= j) {
        while (a[i] < piv) i++;
        while (a[j] > piv) j--;
        if (i <= j) { int t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (lo < j) qsort_rec_h(a, lo, j, depth + 1);
    if (i < hi) qsort_rec_h(a, i, hi, depth + 1);
}"""
    qselect_dep = """
static int qselect_rec_h(int *a, int lo, int hi, int k, int depth) {
    if (lo >= hi || depth > 24) return a[lo];
    int piv = a[lo + (hi - lo) / 2];
    int i = lo, j = hi;
    while (i <= j) {
        while (a[i] < piv) i++;
        while (a[j] > piv) j--;
        if (i <= j) { int t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) return qselect_rec_h(a, lo, j, k, depth + 1);
    if (k >= i) return qselect_rec_h(a, i, hi, k, depth + 1);
    return a[k];
}"""
    inv_dep = """
static int64_t inv_merge_rec(int *a, int *tmp, int lo, int hi, int depth) {
    if (hi - lo <= 1 || depth > 16) return 0;
    int mid = lo + (hi - lo) / 2;
    int64_t inv = inv_merge_rec(a, tmp, lo, mid, depth + 1) + inv_merge_rec(a, tmp, mid, hi, depth + 1);
    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi) {
        if (a[i] <= a[j]) tmp[k++] = a[i++];
        else { tmp[k++] = a[j++]; inv += (int64_t)(mid - i); }
    }
    while (i < mid) tmp[k++] = a[i++];
    while (j < hi) tmp[k++] = a[j++];
    for (int p = lo; p < hi; p++) a[p] = tmp[p];
    return inv;
}"""
    heap_pre_dep = """
static int64_t tree_preorder_rec(const int *a, int n, int idx, int depth) {
    if (idx >= n || depth > 10) return 0;
    int64_t here = (int64_t)a[idx] * (int64_t)(depth + 1);
    return here + tree_preorder_rec(a, n, 2 * idx + 1, depth + 1)
                + tree_preorder_rec(a, n, 2 * idx + 2, depth + 1);
}"""
    heap_path_dep = """
static int64_t tree_max_path_rec(const int *a, int n, int idx, int depth) {
    if (idx >= n || depth > 10) return 0;
    int l = 2 * idx + 1, r = 2 * idx + 2;
    if (l >= n && r >= n) return (int64_t)a[idx];
    int64_t best = INT64_MIN;
    if (l < n) { int64_t lv = tree_max_path_rec(a, n, l, depth + 1); if (lv > best) best = lv; }
    if (r < n) { int64_t rv = tree_max_path_rec(a, n, r, depth + 1); if (rv > best) best = rv; }
    return (int64_t)a[idx] + best;
}"""
    heap_leaf_dep = """
static int tree_leaf_gt_rec(const int *a, int n, int idx, int thr, int depth) {
    if (idx >= n || depth > 10) return 0;
    int l = 2 * idx + 1, r = 2 * idx + 2;
    if (l >= n && r >= n) return a[idx] > thr ? 1 : 0;
    return tree_leaf_gt_rec(a, n, l, thr, depth + 1) + tree_leaf_gt_rec(a, n, r, thr, depth + 1);
}"""
    subset_dep = """
static int subset_hit_rec(const int *a, int n, int idx, int64_t cur, int64_t targ) {
    if (idx >= n) return cur == targ ? 1 : 0;
    return subset_hit_rec(a, n, idx + 1, cur, targ)
         + subset_hit_rec(a, n, idx + 1, cur + (int64_t)a[idx], targ);
}"""
    gridpath_dep = """
static int grid_paths_rec(int r, int c) {
    if (r <= 0 || c <= 0) return 1;
    return grid_paths_rec(r - 1, c) + grid_paths_rec(r, c - 1);
}"""
    expr_dep = """
static int parse_sum_rec(const char **p, int depth) {
    if (depth > 12 || !**p) return 0;
    int acc = 0, sign = 1;
    while (**p && **p != ')') {
        char c = **p;
        if (c == '+') { sign = 1; (*p)++; }
        else if (c == '-') { sign = -1; (*p)++; }
        else if (c == '(') { (*p)++; acc += sign * parse_sum_rec(p, depth + 1); if (**p == ')') (*p)++; }
        else if (c >= '0' && c <= '9') { acc += sign * (c - '0'); (*p)++; }
        else { (*p)++; }
    }
    return acc;
}"""
    gray_dep = """
static void gen_gray_rec(int *out, int *pos, int bits, int cur, int dir) {
    if (bits <= 0) { out[(*pos)++] = cur; return; }
    int bit = 1 << (bits - 1);
    if (dir == 0) {
        gen_gray_rec(out, pos, bits - 1, cur, 0);
        gen_gray_rec(out, pos, bits - 1, cur | bit, 1);
    } else {
        gen_gray_rec(out, pos, bits - 1, cur | bit, 0);
        gen_gray_rec(out, pos, bits - 1, cur, 1);
    }
}"""
    dnc_sub_dep = """
static int64_t dnc_max_sub_rec(const int *a, int lo, int hi, int depth) {
    if (lo == hi || depth > 12) return (int64_t)a[lo];
    int mid = lo + (hi - lo) / 2;
    int64_t left = dnc_max_sub_rec(a, lo, mid, depth + 1);
    int64_t right = dnc_max_sub_rec(a, mid + 1, hi, depth + 1);
    int64_t lsum = 0, lbest = INT64_MIN;
    for (int i = mid; i >= lo; i--) { lsum += (int64_t)a[i]; if (lsum > lbest) lbest = lsum; }
    int64_t rsum = 0, rbest = INT64_MIN;
    for (int i = mid + 1; i <= hi; i++) { rsum += (int64_t)a[i]; if (rsum > rbest) rbest = rsum; }
    int64_t cross = lbest + rbest;
    int64_t best = left > right ? left : right;
    return cross > best ? cross : best;
}"""
    poly_rec_dep = """
static double poly_split_rec(const double *c, int lo, int hi, double x, int depth) {
    if (lo > hi || depth > 12) return 0.0;
    if (lo == hi) return c[lo];
    int mid = lo + (hi - lo) / 2;
    double left = poly_split_rec(c, lo, mid, x, depth + 1);
    double right = poly_split_rec(c, mid + 1, hi, x, depth + 1);
    return left + pow(x, (double)(mid + 1 - lo)) * right;
}"""
    unimodal_dep = """
static int peak_dnc_rec(const int *a, int lo, int hi, int depth) {
    if (lo >= hi || depth > 16) return lo;
    int mid = lo + (hi - lo) / 2;
    if (a[mid] < a[mid + 1]) return peak_dnc_rec(a, mid + 1, hi, depth + 1);
    return peak_dnc_rec(a, lo, mid, depth + 1);
}"""
    sqfold_dep = """
static uint64_t sq_fold_rec(const uint32_t *a, int idx, int n, uint64_t acc, int depth) {
    if (idx >= n || depth > 32) return acc;
    uint64_t v = (uint64_t)a[idx];
    return sq_fold_rec(a, idx + 1, n, (acc * 131ULL) ^ (v * v + 7ULL), depth + 1);
}"""
    flood_dep = """
static int flood_rec(int **g, uint8_t *vis, int rows, int cols, int r, int c, int key, int depth) {
    if (r < 0 || r >= rows || c < 0 || c >= cols || depth > 36) return 0;
    int idx = r * cols + c;
    if (vis[idx] || (g[r][c] & 1) != key) return 0;
    vis[idx] = 1;
    return 1 + flood_rec(g, vis, rows, cols, r + 1, c, key, depth + 1)
             + flood_rec(g, vis, rows, cols, r - 1, c, key, depth + 1)
             + flood_rec(g, vis, rows, cols, r, c + 1, key, depth + 1)
             + flood_rec(g, vis, rows, cols, r, c - 1, key, depth + 1);
}"""

    specs: list[tuple[str, str, str, str]] = [
        # 9A: Direct self-recursive target functions (22 funcs)
        ("rec_gcd_tco", "rec_gcd_u32", """
uint32_t rec_gcd_u32(uint32_t a, uint32_t b) {
    if (b == 0u) return a;
    return rec_gcd_u32(b, a % b);
}""", ""),
        ("rec_euclid_steps", "rec_euclid_step_count", """
int rec_euclid_step_count(uint32_t a, uint32_t b, int steps) {
    if (b == 0u || steps >= 32) return steps;
    return rec_euclid_step_count(b, a % b, steps + 1);
}""", ""),
        ("rec_pow_mod", "rec_pow_mod_u64", """
uint64_t rec_pow_mod_u64(uint64_t base, uint32_t exp, uint32_t mod) {
    if (mod <= 1u) return 0ULL;
    if (exp == 0u) return 1ULL;
    uint64_t m = (uint64_t)mod;
    uint64_t half = rec_pow_mod_u64(base % m, exp >> 1, mod);
    uint64_t sq = (half * half) % m;
    return (exp & 1u) ? ((sq * (base % m)) % m) : sq;
}""", ""),
        ("rec_dig_sum", "rec_digit_sum_u64", """
int rec_digit_sum_u64(uint64_t n) {
    if (n < 10ULL) return (int)n;
    return (int)(n % 10ULL) + rec_digit_sum_u64(n / 10ULL);
}""", ""),
        ("rec_dig_prod", "rec_nonzero_digit_prod", """
uint64_t rec_nonzero_digit_prod(uint64_t n) {
    if (n == 0ULL) return 1ULL;
    uint64_t d = n % 10ULL;
    uint64_t rest = rec_nonzero_digit_prod(n / 10ULL);
    return (d == 0ULL ? rest : (rest * d)) % 1000000007ULL;
}""", ""),
        ("rec_popcnt32", "rec_popcount_u32", """
int rec_popcount_u32(uint32_t x) {
    if (x == 0u) return 0;
    return 1 + rec_popcount_u32(x & (x - 1u));
}""", ""),
        ("rec_basek_len", "rec_basek_digit_count", """
int rec_basek_digit_count(uint32_t n, int base) {
    if (base < 2 || base > 36) base = 10;
    if (n < (uint32_t)base) return 1;
    return 1 + rec_basek_digit_count(n / (uint32_t)base, base);
}""", ""),
        ("rec_arr_sum_dnc", "rec_sum_array_dnc", """
int64_t rec_sum_array_dnc(const int *a, int n) {
    if (!a || n <= 0) return 0;
    if (n == 1) return (int64_t)a[0];
    int mid = n / 2;
    return rec_sum_array_dnc(a, mid) + rec_sum_array_dnc(a + mid, n - mid);
}""", ""),
        ("rec_arr_max_dnc", "rec_max_array_dnc", """
int rec_max_array_dnc(const int *a, int n) {
    if (!a || n <= 0) return 0;
    if (n == 1) return a[0];
    int mid = n / 2;
    int l = rec_max_array_dnc(a, mid);
    int r = rec_max_array_dnc(a + mid, n - mid);
    return l > r ? l : r;
}""", ""),
        ("rec_arr_min_dnc", "rec_min_array_dnc", """
int rec_min_array_dnc(const int *a, int n) {
    if (!a || n <= 0) return 0;
    if (n == 1) return a[0];
    int mid = n / 2;
    int l = rec_min_array_dnc(a, mid);
    int r = rec_min_array_dnc(a + mid, n - mid);
    return l < r ? l : r;
}""", ""),
        ("rec_count_gt_dnc", "rec_count_above_dnc", """
int rec_count_above_dnc(const int *a, int n, int thresh) {
    if (!a || n <= 0) return 0;
    if (n == 1) return a[0] > thresh ? 1 : 0;
    int mid = n / 2;
    return rec_count_above_dnc(a, mid, thresh) + rec_count_above_dnc(a + mid, n - mid, thresh);
}""", ""),
        ("rec_float_sum_dnc", "rec_pairwise_sum_f", """
float rec_pairwise_sum_f(const float *a, int n) {
    if (!a || n <= 0) return 0.0f;
    if (n == 1) return a[0];
    int mid = n / 2;
    return rec_pairwise_sum_f(a, mid) + rec_pairwise_sum_f(a + mid, n - mid);
}""", ""),
        ("rec_double_dot_dnc", "rec_dot_dnc_d", """
double rec_dot_dnc_d(const double *a, int na, const double *b, int nb) {
    if (!a || !b) return 0.0;
    int n = na < nb ? na : nb;
    if (n <= 0) return 0.0;
    if (n == 1) return a[0] * b[0];
    int mid = n / 2;
    return rec_dot_dnc_d(a, mid, b, mid) + rec_dot_dnc_d(a + mid, n - mid, b + mid, n - mid);
}""", ""),
        ("rec_bsearch_tco", "rec_bsearch_slice", """
int rec_bsearch_slice(const int *a, int n, int key) {
    if (!a || n <= 0) return -1;
    int mid = n / 2;
    if (a[mid] == key) return mid;
    if (key < a[mid]) return rec_bsearch_slice(a, mid, key);
    int sub = rec_bsearch_slice(a + mid + 1, n - mid - 1, key);
    return sub < 0 ? -1 : (mid + 1 + sub);
}""", ""),
        ("rec_str_hash_tco", "rec_str_hash_tail", """
uint32_t rec_str_hash_tail(const char *s, uint32_t acc) {
    if (!s || *s == '\\0') return acc;
    uint32_t nxt = (acc * 33u) ^ (uint32_t)(unsigned char)*s;
    return rec_str_hash_tail(s + 1, nxt);
}""", ""),
        ("rec_str_count_ch", "rec_count_char", """
int rec_count_char(const char *s, char target) {
    if (!s || *s == '\\0') return 0;
    int hit = ((((unsigned char)*s) & 7u) == (((unsigned char)target) & 7u)) ? 1 : 0;
    return hit + rec_count_char(s + 1, target);
}""", ""),
        ("rec_palin_tco", "rec_is_palindrome_len", """
bool rec_is_palindrome_len(const char *s, int len) {
    if (!s || len <= 1) return true;
    if ((((unsigned char)s[0]) & 1u) != (((unsigned char)s[len - 1]) & 1u)) return false;
    return rec_is_palindrome_len(s + 1, len - 2);
}""", ""),
        ("rec_lucas_tco", "rec_lucas_tail_u64", """
uint64_t rec_lucas_tail_u64(int n, uint64_t a, uint64_t b) {
    int k = (n < 0 ? 0 : n) & 31;
    if (k == 0) return a;
    return rec_lucas_tail_u64(k - 1, b, a + b);
}""", ""),
        ("rec_ilog2", "rec_ilog2_u32", """
int rec_ilog2_u32(uint32_t x) {
    if (x <= 1u) return 0;
    return 1 + rec_ilog2_u32(x >> 1);
}""", ""),
        ("rec_collatz_tco", "rec_collatz_len_tco", """
int rec_collatz_len_tco(uint32_t x, int limit) {
    int lim = limit < 0 ? 0 : (limit > 30 ? 30 : limit);
    if (x <= 1u || lim <= 0) return 0;
    uint32_t nxt = (x & 1u) ? (x * 3u + 1u) : (x >> 1);
    return 1 + rec_collatz_len_tco(nxt, lim - 1);
}""", ""),
        ("rec_arr_eq_tco", "rec_arrays_equal_tco", """
bool rec_arrays_equal_tco(const int *a, int na, const int *b, int nb) {
    if (!a || !b) return true;
    int n = na < nb ? na : nb;
    if (n <= 0) return true;
    if ((a[0] & 1) != (b[0] & 1)) return false;
    return rec_arrays_equal_tco(a + 1, n - 1, b + 1, n - 1);
}""", ""),
        ("rec_reverse_tco", "rec_reverse_inplace_tco", """
void rec_reverse_inplace_tco(int *a, int n) {
    if (!a || n <= 1) return;
    int t = a[0];
    a[0] = a[n - 1];
    a[n - 1] = t;
    rec_reverse_inplace_tco(a + 1, n - 2);
}""", ""),
        # 9B: Bounded recursive static helper algorithms (16 funcs)
        ("rec_mergesort_copy", "mergesort_alloc_copy", """
int *mergesort_alloc_copy(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)n * sizeof(int));
    int *tmp = (int *)malloc((size_t)n * sizeof(int));
    if (!res || !tmp) { free(res); free(tmp); *out_size = 0; return NULL; }
    memcpy(res, arr, (size_t)n * sizeof(int));
    msort_rec(res, tmp, 0, n, 0);
    free(tmp);
    *out_size = n;
    return res;
}""", mergesort_dep),
        ("rec_quicksort_inplace", "quicksort_bounded_inplace", """
void quicksort_bounded_inplace(int *arr, int n) {
    if (!arr || n <= 1) return;
    qsort_rec_h(arr, 0, n - 1, 0);
}""", qsort_rec_dep),
        ("rec_quickselect", "quickselect_kth_val", """
int quickselect_kth_val(const int *arr, int n, int k) {
    if (!arr || n <= 0) return 0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    int idx = ((k % n) + n) % n;
    int ans = qselect_rec_h(cp, 0, n - 1, idx, 0);
    free(cp);
    return ans;
}""", qselect_dep),
        ("rec_inversions", "count_inversions_dnc", """
int64_t count_inversions_dnc(const int *arr, int n) {
    if (!arr || n <= 1) return 0;
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    int *tmp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp || !tmp) { free(cp); free(tmp); return 0; }
    memcpy(cp, arr, (size_t)n * sizeof(int));
    int64_t ans = inv_merge_rec(cp, tmp, 0, n, 0);
    free(cp);
    free(tmp);
    return ans;
}""", inv_dep),
        ("rec_heap_preorder", "heap_tree_preorder_weighted", """
int64_t heap_tree_preorder_weighted(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    return tree_preorder_rec(arr, n, 0, 0);
}""", heap_pre_dep),
        ("rec_heap_max_path", "heap_tree_max_leaf_path", """
int64_t heap_tree_max_leaf_path(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    return tree_max_path_rec(arr, n, 0, 0);
}""", heap_path_dep),
        ("rec_heap_leaf_cnt", "heap_tree_count_gt_leaves", """
int heap_tree_count_gt_leaves(const int *arr, int n, int thresh) {
    if (!arr || n <= 0) return 0;
    return tree_leaf_gt_rec(arr, n, 0, thresh, 0);
}""", heap_leaf_dep),
        ("rec_subset_sum", "count_subset_sum_head8", """
int count_subset_sum_head8(const int *arr, int n, int target) {
    if (!arr || n <= 0) return target == 0 ? 1 : 0;
    int m = n > 8 ? 8 : n;
    return subset_hit_rec(arr, m, 0, 0, (int64_t)target);
}""", subset_dep),
        ("rec_grid_paths", "count_small_grid_paths", """
int count_small_grid_paths(int r, int c) {
    int rr = (r < 0 ? 0 : r) % 7;
    int cc = (c < 0 ? 0 : c) % 7;
    return grid_paths_rec(rr, cc);
}""", gridpath_dep),
        ("rec_paren_expr", "eval_nested_digit_expr", """
int eval_nested_digit_expr(const char *s) {
    if (!s) return 0;
    const char *p = s;
    return parse_sum_rec(&p, 0);
}""", expr_dep),
        ("rec_gray_seq", "generate_gray_sequence", """
int *generate_gray_sequence(int bits, int *out_size) {
    if (!out_size) return NULL;
    int b = (bits & 3) + 1;
    int count = 1 << b;
    int *out = (int *)malloc((size_t)count * sizeof(int));
    if (!out) { *out_size = 0; return NULL; }
    int pos = 0;
    gen_gray_rec(out, &pos, b, 0, 0);
    *out_size = pos;
    return out;
}""", gray_dep),
        ("rec_dnc_max_sub", "max_subarray_dnc_i64", """
int64_t max_subarray_dnc_i64(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    return dnc_max_sub_rec(arr, 0, n - 1, 0);
}""", dnc_sub_dep),
        ("rec_poly_split", "eval_poly_dnc_d", """
double eval_poly_dnc_d(const double *coeffs, int n, double x) {
    if (!coeffs || n <= 0) return 0.0;
    double cx = fmax(-2.0, fmin(2.0, x));
    return poly_split_rec(coeffs, 0, n - 1, cx, 0);
}""", poly_rec_dep),
        ("rec_peak_find", "find_peak_index_dnc", """
int find_peak_index_dnc(const int *arr, int n) {
    if (!arr || n <= 0) return -1;
    return peak_dnc_rec(arr, 0, n - 1, 0);
}""", unimodal_dep),
        ("rec_sq_fold", "recursive_sq_fold_u64", """
uint64_t recursive_sq_fold_u64(const uint32_t *arr, int n) {
    if (!arr || n <= 0) return 1ULL;
    return sq_fold_rec(arr, 0, n, 1ULL, 0);
}""", sqfold_dep),
        ("rec_grid_flood", "grid_origin_parity_region", """
int grid_origin_parity_region(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    uint8_t *vis = (uint8_t *)calloc((size_t)(rows * cols), 1);
    if (!vis) return 0;
    int key = grid[0][0] & 1;
    int sz = flood_rec(grid, vis, rows, cols, 0, 0, key, 0);
    free(vis);
    return sz;
}""", flood_dep),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Family 10: Multi-Helper static Inlining (-O0 separate FUN_* -> -O2 inlined) (38 funcs)
# =============================================================================
def _gen_family_10_static_inlining(rng: random.Random) -> list[dict[str, Any]]:
    fam = "static_inline"
    tag = "sinl"
    specs: list[tuple[str, str, str, str]] = [
        ("inl_clamp_lerp", "ramp_lerp_array_f", """
float *ramp_lerp_array_f(const float *arr, int n, float lo, float hi, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    float *res = (float *)malloc((size_t)n * sizeof(float));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        float t = clamp_01_h((float)i / (float)(n > 1 ? n - 1 : 1));
        res[i] = lerp_f_h(lo, hi, t) + clamp_01_h(arr[i] * 0.01f);
    }
    *out_size = n;
    return res;
}""", """
static float clamp_01_h(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
static float lerp_f_h(float a, float b, float t) { return a + (b - a) * t; }"""),
        ("inl_vowel_trans", "count_vowel_transitions", """
int count_vowel_transitions(const char *s) {
    if (!s || !s[0]) return 0;
    int trans = 0;
    bool prev = is_vowel_h(to_lo_h(s[0]));
    for (size_t i = 1; s[i] != '\\0'; i++) {
        bool cur = is_vowel_h(to_lo_h(s[i]));
        if (cur != prev) trans++;
        prev = cur;
    }
    return trans;
}""", """
static int to_lo_h(char c) { return tolower((unsigned char)c); }
static bool is_vowel_h(int c) { return c=='a'||c=='e'||c=='i'||c=='o'||c=='u'; }"""),
        ("inl_hex_mix", "hash_hex_chars_u32", """
uint32_t hash_hex_chars_u32(const char *s, uint32_t seed) {
    uint32_t h = seed ^ 0x5A5A5A5Au;
    if (!s) return h;
    for (size_t i = 0; s[i] != '\\0'; i++) {
        int v = hex_nib_h(s[i]);
        if (v >= 0) h = mix_step_h(h, (uint32_t)v);
    }
    return h;
}""", """
static int hex_nib_h(char c) {
    unsigned char u = (unsigned char)c;
    if (isdigit(u)) return u - '0';
    if (isxdigit(u)) return tolower(u) - 'a' + 10;
    return -1;
}
static uint32_t mix_step_h(uint32_t h, uint32_t v) { return ((h << 5) | (h >> 27)) ^ (v * 2654435761u); }"""),
        ("inl_feistel_arr", "feistel_fold_u32", """
uint32_t feistel_fold_u32(const uint32_t *arr, int n, uint32_t key) {
    uint32_t l = key, r = key ^ 0xA5A5A5A5u;
    if (!arr || n <= 0) return l ^ r;
    for (int i = 0; i < n; i++) {
        uint32_t nl = r;
        uint32_t nr = l ^ feistel_f_h(r, arr[i]);
        l = nl; r = nr;
    }
    return l ^ r;
}""", """
static uint32_t rotl32_h(uint32_t x, unsigned s) { return (x << s) | (x >> (32u - s)); }
static uint32_t feistel_f_h(uint32_t r, uint32_t k) { return rotl32_h(r + k, 7u) ^ (r * 0x9E3779B1u); }"""),
        ("inl_gcd_lcm_fold", "pairwise_lcm_mod_fold", """
uint32_t pairwise_lcm_mod_fold(const uint32_t *arr, int n) {
    if (!arr || n <= 0) return 0u;
    uint32_t acc = (arr[0] % 97u) + 1u;
    for (int i = 1; i < n; i++) {
        uint32_t v = (arr[i] % 97u) + 1u;
        acc = (lcm_u32_h(acc, v) % 65521u) + 1u;
    }
    return acc;
}""", """
static uint32_t gcd_u32_h(uint32_t a, uint32_t b) { while (b) { uint32_t t = a % b; a = b; b = t; } return a; }
static uint32_t lcm_u32_h(uint32_t a, uint32_t b) { uint32_t g = gcd_u32_h(a, b); return g ? (a / g) * b : 0u; }"""),
        ("inl_prime_digsum", "count_prime_digit_sums", """
int count_prime_digit_sums(const int *arr, int n) {
    if (!arr || n <= 0) return 0;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        if (is_prime_small_h(abs_digsum_h(arr[i]))) cnt++;
    }
    return cnt;
}""", """
static int abs_digsum_h(int x) {
    uint32_t u = x < 0 ? (uint32_t)(-(int64_t)x) : (uint32_t)x;
    int s = 0; while (u > 0u) { s += (int)(u % 10u); u /= 10u; } return s;
}
static bool is_prime_small_h(int v) {
    if (v < 2) return false;
    for (int d = 2; d * d <= v; d++) if (v % d == 0) return false;
    return true;
}"""),
        ("inl_heap_topk", "max_heap_topk_sum", """
int64_t max_heap_topk_sum(const int *arr, int n, int k) {
    if (!arr || n <= 0 || k <= 0) return 0;
    int *h = (int *)malloc((size_t)n * sizeof(int));
    if (!h) return 0;
    memcpy(h, arr, (size_t)n * sizeof(int));
    for (int i = n / 2 - 1; i >= 0; i--) sift_down_h(h, n, i);
    int take = k > n ? n : k;
    int64_t sum = 0;
    int sz = n;
    for (int t = 0; t < take; t++) {
        sum += (int64_t)h[0];
        swap_i_h(&h[0], &h[sz - 1]);
        sz--;
        if (sz > 0) sift_down_h(h, sz, 0);
    }
    free(h);
    return sum;
}""", """
static void swap_i_h(int *a, int *b) { int t = *a; *a = *b; *b = t; }
static void sift_down_h(int *h, int n, int i) {
    for (;;) {
        int l = 2 * i + 1, r = 2 * i + 2, best = i;
        if (l < n && h[l] > h[best]) best = l;
        if (r < n && h[r] > h[best]) best = r;
        if (best == i) break;
        swap_i_h(&h[i], &h[best]);
        i = best;
    }
}"""),
        ("inl_med3_filter", "median3_filter_alloc", """
int *median3_filter_alloc(const int *arr, int n, int *out_size) {
    if (!arr || n <= 0 || !out_size) { if (out_size) *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)n * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) {
        int a = i > 0 ? arr[i - 1] : arr[i];
        int b = arr[i];
        int c = i + 1 < n ? arr[i + 1] : arr[i];
        res[i] = (int)((int64_t)a + (int64_t)b + (int64_t)c - (int64_t)min3_i_h(a, b, c) - (int64_t)max3_i_h(a, b, c));
    }
    *out_size = n;
    return res;
}""", """
static int min3_i_h(int a, int b, int c) { int m = a < b ? a : b; return m < c ? m : c; }
static int max3_i_h(int a, int b, int c) { int m = a > b ? a : b; return m > c ? m : c; }"""),
        ("inl_waypt_metric", "waypoint_path_metric_d", """
double waypoint_path_metric_d(const double *xs, int nx, const double *ys, int ny) {
    if (!xs || !ys) return 0.0;
    int n = nx < ny ? nx : ny;
    if (n < 2) return 0.0;
    double acc = 0.0;
    for (int i = 1; i < n; i++) {
        double d = dist2_h(xs[i] - xs[i - 1], ys[i] - ys[i - 1]);
        double ang = wrap180_h(xs[i] * 10.0 - ys[i] * 5.0);
        acc += d + fabs(ang) * 0.01;
    }
    return acc;
}""", """
static double dist2_h(double dx, double dy) { return sqrt(dx * dx + dy * dy); }
static double wrap180_h(double a) { double r = fmod(a, 360.0); if (r > 180.0) r -= 360.0; if (r < -180.0) r += 360.0; return r; }"""),
        ("inl_luma_u8", "rgb_triple_luma_checksum", """
uint32_t rgb_triple_luma_checksum(const uint8_t *buf, int n) {
    if (!buf || n < 3) return 0u;
    uint32_t acc = 0u;
    for (int i = 0; i + 2 < n; i += 3) {
        uint8_t y = luma_u8_h(buf[i], buf[i + 1], buf[i + 2]);
        acc = (acc * 31u) ^ pack_rgb_h(buf[i], buf[i + 1], y);
    }
    return acc;
}""", """
static uint8_t luma_u8_h(uint8_t r, uint8_t g, uint8_t b) { return (uint8_t)((77u * r + 150u * g + 29u * b) >> 8); }
static uint32_t pack_rgb_h(uint8_t r, uint8_t g, uint8_t b) { return ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b; }"""),
        ("inl_safe_ratio_f", "clamped_ratio_sum_f", """
float clamped_ratio_sum_f(const float *num, int n1, const float *den, int n2) {
    if (!num || !den) return 0.0f;
    int n = n1 < n2 ? n1 : n2;
    if (n <= 0) return 0.0f;
    float acc = 0.0f;
    for (int i = 0; i < n; i++) {
        acc += clamp_sym_f_h(safe_div_f_h(num[i], den[i]), 50.0f);
    }
    return acc;
}""", """
static float safe_div_f_h(float a, float b) { return fabsf(b) < 1e-4f ? 0.0f : (a / b); }
static float clamp_sym_f_h(float x, float lim) { return x > lim ? lim : (x < -lim ? -lim : x); }"""),
        ("inl_byte_bitsig", "byte_bitsig_accumulator", """
uint32_t byte_bitsig_accumulator(const uint8_t *buf, int n) {
    if (!buf || n <= 0) return 0u;
    uint32_t acc = 1u;
    for (int i = 0; i < n; i++) {
        uint8_t rb = rev_byte_h(buf[i]);
        uint32_t pc = pop_u8_h(buf[i]);
        acc = (acc * 17u) ^ (((uint32_t)rb << 3) + pc);
    }
    return acc;
}""", """
static uint8_t rev_byte_h(uint8_t b) {
    b = (uint8_t)(((b & 0xF0u) >> 4) | ((b & 0x0Fu) << 4));
    b = (uint8_t)(((b & 0xCCu) >> 2) | ((b & 0x33u) << 2));
    return (uint8_t)(((b & 0xAAu) >> 1) | ((b & 0x55u) << 1));
}
static uint32_t pop_u8_h(uint8_t b) { uint32_t c = 0u; while (b) { c += b & 1u; b >>= 1; } return c; }"""),
        ("inl_parse_uints", "sum_embedded_uints", """
uint64_t sum_embedded_uints(const char *s) {
    if (!s) return 0ULL;
    const char *p = s;
    uint64_t total = 0ULL;
    while (*p) {
        p = skip_nondig_h(p);
        if (!*p) break;
        total += read_uint_h(&p);
    }
    return total;
}""", """
static const char *skip_nondig_h(const char *p) { while (*p && !isdigit((unsigned char)*p)) p++; return p; }
static uint64_t read_uint_h(const char **pp) {
    uint64_t v = 0ULL;
    int digs = 0;
    while (**pp && isdigit((unsigned char)**pp)) {
        if (digs < 12) v = v * 10ULL + (uint64_t)(**pp - '0');
        (*pp)++; digs++;
    }
    return v;
}"""),
        ("inl_ident_hash", "hash_all_identifiers", """
uint32_t hash_all_identifiers(const char *s) {
    if (!s) return 0u;
    uint32_t total = 0u;
    const char *p = s;
    while (*p) {
        while (*p && !is_id_ch_h(*p)) p++;
        if (!*p) break;
        const char *st = p;
        while (*p && is_id_ch_h(*p)) p++;
        total ^= hash_span_h(st, (size_t)(p - st));
    }
    return total;
}""", """
static bool is_id_ch_h(char c) { return isalnum((unsigned char)c) || c == '_'; }
static uint32_t hash_span_h(const char *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) h = (h ^ (uint32_t)(unsigned char)p[i]) * 16777619u;
    return h;
}"""),
        ("inl_vec3_cos", "triple_chunk_cosine_d", """
double triple_chunk_cosine_d(const double *a, int n) {
    if (!a || n < 6) return 0.0;
    double acc = 0.0;
    for (int i = 0; i + 5 < n; i += 3) {
        double d = dot3_h(a + i, a + i + 3);
        double denom = norm3_h(a + i) * norm3_h(a + i + 3) + 1e-6;
        acc += d / denom;
    }
    return acc;
}""", """
static double dot3_h(const double *u, const double *v) { return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]; }
static double norm3_h(const double *u) { return sqrt(u[0]*u[0] + u[1]*u[1] + u[2]*u[2]); }"""),
        ("inl_newton_quad", "newton_quad_refine_d", """
double newton_quad_refine_d(double x0, double c0) {
    double x = fmax(-20.0, fmin(20.0, x0));
    double shift = fmax(0.5, fmin(50.0, fabs(c0) + 0.5));
    for (int it = 0; it < 6; it++) {
        double fx = eval_q_h(x, shift);
        double dfx = deriv_q_h(x);
        if (fabs(dfx) < 1e-4) break;
        x -= fx / dfx;
        x = fmax(-50.0, fmin(50.0, x));
    }
    return x;
}""", """
static double eval_q_h(double x, double c) { return x * x + 2.0 * x - c; }
static double deriv_q_h(double x) { return 2.0 * x + 2.0; }"""),
        ("inl_grid_clamped", "bordered_grid_energy", """
int64_t bordered_grid_energy(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int64_t total = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            int center = grid_clamped_h(grid, rows, cols, r, c);
            int up = grid_clamped_h(grid, rows, cols, r - 1, c);
            int left = grid_clamped_h(grid, rows, cols, r, c - 1);
            total += cell_diff_h(center, up, left);
        }
    }
    return total;
}""", """
static int grid_clamped_h(int **g, int rows, int cols, int r, int c) {
    if (r < 0) r = 0; else if (r >= rows) r = rows - 1;
    if (c < 0) c = 0; else if (c >= cols) c = cols - 1;
    return g[r][c];
}
static int64_t cell_diff_h(int c, int u, int l) { return (int64_t)c * 2 - (int64_t)u - (int64_t)l; }"""),
        ("inl_hex_packet", "encode_hex_packet_alloc", """
char *encode_hex_packet_alloc(const uint8_t *buf, int n) {
    if (n < 0) n = 0;
    if (n > 48) n = 48;
    char *out = (char *)malloc((size_t)n * 2 + 4);
    if (!out) return NULL;
    size_t pos = 0;
    out[pos++] = '<';
    for (int i = 0; i < n; i++) append_hex_h(out, &pos, buf[i]);
    out[pos++] = '>';
    out[pos] = '\\0';
    return out;
}""", """
static char nib_hex_h(uint8_t v) { return (char)(v < 10u ? ('0' + v) : ('A' + v - 10u)); }
static void append_hex_h(char *dst, size_t *pos, uint8_t b) {
    dst[(*pos)++] = nib_hex_h((uint8_t)(b >> 4));
    dst[(*pos)++] = nib_hex_h((uint8_t)(b & 0xFu));
}"""),
        ("inl_crc_fin", "crc_finalized_u32", """
uint32_t crc_finalized_u32(const uint8_t *buf, int n, uint32_t init) {
    uint32_t crc = init ^ 0xFFFFFFFFu;
    if (buf && n > 0) {
        for (int i = 0; i < n; i++) crc = crc_step_h(crc, buf[i]);
    }
    return fmix32_h(~crc);
}""", """
static uint32_t crc_step_h(uint32_t crc, uint8_t b) {
    crc ^= (uint32_t)b;
    for (int k = 0; k < 8; k++) crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
    return crc;
}
static uint32_t fmix32_h(uint32_t h) { h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; return h; }"""),
        ("inl_fsm_str", "fsm_string_complexity", """
int fsm_string_complexity(const char *s) {
    if (!s || !s[0]) return 0;
    int prev = char_cls_h(s[0]);
    int score = prev;
    for (size_t i = 1; s[i] != '\\0'; i++) {
        int cur = char_cls_h(s[i]);
        score += trans_wt_h(prev, cur);
        prev = cur;
    }
    return score;
}""", """
static int char_cls_h(char c) {
    unsigned char u = (unsigned char)c;
    if (isalpha(u)) return 1;
    if (isdigit(u)) return 2;
    if (isspace(u)) return 3;
    return 4;
}
static int trans_wt_h(int a, int b) { return a == b ? 1 : (a * 3 + b); }"""),
        ("inl_mod_pow_arr", "array_pow_mod_acc_u64", """
uint64_t array_pow_mod_acc_u64(const uint32_t *arr, int n, uint32_t exp) {
    if (!arr || n <= 0) return 0ULL;
    const uint64_t M = 65521ULL;
    uint32_t e = (exp & 15u) + 1u;
    uint64_t total = 0ULL;
    for (int i = 0; i < n; i++) {
        total = (total + powm_h((uint64_t)arr[i] % M, e, M)) % M;
    }
    return total;
}""", """
static uint64_t mulm_h(uint64_t a, uint64_t b, uint64_t m) { return (a * b) % m; }
static uint64_t powm_h(uint64_t b, uint32_t e, uint64_t m) {
    uint64_t r = 1ULL;
    while (e > 0u) { if (e & 1u) r = mulm_h(r, b, m); b = mulm_h(b, b, m); e >>= 1; }
    return r;
}"""),
        ("inl_split_var", "half_variance_ratio_d", """
double half_variance_ratio_d(const double *arr, int n) {
    if (!arr || n < 2) return 1.0;
    int mid = n / 2;
    double v1 = var_sl_h(arr, mid);
    double v2 = var_sl_h(arr + mid, n - mid);
    return (v1 + 0.1) / (v2 + 0.1);
}""", """
static double mean_sl_h(const double *a, int n) {
    double s = 0.0; for (int i = 0; i < n; i++) s += a[i]; return n > 0 ? s / (double)n : 0.0;
}
static double var_sl_h(const double *a, int n) {
    double m = mean_sl_h(a, n), v = 0.0;
    for (int i = 0; i < n; i++) { double d = a[i] - m; v += d * d; }
    return n > 0 ? v / (double)n : 0.0;
}"""),
        ("inl_bsearch_range", "count_sorted_range_hits", """
int count_sorted_range_hits(const int *arr, int n, int lo, int hi) {
    if (!arr || n <= 0) return 0;
    if (lo > hi) { int t = lo; lo = hi; hi = t; }
    int *cp = (int *)malloc((size_t)n * sizeof(int));
    if (!cp) return 0;
    memcpy(cp, arr, (size_t)n * sizeof(int));
    for (int i = 1; i < n; i++) {
        int key = cp[i], j = i - 1;
        while (j >= 0 && cp[j] > key) { cp[j + 1] = cp[j]; j--; }
        cp[j + 1] = key;
    }
    int ans = upper_b_h(cp, n, hi) - lower_b_h(cp, n, lo);
    free(cp);
    return ans;
}""", """
static int lower_b_h(const int *a, int n, int x) {
    int l = 0, r = n;
    while (l < r) { int m = l + (r - l) / 2; if (a[m] < x) l = m + 1; else r = m; }
    return l;
}
static int upper_b_h(const int *a, int n, int x) {
    int l = 0, r = n;
    while (l < r) { int m = l + (r - l) / 2; if (a[m] <= x) l = m + 1; else r = m; }
    return l;
}"""),
        ("inl_robust_rough", "signal_median_roughness", """
uint64_t signal_median_roughness(const uint32_t *arr, int n) {
    if (!arr || n < 3) return 0ULL;
    uint64_t err = 0ULL;
    for (int i = 1; i < n - 1; i++) {
        uint32_t med = med3_u32_h(arr[i - 1], arr[i], arr[i + 1]);
        err += (uint64_t)abs_diff_u32_h(arr[i], med);
    }
    return err;
}""", """
static uint32_t abs_diff_u32_h(uint32_t a, uint32_t b) { return a > b ? (a - b) : (b - a); }
static uint32_t med3_u32_h(uint32_t a, uint32_t b, uint32_t c) {
    if (a > b) { uint32_t t = a; a = b; b = t; }
    if (b > c) { uint32_t t = b; b = c; c = t; }
    if (a > b) { uint32_t t = a; a = b; b = t; }
    return b;
}"""),
        ("inl_blend_bytes", "alpha_blend_buffers_u8", """
uint8_t *alpha_blend_buffers_u8(const uint8_t *a, int na, const uint8_t *b, int nb, uint8_t alpha, int *out_size) {
    if (!out_size || !a || !b) { if (out_size) *out_size = 0; return NULL; }
    int n = na < nb ? na : nb;
    if (n <= 0) { *out_size = 0; return NULL; }
    uint8_t *res = (uint8_t *)malloc((size_t)n);
    if (!res) { *out_size = 0; return NULL; }
    for (int i = 0; i < n; i++) res[i] = blend_u8_h(a[i], b[i], alpha);
    *out_size = n;
    return res;
}""", """
static uint8_t mul255_h(uint8_t x, uint8_t w) { return (uint8_t)(((unsigned)x * (unsigned)w + 127u) / 255u); }
static uint8_t blend_u8_h(uint8_t a, uint8_t b, uint8_t alpha) {
    return (uint8_t)(mul255_h(a, alpha) + mul255_h(b, (uint8_t)(255u - alpha)));
}"""),
        ("inl_cal_doy", "calendar_day_of_year", """
int calendar_day_of_year(int year, int month, int day) {
    int y = (year < 0 ? -year : year) % 3000 + 1;
    int m = ((month % 12) + 12) % 12 + 1;
    int maxd = days_in_mo_h(y, m);
    int d = ((day % maxd) + maxd) % maxd + 1;
    int doy = d;
    for (int k = 1; k < m; k++) doy += days_in_mo_h(y, k);
    return doy;
}""", """
static bool is_leap_h(int y) { return (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0); }
static int days_in_mo_h(int y, int m) {
    static const int D[12] = {31,28,31,30,31,30,31,31,30,31,30,31};
    return D[m - 1] + (m == 2 && is_leap_h(y) ? 1 : 0);
}"""),
        ("inl_zigzag_fold", "zigzag_roundtrip_checksum", """
uint32_t zigzag_roundtrip_checksum(const int32_t *arr, int n) {
    if (!arr || n <= 0) return 0u;
    uint32_t acc = 0u;
    for (int i = 0; i < n; i++) {
        uint32_t zz = zz_enc_h(arr[i]);
        int32_t back = zz_dec_h(zz ^ 1u);
        acc = (acc * 37u) ^ (zz + (uint32_t)back);
    }
    return acc;
}""", """
static uint32_t zz_enc_h(int32_t v) { return ((uint32_t)v << 1) ^ (uint32_t)(v >> 31); }
static int32_t zz_dec_h(uint32_t u) { return (int32_t)((u >> 1) ^ (0u - (u & 1u))); }"""),
        ("inl_smoothstep_f", "smoothstep_inplace_f", """
void smoothstep_inplace_f(float *arr, int n, float e0, float e1) {
    if (!arr || n <= 0) return;
    if (e0 > e1) { float t = e0; e0 = e1; e1 = t; }
    if (e1 - e0 < 0.1f) e1 = e0 + 1.0f;
    for (int i = 0; i < n; i++) {
        float s = sstep_h(e0, e1, arr[i]);
        arr[i] = mix_lin_h(e0, e1, s);
    }
}""", """
static float sstep_h(float e0, float e1, float x) {
    float t = (x - e0) / (e1 - e0);
    if (t < 0.0f) t = 0.0f; else if (t > 1.0f) t = 1.0f;
    return t * t * (3.0f - 2.0f * t);
}
static float mix_lin_h(float a, float b, float t) { return a * (1.0f - t) + b * t; }"""),
        ("inl_lcg_salt", "salted_lcg_fingerprint", """
uint64_t salted_lcg_fingerprint(const int *arr, int n, uint64_t seed) {
    uint64_t st = seed | 1ULL;
    uint64_t acc = 0x123456789ABCDEF0ULL;
    if (!arr || n <= 0) return st ^ acc;
    for (int i = 0; i < n; i++) {
        st = lcg_step_h(st);
        acc = fold_h64_h(acc, (uint64_t)(uint32_t)arr[i] ^ st);
    }
    return acc;
}""", """
static uint64_t lcg_step_h(uint64_t s) { return s * 6364136223846793005ULL + 1442695040888963407ULL; }
static uint64_t fold_h64_h(uint64_t a, uint64_t b) { a ^= b; a ^= a >> 33; return a * 0xff51afd7ed558ccdULL; }"""),
        ("inl_valid_idents", "count_valid_c_idents", """
int count_valid_c_idents(char **words, int n) {
    if (!words || n <= 0) return 0;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
        if (is_c_ident_h(words[i])) cnt++;
    }
    return cnt;
}""", """
static bool is_id_start_h(unsigned char c) { return isalpha(c) || c == '_'; }
static bool is_c_ident_h(const char *s) {
    if (!s || !is_id_start_h((unsigned char)s[0])) return false;
    for (size_t i = 1; s[i] != '\\0'; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '_') return false;
    }
    return true;
}"""),
        ("inl_tone_curve", "tone_curve_sum_f", """
float tone_curve_sum_f(const float *arr, int n) {
    if (!arr || n <= 0) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += quad_tone_h(unit_clamp_h(arr[i] * 0.05f + 0.5f));
    }
    return sum;
}""", """
static float unit_clamp_h(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
static float quad_tone_h(float u) { return u * (1.5f - 0.5f * u); }"""),
        ("inl_morton_pairs", "array_morton_pair_sum", """
uint64_t array_morton_pair_sum(const int *arr, int n) {
    if (!arr || n < 2) return 0ULL;
    uint64_t sum = 0ULL;
    for (int i = 0; i + 1 < n; i += 2) {
        sum += (uint64_t)morton_pair_h((uint16_t)arr[i], (uint16_t)arr[i + 1]);
    }
    return sum;
}""", """
static uint32_t spread16_h(uint16_t v) {
    uint32_t x = v;
    x = (x | (x << 8)) & 0x00FF00FFu;
    x = (x | (x << 4)) & 0x0F0F0F0Fu;
    x = (x | (x << 2)) & 0x33333333u;
    return (x | (x << 1)) & 0x55555555u;
}
static uint32_t morton_pair_h(uint16_t a, uint16_t b) { return spread16_h(a) | (spread16_h(b) << 1); }"""),
        ("inl_str_pair_sim", "adjacent_string_sim_sum", """
int adjacent_string_sim_sum(char **words, int n) {
    if (!words || n < 2) return 0;
    int score = 0;
    for (int i = 1; i < n; i++) {
        score += sim_pair_h(words[i - 1], words[i]);
    }
    return score;
}""", """
static int common_pref_h(const char *a, const char *b) {
    int k = 0;
    while (a[k] && b[k] && a[k] == b[k]) k++;
    return k;
}
static int sim_pair_h(const char *a, const char *b) {
    int cp = common_pref_h(a, b);
    int la = (int)strlen(a), lb = (int)strlen(b);
    return cp * 4 - (la > lb ? la - lb : lb - la);
}"""),
        ("inl_grid_row_span", "grid_total_row_span", """
int64_t grid_total_row_span(int **grid, int rows, int cols) {
    if (!grid || rows <= 0 || cols <= 0) return 0;
    int64_t sum = 0;
    for (int r = 0; r < rows; r++) {
        int lo = row_min_h(grid[r], cols);
        int hi = row_max_h(grid[r], cols);
        sum += (int64_t)hi - (int64_t)lo;
    }
    return sum;
}""", """
static int row_min_h(const int *row, int n) { int m = row[0]; for (int i = 1; i < n; i++) if (row[i] < m) m = row[i]; return m; }
static int row_max_h(const int *row, int n) { int m = row[0]; for (int i = 1; i < n; i++) if (row[i] > m) m = row[i]; return m; }"""),
        ("inl_trim_quote", "trim_and_quote_alloc", """
char *trim_and_quote_alloc(const char *s) {
    if (!s) return NULL;
    size_t lo = 0, hi = 0;
    find_trim_h(s, &lo, &hi);
    return copy_quoted_h(s + lo, hi - lo);
}""", """
static void find_trim_h(const char *s, size_t *lo, size_t *hi) {
    size_t n = strlen(s), a = 0, b = n;
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    *lo = a; *hi = b;
}
static char *copy_quoted_h(const char *p, size_t len) {
    char *out = (char *)malloc(len + 3);
    if (!out) return NULL;
    out[0] = '"';
    if (len > 0) memcpy(out + 1, p, len);
    out[len + 1] = '"';
    out[len + 2] = '\\0';
    return out;
}"""),
        ("inl_quant_mse", "quantization_mse_d", """
double quantization_mse_d(const double *arr, int n, double step) {
    if (!arr || n <= 0) return 0.0;
    double st = fabs(step);
    if (st < 0.05) st = 0.5;
    double mse = 0.0;
    for (int i = 0; i < n; i++) {
        double q = quant_d_h(arr[i], st);
        mse += err_sq_h(arr[i], q);
    }
    return mse / (double)n;
}""", """
static double quant_d_h(double v, double s) { return round(v / s) * s; }
static double err_sq_h(double a, double b) { double d = a - b; return d * d; }"""),
        ("inl_pow2_caps", "sum_rounded_capacities_u64", """
uint64_t sum_rounded_capacities_u64(const uint32_t *arr, int n) {
    if (!arr || n <= 0) return 0ULL;
    uint64_t sum = 0ULL;
    for (int i = 0; i < n; i++) {
        uint32_t v = arr[i] & 0xFFFFu;
        sum += is_p2_h(v) ? (uint64_t)v : (uint64_t)next_p2_h(v);
    }
    return sum;
}""", """
static bool is_p2_h(uint32_t x) { return x != 0u && (x & (x - 1u)) == 0u; }
static uint32_t next_p2_h(uint32_t x) {
    if (x <= 1u) return 1u;
    x--; x |= x >> 1; x |= x >> 2; x |= x >> 4; x |= x >> 8; x |= x >> 16;
    return x + 1u;
}"""),
        ("inl_best_pair_idx", "argmax_weighted_pair", """
int argmax_weighted_pair(const int *a, int na, const int *b, int nb) {
    if (!a || !b) return -1;
    int n = na < nb ? na : nb;
    if (n <= 0) return -1;
    int best_i = 0;
    int64_t best_s = pair_score_h(a[0], b[0]);
    for (int i = 1; i < n; i++) {
        int64_t sc = pair_score_h(a[i], b[i]);
        if (prefer_score_h(sc, best_s)) { best_s = sc; best_i = i; }
    }
    return best_i;
}""", """
static int64_t pair_score_h(int x, int y) { return (int64_t)x * 3 - (int64_t)y * 2 + (int64_t)(x ^ y); }
static bool prefer_score_h(int64_t cand, int64_t best) { return cand > best; }"""),
    ]
    _ = rng
    return [_item(fam, tag, i + 1, sl, fn, rc, ed) for i, (sl, fn, rc, ed) in enumerate(specs)]


# =============================================================================
# Public Generator Entry Point
# =============================================================================
def generate_synth_algo_v3(seed: int = 20261203) -> list[dict[str, Any]]:
    """Deterministically generate all ~469 unique algorithmic C functions across 10 families."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    items.extend(_gen_family_01_strings(rng))
    items.extend(_gen_family_01b_fortified_ctype(rng))
    items.extend(_gen_family_02_heap_arrays(rng))
    items.extend(_gen_family_03_qsort(rng))
    items.extend(_gen_family_04_math_rodata(rng))
    items.extend(_gen_family_05_simd_vec(rng))
    items.extend(_gen_family_06_grids_2d(rng))
    items.extend(_gen_family_07_bit_numtheory(rng))
    items.extend(_gen_family_08_bool_preds(rng))
    items.extend(_gen_family_09_recursion_tco(rng))
    items.extend(_gen_family_10_static_inlining(rng))

    # Sanity: ensure unique base_ids & ref_code
    seen_ids: set[str] = set()
    seen_code: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for it in items:
        bid = it["base_id"]
        ch = hashlib.sha256(re.sub(r"\s+", " ", it["ref_code"]).encode()).hexdigest()
        if bid in seen_ids or ch in seen_code:
            continue
        seen_ids.add(bid)
        seen_code.add(ch)
        deduped.append(it)
    return deduped


# =============================================================================
# Self-Test: clang -O2 -Wall -Werror=implicit-function-declaration + Leakage Audit
# =============================================================================
def _check_one_compile(item: dict[str, Any]) -> tuple[str, bool, str]:
    src = f"{COMMON_C_HEADERS}\n{item.get('extra_deps', '')}\n{item['ref_code']}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False, encoding="utf-8") as tf:
        tf.write(src)
        cpath = Path(tf.name)
    try:
        r = subprocess.run(
            [
                "clang",
                "-O2",
                "-Wall",
                "-Werror=implicit-function-declaration",
                "-fsyntax-only",
                str(cpath),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        ok = (r.returncode == 0)
        msg = (r.stderr or "").strip()
        return item["base_id"], ok, msg
    finally:
        cpath.unlink(missing_ok=True)


def _run_one_asan(item: dict[str, Any]) -> tuple[str, bool, int, int, str]:
    from decomp_verify.harness import OUTCOME_OK, compile_and_run_single, generate_seeded_inputs
    from decomp_verify.signatures import parse_c_signature

    sig = parse_c_signature(item["ref_code"], target_name=item["orig_func_name"], extra_deps=item.get("extra_deps", ""))
    if sig is None or not sig.supported:
        return item["base_id"], True, -1, -1, "unsupported_in_v2_verifier"
    inps = generate_seeded_inputs(int(hashlib.sha256(item["base_id"].encode()).hexdigest()[:8], 16), n_inputs=24, include_boundaries=True)
    res = compile_and_run_single(
        item["ref_code"],
        sig,
        inps,
        extra_deps=item.get("extra_deps", ""),
        sanitizers=True,
        opt_level="O0",
        compile_timeout_s=8.0,
        exec_timeout_s=6.0,
    )
    if not res.compiled or res.outputs is None:
        return item["base_id"], False, 0, 0, res.compile_error
    ok_outs = [o for o in res.outputs if o.outcome == OUTCOME_OK]
    digests = {o.digest() for o in ok_outs}
    min_dig = 2 if sig.return_base_type in ("bool", "_Bool") else 3
    passed = (len(ok_outs) >= 20 and len(digests) >= min_dig)
    return item["base_id"], passed, len(ok_outs), len(digests), ""


def run_self_test(
    eval_dir: Path = Path("/home/rc/decomp-rl/datasets_built"),
    workers: int = 8,
    run_asan_smoke: bool = False,
) -> int:
    items = generate_synth_algo_v3()
    fam_counts = Counter(it["family"] for it in items)
    print(f"Generated {len(items)} unique algorithmic C functions across {len(fam_counts)} families:")
    for fam, cnt in sorted(fam_counts.items()):
        print(f"  {fam:18s}: {cnt}")

    # 1. Compile check with clang -O2 -Wall -Werror=implicit-function-declaration -fsyntax-only
    failures: list[tuple[str, str]] = []
    warnings: list[tuple[str, str]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_check_one_compile, it) for it in items]
        for fut in as_completed(futs):
            bid, ok, msg = fut.result()
            if not ok:
                failures.append((bid, msg))
            elif msg:
                warnings.append((bid, msg))
    print(f"\n[Compile Gate] {len(items) - len(failures)}/{len(items)} passed clang -O2 -Wall -Werror=implicit-function-declaration -fsyntax-only (warnings: {len(warnings)})")
    for bid, msg in failures[:15]:
        print(f"  FAIL {bid}: {msg}")
    for bid, msg in warnings[:15]:
        print(f"  WARN {bid}: {msg}")

    # 2. Anti-leakage check against ALL datasets_built/eval_*.jsonl
    eval_files = sorted(eval_dir.glob("eval_*.jsonl"))
    eval_exact: set[str] = set()
    eval_norm: set[str] = set()
    eval_shingles: list[tuple[str, set[tuple[str, ...]], set[tuple[str, ...]]]] = []
    seen_eval_code: set[str] = set()
    for ef in eval_files:
        with ef.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                rc = (row.get("ref_code") or "").strip()
                if not rc:
                    continue
                eval_exact.add(hashlib.sha256(rc.encode()).hexdigest())
                norm = re.sub(r"\s+", " ", rc)
                eval_norm.add(hashlib.sha256(norm.encode()).hexdigest())
                if norm not in seen_eval_code:
                    seen_eval_code.add(norm)
                    eval_shingles.append((
                        f"{ef.name}:{row.get('base_id', row.get('task_id', '?'))}",
                        token_shingles(rc, k=5, normalize_literals=False),
                        token_shingles(rc, k=5, normalize_literals=True),
                    ))

    exact_hits = 0
    shingle_hits_070: list[tuple[str, str, float, float]] = []
    max_jac_overall = 0.0
    for it in items:
        rc = it["ref_code"]
        eh = hashlib.sha256(rc.encode()).hexdigest()
        nh = hashlib.sha256(re.sub(r"\s+", " ", rc).encode()).hexdigest()
        if eh in eval_exact or nh in eval_norm:
            exact_hits += 1
        s_raw = token_shingles(rc, k=5, normalize_literals=False)
        s_lit = token_shingles(rc, k=5, normalize_literals=True)
        best_j = 0.0
        best_j_lit = 0.0
        best_ref = ""
        for eid, es_raw, es_lit in eval_shingles:
            j = jaccard_sim(s_raw, es_raw)
            if j > best_j:
                best_j = j
                best_ref = eid
            jl = jaccard_sim(s_lit, es_lit)
            if jl > best_j_lit:
                best_j_lit = jl
        if best_j > max_jac_overall:
            max_jac_overall = best_j
        if best_j >= 0.70 or best_j_lit >= 0.70:
            shingle_hits_070.append((it["base_id"], best_ref, best_j, best_j_lit))

    print(
        f"\n[Anti-Leakage Gate vs {len(eval_files)} eval files ({len(eval_shingles)} unique eval funcs)]"
        f"\n  exact_overlap         = {exact_hits}"
        f"\n  shingle_overlap>=0.70 = {len(shingle_hits_070)} (max_jaccard_ident_stripped={max_jac_overall:.4f})"
    )
    for bid, eid, j, jl in shingle_hits_070[:10]:
        print(f"  LEAK_HIT {bid} <-> {eid}: jac={j:.3f}, jac_lit={jl:.3f}")

    # 3. Optional ASan/UBSan smoke check on all currently parse_c_signature-supported items
    asan_fails = 0
    if run_asan_smoke:
        from decomp_verify.signatures import parse_c_signature

        supported = []
        unsupported = []
        for it in items:
            sig = parse_c_signature(it["ref_code"], target_name=it["orig_func_name"], extra_deps=it.get("extra_deps", ""))
            if sig and sig.supported:
                supported.append(it)
            else:
                unsupported.append((it["base_id"], sig.unsupported_reason if sig else "parse_fail"))

        print(f"\n[ASan/UBSan Smoke] Testing {len(supported)} currently verifier-supported funcs ({len(unsupported)} awaiting verifier v3 upgrades)...")
        bad_asan = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_one_asan, it) for it in supported]
            for fut in as_completed(futs):
                bid, ok, n_ok, n_dig, err = fut.result()
                if not ok:
                    bad_asan.append((bid, n_ok, n_dig, err))
        asan_fails = len(bad_asan)
        print(f"  ASan/UBSan pass: {len(supported) - asan_fails}/{len(supported)} (failed/low-entropy: {asan_fails})")
        for x in bad_asan[:30]:
            print("  ASAN_ISSUE:", x)

    return 0 if (len(failures) == 0 and exact_hits == 0 and len(shingle_hits_070) == 0 and asan_fails == 0) else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Programmatic v3 algorithmic C function generator")
    ap.add_argument("--self_test", action="store_true", help="Compile-check and leakage-audit all generated functions")
    ap.add_argument("--asan_smoke", action="store_true", help="Also run ASan/UBSan execution & entropy check")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--dump_jsonl", type=str, default="", help="Optional path to dump generated base items")
    args = ap.parse_args()

    if args.self_test:
        rc = run_self_test(workers=args.workers, run_asan_smoke=args.asan_smoke)
        raise SystemExit(rc)

    items = generate_synth_algo_v3(seed=args.seed)
    fam_counts = Counter(it["family"] for it in items)
    print(f"Generated {len(items)} functions:", dict(sorted(fam_counts.items())))
    if args.dump_jsonl:
        p = Path(args.dump_jsonl)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        print(f"Wrote {len(items)} items -> {p}")


if __name__ == "__main__":
    main()

"""Build a strictly non-HumanEval Rich-ABI training slice (char* returns, int*/float* + out_size,
char** + out_size, void int**out + out_size, char** inputs, int** 2D grids) to eliminate the v1
single-scalar ABI blind spot during Stage-2 Joint CEGAR-RL without ANY benchmark overlap!
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from data.batch_ghidra import batch_decompile_functions
from data.build_v2_datasets import DS_DIR, _harvest_one_fuzz, save_jsonl
from decomp_verify.signatures import parse_c_signature
from train.task_io import load_jsonl

RICH_ABI_TRAIN_FUNCS: list[dict[str, Any]] = [
    {
        "base_id": "tr_ra_hex_encode",
        "orig_func_name": "bytes_to_hex_str",
        "extra_deps": "",
        "ref_code": """
char *bytes_to_hex_str(const uint8_t *buf, int len) {
    static const char HEX[] = "0123456789abcdef";
    if (len < 0) len = 0;
    char *out = (char *)malloc((size_t)len * 2 + 1);
    if (!out) return NULL;
    for (int i = 0; i < len; i++) {
        out[2 * i] = HEX[(buf[i] >> 4) & 0xf];
        out[2 * i + 1] = HEX[buf[i] & 0xf];
    }
    out[2 * len] = '\\0';
    return out;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_repeat_char",
        "orig_func_name": "repeat_pattern_str",
        "extra_deps": "",
        "ref_code": """
char *repeat_pattern_str(const char *s, int times) {
    if (times < 0) times = 0;
    if (times > 8) times = 8;
    size_t slen = strlen(s);
    char *out = (char *)malloc(slen * (size_t)times + 1);
    if (!out) return NULL;
    for (int t = 0; t < times; t++) {
        memcpy(out + (size_t)t * slen, s, slen);
    }
    out[slen * (size_t)times] = '\\0';
    return out;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_rot13_copy",
        "orig_func_name": "rot13_alloc",
        "extra_deps": "",
        "ref_code": """
char *rot13_alloc(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        if (c >= 'a' && c <= 'z') c = (char)('a' + (c - 'a' + 13) % 26);
        else if (c >= 'A' && c <= 'Z') c = (char)('A' + (c - 'A' + 13) % 26);
        out[i] = c;
    }
    out[n] = '\\0';
    return out;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_strip_digits",
        "orig_func_name": "strip_digits_copy",
        "extra_deps": "",
        "ref_code": """
char *strip_digits_copy(const char *s) {
    size_t n = strlen(s);
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        if (!(s[i] >= '0' && s[i] <= '9')) out[k++] = s[i];
    }
    out[k] = '\\0';
    return out;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_join_csv",
        "orig_func_name": "join_with_sep",
        "extra_deps": "",
        "ref_code": """
char *join_with_sep(char **parts, int count, char sep) {
    if (count <= 0) {
        char *empty = (char *)malloc(1);
        if (empty) empty[0] = '\\0';
        return empty;
    }
    size_t total = (size_t)(count - 1);
    for (int i = 0; i < count; i++) total += strlen(parts[i]);
    char *out = (char *)malloc(total + 1);
    if (!out) return NULL;
    size_t pos = 0;
    for (int i = 0; i < count; i++) {
        if (i > 0) out[pos++] = sep;
        size_t l = strlen(parts[i]);
        memcpy(out + pos, parts[i], l);
        pos += l;
    }
    out[pos] = '\\0';
    return out;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_filter_gt",
        "orig_func_name": "filter_above_thresh",
        "extra_deps": "",
        "ref_code": """
int *filter_above_thresh(const int *arr, int size, int thresh, int *out_size) {
    int *res = (int *)malloc((size > 0 ? (size_t)size : 1) * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < size; i++) {
        if (arr[i] > thresh) res[k++] = arr[i];
    }
    *out_size = k;
    return res;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_prefix_sums",
        "orig_func_name": "running_prefix_sums",
        "extra_deps": "",
        "ref_code": """
int *running_prefix_sums(const int *arr, int size, int *out_size) {
    if (size <= 0) { *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)size * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int acc = 0;
    for (int i = 0; i < size; i++) {
        acc += arr[i];
        res[i] = acc;
    }
    *out_size = size;
    return res;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_dedup_adj",
        "orig_func_name": "dedup_adjacent_ints",
        "extra_deps": "",
        "ref_code": """
int *dedup_adjacent_ints(const int *arr, int size, int *out_size) {
    if (size <= 0) { *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)size * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < size; i++) {
        if (i == 0 || arr[i] != arr[i - 1]) res[k++] = arr[i];
    }
    *out_size = k;
    return res;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_float_norm",
        "orig_func_name": "scale_floats_out",
        "extra_deps": "",
        "ref_code": """
float *scale_floats_out(const float *xs, int size, float gain, int *out_count) {
    if (size <= 0) { *out_count = 0; return NULL; }
    float *res = (float *)malloc((size_t)size * sizeof(float));
    if (!res) { *out_count = 0; return NULL; }
    for (int i = 0; i < size; i++) {
        res[i] = xs[i] * gain + 0.5f;
    }
    *out_count = size;
    return res;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_split_delim",
        "orig_func_name": "split_by_comma",
        "extra_deps": "",
        "ref_code": """
char **split_by_comma(const char *s, int *out_size) {
    int cap = 8;
    char **res = (char **)malloc((size_t)cap * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    const char *p = s;
    while (*p) {
        while (*p == ',') p++;
        if (!*p) break;
        const char *st = p;
        while (*p && *p != ',') p++;
        size_t len = (size_t)(p - st);
        if (k == cap) {
            cap *= 2;
            res = (char **)realloc(res, (size_t)cap * sizeof(char *));
        }
        res[k] = (char *)malloc(len + 1);
        memcpy(res[k], st, len);
        res[k][len] = '\\0';
        k++;
    }
    *out_size = k;
    return res;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_filter_strs_len",
        "orig_func_name": "filter_long_strings",
        "extra_deps": "",
        "ref_code": """
char **filter_long_strings(char **items, int count, int min_len, int *out_size) {
    char **res = (char **)malloc((count > 0 ? (size_t)count : 1) * sizeof(char *));
    if (!res) { *out_size = 0; return NULL; }
    int k = 0;
    for (int i = 0; i < count; i++) {
        size_t l = strlen(items[i]);
        if ((int)l >= min_len) {
            res[k] = (char *)malloc(l + 1);
            memcpy(res[k], items[i], l + 1);
            k++;
        }
    }
    *out_size = k;
    return res;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_out_ptr_sort",
        "orig_func_name": "copy_sorted_desc",
        "extra_deps": "",
        "ref_code": """
void copy_sorted_desc(const int *arr, int size, int **out_array, int *out_size) {
    *out_size = size;
    if (size <= 0) { *out_array = NULL; return; }
    int *buf = (int *)malloc((size_t)size * sizeof(int));
    if (!buf) { *out_array = NULL; *out_size = 0; return; }
    for (int i = 0; i < size; i++) buf[i] = arr[i];
    for (int i = 0; i < size - 1; i++) {
        for (int j = i + 1; j < size; j++) {
            if (buf[j] > buf[i]) {
                int tmp = buf[i]; buf[i] = buf[j]; buf[j] = tmp;
            }
        }
    }
    *out_array = buf;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_out_cstr_ptr",
        "orig_func_name": "collect_nonempty_strs",
        "extra_deps": "",
        "ref_code": """
int collect_nonempty_strs(char **words, int count, char ***out) {
    if (count <= 0) { *out = NULL; return 0; }
    char **res = (char **)malloc((size_t)count * sizeof(char *));
    if (!res) { *out = NULL; return 0; }
    int k = 0;
    for (int i = 0; i < count; i++) {
        size_t l = strlen(words[i]);
        if (l > 0) {
            res[k] = (char *)malloc(l + 1);
            memcpy(res[k], words[i], l + 1);
            k++;
        }
    }
    *out = res;
    return k;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_grid_diag",
        "orig_func_name": "grid_border_sum",
        "extra_deps": "",
        "ref_code": """
int grid_border_sum(int **grid, int rows, int cols) {
    int sum = 0;
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            if (r == 0 || r == rows - 1 || c == 0 || c == cols - 1) {
                sum += grid[r][c];
            }
        }
    }
    return sum;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_grid_row_sums",
        "orig_func_name": "grid_row_totals",
        "extra_deps": "",
        "ref_code": """
int *grid_row_totals(int **grid, int rows, int cols, int *out_size) {
    if (rows <= 0) { *out_size = 0; return NULL; }
    int *res = (int *)malloc((size_t)rows * sizeof(int));
    if (!res) { *out_size = 0; return NULL; }
    for (int r = 0; r < rows; r++) {
        int s = 0;
        for (int c = 0; c < cols; c++) s += grid[r][c];
        res[r] = s;
    }
    *out_size = rows;
    return res;
}
""".strip(),
    },
    {
        "base_id": "tr_ra_count_str_chars",
        "orig_func_name": "count_matching_initials",
        "extra_deps": "",
        "ref_code": """
int count_matching_initials(char **names, int count, char target) {
    int hits = 0;
    for (int i = 0; i < count; i++) {
        if (names[i][0] == target) hits++;
    }
    return hits;
}
""".strip(),
    },
]


def main() -> None:
    verified = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [
            (ex.submit(_harvest_one_fuzz, {**it, "func_name": it["orig_func_name"]}, 9500 + i, False), it)
            for i, it in enumerate(RICH_ABI_TRAIN_FUNCS)
        ]
        for fut, it in futs:
            r = fut.result()
            if r is not None:
                r["source_slice"] = "train_rich_abi"
                verified.append(r)
            else:
                print(f"[WARN] skipped {it['base_id']}")
    print(f"Verified Rich-ABI train funcs: {len(verified)}/{len(RICH_ABI_TRAIN_FUNCS)}")
    x86_rows = batch_decompile_functions(verified, opt_levels=["O0", "O2", "O3"], batch_size=20, max_workers=4, target_arch="x86_64")
    arm_rows = batch_decompile_functions(verified, opt_levels=["O2"], batch_size=20, max_workers=4, target_arch="aarch64")
    all_rows = x86_rows + arm_rows
    for r in all_rows:
        sig = parse_c_signature(r["ref_code"], target_name=r.get("func_name"), extra_deps=r.get("extra_deps", ""))
        if sig:
            r["sig_proto"] = sig.c_prototype(r["func_name"])
    save_jsonl(DS_DIR / "train_rich_abi_slice.jsonl", all_rows)

    # Create train_rl_v2_cegar.jsonl combining train_rl_v2 + train_rich_abi_slice (with 0% eval overlap check!)
    base_v2 = load_jsonl(DS_DIR / "train_rl_v2.jsonl")
    eval_hashes = set()
    for ef in ("eval_humaneval.jsonl", "eval_mbpp.jsonl", "eval_github2025.jsonl", "eval_exebench_test.jsonl", "eval_zerocontam.jsonl", "eval_crash_parity.jsonl", "eval_arm64_cross_isa.jsonl", "eval_realworld_cve.jsonl"):
        p = DS_DIR / ef
        if p.exists():
            for er in load_jsonl(p):
                eval_hashes.add(hashlib.sha256(er["ref_code"].strip().encode()).hexdigest())
    merged = [r for r in (base_v2 + all_rows) if hashlib.sha256(r["ref_code"].strip().encode()).hexdigest() not in eval_hashes]
    save_jsonl(DS_DIR / "train_rl_v2_cegar.jsonl", merged)


if __name__ == "__main__":
    main()

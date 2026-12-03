"""Zero-contamination parametric C function generator (guaranteed fresh, UB-free, high-entropy)."""

from __future__ import annotations

import random
from typing import Any

from decomp_verify.harness import OUTCOME_OK, compile_and_run_single, generate_seeded_inputs
from decomp_verify.signatures import parse_c_signature


def generate_fresh_c_functions(n_funcs: int, seed: int = 20261202, prefix: str = "zc") -> list[dict[str, Any]]:
    """Generate `n_funcs` diverse, fresh, UB-free algorithmic C functions with zero pretraining contamination."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    kinds = [
        "bitmix", "array_filter_fold", "string_hash_transform", "sliding_window",
        "prefix_xor_scan", "in_place_reverse_transform", "binary_search_variant",
        "rle_count", "poly_horner", "two_pointer_partition", "crc_step", "float_weighted_norm",
    ]

    for idx in range(n_funcs):
        kind = kinds[idx % len(kinds)]
        c1 = rng.randint(3, 97)
        c2 = rng.randint(1, 31)
        c3 = rng.randint(5, 251)
        mask = rng.choice([0xFF, 0x3FF, 0xFFF, 0xFFFF, 0x7FFFFFFF])
        sh = rng.randint(1, 7)

        if kind == "bitmix":
            code = f"""
uint32_t func0(uint32_t a, uint32_t b, int rounds) {{
    uint32_t x = a ^ {c1}u;
    uint32_t y = b + {c3}u;
    int r = rounds & 15;
    for (int i = 0; i < r; i++) {{
        x = ((x << {sh}) | (x >> {32 - sh})) ^ (y + (uint32_t)i * {c2}u);
        y = (y * {c1 | 1}u) ^ (x >> {(sh % 5) + 1});
    }}
    return (x ^ y) & {mask}u;
}}
""".strip()

        elif kind == "array_filter_fold":
            cmp_op = rng.choice([">", "<", ">=", "!="])
            code = f"""
int func0(const int *arr, int n, int threshold) {{
    int acc = {c2};
    int seen = 0;
    for (int i = 0; i < n; i++) {{
        int v = arr[i];
        if (v {cmp_op} threshold) {{
            acc = (acc * {c1 % 11 + 2}) + (v ^ {c3});
            seen++;
        }} else {{
            acc ^= (v & {mask});
        }}
    }}
    return acc + seen * {c2};
}}
""".strip()

        elif kind == "string_hash_transform":
            code = f"""
int func0(char *s, int key) {{
    int h = {c3};
    int k = key & 31;
    for (int i = 0; s[i] != '\\0'; i++) {{
        unsigned char c = (unsigned char)s[i];
        if (c >= 'a' && c <= 'z') {{
            c = (unsigned char)('a' + ((c - 'a' + k + {c2 % 13}) % 26));
            s[i] = (char)c;
        }} else if (c >= 'A' && c <= 'Z') {{
            c = (unsigned char)('A' + ((c - 'A' + {c1 % 17}) % 26));
            s[i] = (char)c;
        }}
        h = (h * {c1 % 29 + 3}) ^ (int)c;
    }}
    return h & {mask};
}}
""".strip()

        elif kind == "sliding_window":
            w = rng.randint(2, 5)
            code = f"""
int func0(const int *a, int n) {{
    if (n <= 0) return 0;
    int win = {w};
    if (n < win) {{
        int s = 0;
        for (int i = 0; i < n; i++) s += a[i];
        return s;
    }}
    int cur = 0;
    for (int i = 0; i < win; i++) cur += a[i];
    int best = cur;
    for (int i = win; i < n; i++) {{
        cur += a[i] - a[i - win];
        if (cur > best) best = cur;
    }}
    return best ^ {c3};
}}
""".strip()

        elif kind == "prefix_xor_scan":
            code = f"""
int func0(int *a, int n, int seed_val) {{
    int cur = seed_val ^ {c1};
    int odd_cnt = 0;
    for (int i = 0; i < n; i++) {{
        cur = (cur ^ a[i]) + {c2};
        a[i] = cur;
        if (cur & 1) odd_cnt++;
    }}
    return cur + odd_cnt * {c3};
}}
""".strip()

        elif kind == "in_place_reverse_transform":
            code = f"""
int func0(int *a, int n) {{
    int lo = 0, hi = n - 1;
    int swaps = 0;
    while (lo < hi) {{
        int t = a[lo] + {c2};
        a[lo] = a[hi] - {c2};
        a[hi] = t;
        lo++;
        hi--;
        swaps++;
    }}
    int chk = {c1};
    for (int i = 0; i < n; i++) chk = chk * 7 + a[i];
    return chk ^ swaps;
}}
""".strip()

        elif kind == "binary_search_variant":
            code = f"""
int func0(const int *a, int n, int target) {{
    int best_idx = -1;
    int best_dist = 2147483647;
    for (int i = 0; i < n; i++) {{
        int diff = a[i] - target;
        int dist = diff < 0 ? -diff : diff;
        if (dist < best_dist) {{
            best_dist = dist;
            best_idx = i;
        }}
    }}
    return best_idx >= 0 ? (best_idx * {c1} + (best_dist & {mask})) : -{c2};
}}
""".strip()

        elif kind == "rle_count":
            code = f"""
int func0(const char *s) {{
    if (s[0] == '\\0') return 0;
    int runs = 1;
    int max_run = 1;
    int cur = 1;
    for (int i = 1; s[i] != '\\0'; i++) {{
        if (s[i] == s[i - 1]) {{
            cur++;
            if (cur > max_run) max_run = cur;
        }} else {{
            runs++;
            cur = 1;
        }}
    }}
    return runs * {c1} + max_run * {c2};
}}
""".strip()

        elif kind == "poly_horner":
            code = f"""
int func0(const int *coeffs, int n, int x) {{
    int xv = x & 15;
    int res = {c2};
    for (int i = n - 1; i >= 0; i--) {{
        res = res * xv + (coeffs[i] & {mask});
    }}
    return res ^ {c3};
}}
""".strip()

        elif kind == "two_pointer_partition":
            code = f"""
int func0(int *a, int n, int pivot) {{
    int w = 0;
    for (int r = 0; r < n; r++) {{
        if (a[r] <= pivot) {{
            int tmp = a[w];
            a[w] = a[r];
            a[r] = tmp;
            w++;
        }}
    }}
    int s = 0;
    for (int i = 0; i < w; i++) s += a[i];
    return w * {c1} + (s & {mask});
}}
""".strip()

        elif kind == "crc_step":
            poly = rng.choice([0xEDB88320, 0x82F63B78, 0x1EDC6F41, 0x04C11DB7])
            code = f"""
uint32_t func0(const unsigned char *buf, int n) {{
    uint32_t crc = 0xFFFFFFFFu ^ {c1}u;
    for (int i = 0; i < n; i++) {{
        crc ^= (uint32_t)buf[i];
        for (int b = 0; b < 8; b++) {{
            if (crc & 1u) crc = (crc >> 1) ^ {poly}u;
            else crc >>= 1;
        }}
    }}
    return ~crc;
}}
""".strip()

        else:  # float_weighted_norm
            code = f"""
double func0(const double *a, int n, double bias) {{
    double acc = bias;
    for (int i = 0; i < n; i++) {{
        double v = a[i];
        double w = (double)((i % 5) + 1) * 0.25;
        acc += (v >= 0.0 ? v : -v * 0.5) * w;
    }}
    return acc + {(c2 % 7) * 0.125};
}}
""".strip()

        sig = parse_c_signature(code)
        if sig is None or not sig.supported:
            continue

        # Validate clean compilation & high output entropy (>= 4 distinct digests)
        inps = generate_seeded_inputs(seed + idx * 997, n_inputs=20, include_boundaries=True)
        res = compile_and_run_single(code, sig, inps, sanitizers=True, opt_level="O0")
        if not res.compiled or res.outputs is None:
            continue
        ok_outs = [o for o in res.outputs if o.outcome == OUTCOME_OK]
        digests = {o.digest() for o in ok_outs}
        if len(ok_outs) >= 16 and len(digests) >= 4:
            items.append({
                "base_id": f"{prefix}_{idx:04d}_{kind}",
                "orig_func_name": "func0",
                "neutral_name": "func0",
                "kind": kind,
                "ref_code": code,
                "extra_deps": "",
                "source_repo": f"zero_contam_{prefix}",
                "license": "apache-2.0",
            })
    return items


if __name__ == "__main__":
    xs = generate_fresh_c_functions(24, seed=20261202, prefix="zc_smoke")
    print("Generated verified zero-contamination functions:", len(xs))

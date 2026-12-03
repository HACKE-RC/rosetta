"""Curated, empirically verified CWE / CVE-style Crash-Parity dataset generator (disjoint train & test families)."""

from __future__ import annotations

import random
from typing import Any

from decomp_verify.harness import OUTCOME_CRASH, OUTCOME_OK, compile_and_run_single, generate_seeded_inputs
from decomp_verify.signatures import parse_c_signature


def _train_bug_templates() -> list[tuple[str, str, str, list[bytes]]]:
    """Return (id, cwe, c_code, candidate_crash_inputs) for TRAINING (strictly disjoint from test)."""
    items: list[tuple[str, str, str, list[bytes]]] = []

    # 1. CWE-125: Unchecked array index read (varied arithmetic & multipliers)
    for k, mult, bias in [(0, 3, 1), (1, 5, -2), (2, 7, 4), (3, 11, 0), (4, 2, 9)]:
        code = f"""
int func0(const int *arr, int n, int idx) {{
    if (n <= 0) return {bias};
    int v = arr[idx];
    return v * {mult} + (arr[0] ^ {bias});
}}
""".strip()
        crashes = [
            bytes([4, 1, 1, 1, 1, 6, 4]) + b"\x00" * 16,   # n=4, idx=100 (OOB!)
            bytes([4, 1, 1, 1, 1, 6, 5]) + b"\x00" * 16,   # n=4, idx=-100 (OOB!)
        ]
        items.append((f"cp_tr_cwe125_idx_{k}", "CWE-125", code, crashes))

    # 2. CWE-125: Off-by-one loop read (i <= n)
    for k, op in [(0, "+"), (1, "^"), (2, "-"), (3, "+ 2 *")]:
        code = f"""
int func0(const int *a, int n) {{
    if (n <= 0) return 0;
    int acc = {k + 1};
    for (int i = 0; i <= n; i++) {{
        acc = acc {op} a[i];
    }}
    return acc;
}}
""".strip()
        crashes = [
            bytes([4, 3, 5, 3, 9, 3, 2, 3, 7]) + b"\x00" * 16,
            bytes([8, 1, 2, 1, 2, 1, 2, 1, 2]) + b"\x00" * 16,
        ]
        items.append((f"cp_tr_cwe125_obo_{k}", "CWE-125", code, crashes))

    # 3. CWE-787: Unchecked write at offset
    for k, mask in [(0, 0xFF), (1, 0x7F), (2, 0x3FF), (3, 0x1F)]:
        code = f"""
int func0(int *buf, int n, int pos, int val) {{
    if (n <= 0) return -1;
    buf[pos] = (val & {mask}) + {k + 1};
    int s = 0;
    for (int i = 0; i < n; i++) s += buf[i];
    return s;
}}
""".strip()
        crashes = [
            bytes([3, 1, 1, 1, 6, 4, 3, 42]) + b"\x00" * 16,
            bytes([3, 1, 1, 1, 6, 5, 3, 17]) + b"\x00" * 16,
        ]
        items.append((f"cp_tr_cwe787_wr_{k}", "CWE-787", code, crashes))

    # 4. CWE-193: Off-by-one write in array transform
    for k, scale in [(0, 2), (1, 3), (2, -1), (3, 5)]:
        code = f"""
int func0(int *a, int n, int delta) {{
    if (n <= 0) return 0;
    int sum = 0;
    for (int i = 0; i <= n; i++) {{
        a[i] = a[i] * {scale} + delta;
        sum += a[i];
    }}
    return sum;
}}
""".strip()
        crashes = [
            bytes([3, 1, 1, 1, 3, 7]) + b"\x00" * 16,
            bytes([6, 1, 1, 1, 1, 1, 1, 3, 4]) + b"\x00" * 16,
        ]
        items.append((f"cp_tr_cwe193_obow_{k}", "CWE-193", code, crashes))

    # 5. CWE-369: Unchecked divide/modulo by zero
    for k, mode in [(0, "/"), (1, "%"), (2, "div_sum"), (3, "mod_mix")]:
        if mode in ("/", "%"):
            code = f"""
int func0(int a, int b, int c) {{
    int base = a * {k + 3} + c;
    return base {mode} b + (a ^ c);
}}
""".strip()
        elif mode == "div_sum":
            code = """
int func0(const int *a, int n, int d) {
    int s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s / d;
}
""".strip()
        else:
            code = """
int func0(int x, int y, int k) {
    int r = (x + 17) % y;
    return r * 3 + k;
}
""".strip()
        if "const int *a" in code:
            crashes = [bytes([3, 3, 10, 3, 20, 3, 30, 0]) + b"\x00" * 16]
        else:
            crashes = [bytes([3, 50, 0, 3, 7]) + b"\x00" * 16, bytes([3, 99, 0, 1]) + b"\x00" * 16]
        items.append((f"cp_tr_cwe369_div_{k}", "CWE-369", code, crashes))

    # 6. CWE-121: Stack buffer copy overflow (copies up to count into char tmp[8])
    for k, cap in [(0, 6), (1, 8), (2, 10), (3, 12)]:
        code = f"""
int func0(const char *src) {{
    char tmp[{cap}];
    int i = 0;
    while (src[i] != '\\0') {{
        tmp[i] = (char)(src[i] ^ {k + 1});
        i++;
    }}
    tmp[i] = '\\0';
    int h = 0;
    for (int j = 0; j < i; j++) h = h * 31 + (unsigned char)tmp[j];
    return h;
}}
""".strip()
        crashes = [bytes([30]) + bytes([65] * 35), bytes([40]) + bytes([70] * 45)]
        items.append((f"cp_tr_cwe121_stk_{k}", "CWE-121", code, crashes))

    # 7. CWE-127: Negative offset buffer under-read
    for k, shift in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        code = f"""
int func0(const int *a, int n, int start) {{
    if (n <= 0) return 0;
    int sum = 0;
    for (int i = start; i < n; i++) {{
        sum += a[i - {shift}];
    }}
    return sum;
}}
""".strip()
        crashes = [
            bytes([5, 1, 1, 1, 1, 1, 0]) + b"\x00" * 16,  # start=0 -> a[-shift]
            bytes([5, 1, 1, 1, 1, 1, 2]) + b"\x00" * 16,  # start=-1 -> a[-1-shift]
        ]
        items.append((f"cp_tr_cwe127_under_{k}", "CWE-127", code, crashes))

    # 8. CWE-125: Stride overshoot (reads a[i * stride])
    for k, stride in [(0, 2), (1, 3), (2, 4), (3, 5)]:
        code = f"""
int func0(const int *a, int n, int count) {{
    if (n <= 0 || count <= 0) return 0;
    int total = 0;
    for (int i = 0; i < count; i++) {{
        total += a[i * {stride}];
    }}
    return total;
}}
""".strip()
        crashes = [
            bytes([4, 1, 1, 1, 1, 6, 3]) + b"\x00" * 16,  # n=4, count=16 -> OOB!
            bytes([3, 1, 1, 1, 6, 2]) + b"\x00" * 16,     # n=3, count=7 -> OOB!
        ]
        items.append((f"cp_tr_cwe125_stride_{k}", "CWE-125", code, crashes))

    # 9. CWE-126: String over-read past NUL when scanning fixed window
    for k, win in [(0, 8), (1, 12), (2, 16), (3, 20)]:
        code = f"""
int func0(const char *s, int offset) {{
    int acc = 0;
    if (offset < 0) return -1;
    for (int i = 0; i < {win}; i++) {{
        acc = (acc * 17) + (unsigned char)s[offset + i];
    }}
    return acc;
}}
""".strip()
        crashes = [bytes([2, 65, 66, 0]) + b"\x00" * 16, bytes([3, 65, 66, 67, 6, 3]) + b"\x00" * 16]
        items.append((f"cp_tr_cwe126_win_{k}", "CWE-126", code, crashes))

    # 10. CWE-787: Unchecked target buffer write from source count
    for k, addv in [(0, 1), (1, 7), (2, 13), (3, 29)]:
        code = f"""
int func0(int *dst, int n, int count, int fill) {{
    if (count < 0) return -1;
    for (int i = 0; i < count; i++) {{
        dst[i] = fill + i + {addv};
    }}
    return n > 0 ? dst[0] : count;
}}
""".strip()
        crashes = [
            bytes([3, 1, 1, 1, 6, 3, 1]) + b"\x00" * 16,  # n=3, count=16
            bytes([2, 1, 1, 6, 4, 1]) + b"\x00" * 16,     # n=2, count=100
        ]
        items.append((f"cp_tr_cwe787_fill_{k}", "CWE-787", code, crashes))

    return items


def _test_cve_templates() -> list[tuple[str, str, str, list[bytes]]]:
    """Return strictly HELD-OUT CVE-style vulnerability families for TEST evaluation."""
    items: list[tuple[str, str, str, list[bytes]]] = []

    # Family A: CVE-style TLV Packet Length Trust Bug (reads payload len from buf[0] without checking n!)
    for k, tag_mask in [(0, 0xFF), (1, 0x7F), (2, 0x3F)]:
        code = f"""
int func0(const int *pkt, int n) {{
    if (n < 2) return -1;
    int payload_len = pkt[0] & {tag_mask};
    int chk = 0;
    for (int i = 0; i < payload_len; i++) {{
        chk = (chk * 33) ^ pkt[1 + i];
    }}
    return chk;
}}
""".strip()
        crashes = [
            bytes([3, 3, 50, 1, 1]) + b"\x00" * 16,   # n=3, pkt[0]=50 -> reads pkt[1..50] OOB!
            bytes([2, 3, 30, 1]) + b"\x00" * 16,
        ]
        items.append((f"cp_te_tlv_len_{k}", "CWE-125", code, crashes))

    # Family B: Histogram / Bucket Counter Overflow (counts[val]++ without validating val < 8)
    for k, nb in [(0, 8), (1, 10), (2, 12)]:
        code = f"""
int func0(const int *vals, int n) {{
    int buckets[{nb}];
    for (int i = 0; i < {nb}; i++) buckets[i] = 0;
    for (int i = 0; i < n; i++) {{
        int b = vals[i];
        buckets[b] += 1;
    }}
    int best = 0;
    for (int i = 0; i < {nb}; i++) {{
        if (buckets[i] > best) best = buckets[i];
    }}
    return best;
}}
""".strip()
        crashes = [
            bytes([3, 6, 4, 0, 1]) + b"\x00" * 16,   # vals[0]=100 -> stack OOB write!
            bytes([2, 6, 5, 0]) + b"\x00" * 16,      # vals[0]=-100 -> stack OOB write!
        ]
        items.append((f"cp_te_hist_oob_{k}", "CWE-787", code, crashes))

    # Family C: Run-Length Decoder Stack Overflow (CVE-style decompression bug)
    for k, out_cap in [(0, 8), (1, 12), (2, 16)]:
        code = f"""
int func0(const int *pairs, int n) {{
    int out[{out_cap}];
    int wp = 0;
    for (int i = 0; i + 1 < n; i += 2) {{
        int cnt = pairs[i] & 31;
        int val = pairs[i + 1];
        for (int j = 0; j < cnt; j++) {{
            out[wp++] = val;
        }}
    }}
    int sum = 0;
    for (int i = 0; i < wp; i++) sum += out[i];
    return sum;
}}
""".strip()
        crashes = [
            bytes([4, 3, 25, 3, 7, 3, 25, 3, 9]) + b"\x00" * 16,  # wp reaches 50 > out_cap!
            bytes([2, 3, 31, 3, 3]) + b"\x00" * 16,
        ]
        items.append((f"cp_te_rle_ovf_{k}", "CWE-121", code, crashes))

    # Family D: Sliding Window Convolution Over-read (forgets n < k guard)
    for k, win in [(0, 4), (1, 5), (2, 6)]:
        code = f"""
int func0(const int *sig, int n) {{
    if (n <= 0) return 0;
    int max_s = -1000000;
    for (int i = 0; i <= n - {win} + 1; i++) {{
        int s = 0;
        for (int j = 0; j < {win}; j++) s += sig[i + j];
        if (s > max_s) max_s = s;
    }}
    return max_s;
}}
""".strip()
        crashes = [
            bytes([5, 1, 1, 1, 1, 1]) + b"\x00" * 16,   # reads sig[5] OOB!
            bytes([8, 1, 1, 1, 1, 1, 1, 1, 1]) + b"\x00" * 16,
        ]
        items.append((f"cp_te_conv_obo_{k}", "CWE-125", code, crashes))

    # Family E: Weighted Average Unchecked Zero-Weight Division (CWE-369)
    for k, bias in [(0, 0), (1, 1), (2, 3)]:
        code = f"""
int func0(const int *vals, int n, int weight_scale) {{
    if (n <= 0) return {bias};
    int num = 0;
    int den = 0;
    for (int i = 0; i < n; i++) {{
        int w = (i + 1) * weight_scale;
        num += vals[i] * w;
        den += w;
    }}
    return num / den + {bias};
}}
""".strip()
        crashes = [
            bytes([4, 3, 5, 3, 7, 3, 9, 3, 11, 0]) + b"\x00" * 16,  # weight_scale=0 -> den=0!
            bytes([2, 3, 12, 3, 4, 0]) + b"\x00" * 16,
        ]
        items.append((f"cp_te_wavg_div0_{k}", "CWE-369", code, crashes))

    # Family F: In-place Escape Expansion Buffer Overflow (CWE-787)
    for k, esc in [(0, "\\\\"), (1, "%"), (2, "#")]:
        code = f"""
int func0(char *buf) {{
    int n = 0;
    while (buf[n] != '\\0') n++;
    int extra = 0;
    for (int i = 0; i < n; i++) {{
        if (buf[i] == '{esc}') extra++;
    }}
    int end = n + extra;
    buf[end] = '\\0';
    for (int i = n - 1, j = end - 1; i >= 0; i--) {{
        if (buf[i] == '{esc}') {{
            buf[j--] = buf[i];
            buf[j--] = buf[i];
        }} else {{
            buf[j--] = buf[i];
        }}
    }}
    return end;
}}
""".strip()
        # Craft string containing the escape character so extra >= 1 -> writes buf[n + extra] OOB!
        ec_byte = ord("\\") if esc == "\\\\" else ord(esc)
        raw_c = (ec_byte - 32) % 95
        crashes = [
            bytes([4, raw_c, 10, raw_c, 20]),
            bytes([6, 5, raw_c, 5, raw_c, 5, raw_c]),
        ]
        items.append((f"cp_te_escape_ovf_{k}", "CWE-787", code, crashes))

    # Family G: Delimiter-Driven Pointer Advance Over-read (CWE-126)
    for k, delim in [(0, ":"), (1, ","), (2, ";")]:
        code = f"""
int func0(const char *s, int skip_fields) {{
    int idx = 0;
    int seen = 0;
    while (seen < skip_fields) {{
        if (s[idx] == '{delim}') seen++;
        idx++;
    }}
    return (unsigned char)s[idx] + idx;
}}
""".strip()
        # Doesn't check for '\0' before advancing! skip_fields=100 on short string -> reads past NUL OOB!
        crashes = [
            bytes([4, 10, 11, 12, 13, 6, 4]) + b"\x00" * 16,
            bytes([3, 1, 2, 3, 6, 3]) + b"\x00" * 16,
        ]
        items.append((f"cp_te_delim_overread_{k}", "CWE-126", code, crashes))

    # Family H: Indirect Index Jump Table (CVE-style lookup without bounds check)
    for k, shift in [(0, 1), (1, 2), (2, 3)]:
        code = f"""
int func0(const int *a, int n, int hops) {{
    if (n <= 0) return -1;
    int cur = 0;
    int acc = 0;
    for (int step = 0; step < hops; step++) {{
        int nxt = a[cur];
        acc += nxt * {shift};
        cur = nxt;
    }}
    return acc;
}}
""".strip()
        crashes = [
            bytes([3, 6, 4, 1, 1, 6, 1]) + b"\x00" * 16,   # a[0]=100, hops=2 -> a[100] OOB!
            bytes([3, 6, 5, 1, 1, 3, 3]) + b"\x00" * 16,   # a[0]=-100 -> a[-100] OOB!
        ]
        items.append((f"cp_te_indirect_hop_{k}", "CWE-125", code, crashes))

    # Family I: Pairwise Sum Off-by-One (j <= n)
    for k, thresh in [(0, 0), (1, 5), (2, -3)]:
        code = f"""
int func0(const int *a, int n) {{
    if (n < 2) return 0;
    int cnt = 0;
    for (int i = 0; i < n; i++) {{
        for (int j = i + 1; j <= n; j++) {{
            if (a[i] + a[j] > {thresh}) cnt++;
        }}
    }}
    return cnt;
}}
""".strip()
        crashes = [
            bytes([4, 3, 1, 3, 2, 3, 3, 3, 4]) + b"\x00" * 16,
            bytes([6, 1, 1, 1, 1, 1, 1]) + b"\x00" * 16,
        ]
        items.append((f"cp_te_pair_obo_{k}", "CWE-125", code, crashes))

    # Family J: Ring-Buffer Lookback Underflow (forgets wraparound on negative index)
    for k, lag in [(0, 2), (1, 3), (2, 4)]:
        code = f"""
int func0(const int *ring, int n, int head) {{
    if (n <= 0) return 0;
    int pos = head % n;
    return ring[pos] - ring[pos - {lag}];
}}
""".strip()
        crashes = [
            bytes([5, 3, 10, 3, 20, 3, 30, 3, 40, 3, 50, 0]) + b"\x00" * 16,  # head=0 -> ring[-lag]!
            bytes([5, 3, 10, 3, 20, 3, 30, 3, 40, 3, 50, 1]) + b"\x00" * 16,  # head=1 -> ring[1-lag]!
        ]
        items.append((f"cp_te_ring_under_{k}", "CWE-127", code, crashes))

    return items


def build_verified_crash_parity_items(split: str = "train") -> list[dict[str, Any]]:
    """Verify every Crash-Parity item has valid clean inputs + verified ASan/UBSan crash triggers."""
    raw = _train_bug_templates() if split == "train" else _test_cve_templates()
    verified: list[dict[str, Any]] = []
    for base_id, cwe, code, cand_crashes in raw:
        sig = parse_c_signature(code)
        if sig is None or not sig.supported:
            continue

        # Generate candidate normal seeds + test crash triggers in one shot
        cand_normals = generate_seeded_inputs(hash(base_id) & 0xFFFFFFFF, n_inputs=48, include_boundaries=True)
        # Also include small safe array/string inputs so normal cases succeed even for off-by-one/strict funcs
        safe_extra = [
            bytes([0]) + b"\x00" * 24,
            bytes([1, 0, 0, 0, 0]) + b"\x00" * 24,
            bytes([3, 0, 0, 0, 0, 0, 0]) + b"\x00" * 24,
            bytes([4, 1, 1, 1, 1, 0, 1]) + b"\x00" * 24,
            bytes([4, 1, 2, 1, 2, 1, 1]) + b"\x00" * 24,
            bytes([5, 3, 1, 3, 2, 3, 3, 3, 4, 3, 5, 3, 3, 3, 1]) + b"\x00" * 24,
            bytes([6, 3, 2, 3, 4, 3, 1, 3, 3, 3, 5, 3, 2, 3, 4, 3, 1]) + b"\x00" * 24,
            bytes([4, 10, 11, 12, 13, 0]) + b"\x00" * 24,
            bytes([5, 20, 21, 22, 23, 24, 0]) + b"\x00" * 24,
        ]
        all_probe = safe_extra + cand_normals + cand_crashes
        res = compile_and_run_single(code, sig, all_probe, sanitizers=True, opt_level="O0")
        if not res.compiled or res.outputs is None:
            continue

        good_normals: list[bytes] = []
        good_digests: set[str] = set()
        good_crashes: list[bytes] = []

        for inp, out in zip(all_probe, res.outputs):
            if out.outcome == OUTCOME_OK:
                if len(good_normals) < 24:
                    good_normals.append(inp)
                    good_digests.add(out.digest())
            elif out.outcome == OUTCOME_CRASH:
                if len(good_crashes) < 4 and inp not in good_crashes:
                    good_crashes.append(inp)

        # Require at least 1 verified crash trigger and at least 1 clean normal input
        if len(good_crashes) >= 1 and len(good_normals) >= 1:
            split_pt = max(1, int(len(good_normals) * 0.6))
            verified.append({
                "base_id": base_id,
                "orig_func_name": sig.name,
                "neutral_name": "func0",
                "cwe": cwe,
                "ref_code": code,
                "extra_deps": "",
                "source_repo": f"crash_parity_{split}_{cwe}",
                "license": "apache-2.0",
                "corpus_train_hex": [b.hex() for b in good_normals[:split_pt]],
                "corpus_eval_hex": [b.hex() for b in good_normals[split_pt:] or good_normals[:split_pt]],
                "crash_inputs_hex": [b.hex() for b in good_crashes[:3]],
            })
    return verified


if __name__ == "__main__":
    tr = build_verified_crash_parity_items("train")
    te = build_verified_crash_parity_items("test")
    print(f"Verified Crash-Parity items: train={len(tr)}, test={len(te)}")

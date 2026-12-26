"""v10 Firmware/Systems C Corpus — Target 3: Reverse Pointer / Index Loops (`v10_reverse_ptr_loops`).

24 standalone ASan/UBSan-safe C99 firmware functions (14 train + 4 dev + 6 eval)
targeting `aarch64-linux-gnu-gcc -O1/-O2` reverse iteration loops
(`p = buf + (N - 1); do { ... p--; } while (p != buf - 1);` / `idx != -1`):
  - Fixed 8/12/16-byte big-endian CAN/MAC/UUID/SPI/IPv6/NVMe/PTP/IV/J1939 encoders
    writing `out[N-1]` down to `out[0]` without prior zero-init.
  - Variable-length reverse byte-swap, carry-add, borrow-sub, right-trim,
    LFSR/whitening feedback, ring/DMA drain, backward IIR, and priority bit-scan.
  - Index `0` strongly influences the return value and mock helper trace on every item.

All `sub_0010XXXX` addresses reside exclusively in `0x0010aa00`-`0x0010afff`.
Strictly zero leakage between train, dev, and eval splits.
"""

from __future__ import annotations

from typing import Any

FAMILY = "v10_reverse_ptr_loops"


def _make_item(
    base_id: str,
    func_name: str,
    ref_code: str,
    *,
    split: str,
    extra_deps: str,
    mock_impl_c: str,
    stack_protector: bool,
    callee_role_hints: dict[str, str],
    tags: list[str] | None = None,
) -> dict[str, Any]:
    if split not in ("train", "dev", "eval"):
        raise ValueError(f"Invalid split: {split!r}")
    return {
        "base_id": base_id,
        "family": FAMILY,
        "orig_func_name": func_name,
        "func_name": func_name,
        "ref_code": ref_code.strip() + "\n",
        "extra_deps": extra_deps.strip(),
        "mock_impl_c": mock_impl_c.strip(),
        "source_slice": f"firmware_v10_{split}",
        "source_repo": f"synth_fw_v10/{FAMILY}",
        "license": "MIT",
        "stack_protector": stack_protector,
        "rename_sub_to_fun": True,
        "callee_role_hints": dict(callee_role_hints),
        "tags": list(tags or [FAMILY, "firmware_v10", split]),
    }


def get_train() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 1. Fixed 8-byte CAN-FD big-endian payload encoder
    items.append(_make_item(
        "v10_rev_can_be64_pack",
        "can_pack_be64_payload",
        """
uint64_t can_pack_be64_payload(uint64_t signal_val, uint32_t arb_id) {
    uint8_t frame[8];
    uint64_t v = signal_val ^ ((uint64_t)(arb_id & 0x7ffU) << 52);
    for (int i = 7; i >= 0; i--) {
        frame[i] = (uint8_t)(v & 0xffU);
        v >>= 8;
    }
    uint32_t crc = sub_0010aa00(frame, 8, arb_id);
    uint64_t acc = ((uint64_t)frame[0] << 56) | ((uint64_t)frame[1] << 48) | ((uint64_t)crc << 16);
    for (int j = 7; j >= 0; j--) {
        acc = (acc * 131U) ^ ((uint64_t)frame[j] * (uint64_t)(j == 0 ? 257U : (uint32_t)(j + 3)));
    }
    return acc ^ ((uint64_t)frame[0] * 257U);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010aa00(const uint8_t *buf, int len, uint32_t arb_id);",
        mock_impl_c="""
uint32_t sub_0010aa00(const uint8_t *buf, int len, uint32_t arb_id) {
    uint32_t h = 0x811c9dc5U ^ arb_id;
    if (buf && len > 0) {
        for (int i = 0; i < len; i++) {
            h = (h ^ buf[i]) * 16777619U;
        }
    }
    __rosetta_trace_record(0xaa00U, (uint64_t)(len > 0 ? len : 0), (uint64_t)arb_id, (uint64_t)(buf && len > 0 ? buf[0] : 0U));
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010aa00": "can_frame_crc_helper"},
    ))

    # 2. Fixed 12-byte dual-MAC Ethernet header reverse encoder
    items.append(_make_item(
        "v10_rev_mac6_oui_fold",
        "eth_encode_dual_mac12",
        """
uint32_t eth_encode_dual_mac12(uint64_t src_mac, uint64_t dst_mac, uint32_t vlan) {
    uint8_t hdr[12];
    uint64_t lo = dst_mac ^ ((uint64_t)(vlan & 0xfffU) << 36);
    uint64_t hi = src_mac + (uint64_t)(vlan * 17U);
    for (int i = 11; i >= 0; i--) {
        if (i >= 6) {
            hdr[i] = (uint8_t)(lo & 0xffU);
            lo >>= 8;
        } else {
            hdr[i] = (uint8_t)(hi & 0xffU);
            hi >>= 8;
        }
    }
    uint32_t tag = sub_0010aa20(hdr, 12, vlan);
    uint32_t fold = ((uint32_t)hdr[0] * 257U) ^ ((uint32_t)hdr[6] << 9) ^ tag;
    for (int i = 11; i >= 0; i--) {
        fold = ((fold << 5) | (fold >> 27)) ^ (uint32_t)hdr[i];
    }
    return fold + ((uint32_t)hdr[0] << 16);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010aa20(const uint8_t *hdr, int len, uint32_t vlan);",
        mock_impl_c="""
uint32_t sub_0010aa20(const uint8_t *hdr, int len, uint32_t vlan) {
    uint32_t s = 0x5a3c1901U + vlan;
    if (hdr && len > 0) {
        for (int i = 0; i < len; i++) {
            s = (s * 33U) ^ (uint32_t)hdr[i];
        }
    }
    __rosetta_trace_record(0xaa20U, (uint64_t)(len > 0 ? len : 0), (uint64_t)vlan, (uint64_t)(hdr && len > 0 ? hdr[0] : 0U));
    return s;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010aa20": "eth_hdr_tag_helper"},
    ))

    # 3. Fixed 16-byte UUID big-endian reverse serializer
    items.append(_make_item(
        "v10_rev_uuid16_stamp",
        "uuid_stamp_be16_rev",
        """
int64_t uuid_stamp_be16_rev(uint64_t ts_hi, uint64_t rand_lo, int version_tag) {
    uint8_t uid[16];
    uint64_t lo = rand_lo;
    uint64_t hi = ts_hi;
    for (int i = 15; i >= 0; i--) {
        if (i >= 8) {
            uid[i] = (uint8_t)(lo & 0xffU);
            lo >>= 8;
        } else {
            uid[i] = (uint8_t)(hi & 0xffU);
            hi >>= 8;
        }
    }
    uid[6] = (uint8_t)((uid[6] & 0x0fU) | ((uint8_t)(version_tag & 0x0f) << 4));
    uint32_t chk = sub_0010aa40(uid, 16, version_tag);
    uint64_t res = ((uint64_t)uid[0] << 40) ^ ((uint64_t)chk << 8);
    for (int i = 15; i >= 0; i--) {
        res = (res * 31U) + (uint64_t)uid[i];
    }
    res ^= (uint64_t)uid[0] * 257U;
    return (int64_t)(res & 0x7fffffffffffffffULL);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010aa40(const uint8_t *uid, int len, int version_tag);",
        mock_impl_c="""
uint32_t sub_0010aa40(const uint8_t *uid, int len, int version_tag) {
    uint32_t acc = (uint32_t)(version_tag & 0xff) * 2654435761U;
    if (uid && len > 0) {
        for (int i = 0; i < len; i++) {
            acc = (acc ^ (uint32_t)uid[i]) * 2246822519U;
        }
    }
    __rosetta_trace_record(0xaa40U, (uint64_t)(len > 0 ? len : 0), (uint64_t)(uint32_t)version_tag, (uint64_t)(uid && len > 0 ? uid[0] : 0U));
    return acc;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010aa40": "uuid_checksum_helper"},
    ))

    # 4. Variable-length reverse byte-swap copy
    items.append(_make_item(
        "v10_rev_byteswap_copy",
        "fw_rev_byteswap_copy",
        """
uint32_t fw_rev_byteswap_copy(const uint8_t *src, int src_len, uint8_t *dst, int dst_len, uint32_t xor_mask) {
    if (!src || !dst || src_len <= 0 || dst_len <= 0) return 0U;
    int n = src_len < dst_len ? src_len : dst_len;
    if (n > 256) n = 256;
    uint8_t m = (uint8_t)(xor_mask & 0xffU);
    uint32_t sum = 0x13579bdfU;
    for (int i = n - 1; i >= 0; i--) {
        uint8_t b = (uint8_t)(src[n - 1 - i] ^ m ^ (uint8_t)(i & 0xff));
        dst[i] = b;
        sum = ((sum << 3) | (sum >> 29)) ^ (uint32_t)b;
    }
    uint32_t h = sub_0010aa60(dst, n, xor_mask);
    return (sum ^ h) + ((uint32_t)dst[0] * 257U);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010aa60(const uint8_t *dst, int n, uint32_t mask);",
        mock_impl_c="""
uint32_t sub_0010aa60(const uint8_t *dst, int n, uint32_t mask) {
    uint32_t r = mask ^ 0x9e3779b9U;
    if (dst && n > 0) {
        for (int i = 0; i < n; i++) {
            r = (r * 131U) + (uint32_t)dst[i];
        }
    }
    __rosetta_trace_record(0xaa60U, (uint64_t)(n > 0 ? n : 0), (uint64_t)mask, (uint64_t)(dst && n > 0 ? dst[0] : 0U));
    return r;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010aa60": "byteswap_digest_helper"},
    ))

    # 5. Variable-length big-endian multi-precision carry-add
    items.append(_make_item(
        "v10_rev_bignum_add_carry",
        "bignum_be_add_rev",
        """
uint32_t bignum_be_add_rev(const uint8_t *a, int a_len, const uint8_t *b, int b_len, uint8_t *sum, int sum_len) {
    if (!a || !b || !sum || a_len <= 0 || b_len <= 0 || sum_len <= 0) return 0U;
    int n = a_len;
    if (b_len < n) n = b_len;
    if (sum_len < n) n = sum_len;
    if (n > 128) n = 128;
    uint32_t carry = 0U;
    for (int i = n - 1; i >= 0; i--) {
        uint32_t s = (uint32_t)a[i] + (uint32_t)b[i] + carry;
        sum[i] = (uint8_t)(s & 0xffU);
        carry = s >> 8;
    }
    uint32_t digest = sub_0010aa80(sum, n, carry);
    return digest ^ ((uint32_t)sum[0] * 257U) ^ (carry << 24);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010aa80(const uint8_t *sum, int n, uint32_t carry);",
        mock_impl_c="""
uint32_t sub_0010aa80(const uint8_t *sum, int n, uint32_t carry) {
    uint32_t h = 0x243f6a88U ^ (carry << 16);
    if (sum && n > 0) {
        for (int i = 0; i < n; i++) {
            h = (h * 65599U) ^ (uint32_t)sum[i];
        }
    }
    __rosetta_trace_record(0xaa80U, (uint64_t)(n > 0 ? n : 0), (uint64_t)carry, (uint64_t)(sum && n > 0 ? sum[0] : 0U));
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010aa80": "bignum_sum_verify_helper"},
    ))

    # 6. Variable-length reverse path right-trim
    items.append(_make_item(
        "v10_rev_path_rtrim",
        "vfs_path_rtrim_rev",
        """
int vfs_path_rtrim_rev(const char *path, uint8_t *out, int out_len, int delim) {
    if (!path || !out || out_len <= 0) return -1;
    int len = 0;
    while (len < 256 && path[len] != '\\0') {
        len++;
    }
    if (len == 0) return 0;
    uint8_t d = (uint8_t)(delim & 0xff);
    int end = len;
    for (int i = len - 1; i >= 0; i--) {
        uint8_t c = (uint8_t)path[i];
        if (c == d || c == ' ' || c == '\\t') {
            end = i;
        } else {
            break;
        }
    }
    int copy_n = end < out_len ? end : out_len;
    if (copy_n <= 0) {
        out[0] = (uint8_t)path[0];
        int r0 = sub_0010aaa0(out, 1, delim);
        return (r0 & 0xffff) + (int)out[0] * 257;
    }
    for (int i = copy_n - 1; i >= 0; i--) {
        out[i] = (uint8_t)path[i];
    }
    int h = sub_0010aaa0(out, copy_n, delim);
    return (h & 0x00ffffff) ^ ((int)out[0] * 257) ^ (copy_n << 8);
}
""",
        split="train",
        extra_deps="extern int sub_0010aaa0(const uint8_t *buf, int n, int delim);",
        mock_impl_c="""
int sub_0010aaa0(const uint8_t *buf, int n, int delim) {
    uint32_t h = (uint32_t)(delim & 0xff) * 31337U;
    if (buf && n > 0) {
        for (int i = 0; i < n; i++) {
            h = (h * 33U) + (uint32_t)buf[i];
        }
    }
    __rosetta_trace_record(0xaaa0U, (uint64_t)(n > 0 ? n : 0), (uint64_t)(uint32_t)delim, (uint64_t)(buf && n > 0 ? buf[0] : 0U));
    return (int)(h & 0x7fffffffU);
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010aaa0": "path_hash_helper"},
    ))

    # 7. Variable-length reverse LFSR / CRC feedback
    items.append(_make_item(
        "v10_rev_lfsr_feedback",
        "rf_rev_lfsr_crc",
        """
uint32_t rf_rev_lfsr_crc(const uint8_t *pkt, int pkt_len, uint32_t poly_sel) {
    if (!pkt || pkt_len <= 0) return 0U;
    int n = pkt_len > 256 ? 256 : pkt_len;
    uint32_t poly = (poly_sel & 1U) ? 0xedb88320U : 0x82f63b78U;
    uint32_t reg = 0xffffffffU ^ (poly_sel << 4);
    for (int i = n - 1; i >= 0; i--) {
        reg ^= (uint32_t)pkt[i];
        for (int b = 0; b < 4; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(reg & 1U));
            reg = (reg >> 1) ^ (poly & mask);
        }
    }
    uint32_t aux = sub_0010aac0(pkt, n, reg);
    return (reg ^ aux) + ((uint32_t)pkt[0] * 257U);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010aac0(const uint8_t *pkt, int n, uint32_t reg);",
        mock_impl_c="""
uint32_t sub_0010aac0(const uint8_t *pkt, int n, uint32_t reg) {
    uint32_t v = reg ^ 0xa5a55a5aU;
    if (pkt && n > 0) {
        v ^= ((uint32_t)pkt[0] << 12) + (uint32_t)pkt[n - 1];
    }
    __rosetta_trace_record(0xaac0U, (uint64_t)(n > 0 ? n : 0), (uint64_t)reg, (uint64_t)(pkt && n > 0 ? pkt[0] : 0U));
    return v;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010aac0": "lfsr_finalize_helper"},
    ))

    # 8. Variable-length reverse ring-buffer drain
    items.append(_make_item(
        "v10_rev_ring_drain",
        "uart_ring_drain_rev",
        """
int64_t uart_ring_drain_rev(const uint32_t *ring, int ring_n, uint32_t *drained, int drained_n, int stride) {
    if (!ring || !drained || ring_n <= 0 || drained_n <= 0) return -1;
    int n = ring_n < drained_n ? ring_n : drained_n;
    if (n > 128) n = 128;
    uint32_t step = (uint32_t)((stride & 0xff) | 1);
    uint64_t acc = 0U;
    for (int i = n - 1; i >= 0; i--) {
        uint32_t w = ring[i] ^ (step * (uint32_t)(i + 1));
        drained[i] = w;
        acc = (acc * 17U) ^ (uint64_t)w;
    }
    uint32_t tag = sub_0010aae0(drained, n, step);
    acc ^= ((uint64_t)drained[0] * 257ULL) ^ ((uint64_t)tag << 16);
    return (int64_t)(acc & 0x7fffffffffffffffULL);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010aae0(const uint32_t *buf, int n, uint32_t step);",
        mock_impl_c="""
uint32_t sub_0010aae0(const uint32_t *buf, int n, uint32_t step) {
    uint32_t h = step * 0x45d9f3bU;
    if (buf && n > 0) {
        for (int i = 0; i < n; i++) {
            h = (h ^ buf[i]) * 2654435761U;
        }
    }
    __rosetta_trace_record(0xaae0U, (uint64_t)(n > 0 ? n : 0), (uint64_t)step, (uint64_t)(buf && n > 0 ? buf[0] : 0U));
    return h;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010aae0": "ring_drain_commit_helper"},
    ))

    # 9. Variable-length reverse priority bit-scan
    items.append(_make_item(
        "v10_rev_prio_bitscan",
        "irq_prio_bitscan_rev",
        """
int irq_prio_bitscan_rev(const uint32_t *masks, int n_masks, uint32_t target_mask) {
    if (!masks || n_masks <= 0) return -1;
    int n = n_masks > 128 ? 128 : n_masks;
    int top_hit = -1;
    uint32_t score = 0U;
    for (int i = n - 1; i >= 0; i--) {
        uint32_t hit = masks[i] & target_mask;
        if (hit != 0U && top_hit < 0) {
            top_hit = i;
        }
        score = (score * 37U) ^ (hit + (masks[i] & 0xffU) * (uint32_t)(i == 0 ? 257U : 1U));
    }
    uint32_t adj = sub_0010ab00(masks, n, top_hit);
    uint32_t out = (score ^ adj) + ((masks[0] & 0xffffU) * 257U);
    return (int)(out & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010ab00(const uint32_t *masks, int n, int top_hit);",
        mock_impl_c="""
uint32_t sub_0010ab00(const uint32_t *masks, int n, int top_hit) {
    uint32_t v = (uint32_t)(top_hit + 7) * 0x9e3779b1U;
    if (masks && n > 0) {
        v ^= masks[0] * 13U;
    }
    __rosetta_trace_record(0xab00U, (uint64_t)(n > 0 ? n : 0), (uint64_t)(uint32_t)top_hit, (uint64_t)(masks && n > 0 ? masks[0] : 0U));
    return v;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ab00": "irq_vector_ack_helper"},
    ))

    # 10. Fixed 8-byte SPI register burst encoder
    items.append(_make_item(
        "v10_rev_spi_reg64_burst",
        "spi_encode_reg64_burst",
        """
uint64_t spi_encode_reg64_burst(uint64_t reg_val, uint32_t cmd_byte) {
    uint8_t tx[8];
    uint64_t x = reg_val ^ ((uint64_t)(cmd_byte & 0xffU) << 56);
    for (int i = 7; i >= 0; i--) {
        tx[i] = (uint8_t)((x & 0xffU) ^ (uint8_t)(i * 11));
        x >>= 8;
    }
    uint32_t st = sub_0010ab20(tx, 8, cmd_byte);
    uint64_t out = ((uint64_t)tx[0] << 56) ^ ((uint64_t)st << 20);
    for (int i = 7; i >= 0; i--) {
        out = ((out << 7) | (out >> 57)) ^ (uint64_t)tx[i];
    }
    return out + ((uint64_t)tx[0] * 257ULL);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010ab20(const uint8_t *tx, int len, uint32_t cmd);",
        mock_impl_c="""
uint32_t sub_0010ab20(const uint8_t *tx, int len, uint32_t cmd) {
    uint32_t c = (cmd & 0xffU) ^ 0x3c6ef372U;
    if (tx && len > 0) {
        for (int i = 0; i < len; i++) {
            c = (c * 31U) + (uint32_t)tx[i];
        }
    }
    __rosetta_trace_record(0xab20U, (uint64_t)(len > 0 ? len : 0), (uint64_t)(cmd & 0xffU), (uint64_t)(tx && len > 0 ? tx[0] : 0U));
    return c;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010ab20": "spi_tx_xfer_helper"},
    ))

    # 11. Variable-length reverse EEPROM delta encoder
    items.append(_make_item(
        "v10_rev_i2c_eeprom_diff",
        "eeprom_page_rev_delta",
        """
uint32_t eeprom_page_rev_delta(const uint8_t *page, int page_len, uint8_t *delta, int delta_len) {
    if (!page || !delta || page_len <= 0 || delta_len <= 0) return 0U;
    int n = page_len < delta_len ? page_len : delta_len;
    if (n > 256) n = 256;
    for (int i = n - 1; i >= 0; i--) {
        if (i > 0) {
            delta[i] = (uint8_t)((uint32_t)page[i] - (uint32_t)page[i - 1]);
        } else {
            delta[0] = page[0];
        }
    }
    uint32_t crc = sub_0010ab40(delta, n);
    uint32_t mix = crc ^ ((uint32_t)delta[0] * 257U);
    for (int i = n - 1; i >= 0; i--) {
        mix = (mix * 131U) ^ (uint32_t)delta[i];
    }
    return mix + ((uint32_t)delta[0] << 12);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010ab40(const uint8_t *delta, int n);",
        mock_impl_c="""
uint32_t sub_0010ab40(const uint8_t *delta, int n) {
    uint32_t h = 0x7f4a7c15U;
    if (delta && n > 0) {
        for (int i = 0; i < n; i++) {
            h = (h ^ (uint32_t)delta[i]) * 16777619U;
        }
    }
    __rosetta_trace_record(0xab40U, (uint64_t)(n > 0 ? n : 0), (uint64_t)h, (uint64_t)(delta && n > 0 ? delta[0] : 0U));
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ab40": "eeprom_crc_helper"},
    ))

    # 12. Variable-length backward zero-phase IIR filter
    items.append(_make_item(
        "v10_rev_adc_iir_backward",
        "adc_backward_iir_pass",
        """
int64_t adc_backward_iir_pass(const int *samples, int n_samples, int alpha_q8) {
    if (!samples || n_samples <= 0) return 0;
    int n = n_samples > 256 ? 256 : n_samples;
    int64_t a = (int64_t)(alpha_q8 & 0xff);
    if (a < 16) a = 16;
    if (a > 240) a = 240;
    int64_t inv_a = 256 - a;
    int64_t y = (int64_t)samples[n - 1];
    int64_t energy = 0;
    for (int i = n - 1; i >= 0; i--) {
        int64_t s = (int64_t)samples[i];
        y = (a * s + inv_a * y) / 256;
        energy += (i == 0 ? y * 257 : y);
    }
    int64_t corr = sub_0010ab60(y, n, (int)a);
    return energy + corr + ((int64_t)samples[0] * 13);
}
""",
        split="train",
        extra_deps="extern int64_t sub_0010ab60(int64_t final_y, int n, int alpha);",
        mock_impl_c="""
int64_t sub_0010ab60(int64_t final_y, int n, int alpha) {
    uint64_t u = (uint64_t)final_y ^ ((uint64_t)(uint32_t)alpha << 16) ^ (uint64_t)(uint32_t)n;
    __rosetta_trace_record(0xab60U, (uint64_t)(n > 0 ? n : 0), (uint64_t)(uint32_t)alpha, u & 0xffffffffULL);
    return (int64_t)(u & 0x0000ffffffffULL);
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010ab60": "adc_calib_adjust_helper"},
    ))

    # 13. Fixed 16-byte IPv6 address reverse packer
    items.append(_make_item(
        "v10_rev_ipv6_prefix_pack",
        "ipv6_pack_prefix_be16",
        """
uint64_t ipv6_pack_prefix_be16(uint64_t hi_net, uint64_t lo_host, int prefix_bits) {
    uint8_t addr[16];
    int pbits = prefix_bits & 127;
    uint64_t lo = lo_host;
    uint64_t hi = hi_net;
    for (int i = 15; i >= 0; i--) {
        uint8_t raw;
        if (i >= 8) {
            raw = (uint8_t)(lo & 0xffU);
            lo >>= 8;
        } else {
            raw = (uint8_t)(hi & 0xffU);
            hi >>= 8;
        }
        int bit_pos = i * 8;
        if (bit_pos >= pbits) {
            raw &= 0xf0U;
        }
        addr[i] = raw;
    }
    uint32_t f = sub_0010ab80(addr, 16, pbits);
    uint64_t h = ((uint64_t)addr[0] << 48) ^ ((uint64_t)f << 16);
    for (int i = 15; i >= 0; i--) {
        h = (h * 65599ULL) ^ (uint64_t)addr[i];
    }
    return h ^ ((uint64_t)addr[0] * 257ULL);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010ab80(const uint8_t *addr, int len, int pbits);",
        mock_impl_c="""
uint32_t sub_0010ab80(const uint8_t *addr, int len, int pbits) {
    uint32_t h = (uint32_t)pbits * 0x85ebca6bU;
    if (addr && len > 0) {
        for (int i = 0; i < len; i++) {
            h = ((h << 5) - h) ^ (uint32_t)addr[i];
        }
    }
    __rosetta_trace_record(0xab80U, (uint64_t)(len > 0 ? len : 0), (uint64_t)(uint32_t)pbits, (uint64_t)(addr && len > 0 ? addr[0] : 0U));
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ab80": "ipv6_route_hash_helper"},
    ))

    # 14. Fixed 12-byte CAN telemetry + timestamp frame
    items.append(_make_item(
        "v10_rev_can_dlc_crc12",
        "can_telem_pack_be12",
        """
unsigned int can_telem_pack_be12(uint64_t payload, uint32_t tick) {
    uint8_t raw[12];
    uint64_t p = payload;
    uint32_t t = tick;
    for (int i = 11; i >= 0; i--) {
        if (i >= 4) {
            raw[i] = (uint8_t)(p & 0xffU);
            p >>= 8;
        } else {
            raw[i] = (uint8_t)(t & 0xffU);
            t >>= 8;
        }
    }
    unsigned int c = sub_0010aba0(raw, 12, tick);
    unsigned int acc = ((unsigned int)raw[0] * 257U) ^ c;
    for (int i = 11; i >= 0; i--) {
        acc = (acc * 29U) + (unsigned int)raw[i];
    }
    return acc ^ ((unsigned int)raw[0] << 24);
}
""",
        split="train",
        extra_deps="extern unsigned int sub_0010aba0(const uint8_t *raw, int len, uint32_t tick);",
        mock_impl_c="""
unsigned int sub_0010aba0(const uint8_t *raw, int len, uint32_t tick) {
    unsigned int s = tick ^ 0x1b873593U;
    if (raw && len > 0) {
        for (int i = 0; i < len; i++) {
            s = (s * 33U) ^ (unsigned int)raw[i];
        }
    }
    __rosetta_trace_record(0xaba0U, (uint64_t)(len > 0 ? len : 0), (uint64_t)tick, (uint64_t)(raw && len > 0 ? raw[0] : 0U));
    return s;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010aba0": "can_telem_tx_helper"},
    ))

    return items


def get_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # Dev 1: NVMe LBA 8-byte big-endian wire descriptor
    items.append(_make_item(
        "v10_rev_dev_nvme_lba_be8",
        "nvme_format_lba_be8",
        """
uint64_t nvme_format_lba_be8(uint64_t sector_num, unsigned int nsid) {
    uint8_t lba_wire[8];
    uint64_t cursor = sector_num + ((uint64_t)(nsid & 0xffffU) << 44);
    int idx = 7;
    while (idx >= 0) {
        lba_wire[idx] = (uint8_t)(cursor & 0xffULL);
        cursor >>= 8;
        idx--;
    }
    uint32_t sig = sub_0010ad00(lba_wire, 8, nsid);
    uint64_t digest = ((uint64_t)lba_wire[0] << 52) ^ ((uint64_t)sig << 12);
    idx = 7;
    while (idx >= 0) {
        digest = (digest * 149ULL) ^ (uint64_t)lba_wire[idx];
        idx--;
    }
    return digest + ((uint64_t)lba_wire[0] * 313ULL);
}
""",
        split="dev",
        extra_deps="extern uint32_t sub_0010ad00(const uint8_t *lba, int sz, unsigned int nsid);",
        mock_impl_c="""
uint32_t sub_0010ad00(const uint8_t *lba, int sz, unsigned int nsid) {
    uint32_t acc = (uint32_t)nsid ^ 0x6a09e667U;
    if (lba && sz > 0) {
        for (int k = 0; k < sz; k++) {
            acc = ((acc << 7) | (acc >> 25)) + (uint32_t)lba[k];
        }
    }
    __rosetta_trace_record(0xad00U, (uint64_t)(sz > 0 ? sz : 0), (uint64_t)nsid, (uint64_t)(lba && sz > 0 ? lba[0] : 0U));
    return acc;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ad00": "nvme_lba_submit_helper"},
    ))

    # Dev 2: Modbus holding-register reverse word mirroring
    items.append(_make_item(
        "v10_rev_dev_modbus_word_rev",
        "modbus_mirror_regs_rev",
        """
uint32_t modbus_mirror_regs_rev(const uint32_t *regs, int reg_cnt, uint32_t *mirrored, int mir_cnt, uint32_t unit_salt) {
    if (!regs || !mirrored || reg_cnt <= 0 || mir_cnt <= 0) return 0U;
    int m = reg_cnt < mir_cnt ? reg_cnt : mir_cnt;
    if (m > 96) m = 96;
    uint32_t chk = 0xbb67ae85U ^ unit_salt;
    int k = m - 1;
    while (k >= 0) {
        uint32_t v = regs[m - 1 - k];
        uint32_t sw = ((v & 0xffU) << 24) | ((v & 0xff00U) << 8) | ((v >> 8) & 0xff00U) | ((v >> 24) & 0xffU);
        mirrored[k] = sw ^ unit_salt;
        chk = (chk * 53U) ^ mirrored[k];
        k--;
    }
    uint32_t wire = sub_0010ad20(mirrored, m, unit_salt);
    return (chk ^ wire) + (mirrored[0] * 259U);
}
""",
        split="dev",
        extra_deps="extern uint32_t sub_0010ad20(const uint32_t *buf, int cnt, uint32_t salt);",
        mock_impl_c="""
uint32_t sub_0010ad20(const uint32_t *buf, int cnt, uint32_t salt) {
    uint32_t r = salt + 0x3c6ef372U;
    if (buf && cnt > 0) {
        for (int j = 0; j < cnt; j++) {
            r = (r ^ buf[j]) * 1103515245U + 12345U;
        }
    }
    __rosetta_trace_record(0xad20U, (uint64_t)(cnt > 0 ? cnt : 0), (uint64_t)salt, (uint64_t)(buf && cnt > 0 ? buf[0] : 0U));
    return r;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010ad20": "modbus_crc_commit_helper"},
    ))

    # Dev 3: Reverse label trailing-delimiter stripper
    items.append(_make_item(
        "v10_rev_dev_utf8_trail_strip",
        "cfg_label_strip_tail_rev",
        """
int cfg_label_strip_tail_rev(const char *label, uint8_t *clean, int clean_cap, int stop_ch) {
    if (!label || !clean || clean_cap <= 0) return -2;
    int slen = 0;
    while (slen < 192 && label[slen] != '\\0') {
        slen++;
    }
    if (slen == 0) return 0;
    uint8_t mark = (uint8_t)(stop_ch & 0x7f);
    int keep = slen;
    int pos = slen - 1;
    while (pos >= 0) {
        uint8_t ch = (uint8_t)label[pos];
        if (ch == mark || ch == '\\r' || ch == '\\n' || ch == ' ') {
            keep = pos;
            pos--;
        } else {
            break;
        }
    }
    int emit = keep < clean_cap ? keep : clean_cap;
    if (emit == 0) {
        clean[0] = (uint8_t)label[0];
        int fallback = sub_0010ad40(clean, 1, stop_ch);
        return (fallback & 0x3fff) + (int)clean[0] * 263;
    }
    pos = emit - 1;
    while (pos >= 0) {
        clean[pos] = (uint8_t)label[pos];
        pos--;
    }
    int rc = sub_0010ad40(clean, emit, stop_ch);
    return ((rc & 0x007fffff) ^ ((int)clean[0] * 263)) + emit;
}
""",
        split="dev",
        extra_deps="extern int sub_0010ad40(const uint8_t *clean, int emit, int stop_ch);",
        mock_impl_c="""
int sub_0010ad40(const uint8_t *clean, int emit, int stop_ch) {
    uint32_t v = (uint32_t)(stop_ch & 0xff) ^ 0x510e527fU;
    if (clean && emit > 0) {
        for (int i = 0; i < emit; i++) {
            v = (v * 41U) ^ (uint32_t)clean[i];
        }
    }
    __rosetta_trace_record(0xad40U, (uint64_t)(emit > 0 ? emit : 0), (uint64_t)(uint32_t)stop_ch, (uint64_t)(clean && emit > 0 ? clean[0] : 0U));
    return (int)(v & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ad40": "cfg_label_store_helper"},
    ))

    # Dev 4: BLE advertising PDU reverse whitening
    items.append(_make_item(
        "v10_rev_dev_ble_adv_chksum",
        "ble_pdu_rev_whiten",
        """
int64_t ble_pdu_rev_whiten(const uint8_t *pdu, int pdu_sz, uint8_t *whitened, int w_sz, int chan_idx) {
    if (!pdu || !whitened || pdu_sz <= 0 || w_sz <= 0) return -1;
    int lim = pdu_sz < w_sz ? pdu_sz : w_sz;
    if (lim > 160) lim = 160;
    uint8_t lfsr = (uint8_t)((chan_idx & 0x3f) | 0x40);
    uint64_t total = 0x1f83d9abULL;
    int p = lim - 1;
    while (p >= 0) {
        uint8_t bit = (uint8_t)(((lfsr >> 6) ^ (lfsr >> 3)) & 1U);
        lfsr = (uint8_t)(((lfsr << 1) | bit) & 0x7fU);
        uint8_t out_b = (uint8_t)(pdu[p] ^ lfsr);
        whitened[p] = out_b;
        total = (total * 19ULL) ^ (uint64_t)out_b;
        p--;
    }
    uint32_t mic = sub_0010ad60(whitened, lim, chan_idx);
    total ^= ((uint64_t)whitened[0] * 283ULL) ^ ((uint64_t)mic << 18);
    return (int64_t)(total & 0x7fffffffffffffffULL);
}
""",
        split="dev",
        extra_deps="extern uint32_t sub_0010ad60(const uint8_t *w, int lim, int chan_idx);",
        mock_impl_c="""
uint32_t sub_0010ad60(const uint8_t *w, int lim, int chan_idx) {
    uint32_t m = (uint32_t)(chan_idx & 0x3f) * 0x9b05688cU;
    if (w && lim > 0) {
        for (int i = 0; i < lim; i++) {
            m = (m * 137U) + (uint32_t)w[i];
        }
    }
    __rosetta_trace_record(0xad60U, (uint64_t)(lim > 0 ? lim : 0), (uint64_t)(uint32_t)chan_idx, (uint64_t)(w && lim > 0 ? w[0] : 0U));
    return m;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010ad60": "ble_mic_calc_helper"},
    ))

    return items


def get_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # Eval 1: IEEE-1588 PTP 12-byte clock-identity + port big-endian serializer
    items.append(_make_item(
        "v10_rev_eval_ptp_clockid12",
        "ptp_serialize_clockid12",
        """
uint64_t ptp_serialize_clockid12(uint64_t clk_id, uint32_t port_seq) {
    uint8_t ptp_wire[12];
    uint32_t tail = port_seq ^ 0x55aa33ccU;
    uint64_t head = clk_id;
    for (int slot = 11; slot >= 0; slot--) {
        if (slot >= 8) {
            ptp_wire[slot] = (uint8_t)(tail & 0xffU);
            tail >>= 8;
        } else {
            ptp_wire[slot] = (uint8_t)(head & 0xffU);
            head >>= 8;
        }
    }
    uint32_t mac = sub_0010ae00(ptp_wire, 12, port_seq);
    uint64_t synth = ((uint64_t)ptp_wire[0] << 50) | ((uint64_t)mac << 14);
    for (int slot = 11; slot >= 0; slot--) {
        synth = ((synth << 9) | (synth >> 55)) ^ (uint64_t)ptp_wire[slot];
    }
    return synth ^ ((uint64_t)ptp_wire[0] * 331ULL);
}
""",
        split="eval",
        extra_deps="extern uint32_t sub_0010ae00(const uint8_t *wire, int nbytes, uint32_t port_seq);",
        mock_impl_c="""
uint32_t sub_0010ae00(const uint8_t *wire, int nbytes, uint32_t port_seq) {
    uint32_t k = port_seq ^ 0x5be0cd19U;
    if (wire && nbytes > 0) {
        for (int z = 0; z < nbytes; z++) {
            k = (k * 61U) + (uint32_t)wire[z];
        }
    }
    __rosetta_trace_record(0xae00U, (uint64_t)(nbytes > 0 ? nbytes : 0), (uint64_t)port_seq, (uint64_t)(wire && nbytes > 0 ? wire[0] : 0U));
    return k;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ae00": "ptp_wire_mac_helper"},
    ))

    # Eval 2: Fixed 16-byte crypto nonce/IV big-endian formatter
    items.append(_make_item(
        "v10_rev_eval_sha_iv16_fold",
        "crypto_format_iv16_be",
        """
uint64_t crypto_format_iv16_be(uint64_t epoch_ns, uint64_t ctr_val, uint32_t domain_id) {
    uint8_t iv_octets[16];
    uint64_t low_half = ctr_val ^ (uint64_t)domain_id;
    uint64_t high_half = epoch_ns + ((uint64_t)(domain_id & 0xffU) << 56);
    int b = 15;
    do {
        if (b >= 8) {
            iv_octets[b] = (uint8_t)(low_half & 0xffULL);
            low_half >>= 8;
        } else {
            iv_octets[b] = (uint8_t)(high_half & 0xffULL);
            high_half >>= 8;
        }
        b--;
    } while (b >= 0);
    uint32_t fp = sub_0010ae20(iv_octets, 16, domain_id);
    uint64_t state = ((uint64_t)iv_octets[0] * 353ULL) ^ ((uint64_t)fp << 24);
    b = 15;
    do {
        state = (state * 109ULL) + (uint64_t)iv_octets[b];
        b--;
    } while (b >= 0);
    return state ^ ((uint64_t)iv_octets[0] << 44);
}
""",
        split="eval",
        extra_deps="extern uint32_t sub_0010ae20(const uint8_t *iv, int sz, uint32_t dom);",
        mock_impl_c="""
uint32_t sub_0010ae20(const uint8_t *iv, int sz, uint32_t dom) {
    uint32_t s = dom * 0x27d4eb2dU;
    if (iv && sz > 0) {
        for (int idx = 0; idx < sz; idx++) {
            s = (s ^ (uint32_t)iv[idx]) * 0x165667b1U;
        }
    }
    __rosetta_trace_record(0xae20U, (uint64_t)(sz > 0 ? sz : 0), (uint64_t)dom, (uint64_t)(iv && sz > 0 ? iv[0] : 0U));
    return s;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010ae20": "crypto_iv_commit_helper"},
    ))

    # Eval 3: Variable-length big-endian unsigned byte-array subtraction with borrow
    items.append(_make_item(
        "v10_rev_eval_bignum_sub_borrow",
        "mp_be_subtract_rev",
        """
int64_t mp_be_subtract_rev(const uint8_t *minuend, int m_len, const uint8_t *subtrahend, int s_len, uint8_t *diff_out, int d_len) {
    if (!minuend || !subtrahend || !diff_out || m_len <= 0 || s_len <= 0 || d_len <= 0) return -1;
    int span = m_len;
    if (s_len < span) span = s_len;
    if (d_len < span) span = d_len;
    if (span > 144) span = 144;
    uint32_t borrow = 0U;
    int j = span - 1;
    do {
        int32_t d = (int32_t)minuend[j] - (int32_t)subtrahend[j] - (int32_t)borrow;
        if (d < 0) {
            d += 256;
            borrow = 1U;
        } else {
            borrow = 0U;
        }
        diff_out[j] = (uint8_t)d;
        j--;
    } while (j >= 0);
    uint32_t tag = sub_0010ae40(diff_out, span, borrow);
    uint64_t val = ((uint64_t)diff_out[0] * 367ULL) ^ ((uint64_t)tag << 8) ^ ((uint64_t)borrow << 40);
    return (int64_t)(val & 0x7fffffffffffffffULL);
}
""",
        split="eval",
        extra_deps="extern uint32_t sub_0010ae40(const uint8_t *diff, int span, uint32_t borrow);",
        mock_impl_c="""
uint32_t sub_0010ae40(const uint8_t *diff, int span, uint32_t borrow) {
    uint32_t h = (borrow ? 0xc2b2ae35U : 0x1b873593U);
    if (diff && span > 0) {
        for (int q = 0; q < span; q++) {
            h = (h * 47U) ^ (uint32_t)diff[q];
        }
    }
    __rosetta_trace_record(0xae40U, (uint64_t)(span > 0 ? span : 0), (uint64_t)borrow, (uint64_t)(diff && span > 0 ? diff[0] : 0U));
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ae40": "mp_sub_audit_helper"},
    ))

    # Eval 4: Reverse telemetry threshold & peak scanner
    items.append(_make_item(
        "v10_rev_eval_sensor_peak_scan",
        "telem_rev_threshold_scan",
        """
int telem_rev_threshold_scan(const int *readings, int num_readings, int thresh) {
    if (!readings || num_readings <= 0) return -3;
    int lim = num_readings > 192 ? 192 : num_readings;
    int last_over = -1;
    uint32_t weighted = 0U;
    int r = lim - 1;
    do {
        int val = readings[r];
        if (val >= thresh && last_over < 0) {
            last_over = r;
        }
        uint32_t mag = (uint32_t)val & 0xfffU;
        weighted = (weighted * 23U) ^ (r == 0 ? mag * 379U : mag);
        r--;
    } while (r >= 0);
    uint32_t post = sub_0010ae60(readings, lim, last_over);
    uint32_t comb = (weighted ^ post) + (((uint32_t)readings[0] & 0xfffU) * 293U);
    return (int)(comb & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="extern uint32_t sub_0010ae60(const int *readings, int lim, int last_over);",
        mock_impl_c="""
uint32_t sub_0010ae60(const int *readings, int lim, int last_over) {
    uint32_t x = (uint32_t)(last_over + 19) * 0x7feb352dU;
    if (readings && lim > 0) {
        x ^= ((uint32_t)readings[0] & 0xffffU) * 73U;
    }
    __rosetta_trace_record(0xae60U, (uint64_t)(lim > 0 ? lim : 0), (uint64_t)(uint32_t)last_over, (uint64_t)(readings && lim > 0 ? (uint32_t)readings[0] : 0U));
    return x;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010ae60": "telem_alarm_emit_helper"},
    ))

    # Eval 5: Reverse DMA descriptor ring-tail flush
    items.append(_make_item(
        "v10_rev_eval_dma_desc_drain",
        "dma_flush_descs_rev",
        """
uint32_t dma_flush_descs_rev(const uint32_t *descs, int desc_count, uint32_t *shadow, int shadow_count, uint32_t ctrl_bits) {
    if (!descs || !shadow || desc_count <= 0 || shadow_count <= 0) return 0U;
    int total = desc_count < shadow_count ? desc_count : shadow_count;
    if (total > 112) total = 112;
    uint32_t rolling = ctrl_bits ^ 0x428a2f98U;
    int slot = total - 1;
    do {
        uint32_t entry = (descs[slot] ^ ctrl_bits) + (uint32_t)(slot * 7);
        shadow[slot] = entry;
        rolling = ((rolling << 11) | (rolling >> 21)) ^ entry;
        slot--;
    } while (slot >= 0);
    uint32_t ack = sub_0010ae80(shadow, total, ctrl_bits);
    return (rolling ^ ack) + (shadow[0] * 271U);
}
""",
        split="eval",
        extra_deps="extern uint32_t sub_0010ae80(const uint32_t *shadow, int total, uint32_t ctrl);",
        mock_impl_c="""
uint32_t sub_0010ae80(const uint32_t *shadow, int total, uint32_t ctrl) {
    uint32_t a = ctrl ^ 0x71374491U;
    if (shadow && total > 0) {
        for (int u = 0; u < total; u++) {
            a = (a * 59U) ^ shadow[u];
        }
    }
    __rosetta_trace_record(0xae80U, (uint64_t)(total > 0 ? total : 0), (uint64_t)ctrl, (uint64_t)(shadow && total > 0 ? shadow[0] : 0U));
    return a;
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010ae80": "dma_ring_doorbell_helper"},
    ))

    # Eval 6: Fixed 8-byte SAE J1939 PGN + SPN big-endian wire encoder
    items.append(_make_item(
        "v10_rev_eval_j1939_pgn_be8",
        "j1939_pack_spn_be8",
        """
unsigned int j1939_pack_spn_be8(uint64_t spn_bits, unsigned int pgn_num) {
    uint8_t pgn_oct[8];
    uint64_t shift_reg = spn_bits ^ ((uint64_t)(pgn_num & 0x3ffffU) << 46);
    int k = 7;
    do {
        pgn_oct[k] = (uint8_t)(shift_reg & 0xffULL);
        shift_reg >>= 8;
        k--;
    } while (k >= 0);
    unsigned int tx_rc = sub_0010aea0(pgn_oct, 8, pgn_num);
    unsigned int mix = tx_rc ^ ((unsigned int)pgn_oct[0] * 389U);
    k = 7;
    do {
        mix = (mix * 43U) ^ (unsigned int)pgn_oct[k];
        k--;
    } while (k >= 0);
    return mix + ((unsigned int)pgn_oct[0] << 19);
}
""",
        split="eval",
        extra_deps="extern unsigned int sub_0010aea0(const uint8_t *oct, int sz, unsigned int pgn);",
        mock_impl_c="""
unsigned int sub_0010aea0(const uint8_t *oct, int sz, unsigned int pgn) {
    unsigned int w = pgn ^ 0xb5c0fbcfU;
    if (oct && sz > 0) {
        for (int p = 0; p < sz; p++) {
            w = (w * 71U) + (unsigned int)oct[p];
        }
    }
    __rosetta_trace_record(0xaea0U, (uint64_t)(sz > 0 ? sz : 0), (uint64_t)pgn, (uint64_t)(oct && sz > 0 ? oct[0] : 0U));
    return w;
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010aea0": "j1939_pgn_xmit_helper"},
    ))

    return items

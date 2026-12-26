"""v10 Firmware/Systems C Corpus — Part B (Targets 4 & 5):
1. `v10_multipass_and_helpers` (14 train + 4 dev + 6 eval):
   - Multi-pass TLV / Netlink / I2C / ELF / DHCP / CAN / CBOR / USB / FDT / PTP / UDS / ACPI / CBMEM / LLDP
     byte-stream traversal reusing the same `cur` & `rem` variables with explicit cursor/length reset between passes
     (`cangw.c:FUN_00102870` pattern).
   - Multi-helper `sub_0010XXXX` (`FUN_0010XXXX`) retention & arity preservation (2–4 helpers with 1..4 args).
2. `v10_large_daemon_main` (12 train + 3 dev + 5 eval):
   - Large 4–18 KB `aarch64` Ghidra pseudo-C firmware daemon/CLI dispatchers (`bcmserver`, `isotpserver`,
     `canlogserver`, `j1939acd`, `v4l2`, `cbmem`, `i2c`, `uds`, `spiflash`, `ptp`, `pmic`, `gpio`, `ov518`, etc.)
     with 4 stages: CLI option loop, validation & setup helpers, 8–11 opcode protocol switch, and teardown.
3. `v10_ieee754_float_bits` (12 train + 4 dev + 6 eval):
   - Exact IEEE-754 `double`/`float` FMA/scale arithmetic (`v4l2grab.c:FUN_001027e0` `NEON_fmadd` pattern)
     returning both `double` and integer (`int`/`int64_t`) outputs with strict NaN/Inf/UB safety.

All `sub_0010XXXX` addresses reside exclusively in `0x0010c000`–`0x0010dfff` with zero collisions.
Strictly zero leakage between train, dev, and eval splits.
"""

from __future__ import annotations

from typing import Any


def _make_v10_item(
    base_id: str,
    family: str,
    func_name: str,
    ref_code: str,
    *,
    split: str,
    extra_deps: str = "",
    mock_impl_c: str = "",
    stack_protector: bool = False,
    rename_sub_to_fun: bool = True,
    callee_role_hints: dict[str, str] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    if split not in ("train", "dev", "eval"):
        raise ValueError(f"Invalid split: {split!r}")
    return {
        "base_id": base_id,
        "family": family,
        "orig_func_name": func_name,
        "func_name": func_name,
        "ref_code": ref_code.strip() + "\n",
        "extra_deps": extra_deps.strip(),
        "mock_impl_c": mock_impl_c.strip(),
        "source_slice": f"firmware_v10_{split}",
        "source_repo": f"synth_fw_v10/{family}",
        "license": "MIT",
        "stack_protector": stack_protector,
        "rename_sub_to_fun": rename_sub_to_fun,
        "callee_role_hints": dict(callee_role_hints or {}),
        "tags": list(tags or [family, "firmware_v10", split]),
    }


# =============================================================================
# Family 1: v10_multipass_and_helpers (14 train + 4 dev + 6 eval)
# Address range: sub_0010c000 - sub_0010c6ff
# =============================================================================


def _multipass_train() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # T1: Netlink nlattr CAN gateway rule parser (cangw pattern)
    items.append(_make_v10_item(
        "v10_mp_nlattr_cangw",
        "v10_multipass_and_helpers",
        "parse_cangw_nlattr_stream",
        """
int parse_cangw_nlattr_stream(const uint8_t *buf, int buf_len, uint8_t *out, int out_len, int flags) {
    if (!buf || buf_len < 6 || !out || out_len < 8) return -1;
    int hdr_sz = 2 + (buf[0] & 3);
    if (hdr_sz >= buf_len) return -2;

    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int mod_cnt = 0;
    int flt_cnt = 0;
    uint32_t seen_mask = 0;

    while (rem >= 3) {
        int raw_len = 3 + (cur[0] & 7);
        int alen = sub_0010c000(raw_len);
        if (alen > rem) alen = rem;
        uint8_t nla_type = cur[1] & 0x0f;
        seen_mask |= (1U << nla_type);
        if (nla_type < 6) {
            flt_cnt++;
        } else {
            mod_cnt++;
        }
        cur += alen;
        rem -= alen;
    }

    if (flt_cnt + mod_cnt == 0) return -3;

    /* Explicit Pass 2 cursor/length reset */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int out_pos = 0;
    uint32_t acc = seen_mask ^ (uint32_t)(flags & 0xff);
    int idx = 0;

    while (rem >= 3) {
        int raw_len = 3 + (cur[0] & 7);
        int alen = sub_0010c000(raw_len);
        if (alen > rem) alen = rem;
        uint8_t nla_type = cur[1] & 0x0f;
        int pay_len = alen - 2;
        if (nla_type < 6) {
            uint32_t r = sub_0010c010(nla_type, cur + 2, pay_len, (uint32_t)flags);
            acc = (acc * 33U) ^ r;
        } else {
            int written = sub_0010c020(out + out_pos, out_len - out_pos, cur + 2);
            if (written > 0 && out_pos + written <= out_len) {
                out_pos += written;
            }
            acc ^= (uint32_t)(written + idx * 17);
        }
        idx++;
        cur += alen;
        rem -= alen;
    }

    if (out_pos < out_len) {
        out[out_pos] = (uint8_t)(acc & 0xffU);
    }
    return (int)((acc ^ (uint32_t)(mod_cnt << 4) ^ (uint32_t)flt_cnt) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c000(int raw_len);
extern uint32_t sub_0010c010(uint8_t nla_type, const uint8_t *payload, int pay_len, uint32_t flags);
extern int sub_0010c020(uint8_t *dst, int cap, const uint8_t *src);
""",
        mock_impl_c="""
int sub_0010c000(int raw_len) {
    int aligned = (raw_len + 3) & ~3;
    if (aligned < 4) aligned = 4;
    __rosetta_trace_record(0xc000U, (uint64_t)(uint32_t)raw_len, (uint64_t)(uint32_t)aligned, 0U);
    return aligned;
}
uint32_t sub_0010c010(uint8_t nla_type, const uint8_t *payload, int pay_len, uint32_t flags) {
    uint32_t h = 0x45d9f3bU ^ ((uint32_t)nla_type << 8) ^ (flags & 0xffU);
    if (payload && pay_len > 0) {
        for (int i = 0; i < pay_len; i++) h = (h * 31U) ^ payload[i];
    }
    __rosetta_trace_record(0xc010U, (uint64_t)nla_type, (uint64_t)(uint32_t)pay_len, (uint64_t)h);
    return h;
}
int sub_0010c020(uint8_t *dst, int cap, const uint8_t *src) {
    int w = (dst && src && cap >= 2) ? 2 : 0;
    if (w == 2) {
        dst[0] = (uint8_t)(src[0] ^ 0x5aU);
        dst[1] = (uint8_t)(src[0] + 0x11U);
    }
    __rosetta_trace_record(0xc020U, (uint64_t)(uint32_t)cap, (uint64_t)(uint32_t)w, (uint64_t)(src ? src[0] : 0U));
    return w;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c000": "Align netlink nlattr byte length up to 4-byte boundary",
            "sub_0010c010": "Apply CAN gateway filter rule attribute and return rule hash",
            "sub_0010c020": "Emit CAN modification descriptor into output staging buffer",
        },
        tags=["v10_multipass_and_helpers", "multipass", "netlink", "cangw"],
    ))

    # T2: I2C multi-message TLV batch processor
    items.append(_make_v10_item(
        "v10_mp_i2c_msg_batch",
        "v10_multipass_and_helpers",
        "dispatch_i2c_msg_tlv",
        """
int dispatch_i2c_msg_tlv(const uint8_t *buf, int buf_len, uint8_t *out, int out_len) {
    if (!buf || buf_len < 5 || !out || out_len < 4) return -1;
    int hdr_sz = 1 + (buf[0] & 3);
    if (hdr_sz >= buf_len) return -2;

    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int rd_msgs = 0;
    int wr_msgs = 0;
    int total_xfer = 0;

    while (rem >= 3) {
        uint8_t addr_dir = cur[0];
        int dlen = 1 + (cur[1] & 3);
        if (2 + dlen > rem) dlen = rem - 2;
        if (addr_dir & 1U) rd_msgs++;
        else wr_msgs++;
        total_xfer += dlen;
        cur += 2 + dlen;
        rem -= 2 + dlen;
    }

    if (rd_msgs + wr_msgs == 0) return -3;
    uint8_t *staging = (uint8_t *)sub_0010c040(NULL, (size_t)(total_xfer + 16));
    if (!staging) return -4;

    /* Reset cursor & remaining length for Pass 2 execution */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int stage_pos = 0;
    uint32_t bus_crc = 0x1021U;

    while (rem >= 3) {
        uint8_t addr7 = (uint8_t)((cur[0] >> 1) & 0x7fU);
        int is_read = (int)(cur[0] & 1U);
        int dlen = 1 + (cur[1] & 3);
        if (2 + dlen > rem) dlen = rem - 2;
        uint16_t reg = sub_0010c050((uint16_t)(((uint16_t)cur[1] << 8) | cur[2]));
        int xfer_rc = sub_0010c060(addr7, reg, cur + 2, dlen);
        staging[stage_pos++] = (uint8_t)((xfer_rc ^ is_read) & 0xff);
        bus_crc = ((bus_crc << 3) | (bus_crc >> 29)) ^ (uint32_t)xfer_rc ^ (uint32_t)reg;
        cur += 2 + dlen;
        rem -= 2 + dlen;
    }

    int copy_n = stage_pos < out_len ? stage_pos : out_len;
    memcpy(out, staging, (size_t)copy_n);
    free(staging);
    return (int)((bus_crc + (uint32_t)(rd_msgs * 19 + wr_msgs * 7)) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern void *sub_0010c040(void *old_ptr, size_t need_bytes);
extern uint16_t sub_0010c050(uint16_t raw_reg);
extern int sub_0010c060(uint8_t addr7, uint16_t reg, const uint8_t *data, int len);
""",
        mock_impl_c="""
void *sub_0010c040(void *old_ptr, size_t need_bytes) {
    size_t cap = (need_bytes < 32U) ? 32U : need_bytes + 16U;
    __rosetta_trace_record(0xc040U, (uint64_t)(old_ptr != NULL), (uint64_t)need_bytes, (uint64_t)cap);
    return realloc(old_ptr, cap);
}
uint16_t sub_0010c050(uint16_t raw_reg) {
    uint16_t sw = (uint16_t)((raw_reg >> 8) | (raw_reg << 8));
    __rosetta_trace_record(0xc050U, (uint64_t)raw_reg, (uint64_t)sw, 0U);
    return sw;
}
int sub_0010c060(uint8_t addr7, uint16_t reg, const uint8_t *data, int len) {
    uint32_t s = (uint32_t)addr7 * 13U + (uint32_t)reg;
    if (data && len > 0) {
        for (int i = 0; i < len; i++) s = (s * 17U) ^ data[i];
    }
    __rosetta_trace_record(0xc060U, (uint64_t)addr7, (uint64_t)reg, (uint64_t)(uint32_t)len);
    return (int)(s & 0xffffU);
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "i2c"],
    ))

    # T3: ELF firmware note section scanner
    items.append(_make_v10_item(
        "v10_mp_elf_notes",
        "v10_multipass_and_helpers",
        "scan_firmware_elf_notes",
        """
int scan_firmware_elf_notes(const uint8_t *buf, int buf_len, int want_vendor) {
    if (!buf || buf_len < 8) return -1;
    int hdr_sz = 4;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int note_cnt = 0;
    int has_build_id = 0;
    uint32_t type_or = 0;

    while (rem >= 4) {
        int namesz = 1 + (cur[0] & 3);
        int descsz = 1 + (cur[1] & 3);
        uint8_t ntype = cur[2] & 0x07U;
        int step = 3 + namesz + descsz;
        if (step > rem) step = rem;
        note_cnt++;
        type_or |= (1U << ntype);
        if (ntype == 3U) has_build_id = 1;
        cur += step;
        rem -= step;
    }

    if (note_cnt == 0) return -2;

    /* Reset cursor and remaining length for Pass 2 digesting */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    uint32_t digest = 0x811c9dc5U ^ (uint32_t)(has_build_id ? 0x55aaU : 0x1122U);

    while (rem >= 4) {
        int namesz = 1 + (cur[0] & 3);
        int descsz = 1 + (cur[1] & 3);
        uint8_t ntype = cur[2] & 0x07U;
        int step = 3 + namesz + descsz;
        if (step > rem) step = rem;
        int norm_type = sub_0010c080((int)ntype);
        int vendor_ok = sub_0010c090(cur + 3, want_vendor);
        int desc_off = (3 + namesz < step) ? (3 + namesz) : 3;
        uint32_t d = sub_0010c0a0(cur + desc_off, step - desc_off, (uint32_t)(norm_type + vendor_ok));
        digest = (digest ^ d) * 16777619U;
        cur += step;
        rem -= step;
    }

    return (int)((digest ^ type_or ^ (uint32_t)note_cnt) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c080(int raw_type);
extern int sub_0010c090(const uint8_t *name_ptr, int want_vendor);
extern uint32_t sub_0010c0a0(const uint8_t *desc, int desc_len, uint32_t salt);
""",
        mock_impl_c="""
int sub_0010c080(int raw_type) {
    int norm = (raw_type & 7) + 1;
    __rosetta_trace_record(0xc080U, (uint64_t)(uint32_t)raw_type, (uint64_t)(uint32_t)norm, 0U);
    return norm;
}
int sub_0010c090(const uint8_t *name_ptr, int want_vendor) {
    int b = name_ptr ? (int)name_ptr[0] : 0;
    int match = ((b ^ want_vendor) & 3) == 0 ? 1 : 0;
    __rosetta_trace_record(0xc090U, (uint64_t)(uint32_t)b, (uint64_t)(uint32_t)want_vendor, (uint64_t)(uint32_t)match);
    return match;
}
uint32_t sub_0010c0a0(const uint8_t *desc, int desc_len, uint32_t salt) {
    uint32_t h = 0x9e3779b9U ^ salt;
    if (desc && desc_len > 0) {
        for (int i = 0; i < desc_len; i++) h = (h * 131U) ^ desc[i];
    }
    __rosetta_trace_record(0xc0a0U, (uint64_t)(uint32_t)desc_len, (uint64_t)salt, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c080": "Normalize ELF note type code to canonical range",
            "sub_0010c090": "Check whether ELF note vendor prefix matches expected vendor ID",
            "sub_0010c0a0": "Hash ELF note descriptor payload with salt",
        },
        tags=["v10_multipass_and_helpers", "multipass", "elf"],
    ))

    # T4: DHCPv4 option stream parser (3 passes!)
    items.append(_make_v10_item(
        "v10_mp_dhcp_opts",
        "v10_multipass_and_helpers",
        "extract_dhcp_option_table",
        """
int extract_dhcp_option_table(const uint8_t *buf, int buf_len, uint8_t *out, int out_len) {
    if (!buf || buf_len < 6 || !out || out_len < 8) return -1;
    int hdr_sz = 2;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int opt_cnt = 0;
    int msg_type = 1;

    /* Pass 1: count options and locate message-type option */
    while (rem >= 2) {
        uint8_t code = cur[0] & 0x3fU;
        int olen = 1 + (cur[1] & 3);
        if (2 + olen > rem) olen = rem - 2;
        if (code == 53U && olen >= 1) msg_type = (cur[2] & 7) + 1;
        opt_cnt++;
        cur += 2 + olen;
        rem -= 2 + olen;
    }
    if (opt_cnt == 0) return -2;

    /* Pass 2 reset: fold IPv4 address options */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    uint32_t ip_fold = (uint32_t)msg_type * 0x10101U;
    while (rem >= 2) {
        uint8_t code = cur[0] & 0x3fU;
        int olen = 1 + (cur[1] & 3);
        if (2 + olen > rem) olen = rem - 2;
        if (code < 24U && olen >= 1) {
            ip_fold ^= sub_0010c0c0(cur + 2, olen);
        }
        cur += 2 + olen;
        rem -= 2 + olen;
    }

    /* Pass 3 reset: apply lease & vendor options */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int lease_acc = 0;
    while (rem >= 2) {
        uint8_t code = cur[0] & 0x3fU;
        int olen = 1 + (cur[1] & 3);
        if (2 + olen > rem) olen = rem - 2;
        int clamped = sub_0010c0d0((int)code);
        int delta = sub_0010c0e0(clamped, cur + 2, olen);
        lease_acc += delta;
        cur += 2 + olen;
        rem -= 2 + olen;
    }

    out[0] = (uint8_t)(ip_fold & 0xffU);
    out[1] = (uint8_t)((ip_fold >> 8) & 0xffU);
    out[2] = (uint8_t)(opt_cnt & 0xff);
    out[3] = (uint8_t)(msg_type & 0xff);
    return (int)(((uint32_t)lease_acc ^ ip_fold ^ (uint32_t)opt_cnt) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010c0c0(const uint8_t *octets, int n);
extern int sub_0010c0d0(int opt_code);
extern int sub_0010c0e0(int norm_code, const uint8_t *val, int vlen);
""",
        mock_impl_c="""
uint32_t sub_0010c0c0(const uint8_t *octets, int n) {
    uint32_t v = 0x2468ace0U;
    if (octets && n > 0) {
        for (int i = 0; i < n; i++) v = ((v << 5) | (v >> 27)) ^ octets[i];
    }
    __rosetta_trace_record(0xc0c0U, (uint64_t)(uint32_t)n, (uint64_t)v, 0U);
    return v;
}
int sub_0010c0d0(int opt_code) {
    int c = opt_code < 1 ? 1 : (opt_code > 60 ? 60 : opt_code);
    __rosetta_trace_record(0xc0d0U, (uint64_t)(uint32_t)opt_code, (uint64_t)(uint32_t)c, 0U);
    return c;
}
int sub_0010c0e0(int norm_code, const uint8_t *val, int vlen) {
    int acc = norm_code * 7;
    if (val && vlen > 0) {
        for (int i = 0; i < vlen; i++) acc += (int)val[i];
    }
    __rosetta_trace_record(0xc0e0U, (uint64_t)(uint32_t)norm_code, (uint64_t)(uint32_t)vlen, (uint64_t)(uint32_t)acc);
    return acc & 0x3fff;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "3pass", "dhcp"],
    ))

    # T5: CAN acceptance filter list compiler
    items.append(_make_v10_item(
        "v10_mp_can_filter_set",
        "v10_multipass_and_helpers",
        "compile_can_filter_stream",
        """
int compile_can_filter_stream(const uint8_t *buf, int buf_len, uint32_t *slots, int n_slots) {
    if (!buf || buf_len < 6 || !slots || n_slots < 2) return -1;
    int hdr_sz = 2;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int std_cnt = 0;
    int ext_cnt = 0;

    while (rem >= 4) {
        uint8_t flg = cur[0];
        if (flg & 0x80U) ext_cnt++;
        else std_cnt++;
        int rec_sz = (flg & 0x40U) ? 6 : 4;
        if (rec_sz > rem) rec_sz = rem;
        cur += rec_sz;
        rem -= rec_sz;
    }

    if (std_cnt + ext_cnt == 0) return -2;

    /* Reset cursor and remaining length for Pass 2 slot programming */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int slot_idx = 0;
    uint32_t hw_sig = (uint32_t)((std_cnt << 8) | (ext_cnt & 0xff));

    while (rem >= 4 && slot_idx < n_slots) {
        uint8_t flg = cur[0];
        int rec_sz = (flg & 0x40U) ? 6 : 4;
        if (rec_sz > rem) rec_sz = rem;
        uint32_t raw_id = ((uint32_t)cur[1] << 16) | ((uint32_t)cur[2] << 8) | cur[3];
        uint32_t raw_mask = (rec_sz >= 6) ? (((uint32_t)cur[4] << 8) | cur[5]) : 0x7ffU;
        uint32_t norm = sub_0010c100(raw_id, raw_mask);
        int prio = sub_0010c110((int)(flg & 0x1fU));
        uint32_t programmed = sub_0010c120(slot_idx, norm, prio, (int)(flg >> 7));
        slots[slot_idx++] = programmed;
        hw_sig ^= ((programmed << 5) | (programmed >> 27));
        cur += rec_sz;
        rem -= rec_sz;
    }

    return (int)(hw_sig & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010c100(uint32_t raw_id, uint32_t raw_mask);
extern int sub_0010c110(int raw_prio);
extern uint32_t sub_0010c120(int slot_idx, uint32_t norm_filter, int prio, int is_ext);
""",
        mock_impl_c="""
uint32_t sub_0010c100(uint32_t raw_id, uint32_t raw_mask) {
    uint32_t out = (raw_id & 0x1fffffffU) ^ ((raw_mask & 0xffffU) << 3);
    __rosetta_trace_record(0xc100U, (uint64_t)raw_id, (uint64_t)raw_mask, (uint64_t)out);
    return out;
}
int sub_0010c110(int raw_prio) {
    int p = (raw_prio & 7) + 1;
    __rosetta_trace_record(0xc110U, (uint64_t)(uint32_t)raw_prio, (uint64_t)(uint32_t)p, 0U);
    return p;
}
uint32_t sub_0010c120(int slot_idx, uint32_t norm_filter, int prio, int is_ext) {
    uint32_t v = norm_filter ^ ((uint32_t)slot_idx * 0x1003U) ^ ((uint32_t)prio << 24) ^ ((uint32_t)(is_ext & 1) << 30);
    __rosetta_trace_record(0xc120U, (uint64_t)(uint32_t)slot_idx, (uint64_t)norm_filter, (uint64_t)(uint32_t)((prio << 1) | (is_ext & 1)));
    return v;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c100": "Normalize CAN identifier and acceptance mask pair",
            "sub_0010c110": "Map raw filter flags into hardware priority class 1..8",
            "sub_0010c120": "Commit compiled CAN filter word to hardware slot",
        },
        tags=["v10_multipass_and_helpers", "multipass", "can"],
    ))

    # T6: Compact CBOR-like sensor record decoder
    items.append(_make_v10_item(
        "v10_mp_cbor_sensor",
        "v10_multipass_and_helpers",
        "decode_cbor_telemetry_frame",
        """
int decode_cbor_telemetry_frame(const uint8_t *buf, int buf_len, int *ring, int ring_cap) {
    if (!buf || buf_len < 5 || !ring || ring_cap < 2) return -1;
    int hdr_sz = 1 + (buf[0] & 1);
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int samples = 0;
    int maj_hist[4] = {0, 0, 0, 0};

    while (rem >= 2) {
        uint8_t ib = cur[0];
        int maj = (ib >> 6) & 3;
        int vlen = 1 + (ib & 3);
        if (1 + vlen > rem) vlen = rem - 1;
        maj_hist[maj]++;
        samples++;
        cur += 1 + vlen;
        rem -= 1 + vlen;
    }

    if (samples == 0) return -2;

    /* Reset cursor and remaining length for Pass 2 calibration */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int rpos = 0;
    int64_t total = 0;

    while (rem >= 2) {
        uint8_t ib = cur[0];
        int chan = (ib >> 4) & 0x0f;
        int vlen = 1 + (ib & 3);
        if (1 + vlen > rem) vlen = rem - 1;
        uint32_t uval = 0;
        for (int k = 0; k < vlen; k++) {
            uval = (uval << 8) | cur[1 + k];
        }
        int zz = sub_0010c140(uval);
        int cal = sub_0010c150(chan, zz, maj_hist[chan & 3]);
        rpos = sub_0010c160(ring, ring_cap, rpos, cal);
        total += cal;
        cur += 1 + vlen;
        rem -= 1 + vlen;
    }

    return (int)(((uint64_t)total ^ (uint64_t)(samples * 29 + rpos)) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c140(uint32_t enc);
extern int sub_0010c150(int chan, int raw_val, int hist_cnt);
extern int sub_0010c160(int *ring, int cap, int pos, int value);
""",
        mock_impl_c="""
int sub_0010c140(uint32_t enc) {
    uint32_t dec = (enc >> 1) ^ (uint32_t)(-(int32_t)(enc & 1U));
    int out = (int)(dec & 0xffffU) - 0x8000;
    __rosetta_trace_record(0xc140U, (uint64_t)enc, (uint64_t)(uint32_t)out, 0U);
    return out;
}
int sub_0010c150(int chan, int raw_val, int hist_cnt) {
    int64_t v = (int64_t)raw_val * (int64_t)(chan + 3) + (int64_t)(hist_cnt * 11);
    int res = (int)(v & 0x1ffff);
    __rosetta_trace_record(0xc150U, (uint64_t)(uint32_t)chan, (uint64_t)(uint32_t)raw_val, (uint64_t)(uint32_t)res);
    return res;
}
int sub_0010c160(int *ring, int cap, int pos, int value) {
    int next = pos;
    if (ring && cap > 0) {
        int idx = pos % cap;
        if (idx < 0) idx += cap;
        ring[idx] = value;
        next = (idx + 1) % cap;
    }
    __rosetta_trace_record(0xc160U, (uint64_t)(uint32_t)cap, (uint64_t)(uint32_t)pos, (uint64_t)(uint32_t)value);
    return next;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "cbor"],
    ))

    # T7: USB configuration descriptor chain walker
    items.append(_make_v10_item(
        "v10_mp_usb_desc_chain",
        "v10_multipass_and_helpers",
        "walk_usb_descriptor_chain",
        """
int walk_usb_descriptor_chain(const uint8_t *buf, int buf_len, int speed_class) {
    if (!buf || buf_len < 6) return -1;
    int hdr_sz = 2;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int if_cnt = 0;
    int ep_cnt = 0;

    while (rem >= 3) {
        int dlen = 3 + (cur[0] & 3);
        if (dlen > rem) dlen = rem;
        uint8_t dtype = cur[1] & 0x07U;
        if (dtype == 4U) if_cnt++;
        else if (dtype == 5U) ep_cnt++;
        cur += dlen;
        rem -= dlen;
    }

    if (if_cnt == 0 && ep_cnt == 0) {
        if_cnt = 1;
    }

    /* Reset cursor and remaining length for Pass 2 endpoint allocation */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    uint32_t bw_acc = (uint32_t)(if_cnt * 13 + ep_cnt * 29);
    int cur_if = 0;

    while (rem >= 3) {
        int dlen = 3 + (cur[0] & 3);
        if (dlen > rem) dlen = rem;
        uint8_t dtype = cur[1] & 0x07U;
        if (dtype == 4U) {
            cur_if = (cur[2] & 0x0f);
        } else {
            int ep_ok = sub_0010c180(cur[2]);
            int pipe = sub_0010c190(cur_if, ep_ok, (int)(dtype & 3U));
            int bw = sub_0010c1a0(pipe, dlen, speed_class & 3, (int)cur[2]);
            bw_acc = ((bw_acc << 4) | (bw_acc >> 28)) ^ (uint32_t)bw;
        }
        cur += dlen;
        rem -= dlen;
    }

    return (int)(bw_acc & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c180(uint8_t ep_addr);
extern int sub_0010c190(int iface_num, int ep_id, int xfer_type);
extern int sub_0010c1a0(int pipe_id, int desc_len, int speed, int raw_attr);
""",
        mock_impl_c="""
int sub_0010c180(uint8_t ep_addr) {
    int ep = (int)(ep_addr & 0x0fU) + ((ep_addr & 0x80U) ? 16 : 0);
    __rosetta_trace_record(0xc180U, (uint64_t)ep_addr, (uint64_t)(uint32_t)ep, 0U);
    return ep;
}
int sub_0010c190(int iface_num, int ep_id, int xfer_type) {
    int pipe = ((iface_num & 0x0f) << 8) | ((ep_id & 0x1f) << 2) | (xfer_type & 3);
    __rosetta_trace_record(0xc190U, (uint64_t)(uint32_t)iface_num, (uint64_t)(uint32_t)ep_id, (uint64_t)(uint32_t)pipe);
    return pipe;
}
int sub_0010c1a0(int pipe_id, int desc_len, int speed, int raw_attr) {
    int bw = (desc_len * 8 + (raw_attr & 0x3f)) * (speed + 1) + (pipe_id & 0xff);
    __rosetta_trace_record(0xc1a0U, (uint64_t)(uint32_t)pipe_id, (uint64_t)(uint32_t)speed, (uint64_t)(uint32_t)bw);
    return bw;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c180": "Validate and normalize USB bEndpointAddress into 0..31 index",
            "sub_0010c190": "Allocate USB pipe handle for interface, endpoint, and transfer mode",
            "sub_0010c1a0": "Reserve host-controller microframe bandwidth for pipe",
        },
        tags=["v10_multipass_and_helpers", "multipass", "usb"],
    ))

    # T8: BLE advertising AD-structure TLV filter
    items.append(_make_v10_item(
        "v10_mp_ble_adv_tlv",
        "v10_multipass_and_helpers",
        "filter_ble_adv_records",
        """
int filter_ble_adv_records(const uint8_t *buf, int buf_len, uint8_t *out, int out_len, int want_uuid) {
    if (!buf || buf_len < 5 || !out || out_len < 4) return -1;
    int hdr_sz = 1;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int ad_cnt = 0;
    int has_mfg = 0;

    while (rem >= 2) {
        int ad_len = 1 + (cur[0] & 3);
        if (1 + ad_len > rem) ad_len = rem - 1;
        uint8_t ad_type = cur[1];
        if ((ad_type & 0x0fU) == 0x0fU) has_mfg = 1;
        ad_cnt++;
        cur += 1 + ad_len;
        rem -= 1 + ad_len;
    }

    if (ad_cnt == 0) return -2;

    /* Reset cursor and remaining length for Pass 2 filtering */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    uint32_t crc = 0x555555U ^ (uint32_t)(has_mfg ? 0xa5a5U : 0x1357U);
    int opos = 0;

    while (rem >= 2) {
        int ad_len = 1 + (cur[0] & 3);
        if (1 + ad_len > rem) ad_len = rem - 1;
        uint8_t ad_type = cur[1];
        int pwr = sub_0010c1c0((int)(int8_t)ad_type);
        crc = sub_0010c1d0(crc, cur + 1, ad_len);
        int matched = sub_0010c1e0(cur + 1, ad_len, want_uuid);
        if (opos < out_len) {
            out[opos++] = (uint8_t)((matched ^ pwr) & 0xff);
        }
        cur += 1 + ad_len;
        rem -= 1 + ad_len;
    }

    return (int)((crc ^ (uint32_t)(ad_cnt * 41 + opos)) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c1c0(int tx_power);
extern uint32_t sub_0010c1d0(uint32_t crc_in, const uint8_t *data, int n);
extern int sub_0010c1e0(const uint8_t *ad_body, int n, int want_uuid);
""",
        mock_impl_c="""
int sub_0010c1c0(int tx_power) {
    int c = tx_power < -40 ? -40 : (tx_power > 20 ? 20 : tx_power);
    __rosetta_trace_record(0xc1c0U, (uint64_t)(uint32_t)tx_power, (uint64_t)(uint32_t)c, 0U);
    return c + 40;
}
uint32_t sub_0010c1d0(uint32_t crc_in, const uint8_t *data, int n) {
    uint32_t c = crc_in;
    if (data && n > 0) {
        for (int i = 0; i < n; i++) c = ((c << 7) | (c >> 25)) ^ (uint32_t)data[i] * 0x1000193U;
    }
    __rosetta_trace_record(0xc1d0U, (uint64_t)crc_in, (uint64_t)(uint32_t)n, (uint64_t)c);
    return c;
}
int sub_0010c1e0(const uint8_t *ad_body, int n, int want_uuid) {
    int score = (ad_body && n > 0) ? ((int)ad_body[0] ^ (want_uuid & 0xff)) : 0;
    __rosetta_trace_record(0xc1e0U, (uint64_t)(uint32_t)n, (uint64_t)(uint32_t)want_uuid, (uint64_t)(uint32_t)score);
    return score & 0x7f;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "ble"],
    ))

    # T9: Flattened Device Tree property block auditor (3 passes)
    items.append(_make_v10_item(
        "v10_mp_fdt_prop_scan",
        "v10_multipass_and_helpers",
        "audit_fdt_property_block",
        """
int audit_fdt_property_block(const uint8_t *buf, int buf_len, uint32_t *reg_out, int reg_cap) {
    if (!buf || buf_len < 8 || !reg_out || reg_cap < 2) return -1;
    int hdr_sz = 4;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int prop_cnt = 0;
    int total_cells = 0;

    /* Pass 1: count properties and sum cell widths */
    while (rem >= 4) {
        int plen = 2 + (cur[0] & 3);
        int step = 2 + plen;
        if (step > rem) step = rem;
        prop_cnt++;
        total_cells += plen;
        cur += step;
        rem -= step;
    }
    if (prop_cnt == 0) return -2;

    /* Pass 2 reset: extract swapped cell words */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int ridx = 0;
    uint32_t cell_xor = 0;
    while (rem >= 4) {
        int plen = 2 + (cur[0] & 3);
        int step = 2 + plen;
        if (step > rem) step = rem;
        uint32_t w = sub_0010c200(cur + 2, step - 2);
        cell_xor ^= w;
        if (ridx < reg_cap) reg_out[ridx++] = w;
        cur += step;
        rem -= step;
    }

    /* Pass 3 reset: check phandles and register node summary */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    uint32_t audit_acc = cell_xor ^ (uint32_t)total_cells;
    while (rem >= 4) {
        int plen = 2 + (cur[0] & 3);
        int step = 2 + plen;
        if (step > rem) step = rem;
        int ph_ok = sub_0010c210((int)cur[1]);
        uint32_t reg_id = sub_0010c220(cur[1], step - 2, ph_ok);
        audit_acc = (audit_acc * 37U) ^ reg_id;
        cur += step;
        rem -= step;
    }

    return (int)((audit_acc ^ (uint32_t)prop_cnt) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010c200(const uint8_t *cell_bytes, int n);
extern int sub_0010c210(int phandle_hint);
extern uint32_t sub_0010c220(uint8_t name_off, int prop_len, int ph_valid);
""",
        mock_impl_c="""
uint32_t sub_0010c200(const uint8_t *cell_bytes, int n) {
    uint32_t w = 0;
    if (cell_bytes && n > 0) {
        int lim = n > 4 ? 4 : n;
        for (int i = 0; i < lim; i++) w = (w << 8) | cell_bytes[i];
    }
    __rosetta_trace_record(0xc200U, (uint64_t)(uint32_t)n, (uint64_t)w, 0U);
    return w;
}
int sub_0010c210(int phandle_hint) {
    int ok = (phandle_hint != 0 && phandle_hint != 0xff) ? 1 : 0;
    __rosetta_trace_record(0xc210U, (uint64_t)(uint32_t)phandle_hint, (uint64_t)(uint32_t)ok, 0U);
    return ok;
}
uint32_t sub_0010c220(uint8_t name_off, int prop_len, int ph_valid) {
    uint32_t v = ((uint32_t)name_off << 8) ^ (uint32_t)(prop_len * 23) ^ (uint32_t)(ph_valid * 0x55);
    __rosetta_trace_record(0xc220U, (uint64_t)name_off, (uint64_t)(uint32_t)prop_len, (uint64_t)v);
    return v;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c200": "Decode big-endian FDT 32-bit cell word from property bytes",
            "sub_0010c210": "Validate device-tree phandle reference byte",
            "sub_0010c220": "Register audited FDT property descriptor and return token",
        },
        tags=["v10_multipass_and_helpers", "multipass", "3pass", "fdt"],
    ))

    # T10: IEEE 1588 PTPv2 trailing TLV processor
    items.append(_make_v10_item(
        "v10_mp_ptp_tlv_sync",
        "v10_multipass_and_helpers",
        "process_ptp_tlv_suffix",
        """
int process_ptp_tlv_suffix(const uint8_t *buf, int buf_len, int domain_id) {
    if (!buf || buf_len < 6) return -1;
    int hdr_sz = 2;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int org_cnt = 0;
    int trace_cnt = 0;

    while (rem >= 4) {
        uint8_t ttype = cur[0] & 0x0fU;
        int tlen = 2 + ((cur[1] & 3) * 2);
        if (2 + tlen > rem) tlen = rem - 2;
        if (ttype == 3U) org_cnt++;
        else trace_cnt++;
        cur += 2 + tlen;
        rem -= 2 + tlen;
    }

    int dom_ok = sub_0010c240(domain_id);

    /* Reset cursor and remaining length for Pass 2 clock adjustment */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int64_t corr_acc = (int64_t)dom_ok * 17;
    int hops = 0;

    while (rem >= 4) {
        uint8_t ttype = cur[0] & 0x0fU;
        int tlen = 2 + ((cur[1] & 3) * 2);
        if (2 + tlen > rem) tlen = rem - 2;
        int64_t delta = sub_0010c250((int)ttype, cur + 2, tlen);
        corr_acc += delta;
        hops++;
        if ((ttype & 1U) == 0U) {
            corr_acc ^= (int64_t)sub_0010c260(dom_ok, hops, (int)ttype, (int)(corr_acc & 0xfff));
        }
        cur += 2 + tlen;
        rem -= 2 + tlen;
    }

    return (int)(((uint64_t)corr_acc ^ (uint64_t)(org_cnt * 7 + trace_cnt * 13)) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c240(int domain_id);
extern int64_t sub_0010c250(int tlv_type, const uint8_t *body, int len);
extern uint32_t sub_0010c260(int dom, int hops, int tlv_type, int corr_lo);
""",
        mock_impl_c="""
int sub_0010c240(int domain_id) {
    int d = domain_id & 0x7f;
    __rosetta_trace_record(0xc240U, (uint64_t)(uint32_t)domain_id, (uint64_t)(uint32_t)d, 0U);
    return d;
}
int64_t sub_0010c250(int tlv_type, const uint8_t *body, int len) {
    int64_t s = (int64_t)tlv_type * 31;
    if (body && len > 0) {
        for (int i = 0; i < len; i++) s += (int64_t)body[i] * (i + 1);
    }
    __rosetta_trace_record(0xc250U, (uint64_t)(uint32_t)tlv_type, (uint64_t)(uint32_t)len, (uint64_t)s);
    return s;
}
uint32_t sub_0010c260(int dom, int hops, int tlv_type, int corr_lo) {
    uint32_t g = ((uint32_t)dom << 12) ^ ((uint32_t)hops << 6) ^ (uint32_t)tlv_type ^ (uint32_t)corr_lo;
    __rosetta_trace_record(0xc260U, (uint64_t)(uint32_t)dom, (uint64_t)(uint32_t)hops, (uint64_t)g);
    return g;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "ptp"],
    ))

    # T11: Automotive UDS 0x22 DID response unpacker
    items.append(_make_v10_item(
        "v10_mp_uds_did_pack",
        "v10_multipass_and_helpers",
        "unpack_uds_did_response",
        """
int unpack_uds_did_response(const uint8_t *buf, int buf_len, uint8_t *out, int out_len) {
    if (!buf || buf_len < 5 || !out || out_len < 4) return -1;
    int hdr_sz = 1;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int did_cnt = 0;
    int val_bytes = 0;

    while (rem >= 3) {
        int vlen = 1 + (cur[1] & 3);
        if (2 + vlen > rem) vlen = rem - 2;
        did_cnt++;
        val_bytes += vlen;
        cur += 2 + vlen;
        rem -= 2 + vlen;
    }

    if (did_cnt == 0) return -2;
    uint32_t *table = (uint32_t *)sub_0010c280(NULL, (size_t)did_cnt);
    if (!table) return -3;

    /* Reset cursor and remaining length for Pass 2 DID decode */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int idx = 0;
    uint32_t sum = (uint32_t)val_bytes;

    while (rem >= 3 && idx < did_cnt) {
        uint16_t did = (uint16_t)(((uint16_t)cur[0] << 8) | cur[1]);
        int vlen = 1 + (cur[1] & 3);
        if (2 + vlen > rem) vlen = rem - 2;
        int valid = sub_0010c290(did);
        uint32_t item = sub_0010c2a0(did, cur + 2, vlen, valid);
        table[idx++] = item;
        sum = (sum * 29U) ^ item;
        cur += 2 + vlen;
        rem -= 2 + vlen;
    }

    int opos = 0;
    for (int i = 0; i < idx && opos + 2 <= out_len; i++) {
        out[opos++] = (uint8_t)(table[i] & 0xffU);
        out[opos++] = (uint8_t)((table[i] >> 8) & 0xffU);
    }
    free(table);
    return (int)(sum & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern void *sub_0010c280(void *old_tbl, size_t n_items);
extern int sub_0010c290(uint16_t did);
extern uint32_t sub_0010c2a0(uint16_t did, const uint8_t *val, int vlen, int valid);
""",
        mock_impl_c="""
void *sub_0010c280(void *old_tbl, size_t n_items) {
    size_t alloc_n = (n_items + 4U) * sizeof(uint32_t);
    __rosetta_trace_record(0xc280U, (uint64_t)(old_tbl != NULL), (uint64_t)n_items, (uint64_t)alloc_n);
    return realloc(old_tbl, alloc_n);
}
int sub_0010c290(uint16_t did) {
    int ok = ((did & 0xf000U) != 0xf000U) ? 1 : 2;
    __rosetta_trace_record(0xc290U, (uint64_t)did, (uint64_t)(uint32_t)ok, 0U);
    return ok;
}
uint32_t sub_0010c2a0(uint16_t did, const uint8_t *val, int vlen, int valid) {
    uint32_t h = ((uint32_t)did << 4) ^ (uint32_t)valid;
    if (val && vlen > 0) {
        for (int i = 0; i < vlen; i++) h = (h * 19U) ^ val[i];
    }
    __rosetta_trace_record(0xc2a0U, (uint64_t)did, (uint64_t)(uint32_t)vlen, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c280": "Grow UDS decoded DID table buffer via realloc",
            "sub_0010c290": "Classify 16-bit UDS DID standard vs manufacturer range",
            "sub_0010c2a0": "Decode and pack a single UDS DID record into 32-bit summary",
        },
        tags=["v10_multipass_and_helpers", "multipass", "uds"],
    ))

    # T12: ACPI MADT interrupt controller subtable walker
    items.append(_make_v10_item(
        "v10_mp_acpi_madt_walk",
        "v10_multipass_and_helpers",
        "enumerate_madt_subtables",
        """
int enumerate_madt_subtables(const uint8_t *buf, int buf_len, int max_cpus) {
    if (!buf || buf_len < 8) return -1;
    int hdr_sz = 4;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int lapic_cnt = 0;
    int iso_cnt = 0;
    int max_id = 0;

    while (rem >= 3) {
        uint8_t stype = cur[0] & 3U;
        int slen = 3 + (cur[1] & 3);
        if (slen > rem) slen = rem;
        if (stype == 0U) {
            lapic_cnt++;
            if ((int)cur[2] > max_id) max_id = (int)cur[2];
        } else if (stype == 2U) {
            iso_cnt++;
        }
        cur += slen;
        rem -= slen;
    }

    if (lapic_cnt + iso_cnt == 0) lapic_cnt = 1;

    /* Reset cursor and remaining length for Pass 2 IRQ mapping */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    uint32_t map_acc = (uint32_t)((max_id << 8) ^ (max_cpus & 0xff));

    while (rem >= 3) {
        uint8_t stype = cur[0] & 3U;
        int slen = 3 + (cur[1] & 3);
        if (slen > rem) slen = rem;
        int pol = sub_0010c2c0((int)(cur[2] & 0x0fU));
        int flg = sub_0010c2d0((int)stype, (int)cur[2]);
        uint32_t gsi = sub_0010c2e0((int)stype, flg, pol);
        map_acc = ((map_acc << 5) | (map_acc >> 27)) ^ gsi;
        cur += slen;
        rem -= slen;
    }

    return (int)((map_acc ^ (uint32_t)(lapic_cnt * 11 + iso_cnt * 23)) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c2c0(int raw_pol);
extern int sub_0010c2d0(int subtable_type, int raw_flags);
extern uint32_t sub_0010c2e0(int subtable_type, int flags, int polarity);
""",
        mock_impl_c="""
int sub_0010c2c0(int raw_pol) {
    int p = (raw_pol & 3) == 3 ? 2 : (raw_pol & 3);
    __rosetta_trace_record(0xc2c0U, (uint64_t)(uint32_t)raw_pol, (uint64_t)(uint32_t)p, 0U);
    return p;
}
int sub_0010c2d0(int subtable_type, int raw_flags) {
    int f = ((subtable_type & 3) << 4) | (raw_flags & 0x0f);
    __rosetta_trace_record(0xc2d0U, (uint64_t)(uint32_t)subtable_type, (uint64_t)(uint32_t)raw_flags, (uint64_t)(uint32_t)f);
    return f;
}
uint32_t sub_0010c2e0(int subtable_type, int flags, int polarity) {
    uint32_t g = (uint32_t)((flags * 17 + polarity * 5 + subtable_type * 3) & 0xffff);
    __rosetta_trace_record(0xc2e0U, (uint64_t)(uint32_t)subtable_type, (uint64_t)(uint32_t)flags, (uint64_t)g);
    return g;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "acpi"],
    ))

    # T13: Coreboot CBMEM record table indexer
    items.append(_make_v10_item(
        "v10_mp_cbmem_entries",
        "v10_multipass_and_helpers",
        "index_cbmem_table_records",
        """
int index_cbmem_table_records(const uint8_t *buf, int buf_len, uint32_t *dir_out, int dir_cap) {
    if (!buf || buf_len < 6 || !dir_out || dir_cap < 2) return -1;
    int hdr_sz = 2;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    int entries = 0;
    int footprint = 0;

    while (rem >= 4) {
        int elen = 2 + (cur[1] & 3);
        int step = 2 + elen;
        if (step > rem) step = rem;
        entries++;
        footprint += step;
        cur += step;
        rem -= step;
    }

    if (entries == 0) return -2;

    /* Reset cursor and remaining length for Pass 2 directory population */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int slot = 0;
    uint32_t root_hash = (uint32_t)footprint * 0x9e37U;

    while (rem >= 4) {
        uint8_t tag = cur[0];
        int elen = 2 + (cur[1] & 3);
        int step = 2 + elen;
        if (step > rem) step = rem;
        int ok = sub_0010c300(tag);
        uint32_t h = sub_0010c310(cur + 2, step - 2, (uint32_t)ok);
        uint32_t rec = sub_0010c320(slot, tag, h, step);
        if (slot < dir_cap) dir_out[slot] = rec;
        slot++;
        root_hash ^= ((rec << 7) | (rec >> 25));
        cur += step;
        rem -= step;
    }

    return (int)((root_hash ^ (uint32_t)entries) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c300(uint8_t cbmem_tag);
extern uint32_t sub_0010c310(const uint8_t *payload, int len, uint32_t kind);
extern uint32_t sub_0010c320(int slot, uint8_t tag, uint32_t hash, int total_sz);
""",
        mock_impl_c="""
int sub_0010c300(uint8_t cbmem_tag) {
    int k = (cbmem_tag & 0x0fU) + 1;
    __rosetta_trace_record(0xc300U, (uint64_t)cbmem_tag, (uint64_t)(uint32_t)k, 0U);
    return k;
}
uint32_t sub_0010c310(const uint8_t *payload, int len, uint32_t kind) {
    uint32_t h = 0x21661362U ^ (kind << 8);
    if (payload && len > 0) {
        for (int i = 0; i < len; i++) h = (h ^ payload[i]) * 16777619U;
    }
    __rosetta_trace_record(0xc310U, (uint64_t)(uint32_t)len, (uint64_t)kind, (uint64_t)h);
    return h;
}
uint32_t sub_0010c320(int slot, uint8_t tag, uint32_t hash, int total_sz) {
    uint32_t r = (hash & 0xffffU) ^ ((uint32_t)tag << 16) ^ ((uint32_t)(slot & 0xff) << 24) ^ (uint32_t)total_sz;
    __rosetta_trace_record(0xc320U, (uint64_t)(uint32_t)slot, (uint64_t)tag, (uint64_t)r);
    return r;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c300": "Validate CBMEM entry tag byte and return table class",
            "sub_0010c310": "Compute FNV-1a digest over CBMEM entry payload",
            "sub_0010c320": "Pack indexed CBMEM directory word for table slot",
        },
        tags=["v10_multipass_and_helpers", "multipass", "cbmem"],
    ))

    # T14: LLDP Ethernet neighbor TLV parser
    items.append(_make_v10_item(
        "v10_mp_lldp_chassis",
        "v10_multipass_and_helpers",
        "parse_lldp_tlv_frame",
        """
int parse_lldp_tlv_frame(const uint8_t *buf, int buf_len, uint8_t *out, int out_len) {
    if (!buf || buf_len < 6 || !out || out_len < 4) return -1;
    int hdr_sz = 2;
    const uint8_t *cur = buf + hdr_sz;
    int rem = buf_len - hdr_sz;
    uint32_t mandatory = 0;
    int tlv_cnt = 0;

    while (rem >= 3) {
        int ttype = (cur[0] >> 1) & 0x0f;
        int tlen = 1 + (cur[1] & 3);
        if (2 + tlen > rem) tlen = rem - 2;
        if (ttype >= 1 && ttype <= 3) mandatory |= (1U << ttype);
        tlv_cnt++;
        cur += 2 + tlen;
        rem -= 2 + tlen;
    }

    if (tlv_cnt == 0) return -2;

    /* Reset cursor and remaining length for Pass 2 neighbor table update */
    cur = buf + hdr_sz;
    rem = buf_len - hdr_sz;
    int ttl_best = 120;
    uint32_t nbr_sig = mandatory * 0x105U;
    int opos = 0;

    while (rem >= 3) {
        int ttype = (cur[0] >> 1) & 0x0f;
        int tlen = 1 + (cur[1] & 3);
        if (2 + tlen > rem) tlen = rem - 2;
        int sub = sub_0010c340(ttype, cur[2]);
        if (ttype == 3) {
            ttl_best = sub_0010c350((int)cur[2] * 4);
        }
        uint32_t upd = sub_0010c360(sub, cur + 2, tlen);
        nbr_sig = (nbr_sig * 41U) ^ upd;
        if (opos < out_len) out[opos++] = (uint8_t)(upd & 0xffU);
        cur += 2 + tlen;
        rem -= 2 + tlen;
    }

    return (int)((nbr_sig ^ (uint32_t)ttl_best ^ (uint32_t)tlv_cnt) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c340(int tlv_type, uint8_t first_byte);
extern int sub_0010c350(int raw_ttl);
extern uint32_t sub_0010c360(int subtype, const uint8_t *val, int vlen);
""",
        mock_impl_c="""
int sub_0010c340(int tlv_type, uint8_t first_byte) {
    int s = ((tlv_type & 0x0f) << 3) | (int)(first_byte & 7U);
    __rosetta_trace_record(0xc340U, (uint64_t)(uint32_t)tlv_type, (uint64_t)first_byte, (uint64_t)(uint32_t)s);
    return s;
}
int sub_0010c350(int raw_ttl) {
    int clamped = raw_ttl < 10 ? 10 : (raw_ttl > 600 ? 600 : raw_ttl);
    __rosetta_trace_record(0xc350U, (uint64_t)(uint32_t)raw_ttl, (uint64_t)(uint32_t)clamped, 0U);
    return clamped;
}
uint32_t sub_0010c360(int subtype, const uint8_t *val, int vlen) {
    uint32_t h = 0x336699U ^ (uint32_t)subtype;
    if (val && vlen > 0) {
        for (int i = 0; i < vlen; i++) h = (h * 29U) ^ val[i];
    }
    __rosetta_trace_record(0xc360U, (uint64_t)(uint32_t)subtype, (uint64_t)(uint32_t)vlen, (uint64_t)h);
    return h;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "lldp"],
    ))

    return items


def _multipass_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # D1: CoAP delta-encoded option stream parser
    items.append(_make_v10_item(
        "v10_mp_dev_coap_opts",
        "v10_multipass_and_helpers",
        "decode_coap_option_delta",
        """
int decode_coap_option_delta(const uint8_t *pkt, int pkt_len, int method_code) {
    if (!pkt || pkt_len < 6) return -1;
    int tkl = pkt[0] & 3;
    int start_off = 2 + tkl;
    if (start_off >= pkt_len) return -2;

    const uint8_t *scan = pkt + start_off;
    int left = pkt_len - start_off;
    int opt_num = 0;
    int uri_segs = 0;
    int fmt_seen = 0;

    while (left >= 2) {
        int delta = (scan[0] >> 4) & 0x07;
        int olen = 1 + (scan[0] & 0x03);
        if (1 + olen > left) olen = left - 1;
        opt_num += delta;
        if ((opt_num & 7) == 3) uri_segs++;
        if ((opt_num & 7) == 4) fmt_seen = 1;
        scan += 1 + olen;
        left -= 1 + olen;
    }

    /* Reset scan pointer and remaining length for Pass 2 route binding */
    scan = pkt + start_off;
    left = pkt_len - start_off;
    opt_num = 0;
    uint32_t route_key = (uint32_t)((method_code & 7) * 0x111U + uri_segs * 19 + fmt_seen * 7);

    while (left >= 2) {
        int delta = (scan[0] >> 4) & 0x07;
        int olen = 1 + (scan[0] & 0x03);
        if (1 + olen > left) olen = left - 1;
        opt_num = sub_0010c400(opt_num, delta);
        int cls = sub_0010c410(opt_num);
        uint32_t m = sub_0010c420(cls, scan + 1, olen);
        route_key = ((route_key << 6) | (route_key >> 26)) ^ m;
        scan += 1 + olen;
        left -= 1 + olen;
    }

    return (int)(route_key & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010c400(int prev_opt, int delta);
extern int sub_0010c410(int opt_number);
extern uint32_t sub_0010c420(int opt_class, const uint8_t *val, int vlen);
""",
        mock_impl_c="""
int sub_0010c400(int prev_opt, int delta) {
    int next = (prev_opt + delta + 1) & 0x3ff;
    __rosetta_trace_record(0xc400U, (uint64_t)(uint32_t)prev_opt, (uint64_t)(uint32_t)delta, (uint64_t)(uint32_t)next);
    return next;
}
int sub_0010c410(int opt_number) {
    int cls = (opt_number & 1) ? 3 : ((opt_number >> 1) & 3);
    __rosetta_trace_record(0xc410U, (uint64_t)(uint32_t)opt_number, (uint64_t)(uint32_t)cls, 0U);
    return cls;
}
uint32_t sub_0010c420(int opt_class, const uint8_t *val, int vlen) {
    uint32_t h = 0x7a5c3b1dU ^ ((uint32_t)opt_class << 10);
    if (val && vlen > 0) {
        for (int i = 0; i < vlen; i++) h = (h * 43U) ^ val[i];
    }
    __rosetta_trace_record(0xc420U, (uint64_t)(uint32_t)opt_class, (uint64_t)(uint32_t)vlen, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c400": "Advance CoAP cumulative option number by encoded delta",
            "sub_0010c410": "Classify CoAP option as critical/elective proxy-safe class",
            "sub_0010c420": "Hash CoAP option value into route dispatch key",
        },
        tags=["v10_multipass_and_helpers", "multipass", "coap", "dev"],
    ))

    # D2: NVMe vendor log chunk stream scanner (3 passes)
    items.append(_make_v10_item(
        "v10_mp_dev_nvme_smart",
        "v10_multipass_and_helpers",
        "scan_nvme_log_chunks",
        """
int scan_nvme_log_chunks(const uint8_t *log_buf, int log_len, int warn_thresh) {
    if (!log_buf || log_len < 7) return -1;
    int lead = 3;
    const uint8_t *p = log_buf + lead;
    int avail = log_len - lead;
    int therm_chunks = 0;
    int media_chunks = 0;

    /* Pass 1: tally thermal vs media-error chunks */
    while (avail >= 4) {
        uint8_t kind = p[0] & 3U;
        int clen = 4 + (p[1] & 3);
        if (clen > avail) clen = avail;
        if (kind == 1U) therm_chunks++;
        else if (kind == 2U) media_chunks++;
        p += clen;
        avail -= clen;
    }

    /* Pass 2 reset: unpack 24-bit wear metrics */
    p = log_buf + lead;
    avail = log_len - lead;
    uint32_t wear_sum = 0;
    while (avail >= 4) {
        int clen = 4 + (p[1] & 3);
        if (clen > avail) clen = avail;
        wear_sum += sub_0010c440(p + 1, clen - 1);
        p += clen;
        avail -= clen;
    }

    /* Pass 3 reset: emit threshold alerts */
    p = log_buf + lead;
    avail = log_len - lead;
    uint32_t alert_sig = wear_sum ^ (uint32_t)(therm_chunks * 5 + media_chunks * 13);
    int chunk_i = 0;
    while (avail >= 4) {
        int clen = 4 + (p[1] & 3);
        if (clen > avail) clen = avail;
        int sev = sub_0010c450((int)p[0] ^ warn_thresh);
        uint32_t ev = sub_0010c460(chunk_i, sev, (int)p[2], clen);
        alert_sig = (alert_sig * 23U) ^ ev;
        chunk_i++;
        p += clen;
        avail -= clen;
    }

    return (int)(alert_sig & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern uint32_t sub_0010c440(const uint8_t *le_bytes, int n);
extern int sub_0010c450(int raw_sev);
extern uint32_t sub_0010c460(int chunk_idx, int severity, int metric_hi, int clen);
""",
        mock_impl_c="""
uint32_t sub_0010c440(const uint8_t *le_bytes, int n) {
    uint32_t v = 0;
    if (le_bytes && n > 0) {
        int lim = n > 3 ? 3 : n;
        for (int i = 0; i < lim; i++) v |= ((uint32_t)le_bytes[i] << (i * 8));
    }
    __rosetta_trace_record(0xc440U, (uint64_t)(uint32_t)n, (uint64_t)v, 0U);
    return v & 0xffffU;
}
int sub_0010c450(int raw_sev) {
    int s = (raw_sev & 7) + 1;
    __rosetta_trace_record(0xc450U, (uint64_t)(uint32_t)raw_sev, (uint64_t)(uint32_t)s, 0U);
    return s;
}
uint32_t sub_0010c460(int chunk_idx, int severity, int metric_hi, int clen) {
    uint32_t e = ((uint32_t)severity << 16) ^ ((uint32_t)metric_hi << 8) ^ (uint32_t)(chunk_idx * 17 + clen);
    __rosetta_trace_record(0xc460U, (uint64_t)(uint32_t)chunk_idx, (uint64_t)(uint32_t)severity, (uint64_t)e);
    return e;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "3pass", "nvme", "dev"],
    ))

    # D3: SPDM attestation TLV bundle verifier
    items.append(_make_v10_item(
        "v10_mp_dev_spdm_cert",
        "v10_multipass_and_helpers",
        "verify_spdm_tlv_bundle",
        """
int verify_spdm_tlv_bundle(const uint8_t *bundle, int bundle_len, uint8_t *digest_out, int digest_len) {
    if (!bundle || bundle_len < 6 || !digest_out || digest_len < 4) return -1;
    int off = 2;
    const uint8_t *it = bundle + off;
    int rem = bundle_len - off;
    int hash_blks = 0;
    int sig_blks = 0;

    while (rem >= 3) {
        int blen = 2 + (it[1] & 3);
        if (2 + blen > rem) blen = rem - 2;
        if (it[0] & 1U) sig_blks++;
        else hash_blks++;
        it += 2 + blen;
        rem -= 2 + blen;
    }

    if (hash_blks + sig_blks == 0) return -2;

    /* Reset iterator and remaining length for Pass 2 verification */
    it = bundle + off;
    rem = bundle_len - off;
    uint32_t chain = 0x6a09e667U ^ (uint32_t)(sig_blks << 8);
    int depth = 0;

    while (rem >= 3) {
        int blen = 2 + (it[1] & 3);
        if (2 + blen > rem) blen = rem - 2;
        int alg = sub_0010c480((int)(it[0] >> 1));
        chain = sub_0010c490(chain, it + 2, blen);
        if (it[0] & 1U) {
            chain ^= sub_0010c4a0(depth, alg, chain, blen);
        }
        depth++;
        it += 2 + blen;
        rem -= 2 + blen;
    }

    digest_out[0] = (uint8_t)(chain & 0xffU);
    digest_out[1] = (uint8_t)((chain >> 8) & 0xffU);
    digest_out[2] = (uint8_t)((chain >> 16) & 0xffU);
    digest_out[3] = (uint8_t)((chain >> 24) & 0xffU);
    return (int)((chain ^ (uint32_t)(hash_blks * 3 + depth)) & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010c480(int raw_alg);
extern uint32_t sub_0010c490(uint32_t state, const uint8_t *blk, int blen);
extern uint32_t sub_0010c4a0(int depth, int alg, uint32_t state, int sig_len);
""",
        mock_impl_c="""
int sub_0010c480(int raw_alg) {
    int a = (raw_alg & 3) + 1;
    __rosetta_trace_record(0xc480U, (uint64_t)(uint32_t)raw_alg, (uint64_t)(uint32_t)a, 0U);
    return a;
}
uint32_t sub_0010c490(uint32_t state, const uint8_t *blk, int blen) {
    uint32_t s = state;
    if (blk && blen > 0) {
        for (int i = 0; i < blen; i++) s = ((s << 9) | (s >> 23)) ^ (uint32_t)blk[i] * 0x9e3779b1U;
    }
    __rosetta_trace_record(0xc490U, (uint64_t)state, (uint64_t)(uint32_t)blen, (uint64_t)s);
    return s;
}
uint32_t sub_0010c4a0(int depth, int alg, uint32_t state, int sig_len) {
    uint32_t r = (state >> 3) ^ ((uint32_t)depth * 0x1001U) ^ ((uint32_t)alg << 20) ^ (uint32_t)sig_len;
    __rosetta_trace_record(0xc4a0U, (uint64_t)(uint32_t)depth, (uint64_t)(uint32_t)alg, (uint64_t)r);
    return r;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c480": "Validate SPDM cryptographic hash/signature algorithm ID",
            "sub_0010c490": "Fold SPDM measurement block bytes into running transcript hash",
            "sub_0010c4a0": "Verify SPDM certificate chain signature slot at depth",
        },
        tags=["v10_multipass_and_helpers", "multipass", "spdm", "dev"],
    ))

    # D4: Embedded synth MIDI SysEx chunk router
    items.append(_make_v10_item(
        "v10_mp_dev_midi_sysex",
        "v10_multipass_and_helpers",
        "route_midi_sysex_chunks",
        """
int route_midi_sysex_chunks(const uint8_t *syx, int syx_len, int *voices, int n_voices) {
    if (!syx || syx_len < 6 || !voices || n_voices < 2) return -1;
    int lead = 2;
    const uint8_t *rd = syx + lead;
    int rem = syx_len - lead;
    int param_ops = 0;
    int bank_ops = 0;

    while (rem >= 3) {
        int seg = 2 + (rd[0] & 3);
        if (1 + seg > rem) seg = rem - 1;
        if (rd[0] & 0x10U) bank_ops++;
        else param_ops++;
        rd += 1 + seg;
        rem -= 1 + seg;
    }

    /* Reset read pointer and remaining length for Pass 2 synth patching */
    rd = syx + lead;
    rem = syx_len - lead;
    uint32_t patch_crc = (uint32_t)(bank_ops * 31 + param_ops * 11);

    while (rem >= 3) {
        int seg = 2 + (rd[0] & 3);
        if (1 + seg > rem) seg = rem - 1;
        int ch = sub_0010c4c0((int)(rd[0] & 0x1fU));
        int val14 = sub_0010c4d0(rd[1], (seg >= 2) ? rd[2] : 0U);
        int applied = sub_0010c4e0(voices, n_voices, ch, val14);
        patch_crc = (patch_crc * 17U) ^ (uint32_t)applied;
        rd += 1 + seg;
        rem -= 1 + seg;
    }

    return (int)(patch_crc & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010c4c0(int raw_ch);
extern int sub_0010c4d0(uint8_t msb, uint8_t lsb);
extern int sub_0010c4e0(int *voices, int n_voices, int ch, int val14);
""",
        mock_impl_c="""
int sub_0010c4c0(int raw_ch) {
    int ch = raw_ch & 0x0f;
    __rosetta_trace_record(0xc4c0U, (uint64_t)(uint32_t)raw_ch, (uint64_t)(uint32_t)ch, 0U);
    return ch;
}
int sub_0010c4d0(uint8_t msb, uint8_t lsb) {
    int v = (((int)(msb & 0x7fU)) << 7) | (int)(lsb & 0x7fU);
    __rosetta_trace_record(0xc4d0U, (uint64_t)msb, (uint64_t)lsb, (uint64_t)(uint32_t)v);
    return v;
}
int sub_0010c4e0(int *voices, int n_voices, int ch, int val14) {
    int out = val14;
    if (voices && n_voices > 0) {
        int slot = ch % n_voices;
        voices[slot] = (voices[slot] ^ val14) & 0x3fff;
        out = voices[slot];
    }
    __rosetta_trace_record(0xc4e0U, (uint64_t)(uint32_t)ch, (uint64_t)(uint32_t)val14, (uint64_t)(uint32_t)out);
    return out;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "midi", "dev"],
    ))

    return items


def _multipass_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # E1: BGP UPDATE path-attribute stream evaluator
    items.append(_make_v10_item(
        "v10_mp_ev_bgp_path_attr",
        "v10_multipass_and_helpers",
        "evaluate_bgp_attr_stream",
        """
int evaluate_bgp_attr_stream(const uint8_t *upd, int upd_len, int local_asn) {
    if (!upd || upd_len < 7) return -1;
    int prefix_skip = 3;
    const uint8_t *cursor = upd + prefix_skip;
    int bytes_left = upd_len - prefix_skip;
    int trans_cnt = 0;
    int opt_cnt = 0;
    int origin_code = 0;

    while (bytes_left >= 3) {
        uint8_t aflags = cursor[0];
        uint8_t acode = cursor[1] & 0x0fU;
        int alen = 1 + (cursor[2] & 3);
        if (3 + alen > bytes_left) alen = bytes_left - 3;
        if (aflags & 0x40U) trans_cnt++;
        else opt_cnt++;
        if (acode == 1U && alen >= 1) origin_code = cursor[3] & 3;
        cursor += 3 + alen;
        bytes_left -= 3 + alen;
    }

    int pref = sub_0010c500(origin_code);

    /* Explicit Pass 2 cursor & length rewind */
    cursor = upd + prefix_skip;
    bytes_left = upd_len - prefix_skip;
    uint32_t rib_token = (uint32_t)(pref * 101 + trans_cnt * 13 + opt_cnt * 7);

    while (bytes_left >= 3) {
        uint8_t aflags = cursor[0];
        uint8_t acode = cursor[1] & 0x0fU;
        int alen = 1 + (cursor[2] & 3);
        if (3 + alen > bytes_left) alen = bytes_left - 3;
        int hop_cost = sub_0010c510(local_asn, cursor + 3, alen);
        uint32_t installed = sub_0010c520((int)acode, (int)(aflags >> 4), hop_cost, pref);
        rib_token = ((rib_token << 5) | (rib_token >> 27)) ^ installed;
        cursor += 3 + alen;
        bytes_left -= 3 + alen;
    }

    return (int)(rib_token & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010c500(int origin_code);
extern int sub_0010c510(int local_asn, const uint8_t *as_bytes, int n);
extern uint32_t sub_0010c520(int attr_code, int flag_hi, int hop_cost, int pref);
""",
        mock_impl_c="""
int sub_0010c500(int origin_code) {
    int s = (origin_code == 0) ? 100 : ((origin_code == 1) ? 80 : 50);
    __rosetta_trace_record(0xc500U, (uint64_t)(uint32_t)origin_code, (uint64_t)(uint32_t)s, 0U);
    return s;
}
int sub_0010c510(int local_asn, const uint8_t *as_bytes, int n) {
    int cost = (local_asn & 0x3f) + 1;
    if (as_bytes && n > 0) {
        for (int i = 0; i < n; i++) cost += (int)(as_bytes[i] & 0x1fU);
    }
    __rosetta_trace_record(0xc510U, (uint64_t)(uint32_t)local_asn, (uint64_t)(uint32_t)n, (uint64_t)(uint32_t)cost);
    return cost;
}
uint32_t sub_0010c520(int attr_code, int flag_hi, int hop_cost, int pref) {
    uint32_t v = ((uint32_t)attr_code << 16) ^ ((uint32_t)flag_hi << 12) ^ (uint32_t)(hop_cost * 7 + pref);
    __rosetta_trace_record(0xc520U, (uint64_t)(uint32_t)attr_code, (uint64_t)(uint32_t)hop_cost, (uint64_t)v);
    return v;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c500": "Score BGP ORIGIN attribute code (IGP > EGP > INCOMPLETE)",
            "sub_0010c510": "Accumulate AS_PATH hop cost relative to local ASN",
            "sub_0010c520": "Install evaluated BGP path attribute into RIB summary token",
        },
        tags=["v10_multipass_and_helpers", "multipass", "bgp", "eval"],
    ))

    # E2: SMBIOS structure stream harvester
    items.append(_make_v10_item(
        "v10_mp_ev_smbios_struct",
        "v10_multipass_and_helpers",
        "harvest_smbios_handles",
        """
int harvest_smbios_handles(const uint8_t *tbl, int tbl_len, uint32_t *handles, int max_handles) {
    if (!tbl || tbl_len < 8 || !handles || max_handles < 2) return -1;
    int entry_off = 4;
    const uint8_t *walk = tbl + entry_off;
    int rem_bytes = tbl_len - entry_off;
    int cpu_rows = 0;
    int dimm_rows = 0;

    while (rem_bytes >= 4) {
        uint8_t stype = walk[0] & 0x1fU;
        int flen = 4 + (walk[1] & 3);
        if (flen > rem_bytes) flen = rem_bytes;
        if (stype == 4U) cpu_rows++;
        else if (stype == 17U) dimm_rows++;
        walk += flen;
        rem_bytes -= flen;
    }

    /* Rewind walk pointer and remaining byte count for Pass 2 extraction */
    walk = tbl + entry_off;
    rem_bytes = tbl_len - entry_off;
    int hpos = 0;
    uint32_t inv_crc = (uint32_t)(cpu_rows * 53 + dimm_rows * 17);

    while (rem_bytes >= 4) {
        uint8_t stype = walk[0] & 0x1fU;
        int flen = 4 + (walk[1] & 3);
        if (flen > rem_bytes) flen = rem_bytes;
        uint16_t raw_hdl = (uint16_t)(((uint16_t)walk[3] << 8) | walk[2]);
        uint16_t clean_hdl = sub_0010c540(raw_hdl, (int)stype);
        int speed_bin = sub_0010c550((int)walk[1]);
        uint32_t meta = sub_0010c560(clean_hdl, speed_bin, flen);
        if (hpos < max_handles) handles[hpos++] = meta;
        inv_crc = (inv_crc * 31U) ^ meta;
        walk += flen;
        rem_bytes -= flen;
    }

    return (int)(inv_crc & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern uint16_t sub_0010c540(uint16_t raw_handle, int struct_type);
extern int sub_0010c550(int raw_speed_code);
extern uint32_t sub_0010c560(uint16_t handle, int speed_bin, int struct_len);
""",
        mock_impl_c="""
uint16_t sub_0010c540(uint16_t raw_handle, int struct_type) {
    uint16_t h = (uint16_t)((raw_handle & 0x0fffU) | ((uint16_t)(struct_type & 0x0f) << 12));
    __rosetta_trace_record(0xc540U, (uint64_t)raw_handle, (uint64_t)(uint32_t)struct_type, (uint64_t)h);
    return h;
}
int sub_0010c550(int raw_speed_code) {
    int b = ((raw_speed_code >> 2) & 7) + 1;
    __rosetta_trace_record(0xc550U, (uint64_t)(uint32_t)raw_speed_code, (uint64_t)(uint32_t)b, 0U);
    return b;
}
uint32_t sub_0010c560(uint16_t handle, int speed_bin, int struct_len) {
    uint32_t m = ((uint32_t)handle << 8) ^ (uint32_t)(speed_bin * 37 + struct_len);
    __rosetta_trace_record(0xc560U, (uint64_t)handle, (uint64_t)(uint32_t)speed_bin, (uint64_t)m);
    return m;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "smbios", "eval"],
    ))

    # E3: Minimal ASN.1 DER TLV sequence inspector (3 passes)
    items.append(_make_v10_item(
        "v10_mp_ev_asn1_der_seq",
        "v10_multipass_and_helpers",
        "inspect_der_tlv_sequence",
        """
int inspect_der_tlv_sequence(const uint8_t *der, int der_len, uint8_t *summary, int summary_len) {
    if (!der || der_len < 6 || !summary || summary_len < 4) return -1;
    int seq_hdr = 2;
    const uint8_t *pos = der + seq_hdr;
    int span = der_len - seq_hdr;
    int int_elems = 0;
    int oct_elems = 0;

    /* Pass 1: count INTEGER and OCTET_STRING elements */
    while (span >= 2) {
        uint8_t tag = pos[0] & 0x1fU;
        int elen = 1 + (pos[1] & 3);
        if (2 + elen > span) elen = span - 2;
        if (tag == 2U) int_elems++;
        else if (tag == 4U) oct_elems++;
        pos += 2 + elen;
        span -= 2 + elen;
    }

    /* Pass 2 reset: decode big-endian integer fields */
    pos = der + seq_hdr;
    span = der_len - seq_hdr;
    uint64_t int_sum = 0;
    while (span >= 2) {
        uint8_t tag = pos[0] & 0x1fU;
        int elen = 1 + (pos[1] & 3);
        if (2 + elen > span) elen = span - 2;
        if ((tag & 1U) == 0U && elen > 0) {
            int_sum += (uint64_t)sub_0010c580(pos + 2, elen);
        }
        pos += 2 + elen;
        span -= 2 + elen;
    }

    /* Pass 3 reset: enforce tag policy and commit slots */
    pos = der + seq_hdr;
    span = der_len - seq_hdr;
    uint32_t cert_fp = (uint32_t)(int_sum ^ (uint64_t)(int_elems * 19 + oct_elems * 43));
    int elem_idx = 0;
    while (span >= 2) {
        uint8_t tag = pos[0] & 0x1fU;
        int elen = 1 + (pos[1] & 3);
        if (2 + elen > span) elen = span - 2;
        int pol = sub_0010c590((int)tag);
        uint32_t committed = sub_0010c5a0(elem_idx, pol, pos + 2, elen);
        cert_fp = ((cert_fp << 7) | (cert_fp >> 25)) ^ committed;
        elem_idx++;
        pos += 2 + elen;
        span -= 2 + elen;
    }

    summary[0] = (uint8_t)(cert_fp & 0xffU);
    summary[1] = (uint8_t)((cert_fp >> 8) & 0xffU);
    summary[2] = (uint8_t)(int_elems & 0xff);
    summary[3] = (uint8_t)(oct_elems & 0xff);
    return (int)(cert_fp & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern uint32_t sub_0010c580(const uint8_t *be_bytes, int n);
extern int sub_0010c590(int der_tag);
extern uint32_t sub_0010c5a0(int elem_idx, int policy, const uint8_t *val, int vlen);
""",
        mock_impl_c="""
uint32_t sub_0010c580(const uint8_t *be_bytes, int n) {
    uint32_t acc = 0;
    if (be_bytes && n > 0) {
        int lim = n > 4 ? 4 : n;
        for (int i = 0; i < lim; i++) acc = (acc << 8) | be_bytes[i];
    }
    __rosetta_trace_record(0xc580U, (uint64_t)(uint32_t)n, (uint64_t)acc, 0U);
    return acc & 0xffffffU;
}
int sub_0010c590(int der_tag) {
    int p = (der_tag == 2 || der_tag == 4 || der_tag == 6) ? 2 : 1;
    __rosetta_trace_record(0xc590U, (uint64_t)(uint32_t)der_tag, (uint64_t)(uint32_t)p, 0U);
    return p;
}
uint32_t sub_0010c5a0(int elem_idx, int policy, const uint8_t *val, int vlen) {
    uint32_t h = ((uint32_t)elem_idx * 0x105U) ^ ((uint32_t)policy << 20);
    if (val && vlen > 0) {
        for (int i = 0; i < vlen; i++) h = (h * 37U) ^ val[i];
    }
    __rosetta_trace_record(0xc5a0U, (uint64_t)(uint32_t)elem_idx, (uint64_t)(uint32_t)policy, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c580": "Decode big-endian DER INTEGER value octets",
            "sub_0010c590": "Return security policy weight for ASN.1 DER tag number",
            "sub_0010c5a0": "Commit inspected DER element into certificate fingerprint",
        },
        tags=["v10_multipass_and_helpers", "multipass", "3pass", "asn1", "eval"],
    ))

    # E4: SAE J1939 multi-PGN telemetry buffer replayer
    items.append(_make_v10_item(
        "v10_mp_ev_j1939_pgn_log",
        "v10_multipass_and_helpers",
        "replay_j1939_pgn_frames",
        """
int replay_j1939_pgn_frames(const uint8_t *log_data, int log_len, int target_sa) {
    if (!log_data || log_len < 7) return -1;
    int hdr = 2;
    const uint8_t *fp = log_data + hdr;
    int rem = log_len - hdr;
    int bam_cnt = 0;
    int direct_cnt = 0;

    while (rem >= 4) {
        uint8_t sa = fp[0];
        int dlc = 2 + (fp[1] & 3);
        int step = 2 + dlc;
        if (step > rem) step = rem;
        if ((sa & 0x0fU) == (uint8_t)(target_sa & 0x0f)) bam_cnt++;
        else direct_cnt++;
        fp += step;
        rem -= step;
    }

    /* Reset frame pointer and remaining length for Pass 2 replay */
    fp = log_data + hdr;
    rem = log_len - hdr;
    uint32_t ecu_hash = (uint32_t)(bam_cnt * 71 + direct_cnt * 13);

    while (rem >= 4) {
        uint8_t sa = fp[0];
        uint16_t pgn_lo = (uint16_t)(((uint16_t)fp[1] << 8) | fp[2]);
        int dlc = 2 + (fp[1] & 3);
        int step = 2 + dlc;
        if (step > rem) step = rem;
        int prio = sub_0010c5c0(fp[0]);
        int pgn_cls = sub_0010c5d0(pgn_lo, prio);
        uint32_t st = sub_0010c5e0(pgn_cls, sa, fp + 2, step - 2);
        ecu_hash = (ecu_hash * 33U) ^ st;
        fp += step;
        rem -= step;
    }

    return (int)(ecu_hash & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010c5c0(uint8_t ctrl_byte);
extern int sub_0010c5d0(uint16_t pgn_lo, int prio);
extern uint32_t sub_0010c5e0(int pgn_class, uint8_t src_addr, const uint8_t *data, int dlc);
""",
        mock_impl_c="""
int sub_0010c5c0(uint8_t ctrl_byte) {
    int p = (int)((ctrl_byte >> 5) & 7U);
    __rosetta_trace_record(0xc5c0U, (uint64_t)ctrl_byte, (uint64_t)(uint32_t)p, 0U);
    return p;
}
int sub_0010c5d0(uint16_t pgn_lo, int prio) {
    int cls = (int)((pgn_lo >> 4) & 0x1fU) + prio * 3;
    __rosetta_trace_record(0xc5d0U, (uint64_t)pgn_lo, (uint64_t)(uint32_t)prio, (uint64_t)(uint32_t)cls);
    return cls;
}
uint32_t sub_0010c5e0(int pgn_class, uint8_t src_addr, const uint8_t *data, int dlc) {
    uint32_t h = ((uint32_t)pgn_class << 8) ^ (uint32_t)src_addr;
    if (data && dlc > 0) {
        for (int i = 0; i < dlc; i++) h = (h * 27U) ^ data[i];
    }
    __rosetta_trace_record(0xc5e0U, (uint64_t)(uint32_t)pgn_class, (uint64_t)src_addr, (uint64_t)h);
    return h;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "j1939", "eval"],
    ))

    # E5: MIPI-DSI panel initialization command stream dispatcher
    items.append(_make_v10_item(
        "v10_mp_ev_mipi_dsi_cmds",
        "v10_multipass_and_helpers",
        "dispatch_mipi_dsi_batch",
        """
int dispatch_mipi_dsi_batch(const uint8_t *script, int script_len, int lane_cfg) {
    if (!script || script_len < 6) return -1;
    int lead = 2;
    const uint8_t *cmd = script + lead;
    int left = script_len - lead;
    int short_cnt = 0;
    int long_cnt = 0;
    int delay_ms = 0;

    while (left >= 3) {
        int dcs_len = 1 + (cmd[0] & 3);
        int step = 2 + dcs_len;
        if (step > left) step = left;
        if (dcs_len <= 2) short_cnt++;
        else long_cnt++;
        delay_ms += (cmd[1] & 7);
        cmd += step;
        left -= step;
    }

    int total_cmds = short_cnt + long_cnt;
    if (total_cmds == 0) return -2;
    uint32_t *q = (uint32_t *)sub_0010c600(NULL, (size_t)total_cmds);
    if (!q) return -3;

    int lanes = sub_0010c610(lane_cfg);

    /* Rewind command stream cursor and remaining bytes for Pass 2 TX */
    cmd = script + lead;
    left = script_len - lead;
    int qi = 0;
    uint32_t tx_sig = (uint32_t)(delay_ms * 17 + lanes * 101);

    while (left >= 3 && qi < total_cmds) {
        int dcs_len = 1 + (cmd[0] & 3);
        int step = 2 + dcs_len;
        if (step > left) step = left;
        uint32_t rc = sub_0010c620(lanes, cmd[1], cmd + 2, step - 2);
        q[qi++] = rc;
        tx_sig = ((tx_sig << 4) | (tx_sig >> 28)) ^ rc;
        cmd += step;
        left -= step;
    }

    free(q);
    return (int)(tx_sig & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern void *sub_0010c600(void *old_q, size_t n_cmds);
extern int sub_0010c610(int lane_cfg);
extern uint32_t sub_0010c620(int lanes, uint8_t dcs_op, const uint8_t *args, int argc);
""",
        mock_impl_c="""
void *sub_0010c600(void *old_q, size_t n_cmds) {
    size_t sz = (n_cmds + 4U) * sizeof(uint32_t);
    __rosetta_trace_record(0xc600U, (uint64_t)(old_q != NULL), (uint64_t)n_cmds, (uint64_t)sz);
    return realloc(old_q, sz);
}
int sub_0010c610(int lane_cfg) {
    int l = ((lane_cfg & 3) == 0) ? 1 : (((lane_cfg & 3) == 1) ? 2 : 4);
    __rosetta_trace_record(0xc610U, (uint64_t)(uint32_t)lane_cfg, (uint64_t)(uint32_t)l, 0U);
    return l;
}
uint32_t sub_0010c620(int lanes, uint8_t dcs_op, const uint8_t *args, int argc) {
    uint32_t s = ((uint32_t)lanes << 12) ^ ((uint32_t)dcs_op << 4);
    if (args && argc > 0) {
        for (int i = 0; i < argc; i++) s = (s * 23U) ^ args[i];
    }
    __rosetta_trace_record(0xc620U, (uint64_t)(uint32_t)lanes, (uint64_t)dcs_op, (uint64_t)s);
    return s;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c600": "Allocate or grow MIPI-DSI command transmit queue",
            "sub_0010c610": "Decode MIPI-DSI active lane count (1, 2, or 4 lanes)",
            "sub_0010c620": "Transmit DCS panel command packet over active DSI lanes",
        },
        tags=["v10_multipass_and_helpers", "multipass", "mipi_dsi", "eval"],
    ))

    # E6: Drone flight-controller MAVLink sub-message multiplexer
    items.append(_make_v10_item(
        "v10_mp_ev_mavlink_submsg",
        "v10_multipass_and_helpers",
        "mux_mavlink_subpackets",
        """
int mux_mavlink_subpackets(const uint8_t *frame, int frame_len, uint8_t *telem, int telem_len) {
    if (!frame || frame_len < 6 || !telem || telem_len < 4) return -1;
    int hdr_len = 2;
    const uint8_t *ptr = frame + hdr_len;
    int rem = frame_len - hdr_len;
    int att_cnt = 0;
    int gps_cnt = 0;
    int bat_min = 255;

    while (rem >= 3) {
        uint8_t mid = ptr[0] & 7U;
        int plen = 1 + (ptr[1] & 3);
        int step = 2 + plen;
        if (step > rem) step = rem;
        if (mid == 1U) att_cnt++;
        else if (mid == 2U) gps_cnt++;
        if ((int)ptr[2] < bat_min) bat_min = (int)ptr[2];
        ptr += step;
        rem -= step;
    }

    int bat_safe = sub_0010c640(bat_min);

    /* Reset stream pointer and remaining length for Pass 2 telemetry blend */
    ptr = frame + hdr_len;
    rem = frame_len - hdr_len;
    int last_seq = 0;
    uint32_t bus_word = (uint32_t)(bat_safe * 13 + att_cnt * 7 + gps_cnt * 29);
    int tpos = 0;

    while (rem >= 3) {
        uint8_t mid = ptr[0] & 7U;
        int plen = 1 + (ptr[1] & 3);
        int step = 2 + plen;
        if (step > rem) step = rem;
        last_seq = sub_0010c650(last_seq, (int)ptr[0]);
        uint32_t blended = sub_0010c660((int)mid, ptr + 2, step - 2);
        bus_word = (bus_word * 47U) ^ blended ^ (uint32_t)last_seq;
        if (tpos < telem_len) telem[tpos++] = (uint8_t)(blended & 0xffU);
        ptr += step;
        rem -= step;
    }

    return (int)(bus_word & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010c640(int raw_bat);
extern int sub_0010c650(int prev_seq, int hdr_byte);
extern uint32_t sub_0010c660(int msg_id, const uint8_t *payload, int plen);
""",
        mock_impl_c="""
int sub_0010c640(int raw_bat) {
    int b = raw_bat < 15 ? 15 : (raw_bat > 100 ? 100 : raw_bat);
    __rosetta_trace_record(0xc640U, (uint64_t)(uint32_t)raw_bat, (uint64_t)(uint32_t)b, 0U);
    return b;
}
int sub_0010c650(int prev_seq, int hdr_byte) {
    int next = (prev_seq + (hdr_byte & 7) + 1) & 0xff;
    __rosetta_trace_record(0xc650U, (uint64_t)(uint32_t)prev_seq, (uint64_t)(uint32_t)hdr_byte, (uint64_t)(uint32_t)next);
    return next;
}
uint32_t sub_0010c660(int msg_id, const uint8_t *payload, int plen) {
    uint32_t h = 0x517cc1b7U ^ ((uint32_t)msg_id << 16);
    if (payload && plen > 0) {
        for (int i = 0; i < plen; i++) h = (h * 31U) ^ payload[i];
    }
    __rosetta_trace_record(0xc660U, (uint64_t)(uint32_t)msg_id, (uint64_t)(uint32_t)plen, (uint64_t)h);
    return h;
}
""",
        stack_protector=False,
        tags=["v10_multipass_and_helpers", "multipass", "mavlink", "eval"],
    ))

    return items


# =============================================================================
# Family 2: v10_large_daemon_main (12 train + 3 dev + 5 eval)
# Address range: sub_0010c700 - sub_0010d9ff
# =============================================================================


def _daemon_train_a() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # DT1: CAN BCM cyclic server daemon (bcmserver pattern, ~2.2KB .text)
    items.append(_make_v10_item(
        "v10_dm_bcmserver",
        "v10_large_daemon_main",
        "bcmserver_daemon_dispatch",
        """
int bcmserver_daemon_dispatch(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int port = 28600;
    int bus_idx = 0;
    int timeout_ms = 500;
    int max_jobs = 16;
    int verbose = 0;
    int tx_rate = 100;
    int rx_mask = 0x7ff;
    int can_fd = 0;
    int loopback = 0;
    int retry_lim = 3;
    int log_lvl = 1;
    int priority = 4;
    int strict = 0;
    int drop_old = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        char ch = arg_stream[i];
        if (ch == '-' && arg_stream[i + 1] != '\\0') {
            char opt = arg_stream[++i];
            int val = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                          ? (int)strtol(arg_stream + i + 1, NULL, 10)
                          : (i * 3 + 7);
            switch (opt) {
                case 'p': port = 1024 + (val & 0x3fff); break;
                case 'i': bus_idx = val & 7; break;
                case 't': timeout_ms = 10 + (val & 0x3ff); break;
                case 'm': max_jobs = 1 + (val & 0x1f); break;
                case 'v': verbose++; break;
                case 'r': tx_rate = 5 + (val & 0xff); break;
                case 'f': can_fd = 1; break;
                case 'l': loopback = 1; break;
                case 'k': rx_mask = (val & 0x7ff) | 1; break;
                case 'n': retry_lim = 1 + (val & 7); break;
                case 'd': log_lvl = val & 3; break;
                case 'q': priority = val & 7; break;
                case 's': strict = 1; break;
                case 'x': drop_old = 1; break;
                default: verbose += (opt & 1); break;
            }
        }
    }

    if ((mode_flags & 1) && !can_fd) {
        can_fd = 1;
        max_jobs = (max_jobs < 8) ? 8 : max_jobs;
    }
    if (strict && loopback) {
        retry_lim += 2;
    }

    int sock_fd = sub_0010c700(port ^ (bus_idx << 12), timeout_ms, max_jobs);
    if (sock_fd < 0) return -2;

    uint32_t job_ids[8];
    uint32_t job_ival[8];
    for (int k = 0; k < 8; k++) {
        job_ids[k] = (uint32_t)((port + k * 0x41) & rx_mask);
        job_ival[k] = (uint32_t)(tx_rate + k * 15);
    }

    uint32_t digest = (uint32_t)(sock_fd ^ mode_flags ^ (priority << 16));
    int out_pos = 0;
    int pos = 0;
    int cmds = 0;
    int active_jobs = 0;

    while (pos + 3 <= pkt_len && cmds < 20) {
        uint8_t op = pkt[pos] & 0x0fU;
        uint8_t a = pkt[pos + 1];
        uint8_t b = pkt[pos + 2];
        int slot = a & 7;
        switch (op) {
            case 0: /* TX_SETUP */
                job_ids[slot] = ((uint32_t)a << 8) | b;
                job_ival[slot] = (uint32_t)(tx_rate + (b & 0x3f) * 4);
                active_jobs++;
                digest ^= sub_0010c710(sock_fd, slot, pkt + pos, 3);
                break;
            case 1: /* TX_DELETE */
                job_ids[slot] = 0;
                job_ival[slot] = 0;
                if (active_jobs > 0) active_jobs--;
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(slot | 0x10);
                    resp_buf[out_pos++] = (uint8_t)(active_jobs & 0xff);
                }
                digest += (uint32_t)(slot * 31 + retry_lim);
                break;
            case 2: /* TX_READ */
                digest ^= ((job_ids[slot] << 5) | (job_ids[slot] >> 27)) ^ job_ival[slot];
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(job_ids[slot] & 0xffU);
                    resp_buf[out_pos++] = (uint8_t)(job_ival[slot] & 0xffU);
                }
                break;
            case 3: /* TX_SEND */
                job_ids[slot] ^= ((uint32_t)b * 0x101U);
                digest = (digest * 33U) ^ sub_0010c710(sock_fd, slot ^ 8, pkt + pos, 3);
                break;
            case 4: /* RX_SETUP */
                job_ids[slot] = (job_ids[slot] & (uint32_t)rx_mask) | ((uint32_t)b << 11);
                job_ival[slot] += (uint32_t)(timeout_ms >> 2);
                digest ^= job_ids[slot] + job_ival[slot];
                break;
            case 5: /* RX_DELETE */
                if (strict && (b & 0x80U)) {
                    job_ids[slot] ^= 0x55aaU;
                } else {
                    job_ids[slot] = (uint32_t)(a + b * 3);
                }
                digest ^= (job_ids[slot] * 17U);
                break;
            case 6: /* RX_READ */
                if (out_pos + 3 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(job_ids[slot] & 0xffU);
                    resp_buf[out_pos++] = (uint8_t)((job_ids[slot] >> 8) & 0xffU);
                    resp_buf[out_pos++] = (uint8_t)(can_fd ? 0xfdU : 0x08U);
                }
                digest ^= sub_0010c710(sock_fd, slot + 16, pkt + pos, 3);
                break;
            case 7: /* SET_FILTER */
                rx_mask = ((rx_mask ^ ((int)a << 3) ^ (int)b) & 0x7ff) | 1;
                digest += (uint32_t)(rx_mask * (loopback ? 5 : 3));
                break;
            case 8: /* BURST_RATE */
                job_ival[slot] = (uint32_t)((drop_old ? 10 : 50) + (a & 0x7f) + (b & 0x3f));
                digest ^= (job_ival[slot] << 3) ^ (uint32_t)log_lvl;
                break;
            case 9: /* PRIORITY_TAG */
                priority = (priority + (a & 3) + 1) & 7;
                job_ids[slot] = (job_ids[slot] >> 1) ^ ((uint32_t)priority << 12) ^ (uint32_t)b;
                digest ^= job_ids[slot];
                break;
            case 10: /* STATS_SNAP */
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(cmds & 0xff);
                    resp_buf[out_pos++] = (uint8_t)(verbose & 0xff);
                }
                digest = (digest * 29U) ^ (uint32_t)(active_jobs + timeout_ms);
                break;
            default:
                digest = (digest * 131U) ^ ((uint32_t)a << 8) ^ (uint32_t)b ^ (uint32_t)op;
                break;
        }
        pos += 3;
        cmds++;
    }

    for (int k = 0; k < 8; k++) {
        digest ^= ((job_ids[k] << (k & 7)) ^ job_ival[k]);
    }
    sub_0010c720(sock_fd, cmds, digest);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(digest & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((digest >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((digest >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((digest >> 24) & 0xffU);
    }
    return (int)(digest & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c700(int bind_key, int timeout_ms, int max_jobs);
extern uint32_t sub_0010c710(int sock_fd, int slot, const uint8_t *cmd, int len);
extern void sub_0010c720(int sock_fd, int total_cmds, uint32_t digest);
""",
        mock_impl_c="""
int sub_0010c700(int bind_key, int timeout_ms, int max_jobs) {
    int fd = ((bind_key ^ timeout_ms ^ (max_jobs * 13)) & 0x3ff) + 3;
    __rosetta_trace_record(0xc700U, (uint64_t)(uint32_t)bind_key, (uint64_t)(uint32_t)timeout_ms, (uint64_t)(uint32_t)fd);
    return fd;
}
uint32_t sub_0010c710(int sock_fd, int slot, const uint8_t *cmd, int len) {
    uint32_t h = 0x13579bdfU ^ ((uint32_t)sock_fd << 5) ^ ((uint32_t)slot << 12);
    if (cmd && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 37U) ^ cmd[i];
    }
    __rosetta_trace_record(0xc710U, (uint64_t)(uint32_t)sock_fd, (uint64_t)(uint32_t)slot, (uint64_t)h);
    return h;
}
void sub_0010c720(int sock_fd, int total_cmds, uint32_t digest) {
    __rosetta_trace_record(0xc720U, (uint64_t)(uint32_t)sock_fd, (uint64_t)(uint32_t)total_cmds, (uint64_t)digest);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c700": "Open and bind CAN BCM server socket handle",
            "sub_0010c710": "Submit BCM cyclic job frame to kernel socket",
            "sub_0010c720": "Close BCM server socket and flush session telemetry",
        },
        tags=["v10_large_daemon_main", "daemon", "bcmserver", "can"],
    ))

    # DT2: ISO-TP CAN transport server (isotpserver pattern, ~2.8KB .text)
    items.append(_make_v10_item(
        "v10_dm_isotpserver",
        "v10_large_daemon_main",
        "isotpserver_session_loop",
        """
int isotpserver_session_loop(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int src_id = 0x7e0;
    int dst_id = 0x7e8;
    int block_sz = 8;
    int stmin_us = 200;
    int pad_tx = 0xaa;
    int pad_rx = 0x55;
    int ext_addr = 0;
    int fd_mtu = 8;
    int listen_port = 9500;
    int max_wft = 4;
    int tx_dl = 8;
    int flow_ctrl = 1;
    int trace_hex = 0;
    int keepalive = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int n = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 5 + 3);
            switch (c) {
                case 's': src_id = 0x700 | (n & 0xff); break;
                case 'd': dst_id = 0x700 | (n & 0xff); break;
                case 'b': block_sz = (n & 0x1f) + 1; break;
                case 't': stmin_us = (n & 0x7f) * 10; break;
                case 'p': pad_tx = n & 0xff; break;
                case 'P': pad_rx = n & 0xff; break;
                case 'x': ext_addr = (n & 0xff) | 1; break;
                case 'f': fd_mtu = (n & 1) ? 64 : 16; break;
                case 'l': listen_port = 2000 + (n & 0x1fff); break;
                case 'w': max_wft = (n & 7) + 1; break;
                case 'L': tx_dl = (n & 1) ? 64 : 8; break;
                case 'c': flow_ctrl = 0; break;
                case 'v': trace_hex++; break;
                case 'k': keepalive = 1; break;
                default: keepalive ^= (c & 1); break;
            }
        }
    }

    int ch_fd = sub_0010c740(src_id, dst_id, fd_mtu, listen_port);
    if (ch_fd < 0) return -2;
    int fc_ok = sub_0010c750(ch_fd, block_sz, stmin_us);
    if (fc_ok < 0) return -3;

    uint8_t reasm[64];
    memset(reasm, (uint8_t)pad_rx, sizeof(reasm));
    int reasm_len = 0;
    int seq_no = 1;
    int wft_cnt = 0;
    int out_pos = 0;
    uint32_t session_crc = (uint32_t)(ch_fd * 97 + fc_ok + mode_flags + ext_addr);

    int idx = 0;
    int iter = 0;
    while (idx + 3 <= pkt_len && iter < 24) {
        uint8_t pci = pkt[idx] & 0x0fU;
        uint8_t b1 = pkt[idx + 1];
        uint8_t b2 = pkt[idx + 2];
        switch (pci) {
            case 0: /* Single Frame */
                reasm_len = (b1 & 7) + 1;
                reasm[0] = b1;
                reasm[1] = b2;
                session_crc ^= sub_0010c760(ch_fd, reasm, reasm_len);
                break;
            case 1: /* First Frame */
                reasm_len = 4 + (b1 & 0x0f);
                if (reasm_len > 60) reasm_len = 60;
                reasm[0] = b1 ^ (uint8_t)pad_tx;
                reasm[1] = b2;
                seq_no = 1;
                if (flow_ctrl && out_pos + 3 <= resp_cap) {
                    resp_buf[out_pos++] = 0x30U;
                    resp_buf[out_pos++] = (uint8_t)block_sz;
                    resp_buf[out_pos++] = (uint8_t)(stmin_us & 0xff);
                }
                session_crc = (session_crc * 31U) ^ (uint32_t)reasm_len;
                break;
            case 2: /* Consecutive Frame */
                {
                    int wr = (seq_no * 2) & 63;
                    reasm[wr] = b1;
                    reasm[(wr + 1) & 63] = b2;
                    seq_no = (seq_no + 1) & 0x0f;
                    session_crc ^= ((uint32_t)b1 << 8) | b2 | ((uint32_t)seq_no << 16);
                }
                break;
            case 3: /* Flow Control CTS */
                block_sz = (b1 & 0x1f) + 1;
                stmin_us = (int)b2 * 5;
                wft_cnt = 0;
                session_crc ^= (uint32_t)(block_sz * 19 + stmin_us);
                break;
            case 4: /* Flow Control WAIT */
                wft_cnt++;
                if (wft_cnt > max_wft) {
                    session_crc ^= 0xdeadU;
                    reasm_len = 0;
                } else {
                    session_crc += (uint32_t)(wft_cnt * 41);
                }
                break;
            case 5: /* Flow Control OVFLW */
                reasm_len = 0;
                seq_no = 1;
                if (out_pos < resp_cap) resp_buf[out_pos++] = 0x32U;
                session_crc ^= 0xbeefU ^ (uint32_t)b1;
                break;
            case 6: /* UDS TesterPresent */
                if (keepalive && out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = 0x7eU;
                    resp_buf[out_pos++] = (uint8_t)(b2 & 0x7fU);
                }
                session_crc += (uint32_t)(0x7eU + b1);
                break;
            case 7: /* Padding update */
                pad_tx = b1;
                pad_rx = b2;
                session_crc ^= ((uint32_t)pad_tx << 8) ^ (uint32_t)pad_rx;
                break;
            case 8: /* Extended addressing toggle */
                ext_addr = (int)b1;
                tx_dl = (b2 & 1U) ? 64 : 8;
                session_crc = ((session_crc << 3) | (session_crc >> 29)) ^ (uint32_t)(ext_addr + tx_dl);
                break;
            case 9: /* Flush reassembly buffer */
                if (reasm_len > 0) {
                    session_crc ^= sub_0010c760(ch_fd, reasm, reasm_len > 16 ? 16 : reasm_len);
                    if (out_pos + 2 <= resp_cap) {
                        resp_buf[out_pos++] = reasm[0];
                        resp_buf[out_pos++] = reasm[1];
                    }
                }
                reasm_len = 0;
                break;
            case 10: /* Diagnostics snapshot */
                session_crc ^= (uint32_t)((src_id ^ dst_id) + trace_hex * 17 + iter);
                break;
            default:
                session_crc = (session_crc * 131U) ^ (uint32_t)(pci * 257 + b1 + b2);
                break;
        }
        idx += 3;
        iter++;
    }

    for (int k = 0; k < 16; k++) {
        session_crc ^= ((uint32_t)reasm[k] << ((k & 3) * 8));
    }
    sub_0010c770(ch_fd, iter, session_crc);
    if (out_pos + 2 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(session_crc & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((session_crc >> 8) & 0xffU);
    }
    return (int)(session_crc & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c740(int src_id, int dst_id, int fd_mtu, int port);
extern int sub_0010c750(int ch_fd, int block_sz, int stmin_us);
extern uint32_t sub_0010c760(int ch_fd, const uint8_t *pdu, int pdu_len);
extern void sub_0010c770(int ch_fd, int frames, uint32_t crc);
""",
        mock_impl_c="""
int sub_0010c740(int src_id, int dst_id, int fd_mtu, int port) {
    int fd = ((src_id ^ dst_id ^ fd_mtu ^ port) & 0x1ff) + 4;
    __rosetta_trace_record(0xc740U, (uint64_t)(uint32_t)src_id, (uint64_t)(uint32_t)dst_id, (uint64_t)(uint32_t)fd);
    return fd;
}
int sub_0010c750(int ch_fd, int block_sz, int stmin_us) {
    int r = (ch_fd + block_sz * 7 + stmin_us) & 0xfff;
    __rosetta_trace_record(0xc750U, (uint64_t)(uint32_t)ch_fd, (uint64_t)(uint32_t)block_sz, (uint64_t)(uint32_t)stmin_us);
    return r;
}
uint32_t sub_0010c760(int ch_fd, const uint8_t *pdu, int pdu_len) {
    uint32_t h = 0x811c9dc5U ^ (uint32_t)ch_fd;
    if (pdu && pdu_len > 0) {
        for (int i = 0; i < pdu_len; i++) h = (h ^ pdu[i]) * 16777619U;
    }
    __rosetta_trace_record(0xc760U, (uint64_t)(uint32_t)ch_fd, (uint64_t)(uint32_t)pdu_len, (uint64_t)h);
    return h;
}
void sub_0010c770(int ch_fd, int frames, uint32_t crc) {
    __rosetta_trace_record(0xc770U, (uint64_t)(uint32_t)ch_fd, (uint64_t)(uint32_t)frames, (uint64_t)crc);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "isotpserver", "can"],
    ))

    # DT3: CAN bus logging server (canlogserver pattern, ~2.6KB .text)
    items.append(_make_v10_item(
        "v10_dm_canlogserver",
        "v10_large_daemon_main",
        "canlogserver_event_engine",
        """
int canlogserver_event_engine(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int tcp_port = 28700;
    int max_clients = 8;
    int ts_mode = 1;
    int err_mask = 0x1ff;
    int silent = 0;
    int rotate_kb = 256;
    int color_out = 0;
    int ascii_fmt = 1;
    int drop_rtr = 0;
    int bus_mask = 0x0f;
    int flush_n = 16;
    int rate_cap = 1000;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char opt = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 7 + 11);
            switch (opt) {
                case 'p': tcp_port = 1024 + (v & 0x3fff); break;
                case 'c': max_clients = 1 + (v & 15); break;
                case 't': ts_mode = v & 3; break;
                case 'e': err_mask = v & 0x1fff; break;
                case 's': silent = 1; break;
                case 'r': rotate_kb = 16 + (v & 0x3ff); break;
                case 'C': color_out = 1; break;
                case 'a': ascii_fmt = (v & 1); break;
                case 'R': drop_rtr = 1; break;
                case 'b': bus_mask = (v & 0xff) | 1; break;
                case 'f': flush_n = 1 + (v & 31); break;
                case 'l': rate_cap = 50 + (v & 0x7ff); break;
                default: break;
            }
        }
    }

    int srv_fd = sub_0010c780(tcp_port, max_clients, bus_mask);
    if (srv_fd < 0) return -2;

    uint32_t client_seq[6];
    uint32_t client_drops[6];
    for (int k = 0; k < 6; k++) {
        client_seq[k] = (uint32_t)(k * 100 + ts_mode);
        client_drops[k] = 0;
    }

    uint32_t log_hash = (uint32_t)(srv_fd ^ mode_flags ^ (rotate_kb << 4));
    int bytes_logged = 0;
    int out_pos = 0;
    int pos = 0;
    int ev_cnt = 0;

    while (pos + 4 <= pkt_len && ev_cnt < 20) {
        uint8_t ev = pkt[pos] & 0x0fU;
        uint8_t cli = pkt[pos + 1] % 6U;
        uint8_t d0 = pkt[pos + 2];
        uint8_t d1 = pkt[pos + 3];
        switch (ev) {
            case 0: /* ACCEPT_CLIENT */
                client_seq[cli] = 1;
                client_drops[cli] = 0;
                log_hash ^= sub_0010c790(srv_fd, (int)cli, pkt + pos, 4);
                break;
            case 1: /* DATA_FRAME */
                if (!(drop_rtr && (d0 & 0x40U))) {
                    client_seq[cli]++;
                    bytes_logged += (ascii_fmt ? 24 : 16);
                    log_hash = (log_hash * 33U) ^ ((uint32_t)d0 << 8) ^ d1 ^ client_seq[cli];
                    if (out_pos + 2 <= resp_cap && !silent) {
                        resp_buf[out_pos++] = d0;
                        resp_buf[out_pos++] = (uint8_t)(client_seq[cli] & 0xffU);
                    }
                } else {
                    client_drops[cli]++;
                }
                break;
            case 2: /* ERR_FRAME */
                if ((d0 & err_mask) != 0) {
                    log_hash ^= sub_0010c790(srv_fd, (int)cli + 16, pkt + pos, 4);
                    client_drops[cli] += 2;
                }
                break;
            case 3: /* TS_DELTA */
                ts_mode = (ts_mode + (d0 & 3)) & 3;
                log_hash += (uint32_t)(ts_mode * 97 + d1);
                break;
            case 4: /* ROTATE_LOG */
                if (bytes_logged >= (rotate_kb & 0x7f)) {
                    bytes_logged = 0;
                    log_hash ^= 0x7f00aa55U;
                } else {
                    bytes_logged += (int)d1;
                }
                break;
            case 5: /* FLUSH_RING */
                if ((ev_cnt % flush_n) == 0 || (d0 & 1U)) {
                    log_hash ^= sub_0010c790(srv_fd, 0xff, pkt + pos, 4);
                }
                break;
            case 6: /* CLIENT_SLOW */
                client_drops[cli] += (uint32_t)(1 + (d1 & 7));
                if (client_drops[cli] > (uint32_t)(rate_cap & 0x1f)) {
                    client_seq[cli] = 0;
                    log_hash ^= 0x44332211U;
                }
                break;
            case 7: /* BUS_FILTER */
                bus_mask = ((bus_mask ^ d0) & 0xff) | 1;
                log_hash = ((log_hash << 5) | (log_hash >> 27)) ^ (uint32_t)bus_mask;
                break;
            case 8: /* COLOR_MARK */
                if (color_out && out_pos < resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(0x1bU ^ d1);
                }
                log_hash ^= (uint32_t)(d0 * 13 + d1 * 29);
                break;
            case 9: /* DROP_STATS */
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(client_drops[cli] & 0xffU);
                    resp_buf[out_pos++] = (uint8_t)(bytes_logged & 0xff);
                }
                log_hash ^= client_drops[cli] * 19U;
                break;
            default:
                log_hash = (log_hash * 29U) ^ ((uint32_t)ev << 16) ^ ((uint32_t)d0 << 8) ^ d1;
                break;
        }
        pos += 4;
        ev_cnt++;
    }

    for (int k = 0; k < 6; k++) {
        log_hash ^= (client_seq[k] * 7U) ^ (client_drops[k] << 8);
    }
    sub_0010c7a0(srv_fd, bytes_logged, log_hash);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(log_hash & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((log_hash >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((log_hash >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((log_hash >> 24) & 0xffU);
    }
    return (int)(log_hash & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c780(int port, int max_clients, int bus_mask);
extern uint32_t sub_0010c790(int srv_fd, int tag, const uint8_t *ev, int len);
extern void sub_0010c7a0(int srv_fd, int bytes_logged, uint32_t log_hash);
""",
        mock_impl_c="""
int sub_0010c780(int port, int max_clients, int bus_mask) {
    int fd = ((port ^ (max_clients << 4) ^ bus_mask) & 0x3ff) + 5;
    __rosetta_trace_record(0xc780U, (uint64_t)(uint32_t)port, (uint64_t)(uint32_t)max_clients, (uint64_t)(uint32_t)fd);
    return fd;
}
uint32_t sub_0010c790(int srv_fd, int tag, const uint8_t *ev, int len) {
    uint32_t h = 0x24681357U ^ ((uint32_t)srv_fd << 3) ^ ((uint32_t)tag << 10);
    if (ev && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 41U) ^ ev[i];
    }
    __rosetta_trace_record(0xc790U, (uint64_t)(uint32_t)srv_fd, (uint64_t)(uint32_t)tag, (uint64_t)h);
    return h;
}
void sub_0010c7a0(int srv_fd, int bytes_logged, uint32_t log_hash) {
    __rosetta_trace_record(0xc7a0U, (uint64_t)(uint32_t)srv_fd, (uint64_t)(uint32_t)bytes_logged, (uint64_t)log_hash);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c780": "Bind TCP listener for CAN bus logging server",
            "sub_0010c790": "Broadcast formatted CAN log event to subscriber ring",
            "sub_0010c7a0": "Shutdown CAN log server and commit final byte tally",
        },
        tags=["v10_large_daemon_main", "daemon", "canlogserver", "can"],
    ))

    # DT4: SAE J1939 address-claim daemon (j1939acd pattern, ~3.4KB .text)
    items.append(_make_v10_item(
        "v10_dm_j1939acd",
        "v10_large_daemon_main",
        "j1939acd_state_machine",
        """
int j1939acd_state_machine(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    uint64_t ecu_name = 0x1122334455667788ULL;
    int pref_sa = 0x80;
    int min_sa = 0x80;
    int max_sa = 0xf7;
    int wait_ms = 250;
    int cache_dirty = 0;
    int persist = 0;
    int prio = 6;
    int strict_name = 0;
    int allow_null = 1;
    int iface_id = 0;
    int retries = 3;
    int diag_on = 0;
    int self_cfg = 1;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char o = arg_stream[++i];
            int val = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                          ? (int)strtol(arg_stream + i + 1, NULL, 10)
                          : (i * 9 + 5);
            switch (o) {
                case 'a': pref_sa = val & 0xfe; break;
                case 'r': min_sa = val & 0x7f; max_sa = 0x80 | (val & 0x77); break;
                case 'w': wait_ms = 50 + (val & 0x1ff); break;
                case 'p': persist = 1; break;
                case 'P': prio = val & 7; break;
                case 's': strict_name = 1; break;
                case 'n': allow_null = 0; break;
                case 'i': iface_id = val & 7; break;
                case 'R': retries = 1 + (val & 7); break;
                case 'd': diag_on++; break;
                case 'c': self_cfg = (val & 1); break;
                case 'N': ecu_name ^= ((uint64_t)(uint32_t)val << 16) ^ (uint64_t)(uint32_t)val; break;
                case 'x': ecu_name = (ecu_name << 5) | (ecu_name >> 59); break;
                case 'm': max_sa = 0x80 + (val & 0x77); break;
                default: break;
            }
        }
    }
    if (min_sa > max_sa) {
        int tmp = min_sa;
        min_sa = max_sa;
        max_sa = tmp;
    }

    int sk = sub_0010c7c0(iface_id, pref_sa, wait_ms);
    if (sk < 0) return -2;

    uint8_t seen_table[32];
    memset(seen_table, 0, sizeof(seen_table));
    int cur_sa = pref_sa;
    int acd_state = 1; /* 0=IDLE, 1=CLAIMING, 2=CLAIMED, 3=CANNOT_CLAIM */
    uint32_t acc = (uint32_t)(ecu_name ^ (uint64_t)(sk * 31 + mode_flags));
    int out_pos = 0;
    int pos = 0;
    int step = 0;

    while (pos + 4 <= pkt_len && step < 22) {
        uint8_t msg = pkt[pos] & 0x0fU;
        uint8_t peer_sa = pkt[pos + 1];
        uint8_t hi = pkt[pos + 2];
        uint8_t lo = pkt[pos + 3];
        uint64_t peer_name = ((uint64_t)hi << 24) | ((uint64_t)lo << 8) | peer_sa;

        switch (msg) {
            case 0: /* REQUEST_FOR_AC */
                if (acd_state == 2) {
                    acc ^= sub_0010c7d0(sk, cur_sa, ecu_name, prio);
                    if (out_pos + 2 <= resp_cap) {
                        resp_buf[out_pos++] = 0xeeU;
                        resp_buf[out_pos++] = (uint8_t)cur_sa;
                    }
                } else {
                    acc += (uint32_t)(cur_sa + 17);
                }
                break;
            case 1: /* PEER_CLAIM */
                seen_table[peer_sa & 31U] = 1;
                if ((int)peer_sa == cur_sa) {
                    if (peer_name < ecu_name || (strict_name && (hi & 1U))) {
                        if (self_cfg) {
                            cur_sa++;
                            if (cur_sa > max_sa) cur_sa = min_sa;
                            acd_state = 1;
                            cache_dirty = 1;
                            acc ^= sub_0010c7d0(sk, cur_sa, ecu_name, prio);
                        } else if (allow_null) {
                            cur_sa = 0xfe;
                            acd_state = 3;
                        }
                    } else {
                        acc ^= sub_0010c7d0(sk, cur_sa, ecu_name ^ peer_name, prio);
                    }
                } else {
                    acc = (acc * 29U) ^ (uint32_t)peer_name;
                }
                break;
            case 2: /* TIMER_250MS */
                if (acd_state == 1) {
                    acd_state = 2;
                    cache_dirty = 1;
                    if (out_pos + 2 <= resp_cap) {
                        resp_buf[out_pos++] = 0xacU;
                        resp_buf[out_pos++] = (uint8_t)cur_sa;
                    }
                }
                acc ^= (uint32_t)(wait_ms + acd_state * 53);
                break;
            case 3: /* COMMANDED_ADDR */
                if (hi >= (uint8_t)min_sa && hi <= (uint8_t)max_sa) {
                    cur_sa = (int)hi;
                    acd_state = 1;
                    cache_dirty = 1;
                }
                acc ^= ((uint32_t)cur_sa << 8) ^ lo;
                break;
            case 4: /* PROBE_FREE_SA */
                for (int cand = min_sa; cand <= max_sa && cand < min_sa + 16; cand++) {
                    if (!seen_table[cand & 31]) {
                        cur_sa = cand;
                        break;
                    }
                }
                acc += (uint32_t)(cur_sa * 13);
                break;
            case 5: /* PERSIST_CACHE */
                if (persist && cache_dirty) {
                    acc ^= sub_0010c7e0(iface_id, cur_sa, ecu_name);
                    cache_dirty = 0;
                }
                break;
            case 6: /* BUS_OFF_RECOVER */
                if (retries > 0) {
                    retries--;
                    acd_state = 1;
                    acc ^= sub_0010c7d0(sk, cur_sa, ecu_name, prio);
                } else {
                    acd_state = 3;
                }
                break;
            case 7: /* NAME_UPDATE */
                ecu_name ^= ((uint64_t)hi << 40) | ((uint64_t)lo << 16);
                acc ^= (uint32_t)(ecu_name >> 16);
                break;
            case 8: /* CLEAR_SEEN */
                memset(seen_table, 0, sizeof(seen_table));
                acc ^= 0x33aa55ccU ^ lo;
                break;
            case 9: /* DIAG_DUMP */
                if (diag_on && out_pos + 3 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)acd_state;
                    resp_buf[out_pos++] = (uint8_t)cur_sa;
                    resp_buf[out_pos++] = (uint8_t)retries;
                }
                acc += (uint32_t)(step * 37 + acd_state);
                break;
            case 10: /* FORCE_NULL_CLAIM */
                if (allow_null) {
                    cur_sa = 0xfe;
                    acd_state = 3;
                    acc ^= sub_0010c7d0(sk, 0xfe, ecu_name, prio);
                }
                break;
            default:
                acc = (acc * 131U) ^ ((uint32_t)msg << 16) ^ ((uint32_t)peer_sa << 8) ^ lo;
                break;
        }
        pos += 4;
        step++;
    }

    int seen_sum = 0;
    for (int k = 0; k < 32; k++) seen_sum += seen_table[k];
    acc ^= (uint32_t)(seen_sum * 19 + cur_sa + acd_state * 7);
    sub_0010c7f0(sk, cur_sa, acd_state, acc);
    if (out_pos + 2 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(cur_sa & 0xff);
        resp_buf[out_pos++] = (uint8_t)(acd_state & 0xff);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c7c0(int iface_id, int pref_sa, int wait_ms);
extern uint32_t sub_0010c7d0(int sk, int sa, uint64_t ecu_name, int prio);
extern uint32_t sub_0010c7e0(int iface_id, int sa, uint64_t ecu_name);
extern void sub_0010c7f0(int sk, int final_sa, int state, uint32_t acc);
""",
        mock_impl_c="""
int sub_0010c7c0(int iface_id, int pref_sa, int wait_ms) {
    int sk = ((iface_id * 17) ^ pref_sa ^ wait_ms) & 0x1ff;
    __rosetta_trace_record(0xc7c0U, (uint64_t)(uint32_t)iface_id, (uint64_t)(uint32_t)pref_sa, (uint64_t)(uint32_t)(sk + 6));
    return sk + 6;
}
uint32_t sub_0010c7d0(int sk, int sa, uint64_t ecu_name, int prio) {
    uint32_t h = (uint32_t)(ecu_name ^ (ecu_name >> 32)) ^ ((uint32_t)sa << 16) ^ ((uint32_t)prio << 24) ^ (uint32_t)sk;
    __rosetta_trace_record(0xc7d0U, (uint64_t)(uint32_t)sk, (uint64_t)(uint32_t)sa, (uint64_t)h);
    return h;
}
uint32_t sub_0010c7e0(int iface_id, int sa, uint64_t ecu_name) {
    uint32_t c = (uint32_t)((ecu_name & 0xffffULL) ^ (uint64_t)(iface_id * 23 + sa));
    __rosetta_trace_record(0xc7e0U, (uint64_t)(uint32_t)iface_id, (uint64_t)(uint32_t)sa, (uint64_t)c);
    return c;
}
void sub_0010c7f0(int sk, int final_sa, int state, uint32_t acc) {
    __rosetta_trace_record(0xc7f0U, (uint64_t)(uint32_t)sk, (uint64_t)(uint32_t)((final_sa << 4) | (state & 0xf)), (uint64_t)acc);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "j1939acd", "can"],
    ))

    # DT5: V4L2 camera capture daemon (v4l2grab/ov518 pattern, ~3.0KB .text)
    items.append(_make_v10_item(
        "v10_dm_v4l2_daemon",
        "v10_large_daemon_main",
        "v4l2_capture_daemon_main",
        """
int v4l2_capture_daemon_main(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int width = 640;
    int height = 480;
    int pixfmt = 0x56595559; /* YUYV */
    int fps = 30;
    int n_bufs = 4;
    int quality = 80;
    int exposure = 120;
    int gain = 16;
    int flip_h = 0;
    int flip_v = 0;
    int use_mmap = 1;
    int dev_idx = 0;
    int awb_en = 1;
    int drop_bad = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char opt = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 11 + 3);
            switch (opt) {
                case 'W': width = 160 + ((v & 15) * 64); break;
                case 'H': height = 120 + ((v & 15) * 48); break;
                case 'f': fps = 5 + (v & 63); break;
                case 'b': n_bufs = 2 + (v & 7); break;
                case 'q': quality = 20 + (v & 63); break;
                case 'e': exposure = 10 + (v & 0x3ff); break;
                case 'g': gain = v & 0xff; break;
                case 'h': flip_h = 1; break;
                case 'v': flip_v = 1; break;
                case 'm': use_mmap = (v & 1); break;
                case 'd': dev_idx = v & 7; break;
                case 'a': awb_en = 0; break;
                case 'D': drop_bad = 1; break;
                case 'p': pixfmt = (v & 1) ? 0x47504a4d : 0x32315559; break;
                default: break;
            }
        }
    }

    int vfd = sub_0010c800(dev_idx, width, height, pixfmt);
    if (vfd < 0) return -2;
    int qok = sub_0010c810(vfd, n_bufs, use_mmap ? 1 : 2);
    if (qok < 0) return -3;

    uint32_t ring_ts[8];
    uint32_t ring_bytes[8];
    for (int k = 0; k < 8; k++) {
        ring_ts[k] = (uint32_t)(k * 33333);
        ring_bytes[k] = (uint32_t)(width + height + k);
    }

    int streaming = 0;
    int frame_seq = 0;
    int out_pos = 0;
    uint32_t acc = (uint32_t)(vfd ^ qok ^ mode_flags ^ (fps << 8));

    int pos = 0;
    int ops = 0;
    while (pos + 4 <= pkt_len && ops < 20) {
        uint8_t cmd = pkt[pos] & 0x0fU;
        uint8_t bidx = pkt[pos + 1] & 7U;
        uint8_t p1 = pkt[pos + 2];
        uint8_t p2 = pkt[pos + 3];
        switch (cmd) {
            case 0: /* STREAMON */
                streaming = 1;
                acc ^= sub_0010c820(vfd, 0x40045612U, (uint32_t)n_bufs);
                break;
            case 1: /* STREAMOFF */
                streaming = 0;
                acc ^= sub_0010c820(vfd, 0x40045613U, (uint32_t)frame_seq);
                break;
            case 2: /* QBUF */
                ring_bytes[bidx] = (uint32_t)(p1 * 16 + p2 + quality);
                acc = (acc * 31U) ^ ring_bytes[bidx];
                break;
            case 3: /* DQBUF */
                if (streaming) {
                    frame_seq++;
                    ring_ts[bidx] += (uint32_t)(1000000 / (fps > 0 ? fps : 1));
                    if (drop_bad && (p1 & 0x80U)) {
                        acc ^= 0xbadf00dU;
                    } else {
                        acc ^= ring_ts[bidx] ^ ring_bytes[bidx];
                        if (out_pos + 2 <= resp_cap) {
                            resp_buf[out_pos++] = (uint8_t)(frame_seq & 0xff);
                            resp_buf[out_pos++] = (uint8_t)(ring_bytes[bidx] & 0xffU);
                        }
                    }
                }
                break;
            case 4: /* S_CTRL EXPOSURE */
                exposure = ((int)p1 << 4) | (p2 & 0x0f);
                acc ^= sub_0010c820(vfd, 0xc008561cU, (uint32_t)exposure);
                break;
            case 5: /* S_CTRL GAIN */
                gain = (int)p1;
                acc += (uint32_t)(gain * 17 + (awb_en ? 5 : 1));
                break;
            case 6: /* S_CTRL FLIP */
                flip_h = p1 & 1;
                flip_v = p2 & 1;
                acc ^= (uint32_t)((flip_h << 1) | flip_v) * 0x10101U;
                break;
            case 7: /* JPEG_QUALITY */
                quality = 10 + (p1 & 63);
                acc = ((acc << 6) | (acc >> 26)) ^ (uint32_t)quality;
                break;
            case 8: /* TRY_FMT */
                width = 160 + ((p1 & 7) * 64);
                height = 120 + ((p2 & 7) * 48);
                acc ^= (uint32_t)(width * 3 + height * 5);
                break;
            case 9: /* QUERYBUF */
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(ring_ts[bidx] & 0xffU);
                    resp_buf[out_pos++] = (uint8_t)((ring_ts[bidx] >> 8) & 0xffU);
                }
                acc ^= ring_ts[bidx];
                break;
            case 10: /* AWB_RECAL */
                awb_en ^= 1;
                acc ^= sub_0010c820(vfd, 0x0098090cU, (uint32_t)(awb_en + gain));
                break;
            default:
                acc = (acc * 131U) ^ ((uint32_t)cmd << 16) ^ ((uint32_t)p1 << 8) ^ p2;
                break;
        }
        pos += 4;
        ops++;
    }

    for (int k = 0; k < 8; k++) acc ^= ring_ts[k] ^ (ring_bytes[k] << 3);
    sub_0010c830(vfd, frame_seq, acc);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(acc & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((acc >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((acc >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((acc >> 24) & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c800(int dev_idx, int width, int height, int pixfmt);
extern int sub_0010c810(int vfd, int n_bufs, int mem_type);
extern uint32_t sub_0010c820(int vfd, uint32_t ioctl_req, uint32_t arg);
extern void sub_0010c830(int vfd, int frames, uint32_t acc);
""",
        mock_impl_c="""
int sub_0010c800(int dev_idx, int width, int height, int pixfmt) {
    int fd = ((dev_idx * 13) ^ width ^ height ^ pixfmt) & 0x1ff;
    __rosetta_trace_record(0xc800U, (uint64_t)(uint32_t)dev_idx, (uint64_t)(uint32_t)(width + height), (uint64_t)(uint32_t)(fd + 7));
    return fd + 7;
}
int sub_0010c810(int vfd, int n_bufs, int mem_type) {
    int r = (vfd * 5 + n_bufs * 11 + mem_type) & 0x7ff;
    __rosetta_trace_record(0xc810U, (uint64_t)(uint32_t)vfd, (uint64_t)(uint32_t)n_bufs, (uint64_t)(uint32_t)mem_type);
    return r;
}
uint32_t sub_0010c820(int vfd, uint32_t ioctl_req, uint32_t arg) {
    uint32_t h = ioctl_req ^ ((uint32_t)vfd << 11) ^ (arg * 0x45d9f3bU);
    __rosetta_trace_record(0xc820U, (uint64_t)(uint32_t)vfd, (uint64_t)ioctl_req, (uint64_t)h);
    return h;
}
void sub_0010c830(int vfd, int frames, uint32_t acc) {
    __rosetta_trace_record(0xc830U, (uint64_t)(uint32_t)vfd, (uint64_t)(uint32_t)frames, (uint64_t)acc);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c800": "Open V4L2 video device and negotiate capture pixel format",
            "sub_0010c810": "Request V4L2 capture buffers (REQBUFS)",
            "sub_0010c820": "Issue V4L2 streaming or control ioctl command",
            "sub_0010c830": "Release V4L2 buffers and close capture device",
        },
        tags=["v10_large_daemon_main", "daemon", "v4l2", "camera"],
    ))

    # DT6: Coreboot CBMEM CLI utility dispatcher (cbmem pattern, ~2.9KB .text)
    items.append(_make_v10_item(
        "v10_dm_cbmem_cli",
        "v10_large_daemon_main",
        "cbmem_cli_dispatcher",
        """
int cbmem_cli_dispatcher(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int print_console = 0;
    int print_list = 0;
    int print_ts = 0;
    int print_raw = 0;
    int print_hex = 0;
    int print_ver = 0;
    int print_cov = 0;
    int dump_id = 0;
    int verbose = 0;
    int use_devmem = 1;
    int ts_unit_us = 1;
    int one_line = 0;
    int sort_entries = 0;
    int limit_rows = 32;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int n = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 5 + 1);
            switch (c) {
                case 'c': print_console = 1; break;
                case 'l': print_list = 1; break;
                case 't': print_ts = 1; break;
                case 'T': print_ts = 2; break;
                case 'r': print_raw = 1; dump_id = n & 0xffff; break;
                case 'x': print_hex = 1; dump_id = n & 0xffff; break;
                case 'V': print_ver = 1; break;
                case 'C': print_cov = 1; break;
                case 'v': verbose++; break;
                case 'm': use_devmem = (n & 1); break;
                case 'u': ts_unit_us = (n & 1) ? 1000 : 1; break;
                case '1': one_line = 1; break;
                case 's': sort_entries = 1; break;
                case 'n': limit_rows = 4 + (n & 31); break;
                default: break;
            }
        }
    }

    int mem_fd = sub_0010c840(use_devmem, mode_flags & 7);
    if (mem_fd < 0) return -2;

    uint32_t toc_id[8];
    uint32_t toc_sz[8];
    for (int k = 0; k < 8; k++) {
        toc_id[k] = 0x43424d00U | (uint32_t)(k + 1);
        toc_sz[k] = (uint32_t)(64 * (k + 1));
    }

    uint32_t out_hash = (uint32_t)(mem_fd ^ (print_console << 1) ^ (print_list << 2) ^ (print_ts << 3) ^ (print_ver << 5));
    int out_pos = 0;
    int pos = 0;
    int row = 0;

    while (pos + 4 <= pkt_len && row < limit_rows && row < 20) {
        uint8_t op = pkt[pos] & 0x0fU;
        uint8_t slot = pkt[pos + 1] & 7U;
        uint8_t b0 = pkt[pos + 2];
        uint8_t b1 = pkt[pos + 3];
        switch (op) {
            case 0: /* READ_TOC_ENTRY */
                toc_id[slot] = ((uint32_t)b0 << 8) | b1;
                toc_sz[slot] = (uint32_t)(16 + (b0 & 0x3f) * 8);
                out_hash ^= sub_0010c850(mem_fd, toc_id[slot], toc_sz[slot]);
                break;
            case 1: /* DUMP_CONSOLE */
                if (print_console || (mode_flags & 2)) {
                    out_hash ^= sub_0010c860(mem_fd, pkt + pos, 4, one_line);
                    if (out_pos + 2 <= resp_cap) {
                        resp_buf[out_pos++] = b0;
                        resp_buf[out_pos++] = b1;
                    }
                }
                break;
            case 2: /* PARSE_TIMESTAMPS */
                {
                    uint32_t ticks = ((uint32_t)b0 << 12) | ((uint32_t)b1 << 4);
                    uint32_t scaled = ticks / (uint32_t)(ts_unit_us > 0 ? ts_unit_us : 1);
                    out_hash = (out_hash * 33U) ^ scaled ^ (uint32_t)print_ts;
                }
                break;
            case 3: /* RAW_EXTRACT */
                if (print_raw || print_hex) {
                    out_hash ^= sub_0010c850(mem_fd, (uint32_t)dump_id ^ toc_id[slot], (uint32_t)(b0 + 4));
                }
                break;
            case 4: /* COVERAGE_DUMP */
                if (print_cov || (b0 & 1U)) {
                    toc_sz[slot] += (uint32_t)b1;
                    out_hash ^= (toc_sz[slot] * 19U);
                }
                break;
            case 5: /* SORT_SWAP */
                if (sort_entries) {
                    int nxt = (slot + 1) & 7;
                    if (toc_id[slot] > toc_id[nxt]) {
                        uint32_t ti = toc_id[slot];
                        toc_id[slot] = toc_id[nxt];
                        toc_id[nxt] = ti;
                    }
                }
                out_hash ^= toc_id[slot];
                break;
            case 6: /* LIST_SUMMARY */
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(toc_id[slot] & 0xffU);
                    resp_buf[out_pos++] = (uint8_t)(toc_sz[slot] & 0xffU);
                }
                out_hash += toc_sz[slot] + (uint32_t)verbose;
                break;
            case 7: /* CHECK_CHECKSUM */
                out_hash ^= sub_0010c860(mem_fd, pkt + pos, 4, verbose);
                break;
            case 8: /* PRINT_VERSION */
                if (print_ver && out_pos < resp_cap) {
                    resp_buf[out_pos++] = 0x43U;
                }
                out_hash ^= 0x01020304U ^ ((uint32_t)b0 << 8) ^ b1;
                break;
            case 9: /* ACPI_FACS_LINK */
                toc_id[slot] ^= 0x46414353U;
                out_hash = ((out_hash << 5) | (out_hash >> 27)) ^ toc_id[slot];
                break;
            default:
                out_hash = (out_hash * 131U) ^ ((uint32_t)op << 16) ^ ((uint32_t)b0 << 8) ^ b1;
                break;
        }
        pos += 4;
        row++;
    }

    for (int k = 0; k < 8; k++) out_hash ^= toc_id[k] ^ (toc_sz[k] << 4);
    sub_0010c870(mem_fd, row, out_hash);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(out_hash & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((out_hash >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((out_hash >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((out_hash >> 24) & 0xffU);
    }
    return (int)(out_hash & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c840(int use_devmem, int flags);
extern uint32_t sub_0010c850(int mem_fd, uint32_t cbmem_id, uint32_t sz);
extern uint32_t sub_0010c860(int mem_fd, const uint8_t *buf, int len, int fmt);
extern void sub_0010c870(int mem_fd, int rows, uint32_t hash);
""",
        mock_impl_c="""
int sub_0010c840(int use_devmem, int flags) {
    int fd = ((use_devmem * 19) ^ (flags * 7) ^ 0x35) & 0x1ff;
    __rosetta_trace_record(0xc840U, (uint64_t)(uint32_t)use_devmem, (uint64_t)(uint32_t)flags, (uint64_t)(uint32_t)(fd + 8));
    return fd + 8;
}
uint32_t sub_0010c850(int mem_fd, uint32_t cbmem_id, uint32_t sz) {
    uint32_t h = cbmem_id ^ (sz * 0x9e37U) ^ ((uint32_t)mem_fd << 7);
    __rosetta_trace_record(0xc850U, (uint64_t)(uint32_t)mem_fd, (uint64_t)cbmem_id, (uint64_t)h);
    return h;
}
uint32_t sub_0010c860(int mem_fd, const uint8_t *buf, int len, int fmt) {
    uint32_t h = 0x5a5a5a5aU ^ (uint32_t)mem_fd ^ ((uint32_t)fmt << 12);
    if (buf && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 29U) ^ buf[i];
    }
    __rosetta_trace_record(0xc860U, (uint64_t)(uint32_t)mem_fd, (uint64_t)(uint32_t)fmt, (uint64_t)h);
    return h;
}
void sub_0010c870(int mem_fd, int rows, uint32_t hash) {
    __rosetta_trace_record(0xc870U, (uint64_t)(uint32_t)mem_fd, (uint64_t)(uint32_t)rows, (uint64_t)hash);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "cbmem"],
    ))

    return items


def _daemon_train_b() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # DT7: I2C transfer controller daemon (i2ctransfer pattern, ~2.8KB .text)
    items.append(_make_v10_item(
        "v10_dm_i2c_ctrl",
        "v10_large_daemon_main",
        "i2c_controller_daemon",
        """
int i2c_controller_daemon(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int bus_no = 1;
    int khz = 100;
    int force_addr = 0;
    int ten_bit = 0;
    int pec_en = 0;
    int retries = 3;
    int timeout_ms = 200;
    int smbus_mode = 0;
    int burst_max = 16;
    int stretch_us = 50;
    int quiet = 0;
    int verify_wr = 0;
    int auto_inc = 1;
    int strict_ack = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 3 + 9);
            switch (c) {
                case 'b': bus_no = v & 15; break;
                case 'k': khz = (v & 1) ? 400 : 100; break;
                case 'f': force_addr = 1; break;
                case 'e': ten_bit = 1; break;
                case 'p': pec_en = 1; break;
                case 'r': retries = 1 + (v & 7); break;
                case 't': timeout_ms = 20 + (v & 0x1ff); break;
                case 's': smbus_mode = 1; break;
                case 'm': burst_max = 4 + (v & 31); break;
                case 'c': stretch_us = (v & 0x7f) * 2; break;
                case 'q': quiet = 1; break;
                case 'V': verify_wr = 1; break;
                case 'a': auto_inc = (v & 1); break;
                case 'A': strict_ack = 1; break;
                default: break;
            }
        }
    }

    int i2c_fd = sub_0010c880(bus_no, khz, ten_bit);
    if (i2c_fd < 0) return -2;

    uint8_t reg_cache[16];
    for (int k = 0; k < 16; k++) reg_cache[k] = (uint8_t)((bus_no * 17 + k * 7) & 0xff);

    uint32_t bus_sig = (uint32_t)(i2c_fd ^ mode_flags ^ (khz << 4) ^ (pec_en << 20));
    int cur_addr = 0x50;
    int cur_reg = 0;
    int nacks = 0;
    int out_pos = 0;
    int pos = 0;
    int xfers = 0;

    while (pos + 4 <= pkt_len && xfers < 22) {
        uint8_t op = pkt[pos] & 0x0fU;
        uint8_t addr = pkt[pos + 1] & 0x7fU;
        uint8_t reg = pkt[pos + 2];
        uint8_t val = pkt[pos + 3];
        switch (op) {
            case 0: /* SET_SLAVE */
                cur_addr = (int)addr | (force_addr ? 0x80 : 0);
                bus_sig ^= sub_0010c890(i2c_fd, cur_addr, 0x0703U);
                break;
            case 1: /* WRITE_REG */
                reg_cache[reg & 15U] = val;
                if (auto_inc) cur_reg = (reg + 1) & 15;
                bus_sig = (bus_sig * 31U) ^ sub_0010c8a0(i2c_fd, cur_addr, pkt + pos + 2, 2);
                if (verify_wr && reg_cache[reg & 15U] != val) nacks++;
                break;
            case 2: /* READ_REG */
                {
                    uint8_t rv = reg_cache[reg & 15U] ^ (uint8_t)(bus_sig & 0xffU);
                    if (out_pos < resp_cap && !quiet) resp_buf[out_pos++] = rv;
                    bus_sig ^= ((uint32_t)rv << 8) ^ (uint32_t)reg;
                }
                break;
            case 3: /* BLOCK_WRITE */
                {
                    int cnt = (val & 3) + 1;
                    if (cnt > burst_max) cnt = burst_max;
                    for (int j = 0; j < cnt; j++) {
                        reg_cache[(reg + j) & 15U] ^= (uint8_t)(val + j * 5);
                    }
                    bus_sig ^= sub_0010c8a0(i2c_fd, cur_addr, reg_cache + (reg & 12U), 4);
                }
                break;
            case 4: /* BLOCK_READ */
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = reg_cache[reg & 15U];
                    resp_buf[out_pos++] = reg_cache[(reg + 1) & 15U];
                }
                bus_sig += (uint32_t)(reg_cache[reg & 15U] * 13 + stretch_us);
                break;
            case 5: /* SMBUS_PEC */
                if (pec_en || smbus_mode) {
                    uint8_t pec = (uint8_t)((addr ^ reg ^ val) * 7U);
                    reg_cache[15] = pec;
                    bus_sig ^= ((uint32_t)pec << 16);
                }
                break;
            case 6: /* BUS_RECOVERY */
                if (nacks >= retries || (strict_ack && (val & 0x80U))) {
                    bus_sig ^= sub_0010c890(i2c_fd, cur_addr, 0x0720U);
                    nacks = 0;
                } else {
                    nacks++;
                }
                break;
            case 7: /* PROBE_QUICK */
                bus_sig = ((bus_sig << 4) | (bus_sig >> 28)) ^ ((uint32_t)addr * 257U) ^ (uint32_t)timeout_ms;
                break;
            case 8: /* READ_MODIFY_WRITE */
                reg_cache[reg & 15U] = (uint8_t)((reg_cache[reg & 15U] & ~val) | (addr & val));
                bus_sig ^= (uint32_t)reg_cache[reg & 15U] * 37U;
                break;
            case 9: /* SET_TIMING */
                khz = (val & 1U) ? 400 : 100;
                stretch_us = (int)reg;
                bus_sig ^= (uint32_t)(khz + stretch_us * 3);
                break;
            default:
                bus_sig = (bus_sig * 131U) ^ ((uint32_t)op << 16) ^ ((uint32_t)reg << 8) ^ val;
                break;
        }
        pos += 4;
        xfers++;
    }

    for (int k = 0; k < 16; k++) bus_sig ^= ((uint32_t)reg_cache[k] << ((k & 3) * 8));
    bus_sig ^= (uint32_t)(cur_reg * 19 + nacks * 31);
    sub_0010c8b0(i2c_fd, xfers, bus_sig);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(bus_sig & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((bus_sig >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((bus_sig >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((bus_sig >> 24) & 0xffU);
    }
    return (int)(bus_sig & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c880(int bus_no, int khz, int ten_bit);
extern uint32_t sub_0010c890(int i2c_fd, int addr, uint32_t ioctl_op);
extern uint32_t sub_0010c8a0(int i2c_fd, int addr, const uint8_t *buf, int len);
extern void sub_0010c8b0(int i2c_fd, int xfers, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010c880(int bus_no, int khz, int ten_bit) {
    int fd = ((bus_no * 11) ^ khz ^ (ten_bit << 6)) & 0x1ff;
    __rosetta_trace_record(0xc880U, (uint64_t)(uint32_t)bus_no, (uint64_t)(uint32_t)khz, (uint64_t)(uint32_t)(fd + 9));
    return fd + 9;
}
uint32_t sub_0010c890(int i2c_fd, int addr, uint32_t ioctl_op) {
    uint32_t h = ioctl_op ^ ((uint32_t)i2c_fd << 8) ^ ((uint32_t)addr * 0x101U);
    __rosetta_trace_record(0xc890U, (uint64_t)(uint32_t)i2c_fd, (uint64_t)(uint32_t)addr, (uint64_t)h);
    return h;
}
uint32_t sub_0010c8a0(int i2c_fd, int addr, const uint8_t *buf, int len) {
    uint32_t h = 0x31415926U ^ ((uint32_t)i2c_fd << 4) ^ (uint32_t)addr;
    if (buf && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 33U) ^ buf[i];
    }
    __rosetta_trace_record(0xc8a0U, (uint64_t)(uint32_t)i2c_fd, (uint64_t)(uint32_t)addr, (uint64_t)h);
    return h;
}
void sub_0010c8b0(int i2c_fd, int xfers, uint32_t sig) {
    __rosetta_trace_record(0xc8b0U, (uint64_t)(uint32_t)i2c_fd, (uint64_t)(uint32_t)xfers, (uint64_t)sig);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c880": "Open I2C bus device and configure clock rate",
            "sub_0010c890": "Issue I2C slave select or recovery ioctl",
            "sub_0010c8a0": "Execute I2C_RDWR transaction payload on active slave",
            "sub_0010c8b0": "Close I2C controller handle and record transfer count",
        },
        tags=["v10_large_daemon_main", "daemon", "i2c"],
    ))

    # DT8: Automotive UDS diagnostic server (larger ~3.8KB .text, 12 opcodes)
    items.append(_make_v10_item(
        "v10_dm_uds_diag",
        "v10_large_daemon_main",
        "uds_diagnostic_server_main",
        """
int uds_diagnostic_server_main(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int ecu_addr = 0x7e0;
    int func_addr = 0x7df;
    int s3_ms = 5000;
    int p2_ms = 50;
    int p2_ext_ms = 500;
    int sec_max_att = 3;
    int block_cap = 256;
    int allow_prog = 0;
    int dtc_mask = 0xff;
    int suppress_pos = 0;
    int vin_lock = 1;
    int baud_k = 500;
    int trace_en = 0;
    int force_reset = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 7 + 2);
            switch (c) {
                case 'a': ecu_addr = 0x700 | (v & 0xff); break;
                case 'f': func_addr = 0x700 | (v & 0xff); break;
                case 's': s3_ms = 500 + (v & 0xfff); break;
                case 'p': p2_ms = 10 + (v & 0xff); break;
                case 'P': p2_ext_ms = 100 + (v & 0x3ff); break;
                case 'k': sec_max_att = 1 + (v & 7); break;
                case 'b': block_cap = 32 + ((v & 7) * 32); break;
                case 'w': allow_prog = 1; break;
                case 'm': dtc_mask = v & 0xff; break;
                case 'S': suppress_pos = 1; break;
                case 'V': vin_lock = (v & 1); break;
                case 'B': baud_k = (v & 1) ? 1000 : 500; break;
                case 't': trace_en++; break;
                case 'r': force_reset = 1; break;
                default: break;
            }
        }
    }

    int ctx = sub_0010c8c0(ecu_addr, func_addr, baud_k);
    if (ctx < 0) return -2;

    uint32_t did_store[8];
    uint32_t dtc_log[8];
    for (int k = 0; k < 8; k++) {
        did_store[k] = 0xf100U | (uint32_t)(k * 17 + 3);
        dtc_log[k] = ((uint32_t)(k + 1) << 16) | (uint32_t)(dtc_mask & 0xff);
    }

    int session = 1; /* 1=default, 2=prog, 3=extended */
    int sec_lvl = 0;
    int sec_att = 0;
    uint32_t last_seed = 0x12345678U;
    int dl_active = 0;
    int dl_seq = 0;
    int out_pos = 0;
    uint32_t acc = (uint32_t)(ctx ^ mode_flags ^ s3_ms ^ (p2_ms << 8));

    int pos = 0;
    int reqs = 0;
    while (pos + 4 <= pkt_len && reqs < 24) {
        uint8_t sid = pkt[pos] & 0x0fU;
        uint8_t subfn = pkt[pos + 1];
        uint8_t d0 = pkt[pos + 2];
        uint8_t d1 = pkt[pos + 3];
        int slot = d0 & 7;
        switch (sid) {
            case 0: /* 0x10 DiagnosticSessionControl */
                {
                    int target = (subfn & 3) + 1;
                    if (target == 2 && !allow_prog && sec_lvl == 0) {
                        acc ^= 0x7f1033U;
                    } else {
                        session = target;
                        if (session == 1) sec_lvl = 0;
                        if (!suppress_pos && out_pos + 2 <= resp_cap) {
                            resp_buf[out_pos++] = 0x50U;
                            resp_buf[out_pos++] = (uint8_t)session;
                        }
                        acc ^= sub_0010c8d0(ctx, 0x10, session, p2_ext_ms);
                    }
                }
                break;
            case 1: /* 0x11 ECUReset */
                if (force_reset || session >= 2) {
                    session = 1;
                    sec_lvl = 0;
                    dl_active = 0;
                    acc ^= sub_0010c8d0(ctx, 0x11, (int)(subfn & 3), 0);
                } else {
                    acc ^= 0x7f1122U;
                }
                break;
            case 2: /* 0x14 ClearDiagnosticInformation */
                for (int k = 0; k < 8; k++) dtc_log[k] &= ~(uint32_t)(d0 & dtc_mask);
                acc = (acc * 31U) ^ (uint32_t)(d0 * 19 + d1);
                break;
            case 3: /* 0x19 ReadDTCInformation */
                {
                    int found = 0;
                    for (int k = 0; k < 8; k++) {
                        if ((dtc_log[k] & (uint32_t)dtc_mask) != 0) found++;
                    }
                    if (out_pos + 2 <= resp_cap) {
                        resp_buf[out_pos++] = 0x59U;
                        resp_buf[out_pos++] = (uint8_t)found;
                    }
                    acc ^= (uint32_t)(found * 43 + dtc_log[slot]);
                }
                break;
            case 4: /* 0x22 ReadDataByIdentifier */
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(did_store[slot] & 0xffU);
                    resp_buf[out_pos++] = (uint8_t)((did_store[slot] >> 8) & 0xffU);
                }
                acc ^= sub_0010c8e0(ctx, did_store[slot], pkt + pos, 4);
                break;
            case 5: /* 0x27 SecurityAccess */
                if ((subfn & 1U) == 1U) {
                    last_seed = sub_0010c8d0(ctx, 0x27, (int)subfn, (int)(d0 ^ d1));
                    acc ^= last_seed;
                } else {
                    uint32_t expect = (last_seed ^ 0xa5a55a5aU) & 0xffffU;
                    uint32_t got = ((uint32_t)d0 << 8) | d1;
                    if ((got & 3U) == (expect & 3U)) {
                        sec_lvl = (subfn >> 1) & 7;
                        if (sec_lvl == 0) sec_lvl = 1;
                        sec_att = 0;
                    } else {
                        sec_att++;
                        if (sec_att >= sec_max_att) acc ^= 0x7f2736U;
                    }
                    acc ^= (uint32_t)(sec_lvl * 101 + sec_att * 17);
                }
                break;
            case 6: /* 0x2E WriteDataByIdentifier */
                if (sec_lvl > 0 && !(vin_lock && slot == 0)) {
                    did_store[slot] = ((uint32_t)d0 << 8) | d1;
                    acc ^= sub_0010c8e0(ctx, did_store[slot], pkt + pos, 4);
                } else {
                    acc ^= 0x7f2e33U;
                }
                break;
            case 7: /* 0x31 RoutineControl */
                acc ^= sub_0010c8d0(ctx, 0x31, (int)(subfn & 3), ((int)d0 << 8) | d1);
                break;
            case 8: /* 0x34 RequestDownload */
                if (session == 2 || allow_prog) {
                    dl_active = 1;
                    dl_seq = 1;
                    acc ^= (uint32_t)(block_cap + d0 * 16 + d1);
                } else {
                    acc ^= 0x7f347eU;
                }
                break;
            case 9: /* 0x36 TransferData */
                if (dl_active) {
                    dl_seq = (dl_seq + 1) & 0xff;
                    did_store[dl_seq & 7] ^= ((uint32_t)d0 << 8) | d1;
                    acc ^= sub_0010c8e0(ctx, (uint32_t)dl_seq, pkt + pos, 4);
                }
                break;
            case 10: /* 0x37 RequestTransferExit */
                dl_active = 0;
                acc = ((acc << 7) | (acc >> 25)) ^ (uint32_t)(dl_seq * 29 + trace_en);
                break;
            case 11: /* 0x3E TesterPresent */
                if (!suppress_pos && out_pos < resp_cap) resp_buf[out_pos++] = 0x7eU;
                acc += (uint32_t)(s3_ms + p2_ms);
                break;
            default:
                acc = (acc * 131U) ^ ((uint32_t)sid << 16) ^ ((uint32_t)subfn << 8) ^ d1;
                break;
        }
        pos += 4;
        reqs++;
    }

    for (int k = 0; k < 8; k++) acc ^= did_store[k] ^ dtc_log[k];
    sub_0010c8f0(ctx, reqs, session, acc);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(acc & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((acc >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((acc >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((acc >> 24) & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c8c0(int ecu_addr, int func_addr, int baud_k);
extern uint32_t sub_0010c8d0(int ctx, int sid, int subfn, int param);
extern uint32_t sub_0010c8e0(int ctx, uint32_t did, const uint8_t *buf, int len);
extern void sub_0010c8f0(int ctx, int reqs, int session, uint32_t acc);
""",
        mock_impl_c="""
int sub_0010c8c0(int ecu_addr, int func_addr, int baud_k) {
    int ctx = ((ecu_addr ^ func_addr ^ baud_k) & 0x1ff) + 10;
    __rosetta_trace_record(0xc8c0U, (uint64_t)(uint32_t)ecu_addr, (uint64_t)(uint32_t)baud_k, (uint64_t)(uint32_t)ctx);
    return ctx;
}
uint32_t sub_0010c8d0(int ctx, int sid, int subfn, int param) {
    uint32_t r = ((uint32_t)sid << 16) ^ ((uint32_t)subfn << 8) ^ (uint32_t)(param * 17 + ctx);
    __rosetta_trace_record(0xc8d0U, (uint64_t)(uint32_t)ctx, (uint64_t)(uint32_t)sid, (uint64_t)r);
    return r;
}
uint32_t sub_0010c8e0(int ctx, uint32_t did, const uint8_t *buf, int len) {
    uint32_t h = did ^ ((uint32_t)ctx << 6);
    if (buf && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 41U) ^ buf[i];
    }
    __rosetta_trace_record(0xc8e0U, (uint64_t)(uint32_t)ctx, (uint64_t)did, (uint64_t)h);
    return h;
}
void sub_0010c8f0(int ctx, int reqs, int session, uint32_t acc) {
    __rosetta_trace_record(0xc8f0U, (uint64_t)(uint32_t)ctx, (uint64_t)(uint32_t)((reqs << 4) | (session & 0xf)), (uint64_t)acc);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "uds"],
    ))

    # DT9: SPI-NOR flash programmer daemon (flashrom-like, ~3.4KB .text)
    items.append(_make_v10_item(
        "v10_dm_spiflash_prog",
        "v10_large_daemon_main",
        "spiflash_programmer_daemon",
        """
int spiflash_programmer_daemon(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int spi_bus = 0;
    int chip_sel = 0;
    int mhz = 12;
    int quad_io = 0;
    int addr4b = 0;
    int sector_kb = 4;
    int page_sz = 256;
    int wp_en = 1;
    int verify_en = 1;
    int force_erase = 0;
    int retries = 2;
    int dummy_cyc = 8;
    int fast_rd = 1;
    int dry_run = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 5 + 4);
            switch (c) {
                case 'b': spi_bus = v & 7; break;
                case 'c': chip_sel = v & 3; break;
                case 'f': mhz = 1 + (v & 63); break;
                case 'q': quad_io = 1; break;
                case '4': addr4b = 1; break;
                case 's': sector_kb = (v & 1) ? 64 : 4; break;
                case 'p': page_sz = (v & 1) ? 512 : 256; break;
                case 'w': wp_en = 0; break;
                case 'V': verify_en = (v & 1); break;
                case 'E': force_erase = 1; break;
                case 'r': retries = 1 + (v & 7); break;
                case 'd': dummy_cyc = 4 + (v & 15); break;
                case 'F': fast_rd = (v & 1); break;
                case 'n': dry_run = 1; break;
                default: break;
            }
        }
    }

    int sfd = sub_0010c900(spi_bus, chip_sel, mhz);
    if (sfd < 0) return -2;
    uint32_t jedec = sub_0010c910(sfd, 0x9fU, 0);

    uint8_t page_buf[32];
    uint8_t sec_dirty[8];
    for (int k = 0; k < 32; k++) page_buf[k] = 0xffU;
    for (int k = 0; k < 8; k++) sec_dirty[k] = 0;

    int wel = 0;
    uint8_t sr1 = (uint8_t)(wp_en ? 0x1cU : 0x00U);
    uint32_t crc = jedec ^ (uint32_t)(mode_flags ^ (addr4b << 12) ^ (quad_io << 13));
    int out_pos = 0;
    int pos = 0;
    int ops = 0;

    while (pos + 4 <= pkt_len && ops < 22) {
        uint8_t op = pkt[pos] & 0x0fU;
        uint8_t sec = pkt[pos + 1] & 7U;
        uint8_t off = pkt[pos + 2] & 31U;
        uint8_t val = pkt[pos + 3];
        switch (op) {
            case 0: /* WREN */
                wel = 1;
                sr1 |= 0x02U;
                crc ^= sub_0010c910(sfd, 0x06U, sr1);
                break;
            case 1: /* WRDI */
                wel = 0;
                sr1 &= (uint8_t)~0x02U;
                crc ^= (uint32_t)(sr1 + 0x04U);
                break;
            case 2: /* RDSR */
                if (out_pos < resp_cap) resp_buf[out_pos++] = sr1;
                crc = (crc * 31U) ^ sr1;
                break;
            case 3: /* WRSR */
                if (wel && !dry_run) {
                    sr1 = (uint8_t)((val & 0x7cU) | (wp_en ? 0x04U : 0U));
                    wel = 0;
                    crc ^= sub_0010c910(sfd, 0x01U, sr1);
                }
                break;
            case 4: /* PAGE_PROGRAM */
                if (wel && !dry_run && !(wp_en && sec == 0)) {
                    page_buf[off] &= val;
                    page_buf[(off + 1) & 31U] &= (uint8_t)(val ^ 0x3cU);
                    sec_dirty[sec] = 1;
                    wel = 0;
                    crc ^= sub_0010c920(sfd, ((uint32_t)sec << 12) | off, page_buf + (off & 28U), 4);
                } else {
                    crc ^= 0x5500aaU;
                }
                break;
            case 5: /* SECTOR_ERASE */
                if ((wel || force_erase) && !dry_run) {
                    for (int j = 0; j < 4; j++) page_buf[((sec * 4) + j) & 31U] = 0xffU;
                    sec_dirty[sec] = 0;
                    wel = 0;
                    crc ^= sub_0010c910(sfd, (sector_kb == 64) ? 0xd8U : 0x20U, sec);
                }
                break;
            case 6: /* FAST_READ */
                {
                    uint8_t b = page_buf[off];
                    if (out_pos + 2 <= resp_cap) {
                        resp_buf[out_pos++] = b;
                        resp_buf[out_pos++] = (uint8_t)(fast_rd ? dummy_cyc : 0);
                    }
                    crc ^= ((uint32_t)b << 8) ^ (uint32_t)(quad_io ? 0xebU : 0x0bU);
                }
                break;
            case 7: /* VERIFY_PAGE */
                if (verify_en) {
                    crc ^= sub_0010c920(sfd, (uint32_t)page_sz + off, page_buf, 8);
                }
                break;
            case 8: /* ENTER_4B */
                addr4b = val & 1;
                crc ^= sub_0010c910(sfd, addr4b ? 0xb7U : 0xe9U, (uint32_t)retries);
                break;
            case 9: /* QUAD_ENABLE */
                quad_io = (val & 1);
                sr1 = (uint8_t)(quad_io ? (sr1 | 0x40U) : (sr1 & ~0x40U));
                crc = ((crc << 5) | (crc >> 27)) ^ sr1;
                break;
            case 10: /* READ_SFDP */
                crc ^= (jedec >> 4) ^ ((uint32_t)sec << 8) ^ val;
                break;
            default:
                crc = (crc * 131U) ^ ((uint32_t)op << 16) ^ ((uint32_t)off << 8) ^ val;
                break;
        }
        pos += 4;
        ops++;
    }

    for (int k = 0; k < 32; k++) crc ^= ((uint32_t)page_buf[k] << ((k & 3) * 8));
    for (int k = 0; k < 8; k++) crc += (uint32_t)(sec_dirty[k] * (k + 1) * 19);
    sub_0010c930(sfd, ops, crc);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(crc & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((crc >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((crc >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((crc >> 24) & 0xffU);
    }
    return (int)(crc & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c900(int spi_bus, int cs, int mhz);
extern uint32_t sub_0010c910(int sfd, uint32_t cmd, uint32_t arg);
extern uint32_t sub_0010c920(int sfd, uint32_t addr, const uint8_t *data, int len);
extern void sub_0010c930(int sfd, int ops, uint32_t crc);
""",
        mock_impl_c="""
int sub_0010c900(int spi_bus, int cs, int mhz) {
    int fd = ((spi_bus * 17) ^ (cs * 7) ^ mhz) & 0x1ff;
    __rosetta_trace_record(0xc900U, (uint64_t)(uint32_t)spi_bus, (uint64_t)(uint32_t)mhz, (uint64_t)(uint32_t)(fd + 11));
    return fd + 11;
}
uint32_t sub_0010c910(int sfd, uint32_t cmd, uint32_t arg) {
    uint32_t r = 0xef4018U ^ (cmd << 12) ^ (arg * 23U) ^ (uint32_t)sfd;
    __rosetta_trace_record(0xc910U, (uint64_t)(uint32_t)sfd, (uint64_t)cmd, (uint64_t)r);
    return r;
}
uint32_t sub_0010c920(int sfd, uint32_t addr, const uint8_t *data, int len) {
    uint32_t h = addr ^ ((uint32_t)sfd << 5);
    if (data && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 37U) ^ data[i];
    }
    __rosetta_trace_record(0xc920U, (uint64_t)(uint32_t)sfd, (uint64_t)addr, (uint64_t)h);
    return h;
}
void sub_0010c930(int sfd, int ops, uint32_t crc) {
    __rosetta_trace_record(0xc930U, (uint64_t)(uint32_t)sfd, (uint64_t)(uint32_t)ops, (uint64_t)crc);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c900": "Open spidev bus handle and set SCLK frequency",
            "sub_0010c910": "Send single SPI-NOR opcode (WREN/RDID/ERASE)",
            "sub_0010c920": "Transfer SPI-NOR page data buffer at address",
            "sub_0010c930": "Release SPI programmer handle and report CRC",
        },
        tags=["v10_large_daemon_main", "daemon", "spiflash"],
    ))

    # DT10: Ethernet PTP clock servo daemon (ptp4l-like, ~2.8KB .text)
    items.append(_make_v10_item(
        "v10_dm_ptp_servo",
        "v10_large_daemon_main",
        "ptp_clock_servo_daemon",
        """
int ptp_clock_servo_daemon(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int domain = 0;
    int prio1 = 128;
    int prio2 = 128;
    int delay_mech = 1; /* 1=E2E, 2=P2P */
    int hw_ts = 1;
    int slave_only = 0;
    int sync_intv = 0;
    int step_thresh = 500;
    int kp_scale = 70;
    int ki_scale = 30;
    int log_stat = 0;
    int transport = 1; /* 1=UDPv4, 2=L2 */
    int max_slew = 10000;
    int gm_cap = 1;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 13 + 7);
            switch (c) {
                case 'd': domain = v & 0x7f; break;
                case '1': prio1 = v & 0xff; break;
                case '2': prio2 = v & 0xff; break;
                case 'P': delay_mech = 2; break;
                case 'E': delay_mech = 1; break;
                case 'S': hw_ts = 0; break;
                case 's': slave_only = 1; break;
                case 'i': sync_intv = (v & 7) - 3; break;
                case 't': step_thresh = 50 + (v & 0x3ff); break;
                case 'p': kp_scale = 10 + (v & 0x7f); break;
                case 'I': ki_scale = 5 + (v & 0x3f); break;
                case 'v': log_stat++; break;
                case '2' + 40: transport = 2; break; /* 'Z' */
                case 'm': max_slew = 500 + (v & 0x3fff); break;
                case 'g': gm_cap = (v & 1); break;
                default: break;
            }
        }
    }

    int phc_fd = sub_0010c940(domain, hw_ts, transport);
    if (phc_fd < 0) return -2;

    int64_t offset_ns = 0;
    int64_t path_delay = 120;
    int64_t freq_ppb = 0;
    int port_state = slave_only ? 9 : 6; /* 6=MASTER, 9=SLAVE */
    uint32_t clk_sig = (uint32_t)(phc_fd ^ mode_flags ^ (prio1 << 8) ^ prio2);
    int out_pos = 0;
    int pos = 0;
    int evs = 0;

    while (pos + 4 <= pkt_len && evs < 20) {
        uint8_t msg = pkt[pos] & 0x0fU;
        int d_hi = (int)(int8_t)pkt[pos + 1];
        int d_lo = (int)pkt[pos + 2];
        uint8_t flg = pkt[pos + 3];
        int64_t sample = (int64_t)d_hi * 64 + d_lo;
        switch (msg) {
            case 0: /* SYNC */
                offset_ns = sample - path_delay;
                if (offset_ns > step_thresh || offset_ns < -step_thresh) {
                    clk_sig ^= sub_0010c950(phc_fd, (int32_t)offset_ns, 1);
                } else {
                    freq_ppb += (offset_ns * kp_scale) / 100 + (offset_ns * ki_scale) / 200;
                    if (freq_ppb > max_slew) freq_ppb = max_slew;
                    if (freq_ppb < -max_slew) freq_ppb = -max_slew;
                    clk_sig ^= sub_0010c950(phc_fd, (int32_t)freq_ppb, 0);
                }
                break;
            case 1: /* FOLLOW_UP */
                offset_ns += (sample >> 2);
                clk_sig = (clk_sig * 31U) ^ (uint32_t)(offset_ns & 0xffff);
                break;
            case 2: /* DELAY_REQ */
                if (delay_mech == 1 && out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = 0x01U;
                    resp_buf[out_pos++] = flg;
                }
                clk_sig += (uint32_t)(d_lo * 13 + domain);
                break;
            case 3: /* DELAY_RESP */
                path_delay = (path_delay * 3 + (sample < 0 ? -sample : sample)) / 4;
                clk_sig ^= (uint32_t)(path_delay & 0xffff);
                break;
            case 4: /* PDELAY_RESP */
                if (delay_mech == 2) {
                    path_delay = (sample < 0 ? -sample : sample) + 10;
                    clk_sig ^= sub_0010c950(phc_fd, (int32_t)path_delay, 2);
                }
                break;
            case 5: /* ANNOUNCE_BMCA */
                if (!slave_only && gm_cap) {
                    if ((int)flg < prio1) port_state = 9;
                    else port_state = 6;
                }
                clk_sig ^= (uint32_t)(port_state * 37 + prio1);
                break;
            case 6: /* SIGNALING */
                sync_intv = (int)(flg & 7U) - 3;
                clk_sig ^= (uint32_t)((sync_intv + 8) * 19);
                break;
            case 7: /* MGMT_GET */
                if (out_pos + 3 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)port_state;
                    resp_buf[out_pos++] = (uint8_t)(offset_ns & 0xff);
                    resp_buf[out_pos++] = (uint8_t)(freq_ppb & 0xff);
                }
                clk_sig ^= (uint32_t)(log_stat * 11 + evs);
                break;
            case 8: /* FAULT_CLEAR */
                freq_ppb = 0;
                port_state = slave_only ? 9 : 4;
                clk_sig ^= 0x77aa3311U;
                break;
            default:
                clk_sig = (clk_sig * 131U) ^ ((uint32_t)msg << 16) ^ ((uint32_t)d_lo << 8) ^ flg;
                break;
        }
        pos += 4;
        evs++;
    }

    clk_sig ^= (uint32_t)((offset_ns ^ freq_ppb ^ path_delay) & 0xffffffffULL);
    sub_0010c960(phc_fd, port_state, clk_sig);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(clk_sig & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((clk_sig >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((clk_sig >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((clk_sig >> 24) & 0xffU);
    }
    return (int)(clk_sig & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c940(int domain, int hw_ts, int transport);
extern uint32_t sub_0010c950(int phc_fd, int32_t adj_val, int is_step);
extern void sub_0010c960(int phc_fd, int port_state, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010c940(int domain, int hw_ts, int transport) {
    int fd = ((domain * 13) ^ (hw_ts << 4) ^ transport) & 0x1ff;
    __rosetta_trace_record(0xc940U, (uint64_t)(uint32_t)domain, (uint64_t)(uint32_t)hw_ts, (uint64_t)(uint32_t)(fd + 12));
    return fd + 12;
}
uint32_t sub_0010c950(int phc_fd, int32_t adj_val, int is_step) {
    uint32_t h = ((uint32_t)adj_val * 0x9e3779b1U) ^ ((uint32_t)phc_fd << 7) ^ ((uint32_t)is_step << 28);
    __rosetta_trace_record(0xc950U, (uint64_t)(uint32_t)phc_fd, (uint64_t)(uint32_t)adj_val, (uint64_t)h);
    return h;
}
void sub_0010c960(int phc_fd, int port_state, uint32_t sig) {
    __rosetta_trace_record(0xc960U, (uint64_t)(uint32_t)phc_fd, (uint64_t)(uint32_t)port_state, (uint64_t)sig);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "ptp"],
    ))

    # DT11: PMIC voltage rail & thermal watchdog supervisor (~3.1KB .text)
    items.append(_make_v10_item(
        "v10_dm_pmic_wdt",
        "v10_large_daemon_main",
        "pmic_thermal_supervisor_main",
        """
int pmic_thermal_supervisor_main(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int wdt_sec = 30;
    int crit_c = 105;
    int warn_c = 85;
    int buck_cnt = 4;
    int ldo_cnt = 4;
    int dvfs_en = 1;
    int brownout_mv = 2850;
    int fan_min = 25;
    int poll_ms = 100;
    int latch_fault = 0;
    int eco_mode = 0;
    int i2c_addr = 0x48;
    int hyst_c = 5;
    int log_events = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 5 + 8);
            switch (c) {
                case 'w': wdt_sec = 5 + (v & 0x7f); break;
                case 'C': crit_c = 80 + (v & 63); break;
                case 'W': warn_c = 60 + (v & 31); break;
                case 'b': buck_cnt = 1 + (v & 7); break;
                case 'l': ldo_cnt = 1 + (v & 7); break;
                case 'd': dvfs_en = (v & 1); break;
                case 'u': brownout_mv = 2500 + ((v & 15) * 50); break;
                case 'f': fan_min = 10 + (v & 63); break;
                case 'p': poll_ms = 20 + (v & 0xff); break;
                case 'L': latch_fault = 1; break;
                case 'e': eco_mode = 1; break;
                case 'a': i2c_addr = 0x40 | (v & 0x1f); break;
                case 'h': hyst_c = 1 + (v & 15); break;
                case 'v': log_events++; break;
                default: break;
            }
        }
    }

    int pfd = sub_0010c980(i2c_addr, wdt_sec, brownout_mv);
    if (pfd < 0) return -2;

    int rail_mv[8];
    int rail_on[8];
    for (int k = 0; k < 8; k++) {
        rail_mv[k] = 900 + k * 150;
        rail_on[k] = (k < buck_cnt) ? 1 : 0;
    }

    int temp_c = 45;
    int fan_pwm = fan_min;
    int wdt_kicks = 0;
    int fault_bits = 0;
    int out_pos = 0;
    uint32_t sup_sig = (uint32_t)(pfd ^ mode_flags ^ (crit_c << 8) ^ warn_c);

    int pos = 0;
    int ticks = 0;
    while (pos + 4 <= pkt_len && ticks < 20) {
        uint8_t cmd = pkt[pos] & 0x0fU;
        uint8_t rail = pkt[pos + 1] & 7U;
        uint8_t p1 = pkt[pos + 2];
        uint8_t p2 = pkt[pos + 3];
        switch (cmd) {
            case 0: /* RAIL_ENABLE */
                rail_on[rail] = (p1 & 1);
                sup_sig ^= sub_0010c990(pfd, (int)rail, rail_mv[rail], rail_on[rail]);
                break;
            case 1: /* SET_RAIL_MV */
                {
                    int target = 600 + (int)p1 * 10;
                    if (eco_mode && target > 1200) target -= 100;
                    rail_mv[rail] = target;
                    sup_sig ^= sub_0010c990(pfd, (int)rail, target, rail_on[rail]);
                }
                break;
            case 2: /* THERMAL_SAMPLE */
                temp_c = 25 + (p1 & 0x7f);
                if (temp_c >= crit_c) {
                    fault_bits |= 1;
                    fan_pwm = 100;
                    rail_on[rail] = 0;
                } else if (temp_c >= warn_c) {
                    fan_pwm = 75;
                    if (dvfs_en && rail_mv[rail] > 750) rail_mv[rail] -= 50;
                } else if (temp_c < warn_c - hyst_c) {
                    fan_pwm = fan_min;
                }
                sup_sig = (sup_sig * 31U) ^ (uint32_t)(temp_c * 17 + fan_pwm);
                break;
            case 3: /* WDT_KICK */
                wdt_kicks++;
                sup_sig ^= sub_0010c9a0(pfd, wdt_sec, wdt_kicks);
                break;
            case 4: /* VIN_MONITOR */
                {
                    int vin = 2400 + (int)p1 * 8;
                    if (vin < brownout_mv) {
                        fault_bits |= 2;
                        sup_sig ^= 0x0b000011U;
                    }
                    sup_sig += (uint32_t)vin;
                }
                break;
            case 5: /* FAN_OVERRIDE */
                fan_pwm = (p1 > 100) ? 100 : (int)p1;
                if (fan_pwm < fan_min) fan_pwm = fan_min;
                sup_sig ^= (uint32_t)(fan_pwm * 43 + p2);
                break;
            case 6: /* CLEAR_FAULTS */
                if (!latch_fault || (p1 == 0xa5U)) {
                    fault_bits = 0;
                }
                sup_sig ^= (uint32_t)(fault_bits * 29 + ldo_cnt);
                break;
            case 7: /* READ_TELEMETRY */
                if (out_pos + 3 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)temp_c;
                    resp_buf[out_pos++] = (uint8_t)fan_pwm;
                    resp_buf[out_pos++] = (uint8_t)fault_bits;
                }
                sup_sig ^= (uint32_t)(poll_ms + log_events * 7);
                break;
            case 8: /* ECO_TOGGLE */
                eco_mode ^= 1;
                sup_sig = ((sup_sig << 5) | (sup_sig >> 27)) ^ (uint32_t)(eco_mode + rail_mv[rail]);
                break;
            default:
                sup_sig = (sup_sig * 131U) ^ ((uint32_t)cmd << 16) ^ ((uint32_t)p1 << 8) ^ p2;
                break;
        }
        pos += 4;
        ticks++;
    }

    for (int k = 0; k < 8; k++) sup_sig ^= (uint32_t)(rail_mv[k] * (rail_on[k] + 1));
    sub_0010c9b0(pfd, fault_bits, wdt_kicks, sup_sig);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(sup_sig & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((sup_sig >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((sup_sig >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((sup_sig >> 24) & 0xffU);
    }
    return (int)(sup_sig & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c980(int i2c_addr, int wdt_sec, int brownout_mv);
extern uint32_t sub_0010c990(int pfd, int rail, int mv, int enable);
extern uint32_t sub_0010c9a0(int pfd, int wdt_sec, int kicks);
extern void sub_0010c9b0(int pfd, int faults, int kicks, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010c980(int i2c_addr, int wdt_sec, int brownout_mv) {
    int fd = ((i2c_addr * 19) ^ wdt_sec ^ brownout_mv) & 0x1ff;
    __rosetta_trace_record(0xc980U, (uint64_t)(uint32_t)i2c_addr, (uint64_t)(uint32_t)wdt_sec, (uint64_t)(uint32_t)(fd + 13));
    return fd + 13;
}
uint32_t sub_0010c990(int pfd, int rail, int mv, int enable) {
    uint32_t r = ((uint32_t)rail << 16) ^ (uint32_t)(mv * 13 + enable * 0x55 + pfd);
    __rosetta_trace_record(0xc990U, (uint64_t)(uint32_t)pfd, (uint64_t)(uint32_t)rail, (uint64_t)r);
    return r;
}
uint32_t sub_0010c9a0(int pfd, int wdt_sec, int kicks) {
    uint32_t r = ((uint32_t)wdt_sec << 8) ^ (uint32_t)(kicks * 31 + pfd);
    __rosetta_trace_record(0xc9a0U, (uint64_t)(uint32_t)pfd, (uint64_t)(uint32_t)kicks, (uint64_t)r);
    return r;
}
void sub_0010c9b0(int pfd, int faults, int kicks, uint32_t sig) {
    __rosetta_trace_record(0xc9b0U, (uint64_t)(uint32_t)pfd, (uint64_t)(uint32_t)((faults << 16) | (kicks & 0xffff)), (uint64_t)sig);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010c980": "Initialize PMIC controller and hardware watchdog window",
            "sub_0010c990": "Program PMIC buck/LDO rail voltage and enable bit",
            "sub_0010c9a0": "Pet hardware watchdog timer counter",
            "sub_0010c9b0": "Flush PMIC fault register and close supervisor handle",
        },
        tags=["v10_large_daemon_main", "daemon", "pmic", "watchdog"],
    ))

    # DT12: GPIO line-event & PWM/ADC controller daemon (~3.3KB .text)
    items.append(_make_v10_item(
        "v10_dm_gpio_pwm_ctrl",
        "v10_large_daemon_main",
        "gpio_pwm_controller_main",
        """
int gpio_pwm_controller_main(const char *arg_stream, const uint8_t *pkt, int pkt_len, uint8_t *resp_buf, int resp_cap, int mode_flags) {
    if (!arg_stream || !pkt || pkt_len < 4 || !resp_buf || resp_cap < 8) return -1;
    int chip_id = 0;
    int debounce_us = 100;
    int active_low = 0;
    int pull_mode = 1;
    int pwm_hz = 1000;
    int adc_bits = 12;
    int adc_avg = 4;
    int edge_mode = 3;
    int open_drain = 0;
    int safe_mask = 0xff;
    int watch_ms = 50;
    int invert_pwm = 0;
    int batch_en = 0;
    int diag_lvl = 0;

    for (int i = 0; arg_stream[i] != '\\0' && i < 160; i++) {
        if (arg_stream[i] == '-' && arg_stream[i + 1] != '\\0') {
            char c = arg_stream[++i];
            int v = (arg_stream[i + 1] >= '0' && arg_stream[i + 1] <= '9')
                        ? (int)strtol(arg_stream + i + 1, NULL, 10)
                        : (i * 9 + 1);
            switch (c) {
                case 'c': chip_id = v & 7; break;
                case 'd': debounce_us = 10 + (v & 0x3ff); break;
                case 'l': active_low = 1; break;
                case 'u': pull_mode = v & 3; break;
                case 'f': pwm_hz = 100 + ((v & 31) * 100); break;
                case 'b': adc_bits = (v & 1) ? 16 : 12; break;
                case 'a': adc_avg = 1 + (v & 7); break;
                case 'e': edge_mode = v & 3; break;
                case 'o': open_drain = 1; break;
                case 'm': safe_mask = (v & 0xff) | 1; break;
                case 'w': watch_ms = 10 + (v & 0xff); break;
                case 'i': invert_pwm = 1; break;
                case 'B': batch_en = 1; break;
                case 'v': diag_lvl++; break;
                default: break;
            }
        }
    }

    int gfd = sub_0010c9c0(chip_id, safe_mask, pull_mode);
    if (gfd < 0) return -2;

    uint8_t pin_dir[8];
    uint8_t pin_val[8];
    uint16_t pwm_duty[4];
    for (int k = 0; k < 8; k++) {
        pin_dir[k] = (uint8_t)(k & 1);
        pin_val[k] = (uint8_t)(active_low ? 1 : 0);
    }
    for (int k = 0; k < 4; k++) pwm_duty[k] = (uint16_t)(250 * (k + 1));

    uint32_t io_sig = (uint32_t)(gfd ^ mode_flags ^ (pwm_hz << 4) ^ (adc_bits << 16));
    int edge_cnt = 0;
    int out_pos = 0;
    int pos = 0;
    int ops = 0;

    while (pos + 4 <= pkt_len && ops < 22) {
        uint8_t op = pkt[pos] & 0x0fU;
        uint8_t line = pkt[pos + 1] & 7U;
        uint8_t p1 = pkt[pos + 2];
        uint8_t p2 = pkt[pos + 3];
        switch (op) {
            case 0: /* SET_DIR */
                pin_dir[line] = p1 & 1U;
                io_sig ^= sub_0010c9d0(gfd, (int)line, (int)pin_dir[line], open_drain);
                break;
            case 1: /* WRITE_PIN */
                if (pin_dir[line] == 1U && ((safe_mask >> line) & 1)) {
                    uint8_t lv = (uint8_t)((p1 & 1U) ^ (uint8_t)active_low);
                    pin_val[line] = lv;
                    io_sig = (io_sig * 29U) ^ sub_0010c9d0(gfd, (int)line + 8, (int)lv, debounce_us);
                }
                break;
            case 2: /* READ_PIN */
                {
                    uint8_t rv = (uint8_t)(pin_val[line] ^ (uint8_t)active_low);
                    if (out_pos < resp_cap) resp_buf[out_pos++] = rv;
                    io_sig ^= ((uint32_t)rv << line) ^ (uint32_t)p2;
                }
                break;
            case 3: /* SET_PWM_DUTY */
                {
                    int ch = line & 3;
                    uint16_t d = (uint16_t)(((uint16_t)p1 << 2) | (p2 & 3U));
                    if (invert_pwm) d = (uint16_t)(1023U - (d & 1023U));
                    pwm_duty[ch] = d;
                    io_sig ^= sub_0010c9e0(gfd, ch, (int)d, pwm_hz);
                }
                break;
            case 4: /* SAMPLE_ADC */
                {
                    uint32_t raw = sub_0010c9e0(gfd, (int)(line & 3) + 4, adc_avg, adc_bits);
                    if (out_pos + 2 <= resp_cap) {
                        resp_buf[out_pos++] = (uint8_t)(raw & 0xffU);
                        resp_buf[out_pos++] = (uint8_t)((raw >> 8) & 0xffU);
                    }
                    io_sig ^= raw;
                }
                break;
            case 5: /* EDGE_EVENT */
                if ((p1 & (uint8_t)edge_mode) != 0) {
                    edge_cnt++;
                    pin_val[line] ^= 1U;
                    io_sig += (uint32_t)(edge_cnt * 17 + debounce_us);
                }
                break;
            case 6: /* BATCH_WRITE */
                if (batch_en || (p2 & 1U)) {
                    for (int k = 0; k < 8; k++) {
                        if (pin_dir[k]) pin_val[k] = (uint8_t)((p1 >> k) & 1U);
                    }
                    io_sig ^= ((uint32_t)p1 << 8) ^ (uint32_t)safe_mask;
                }
                break;
            case 7: /* SET_PULL */
                pull_mode = p1 & 3;
                io_sig = ((io_sig << 4) | (io_sig >> 28)) ^ (uint32_t)(pull_mode * 37 + line);
                break;
            case 8: /* WATCH_SNAP */
                if (out_pos + 2 <= resp_cap) {
                    resp_buf[out_pos++] = (uint8_t)(edge_cnt & 0xff);
                    resp_buf[out_pos++] = (uint8_t)(watch_ms & 0xff);
                }
                io_sig ^= (uint32_t)(diag_lvl * 19 + ops);
                break;
            default:
                io_sig = (io_sig * 131U) ^ ((uint32_t)op << 16) ^ ((uint32_t)p1 << 8) ^ p2;
                break;
        }
        pos += 4;
        ops++;
    }

    for (int k = 0; k < 8; k++) io_sig ^= ((uint32_t)pin_val[k] << k) ^ ((uint32_t)pin_dir[k] << (k + 8));
    for (int k = 0; k < 4; k++) io_sig ^= ((uint32_t)pwm_duty[k] << (k * 4));
    sub_0010c9f0(gfd, edge_cnt, io_sig);
    if (out_pos + 4 <= resp_cap) {
        resp_buf[out_pos++] = (uint8_t)(io_sig & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((io_sig >> 8) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((io_sig >> 16) & 0xffU);
        resp_buf[out_pos++] = (uint8_t)((io_sig >> 24) & 0xffU);
    }
    return (int)(io_sig & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010c9c0(int chip_id, int safe_mask, int pull_mode);
extern uint32_t sub_0010c9d0(int gfd, int line, int arg1, int arg2);
extern uint32_t sub_0010c9e0(int gfd, int chan, int arg1, int arg2);
extern void sub_0010c9f0(int gfd, int edges, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010c9c0(int chip_id, int safe_mask, int pull_mode) {
    int fd = ((chip_id * 23) ^ safe_mask ^ (pull_mode << 5)) & 0x1ff;
    __rosetta_trace_record(0xc9c0U, (uint64_t)(uint32_t)chip_id, (uint64_t)(uint32_t)safe_mask, (uint64_t)(uint32_t)(fd + 14));
    return fd + 14;
}
uint32_t sub_0010c9d0(int gfd, int line, int arg1, int arg2) {
    uint32_t r = ((uint32_t)line << 12) ^ (uint32_t)(arg1 * 37 + arg2 + gfd);
    __rosetta_trace_record(0xc9d0U, (uint64_t)(uint32_t)gfd, (uint64_t)(uint32_t)line, (uint64_t)r);
    return r;
}
uint32_t sub_0010c9e0(int gfd, int chan, int arg1, int arg2) {
    uint32_t r = ((uint32_t)chan << 16) ^ (uint32_t)(arg1 * 19 + arg2 * 3 + gfd);
    __rosetta_trace_record(0xc9e0U, (uint64_t)(uint32_t)gfd, (uint64_t)(uint32_t)chan, (uint64_t)r);
    return r;
}
void sub_0010c9f0(int gfd, int edges, uint32_t sig) {
    __rosetta_trace_record(0xc9f0U, (uint64_t)(uint32_t)gfd, (uint64_t)(uint32_t)edges, (uint64_t)sig);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "gpio", "pwm"],
    ))

    return items


def _daemon_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # DD1: Modbus RTU/TCP serial bridge daemon
    items.append(_make_v10_item(
        "v10_dm_dev_modbus_rtu",
        "v10_large_daemon_main",
        "modbus_rtu_bridge_service",
        """
int modbus_rtu_bridge_service(const char *cli_cfg, const uint8_t *frame, int frame_len, uint8_t *tx_buf, int tx_cap, int run_opts) {
    if (!cli_cfg || !frame || frame_len < 4 || !tx_buf || tx_cap < 8) return -1;
    int baud_div = 12;
    int unit_id = 1;
    int parity = 2; /* 0=N, 1=O, 2=E */
    int stop_bits = 1;
    int turn_us = 400;
    int max_regs = 32;
    int allow_wr = 1;
    int crc_strict = 1;
    int tcp_wrap = 0;
    int retry_n = 3;
    int diag_cnt = 0;
    int rs485_dir = 1;

    for (int k = 0; cli_cfg[k] != '\\0' && k < 140; k++) {
        if (cli_cfg[k] == '-' && cli_cfg[k + 1] != '\\0') {
            char key = cli_cfg[++k];
            int arg = (cli_cfg[k + 1] >= '0' && cli_cfg[k + 1] <= '9')
                          ? (int)strtol(cli_cfg + k + 1, NULL, 10)
                          : (k * 3 + 5);
            switch (key) {
                case 'B': baud_div = 1 + (arg & 63); break;
                case 'u': unit_id = 1 + (arg & 0x7f); break;
                case 'P': parity = arg & 3; break;
                case 'S': stop_bits = (arg & 1) + 1; break;
                case 't': turn_us = 100 + ((arg & 31) * 50); break;
                case 'm': max_regs = 8 + (arg & 31); break;
                case 'r': allow_wr = 0; break;
                case 'c': crc_strict = (arg & 1); break;
                case 'T': tcp_wrap = 1; break;
                case 'R': retry_n = 1 + (arg & 7); break;
                case 'd': diag_cnt++; break;
                case 'g': rs485_dir = (arg & 1); break;
                default: break;
            }
        }
    }

    int uart_fd = sub_0010ca00(baud_div, parity, stop_bits);
    if (uart_fd < 0) return -2;

    uint16_t hold_regs[16];
    uint8_t coils[8];
    for (int i = 0; i < 16; i++) hold_regs[i] = (uint16_t)(0x1000U + i * 19U);
    for (int i = 0; i < 8; i++) coils[i] = (uint8_t)(i & 1);

    uint32_t crc_acc = (uint32_t)(uart_fd ^ run_opts ^ (unit_id << 8) ^ turn_us);
    int tx_pos = 0;
    int off = 0;
    int pdus = 0;

    while (off + 4 <= frame_len && pdus < 20) {
        uint8_t fc = frame[off] & 0x0fU;
        uint8_t reg_idx = frame[off + 1] & 15U;
        uint8_t hi = frame[off + 2];
        uint8_t lo = frame[off + 3];
        uint16_t word = (uint16_t)(((uint16_t)hi << 8) | lo);
        switch (fc) {
            case 0: /* FC01 Read Coils */
                {
                    uint8_t bits = 0;
                    for (int j = 0; j < 8; j++) bits |= (uint8_t)((coils[j] & 1U) << j);
                    if (tx_pos + 2 <= tx_cap) {
                        tx_buf[tx_pos++] = 0x01U;
                        tx_buf[tx_pos++] = bits;
                    }
                    crc_acc ^= sub_0010ca10(uart_fd, unit_id, bits);
                }
                break;
            case 1: /* FC03 Read Holding Registers */
                {
                    int cnt = (lo & 3) + 1;
                    if (cnt > max_regs) cnt = max_regs;
                    uint32_t sum = 0;
                    for (int j = 0; j < cnt; j++) sum += hold_regs[(reg_idx + j) & 15U];
                    if (tx_pos + 2 <= tx_cap) {
                        tx_buf[tx_pos++] = (uint8_t)(sum & 0xffU);
                        tx_buf[tx_pos++] = (uint8_t)((sum >> 8) & 0xffU);
                    }
                    crc_acc = (crc_acc * 31U) ^ sum;
                }
                break;
            case 2: /* FC05 Write Single Coil */
                if (allow_wr) {
                    coils[reg_idx & 7U] = (hi != 0) ? 1U : 0U;
                    crc_acc ^= sub_0010ca10(uart_fd, reg_idx & 7, coils[reg_idx & 7U]);
                } else {
                    crc_acc ^= 0x8501U;
                }
                break;
            case 3: /* FC06 Write Single Register */
                if (allow_wr) {
                    hold_regs[reg_idx] = word;
                    crc_acc ^= sub_0010ca20(uart_fd, frame + off, 4, rs485_dir);
                } else {
                    crc_acc ^= 0x8601U;
                }
                break;
            case 4: /* FC08 Diagnostics */
                crc_acc ^= (uint32_t)(diag_cnt * 29 + retry_n * 7 + word);
                break;
            case 5: /* FC15 Write Multiple Coils */
                if (allow_wr) {
                    for (int j = 0; j < 8; j++) coils[j] = (uint8_t)((lo >> j) & 1U);
                    crc_acc ^= ((uint32_t)lo << 12) ^ (uint32_t)unit_id;
                }
                break;
            case 6: /* FC16 Write Multiple Registers */
                if (allow_wr) {
                    hold_regs[reg_idx] = word;
                    hold_regs[(reg_idx + 1) & 15U] = (uint16_t)(word ^ 0x0f0fU);
                    crc_acc ^= sub_0010ca20(uart_fd, frame + off, 4, crc_strict);
                }
                break;
            case 7: /* FC22 Mask Write Register */
                if (allow_wr) {
                    hold_regs[reg_idx] = (uint16_t)((hold_regs[reg_idx] & hi) | (lo & ~hi));
                }
                crc_acc += hold_regs[reg_idx];
                break;
            case 8: /* MBAP Wrap Toggle */
                tcp_wrap ^= 1;
                if (tcp_wrap && tx_pos + 2 <= tx_cap) {
                    tx_buf[tx_pos++] = (uint8_t)unit_id;
                    tx_buf[tx_pos++] = hi;
                }
                crc_acc = ((crc_acc << 5) | (crc_acc >> 27)) ^ (uint32_t)(tcp_wrap * 0x555U);
                break;
            default:
                crc_acc = (crc_acc * 131U) ^ ((uint32_t)fc << 16) ^ word;
                break;
        }
        off += 4;
        pdus++;
    }

    for (int i = 0; i < 16; i++) crc_acc ^= ((uint32_t)hold_regs[i] << (i & 7));
    sub_0010ca30(uart_fd, pdus, crc_acc);
    if (tx_pos + 4 <= tx_cap) {
        tx_buf[tx_pos++] = (uint8_t)(crc_acc & 0xffU);
        tx_buf[tx_pos++] = (uint8_t)((crc_acc >> 8) & 0xffU);
        tx_buf[tx_pos++] = (uint8_t)((crc_acc >> 16) & 0xffU);
        tx_buf[tx_pos++] = (uint8_t)((crc_acc >> 24) & 0xffU);
    }
    return (int)(crc_acc & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010ca00(int baud_div, int parity, int stop_bits);
extern uint32_t sub_0010ca10(int uart_fd, int unit_id, int value);
extern uint32_t sub_0010ca20(int uart_fd, const uint8_t *pdu, int len, int flags);
extern void sub_0010ca30(int uart_fd, int pdus, uint32_t crc);
""",
        mock_impl_c="""
int sub_0010ca00(int baud_div, int parity, int stop_bits) {
    int fd = ((baud_div * 13) ^ (parity << 4) ^ stop_bits) & 0x1ff;
    __rosetta_trace_record(0xca00U, (uint64_t)(uint32_t)baud_div, (uint64_t)(uint32_t)parity, (uint64_t)(uint32_t)(fd + 15));
    return fd + 15;
}
uint32_t sub_0010ca10(int uart_fd, int unit_id, int value) {
    uint32_t h = ((uint32_t)unit_id << 8) ^ (uint32_t)(value * 29 + uart_fd);
    __rosetta_trace_record(0xca10U, (uint64_t)(uint32_t)uart_fd, (uint64_t)(uint32_t)unit_id, (uint64_t)h);
    return h;
}
uint32_t sub_0010ca20(int uart_fd, const uint8_t *pdu, int len, int flags) {
    uint32_t h = 0xa001U ^ ((uint32_t)uart_fd << 5) ^ ((uint32_t)flags << 12);
    if (pdu && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 33U) ^ pdu[i];
    }
    __rosetta_trace_record(0xca20U, (uint64_t)(uint32_t)uart_fd, (uint64_t)(uint32_t)flags, (uint64_t)h);
    return h;
}
void sub_0010ca30(int uart_fd, int pdus, uint32_t crc) {
    __rosetta_trace_record(0xca30U, (uint64_t)(uint32_t)uart_fd, (uint64_t)(uint32_t)pdus, (uint64_t)crc);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010ca00": "Open RS-485 UART port with Modbus framing parameters",
            "sub_0010ca10": "Commit Modbus single coil or unit event over UART",
            "sub_0010ca20": "Transmit Modbus RTU PDU with CRC16 and DE pin control",
            "sub_0010ca30": "Close Modbus serial bridge and log final CRC",
        },
        tags=["v10_large_daemon_main", "daemon", "modbus", "dev"],
    ))

    # DD2: BMC IPMI sensor/FRU daemon
    items.append(_make_v10_item(
        "v10_dm_dev_ipmi_bmc",
        "v10_large_daemon_main",
        "ipmi_bmc_responder_loop",
        """
int ipmi_bmc_responder_loop(const char *cli_cfg, const uint8_t *req, int req_len, uint8_t *rsp, int rsp_cap, int run_opts) {
    if (!cli_cfg || !req || req_len < 4 || !rsp || rsp_cap < 8) return -1;
    int bmc_addr = 0x20;
    int chan_id = 1;
    int priv_max = 4;
    int sdr_cap = 16;
    int sel_max = 64;
    int sol_baud = 115;
    int fru_lock = 1;
    int pef_en = 1;
    int wdt_pre = 10;
    int kcs_mode = 1;
    int cipher_min = 3;
    int trace_sel = 0;

    for (int k = 0; cli_cfg[k] != '\\0' && k < 140; k++) {
        if (cli_cfg[k] == '-' && cli_cfg[k + 1] != '\\0') {
            char opt = cli_cfg[++k];
            int v = (cli_cfg[k + 1] >= '0' && cli_cfg[k + 1] <= '9')
                        ? (int)strtol(cli_cfg + k + 1, NULL, 10)
                        : (k * 7 + 3);
            switch (opt) {
                case 'a': bmc_addr = (v & 0xfe) | 0x20; break;
                case 'c': chan_id = v & 15; break;
                case 'L': priv_max = 1 + (v & 3); break;
                case 's': sdr_cap = 4 + (v & 31); break;
                case 'e': sel_max = 16 + (v & 0x7f); break;
                case 'b': sol_baud = (v & 1) ? 115 : 57; break;
                case 'f': fru_lock = 0; break;
                case 'p': pef_en = (v & 1); break;
                case 'w': wdt_pre = 5 + (v & 31); break;
                case 'k': kcs_mode = (v & 1); break;
                case 'C': cipher_min = 1 + (v & 15); break;
                case 'v': trace_sel++; break;
                default: break;
            }
        }
    }

    int bmc_fd = sub_0010ca40(bmc_addr, chan_id, kcs_mode);
    if (bmc_fd < 0) return -2;

    uint8_t sdr_vals[16];
    for (int i = 0; i < 16; i++) sdr_vals[i] = (uint8_t)(40 + i * 3);

    int power_state = 1;
    int sel_count = 0;
    int cur_priv = 2;
    int rpos = 0;
    uint32_t bmc_sig = (uint32_t)(bmc_fd ^ run_opts ^ (cipher_min << 12) ^ sol_baud);

    int off = 0;
    int cmds = 0;
    while (off + 4 <= req_len && cmds < 20) {
        uint8_t netfn_cmd = req[off] & 0x0fU;
        uint8_t snum = req[off + 1] & 15U;
        uint8_t p0 = req[off + 2];
        uint8_t p1 = req[off + 3];
        switch (netfn_cmd) {
            case 0: /* GET_DEVICE_ID */
                if (rpos + 3 <= rsp_cap) {
                    rsp[rpos++] = 0x00U;
                    rsp[rpos++] = (uint8_t)bmc_addr;
                    rsp[rpos++] = (uint8_t)power_state;
                }
                bmc_sig ^= sub_0010ca50(bmc_fd, 0x01, sdr_cap);
                break;
            case 1: /* CHASSIS_CONTROL */
                if (cur_priv >= 3) {
                    power_state = p0 & 3;
                    bmc_sig ^= sub_0010ca50(bmc_fd, 0x02, power_state);
                } else {
                    bmc_sig ^= 0xd400U;
                }
                break;
            case 2: /* GET_SENSOR_READING */
                {
                    uint8_t rv = sdr_vals[snum];
                    if (rpos + 2 <= rsp_cap) {
                        rsp[rpos++] = 0x00U;
                        rsp[rpos++] = rv;
                    }
                    bmc_sig = (bmc_sig * 29U) ^ ((uint32_t)rv << 8) ^ snum;
                }
                break;
            case 3: /* SET_SENSOR_THRESH */
                sdr_vals[snum] = p0;
                bmc_sig ^= sub_0010ca60(bmc_fd, (int)snum, req + off + 2, 2);
                break;
            case 4: /* ADD_SEL_ENTRY */
                if (sel_count < sel_max) {
                    sel_count++;
                    bmc_sig ^= sub_0010ca60(bmc_fd, sel_count, req + off, 4);
                }
                break;
            case 5: /* CLEAR_SEL */
                if (cur_priv >= 3 || p0 == 0xaaU) sel_count = 0;
                bmc_sig ^= (uint32_t)(sel_count * 17 + trace_sel);
                break;
            case 6: /* FRU_WRITE */
                if (!fru_lock && cur_priv >= 3) {
                    bmc_sig ^= sub_0010ca60(bmc_fd, 0xf0 | (snum & 7), req + off, 4);
                } else {
                    bmc_sig ^= 0x8001U;
                }
                break;
            case 7: /* SET_SESSION_PRIV */
                {
                    int want = (p0 & 3) + 1;
                    cur_priv = (want <= priv_max) ? want : priv_max;
                    bmc_sig += (uint32_t)(cur_priv * 53 + p1);
                }
                break;
            case 8: /* PEF_ALERT */
                if (pef_en) {
                    bmc_sig = ((bmc_sig << 6) | (bmc_sig >> 26)) ^ (uint32_t)(p0 * 19 + wdt_pre);
                }
                break;
            default:
                bmc_sig = (bmc_sig * 131U) ^ ((uint32_t)netfn_cmd << 16) ^ ((uint32_t)p0 << 8) ^ p1;
                break;
        }
        off += 4;
        cmds++;
    }

    for (int i = 0; i < 16; i++) bmc_sig ^= ((uint32_t)sdr_vals[i] << ((i & 3) * 8));
    sub_0010ca70(bmc_fd, sel_count, power_state, bmc_sig);
    if (rpos + 4 <= rsp_cap) {
        rsp[rpos++] = (uint8_t)(bmc_sig & 0xffU);
        rsp[rpos++] = (uint8_t)((bmc_sig >> 8) & 0xffU);
        rsp[rpos++] = (uint8_t)((bmc_sig >> 16) & 0xffU);
        rsp[rpos++] = (uint8_t)((bmc_sig >> 24) & 0xffU);
    }
    return (int)(bmc_sig & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010ca40(int bmc_addr, int chan_id, int kcs_mode);
extern uint32_t sub_0010ca50(int bmc_fd, int cmd, int arg);
extern uint32_t sub_0010ca60(int bmc_fd, int rec_id, const uint8_t *data, int len);
extern void sub_0010ca70(int bmc_fd, int sel_cnt, int pwr, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010ca40(int bmc_addr, int chan_id, int kcs_mode) {
    int fd = ((bmc_addr ^ (chan_id * 17) ^ (kcs_mode << 3)) & 0x1ff) + 16;
    __rosetta_trace_record(0xca40U, (uint64_t)(uint32_t)bmc_addr, (uint64_t)(uint32_t)chan_id, (uint64_t)(uint32_t)fd);
    return fd;
}
uint32_t sub_0010ca50(int bmc_fd, int cmd, int arg) {
    uint32_t r = ((uint32_t)cmd << 16) ^ (uint32_t)(arg * 37 + bmc_fd);
    __rosetta_trace_record(0xca50U, (uint64_t)(uint32_t)bmc_fd, (uint64_t)(uint32_t)cmd, (uint64_t)r);
    return r;
}
uint32_t sub_0010ca60(int bmc_fd, int rec_id, const uint8_t *data, int len) {
    uint32_t h = ((uint32_t)rec_id << 8) ^ (uint32_t)bmc_fd;
    if (data && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 41U) ^ data[i];
    }
    __rosetta_trace_record(0xca60U, (uint64_t)(uint32_t)bmc_fd, (uint64_t)(uint32_t)rec_id, (uint64_t)h);
    return h;
}
void sub_0010ca70(int bmc_fd, int sel_cnt, int pwr, uint32_t sig) {
    __rosetta_trace_record(0xca70U, (uint64_t)(uint32_t)bmc_fd, (uint64_t)(uint32_t)((sel_cnt << 4) | (pwr & 0xf)), (uint64_t)sig);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "ipmi", "dev"],
    ))

    # DD3: USB-HID input report mapper daemon
    items.append(_make_v10_item(
        "v10_dm_dev_usbhid_map",
        "v10_large_daemon_main",
        "usbhid_report_mapper_daemon",
        """
int usbhid_report_mapper_daemon(const char *cli_cfg, const uint8_t *rpt, int rpt_len, uint8_t *out_ev, int out_cap, int run_opts) {
    if (!cli_cfg || !rpt || rpt_len < 4 || !out_ev || out_cap < 8) return -1;
    int vid = 0x046d;
    int pid = 0xc52b;
    int poll_ms = 8;
    int deadzone = 12;
    int invert_y = 0;
    int swap_xy = 0;
    int rumble_cap = 200;
    int led_mask = 1;
    int boot_proto = 0;
    int grab_excl = 1;
    int repeat_ms = 40;
    int log_raw = 0;

    for (int k = 0; cli_cfg[k] != '\\0' && k < 140; k++) {
        if (cli_cfg[k] == '-' && cli_cfg[k + 1] != '\\0') {
            char c = cli_cfg[++k];
            int n = (cli_cfg[k + 1] >= '0' && cli_cfg[k + 1] <= '9')
                        ? (int)strtol(cli_cfg + k + 1, NULL, 10)
                        : (k * 11 + 2);
            switch (c) {
                case 'V': vid = 0x0400 | (n & 0x3ff); break;
                case 'P': pid = 0xc000 | (n & 0xfff); break;
                case 'i': poll_ms = 1 + (n & 31); break;
                case 'z': deadzone = n & 63; break;
                case 'y': invert_y = 1; break;
                case 's': swap_xy = 1; break;
                case 'r': rumble_cap = 20 + (n & 0xff); break;
                case 'l': led_mask = n & 15; break;
                case 'b': boot_proto = 1; break;
                case 'g': grab_excl = (n & 1); break;
                case 'R': repeat_ms = 10 + (n & 0x7f); break;
                case 'v': log_raw++; break;
                default: break;
            }
        }
    }

    int hfd = sub_0010ca80(vid, pid, boot_proto, grab_excl);
    if (hfd < 0) return -2;

    int axes[4] = {0, 0, 0, 0};
    uint32_t btn_bits = 0;
    int ev_pos = 0;
    uint32_t hid_sig = (uint32_t)(hfd ^ run_opts ^ (poll_ms << 8) ^ led_mask);

    int off = 0;
    int pkts = 0;
    while (off + 4 <= rpt_len && pkts < 20) {
        uint8_t rid = rpt[off] & 0x0fU;
        int dx = (int)(int8_t)rpt[off + 1];
        int dy = (int)(int8_t)rpt[off + 2];
        uint8_t b = rpt[off + 3];
        switch (rid) {
            case 0: /* KEY_REPORT */
                btn_bits ^= ((uint32_t)b << (pkts & 15));
                hid_sig ^= sub_0010ca90(hfd, 1, (int)b, repeat_ms);
                break;
            case 1: /* REL_XY */
                if (dx > -deadzone && dx < deadzone) dx = 0;
                if (dy > -deadzone && dy < deadzone) dy = 0;
                if (invert_y) dy = -dy;
                if (swap_xy) { int t = dx; dx = dy; dy = t; }
                axes[0] += dx;
                axes[1] += dy;
                if (ev_pos + 2 <= out_cap) {
                    out_ev[ev_pos++] = (uint8_t)(dx & 0xff);
                    out_ev[ev_pos++] = (uint8_t)(dy & 0xff);
                }
                hid_sig = (hid_sig * 31U) ^ (uint32_t)((axes[0] & 0xffff) ^ (axes[1] << 8));
                break;
            case 2: /* ABS_TRIGGER */
                axes[2] = (int)(uint8_t)rpt[off + 1];
                axes[3] = (int)(uint8_t)rpt[off + 2];
                hid_sig ^= sub_0010ca90(hfd, 2, axes[2], axes[3]);
                break;
            case 3: /* LED_SET */
                led_mask = b & 15;
                hid_sig ^= sub_0010ca90(hfd, 3, led_mask, 0);
                break;
            case 4: /* FF_RUMBLE */
                {
                    int mag = (int)b;
                    if (mag > rumble_cap) mag = rumble_cap;
                    hid_sig ^= sub_0010ca90(hfd, 4, mag, poll_ms);
                }
                break;
            case 5: /* WHEEL_SCROLL */
                axes[3] += dx;
                hid_sig += (uint32_t)(dx * 17 + dy * 5);
                break;
            case 6: /* FEATURE_GET */
                if (ev_pos + 2 <= out_cap) {
                    out_ev[ev_pos++] = (uint8_t)led_mask;
                    out_ev[ev_pos++] = (uint8_t)(btn_bits & 0xffU);
                }
                hid_sig ^= btn_bits;
                break;
            case 7: /* CALIBRATE_ZERO */
                axes[0] = 0; axes[1] = 0; axes[2] = 0; axes[3] = 0;
                hid_sig ^= 0x11223344U ^ (uint32_t)log_raw;
                break;
            default:
                hid_sig = (hid_sig * 131U) ^ ((uint32_t)rid << 16) ^ ((uint32_t)(uint8_t)dx << 8) ^ b;
                break;
        }
        off += 4;
        pkts++;
    }

    for (int i = 0; i < 4; i++) hid_sig ^= (uint32_t)axes[i] * (uint32_t)(i + 7);
    hid_sig ^= btn_bits;
    sub_0010caa0(hfd, pkts, hid_sig);
    if (ev_pos + 4 <= out_cap) {
        out_ev[ev_pos++] = (uint8_t)(hid_sig & 0xffU);
        out_ev[ev_pos++] = (uint8_t)((hid_sig >> 8) & 0xffU);
        out_ev[ev_pos++] = (uint8_t)((hid_sig >> 16) & 0xffU);
        out_ev[ev_pos++] = (uint8_t)((hid_sig >> 24) & 0xffU);
    }
    return (int)(hid_sig & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010ca80(int vid, int pid, int boot_proto, int grab_excl);
extern uint32_t sub_0010ca90(int hfd, int ev_type, int a, int b);
extern void sub_0010caa0(int hfd, int pkts, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010ca80(int vid, int pid, int boot_proto, int grab_excl) {
    int fd = ((vid ^ pid ^ (boot_proto << 5) ^ grab_excl) & 0x1ff) + 17;
    __rosetta_trace_record(0xca80U, (uint64_t)(uint32_t)vid, (uint64_t)(uint32_t)pid, (uint64_t)(uint32_t)fd);
    return fd;
}
uint32_t sub_0010ca90(int hfd, int ev_type, int a, int b) {
    uint32_t r = ((uint32_t)ev_type << 16) ^ (uint32_t)(a * 23 + b * 7 + hfd);
    __rosetta_trace_record(0xca90U, (uint64_t)(uint32_t)hfd, (uint64_t)(uint32_t)ev_type, (uint64_t)r);
    return r;
}
void sub_0010caa0(int hfd, int pkts, uint32_t sig) {
    __rosetta_trace_record(0xcaa0U, (uint64_t)(uint32_t)hfd, (uint64_t)(uint32_t)pkts, (uint64_t)sig);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010ca80": "Open hidraw device by USB VID/PID and grab input handle",
            "sub_0010ca90": "Emit translated uinput event or HID feature/rumble command",
            "sub_0010caa0": "Release HID device and close mapper session",
        },
        tags=["v10_large_daemon_main", "daemon", "usbhid", "dev"],
    ))

    return items


def _daemon_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # DE1: LoRaWAN SX1302 packet forwarder gateway daemon
    items.append(_make_v10_item(
        "v10_dm_ev_lorawan_gw",
        "v10_large_daemon_main",
        "lorawan_pkt_forwarder_main",
        """
int lorawan_pkt_forwarder_main(const char *cfg_args, const uint8_t *radio_pkt, int radio_len, uint8_t *udp_out, int udp_cap, int gw_flags) {
    if (!cfg_args || !radio_pkt || radio_len < 4 || !udp_out || udp_cap < 8) return -1;
    int region = 1; /* 1=EU868, 2=US915 */
    int sf_min = 7;
    int sf_max = 12;
    int tx_dbm = 14;
    int bw_khz = 125;
    int cr_den = 5;
    int lbt_en = 0;
    int keepalive_s = 10;
    int stat_s = 30;
    int crc_fwd_bad = 0;
    int beacon_en = 0;
    int ant_gain = 2;
    int spi_dev = 0;
    int debug_lvl = 0;

    for (int i = 0; cfg_args[i] != '\\0' && i < 150; i++) {
        if (cfg_args[i] == '-' && cfg_args[i + 1] != '\\0') {
            char fl = cfg_args[++i];
            int v = (cfg_args[i + 1] >= '0' && cfg_args[i + 1] <= '9')
                        ? (int)strtol(cfg_args + i + 1, NULL, 10)
                        : (i * 5 + 6);
            switch (fl) {
                case 'r': region = (v & 3) + 1; break;
                case 's': sf_min = 7 + (v & 3); break;
                case 'S': sf_max = 9 + (v & 3); break;
                case 'p': tx_dbm = 2 + (v & 15); break;
                case 'w': bw_khz = (v & 1) ? 250 : 125; break;
                case 'c': cr_den = 5 + (v & 3); break;
                case 'l': lbt_en = 1; break;
                case 'k': keepalive_s = 5 + (v & 31); break;
                case 't': stat_s = 10 + (v & 63); break;
                case 'B': crc_fwd_bad = 1; break;
                case 'b': beacon_en = 1; break;
                case 'g': ant_gain = v & 7; break;
                case 'd': spi_dev = v & 3; break;
                case 'v': debug_lvl++; break;
                default: break;
            }
        }
    }
    if (sf_min > sf_max) sf_max = sf_min;

    int conc_fd = sub_0010cb00(spi_dev, region, bw_khz);
    if (conc_fd < 0) return -2;

    uint32_t chan_rx[8];
    uint32_t chan_tx[8];
    for (int k = 0; k < 8; k++) {
        chan_rx[k] = (uint32_t)(8681 + k * 2);
        chan_tx[k] = 0;
    }

    int air_ms = 0;
    int udp_pos = 0;
    uint32_t gw_hash = (uint32_t)(conc_fd ^ gw_flags ^ (tx_dbm << 8) ^ (cr_den << 16));
    int off = 0;
    int frames = 0;

    while (off + 4 <= radio_len && frames < 22) {
        uint8_t ev = radio_pkt[off] & 0x0fU;
        uint8_t ch = radio_pkt[off + 1] & 7U;
        uint8_t rssi = radio_pkt[off + 2];
        uint8_t pay = radio_pkt[off + 3];
        switch (ev) {
            case 0: /* RX_UP_OK */
                chan_rx[ch]++;
                gw_hash ^= sub_0010cb10(conc_fd, (int)ch, radio_pkt + off, 4);
                if (udp_pos + 2 <= udp_cap) {
                    udp_out[udp_pos++] = ch;
                    udp_out[udp_pos++] = pay;
                }
                break;
            case 1: /* RX_UP_BADCRC */
                if (crc_fwd_bad) {
                    gw_hash ^= sub_0010cb10(conc_fd, (int)ch + 16, radio_pkt + off, 4);
                } else {
                    gw_hash += (uint32_t)(rssi * 3 + 1);
                }
                break;
            case 2: /* TX_PULL_RESP */
                {
                    int eff_pwr = tx_dbm - ant_gain;
                    if (eff_pwr < 2) eff_pwr = 2;
                    if (!(lbt_en && rssi > 180U)) {
                        chan_tx[ch]++;
                        air_ms += (1 << (sf_min & 3)) * 8;
                        gw_hash ^= sub_0010cb20(conc_fd, (int)ch, eff_pwr, (int)pay);
                    } else {
                        gw_hash ^= 0x1b700U;
                    }
                }
                break;
            case 3: /* PULL_DATA_KA */
                if (udp_pos + 2 <= udp_cap) {
                    udp_out[udp_pos++] = 0x02U;
                    udp_out[udp_pos++] = (uint8_t)(keepalive_s & 0xff);
                }
                gw_hash = (gw_hash * 31U) ^ (uint32_t)(keepalive_s * 17 + pay);
                break;
            case 4: /* BEACON_SLOT */
                if (beacon_en) {
                    chan_tx[0]++;
                    gw_hash ^= sub_0010cb20(conc_fd, 0, tx_dbm, sf_max);
                }
                break;
            case 5: /* ADR_SF_HINT */
                sf_min = 7 + (pay & 3);
                if (sf_min > sf_max) sf_max = sf_min;
                gw_hash ^= (uint32_t)(sf_min * 29 + sf_max * 13);
                break;
            case 6: /* STAT_REPORT */
                if (udp_pos + 2 <= udp_cap) {
                    udp_out[udp_pos++] = (uint8_t)(stat_s & 0xff);
                    udp_out[udp_pos++] = (uint8_t)(air_ms & 0xff);
                }
                gw_hash ^= (uint32_t)(air_ms + debug_lvl * 11);
                break;
            case 7: /* DUTY_RESET */
                air_ms = 0;
                gw_hash = ((gw_hash << 5) | (gw_hash >> 27)) ^ (uint32_t)region;
                break;
            case 8: /* RSSI_CALIB */
                ant_gain = (rssi & 7);
                gw_hash += (uint32_t)(ant_gain * 41 + pay);
                break;
            default:
                gw_hash = (gw_hash * 131U) ^ ((uint32_t)ev << 16) ^ ((uint32_t)rssi << 8) ^ pay;
                break;
        }
        off += 4;
        frames++;
    }

    for (int k = 0; k < 8; k++) gw_hash ^= (chan_rx[k] * 7U) ^ (chan_tx[k] << 9);
    sub_0010cb30(conc_fd, frames, air_ms, gw_hash);
    if (udp_pos + 4 <= udp_cap) {
        udp_out[udp_pos++] = (uint8_t)(gw_hash & 0xffU);
        udp_out[udp_pos++] = (uint8_t)((gw_hash >> 8) & 0xffU);
        udp_out[udp_pos++] = (uint8_t)((gw_hash >> 16) & 0xffU);
        udp_out[udp_pos++] = (uint8_t)((gw_hash >> 24) & 0xffU);
    }
    return (int)(gw_hash & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010cb00(int spi_dev, int region, int bw_khz);
extern uint32_t sub_0010cb10(int conc_fd, int chan, const uint8_t *pkt, int len);
extern uint32_t sub_0010cb20(int conc_fd, int chan, int tx_dbm, int payload);
extern void sub_0010cb30(int conc_fd, int frames, int air_ms, uint32_t hash);
""",
        mock_impl_c="""
int sub_0010cb00(int spi_dev, int region, int bw_khz) {
    int fd = ((spi_dev * 19) ^ (region << 4) ^ bw_khz) & 0x1ff;
    __rosetta_trace_record(0xcb00U, (uint64_t)(uint32_t)spi_dev, (uint64_t)(uint32_t)region, (uint64_t)(uint32_t)(fd + 20));
    return fd + 20;
}
uint32_t sub_0010cb10(int conc_fd, int chan, const uint8_t *pkt, int len) {
    uint32_t h = ((uint32_t)chan << 12) ^ (uint32_t)conc_fd;
    if (pkt && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 37U) ^ pkt[i];
    }
    __rosetta_trace_record(0xcb10U, (uint64_t)(uint32_t)conc_fd, (uint64_t)(uint32_t)chan, (uint64_t)h);
    return h;
}
uint32_t sub_0010cb20(int conc_fd, int chan, int tx_dbm, int payload) {
    uint32_t r = ((uint32_t)chan << 16) ^ ((uint32_t)tx_dbm << 8) ^ (uint32_t)(payload * 13 + conc_fd);
    __rosetta_trace_record(0xcb20U, (uint64_t)(uint32_t)conc_fd, (uint64_t)(uint32_t)tx_dbm, (uint64_t)r);
    return r;
}
void sub_0010cb30(int conc_fd, int frames, int air_ms, uint32_t hash) {
    __rosetta_trace_record(0xcb30U, (uint64_t)(uint32_t)conc_fd, (uint64_t)(uint32_t)((frames << 12) ^ air_ms), (uint64_t)hash);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010cb00": "Initialize SX1302 LoRaWAN concentrator SPI handle",
            "sub_0010cb10": "Forward uplink LoRa radio frame to network server",
            "sub_0010cb20": "Schedule downlink LoRa transmission on channel",
            "sub_0010cb30": "Stop LoRaWAN concentrator and emit airtime statistics",
        },
        tags=["v10_large_daemon_main", "daemon", "lorawan", "eval"],
    ))

    # DE2: ALSA embedded PCM audio mixer daemon
    items.append(_make_v10_item(
        "v10_dm_ev_alsa_mixer",
        "v10_large_daemon_main",
        "alsa_pcm_mixer_daemon",
        """
int alsa_pcm_mixer_daemon(const char *cfg_args, const uint8_t *cmd_buf, int cmd_len, uint8_t *stat_out, int stat_cap, int gw_flags) {
    if (!cfg_args || !cmd_buf || cmd_len < 4 || !stat_out || stat_cap < 8) return -1;
    int card_id = 0;
    int rate_khz = 48;
    int channels = 2;
    int period_fr = 256;
    int n_periods = 4;
    int fmt_bits = 16;
    int softvol = 1;
    int master_vol = 80;
    int drc_en = 0;
    int mute_all = 0;
    int xrun_rec = 1;
    int eq_preset = 0;
    int low_lat = 0;
    int trace_dsp = 0;

    for (int i = 0; cfg_args[i] != '\\0' && i < 150; i++) {
        if (cfg_args[i] == '-' && cfg_args[i + 1] != '\\0') {
            char c = cfg_args[++i];
            int v = (cfg_args[i + 1] >= '0' && cfg_args[i + 1] <= '9')
                        ? (int)strtol(cfg_args + i + 1, NULL, 10)
                        : (i * 7 + 4);
            switch (c) {
                case 'D': card_id = v & 7; break;
                case 'r': rate_khz = (v & 1) ? 48 : 44; break;
                case 'c': channels = 1 + (v & 7); break;
                case 'p': period_fr = 64 + ((v & 7) * 64); break;
                case 'n': n_periods = 2 + (v & 7); break;
                case 'f': fmt_bits = (v & 1) ? 24 : 16; break;
                case 's': softvol = (v & 1); break;
                case 'V': master_vol = v & 127; if (master_vol > 100) master_vol = 100; break;
                case 'd': drc_en = 1; break;
                case 'm': mute_all = 1; break;
                case 'x': xrun_rec = (v & 1); break;
                case 'e': eq_preset = v & 7; break;
                case 'l': low_lat = 1; break;
                case 'v': trace_dsp++; break;
                default: break;
            }
        }
    }

    int pcm_fd = sub_0010cb40(card_id, rate_khz, channels, fmt_bits);
    if (pcm_fd < 0) return -2;

    int ch_gain[8];
    int ch_mute[8];
    for (int k = 0; k < 8; k++) {
        ch_gain[k] = master_vol;
        ch_mute[k] = mute_all;
    }

    int xruns = 0;
    int spos = 0;
    uint32_t dsp_sig = (uint32_t)(pcm_fd ^ gw_flags ^ (period_fr << 4) ^ (eq_preset << 16));
    int off = 0;
    int ticks = 0;

    while (off + 4 <= cmd_len && ticks < 22) {
        uint8_t op = cmd_buf[off] & 0x0fU;
        uint8_t ch = cmd_buf[off + 1] & 7U;
        uint8_t a = cmd_buf[off + 2];
        uint8_t b = cmd_buf[off + 3];
        switch (op) {
            case 0: /* SET_GAIN */
                ch_gain[ch] = (a > 100) ? 100 : (int)a;
                dsp_sig ^= sub_0010cb50(pcm_fd, (int)ch, ch_gain[ch]);
                break;
            case 1: /* SET_MUTE */
                ch_mute[ch] = a & 1;
                dsp_sig ^= (uint32_t)((ch << 8) ^ (ch_mute[ch] * 0x55));
                break;
            case 2: /* MIX_FRAME */
                {
                    int eff = (mute_all || ch_mute[ch]) ? 0 : ((int)a * ch_gain[ch]) / 100;
                    if (drc_en && eff > 90) eff = 90 + ((eff - 90) >> 1);
                    if (softvol) eff = (eff * master_vol) / 100;
                    dsp_sig = (dsp_sig * 31U) ^ (uint32_t)(eff * 17 + b);
                    if (spos < stat_cap) stat_out[spos++] = (uint8_t)(eff & 0xff);
                }
                break;
            case 3: /* XRUN_EVENT */
                xruns++;
                if (xrun_rec) {
                    dsp_sig ^= sub_0010cb60(pcm_fd, period_fr, n_periods);
                }
                break;
            case 4: /* EQ_BAND */
                eq_preset = a & 7;
                dsp_sig ^= (uint32_t)(eq_preset * 43 + b);
                break;
            case 5: /* MASTER_VOL */
                master_vol = (a > 100) ? 100 : (int)a;
                dsp_sig ^= sub_0010cb50(pcm_fd, 0xff, master_vol);
                break;
            case 6: /* ROUTE_SWAP */
                {
                    int dst = b & 7;
                    int tmp = ch_gain[ch];
                    ch_gain[ch] = ch_gain[dst];
                    ch_gain[dst] = tmp;
                    dsp_sig ^= (uint32_t)(ch_gain[ch] ^ ch_gain[dst]);
                }
                break;
            case 7: /* LATENCY_TUNE */
                if (low_lat && period_fr > 64) period_fr >>= 1;
                dsp_sig = ((dsp_sig << 4) | (dsp_sig >> 28)) ^ (uint32_t)period_fr;
                break;
            case 8: /* METER_READ */
                if (spos + 2 <= stat_cap) {
                    stat_out[spos++] = (uint8_t)(ch_gain[ch] & 0xff);
                    stat_out[spos++] = (uint8_t)(xruns & 0xff);
                }
                dsp_sig += (uint32_t)(trace_dsp * 19 + ticks);
                break;
            default:
                dsp_sig = (dsp_sig * 131U) ^ ((uint32_t)op << 16) ^ ((uint32_t)a << 8) ^ b;
                break;
        }
        off += 4;
        ticks++;
    }

    for (int k = 0; k < 8; k++) dsp_sig ^= (uint32_t)(ch_gain[k] * (ch_mute[k] + 3));
    sub_0010cb70(pcm_fd, xruns, dsp_sig);
    if (spos + 4 <= stat_cap) {
        stat_out[spos++] = (uint8_t)(dsp_sig & 0xffU);
        stat_out[spos++] = (uint8_t)((dsp_sig >> 8) & 0xffU);
        stat_out[spos++] = (uint8_t)((dsp_sig >> 16) & 0xffU);
        stat_out[spos++] = (uint8_t)((dsp_sig >> 24) & 0xffU);
    }
    return (int)(dsp_sig & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010cb40(int card_id, int rate_khz, int channels, int fmt_bits);
extern uint32_t sub_0010cb50(int pcm_fd, int chan, int gain_pct);
extern uint32_t sub_0010cb60(int pcm_fd, int period_fr, int n_periods);
extern void sub_0010cb70(int pcm_fd, int xruns, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010cb40(int card_id, int rate_khz, int channels, int fmt_bits) {
    int fd = ((card_id * 11) ^ rate_khz ^ (channels << 4) ^ fmt_bits) & 0x1ff;
    __rosetta_trace_record(0xcb40U, (uint64_t)(uint32_t)card_id, (uint64_t)(uint32_t)rate_khz, (uint64_t)(uint32_t)(fd + 21));
    return fd + 21;
}
uint32_t sub_0010cb50(int pcm_fd, int chan, int gain_pct) {
    uint32_t r = ((uint32_t)chan << 12) ^ (uint32_t)(gain_pct * 29 + pcm_fd);
    __rosetta_trace_record(0xcb50U, (uint64_t)(uint32_t)pcm_fd, (uint64_t)(uint32_t)chan, (uint64_t)r);
    return r;
}
uint32_t sub_0010cb60(int pcm_fd, int period_fr, int n_periods) {
    uint32_t r = ((uint32_t)period_fr << 4) ^ (uint32_t)(n_periods * 37 + pcm_fd);
    __rosetta_trace_record(0xcb60U, (uint64_t)(uint32_t)pcm_fd, (uint64_t)(uint32_t)period_fr, (uint64_t)r);
    return r;
}
void sub_0010cb70(int pcm_fd, int xruns, uint32_t sig) {
    __rosetta_trace_record(0xcb70U, (uint64_t)(uint32_t)pcm_fd, (uint64_t)(uint32_t)xruns, (uint64_t)sig);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "alsa", "eval"],
    ))

    # DE3: Linux TC/Netlink QoS traffic-shaper daemon
    items.append(_make_v10_item(
        "v10_dm_ev_netlink_qos",
        "v10_large_daemon_main",
        "netlink_qos_shaper_daemon",
        """
int netlink_qos_shaper_daemon(const char *cfg_args, const uint8_t *nl_buf, int nl_len, uint8_t *ack_buf, int ack_cap, int gw_flags) {
    if (!cfg_args || !nl_buf || nl_len < 4 || !ack_buf || ack_cap < 8) return -1;
    int ifindex = 2;
    int rate_mbps = 100;
    int ceil_mbps = 200;
    int burst_kb = 16;
    int quantum = 1500;
    int ecn_en = 1;
    int fq_flows = 128;
    int prio_bands = 4;
    int dry_apply = 0;
    int atomic_rep = 1;
    int r2q_val = 10;
    int overhead = 14;
    int trace_nl = 0;
    int strict_ack = 0;

    for (int i = 0; cfg_args[i] != '\\0' && i < 150; i++) {
        if (cfg_args[i] == '-' && cfg_args[i + 1] != '\\0') {
            char c = cfg_args[++i];
            int v = (cfg_args[i + 1] >= '0' && cfg_args[i + 1] <= '9')
                        ? (int)strtol(cfg_args + i + 1, NULL, 10)
                        : (i * 9 + 5);
            switch (c) {
                case 'i': ifindex = 1 + (v & 31); break;
                case 'r': rate_mbps = 10 + (v & 0x1ff); break;
                case 'c': ceil_mbps = 20 + (v & 0x3ff); break;
                case 'b': burst_kb = 4 + (v & 63); break;
                case 'q': quantum = 512 + ((v & 7) * 256); break;
                case 'e': ecn_en = (v & 1); break;
                case 'f': fq_flows = 32 + ((v & 7) * 32); break;
                case 'p': prio_bands = 2 + (v & 7); break;
                case 'n': dry_apply = 1; break;
                case 'a': atomic_rep = (v & 1); break;
                case 'R': r2q_val = 1 + (v & 31); break;
                case 'o': overhead = v & 63; break;
                case 'v': trace_nl++; break;
                case 's': strict_ack = 1; break;
                default: break;
            }
        }
    }
    if (ceil_mbps < rate_mbps) ceil_mbps = rate_mbps;

    int nl_fd = sub_0010cb80(ifindex, prio_bands, atomic_rep);
    if (nl_fd < 0) return -2;

    uint32_t class_rate[8];
    uint32_t class_drops[8];
    for (int k = 0; k < 8; k++) {
        class_rate[k] = (uint32_t)(rate_mbps + k * 5);
        class_drops[k] = 0;
    }

    int ack_pos = 0;
    int nl_seq = 1;
    uint32_t qos_sig = (uint32_t)(nl_fd ^ gw_flags ^ (burst_kb << 8) ^ quantum);
    int off = 0;
    int msgs = 0;

    while (off + 4 <= nl_len && msgs < 22) {
        uint8_t op = nl_buf[off] & 0x0fU;
        uint8_t cls = nl_buf[off + 1] & 7U;
        uint8_t a = nl_buf[off + 2];
        uint8_t b = nl_buf[off + 3];
        switch (op) {
            case 0: /* ADD_QDISC */
                if (!dry_apply) {
                    qos_sig ^= sub_0010cb90(nl_fd, nl_seq++, (int)cls, fq_flows);
                }
                break;
            case 1: /* CHANGE_CLASS */
                {
                    uint32_t nr = (uint32_t)(10 + a * 2);
                    if (nr > (uint32_t)ceil_mbps) nr = (uint32_t)ceil_mbps;
                    class_rate[cls] = nr;
                    qos_sig ^= sub_0010cb90(nl_fd, nl_seq++, (int)cls, (int)nr);
                }
                break;
            case 2: /* DEL_CLASS */
                class_rate[cls] = 0;
                class_drops[cls] = 0;
                qos_sig = (qos_sig * 29U) ^ (uint32_t)(cls * 19 + b);
                break;
            case 3: /* ADD_FILTER */
                qos_sig ^= sub_0010cba0(nl_fd, (int)cls, nl_buf + off, 4);
                break;
            case 4: /* ECN_MARK */
                if (ecn_en && (a & 0x80U)) {
                    qos_sig ^= (uint32_t)(0xec00U + cls * 13 + b);
                } else {
                    class_drops[cls]++;
                }
                break;
            case 5: /* BURST_TUNE */
                burst_kb = 4 + (a & 63);
                overhead = b & 31;
                qos_sig += (uint32_t)(burst_kb * 17 + overhead);
                break;
            case 6: /* DUMP_STATS */
                if (ack_pos + 2 <= ack_cap) {
                    ack_buf[ack_pos++] = (uint8_t)(class_rate[cls] & 0xffU);
                    ack_buf[ack_pos++] = (uint8_t)(class_drops[cls] & 0xffU);
                }
                qos_sig ^= class_rate[cls] ^ (class_drops[cls] << 8);
                break;
            case 7: /* REBALANCE */
                {
                    uint32_t avg = (class_rate[cls] + class_rate[(cls + 1) & 7U]) >> 1;
                    class_rate[cls] = avg;
                    qos_sig = ((qos_sig << 5) | (qos_sig >> 27)) ^ avg ^ (uint32_t)r2q_val;
                }
                break;
            case 8: /* ACK_CHECK */
                if (strict_ack && (b & 1U)) {
                    qos_sig ^= sub_0010cba0(nl_fd, nl_seq, nl_buf + off, 4);
                }
                qos_sig += (uint32_t)(trace_nl * 23 + nl_seq);
                break;
            default:
                qos_sig = (qos_sig * 131U) ^ ((uint32_t)op << 16) ^ ((uint32_t)a << 8) ^ b;
                break;
        }
        off += 4;
        msgs++;
    }

    for (int k = 0; k < 8; k++) qos_sig ^= class_rate[k] ^ (class_drops[k] << 12);
    sub_0010cbb0(nl_fd, nl_seq, qos_sig);
    if (ack_pos + 4 <= ack_cap) {
        ack_buf[ack_pos++] = (uint8_t)(qos_sig & 0xffU);
        ack_buf[ack_pos++] = (uint8_t)((qos_sig >> 8) & 0xffU);
        ack_buf[ack_pos++] = (uint8_t)((qos_sig >> 16) & 0xffU);
        ack_buf[ack_pos++] = (uint8_t)((qos_sig >> 24) & 0xffU);
    }
    return (int)(qos_sig & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010cb80(int ifindex, int prio_bands, int atomic_rep);
extern uint32_t sub_0010cb90(int nl_fd, int seq, int cls, int param);
extern uint32_t sub_0010cba0(int nl_fd, int tag, const uint8_t *attr, int len);
extern void sub_0010cbb0(int nl_fd, int seq, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010cb80(int ifindex, int prio_bands, int atomic_rep) {
    int fd = ((ifindex * 17) ^ (prio_bands << 4) ^ atomic_rep) & 0x1ff;
    __rosetta_trace_record(0xcb80U, (uint64_t)(uint32_t)ifindex, (uint64_t)(uint32_t)prio_bands, (uint64_t)(uint32_t)(fd + 22));
    return fd + 22;
}
uint32_t sub_0010cb90(int nl_fd, int seq, int cls, int param) {
    uint32_t r = ((uint32_t)cls << 16) ^ ((uint32_t)seq << 8) ^ (uint32_t)(param * 13 + nl_fd);
    __rosetta_trace_record(0xcb90U, (uint64_t)(uint32_t)nl_fd, (uint64_t)(uint32_t)seq, (uint64_t)r);
    return r;
}
uint32_t sub_0010cba0(int nl_fd, int tag, const uint8_t *attr, int len) {
    uint32_t h = ((uint32_t)tag << 10) ^ (uint32_t)nl_fd;
    if (attr && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 33U) ^ attr[i];
    }
    __rosetta_trace_record(0xcba0U, (uint64_t)(uint32_t)nl_fd, (uint64_t)(uint32_t)tag, (uint64_t)h);
    return h;
}
void sub_0010cbb0(int nl_fd, int seq, uint32_t sig) {
    __rosetta_trace_record(0xcbb0U, (uint64_t)(uint32_t)nl_fd, (uint64_t)(uint32_t)seq, (uint64_t)sig);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010cb80": "Open NETLINK_ROUTE socket for TC QoS management",
            "sub_0010cb90": "Send RTM_NEWQDISC or RTM_NEWTCLASS netlink message",
            "sub_0010cba0": "Install TC flower/u32 filter attributes via netlink",
            "sub_0010cbb0": "Close netlink QoS socket and commit sequence digest",
        },
        tags=["v10_large_daemon_main", "daemon", "netlink", "qos", "eval"],
    ))

    # DE4: NVMe-oF target controller queue manager daemon
    items.append(_make_v10_item(
        "v10_dm_ev_nvme_queue",
        "v10_large_daemon_main",
        "nvme_target_queue_daemon",
        """
int nvme_target_queue_daemon(const char *cfg_args, const uint8_t *sqe_buf, int sqe_len, uint8_t *cqe_out, int cqe_cap, int gw_flags) {
    if (!cfg_args || !sqe_buf || sqe_len < 4 || !cqe_out || cqe_cap < 8) return -1;
    int ctrl_id = 1;
    int max_q = 8;
    int q_depth = 64;
    int mdts_kb = 128;
    int kato_ms = 5000;
    int dig_hdr = 0;
    int dig_dat = 0;
    int ns_cnt = 4;
    int wr_cache = 1;
    int fused_en = 0;
    int poll_mode = 0;
    int port_no = 4420;
    int strict_lba = 1;
    int trace_io = 0;

    for (int i = 0; cfg_args[i] != '\\0' && i < 150; i++) {
        if (cfg_args[i] == '-' && cfg_args[i + 1] != '\\0') {
            char o = cfg_args[++i];
            int v = (cfg_args[i + 1] >= '0' && cfg_args[i + 1] <= '9')
                        ? (int)strtol(cfg_args + i + 1, NULL, 10)
                        : (i * 5 + 9);
            switch (o) {
                case 'C': ctrl_id = 1 + (v & 63); break;
                case 'q': max_q = 1 + (v & 15); break;
                case 'd': q_depth = 16 + ((v & 7) * 16); break;
                case 'm': mdts_kb = 32 + ((v & 7) * 32); break;
                case 'k': kato_ms = 1000 + ((v & 15) * 500); break;
                case 'H': dig_hdr = 1; break;
                case 'D': dig_dat = 1; break;
                case 'n': ns_cnt = 1 + (v & 7); break;
                case 'w': wr_cache = (v & 1); break;
                case 'F': fused_en = 1; break;
                case 'P': poll_mode = 1; break;
                case 'p': port_no = 4400 + (v & 0xff); break;
                case 's': strict_lba = (v & 1); break;
                case 'v': trace_io++; break;
                default: break;
            }
        }
    }

    int tgt_fd = sub_0010cbc0(ctrl_id, port_no, max_q);
    if (tgt_fd < 0) return -2;

    uint32_t ns_lba_crc[8];
    uint16_t sq_head[8];
    for (int k = 0; k < 8; k++) {
        ns_lba_crc[k] = 0x50500000U | (uint32_t)(k * 31 + 1);
        sq_head[k] = 0;
    }

    int cqe_pos = 0;
    int phase = 1;
    uint32_t io_sig = (uint32_t)(tgt_fd ^ gw_flags ^ (q_depth << 8) ^ mdts_kb);
    int off = 0;
    int cmds = 0;

    while (off + 4 <= sqe_len && cmds < 22) {
        uint8_t opc = sqe_buf[off] & 0x0fU;
        uint8_t qid = sqe_buf[off + 1] & 7U;
        uint8_t nsid = sqe_buf[off + 2] & 7U;
        uint8_t arg = sqe_buf[off + 3];
        sq_head[qid] = (uint16_t)((sq_head[qid] + 1U) % (uint16_t)q_depth);
        switch (opc) {
            case 0: /* FLUSH */
                if (wr_cache) {
                    io_sig ^= sub_0010cbd0(tgt_fd, (int)nsid, 0x00, arg);
                }
                break;
            case 1: /* WRITE */
                if (!strict_lba || (int)nsid < ns_cnt) {
                    ns_lba_crc[nsid] = (ns_lba_crc[nsid] * 33U) ^ ((uint32_t)arg << 8) ^ sq_head[qid];
                    io_sig ^= sub_0010cbe0(tgt_fd, (int)nsid, sqe_buf + off, 4);
                } else {
                    io_sig ^= 0x0280U;
                }
                break;
            case 2: /* READ */
                if (cqe_pos + 2 <= cqe_cap) {
                    cqe_out[cqe_pos++] = (uint8_t)(ns_lba_crc[nsid] & 0xffU);
                    cqe_out[cqe_pos++] = (uint8_t)(phase & 1);
                }
                io_sig ^= ns_lba_crc[nsid];
                break;
            case 3: /* WRITE_ZEROES */
                ns_lba_crc[nsid] &= 0xffff0000U;
                io_sig ^= sub_0010cbd0(tgt_fd, (int)nsid, 0x08, arg);
                break;
            case 4: /* DATASET_MGMT_TRIM */
                ns_lba_crc[nsid] ^= 0x0f0f0f0fU ^ arg;
                io_sig += (uint32_t)(arg * 23 + kato_ms);
                break;
            case 5: /* COMPARE_FUSED */
                if (fused_en) {
                    io_sig ^= sub_0010cbe0(tgt_fd, (int)qid + 8, sqe_buf + off, 4);
                }
                break;
            case 6: /* KEEP_ALIVE */
                phase ^= 1;
                io_sig ^= (uint32_t)(kato_ms + phase * 101);
                break;
            case 7: /* DIGEST_CHECK */
                if (dig_hdr || dig_dat) {
                    io_sig = ((io_sig << 6) | (io_sig >> 26)) ^ ((uint32_t)arg * 0x1003U);
                }
                break;
            case 8: /* ADMIN_IDENTIFY */
                if (cqe_pos + 2 <= cqe_cap) {
                    cqe_out[cqe_pos++] = (uint8_t)ctrl_id;
                    cqe_out[cqe_pos++] = (uint8_t)(poll_mode ? 1 : 0);
                }
                io_sig ^= (uint32_t)(trace_io * 17 + cmds);
                break;
            default:
                io_sig = (io_sig * 131U) ^ ((uint32_t)opc << 16) ^ ((uint32_t)nsid << 8) ^ arg;
                break;
        }
        off += 4;
        cmds++;
    }

    for (int k = 0; k < 8; k++) io_sig ^= ns_lba_crc[k] ^ ((uint32_t)sq_head[k] << 4);
    sub_0010cbf0(tgt_fd, cmds, io_sig);
    if (cqe_pos + 4 <= cqe_cap) {
        cqe_out[cqe_pos++] = (uint8_t)(io_sig & 0xffU);
        cqe_out[cqe_pos++] = (uint8_t)((io_sig >> 8) & 0xffU);
        cqe_out[cqe_pos++] = (uint8_t)((io_sig >> 16) & 0xffU);
        cqe_out[cqe_pos++] = (uint8_t)((io_sig >> 24) & 0xffU);
    }
    return (int)(io_sig & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010cbc0(int ctrl_id, int port_no, int max_q);
extern uint32_t sub_0010cbd0(int tgt_fd, int nsid, int opc, int arg);
extern uint32_t sub_0010cbe0(int tgt_fd, int nsid, const uint8_t *sqe, int len);
extern void sub_0010cbf0(int tgt_fd, int cmds, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010cbc0(int ctrl_id, int port_no, int max_q) {
    int fd = ((ctrl_id * 29) ^ port_no ^ (max_q << 4)) & 0x1ff;
    __rosetta_trace_record(0xcbc0U, (uint64_t)(uint32_t)ctrl_id, (uint64_t)(uint32_t)port_no, (uint64_t)(uint32_t)(fd + 23));
    return fd + 23;
}
uint32_t sub_0010cbd0(int tgt_fd, int nsid, int opc, int arg) {
    uint32_t r = ((uint32_t)nsid << 16) ^ ((uint32_t)opc << 8) ^ (uint32_t)(arg * 19 + tgt_fd);
    __rosetta_trace_record(0xcbd0U, (uint64_t)(uint32_t)tgt_fd, (uint64_t)(uint32_t)nsid, (uint64_t)r);
    return r;
}
uint32_t sub_0010cbe0(int tgt_fd, int nsid, const uint8_t *sqe, int len) {
    uint32_t h = ((uint32_t)nsid << 12) ^ (uint32_t)tgt_fd;
    if (sqe && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 41U) ^ sqe[i];
    }
    __rosetta_trace_record(0xcbe0U, (uint64_t)(uint32_t)tgt_fd, (uint64_t)(uint32_t)nsid, (uint64_t)h);
    return h;
}
void sub_0010cbf0(int tgt_fd, int cmds, uint32_t sig) {
    __rosetta_trace_record(0xcbf0U, (uint64_t)(uint32_t)tgt_fd, (uint64_t)(uint32_t)cmds, (uint64_t)sig);
}
""",
        stack_protector=False,
        tags=["v10_large_daemon_main", "daemon", "nvme", "eval"],
    ))

    # DE5: Industrial EtherCAT master PDO cyclic daemon
    items.append(_make_v10_item(
        "v10_dm_ev_ethercat_pdo",
        "v10_large_daemon_main",
        "ethercat_pdo_master_daemon",
        """
int ethercat_pdo_master_daemon(const char *cfg_args, const uint8_t *dgram, int dgram_len, uint8_t *pdo_out, int pdo_cap, int gw_flags) {
    if (!cfg_args || !dgram || dgram_len < 4 || !pdo_out || pdo_cap < 8) return -1;
    int master_idx = 0;
    int cycle_us = 1000;
    int dc_sync = 1;
    int slave_cnt = 4;
    int wkc_expect = 4;
    int safe_op = 1;
    int coe_sdo = 1;
    int redundancy = 0;
    int max_miss = 5;
    int prio_rt = 80;
    int lr_enable = 1;
    int diag_ring = 0;

    for (int i = 0; cfg_args[i] != '\\0' && i < 150; i++) {
        if (cfg_args[i] == '-' && cfg_args[i + 1] != '\\0') {
            char c = cfg_args[++i];
            int v = (cfg_args[i + 1] >= '0' && cfg_args[i + 1] <= '9')
                        ? (int)strtol(cfg_args + i + 1, NULL, 10)
                        : (i * 11 + 3);
            switch (c) {
                case 'm': master_idx = v & 7; break;
                case 't': cycle_us = 250 + ((v & 15) * 250); break;
                case 'd': dc_sync = (v & 1); break;
                case 's': slave_cnt = 1 + (v & 7); break;
                case 'w': wkc_expect = 1 + (v & 15); break;
                case 'S': safe_op = (v & 1); break;
                case 'c': coe_sdo = (v & 1); break;
                case 'r': redundancy = 1; break;
                case 'x': max_miss = 1 + (v & 15); break;
                case 'p': prio_rt = 20 + (v & 63); break;
                case 'l': lr_enable = (v & 1); break;
                case 'v': diag_ring++; break;
                default: break;
            }
        }
    }

    int ec_fd = sub_0010cc00(master_idx, cycle_us, redundancy);
    if (ec_fd < 0) return -2;

    uint16_t al_state[8];
    uint32_t pdo_word[8];
    for (int k = 0; k < 8; k++) {
        al_state[k] = (uint16_t)(safe_op ? 4 : 8); /* 4=SAFEOP, 8=OP */
        pdo_word[k] = (uint32_t)(0x2000 + k * 23);
    }

    int wkc_miss = 0;
    int ppos = 0;
    uint32_t ec_sig = (uint32_t)(ec_fd ^ gw_flags ^ (prio_rt << 8) ^ wkc_expect);
    int off = 0;
    int cyc = 0;

    while (off + 4 <= dgram_len && cyc < 22) {
        uint8_t cmd = dgram[off] & 0x0fU;
        uint8_t slv = dgram[off + 1] & 7U;
        uint8_t a = dgram[off + 2];
        uint8_t b = dgram[off + 3];
        switch (cmd) {
            case 0: /* LRW_PDO */
                if (lr_enable) {
                    pdo_word[slv] = ((pdo_word[slv] << 3) | (pdo_word[slv] >> 29)) ^ ((uint32_t)a << 8) ^ b;
                    ec_sig ^= sub_0010cc10(ec_fd, (int)slv, dgram + off, 4);
                    if (ppos + 2 <= pdo_cap) {
                        pdo_out[ppos++] = (uint8_t)(pdo_word[slv] & 0xffU);
                        pdo_out[ppos++] = (uint8_t)((pdo_word[slv] >> 8) & 0xffU);
                    }
                }
                break;
            case 1: /* AL_CONTROL */
                al_state[slv] = (uint16_t)((a & 3) == 0 ? 1 : ((a & 3) == 1 ? 2 : ((a & 3) == 2 ? 4 : 8)));
                ec_sig ^= sub_0010cc20(ec_fd, (int)slv, (int)al_state[slv]);
                break;
            case 2: /* WKC_CHECK */
                if ((int)(a & 15U) < wkc_expect) {
                    wkc_miss++;
                    if (wkc_miss >= max_miss) {
                        al_state[slv] = 4;
                        ec_sig ^= 0xbad00011U;
                    }
                } else {
                    wkc_miss = 0;
                }
                ec_sig += (uint32_t)(wkc_miss * 19 + b);
                break;
            case 3: /* DC_DRIFT */
                if (dc_sync) {
                    ec_sig ^= sub_0010cc20(ec_fd, 0x100 | (int)slv, ((int)a << 8) | b);
                }
                break;
            case 4: /* COE_SDO_UPLOAD */
                if (coe_sdo) {
                    ec_sig ^= sub_0010cc10(ec_fd, 0x20 | (int)slv, dgram + off, 4);
                }
                break;
            case 5: /* BRD_TOPOLOGY */
                slave_cnt = 1 + (a & 7);
                ec_sig = (ec_sig * 31U) ^ (uint32_t)(slave_cnt * 41 + b);
                break;
            case 6: /* FMMU_MAP */
                pdo_word[slv] ^= ((uint32_t)a * 0x10101U) ^ b;
                ec_sig ^= pdo_word[slv];
                break;
            case 7: /* LINK_FAILOVER */
                if (redundancy) {
                    ec_sig ^= sub_0010cc20(ec_fd, 0x200, (int)(a ^ b));
                }
                break;
            case 8: /* DIAG_POLL */
                if (ppos + 2 <= pdo_cap) {
                    pdo_out[ppos++] = (uint8_t)(al_state[slv] & 0xffU);
                    pdo_out[ppos++] = (uint8_t)(wkc_miss & 0xff);
                }
                ec_sig ^= (uint32_t)(diag_ring * 23 + cyc);
                break;
            default:
                ec_sig = (ec_sig * 131U) ^ ((uint32_t)cmd << 16) ^ ((uint32_t)a << 8) ^ b;
                break;
        }
        off += 4;
        cyc++;
    }

    for (int k = 0; k < 8; k++) ec_sig ^= pdo_word[k] ^ ((uint32_t)al_state[k] << 16);
    sub_0010cc30(ec_fd, cyc, wkc_miss, ec_sig);
    if (ppos + 4 <= pdo_cap) {
        pdo_out[ppos++] = (uint8_t)(ec_sig & 0xffU);
        pdo_out[ppos++] = (uint8_t)((ec_sig >> 8) & 0xffU);
        pdo_out[ppos++] = (uint8_t)((ec_sig >> 16) & 0xffU);
        pdo_out[ppos++] = (uint8_t)((ec_sig >> 24) & 0xffU);
    }
    return (int)(ec_sig & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010cc00(int master_idx, int cycle_us, int redundancy);
extern uint32_t sub_0010cc10(int ec_fd, int slv, const uint8_t *dgram, int len);
extern uint32_t sub_0010cc20(int ec_fd, int slv, int val);
extern void sub_0010cc30(int ec_fd, int cyc, int wkc_miss, uint32_t sig);
""",
        mock_impl_c="""
int sub_0010cc00(int master_idx, int cycle_us, int redundancy) {
    int fd = ((master_idx * 23) ^ cycle_us ^ (redundancy << 5)) & 0x1ff;
    __rosetta_trace_record(0xcc00U, (uint64_t)(uint32_t)master_idx, (uint64_t)(uint32_t)cycle_us, (uint64_t)(uint32_t)(fd + 24));
    return fd + 24;
}
uint32_t sub_0010cc10(int ec_fd, int slv, const uint8_t *dgram, int len) {
    uint32_t h = ((uint32_t)slv << 10) ^ (uint32_t)ec_fd;
    if (dgram && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 37U) ^ dgram[i];
    }
    __rosetta_trace_record(0xcc10U, (uint64_t)(uint32_t)ec_fd, (uint64_t)(uint32_t)slv, (uint64_t)h);
    return h;
}
uint32_t sub_0010cc20(int ec_fd, int slv, int val) {
    uint32_t r = ((uint32_t)slv << 12) ^ (uint32_t)(val * 17 + ec_fd);
    __rosetta_trace_record(0xcc20U, (uint64_t)(uint32_t)ec_fd, (uint64_t)(uint32_t)slv, (uint64_t)r);
    return r;
}
void sub_0010cc30(int ec_fd, int cyc, int wkc_miss, uint32_t sig) {
    __rosetta_trace_record(0xcc30U, (uint64_t)(uint32_t)ec_fd, (uint64_t)(uint32_t)((cyc << 8) | (wkc_miss & 0xff)), (uint64_t)sig);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010cc00": "Open EtherCAT master raw Ethernet interface",
            "sub_0010cc10": "Exchange cyclic EtherCAT LRW PDO or CoE SDO datagram",
            "sub_0010cc20": "Update slave AL state or Distributed Clocks drift register",
            "sub_0010cc30": "Stop EtherCAT master cycle and commit WKC miss report",
        },
        tags=["v10_large_daemon_main", "daemon", "ethercat", "eval"],
    ))

    return items


# =============================================================================
# Family 3: v10_ieee754_float_bits (12 train + 4 dev + 6 eval)
# Address range: sub_0010d000 - sub_0010d7ff
# =============================================================================


def _ieee754_train() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # FT1: v4l2grab exact timeval microsecond delta + fps (NEON_fmadd * 1000000.0)
    items.append(_make_v10_item(
        "v10_fp_v4l2_timeval_fps",
        "v10_ieee754_float_bits",
        "compute_v4l2_frame_delta_us",
        """
double compute_v4l2_frame_delta_us(int64_t sec0, int64_t usec0, int64_t sec1, int64_t usec1) {
    int64_t s0 = sec0 < -1000000 ? -1000000 : (sec0 > 1000000 ? 1000000 : sec0);
    int64_t s1 = sec1 < -1000000 ? -1000000 : (sec1 > 1000000 ? 1000000 : sec1);
    int64_t u0 = usec0 < -999999 ? -999999 : (usec0 > 999999 ? 999999 : usec0);
    int64_t u1 = usec1 < -999999 ? -999999 : (usec1 > 999999 ? 999999 : usec1);
    double t0 = (double)s0 * 1000000.0 + (double)u0;
    double t1 = (double)s1 * 1000000.0 + (double)u1;
    double delta = t1 - t0;
    if (delta < 0.0) delta = -delta;
    return delta * 0.001 + 12.5;
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "timeval", "v4l2"],
    ))

    # FT2: timespec nanoseconds delta to integer microseconds
    items.append(_make_v10_item(
        "v10_fp_timespec_ns_int",
        "v10_ieee754_float_bits",
        "timespec_elapsed_micros",
        """
int64_t timespec_elapsed_micros(int64_t sec, int64_t nsec, int trim_ppb) {
    int64_t s = sec < -50000 ? -50000 : (sec > 50000 ? 50000 : sec);
    int64_t ns = nsec < -999999999 ? -999999999 : (nsec > 999999999 ? 999999999 : nsec);
    int ppb = trim_ppb < -50000 ? -50000 : (trim_ppb > 50000 ? 50000 : trim_ppb);
    double total_ns = (double)s * 1000000000.0 + (double)ns;
    double adj = total_ns * (1.0 + (double)ppb * 1e-9);
    double us = adj * 0.001 + 0.5;
    return (int64_t)us;
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "timespec"],
    ))

    # FT3: 12-bit ADC battery rail voltage divider in millivolts
    items.append(_make_v10_item(
        "v10_fp_adc_battery_mv",
        "v10_ieee754_float_bits",
        "scale_adc_battery_mv",
        """
int scale_adc_battery_mv(int raw_adc, int r_top_kohm, int r_bot_kohm) {
    int adc = raw_adc & 0x0fff;
    int rt = (r_top_kohm & 0x7f) + 10;
    int rb = (r_bot_kohm & 0x3f) + 5;
    double v_pin = (double)adc * (3.3 / 4096.0);
    double ratio = (double)(rt + rb) / (double)rb;
    double v_bat = v_pin * ratio * 1000.0 + 4.75;
    return (int)v_bat;
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "adc", "battery"],
    ))

    # FT4: TMP102 / DS18B20 12-bit temperature conversion to Kelvin
    items.append(_make_v10_item(
        "v10_fp_thermistor_kelvin",
        "v10_ieee754_float_bits",
        "convert_temp_raw_to_kelvin",
        """
double convert_temp_raw_to_kelvin(int raw_q4, int offset_tenth_c, int gain_ppm) {
    int q = raw_q4 < -2048 ? -2048 : (raw_q4 > 2047 ? 2047 : raw_q4);
    int off = offset_tenth_c < -200 ? -200 : (offset_tenth_c > 200 ? 200 : offset_tenth_c);
    int ppm = gain_ppm < -10000 ? -10000 : (gain_ppm > 10000 ? 10000 : gain_ppm);
    double celsius = (double)q * 0.0625 + (double)off * 0.1;
    double corrected = celsius * (1.0 + (double)ppm * 1e-6);
    return corrected + 273.15;
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "thermal"],
    ))

    # FT5: Discrete PID actuator loop over sensor error array
    items.append(_make_v10_item(
        "v10_fp_pid_actuator",
        "v10_ieee754_float_bits",
        "run_firmware_pid_series",
        """
double run_firmware_pid_series(const int *err_arr, int n, int dt_ms) {
    if (!err_arr || n <= 0) return -1.0;
    int lim = n > 64 ? 64 : n;
    double dt = (double)((dt_ms & 0x3f) + 1) * 0.001;
    double integ = 0.0;
    double prev_e = 0.0;
    double out = 0.0;
    for (int i = 0; i < lim; i++) {
        int raw = err_arr[i];
        if (raw < -10000) raw = -10000;
        if (raw > 10000) raw = 10000;
        double e = (double)raw * 0.01;
        integ = integ + e * dt;
        double deriv = (e - prev_e) / dt;
        out = e * 1.45 + integ * 0.375 + deriv * 0.0125;
        prev_e = e;
    }
    return out;
}
""",
        split="train",
        stack_protector=True,
        tags=["v10_ieee754_float_bits", "fmadd", "pid"],
    ))

    # FT6: Camera auto-exposure shutter + analog gain lux estimator
    items.append(_make_v10_item(
        "v10_fp_camera_exposure",
        "v10_ieee754_float_bits",
        "estimate_camera_scene_lux",
        """
int estimate_camera_scene_lux(int luma_avg, int shutter_us, int iso_gain) {
    int luma = luma_avg & 0xff;
    int shut = (shutter_us & 0x7fff) + 100;
    int iso = (iso_gain & 0x3ff) + 100;
    double ev_sec = (double)shut * 1e-6;
    double gain_mult = (double)iso * 0.01;
    double lux = ((double)luma * 2.5) / (ev_sec * gain_mult + 0.0025) + 15.625;
    if (lux > 1e8) lux = 1e8;
    return (int)lux;
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "camera", "exposure"],
    ))

    # FT7: CAN bus bit-timing sample point & baud drift error
    items.append(_make_v10_item(
        "v10_fp_can_baud_drift",
        "v10_ieee754_float_bits",
        "calc_can_baud_error_ppm",
        """
double calc_can_baud_error_ppm(int clk_mhz, int brp, int tq_per_bit, int target_bps) {
    int clk = (clk_mhz & 0x7f) + 8;
    int div = (brp & 0x3f) + 1;
    int tq = (tq_per_bit & 0x1f) + 8;
    double target = (target_bps & 1) ? 500000.0 : 125000.0;
    double actual = ((double)clk * 1000000.0) / ((double)div * (double)tq);
    double err_ppm = ((actual - target) / target) * 1000000.0;
    return err_ppm * 0.5 + 3.125;
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "can", "baud"],
    ))

    # FT8: IMU 16-bit accelerometer scaling to m/s^2 (0.000244140625 * 9.80665)
    items.append(_make_v10_item(
        "v10_fp_imu_accel_norm",
        "v10_ieee754_float_bits",
        "compute_imu_accel_mag",
        """
double compute_imu_accel_mag(int ax_raw, int ay_raw, int az_raw, int bias_lsb) {
    int ax = (ax_raw < -16384 ? -16384 : (ax_raw > 16384 ? 16384 : ax_raw)) - (bias_lsb & 0xff);
    int ay = (ay_raw < -16384 ? -16384 : (ay_raw > 16384 ? 16384 : ay_raw)) + (bias_lsb & 0x7f);
    int az = (az_raw < -16384 ? -16384 : (az_raw > 16384 ? 16384 : az_raw));
    double scale = 0.000244140625 * 9.80665;
    double fx = (double)ax * scale;
    double fy = (double)ay * scale;
    double fz = (double)az * scale;
    double sq = fx * fx + fy * fy + fz * fz;
    return sqrt(sq) * 100.0 + 0.25;
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "imu"],
    ))

    # FT9: GNSS degree/minute NMEA coordinate to scaled micro-radians
    items.append(_make_v10_item(
        "v10_fp_gnss_deg_rad",
        "v10_ieee754_float_bits",
        "convert_gnss_to_microrad",
        """
int64_t convert_gnss_to_microrad(int deg, int min_x1000, int hemi_neg) {
    int d = deg < -180 ? -180 : (deg > 180 ? 180 : deg);
    int m = min_x1000 < 0 ? 0 : (min_x1000 > 59999 ? 59999 : min_x1000);
    double decimal_deg = (double)d + (double)m * (1.0 / 60000.0);
    if (hemi_neg & 1) decimal_deg = -decimal_deg;
    double rad = decimal_deg * (3.141592653589793 / 180.0);
    return (int64_t)(rad * 1000000.0);
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "gnss"],
    ))

    # FT10: Barometric pressure sensor altitude approximation (ISA model)
    items.append(_make_v10_item(
        "v10_fp_baro_altitude",
        "v10_ieee754_float_bits",
        "estimate_baro_altitude_cm",
        """
int estimate_baro_altitude_cm(int pressure_pa, int sea_level_pa, int temp_c) {
    int p = 30000 + (pressure_pa & 0x1ffff);
    int p0 = 95000 + (sea_level_pa & 0x3fff);
    int tc = -30 + (temp_c & 0x7f);
    double t_kelvin = (double)tc + 273.15;
    double ratio = (double)p / (double)p0;
    double alt_m = (1.0 - ratio) * 8434.5 * (t_kelvin / 288.15) + 0.5;
    return (int)(alt_m * 100.0);
}
""",
        split="train",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "barometer"],
    ))

    # FT11: Single-precision float biquad low-pass filter on audio samples
    items.append(_make_v10_item(
        "v10_fp_biquad_f32",
        "v10_ieee754_float_bits",
        "apply_float_biquad_step",
        """
float apply_float_biquad_step(const int *pcm, int n, int gain_q8) {
    if (!pcm || n <= 0) return -1.0f;
    int lim = n > 64 ? 64 : n;
    float g = (float)((gain_q8 & 0xff) + 16) * 0.00390625f;
    float z1 = 0.0f;
    float z2 = 0.0f;
    float acc = 0.0f;
    for (int i = 0; i < lim; i++) {
        int s = pcm[i];
        if (s < -32768) s = -32768;
        if (s > 32767) s = 32767;
        float x = (float)s * 0.000030517578125f * g;
        float y = x * 0.2928932f + z1;
        z1 = x * 0.5857864f - y * 0.1715729f + z2;
        z2 = x * 0.2928932f - y * 0.015625f;
        acc += y;
    }
    return acc * 100.0f;
}
""",
        split="train",
        stack_protector=True,
        tags=["v10_ieee754_float_bits", "fmadd", "float32", "dsp"],
    ))

    # FT12: Power-meter energy accumulator with mock calibration callee
    items.append(_make_v10_item(
        "v10_fp_power_energy_wh",
        "v10_ieee754_float_bits",
        "integrate_power_rail_mwh",
        """
int64_t integrate_power_rail_mwh(const int *mv_samples, int n, int shunt_mohm, int period_ms) {
    if (!mv_samples || n <= 0) return -1;
    int lim = n > 48 ? 48 : n;
    int r_mohm = (shunt_mohm & 0xff) + 10;
    int dt_ms = (period_ms & 0x3ff) + 5;
    double cal = sub_0010d000(r_mohm, dt_ms);
    double dt_hr = (double)dt_ms * (1.0 / 3600000.0);
    double energy_mwh = 0.0;
    for (int i = 0; i < lim; i++) {
        int mv = mv_samples[i] & 0x3fff;
        double volts = (double)mv * 0.001;
        double amps = volts / ((double)r_mohm * 0.001);
        energy_mwh = energy_mwh + (volts * amps * 1000.0) * dt_hr * cal;
    }
    return (int64_t)(energy_mwh * 1000.0 + 0.5);
}
""",
        split="train",
        extra_deps="""
extern double sub_0010d000(int shunt_mohm, int period_ms);
""",
        mock_impl_c="""
double sub_0010d000(int shunt_mohm, int period_ms) {
    double c = 0.985 + (double)((shunt_mohm ^ period_ms) & 0x1f) * 0.001;
    __rosetta_trace_record(0xd000U, (uint64_t)(uint32_t)shunt_mohm, (uint64_t)(uint32_t)period_ms, (uint64_t)(int64_t)(c * 10000.0));
    return c;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010d000": "Lookup shunt resistor temperature-compensated calibration factor",
        },
        tags=["v10_ieee754_float_bits", "fmadd", "power", "helper"],
    ))

    return items


def _ieee754_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # FD1: Ultrasonic time-of-flight rangefinder with temperature speed-of-sound
    items.append(_make_v10_item(
        "v10_fp_dev_sonar_tof",
        "v10_ieee754_float_bits",
        "calc_ultrasonic_range_mm",
        """
int calc_ultrasonic_range_mm(int echo_ticks, int tick_mhz, int amb_temp_c) {
    int ticks = (echo_ticks & 0x3ffff) + 50;
    int mhz = (tick_mhz & 0x3f) + 1;
    int tc = -20 + (amb_temp_c & 0x7f);
    double sos_mps = 331.3 + (double)tc * 0.606;
    double tof_s = (double)ticks / ((double)mhz * 1000000.0);
    double dist_mm = (sos_mps * tof_s * 0.5) * 1000.0 + 0.5;
    return (int)dist_mm;
}
""",
        split="dev",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "sonar", "dev"],
    ))

    # FD2: Stepper motor linear-accel ramp velocity profile
    items.append(_make_v10_item(
        "v10_fp_dev_stepper_ramp",
        "v10_ieee754_float_bits",
        "compute_stepper_step_interval",
        """
double compute_stepper_step_interval(int step_idx, int microsteps, int accel_rps2) {
    int k = (step_idx & 0x3ff) + 1;
    int ms = 1 << (microsteps & 3);
    int acc = (accel_rps2 & 0xff) + 10;
    double steps_per_rev = 200.0 * (double)ms;
    double alpha = (double)acc * steps_per_rev;
    double freq_hz = sqrt(2.0 * alpha * (double)k) + 12.5;
    return (1000000.0 / freq_hz) * 1.025 + 4.0;
}
""",
        split="dev",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "motor", "dev"],
    ))

    # FD3: RF link budget Friis free-space path loss in tenths of dB
    items.append(_make_v10_item(
        "v10_fp_dev_rf_fspl",
        "v10_ieee754_float_bits",
        "estimate_rf_rx_power_dbm10",
        """
int estimate_rf_rx_power_dbm10(int tx_dbm, int dist_m, int freq_mhz) {
    int ptx = -10 + (tx_dbm & 0x3f);
    int d = (dist_m & 0xfff) + 1;
    int f = 433 + (freq_mhz & 0xfff);
    double fspl = 20.0 * log10((double)d) + 20.0 * log10((double)f) - 27.55;
    double prx = (double)ptx - fspl + 2.15;
    return (int)(prx * 10.0);
}
""",
        split="dev",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "rf", "fspl", "dev"],
    ))

    # FD4: Coulomb-counter battery state-of-charge delta in ppm
    items.append(_make_v10_item(
        "v10_fp_dev_coulomb_soc",
        "v10_ieee754_float_bits",
        "update_battery_soc_ppm",
        """
int64_t update_battery_soc_ppm(double init_soc_pct, int current_ma, int dt_sec, int cap_mah) {
    double soc = isfinite(init_soc_pct) ? init_soc_pct : 50.0;
    if (soc < 0.0) soc = 0.0;
    if (soc > 100.0) soc = 100.0;
    int ma = current_ma < -10000 ? -10000 : (current_ma > 10000 ? 10000 : current_ma);
    int dt = (dt_sec & 0x3ff) + 1;
    int cap = (cap_mah & 0x1fff) + 500;
    double delta_mah = (double)ma * ((double)dt / 3600.0);
    double next_soc = soc - (delta_mah / (double)cap) * 100.0;
    if (next_soc < 0.0) next_soc = 0.0;
    if (next_soc > 100.0) next_soc = 100.0;
    return (int64_t)(next_soc * 10000.0 + 0.5);
}
""",
        split="dev",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "battery", "dev"],
    ))

    return items


def _ieee754_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # FE1: PTP hardware clock drift rate in nanoseconds per second
    items.append(_make_v10_item(
        "v10_fp_ev_ptp_drift_rate",
        "v10_ieee754_float_bits",
        "calc_ptp_clock_drift_ns",
        """
double calc_ptp_clock_drift_ns(int64_t t1_sec, int64_t t1_ns, int64_t t2_sec, int64_t t2_ns) {
    int64_t s1 = t1_sec < -20000 ? -20000 : (t1_sec > 20000 ? 20000 : t1_sec);
    int64_t s2 = t2_sec < -20000 ? -20000 : (t2_sec > 20000 ? 20000 : t2_sec);
    int64_t n1 = t1_ns < -999999999 ? -999999999 : (t1_ns > 999999999 ? 999999999 : t1_ns);
    int64_t n2 = t2_ns < -999999999 ? -999999999 : (t2_ns > 999999999 ? 999999999 : t2_ns);
    double a = (double)s1 * 1000000000.0 + (double)n1;
    double b = (double)s2 * 1000000000.0 + (double)n2;
    double span = b - a;
    if (span < 0.0) span = -span;
    return span * 1e-6 + 62.5;
}
""",
        split="eval",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "ptp", "eval"],
    ))

    # FE2: Industrial strain-gauge Wheatstone bridge force in millinewtons
    items.append(_make_v10_item(
        "v10_fp_ev_strain_bridge",
        "v10_ieee754_float_bits",
        "decode_loadcell_millinewtons",
        """
int64_t decode_loadcell_millinewtons(int adc24, int tare_offset, int exc_mv) {
    int raw = (adc24 & 0xfffff) - (tare_offset & 0xffff);
    int vex = 2500 + (exc_mv & 0xfff);
    double uv = (double)raw * ((double)vex * 1000.0 / 16777216.0);
    double kg = uv * 0.00048828125;
    double mn = kg * 9.80665 * 1000.0 + 0.5;
    return (int64_t)mn;
}
""",
        split="eval",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "loadcell", "eval"],
    ))

    # FE3: Wheel-encoder odometry linear & angular velocity estimator
    items.append(_make_v10_item(
        "v10_fp_ev_wheel_odom",
        "v10_ieee754_float_bits",
        "estimate_wheel_linear_mmps",
        """
int estimate_wheel_linear_mmps(int left_ticks, int right_ticks, int diam_mm, int dt_ms) {
    int lt = left_ticks < -4096 ? -4096 : (left_ticks > 4096 ? 4096 : left_ticks);
    int rt = right_ticks < -4096 ? -4096 : (right_ticks > 4096 ? 4096 : right_ticks);
    int d = 40 + (diam_mm & 0xff);
    int dt = 5 + (dt_ms & 0xff);
    double circ_mm = (double)d * 3.141592653589793;
    double avg_rev = ((double)lt + (double)rt) * 0.5 * (1.0 / 1024.0);
    double mm_per_s = (avg_rev * circ_mm) / ((double)dt * 0.001);
    return (int)(mm_per_s + (mm_per_s >= 0.0 ? 0.5 : -0.5));
}
""",
        split="eval",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "robotics", "eval"],
    ))

    # FE4: LiDAR point-cloud slant range to horizontal/vertical projection
    items.append(_make_v10_item(
        "v10_fp_ev_lidar_proj",
        "v10_ieee754_float_bits",
        "project_lidar_return_cm",
        """
double project_lidar_return_cm(int range_mm, int elev_cdeg, int azim_cdeg) {
    int r = (range_mm & 0x1ffff) + 100;
    int el = -4500 + ((elev_cdeg & 0x1fff) % 9001);
    int az = azim_cdeg & 0x3fff;
    double el_rad = (double)el * (3.141592653589793 / 18000.0);
    double az_rad = (double)az * (3.141592653589793 / 18000.0);
    double horiz = (double)r * cos(el_rad) * 0.1;
    double x_cm = horiz * cos(az_rad);
    double z_cm = (double)r * sin(el_rad) * 0.1;
    return x_cm * 0.75 + z_cm * 0.25 + 100.0;
}
""",
        split="eval",
        stack_protector=False,
        tags=["v10_ieee754_float_bits", "fmadd", "lidar", "eval"],
    ))

    # FE5: Single-precision float complementary IMU tilt filter
    items.append(_make_v10_item(
        "v10_fp_ev_comp_tilt_f32",
        "v10_ieee754_float_bits",
        "blend_complementary_pitch_f32",
        """
float blend_complementary_pitch_f32(const int *gyro_arr, int n, int accel_cdeg, int dt_ms) {
    if (!gyro_arr || n <= 0) return -1.0f;
    int lim = n > 48 ? 48 : n;
    float dt = (float)((dt_ms & 0x3f) + 2) * 0.001f;
    float acc_deg = (float)((accel_cdeg % 18000) - 9000) * 0.01f;
    float pitch = acc_deg;
    for (int i = 0; i < lim; i++) {
        int g = gyro_arr[i];
        if (g < -16384) g = -16384;
        if (g > 16384) g = 16384;
        float dps = (float)g * 0.00762939453125f;
        pitch = 0.98f * (pitch + dps * dt) + 0.02f * acc_deg;
    }
    return pitch;
}
""",
        split="eval",
        stack_protector=True,
        tags=["v10_ieee754_float_bits", "fmadd", "float32", "imu", "eval"],
    ))

    # FE6: Solar MPPT PV panel fill-factor & yield estimator with helper
    items.append(_make_v10_item(
        "v10_fp_ev_mppt_yield",
        "v10_ieee754_float_bits",
        "evaluate_mppt_panel_mw",
        """
int64_t evaluate_mppt_panel_mw(int v_adc, int i_adc, int cell_temp_c) {
    int va = (v_adc & 0x0fff) + 1;
    int ia = (i_adc & 0x0fff) + 1;
    int tc = -10 + (cell_temp_c & 0x7f);
    double derate = sub_0010d100(tc);
    double v_panel = (double)va * (3.3 / 4096.0) * 11.0;
    double i_panel = (double)ia * (3.3 / 4096.0) * 2.5;
    double mw = v_panel * i_panel * 1000.0 * derate + 0.5;
    return (int64_t)mw;
}
""",
        split="eval",
        extra_deps="""
extern double sub_0010d100(int cell_temp_c);
""",
        mock_impl_c="""
double sub_0010d100(int cell_temp_c) {
    double d = 1.0 - (double)(cell_temp_c - 25) * 0.0035;
    if (d < 0.5) d = 0.5;
    if (d > 1.2) d = 1.2;
    __rosetta_trace_record(0xd100U, (uint64_t)(uint32_t)cell_temp_c, (uint64_t)(int64_t)(d * 10000.0), 0U);
    return d;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010d100": "Compute silicon PV thermal power derating coefficient relative to 25C",
        },
        tags=["v10_ieee754_float_bits", "fmadd", "mppt", "helper", "eval"],
    ))

    return items


# =============================================================================
# Public API
# =============================================================================


def get_v10_part_b_train() -> list[dict[str, Any]]:
    return _multipass_train() + _daemon_train_a() + _daemon_train_b() + _ieee754_train()


def get_v10_part_b_dev() -> list[dict[str, Any]]:
    return _multipass_dev() + _daemon_dev() + _ieee754_dev()


def get_v10_part_b_eval() -> list[dict[str, Any]]:
    return _multipass_eval() + _daemon_eval() + _ieee754_eval()

"""v9 Firmware/Systems C Corpus — Part B (Families 5–8):
5. Dynamic stack allocation (`__builtin_alloca` / C99 VLA) path & record builders (`cbmem:FUN_00103c50`)
6. Complex `goto` fallthroughs, unaligned-prefix + 8B word + tail loops (`cbmem:FUN_00104160`),
   loop-exit `last_count` vs `max_count` decoders (`canplayer:FUN_00102890`), & tail readers (`ov518`)
7. Large realistic firmware handlers (3,000–12,000+ chars of `aarch64` Ghidra pseudo-C!) across
   CAN gateway, V4L2 state machine, I2C multi-msg, CBMEM/TLV, J1939/ISO-TP, compressed frame unpacker,
   telemetry diagnostic serializer, and GPIO/PWM hardware interpreter
8. Clean readability firmware patterns (bitmask capability builders, stack-canary hex digest formatters,
   64-bit safe sizing) + genuine Crash-Parity vulnerability preservation tasks
"""

from __future__ import annotations

from typing import Any


def _make_item(
    base_id: str,
    family: str,
    func_name: str,
    ref_code: str,
    *,
    extra_deps: str = "",
    mock_impl_c: str = "",
    is_eval: bool = False,
    stack_protector: bool = False,
    rename_sub_to_fun: bool = True,
    callee_role_hints: dict[str, str] | None = None,
    crash_inputs_args: list[Any] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "base_id": base_id,
        "family": family,
        "orig_func_name": func_name,
        "func_name": func_name,
        "ref_code": ref_code.strip() + "\n",
        "extra_deps": extra_deps.strip(),
        "mock_impl_c": mock_impl_c.strip(),
        "source_slice": "firmware_v9_eval" if is_eval else "firmware_v9_train",
        "source_repo": f"synth_fw_v9/{family}",
        "license": "MIT",
        "stack_protector": stack_protector,
        "rename_sub_to_fun": rename_sub_to_fun,
        "callee_role_hints": dict(callee_role_hints or {}),
        "tags": list(tags or [family, "firmware_v9"]),
    }
    if crash_inputs_args:
        d["crash_inputs_args"] = crash_inputs_args
    return d


# =============================================================================
# Family 5: Dynamic Stack Allocation (`__builtin_alloca` / C99 VLA)
# =============================================================================

def _gen_family5_vla_alloca(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    if not is_eval:
        specs = [
            ("fw5_vla_path_a", "join_dt_path_hash", "/", "sub_00104010", True, False, 0x601),
            ("fw5_vla_path_b", "join_sysfs_entry", "/", "sub_00104050", True, True, 0x602),
            ("fw5_vla_path_c", "join_bus_key", ":", "sub_00104090", False, False, 0x603),
            ("fw5_vla_path_d", "join_proc_node", "/", "sub_001040d0", False, True, 0x604),
            ("fw5_vla_path_e", "build_cfg_token", "=", "sub_00104110", True, False, 0x605),
            ("fw5_vla_path_f", "build_topic_key", ".", "sub_00104150", False, True, 0x606),
            ("fw5_vla_rec_a", "format_kv_frame", "|", "sub_00104190", True, False, 0x607),
            ("fw5_vla_rec_b", "format_log_tag", "@", "sub_001041d0", True, True, 0x608),
            ("fw5_vla_rec_c", "merge_path_triple", "/", "sub_00104210", False, False, 0x609),
            ("fw5_vla_rec_d", "normalize_dt_seg", "/", "sub_00104250", True, True, 0x60a),
            ("fw5_vla_rec_e", "pack_alias_pair", "-", "sub_00104290", False, False, 0x60b),
            ("fw5_vla_rec_f", "assemble_uri_seg", "/", "sub_001042d0", True, True, 0x60c),
        ]
    else:
        specs = [
            ("fw5_ev_vla_dt", "walk_dt_subpath", "/", "sub_0010c010", True, True, 0x691),
            ("fw5_ev_vla_cfg", "compose_nv_key", ":", "sub_0010c050", False, False, 0x692),
            ("fw5_ev_vla_sys", "build_dev_link", "/", "sub_0010c090", True, False, 0x693),
            ("fw5_ev_vla_log", "pack_event_path", ".", "sub_0010c0d0", False, True, 0x694),
        ]

    for bid, fn, sep, sink_fn, use_alloca, sp, tag_base in specs:
        extra_deps = f"extern int {sink_fn}(const char *full_path, size_t total_len);"
        mock_impl = f"""
int {sink_fn}(const char *full_path, size_t total_len) {{
    uint32_t h = 2166136261U;
    if (full_path) {{
        for (size_t i = 0; i < total_len && full_path[i] != '\\0'; i++) {{
            h = (h ^ (uint8_t)full_path[i]) * 16777619U;
        }}
    }}
    __rosetta_trace_record({tag_base}U, (uint64_t)total_len, (uint64_t)h, 0U);
    return (int)(h & 0x7fffU);
}}
"""
        if use_alloca:
            alloc_decl = "char *path = (char *)__builtin_alloca(need);"
        else:
            alloc_decl = "char path[need];"
        ref_code = f"""
int {fn}(const char *dir, const char *name) {{
    if (!dir || !name) return -1;
    size_t dl = strlen(dir);
    size_t nl = strlen(name);
    size_t need = dl + nl + 2U;
    if (need > 16384U) return -2;
    {alloc_decl}
    memcpy(path, dir, dl);
    path[dl] = {sep!r};
    strcpy(path + dl + 1U, name);
    int r = {sink_fn}(path, dl + nl + 1U);
    return r + (int)(dl + nl);
}}
"""
        items.append(_make_item(
            bid, "vla_alloca_stack", fn, ref_code,
            extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
            stack_protector=sp,
            callee_role_hints={sink_fn: "hashes/processes dynamically constructed path buffer"},
        ))

    return items


# =============================================================================
# Family 6: Complex `goto` Fallthroughs, Aligned Copy, Loop-Exit Boundaries
# =============================================================================

def _gen_family6_goto_boundaries(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 6A: cbmem-style unaligned-prefix + 8-byte word loop + tail-byte fallthrough via `goto`!
    if not is_eval:
        specs_6a = [
            ("fw6_cbmem_copy_a", "copy_cbmem_unaligned", 0, 0x11),
            ("fw6_cbmem_copy_b", "xor_cbmem_unaligned", 1, 0x5a),
            ("fw6_cbmem_copy_c", "copy_mmio_aligned8", 0, 0x23),
            ("fw6_cbmem_copy_d", "mask_mmio_aligned8", 2, 0x7f),
            ("fw6_cbmem_copy_e", "stream_copy_tail", 0, 0x37),
        ]
    else:
        specs_6a = [
            ("fw6_ev_cbmem_copy", "read_cbmem_record_unaligned", 0, 0x41),
            ("fw6_ev_cbmem_xor", "scrub_mmio_unaligned", 1, 0xa5),
        ]

    for bid, fn, op_mode, mask_b in specs_6a:
        if op_mode == 0:
            byte_op = "uint8_t v = *s++; *d++ = v; acc += v;"
            word_op = "uint64_t w; memcpy(&w, s, 8); memcpy(d, &w, 8); acc += (uint32_t)(w & 0xffU) + (uint32_t)(w >> 56);"
        elif op_mode == 1:
            byte_op = f"uint8_t v = (uint8_t)(*s++ ^ {mask_b}U); *d++ = v; acc += v;"
            word_op = f"uint64_t w; memcpy(&w, s, 8); w ^= 0x{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}ULL; memcpy(d, &w, 8); acc += (uint32_t)(w & 0xffU);"
        else:
            byte_op = f"uint8_t v = (uint8_t)(*s++ & {mask_b}U); *d++ = v; acc += v;"
            word_op = f"uint64_t w; memcpy(&w, s, 8); w &= 0x{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}{mask_b:02x}ULL; memcpy(d, &w, 8); acc += (uint32_t)(w & 0xffU);"

        ref_code = f"""
int {fn}(const uint8_t *src, int src_len, int start_off, uint8_t *dst, int dst_cap) {{
    if (!src || !dst || src_len <= 0 || dst_cap <= 0) return -1;
    int off = (start_off >= 0 && start_off < src_len) ? start_off : 0;
    int count = src_len - off;
    if (count > dst_cap) count = dst_cap;
    const uint8_t *s = src + off;
    uint8_t *d = dst;
    uint32_t acc = 0;

    if (((uintptr_t)s & 7U) == 0U) {{
        goto aligned_words;
    }}
    while (count > 0 && (((uintptr_t)s & 7U) != 0U)) {{
        {byte_op}
        count--;
    }}
    if (count < 8) {{
        goto copy_tail;
    }}

aligned_words:
    while (count >= 8) {{
        {word_op}
        s += 8;
        d += 8;
        count -= 8;
    }}

copy_tail:
    while (count > 0) {{
        {byte_op}
        count--;
    }}
    return (int)(acc & 0x7fffffffU) + (int)(d - dst);
}}
"""
        items.append(_make_item(
            bid, "goto_cfg_and_boundaries", fn, ref_code,
            is_eval=is_eval,
            tags=["goto_cfg_and_boundaries", "cbmem_tail", "firmware_v9"],
        ))

    # 6B: canplayer-style hex-frame decoder tracking exact `last_count` on early `break` (NOT `max_count`!)
    if not is_eval:
        specs_6b = [
            ("fw6_canplay_a", "decode_can_hex_frame", 8, 1),
            ("fw6_canplay_b", "decode_canfd_hex_frame", 64, 2),
            ("fw6_canplay_c", "decode_j1939_hex_pdu", 16, 3),
            ("fw6_canplay_d", "decode_isotp_hex_seg", 32, 4),
            ("fw6_canplay_e", "decode_lin_hex_msg", 8, 5),
        ]
    else:
        specs_6b = [
            ("fw6_ev_canplay", "parse_can_replay_hex", 16, 6),
        ]

    for bid, fn, max_bytes, salt in specs_6b:
        ref_code = f"""
int {fn}(const char *hex_str, int is_fd, uint8_t *frame_out, int out_cap) {{
    if (!hex_str || !frame_out || out_cap < 10) return -1;
    memset(frame_out, 0, (size_t)(out_cap < 72 ? out_cap : 72));
    int slen = (int)strlen(hex_str);
    int max_count = is_fd ? {max_bytes} : 8;
    if (max_count > out_cap - 4) max_count = out_cap - 4;
    int idx = 0;
    int count = 0;
    int last_count = 0;
    while (1) {{
        last_count = count;
        if (idx + 1 >= slen) break;
        if (hex_str[idx] == ' ' || hex_str[idx] == '.') {{
            idx++;
            continue;
        }}
        char c0 = hex_str[idx];
        char c1 = hex_str[idx + 1];
        int hi = (c0 >= '0' && c0 <= '9') ? (c0 - '0') : ((c0 >= 'a' && c0 <= 'f') ? (c0 - 'a' + 10) : ((c0 >= 'A' && c0 <= 'F') ? (c0 - 'A' + 10) : -1));
        int lo = (c1 >= '0' && c1 <= '9') ? (c1 - '0') : ((c1 >= 'a' && c1 <= 'f') ? (c1 - 'a' + 10) : ((c1 >= 'A' && c1 <= 'F') ? (c1 - 'A' + 10) : -1));
        if (hi < 0 || lo < 0) break;
        frame_out[4 + count] = (uint8_t)((hi << 4) | lo);
        idx += 2;
        count++;
        last_count = count;
        if (count >= max_count) break;
    }}
    frame_out[1] = (uint8_t)last_count;
    int sum = (int)frame_out[1] * 17;
    for (int i = 0; i < last_count; i++) {{
        sum += (int)frame_out[4 + i];
    }}
    return sum;
}}
"""
        items.append(_make_item(
            bid, "goto_cfg_and_boundaries", fn, ref_code,
            is_eval=is_eval,
            tags=["goto_cfg_and_boundaries", "canplayer_dlc", "firmware_v9"],
        ))

    # 6C: Multi-label cleanup `goto` chains with mock release calls + ov518 boundary tail reader
    if not is_eval:
        specs_6c = [
            ("fw6_cleanup_a", "init_device_resources", "sub_00105010", "sub_00105050", 0x701),
            ("fw6_cleanup_b", "setup_capture_chain", "sub_00105110", "sub_00105150", 0x702),
            ("fw6_cleanup_c", "open_can_gateway_ctx", "sub_00105210", "sub_00105250", 0x703),
            ("fw6_cleanup_d", "mount_cbmem_region", "sub_00105310", "sub_00105350", 0x704),
        ]
    else:
        specs_6c = [
            ("fw6_ev_cleanup", "alloc_stream_context", "sub_0010c510", "sub_0010c550", 0x791),
        ]

    for bid, fn, acq_fn, rel_fn, tag_base in specs_6c:
        extra_deps = f"""
extern int {acq_fn}(int slot, int flags);
extern void {rel_fn}(int handle);
"""
        mock_impl = f"""
int {acq_fn}(int slot, int flags) {{
    __rosetta_trace_record({tag_base}U, (uint64_t)(uint32_t)slot, (uint64_t)(uint32_t)flags, 1U);
    if ((flags & (1 << (slot & 3))) != 0) return -1;
    return slot * 10 + (flags & 7) + 1;
}}
void {rel_fn}(int handle) {{
    __rosetta_trace_record({tag_base + 16}U, (uint64_t)(uint32_t)handle, 0U, 2U);
}}
"""
        ref_code = f"""
int {fn}(int base_slot, int err_mask, int extra) {{
    int h0 = -1, h1 = -1, h2 = -1;
    int rc = 0;
    h0 = {acq_fn}(base_slot, err_mask);
    if (h0 < 0) {{ rc = -1; goto fail_none; }}
    h1 = {acq_fn}(base_slot + 1, err_mask);
    if (h1 < 0) {{ rc = -2; goto fail_h0; }}
    h2 = {acq_fn}(base_slot + 2, err_mask);
    if (h2 < 0) {{ rc = -3; goto fail_h1; }}
    rc = (h0 + h1 * 3 + h2 * 7) ^ (extra & 0xff);
    if (rc < 0) rc = -rc;
    {rel_fn}(h2);
fail_h1:
    {rel_fn}(h1);
fail_h0:
    {rel_fn}(h0);
fail_none:
    return rc;
}}
"""
        items.append(_make_item(
            bid, "goto_cfg_and_boundaries", fn, ref_code,
            extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
            callee_role_hints={
                acq_fn: "acquires resource handle for slot/flags or <0 on failure",
                rel_fn: "releases acquired resource handle during unwind",
            },
        ))

    return items


# =============================================================================
# Family 7: Large Realistic Firmware Handlers (3,000–12,000+ chars aarch64 Ghidra!)
# =============================================================================

def _make_large_protocol_handler(
    bid: str,
    fn: str,
    *,
    is_eval: bool,
    op_fn: str,
    io_fn: str,
    cmd_base: int,
    seed_salt: int,
    tag_base: int,
    variant: int,
) -> dict[str, Any]:
    """Generate a substantial ~150-line firmware dispatcher/parser/state-machine that compiles to
    4,000–11,000 chars of authentic `aarch64` Ghidra pseudo-C with switches, loops, stack structs,
    strided descriptor tables, unsigned range checks, and opaque `sub_0010XXXX` calls.
    """
    extra_deps = f"""
extern int {op_fn}(int fd, uint32_t req, void *arg);
extern uint32_t {io_fn}(const uint8_t *buf, int len, uint32_t state);
"""
    mock_impl = f"""
int {op_fn}(int fd, uint32_t req, void *arg) {{
    uint8_t *p = (uint8_t *)arg;
    if (!p) return -1;
    uint32_t v0 = (uint32_t)p[0] + ((uint32_t)p[1] << 8) + (req & 0xffU);
    uint32_t v1 = (v0 * 13U + (uint32_t)(fd & 0xff)) ^ (req >> 16);
    uint64_t v2 = ((uint64_t)v0 << 12) ^ (uint64_t)v1 ^ {seed_salt}U;
    memcpy(p + 8, &v0, sizeof(v0));
    memcpy(p + 24, &v1, sizeof(v1));
    memcpy(p + 48, &v2, sizeof(v2));
    __rosetta_trace_record({tag_base}U, (uint64_t)(uint32_t)fd, (uint64_t)req, (uint64_t)(v0 & 0xffffU));
    return (fd < 0) ? -1 : (int)(v1 & 0xffU);
}}
uint32_t {io_fn}(const uint8_t *buf, int len, uint32_t state) {{
    uint32_t h = state ^ {seed_salt}U;
    if (buf && len > 0) {{
        for (int i = 0; i < len; i++) {{
            h = ((h << 5) - h) ^ (uint32_t)buf[i];
        }}
    }}
    __rosetta_trace_record({tag_base + 16}U, (uint64_t)(len > 0 ? len : 0), (uint64_t)state, (uint64_t)h);
    return h;
}}
"""
    m0 = (cmd_base + 0x01) & 0xffffffff
    m1 = (cmd_base + 0x02) & 0xffffffff
    m2 = (cmd_base + 0x03) & 0xffffffff
    m3 = (cmd_base + 0x04) & 0xffffffff
    m4 = (cmd_base + 0x05) & 0xffffffff
    k1 = ((variant * 19 + 7) & 0xff)
    k2 = ((variant * 37 + 13) & 0xff)
    k3 = ((variant * 53 + 29) & 0xff)
    k4 = ((variant * 71 + 41) & 0xff)
    k5 = ((variant * 89 + 59) & 0xff)
    rot_s = (variant % 5) + 1

    ref_code = f"""
int {fn}(int fd, const uint8_t *pkt, int pkt_len, uint8_t *resp, int resp_cap) {{
    if (!pkt || !resp || pkt_len < 4 || resp_cap < 32) return -1;
    uint8_t ctl_buf[96];
    memset(ctl_buf, 0, sizeof(ctl_buf));
    int init_cp = pkt_len < 32 ? pkt_len : 32;
    memcpy(ctl_buf, pkt, (size_t)init_cp);

    uint64_t ring_pairs[16];
    memset(ring_pairs, 0, sizeof(ring_pairs));
    uint32_t state = {seed_salt}U ^ ((uint32_t)pkt[0] << 16) ^ (uint32_t)pkt_len;
    int out_pos = 0;
    int err_cnt = 0;
    int active_slots = 0;
    unsigned int mode = (unsigned int)(pkt[1] & 7U);

    /* Stage 1: Parse variable-length command TLVs from pkt[2..pkt_len) */
    int pos = 2;
    int max_ops = 10;
    while (pos + 2 <= pkt_len && max_ops-- > 0) {{
        uint8_t op = pkt[pos] & 0x0fU;
        uint8_t dlen = pkt[pos + 1];
        pos += 2;
        if (pos + (int)dlen > pkt_len) {{
            dlen = (uint8_t)(pkt_len - pos);
        }}
        const uint8_t *pay = pkt + pos;

        switch (op) {{
            case 0: {{
                /* Capability & device query via ioctl-style stack struct */
                if (dlen > 0) {{
                    int c = dlen < 16 ? (int)dlen : 16;
                    memcpy(ctl_buf, pay, (size_t)c);
                }}
                int r0 = {op_fn}(fd, {m0}U, ctl_buf);
                if (r0 < 0) {{ err_cnt++; break; }}
                uint32_t caps_lo = 0, caps_hi = 0;
                uint64_t dev_tag = 0;
                memcpy(&caps_lo, ctl_buf + 8, sizeof(caps_lo));
                memcpy(&caps_hi, ctl_buf + 24, sizeof(caps_hi));
                memcpy(&dev_tag, ctl_buf + 48, sizeof(dev_tag));
                state ^= (caps_lo + (caps_hi << {rot_s})) ^ (uint32_t)(dev_tag & 0xffffU);
                if (out_pos + 4 <= resp_cap) {{
                    resp[out_pos++] = (uint8_t)(caps_lo & 0xffU);
                    resp[out_pos++] = (uint8_t)((caps_lo >> 8) & 0xffU);
                    resp[out_pos++] = (uint8_t)(caps_hi & 0xffU);
                    resp[out_pos++] = (uint8_t)(dev_tag & 0xffU);
                }}
                break;
            }}
            case 1: {{
                /* Register 16-byte buffer-pair descriptor (handle, length) */
                if (active_slots < 8) {{
                    uint64_t h = (uint64_t)(state ^ {k1}U) + (uint64_t)(dlen * 3U);
                    uint64_t l = (uint64_t)(dlen > 0 ? pay[0] : 16U) + 16U;
                    ring_pairs[(size_t)active_slots * 2U] = h;
                    ring_pairs[(size_t)active_slots * 2U + 1U] = l;
                    active_slots++;
                    state = (state * 31U) ^ (uint32_t)(h + l);
                }} else {{
                    err_cnt++;
                }}
                break;
            }}
            case 2: {{
                /* Checksum & validate payload segment via external helper */
                uint32_t ck = {io_fn}(pay, (int)dlen, state ^ {k2}U);
                state = ((state << 3) | (state >> 29)) ^ ck;
                if (out_pos + 2 <= resp_cap) {{
                    resp[out_pos++] = (uint8_t)(ck & 0xffU);
                    resp[out_pos++] = (uint8_t)((ck >> 8) & 0xffU);
                }}
                break;
            }}
            case 3: {{
                /* Bitmask flag accumulator with unsigned range gate */
                uint32_t flags = (dlen >= 2) ? ((uint32_t)pay[0] | ((uint32_t)pay[1] << 8)) : (uint32_t)dlen;
                int score = 0;
                if (flags & 0x0001U) score += 11;
                if (flags & 0x0004U) score += 19;
                if (flags & 0x0010U) score += 23;
                if (flags & 0x0080U) score += 37;
                if (flags & 0x0400U) score += 53;
                if (flags & 0x1000U) score += 71;
                if ((unsigned int)(mode - 1U) < 2U) {{
                    score = (score * 3) ^ {k3};
                }} else if ((unsigned int)(mode - 3U) < 3U) {{
                    score = (score + 17) ^ {k4};
                }}
                state += (uint32_t)score;
                break;
            }}
            case 4: {{
                /* Unaligned XOR-fold copy into ctl_buf + ioctl commit */
                uint8_t scratch[32];
                int c = dlen < 32 ? (int)dlen : 32;
                for (int i = 0; i < c; i++) {{
                    scratch[i] = (uint8_t)(pay[i] ^ (uint8_t)((i * 7 + {k2}) & 0xff));
                }}
                if (c > 0) memcpy(ctl_buf + 16, scratch, (size_t)c);
                int r4 = {op_fn}(fd, {m1}U, ctl_buf);
                if (r4 < 0) err_cnt++;
                else state ^= (uint32_t)r4 * 17U;
                break;
            }}
            case 5: {{
                /* Multi-pass histogram & run-length summary over payload */
                uint8_t hist[16];
                memset(hist, 0, sizeof(hist));
                for (int i = 0; i < (int)dlen; i++) {{
                    hist[pay[i] & 0x0fU]++;
                }}
                uint32_t best = 0;
                uint32_t best_idx = 0;
                for (int b = 0; b < 16; b++) {{
                    if (hist[b] > best) {{
                        best = hist[b];
                        best_idx = (uint32_t)b;
                    }}
                }}
                state ^= (best << 8) | best_idx;
                if (out_pos < resp_cap) resp[out_pos++] = (uint8_t)((best << 4) | best_idx);
                break;
            }}
            case 6: {{
                /* Conditional stream control ioctl (mode 1 or 2) */
                if ((unsigned int)(mode - 1U) < 2U) {{
                    ctl_buf[0] = (uint8_t)mode;
                    int r6 = {op_fn}(fd, {m2}U, ctl_buf);
                    if (r6 < 0) err_cnt++;
                    else state += (uint32_t)r6;
                }} else {{
                    state ^= {k5}U;
                }}
                break;
            }}
            case 7: {{
                /* Sliding 4-byte window delta encoder */
                int acc = 0;
                for (int i = 1; i < (int)dlen; i++) {{
                    int diff = (int)pay[i] - (int)pay[i - 1];
                    if (diff < 0) diff = -diff;
                    acc += diff;
                    if (out_pos < resp_cap && (i & 1) == 0) {{
                        resp[out_pos++] = (uint8_t)(diff & 0xff);
                    }}
                }}
                state ^= (uint32_t)acc * 11U;
                break;
            }}
            case 8: {{
                /* Pairwise ring table verification and ioctl sync */
                for (int s = 0; s < active_slots; s++) {{
                    uint64_t sh = ring_pairs[(size_t)s * 2U];
                    uint64_t sl = ring_pairs[(size_t)s * 2U + 1U];
                    state ^= (uint32_t)((sh ^ (sl << 2)) & 0xffffffffU);
                }}
                int r8 = {op_fn}(fd, {m3}U, ctl_buf);
                if (r8 < 0) err_cnt++;
                else state += (uint32_t)r8;
                break;
            }}
            case 9: {{
                /* Byte-swapped 16-bit header extraction & range clamping */
                for (int i = 0; i + 1 < (int)dlen; i += 2) {{
                    uint16_t be = (uint16_t)(((uint16_t)pay[i] << 8) | (uint16_t)pay[i + 1]);
                    if (be > 0x0400U) be = (uint16_t)(be ^ 0x03ffU);
                    state = (state + be) ^ {k1}U;
                }}
                break;
            }}
            default: {{
                /* Fallback parity & rolling CRC step */
                uint32_t mix = {k4}U + (uint32_t)op * 29U;
                for (int i = 0; i < (int)dlen; i++) {{
                    mix = (mix * 17U) ^ (uint32_t)pay[i];
                }}
                state ^= mix;
                break;
            }}
        }}
        pos += (int)dlen;
    }}

    /* Stage 2: Finalize active strided ring pairs & write summary trailer */
    if ((unsigned int)(mode - 1U) < 2U && active_slots > 0) {{
        int r_end = {op_fn}(fd, {m4}U, ctl_buf);
        if (r_end < 0) err_cnt++;
        for (int s = 0; s < active_slots; s++) {{
            uint64_t sh = ring_pairs[(size_t)s * 2U];
            uint64_t sl = ring_pairs[(size_t)s * 2U + 1U];
            state += (uint32_t)((sh + sl) & 0xffffU);
        }}
    }}
    uint32_t final_ck = {io_fn}(resp, out_pos, state);
    if (out_pos + 4 <= resp_cap) {{
        resp[out_pos++] = (uint8_t)(final_ck & 0xffU);
        resp[out_pos++] = (uint8_t)((final_ck >> 8) & 0xffU);
        resp[out_pos++] = (uint8_t)(err_cnt & 0xff);
        resp[out_pos++] = (uint8_t)(active_slots & 0xff);
    }}
    return (int)((final_ck ^ (uint32_t)out_pos ^ (uint32_t)(err_cnt << 12)) & 0x7fffffffU);
}}
"""
    return _make_item(
        bid, "large_firmware_handlers", fn, ref_code,
        extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
        stack_protector=(variant % 2 == 0),
        callee_role_hints={
            op_fn: "ioctl-style device command over 96-byte stack control struct",
            io_fn: "computes rolling 32-bit digest over buffer slice and state",
        },
        tags=["large_firmware_handlers", "aarch64_large", "firmware_v9"],
    )


def _make_large_frame_decoder(
    bid: str,
    fn: str,
    *,
    is_eval: bool,
    helper_fn: str,
    seed_salt: int,
    tag_base: int,
    variant: int,
) -> dict[str, Any]:
    """Second distinct large firmware architecture: multi-stage compressed sensor/video/CAN
    frame decoder with bit-reader, RLE/delta bands, 8-byte aligned copy + goto tail, dynamic
    table sizing, and CRC trailer (compiles to 4,500–10,000 chars on aarch64 -O2!).
    """
    extra_deps = f"extern int {helper_fn}(int band_id, const uint8_t *band, int band_len);"
    mock_impl = f"""
int {helper_fn}(int band_id, const uint8_t *band, int band_len) {{
    uint32_t h = {seed_salt}U ^ (uint32_t)(band_id * 131);
    if (band && band_len > 0) {{
        for (int i = 0; i < band_len; i++) h = (h * 31U) ^ (uint32_t)band[i];
    }}
    __rosetta_trace_record({tag_base}U, (uint64_t)(uint32_t)band_id, (uint64_t)(band_len > 0 ? band_len : 0), (uint64_t)(h & 0xffffU));
    return (int)(h & 0x7fffU);
}}
"""
    s1 = (variant * 11 + 3) & 0xff
    s2 = (variant * 23 + 9) & 0xff
    s3 = (variant * 41 + 15) & 0xff

    ref_code = f"""
int {fn}(const uint8_t *src, int src_len, uint8_t *dst, int dst_cap, int cfg_flags) {{
    if (!src || !dst || src_len < 6 || dst_cap < 32) return -1;
    uint8_t magic = src[0];
    uint8_t n_bands = (uint8_t)((src[1] & 3U) + 1U);
    uint16_t declared = (uint16_t)(((uint16_t)src[2] << 8) | (uint16_t)src[3]);
    int limit = (declared > 0 && (int)declared <= src_len) ? (int)declared : src_len;
    int pos = 4;
    int out_pos = 0;
    uint32_t total_score = {seed_salt}U ^ (uint32_t)magic;

    uint8_t work[64];
    memset(work, 0, sizeof(work));

    for (int band = 0; band < (int)n_bands && pos < limit; band++) {{
        uint8_t btype = src[pos++] & 3U;
        if (pos >= limit) break;
        int blen = (int)(src[pos++] & 0x3fU);
        if (pos + blen > limit) blen = limit - pos;
        if (blen <= 0) continue;
        const uint8_t *bptr = src + pos;
        int w_len = 0;

        if (btype == 0U) {{
            /* Band type 0: Unaligned prefix + 8-byte word copy + tail fallthrough */
            int rem = blen < 64 ? blen : 64;
            const uint8_t *s = bptr;
            uint8_t *d = work;
            if (((uintptr_t)s & 7U) == 0U) goto b0_words;
            while (rem > 0 && (((uintptr_t)s & 7U) != 0U)) {{
                *d++ = (uint8_t)(*s++ ^ {s1}U);
                rem--;
            }}
            if (rem < 8) goto b0_tail;
        b0_words:
            while (rem >= 8) {{
                uint64_t w;
                memcpy(&w, s, 8);
                w ^= 0x{s1:02x}{s1:02x}{s1:02x}{s1:02x}{s1:02x}{s1:02x}{s1:02x}{s1:02x}ULL;
                memcpy(d, &w, 8);
                s += 8; d += 8; rem -= 8;
            }}
        b0_tail:
            while (rem > 0) {{
                *d++ = (uint8_t)(*s++ ^ {s1}U);
                rem--;
            }}
            w_len = (int)(d - work);
        }} else if (btype == 1U) {{
            /* Band type 1: Run-length expansion into work[64] */
            int i = 0;
            while (i + 1 < blen && w_len < 64) {{
                int run = (int)(bptr[i] & 7U) + 1;
                uint8_t val = (uint8_t)(bptr[i + 1] ^ {s2}U);
                for (int r = 0; r < run && w_len < 64; r++) {{
                    work[w_len++] = val;
                }}
                i += 2;
            }}
            if (i < blen && w_len < 64) {{
                work[w_len++] = bptr[i];
            }}
        }} else if (btype == 2U) {{
            /* Band type 2: Differential DPCM reconstruction + saturation */
            int prev = (int)(bptr[0] ^ {s3}U);
            work[w_len++] = (uint8_t)(prev & 0xff);
            for (int i = 1; i < blen && w_len < 64; i++) {{
                int d8 = (int)(int8_t)bptr[i];
                prev += d8;
                if (prev < 0) prev = 0;
                if (prev > 255) prev = 255;
                work[w_len++] = (uint8_t)prev;
            }}
        }} else {{
            /* Band type 3: 4-bit nibble unpacker with optional inversion */
            int inv = (cfg_flags & 2) ? 0x0f : 0x00;
            for (int i = 0; i < blen && w_len + 2 <= 64; i++) {{
                uint8_t lo = (uint8_t)((bptr[i] & 0x0fU) ^ inv);
                uint8_t hi = (uint8_t)(((bptr[i] >> 4) & 0x0fU) ^ inv);
                work[w_len++] = (uint8_t)((lo << 4) | lo);
                work[w_len++] = (uint8_t)((hi << 4) | hi);
            }}
        }}

        /* Optional 3-tap smoothing filter if cfg_flags bit 0 set */
        if ((cfg_flags & 1) && w_len >= 3) {{
            uint8_t prev = work[0];
            for (int k = 1; k + 1 < w_len; k++) {{
                uint8_t cur = work[k];
                work[k] = (uint8_t)(((int)prev + (int)cur * 2 + (int)work[k + 1]) >> 2);
                prev = cur;
            }}
        }}

        int bh = {helper_fn}(band, work, w_len);
        total_score = (total_score * 17U) ^ (uint32_t)bh ^ (uint32_t)w_len;

        int cp = (out_pos + w_len <= dst_cap) ? w_len : (dst_cap - out_pos);
        if (cp > 0) {{
            memcpy(dst + out_pos, work, (size_t)cp);
            out_pos += cp;
        }}
        pos += blen;
    }}

    /* Tail residual bytes beyond last band */
    int tail = limit - pos;
    if (tail > 0) {{
        uint32_t t_acc = 0;
        for (int i = 0; i < tail; i++) {{
            uint8_t b = src[pos + i];
            t_acc = (t_acc * 9U) ^ b;
            if (out_pos < dst_cap) dst[out_pos++] = b;
        }}
        total_score ^= t_acc;
    }}

    return (int)((total_score + (uint32_t)out_pos) & 0x7fffffffU);
}}
"""
    return _make_item(
        bid, "large_firmware_handlers", fn, ref_code,
        extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
        stack_protector=(variant % 2 == 1),
        callee_role_hints={helper_fn: "validates/commits decoded band data and returns band digest"},
        tags=["large_firmware_handlers", "frame_decoder", "aarch64_large", "firmware_v9"],
    )


def _gen_family7_large_handlers(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not is_eval:
        proto_specs = [
            ("fw7_lg_cangw_a", "dispatch_cangw_rules", "sub_00106010", "sub_00106080", 0xc0584300, 0x13579bdf, 0x801, 1),
            ("fw7_lg_v4l2_a", "run_v4l2_session_fsm", "sub_00106110", "sub_00106180", 0xc0585600, 0x2468ace0, 0x802, 2),
            ("fw7_lg_i2c_a", "exec_i2c_script_batch", "sub_00106210", "sub_00106280", 0xc0200700, 0x369cf012, 0x803, 3),
            ("fw7_lg_cbmem_a", "walk_cbmem_tlv_table", "sub_00106310", "sub_00106380", 0x80406300, 0x48be2468, 0x804, 4),
            ("fw7_lg_j1939_a", "handle_j1939_tp_fsm", "sub_00106410", "sub_00106480", 0xc0606a00, 0x5a012345, 0x805, 5),
            ("fw7_lg_isotp_a", "route_isotp_pdu_fsm", "sub_00106510", "sub_00106580", 0xc0307300, 0x6c123456, 0x806, 6),
            ("fw7_lg_gpio_a", "interp_gpio_pwm_cmds", "sub_00106610", "sub_00106680", 0xc048b400, 0x7e234567, 0x807, 7),
            ("fw7_lg_diag_a", "serialize_diag_ring", "sub_00106710", "sub_00106780", 0xc0507400, 0x8f345678, 0x808, 8),
            ("fw7_lg_spi_a", "run_spi_flash_cmds", "sub_00106810", "sub_00106880", 0x40206b00, 0x91456789, 0x809, 9),
            ("fw7_lg_net_a", "process_rtnet_msgs", "sub_00106910", "sub_00106980", 0xc0786e00, 0xa256789a, 0x80a, 10),
        ]
        dec_specs = [
            ("fw7_lg_ov511_a", "unpack_ov511_bands", "sub_00107010", 0x11223344, 0x841, 1),
            ("fw7_lg_ov518_a", "unpack_ov518_bands", "sub_00107110", 0x22334455, 0x842, 2),
            ("fw7_lg_tm6k_a", "decode_tm6k_stream", "sub_00107210", 0x33445566, 0x843, 3),
            ("fw7_lg_lidar_a", "decode_lidar_scan", "sub_00107310", 0x44556677, 0x844, 4),
            ("fw7_lg_radar_a", "unpack_radar_cubes", "sub_00107410", 0x55667788, 0x845, 5),
            ("fw7_lg_imu_a", "decode_imu_burst", "sub_00107510", 0x66778899, 0x846, 6),
            ("fw7_lg_bms_a", "unpack_bms_telemetry", "sub_00107610", 0x778899aa, 0x847, 7),
            ("fw7_lg_ota_a", "decode_ota_delta_blk", "sub_00107710", 0x8899aabb, 0x848, 8),
        ]
    else:
        proto_specs = [
            ("fw7_ev_lg_v4l2", "drive_v4l2_capture_fsm", "sub_0010d010", "sub_0010d080", 0xc0585610, 0x31415926, 0x891, 11),
            ("fw7_ev_lg_cangw", "exec_cangw_rule_engine", "sub_0010d110", "sub_0010d180", 0xc0404320, 0x27182818, 0x892, 12),
            ("fw7_ev_lg_i2c", "run_i2c_bus_controller", "sub_0010d210", "sub_0010d280", 0xc0200730, 0x16180339, 0x893, 13),
            ("fw7_ev_lg_j1939", "step_j1939_transport", "sub_0010d310", "sub_0010d380", 0xc0606a40, 0x14142135, 0x894, 14),
        ]
        dec_specs = [
            ("fw7_ev_lg_ov518", "decode_ov518_payload", "sub_0010d410", 0x99aabbcc, 0x8b1, 11),
            ("fw7_ev_lg_cbmem", "decode_cbmem_sections", "sub_0010d510", 0xaabbccdd, 0x8b2, 12),
            ("fw7_ev_lg_cam", "unpack_camera_tiles", "sub_0010d610", 0xbbccddee, 0x8b3, 13),
            ("fw7_ev_lg_canfd", "decode_canfd_bundle", "sub_0010d710", 0xccddeeff, 0x8b4, 14),
        ]

    for bid, fn, op_fn, io_fn, cmd_b, salt, tag_b, var in proto_specs:
        items.append(_make_large_protocol_handler(
            bid, fn, is_eval=is_eval, op_fn=op_fn, io_fn=io_fn,
            cmd_base=cmd_b, seed_salt=salt, tag_base=tag_b, variant=var,
        ))
    for bid, fn, h_fn, salt, tag_b, var in dec_specs:
        items.append(_make_large_frame_decoder(
            bid, fn, is_eval=is_eval, helper_fn=h_fn,
            seed_salt=salt, tag_base=tag_b, variant=var,
        ))
    return items


# =============================================================================
# Family 8: Bitmask/Canary Clean Wins + Firmware Crash-Parity Tasks
# =============================================================================

def _gen_family8_bitmask_canary_cp(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 8A: Bitmask capability string builders (decode_tm6000 win) & stack-canary hex digest formatters (cbmem win)
    if not is_eval:
        cap_specs = [
            ("fw8_caps_v4l2", "format_v4l2_caps", ["CAPTURE ", "OUTPUT ", "OVERLAY ", "VBI ", "TUNER ", "AUDIO ", "READWRITE ", "STREAMING ", "MPLANE ", "DEVICE_CAPS "]),
            ("fw8_caps_can", "format_can_ctrl_flags", ["LOOPBACK ", "LISTEN ", "TRIPLE ", "ONE_SHOT ", "BERR ", "FD ", "PRESUME_ACK ", "FD_NON_ISO ", "CC_LEN8 ", "TDC_AUTO "]),
            ("fw8_caps_i2c", "format_i2c_funcs", ["I2C ", "10BIT ", "MANGLE ", "PEC ", "NOSTART ", "SLAVE ", "SMBUS_QUICK ", "SMBUS_BYTE ", "SMBUS_WORD ", "SMBUS_BLOCK "]),
        ]
    else:
        cap_specs = [
            ("fw8_ev_caps_dev", "format_dev_caps_mask", ["DMA_SG ", "MMAP ", "USERPTR ", "DMABUF ", "ASYNC ", "SYNC_FENCE ", "ZERO_COPY ", "MULTI_CH ", "HW_CRC ", "EXT_CAPS "]),
        ]

    for bid, fn, labels in cap_specs:
        bit_checks = "\n".join(
            f'    if ((flags & (1U << {i * 2})) != 0U) {{ size_t l = strlen("{lbl}"); if (pos + l < (size_t)out_cap) {{ memcpy(out + pos, "{lbl}", l); pos += l; }} }}'
            for i, lbl in enumerate(labels)
        )
        ref_code = f"""
int {fn}(uint32_t flags, char *out, int out_cap) {{
    if (!out || out_cap <= 1) return -1;
    size_t pos = 0;
    out[0] = '\\0';
{bit_checks}
    out[pos] = '\\0';
    return (int)pos;
}}
"""
        items.append(_make_item(
            bid, "bitmask_canary_and_crash_parity", fn, ref_code,
            is_eval=is_eval, stack_protector=True,
        ))

    # 8B: Stack-canary hex-digest formatters + 64-bit safe sizing (cbmem / v4l2grab wins)
    if not is_eval:
        hex_specs = [
            ("fw8_hex_tcpa", "format_tcpa_digest", 20),
            ("fw8_hex_sha256", "format_sha256_entry", 32),
            ("fw8_hex_canid", "format_can_digest_line", 16),
        ]
    else:
        hex_specs = [
            ("fw8_ev_hex_tpm", "format_tpm_log_hex", 24),
        ]

    for bid, fn, max_d in hex_specs:
        ref_code = f"""
int {fn}(uint32_t pcr_idx, const uint8_t *digest, int digest_len, char *line_out, int line_cap) {{
    if (!digest || !line_out || line_cap < 16) return -1;
    char hexbuf[128];
    memset(hexbuf, 0, sizeof(hexbuf));
    int n = digest_len;
    if (n < 0) n = 0;
    if (n > {max_d}) n = {max_d};
    for (int i = 0; i < n; i++) {{
        sprintf(hexbuf + i * 2, "%02x", (unsigned int)digest[i]);
    }}
    int written = snprintf(line_out, (size_t)line_cap, "%u %s %d\\n", pcr_idx, hexbuf, n);
    return written < 0 ? -2 : written;
}}
"""
        items.append(_make_item(
            bid, "bitmask_canary_and_crash_parity", fn, ref_code,
            is_eval=is_eval, stack_protector=True,
        ))

    # 8C: Firmware Crash-Parity tasks (deliberate unguarded OOB / div-by-zero bugs with verified crash inputs!)
    if not is_eval:
        cp_specs = [
            # (bid, fn, code, crash_args_list)
            (
                "fw8_cp_oob_hdr",
                "read_tlv_unchecked_off",
                """
int read_tlv_unchecked_off(const uint8_t *pkt, int n, int hdr_off) {
    if (!pkt || n <= 0) return -1;
    /* Deliberate CWE-125: trusts hdr_off without checking against n */
    int acc = 0;
    for (int i = 0; i < 4; i++) {
        acc = (acc << 4) ^ (int)pkt[hdr_off + i];
    }
    return acc;
}
""",
                [[[1, 2, 3, 4], 4, 20], [[5, 6], 2, 16]],
            ),
            (
                "fw8_cp_stack_ovf",
                "copy_can_label_unchecked",
                """
int copy_can_label_unchecked(const uint8_t *src, int len) {
    if (!src || len <= 0) return 0;
    uint8_t local_buf[16];
    /* Deliberate CWE-787: copies len bytes into fixed 16-byte stack buffer */
    for (int i = 0; i < len; i++) {
        local_buf[i] = (uint8_t)(src[i] ^ 0x33U);
    }
    int sum = 0;
    for (int i = 0; i < 16 && i < len; i++) sum += local_buf[i];
    return sum;
}
""",
                [[[1] * 32, 32], [[2] * 24, 24]],
            ),
            (
                "fw8_cp_divzero",
                "scale_frame_rate_div",
                """
int scale_frame_rate_div(int num, int den, int boost) {
    /* Deliberate CWE-369: divides by den without zero guard */
    int q = (num * 100) / den;
    return q + boost;
}
""",
                [[120, 0, 5], [-40, 0, 1]],
            ),
            (
                "fw8_cp_idx_oob",
                "lookup_pin_table_oob",
                """
int lookup_pin_table_oob(const int *pins, int n, int bank, int idx) {
    if (!pins || n <= 0) return -1;
    /* Deliberate CWE-125: computes bank*8 + idx without bounds check against n */
    int pos = bank * 8 + idx;
    return pins[pos] ^ (bank + idx);
}
""",
                [[[10, 20, 30, 40], 4, 3, 2], [[1, 2], 2, 2, 5]],
            ),
            (
                "fw8_cp_tail_oob",
                "ov_tail_read_offbyone",
                """
int ov_tail_read_offbyone(const uint8_t *buf, int n, int offset) {
    if (!buf || n <= 0) return 0;
    /* Deliberate CWE-125 (ov518 pattern): reads buf[offset] even when offset == n! */
    if (offset > n) return 0;
    if (offset < n - 1) return (int)buf[offset] + (int)buf[offset + 1];
    return (int)buf[offset];
}
""",
                [[[7, 8, 9, 10], 4, 4], [[1, 2], 2, 2]],
            ),
            (
                "fw8_cp_stride_oob",
                "sum_desc_unchecked_cnt",
                """
int sum_desc_unchecked_cnt(const int *arr, int n, int req_entries) {
    if (!arr || n <= 0) return 0;
    /* Deliberate CWE-125: iterates req_entries*2 without clamping to n */
    int s = 0;
    for (int i = 0; i < req_entries; i++) {
        s += arr[i * 2] + arr[i * 2 + 1];
    }
    return s;
}
""",
                [[[1, 2, 3, 4], 4, 8], [[5, 6], 2, 6]],
            ),
        ]
    else:
        cp_specs = [
            (
                "fw8_ev_cp_oob",
                "read_sensor_slot_oob",
                """
int read_sensor_slot_oob(const uint8_t *buf, int n, int slot) {
    if (!buf || n <= 0) return -1;
    /* Deliberate CWE-125: unchecked slot*4 index */
    int off = slot * 4;
    return (int)buf[off] + ((int)buf[off + 1] << 8);
}
""",
                [[[1, 2, 3, 4], 4, 5], [[9, 8], 2, 4]],
            ),
            (
                "fw8_ev_cp_div",
                "calc_baud_divisor",
                """
int calc_baud_divisor(int clk_khz, int baud_div, int trim) {
    /* Deliberate CWE-369: unchecked division by baud_div */
    return (clk_khz * 16) / baud_div + trim;
}
""",
                [[48000, 0, 2], [12000, 0, -1]],
            ),
        ]

    for bid, fn, code, c_args in cp_specs:
        items.append(_make_item(
            bid, "bitmask_canary_and_crash_parity", fn, code,
            is_eval=is_eval, stack_protector=False,
            crash_inputs_args=c_args,
            tags=["crash_parity", "firmware_v9"],
        ))

    return items


def get_part_b_train() -> list[dict[str, Any]]:
    return (
        _gen_family5_vla_alloca(is_eval=False)
        + _gen_family6_goto_boundaries(is_eval=False)
        + _gen_family7_large_handlers(is_eval=False)
        + _gen_family8_bitmask_canary_cp(is_eval=False)
    )


def get_part_b_eval() -> list[dict[str, Any]]:
    return (
        _gen_family5_vla_alloca(is_eval=True)
        + _gen_family6_goto_boundaries(is_eval=True)
        + _gen_family7_large_handlers(is_eval=True)
        + _gen_family8_bitmask_canary_cp(is_eval=True)
    )


if __name__ == "__main__":
    tr = get_part_b_train()
    ev = get_part_b_eval()
    print(f"Part B: train={len(tr)}, eval={len(ev)}")

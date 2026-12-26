"""v9 Firmware/Systems C Corpus — Part A (Families 1–4):
1. Opaque `FUN_*` / `sub_0010XXXX` helper callees with call-trace verification (`i2ctransfer` realloc/trim, ioctl, checksum)
2. Contiguous stack-struct aliasing (`auStack_*` + adjacent `local_*` populated by ioctl-style callee, `v4l2_capture`)
3. Strided 16B/24B/32B buffer-pair & descriptor arrays + unsigned range checks (`v4l2grab`)
4. Typed pointer element scaling (`int *`/`uint32_t *`/`uint64_t *` + 1 vs byte offset, `canfdtest`/`cangw`)

Every item is standalone C99/C11, ASan/UBSan-safe, `parse_c_signature`-compatible, and strictly disjoint
between train and eval splits.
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
    tags: list[str] | None = None,
) -> dict[str, Any]:
    return {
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


# =============================================================================
# Family 1: Opaque External Callees (`sub_0010XXXX` -> `FUN_0010XXXX`) + Trace
# =============================================================================

def _gen_family1_opaque_helpers(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 1A: Table-growth realloc helper + whitespace-trimming helper (exact i2ctransfer pattern!)
    if not is_eval:
        specs_1a = [
            ("fw1_i2c_tbl_a", "parse_bus_table", "sub_00101de0", "sub_00101d5c", 7, 8, 32, 0x101),
            ("fw1_i2c_tbl_b", "parse_dev_table", "sub_00102a10", "sub_00102940", 3, 4, 24, 0x102),
            ("fw1_i2c_tbl_c", "parse_node_table", "sub_00103b20", "sub_00103a80", 15, 16, 40, 0x103),
            ("fw1_i2c_tbl_d", "parse_chan_table", "sub_00104c30", "sub_00104b10", 7, 8, 48, 0x104),
            ("fw1_i2c_tbl_e", "parse_slot_table", "sub_00105d40", "sub_00105c00", 3, 4, 32, 0x105),
        ]
    else:
        specs_1a = [
            ("fw1_ev_i2c_tbl", "load_bus_records", "sub_00109de0", "sub_00109d5c", 7, 8, 32, 0x191),
        ]

    for bid, fn, grow_fn, trim_fn, mask, step, stride, tag_base in specs_1a:
        extra_deps = f"""
extern void *{grow_fn}(void *ptr, size_t count);
extern int {trim_fn}(char *s);
"""
        mock_impl = f"""
void *{grow_fn}(void *ptr, size_t count) {{
    size_t bytes = (count + {step}U) * {stride}U;
    __rosetta_trace_record({tag_base}U, (uint64_t)count, (uint64_t)bytes, (uint64_t)(ptr != NULL));
    return realloc(ptr, bytes);
}}
int {trim_fn}(char *s) {{
    if (!s) return 1;
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\\t' || s[n - 1] == '\\n' || s[n - 1] == '\\r')) {{
        s[--n] = '\\0';
    }}
    __rosetta_trace_record({tag_base + 16}U, (uint64_t)n, (uint64_t)(n + 1U), (uint64_t)(n > 0 ? (unsigned char)s[0] : 0U));
    return (int)(n + 1U);
}}
"""
        ref_code = f"""
int {fn}(const char *line_a, const char *line_b, int count_in) {{
    if (!line_a || !line_b) return -1;
    int count = count_in < 0 ? 0 : (count_in & 31);
    void *table = calloc({step}U, {stride}U);
    if (!table) return -2;
    char buf_a[96];
    char buf_b[96];
    size_t la = strlen(line_a);
    size_t lb = strlen(line_b);
    if (la >= sizeof(buf_a)) la = sizeof(buf_a) - 1;
    if (lb >= sizeof(buf_b)) lb = sizeof(buf_b) - 1;
    memcpy(buf_a, line_a, la);
    buf_a[la] = '\\0';
    memcpy(buf_b, line_b, lb);
    buf_b[lb] = '\\0';

    int total = 0;
    for (int iter = 0; iter < 3; iter++) {{
        int next_cnt = count + 1;
        if ((next_cnt & {mask}) == 0) {{
            void *grown = {grow_fn}(table, (size_t)next_cnt);
            if (!grown) {{
                free(table);
                return -3;
            }}
            table = grown;
        }}
        int sz_a = {trim_fn}(buf_a);
        int sz_b = {trim_fn}(buf_b);
        char *packed = (char *)malloc((size_t)(sz_a + sz_b));
        if (!packed) {{
            free(table);
            return -4;
        }}
        strcpy(packed, buf_a);
        strcpy(packed + sz_a, buf_b);
        total += (int)(unsigned char)packed[0] + (int)(unsigned char)packed[sz_a] + sz_a + sz_b;
        free(packed);
        count = next_cnt;
    }}
    free(table);
    return total + count;
}}
"""
        items.append(_make_item(
            bid, "opaque_fun_helpers", fn, ref_code,
            extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
            stack_protector=True,
            callee_role_hints={
                grow_fn: f"grows table via realloc(ptr, (count + {step}) * {stride})",
                trim_fn: "trims trailing whitespace in-place and returns trimmed_len + 1 (including NUL)",
            },
        ))

    # 1B: Checksum + framing + error-status helpers
    if not is_eval:
        specs_1b = [
            ("fw1_cksum_a", "verify_frame_cksum", "sub_00100ec0", "sub_00100f10", 0x9e3779b9, 0x201),
            ("fw1_cksum_b", "digest_can_payload", "sub_00101420", "sub_00101490", 0x85ebca6b, 0x202),
            ("fw1_cksum_c", "validate_spi_packet", "sub_00101840", "sub_001018b0", 0xc2b2ae35, 0x203),
            ("fw1_cksum_d", "seal_uart_record", "sub_00102120", "sub_00102190", 0x27d4eb2f, 0x204),
            ("fw1_cksum_e", "audit_nvram_chunk", "sub_00102540", "sub_001025b0", 0x165667b1, 0x205),
            ("fw1_cksum_f", "check_j1939_block", "sub_00102960", "sub_001029d0", 0x45d9f3b, 0x206),
        ]
    else:
        specs_1b = [
            ("fw1_ev_cksum", "verify_fw_segment", "sub_00108ec0", "sub_00108f40", 0x6b43a9b5, 0x291),
        ]

    for bid, fn, cksum_fn, notify_fn, poly, tag_base in specs_1b:
        extra_deps = f"""
extern uint32_t {cksum_fn}(const uint8_t *data, int len, uint32_t seed);
extern int {notify_fn}(int channel, uint32_t digest, int flags);
"""
        mock_impl = f"""
uint32_t {cksum_fn}(const uint8_t *data, int len, uint32_t seed) {{
    uint32_t h = seed ^ {poly}U;
    if (data && len > 0) {{
        for (int i = 0; i < len; i++) {{
            h = (h * 33U) ^ (uint32_t)data[i];
        }}
    }}
    __rosetta_trace_record({tag_base}U, (uint64_t)(len > 0 ? len : 0), (uint64_t)seed, (uint64_t)h);
    return h;
}}
int {notify_fn}(int channel, uint32_t digest, int flags) {{
    int rc = (int)((digest ^ (uint32_t)(channel * 17 + flags)) & 0x7fffU);
    __rosetta_trace_record({tag_base + 16}U, (uint64_t)(uint32_t)channel, (uint64_t)digest, (uint64_t)(uint32_t)flags);
    return rc;
}}
"""
        ref_code = f"""
int {fn}(const uint8_t *buf, int len, int channel, int skip_hdr) {{
    if (!buf || len <= 0) return -1;
    int off = (skip_hdr > 0 && skip_hdr < len) ? skip_hdr : 0;
    int body_len = len - off;
    uint32_t seed = (uint32_t)(channel & 0xff) | ((uint32_t)off << 8);
    uint32_t c1 = {cksum_fn}(buf + off, body_len, seed);
    uint32_t c2 = 0;
    if (body_len >= 4) {{
        c2 = {cksum_fn}(buf + off, body_len / 2, c1 ^ 0x5a5aU);
    }}
    int status = {notify_fn}(channel, c1 ^ c2, (body_len & 0xf) | (off ? 0x10 : 0));
    return status + (int)((c1 + c2) & 0x3ffU);
}}
"""
        items.append(_make_item(
            bid, "opaque_fun_helpers", fn, ref_code,
            extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
            callee_role_hints={
                cksum_fn: "computes 32-bit rolling checksum over (data, len, seed)",
                notify_fn: "reports channel digest and flags, returning status code",
            },
        ))

    # 1C: Multi-step device transaction helper chain (open/config/commit/release)
    if not is_eval:
        specs_1c = [
            ("fw1_tx_a", "run_sensor_tx", "sub_00103110", "sub_00103180", "sub_001031f0", 0x301),
            ("fw1_tx_b", "run_codec_tx", "sub_00103310", "sub_00103380", "sub_001033f0", 0x302),
            ("fw1_tx_c", "run_pmic_tx", "sub_00103510", "sub_00103580", "sub_001035f0", 0x303),
            ("fw1_tx_d", "run_can_tx", "sub_00103710", "sub_00103780", "sub_001037f0", 0x304),
            ("fw1_tx_e", "run_pwm_tx", "sub_00103910", "sub_00103980", "sub_001039f0", 0x305),
        ]
    else:
        specs_1c = [
            ("fw1_ev_tx_a", "exec_hw_pipeline", "sub_00109110", "sub_00109180", "sub_001091f0", 0x391),
            ("fw1_ev_tx_b", "dispatch_dev_batch", "sub_00109310", "sub_00109380", "sub_001093f0", 0x392),
        ]

    for bid, fn, prep_fn, xfer_fn, done_fn, tag_base in specs_1c:
        extra_deps = f"""
extern int {prep_fn}(int dev_id, uint32_t cfg_bits);
extern int {xfer_fn}(int handle, const uint8_t *payload, int len);
extern void {done_fn}(int handle, int err_code);
"""
        mock_impl = f"""
int {prep_fn}(int dev_id, uint32_t cfg_bits) {{
    __rosetta_trace_record({tag_base}U, (uint64_t)(uint32_t)dev_id, (uint64_t)cfg_bits, 1U);
    if ((dev_id & 7) == 7) return -1;
    return (dev_id & 0xff) + (int)(cfg_bits & 0xf) + 1;
}}
int {xfer_fn}(int handle, const uint8_t *payload, int len) {{
    uint32_t s = 0;
    if (payload && len > 0) {{
        for (int i = 0; i < len; i++) s += (uint32_t)payload[i];
    }}
    __rosetta_trace_record({tag_base + 16}U, (uint64_t)(uint32_t)handle, (uint64_t)(len > 0 ? len : 0), (uint64_t)s);
    return (int)(s & 0xffU) - ((len == 0) ? 1 : 0);
}}
void {done_fn}(int handle, int err_code) {{
    __rosetta_trace_record({tag_base + 32}U, (uint64_t)(uint32_t)handle, (uint64_t)(uint32_t)err_code, 3U);
}}
"""
        ref_code = f"""
int {fn}(int dev_id, uint32_t mode_flags, const uint8_t *data, int n) {{
    if (!data || n <= 0) return -10;
    int h = {prep_fn}(dev_id, mode_flags | 0x80U);
    if (h < 0) return -11;
    int acc = 0;
    int err = 0;
    int chunk = (n > 8) ? 8 : n;
    for (int pos = 0; pos < n; pos += chunk) {{
        int rem = n - pos;
        int cur = rem < chunk ? rem : chunk;
        int r = {xfer_fn}(h, data + pos, cur);
        if (r < 0) {{
            err = r;
            break;
        }}
        acc += r;
    }}
    {done_fn}(h, err);
    return err < 0 ? err : acc;
}}
"""
        items.append(_make_item(
            bid, "opaque_fun_helpers", fn, ref_code,
            extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
            callee_role_hints={
                prep_fn: "opens/prepares device handle for dev_id and cfg_bits",
                xfer_fn: "transfers payload slice over handle, returning bytes or <0 on error",
                done_fn: "releases device handle with final error status",
            },
        ))

    return items


# =============================================================================
# Family 2: Contiguous Stack-Struct Aliasing (`auStack_*` + `local_*` ioctl)
# =============================================================================

def _gen_family2_stack_alias(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    if not is_eval:
        specs = [
            # (bid, fn, ioctl_fn, post_fn, buf_sz, cmd1, cmd2, off_a, off_b, off_c, sp, tag)
            ("fw2_v4l2_dq_a", "dequeue_v4l2_frame", "sub_00101070", "sub_00100ec4", 88, 0xc0585611, 0x40045612, 8, 0x3c, 0x40, True, 0x401),
            ("fw2_v4l2_dq_b", "query_v4l2_caps", "sub_00101170", "sub_00100fc4", 104, 0x80685600, 0xc0445605, 12, 0x44, 0x50, True, 0x402),
            ("fw2_v4l2_dq_c", "fetch_v4l2_fmt", "sub_00101270", "sub_001010c4", 96, 0xc0cc5604, 0xc0145615, 8, 0x24, 0x48, True, 0x403),
            ("fw2_can_sock_a", "poll_can_status", "sub_00101370", "sub_001011c4", 80, 0x89331001, 0x89331002, 4, 0x20, 0x38, True, 0x404),
            ("fw2_can_sock_b", "read_can_errframe", "sub_00101470", "sub_001012c4", 112, 0xc0704301, 0x40104309, 8, 0x30, 0x58, False, 0x405),
            ("fw2_i2c_msg_a", "submit_i2c_rdwr", "sub_00101570", "sub_001013c4", 96, 0x07070001, 0x07050002, 8, 0x28, 0x44, True, 0x406),
            ("fw2_i2c_msg_b", "probe_smbus_block", "sub_00101670", "sub_001014c4", 128, 0x07200011, 0x07200012, 16, 0x40, 0x68, False, 0x407),
            ("fw2_gpio_ev_a", "read_gpio_lineinfo", "sub_00101770", "sub_001015c4", 88, 0xc048b402, 0xc048b405, 8, 0x20, 0x40, True, 0x408),
            ("fw2_gpio_ev_b", "watch_gpio_edges", "sub_00101870", "sub_001016c4", 96, 0xc030b40b, 0x8010b40c, 12, 0x2c, 0x4c, True, 0x409),
            ("fw2_netlink_a", "query_rtnetlink_hdr", "sub_00101970", "sub_001017c4", 120, 0xc0786e01, 0x40086e02, 8, 0x34, 0x60, True, 0x40a),
            ("fw2_netlink_b", "fetch_ethtool_ring", "sub_00101a70", "sub_001018c4", 88, 0x89460010, 0x89460011, 8, 0x1c, 0x3c, False, 0x40b),
            ("fw2_spi_ioc_a", "exec_spi_duplex", "sub_00101b70", "sub_001019c4", 96, 0x40206b00, 0x80046b01, 8, 0x28, 0x48, True, 0x40c),
            ("fw2_drm_buf_a", "map_dma_buf_info", "sub_00101c70", "sub_00101ac4", 104, 0xc02064b2, 0xc01064b3, 12, 0x38, 0x54, False, 0x40d),
            ("fw2_rtc_tm_a", "read_hw_clock_cfg", "sub_00101d70", "sub_00101bc4", 80, 0x80247009, 0x4024700a, 4, 0x18, 0x34, True, 0x40e),
        ]
    else:
        specs = [
            ("fw2_ev_v4l2_dq", "capture_dqbuf_meta", "sub_0010a070", "sub_0010a1c0", 88, 0xc0585611, 0x40045613, 8, 0x3c, 0x40, True, 0x491),
            ("fw2_ev_can_cfg", "fetch_can_bittiming", "sub_0010a270", "sub_0010a3c0", 96, 0xc0604310, 0x40104311, 8, 0x2c, 0x4c, True, 0x492),
            ("fw2_ev_gpio_v2", "read_gpio_v2_event", "sub_0010a470", "sub_0010a5c0", 112, 0xc070b40e, 0x8010b40f, 12, 0x38, 0x58, True, 0x493),
            ("fw2_ev_i2c_ctl", "query_i2c_funcs", "sub_0010a670", "sub_0010a7c0", 104, 0xc0680705, 0x40080706, 8, 0x30, 0x50, False, 0x494),
        ]

    for bid, fn, ioctl_fn, post_fn, buf_sz, cmd1, cmd2, off_a, off_b, off_c, sp, tag_base in specs:
        extra_deps = f"""
extern int {ioctl_fn}(int fd, uint32_t req, void *arg);
extern int {post_fn}(uint32_t field_a, uint32_t field_b, uint64_t field_c);
"""
        mock_impl = f"""
int {ioctl_fn}(int fd, uint32_t req, void *arg) {{
    uint8_t *b = (uint8_t *)arg;
    if (!b) return -1;
    uint32_t seed = (uint32_t)b[0] ^ ((uint32_t)b[1] << 8) ^ (uint32_t)fd;
    uint32_t va = (seed * 17U + (req & 0xffffU)) & 0xffffU;
    uint32_t vb = ((req >> 16) ^ (seed * 31U)) & 0x7fffU;
    uint64_t vc = ((uint64_t)va << 16) ^ (uint64_t)vb ^ (uint64_t)b[2];
    memcpy(b + {off_a}, &va, sizeof(va));
    memcpy(b + {off_b}, &vb, sizeof(vb));
    memcpy(b + {off_c}, &vc, sizeof(vc));
    __rosetta_trace_record({tag_base}U, (uint64_t)(uint32_t)fd, (uint64_t)req, (uint64_t)va);
    return (fd < 0) ? -1 : 0;
}}
int {post_fn}(uint32_t field_a, uint32_t field_b, uint64_t field_c) {{
    __rosetta_trace_record({tag_base + 16}U, (uint64_t)field_a, (uint64_t)field_b, field_c & 0xffffffffU);
    return (int)((field_a ^ field_b ^ (uint32_t)(field_c & 0xffffU)) & 0x7fffffffU);
}}
"""
        ref_code = f"""
int {fn}(int fd, const uint8_t *seed, int seed_len, int do_followup) {{
    uint8_t req_buf[{buf_sz}];
    memset(req_buf, 0, sizeof(req_buf));
    if (seed && seed_len > 0) {{
        int cp = seed_len < (int)sizeof(req_buf) ? seed_len : (int)sizeof(req_buf);
        memcpy(req_buf, seed, (size_t)cp);
    }}
    int rc = {ioctl_fn}(fd, {cmd1}U, req_buf);
    if (rc < 0) return -1;

    uint32_t field_a = 0;
    uint32_t field_b = 0;
    uint64_t field_c = 0;
    memcpy(&field_a, req_buf + {off_a}, sizeof(field_a));
    memcpy(&field_b, req_buf + {off_b}, sizeof(field_b));
    memcpy(&field_c, req_buf + {off_c}, sizeof(field_c));

    int score = {post_fn}(field_a, field_b, field_c);
    if (do_followup & 1) {{
        uint32_t tag_val = field_a ^ field_b;
        memcpy(req_buf + 4, &tag_val, sizeof(tag_val));
        int rc2 = {ioctl_fn}(fd, {cmd2}U, req_buf);
        if (rc2 < 0) return -2;
        uint32_t updated_a = 0;
        memcpy(&updated_a, req_buf + {off_a}, sizeof(updated_a));
        score += (int)(updated_a & 0x3ffU);
    }}
    return score;
}}
"""
        items.append(_make_item(
            bid, "stack_struct_alias", fn, ref_code,
            extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
            stack_protector=sp,
            callee_role_hints={
                ioctl_fn: f"ioctl-like call populating {buf_sz}-byte stack struct arg (offsets +{off_a}, +{off_b}, +{off_c})",
                post_fn: "consumes unpacked struct fields and returns status digest",
            },
        ))

    return items


# =============================================================================
# Family 3: Strided 16B/24B/32B Buffer-Pair & Struct Arrays + Unsigned Ranges
# =============================================================================

def _gen_family3_strided_arrays(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    if not is_eval:
        specs = [
            # (bid, fn, stop_fn, rel_fn, stride_u64, mode_lo, mode_span, cmd_hex, tag)
            ("fw3_v4l2_pair_a", "teardown_v4l2_ring", "sub_00102078", "sub_001020c0", 2, 1, 2, 0x40045613, 0x501),
            ("fw3_v4l2_pair_b", "flush_dma_pairs", "sub_00102178", "sub_001021c0", 2, 1, 2, 0x40045612, 0x502),
            ("fw3_v4l2_pair_c", "release_mmap_slots", "sub_00102278", "sub_001022c0", 2, 2, 2, 0x40085614, 0x503),
            ("fw3_desc24_a", "drain_tx_descs24", "sub_00102378", "sub_001023c0", 3, 1, 3, 0x400c5701, 0x504),
            ("fw3_desc24_b", "scrub_rx_descs24", "sub_00102478", "sub_001024c0", 3, 2, 3, 0x400c5702, 0x505),
            ("fw3_desc24_c", "reclaim_sg_descs24", "sub_00102578", "sub_001025c0", 3, 1, 2, 0x400c5703, 0x506),
            ("fw3_desc32_a", "close_ring_descs32", "sub_00102678", "sub_001026c0", 4, 1, 2, 0x40105801, 0x507),
            ("fw3_desc32_b", "abort_cmd_queue32", "sub_00102778", "sub_001027c0", 4, 1, 3, 0x40105802, 0x508),
            ("fw3_desc32_c", "sync_frame_slots32", "sub_00102878", "sub_001028c0", 4, 2, 2, 0x40105803, 0x509),
            ("fw3_pair_sum_a", "audit_pair_lengths", "sub_00102978", "sub_001029c0", 2, 1, 2, 0x40045901, 0x50a),
            ("fw3_pair_sum_b", "compact_pair_table", "sub_00102a78", "sub_00102ac0", 2, 1, 3, 0x40045902, 0x50b),
            ("fw3_desc24_d", "reset_can_mbx24", "sub_00102b78", "sub_00102bc0", 3, 1, 2, 0x400c5903, 0x50c),
            ("fw3_desc32_d", "purge_eth_ring32", "sub_00102c78", "sub_00102cc0", 4, 1, 3, 0x40105904, 0x50d),
            ("fw3_pair_sum_c", "unmap_sensor_bufs", "sub_00102d78", "sub_00102dc0", 2, 1, 2, 0x40045905, 0x50e),
        ]
    else:
        specs = [
            ("fw3_ev_v4l2_pair", "stop_and_unmap_v4l2", "sub_0010b078", "sub_0010b0c0", 2, 1, 2, 0x40045613, 0x591),
            ("fw3_ev_desc24", "release_dma_desc24", "sub_0010b178", "sub_0010b1c0", 3, 1, 3, 0x400c5711, 0x592),
            ("fw3_ev_desc32", "cleanup_ring32", "sub_0010b278", "sub_0010b2c0", 4, 2, 2, 0x40105811, 0x593),
            ("fw3_ev_pair_user", "drain_userptr_pairs", "sub_0010b378", "sub_0010b3c0", 2, 1, 2, 0x40045618, 0x594),
        ]

    for bid, fn, stop_fn, rel_fn, stride_u64, mode_lo, mode_span, cmd_hex, tag_base in specs:
        stride_bytes = stride_u64 * 8
        extra_deps = f"""
extern int {stop_fn}(int fd, uint32_t req, int stream_type);
extern int {rel_fn}(uint64_t handle, uint64_t length, int mode);
"""
        mock_impl = f"""
int {stop_fn}(int fd, uint32_t req, int stream_type) {{
    __rosetta_trace_record({tag_base}U, (uint64_t)(uint32_t)fd, (uint64_t)req, (uint64_t)(uint32_t)stream_type);
    return (fd < 0) ? -1 : (fd & 0xf);
}}
int {rel_fn}(uint64_t handle, uint64_t length, int mode) {{
    __rosetta_trace_record({tag_base + 16}U, handle & 0xffffffffU, length & 0xffffffffU, (uint64_t)(uint32_t)mode);
    return (int)(((handle ^ length) + (uint64_t)(uint32_t)mode) & 0xffU);
}}
"""
        extra_field_code = ""
        if stride_u64 == 3:
            extra_field_code = "        uint64_t flags = table[base + 2];\n        if (flags & 1U) total += (int)(len & 0xffU);"
        elif stride_u64 == 4:
            extra_field_code = "        uint64_t flags = table[base + 2];\n        uint64_t seq = table[base + 3];\n        total += (int)((flags ^ seq) & 0x7fU);"

        ref_code = f"""
int {fn}(const uint64_t *table, int n_words, int fd, unsigned int mode) {{
    if (!table || n_words < {stride_u64}) return -1;
    int total = 0;
    if ((unsigned int)(mode - {mode_lo}U) < {mode_span}U) {{
        int sr = {stop_fn}(fd, {cmd_hex}U, 1);
        if (sr < 0) return -2;
        total += sr;
    }}
    int n_entries = n_words / {stride_u64};
    if (mode == {mode_lo}U) {{
        for (int i = 0; i < n_entries; i++) {{
            size_t base = (size_t)i * {stride_u64}U;
            uint64_t start_h = table[base];
            uint64_t len = table[base + 1];
            total += {rel_fn}(start_h, len, 1);
{extra_field_code}
        }}
    }} else if (mode == {mode_lo + 1}U) {{
        for (int i = 0; i < n_entries; i++) {{
            size_t base = (size_t)i * {stride_u64}U;
            uint64_t start_h = table[base];
            uint64_t len = table[base + 1];
            total += {rel_fn}(start_h, len ^ 0x10U, 2);
{extra_field_code}
        }}
    }} else {{
        for (int i = 0; i < n_entries; i++) {{
            size_t base = (size_t)i * {stride_u64}U;
            total += (int)((table[base] + table[base + 1]) & 0x3fU);
        }}
    }}
    return total;
}}
"""
        items.append(_make_item(
            bid, "strided_struct_arrays", fn, ref_code,
            extra_deps=extra_deps, mock_impl_c=mock_impl, is_eval=is_eval,
            callee_role_hints={
                stop_fn: f"stops device stream (cmd=0x{cmd_hex:x}) when mode in [{mode_lo}, {mode_lo + mode_span - 1}]",
                rel_fn: f"releases {stride_bytes}-byte descriptor entry (handle, length, mode)",
            },
        ))

    return items


# =============================================================================
# Family 4: Typed Pointer Scaling (`int *` + 1 == +4 bytes) & Frame Parsers
# =============================================================================

def _gen_family4_ptr_scaling(is_eval: bool) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 4A: CAN/CANFD frame comparators taking `const int *expected, const int *received`
    # reading *p (32-bit CAN ID) and *(const uint8_t *)(p + 1) (byte offset +4 = DLC!)
    if not is_eval:
        specs_4a = [
            ("fw4_canfd_cmp_a", "compare_canfd_frame", 8, 0),
            ("fw4_canfd_cmp_b", "compare_can_ext_frame", 12, 1),
            ("fw4_canfd_cmp_c", "match_j1939_pgn_frame", 16, 2),
            ("fw4_canfd_cmp_d", "verify_isotp_word_hdr", 8, 3),
            ("fw4_canfd_cmp_e", "check_can_echo_pair", 10, 4),
            ("fw4_canfd_cmp_f", "diff_bus_frame_words", 12, 5),
        ]
    else:
        specs_4a = [
            ("fw4_ev_canfd_cmp", "validate_canfd_echo", 12, 6),
            ("fw4_ev_j1939_cmp", "match_j1939_hdr_words", 10, 7),
        ]

    for bid, fn, max_dlc, variant in specs_4a:
        xor_mask = (variant * 0x13 + 0x05) & 0xff
        ref_code = f"""
int {fn}(const int *expected, const int *received, int n_words, unsigned int key) {{
    if (!expected || !received || n_words < 3) return -1;
    if (*received != (int)(key + (unsigned int)(*expected))) {{
        return -2;
    }}
    uint8_t exp_dlc = *(const uint8_t *)(expected + 1);
    uint8_t rec_dlc = *(const uint8_t *)(received + 1);
    uint8_t rec_flags = *((const uint8_t *)(received + 1) + 1);
    if (exp_dlc != rec_dlc) return -3;
    int max_bytes = (n_words - 2) * 4;
    int check_len = (int)rec_dlc;
    if (check_len > {max_dlc}) check_len = {max_dlc};
    if (check_len > max_bytes) check_len = max_bytes;
    const uint8_t *exp_data = (const uint8_t *)(expected + 2);
    const uint8_t *rec_data = (const uint8_t *)(received + 2);
    int acc = (int)rec_flags;
    for (int i = 0; i < check_len; i++) {{
        uint8_t want = (uint8_t)(exp_data[i] ^ {xor_mask}U);
        if (rec_data[i] != want) {{
            return -(10 + i);
        }}
        acc += (int)rec_data[i];
    }}
    return acc + check_len;
}}
"""
        items.append(_make_item(
            bid, "ptr_scaling_parsers", fn, ref_code,
            is_eval=is_eval,
            tags=["ptr_scaling_parsers", "canfdtest", "firmware_v9"],
        ))

    # 4B: 64-byte stack-buffer byte-by-byte dumpers (`cangw:FUN_00101a90`) & field writeback (`cangw:FUN_00102290`)
    if not is_eval:
        specs_4b = [
            ("fw4_cangw_dump_a", "dump_canfd_64b", 64, 0x24, 0x35),
            ("fw4_cangw_dump_b", "dump_rule_mask_48b", 48, 0x18, 0x29),
            ("fw4_cangw_dump_c", "encode_frame_64b", 64, 0x20, 0x3b),
            ("fw4_cangw_wb_a", "parse_crc8_profile", 64, 0x30, 0x3d),
            ("fw4_cangw_wb_b", "parse_gw_rule_hdr", 64, 0x28, 0x3e),
            ("fw4_cangw_wb_c", "parse_filter_spec", 64, 0x1c, 0x3a),
        ]
    else:
        specs_4b = [
            ("fw4_ev_cangw_64b", "serialize_fd_64b", 64, 0x20, 0x3c),
            ("fw4_ev_cangw_wb", "decode_crc_profile_wb", 64, 0x24, 0x3e),
        ]

    for idx, (bid, fn, frame_sz, off1, off2) in enumerate(specs_4b):
        if "wb" in bid:
            ref_code = f"""
int {fn}(const char *spec, uint8_t *out_buf, int out_len) {{
    if (!spec || !out_buf || out_len < {frame_sz}) return -1;
    memset(out_buf, 0, (size_t){frame_sz});
    unsigned int poly = 0, init_v = 0, xor_out = 0, prof = 0;
    int parsed = sscanf(spec, "%x:%x:%x:%u", &poly, &init_v, &xor_out, &prof);
    if (parsed < 3) return -2;
    out_buf[0] = (uint8_t)(poly & 0xffU);
    out_buf[1] = (uint8_t)(init_v & 0xffU);
    out_buf[2] = (uint8_t)(xor_out & 0xffU);
    uint8_t prof_byte = (parsed >= 4) ? (uint8_t)(prof & 0xffU) : (uint8_t)((poly ^ xor_out) & 0x0fU);
    out_buf[{off1}] = prof_byte;
    out_buf[{off2}] = (uint8_t)(parsed & 0xff);
    int sum = 0;
    for (int i = 0; i < {frame_sz}; i++) {{
        sum += (int)out_buf[i];
    }}
    return sum;
}}
"""
        else:
            ref_code = f"""
int {fn}(const uint64_t *words, int n_words, uint8_t *out_buf, int out_cap) {{
    if (!words || !out_buf || n_words <= 0 || out_cap < {frame_sz}) return -1;
    uint8_t frame[{frame_sz}];
    memset(frame, 0, sizeof(frame));
    int copy_bytes = n_words * 8;
    if (copy_bytes > {frame_sz}) copy_bytes = {frame_sz};
    memcpy(frame, words, (size_t)copy_bytes);
    int non_zero = 0;
    int checksum = 0;
    const uint8_t *p = frame;
    const uint8_t *end = frame + {frame_sz};
    int idx = 0;
    while (p < end) {{
        uint8_t b = *p++;
        uint8_t transformed = (uint8_t)(b ^ (uint8_t)((idx * 3 + {idx + 1}) & 0xff));
        out_buf[idx++] = transformed;
        if (b != 0) non_zero++;
        checksum += (int)transformed;
    }}
    return checksum + (non_zero << 8) + (int)frame[{off1}] + (int)frame[{off2}];
}}
"""
        items.append(_make_item(
            bid, "ptr_scaling_parsers", fn, ref_code,
            is_eval=is_eval,
            stack_protector=(idx % 2 == 0),
            tags=["ptr_scaling_parsers", "cangw", "firmware_v9"],
        ))

    return items


def get_part_a_train() -> list[dict[str, Any]]:
    return (
        _gen_family1_opaque_helpers(is_eval=False)
        + _gen_family2_stack_alias(is_eval=False)
        + _gen_family3_strided_arrays(is_eval=False)
        + _gen_family4_ptr_scaling(is_eval=False)
    )


def get_part_a_eval() -> list[dict[str, Any]]:
    return (
        _gen_family1_opaque_helpers(is_eval=True)
        + _gen_family2_stack_alias(is_eval=True)
        + _gen_family3_strided_arrays(is_eval=True)
        + _gen_family4_ptr_scaling(is_eval=True)
    )


if __name__ == "__main__":
    tr = get_part_a_train()
    ev = get_part_a_eval()
    print(f"Part A: train={len(tr)}, eval={len(ev)}")

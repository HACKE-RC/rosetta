"""v10 Firmware/Systems C Corpus — Target 5 Extra-Large Daemon Eval/Dev Set:
2 dev + 4 eval extra-large `v10_large_daemon_main` functions compiling under
`aarch64-linux-gnu-gcc -O2` to ~2,700–3,900 bytes of `.text` (~11–16 KB Ghidra pseudo-C).

All `sub_0010b8XX`–`sub_0010b9XX` addresses reside exclusively in `0x0010b800`–`0x0010bfff`.
"""

from __future__ import annotations

from typing import Any


def _make_xl_item(
    base_id: str,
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
    if split not in ("dev", "eval"):
        raise ValueError(f"Invalid split: {split!r}")
    family = "v10_large_daemon_main"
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
        "tags": list(tags or [family, "xlarge", "firmware_v10", split]),
    }


def get_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # Dev 1: CAN-FD Multi-Bus Gateway Daemon (can_gateway_main)
    items.append(_make_xl_item(
        "v10_xl_can_gateway_main",
        "can_gateway_main",
        """
int can_gateway_main(const char *cli_args, const uint8_t *rx_buf, int rx_len, uint8_t *tx_buf, int tx_len, int flags) {
    if (!rx_buf || rx_len < 8 || !tx_buf || tx_len < 32) return -1;

    struct can_gw_cfg {
        uint32_t bus_mask;
        uint32_t bitrate_kbps;
        uint32_t dbitrate_kbps;
        uint32_t max_hops;
        uint32_t timeout_ms;
        uint32_t burst_limit;
        uint32_t err_thresh;
        uint32_t log_level;
        uint32_t fd_enabled;
        uint32_t loop_guard;
        uint32_t vlan_tag;
        uint32_t mode_flags;
    } cfg;
    cfg.bus_mask = 0x0fU;
    cfg.bitrate_kbps = 500U;
    cfg.dbitrate_kbps = 2000U;
    cfg.max_hops = 4U;
    cfg.timeout_ms = 250U;
    cfg.burst_limit = 64U;
    cfg.err_thresh = 16U;
    cfg.log_level = 1U;
    cfg.fd_enabled = 1U;
    cfg.loop_guard = 1U;
    cfg.vlan_tag = 0x10U;
    cfg.mode_flags = (uint32_t)(flags & 0xff);

    /* Stage 1: getopt-style CLI argument parser */
    if (cli_args) {
        int i = 0;
        while (cli_args[i] != '\\0' && i < 256) {
            if (cli_args[i] == '-' && cli_args[i + 1] != '\\0') {
                char opt = cli_args[i + 1];
                i += 2;
                while (cli_args[i] == ' ' || cli_args[i] == '=') i++;
                uint32_t val = 0;
                int digits = 0;
                while (cli_args[i] >= '0' && cli_args[i] <= '9' && digits < 7) {
                    val = val * 10U + (uint32_t)(cli_args[i] - '0');
                    i++;
                    digits++;
                }
                if (opt == 'b') {
                    if (val >= 125U && val <= 1000U) cfg.bitrate_kbps = val;
                } else if (opt == 'd') {
                    if (val >= 500U && val <= 8000U) cfg.dbitrate_kbps = val;
                } else if (opt == 'm') {
                    cfg.bus_mask = (val & 0xffU) ? (val & 0xffU) : 0x0fU;
                } else if (opt == 'h') {
                    cfg.max_hops = (val & 0x0fU) + 1U;
                } else if (opt == 't') {
                    cfg.timeout_ms = (val > 0U && val < 10000U) ? val : 250U;
                } else if (opt == 'l') {
                    cfg.burst_limit = (val >= 4U && val <= 512U) ? val : 64U;
                } else if (opt == 'e') {
                    cfg.err_thresh = (val >= 2U && val <= 255U) ? val : 16U;
                } else if (opt == 'v') {
                    cfg.log_level = (val & 7U);
                } else if (opt == 'f') {
                    cfg.fd_enabled = (val & 1U);
                } else if (opt == 'g') {
                    cfg.loop_guard = (val & 1U);
                } else if (opt == 'k') {
                    cfg.vlan_tag = val & 0x0fffU;
                } else if (opt == 'p') {
                    cfg.mode_flags ^= (val & 0xffU);
                }
            } else {
                i++;
            }
        }
    }

    /* Stage 2: Stack routing table initialization + bus open */
    struct can_route_entry {
        uint32_t src_id;
        uint32_t dst_id;
        uint32_t mask;
        uint16_t src_bus;
        uint16_t dst_bus;
        uint16_t mod_flags;
        uint16_t hit_count;
        uint8_t xor_key[4];
    } routes[16];
    for (int r = 0; r < 16; r++) {
        routes[r].src_id = 0x100U + (uint32_t)r * 0x10U;
        routes[r].dst_id = 0x200U + (uint32_t)r * 0x10U;
        routes[r].mask = 0x7f0U;
        routes[r].src_bus = (uint16_t)(r & 3);
        routes[r].dst_bus = (uint16_t)((r + 1) & 3);
        routes[r].mod_flags = (uint16_t)((r & 1) ? 0x05 : 0x01);
        routes[r].hit_count = 0;
        routes[r].xor_key[0] = (uint8_t)(0x31 + r);
        routes[r].xor_key[1] = (uint8_t)(0x55 ^ r);
        routes[r].xor_key[2] = (uint8_t)(0x77 + (r * 3));
        routes[r].xor_key[3] = (uint8_t)(0x99 ^ (r * 5));
    }

    int bus_handle = sub_0010b800(cfg.bus_mask, cfg.bitrate_kbps, cfg.dbitrate_kbps, cfg.fd_enabled);
    if (bus_handle < 0) return -2;

    /* Stage 3: Pass 1 pre-scan over rx_buf */
    const uint8_t *cur = rx_buf;
    int rem = rx_len;
    uint32_t op_mask = 0;
    uint32_t frame_cnt = 0;
    uint32_t ctrl_cnt = 0;
    uint32_t pre_crc = (uint32_t)bus_handle ^ cfg.vlan_tag;

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        op_mask |= (1U << op);
        frame_cnt++;
        if (op >= 8U) ctrl_cnt++;
        for (int k = 0; k < plen; k++) {
            pre_crc = ((pre_crc << 5) ^ (pre_crc >> 3) ^ cur[k]) + 0x9e37U;
        }
        cur += plen;
        rem -= plen;
    }
    if (frame_cnt == 0) return -3;

    /* Stage 4: Pass 2 cursor reset + 12-case protocol switch dispatch */
    cur = rx_buf;
    rem = rx_len;
    int tx_pos = 0;
    uint32_t acc = pre_crc ^ op_mask;
    uint32_t err_cnt = 0;
    uint32_t fwd_cnt = 0;
    uint32_t drop_cnt = 0;
    uint32_t active_routes = 16U;

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        uint8_t bus_id = (cur[0] >> 4) & 0x03U;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        uint32_t can_id = ((uint32_t)cur[2] << 3) | (uint32_t)(cur[3] & 0x07U);
        uint32_t slot = (cur[3] >> 3) & 0x0fU;

        switch (op) {
            case 0: { /* Forward standard CAN frame */
                if ((cfg.bus_mask & (1U << bus_id)) == 0U) {
                    drop_cnt++;
                } else {
                    routes[slot].hit_count++;
                    uint32_t mapped = routes[slot].dst_id | (can_id & 0x0fU);
                    int r = sub_0010b820(bus_handle, routes[slot].dst_bus, mapped, plen - 4);
                    acc ^= (uint32_t)r + mapped;
                    fwd_cnt++;
                    if (tx_pos + 4 <= tx_len) {
                        tx_buf[tx_pos++] = (uint8_t)(mapped >> 8);
                        tx_buf[tx_pos++] = (uint8_t)(mapped & 0xffU);
                        tx_buf[tx_pos++] = (uint8_t)routes[slot].dst_bus;
                        tx_buf[tx_pos++] = cur[3] ^ routes[slot].xor_key[0];
                    }
                }
                break;
            }
            case 1: { /* Forward CAN-FD frame with payload XOR transform */
                if (!cfg.fd_enabled) {
                    drop_cnt++;
                } else {
                    routes[slot].hit_count++;
                    uint32_t xsum = can_id;
                    for (int k = 4; k < plen; k++) {
                        uint8_t b = cur[k] ^ routes[slot].xor_key[k & 3];
                        xsum = (xsum * 33U) ^ b;
                        if (tx_pos < tx_len) tx_buf[tx_pos++] = b;
                    }
                    int r = sub_0010b820(bus_handle, routes[slot].dst_bus, can_id ^ 0x400U, xsum & 0xffU);
                    acc += xsum ^ (uint32_t)r;
                    fwd_cnt++;
                }
                break;
            }
            case 2: { /* Install/update gateway route rule */
                routes[slot].src_id = can_id;
                routes[slot].dst_id = can_id ^ (cfg.vlan_tag & 0x7ffU);
                routes[slot].src_bus = bus_id;
                routes[slot].dst_bus = (uint16_t)((bus_id + 1U) & 3U);
                routes[slot].mod_flags = (uint16_t)(cur[1] & 0x3fU);
                int r = sub_0010b810(bus_handle, slot, routes[slot].src_id, routes[slot].dst_id);
                acc = (acc * 17U) ^ (uint32_t)r;
                break;
            }
            case 3: { /* Delete/disable gateway route rule */
                routes[slot].mask = 0U;
                routes[slot].mod_flags = 0U;
                if (active_routes > 0U) active_routes--;
                int r = sub_0010b810(bus_handle, slot, 0U, 0U);
                acc ^= (uint32_t)r + (slot << 8);
                break;
            }
            case 4: { /* Update XOR payload modifier key */
                for (int k = 0; k < 4; k++) {
                    uint8_t src_b = (4 + k < plen) ? cur[4 + k] : (uint8_t)(can_id >> (k * 2));
                    routes[slot].xor_key[k] ^= src_b;
                }
                acc ^= ((uint32_t)routes[slot].xor_key[0] << 24) | routes[slot].xor_key[3];
                break;
            }
            case 5: { /* Loop-guard hop check & drop */
                uint32_t hops = (uint32_t)(cur[1] >> 4) & 0x0fU;
                if (cfg.loop_guard && hops >= cfg.max_hops) {
                    drop_cnt++;
                    err_cnt++;
                } else {
                    fwd_cnt++;
                    acc ^= (can_id << 4) | hops;
                }
                break;
            }
            case 6: { /* Burst-rate limiter check */
                if (fwd_cnt >= cfg.burst_limit) {
                    drop_cnt++;
                } else {
                    int r = sub_0010b820(bus_handle, bus_id, can_id, cfg.burst_limit - fwd_cnt);
                    acc += (uint32_t)r;
                    fwd_cnt++;
                }
                break;
            }
            case 7: { /* Bus error frame accounting */
                err_cnt += 1U + (cur[2] & 3U);
                if (err_cnt >= cfg.err_thresh) {
                    cfg.bus_mask &= ~(1U << bus_id);
                    int r = sub_0010b810(bus_handle, 0xffU, bus_id, err_cnt);
                    acc ^= (uint32_t)r;
                }
                break;
            }
            case 8: { /* Heartbeat / watchdog beacon */
                uint32_t hb = (cfg.timeout_ms << 16) | (active_routes << 8) | bus_id;
                if (tx_pos + 4 <= tx_len) {
                    tx_buf[tx_pos++] = 0x55U;
                    tx_buf[tx_pos++] = (uint8_t)(hb >> 16);
                    tx_buf[tx_pos++] = (uint8_t)(hb >> 8);
                    tx_buf[tx_pos++] = (uint8_t)(hb & 0xffU);
                }
                acc = (acc ^ hb) * 31U;
                break;
            }
            case 9: { /* Mirror route stats into tx_buf */
                uint16_t hc = routes[slot].hit_count;
                if (tx_pos + 3 <= tx_len) {
                    tx_buf[tx_pos++] = (uint8_t)slot;
                    tx_buf[tx_pos++] = (uint8_t)(hc >> 8);
                    tx_buf[tx_pos++] = (uint8_t)(hc & 0xffU);
                }
                acc += (uint32_t)hc * 13U + slot;
                break;
            }
            case 10: { /* Dynamic bitrate/VLAN reconfiguration */
                cfg.vlan_tag = (cfg.vlan_tag ^ can_id) & 0x0fffU;
                cfg.log_level = (uint32_t)(cur[3] & 7U);
                int r = sub_0010b810(bus_handle, slot, cfg.vlan_tag, cfg.log_level);
                acc ^= (uint32_t)r + cfg.vlan_tag;
                break;
            }
            case 11: { /* Flush route hit counters */
                uint32_t sum_hits = 0;
                for (int r = 0; r < 16; r++) {
                    sum_hits += routes[r].hit_count;
                    routes[r].hit_count >>= 1;
                }
                acc ^= sum_hits * 29U;
                break;
            }
            default: { /* Unknown opcode */
                drop_cnt++;
                acc ^= ((uint32_t)op << 20) | can_id;
                break;
            }
        }

        cur += plen;
        rem -= plen;
    }

    /* Stage 5: Post-dispatch route table sweep & summary trailer */
    uint32_t total_hits = 0;
    for (int r = 0; r < 16; r++) {
        total_hits += routes[r].hit_count;
        acc ^= (routes[r].dst_id + routes[r].mod_flags + routes[r].xor_key[r & 3]);
    }
    int fin = sub_0010b820(bus_handle, 0xffU, fwd_cnt ^ drop_cnt, total_hits);
    acc ^= (uint32_t)fin + (ctrl_cnt << 12) + (err_cnt << 4);

    if (tx_pos + 4 <= tx_len) {
        tx_buf[tx_pos++] = (uint8_t)(acc >> 24);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 16);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 8);
        tx_buf[tx_pos++] = (uint8_t)(acc & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010b800(uint32_t bus_mask, uint32_t bitrate, uint32_t dbitrate, uint32_t fd_en);
extern int sub_0010b810(int handle, uint32_t slot, uint32_t arg1, uint32_t arg2);
extern int sub_0010b820(int handle, uint32_t dst_bus, uint32_t can_id, uint32_t meta);
""",
        mock_impl_c="""
int sub_0010b800(uint32_t bus_mask, uint32_t bitrate, uint32_t dbitrate, uint32_t fd_en) {
    int h = (int)((bus_mask * 7U + bitrate / 125U + dbitrate / 500U + fd_en) & 0x3ffU) + 1;
    __rosetta_trace_record(0xb800U, (uint64_t)bus_mask, (uint64_t)bitrate, (uint64_t)h);
    return h;
}
int sub_0010b810(int handle, uint32_t slot, uint32_t arg1, uint32_t arg2) {
    uint32_t r = ((uint32_t)handle * 19U) ^ (slot * 31U) ^ arg1 ^ (arg2 << 3);
    __rosetta_trace_record(0xb810U, (uint64_t)(uint32_t)handle, (uint64_t)slot, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
int sub_0010b820(int handle, uint32_t dst_bus, uint32_t can_id, uint32_t meta) {
    uint32_t r = ((uint32_t)handle + dst_bus * 13U) ^ (can_id * 11U) ^ meta;
    __rosetta_trace_record(0xb820U, (uint64_t)dst_bus, (uint64_t)can_id, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010b800": "Open multi-bus CAN/CAN-FD gateway handle with bitrate and FD configuration",
            "sub_0010b810": "Install, modify, or clear CAN gateway routing/filter rule slot",
            "sub_0010b820": "Transmit forwarded CAN frame or flush gateway telemetry",
        },
        tags=["v10_large_daemon_main", "xlarge", "can_gateway", "dev"],
    ))

    # Dev 2: SAE J1939 Transport Protocol (BAM/RTS/CTS) Daemon (j1939_transport_main)
    items.append(_make_xl_item(
        "v10_xl_j1939_transport_main",
        "j1939_transport_main",
        """
int j1939_transport_main(const char *cli_args, const uint8_t *rx_buf, int rx_len, uint8_t *tx_buf, int tx_len, int flags) {
    if (!rx_buf || rx_len < 8 || !tx_buf || tx_len < 32) return -1;

    struct j1939_cfg {
        uint32_t preferred_sa;
        uint32_t ecu_name_lo;
        uint32_t pgn_filter;
        uint32_t max_sessions;
        uint32_t bam_gap_ms;
        uint32_t cts_window;
        uint32_t retry_limit;
        uint32_t priority_def;
        uint32_t promisc;
        uint32_t auto_claim;
        uint32_t diag_pgn;
        uint32_t mode;
    } cfg;
    cfg.preferred_sa = 0x80U;
    cfg.ecu_name_lo = 0x00123456U;
    cfg.pgn_filter = 0x00fecaU;
    cfg.max_sessions = 12U;
    cfg.bam_gap_ms = 50U;
    cfg.cts_window = 4U;
    cfg.retry_limit = 3U;
    cfg.priority_def = 6U;
    cfg.promisc = 0U;
    cfg.auto_claim = 1U;
    cfg.diag_pgn = 0x00feecU;
    cfg.mode = (uint32_t)(flags & 0xff);

    /* Stage 1: getopt-style CLI parser */
    if (cli_args) {
        int i = 0;
        while (cli_args[i] != '\\0' && i < 256) {
            if (cli_args[i] == '-' && cli_args[i + 1] != '\\0') {
                char opt = cli_args[i + 1];
                i += 2;
                while (cli_args[i] == ' ' || cli_args[i] == '=') i++;
                uint32_t val = 0;
                int digits = 0;
                while (cli_args[i] >= '0' && cli_args[i] <= '9' && digits < 7) {
                    val = val * 10U + (uint32_t)(cli_args[i] - '0');
                    i++;
                    digits++;
                }
                if (opt == 'a') {
                    cfg.preferred_sa = val & 0xfdU;
                } else if (opt == 'n') {
                    cfg.ecu_name_lo = val ^ 0x5a5aU;
                } else if (opt == 'p') {
                    cfg.pgn_filter = val & 0x3ffffU;
                } else if (opt == 's') {
                    cfg.max_sessions = (val >= 2U && val <= 16U) ? val : 12U;
                } else if (opt == 'g') {
                    cfg.bam_gap_ms = (val >= 10U && val <= 200U) ? val : 50U;
                } else if (opt == 'w') {
                    cfg.cts_window = (val >= 1U && val <= 16U) ? val : 4U;
                } else if (opt == 'r') {
                    cfg.retry_limit = (val >= 1U && val <= 8U) ? val : 3U;
                } else if (opt == 'q') {
                    cfg.priority_def = val & 7U;
                } else if (opt == 'x') {
                    cfg.promisc = val & 1U;
                } else if (opt == 'c') {
                    cfg.auto_claim = val & 1U;
                } else if (opt == 'd') {
                    cfg.diag_pgn = val & 0x3ffffU;
                } else if (opt == 'm') {
                    cfg.mode ^= (val & 0xffU);
                }
            } else {
                i++;
            }
        }
    }

    /* Stage 2: Transport session table + address claim */
    struct j1939_tp_sess {
        uint32_t pgn;
        uint16_t total_bytes;
        uint16_t rx_bytes;
        uint8_t src_sa;
        uint8_t dst_sa;
        uint8_t next_seq;
        uint8_t state;
        uint32_t hash;
    } sess[16];
    for (int s = 0; s < 16; s++) {
        sess[s].pgn = 0x00fe00U + (uint32_t)s;
        sess[s].total_bytes = 0;
        sess[s].rx_bytes = 0;
        sess[s].src_sa = (uint8_t)(0x20 + s);
        sess[s].dst_sa = (uint8_t)cfg.preferred_sa;
        sess[s].next_seq = 1;
        sess[s].state = 0;
        sess[s].hash = 0x1357U + (uint32_t)s * 17U;
    }

    int sa_claimed = sub_0010b840(cfg.preferred_sa, cfg.ecu_name_lo, cfg.auto_claim);
    if (sa_claimed < 0) return -2;

    /* Stage 3: Pass 1 pre-scan */
    const uint8_t *cur = rx_buf;
    int rem = rx_len;
    uint32_t op_mask = 0;
    uint32_t pdu_cnt = 0;
    uint32_t bam_cnt = 0;
    uint32_t pre_acc = (uint32_t)sa_claimed ^ cfg.pgn_filter;

    while (rem >= 5) {
        uint8_t op = cur[0] & 0x0fU;
        int plen = 5 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        op_mask |= (1U << op);
        pdu_cnt++;
        if (op == 0U || op == 4U) bam_cnt++;
        for (int k = 0; k < plen; k++) {
            pre_acc = (pre_acc * 33U) ^ cur[k];
        }
        cur += plen;
        rem -= plen;
    }
    if (pdu_cnt == 0) return -3;

    /* Stage 4: Pass 2 cursor reset + 12-case J1939 TP switch */
    cur = rx_buf;
    rem = rx_len;
    int tx_pos = 0;
    uint32_t acc = pre_acc ^ op_mask;
    uint32_t completed = 0;
    uint32_t aborted = 0;
    uint32_t retries = 0;

    while (rem >= 5) {
        uint8_t op = cur[0] & 0x0fU;
        uint8_t prio = (cur[0] >> 4) & 0x07U;
        int plen = 5 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        uint32_t pgn = ((uint32_t)cur[2] << 8) | (uint32_t)cur[3];
        uint32_t slot = cur[4] & 0x0fU;
        if (slot >= cfg.max_sessions) slot %= cfg.max_sessions;

        switch (op) {
            case 0: { /* TP.CM_BAM announce */
                sess[slot].pgn = pgn;
                sess[slot].total_bytes = (uint16_t)(9U + (cur[1] & 0x3fU));
                sess[slot].rx_bytes = 0;
                sess[slot].next_seq = 1;
                sess[slot].state = 1;
                sess[slot].hash = pgn ^ cfg.bam_gap_ms;
                int r = sub_0010b850(sa_claimed, slot, pgn, 1U);
                acc ^= (uint32_t)r;
                break;
            }
            case 1: { /* TP.CM_RTS request to send */
                sess[slot].pgn = pgn;
                sess[slot].total_bytes = (uint16_t)(16U + (cur[1] & 0x7fU));
                sess[slot].rx_bytes = 0;
                sess[slot].next_seq = 1;
                sess[slot].state = 2;
                int r = sub_0010b850(sa_claimed, slot, pgn, cfg.cts_window);
                acc += (uint32_t)r ^ prio;
                if (tx_pos + 4 <= tx_len) {
                    tx_buf[tx_pos++] = 0x11U;
                    tx_buf[tx_pos++] = (uint8_t)cfg.cts_window;
                    tx_buf[tx_pos++] = 1U;
                    tx_buf[tx_pos++] = (uint8_t)slot;
                }
                break;
            }
            case 2: { /* TP.CM_CTS clear to send */
                uint8_t win = (cur[1] & 0x07U) + 1U;
                sess[slot].state = 3;
                sess[slot].next_seq = (uint8_t)((cur[4] >> 4) + 1U);
                acc ^= (pgn << 3) | win;
                break;
            }
            case 3: { /* TP.DT data transfer packet */
                if (sess[slot].state == 0) {
                    aborted++;
                } else {
                    int data_n = plen - 5;
                    for (int k = 0; k < data_n; k++) {
                        sess[slot].hash = (sess[slot].hash * 131U) ^ cur[5 + k];
                    }
                    sess[slot].rx_bytes += (uint16_t)data_n;
                    sess[slot].next_seq++;
                    if (sess[slot].rx_bytes >= sess[slot].total_bytes) {
                        int r = sub_0010b860(sa_claimed, sess[slot].pgn, sess[slot].rx_bytes, sess[slot].hash);
                        acc ^= (uint32_t)r;
                        sess[slot].state = 4;
                        completed++;
                    }
                }
                break;
            }
            case 4: { /* TP.CM_EndOfMsgACK */
                if (sess[slot].state != 0) {
                    int r = sub_0010b860(sa_claimed, sess[slot].pgn, sess[slot].rx_bytes, sess[slot].hash ^ 0xaaU);
                    acc += (uint32_t)r;
                    sess[slot].state = 0;
                    completed++;
                }
                break;
            }
            case 5: { /* TP.CM_Abort */
                sess[slot].state = 0;
                sess[slot].rx_bytes = 0;
                aborted++;
                int r = sub_0010b850(sa_claimed, slot, pgn, 0xffU);
                acc ^= (uint32_t)r;
                break;
            }
            case 6: { /* Address Claimed (PGN 0xEE00) contention */
                uint32_t peer_name = pgn ^ ((uint32_t)cur[4] << 16);
                if (peer_name < cfg.ecu_name_lo) {
                    cfg.preferred_sa = (cfg.preferred_sa + 1U) & 0xfdU;
                    sa_claimed = sub_0010b840(cfg.preferred_sa, cfg.ecu_name_lo, 1U);
                }
                acc ^= peer_name + (uint32_t)sa_claimed;
                break;
            }
            case 7: { /* Request PGN (0xEA00) */
                if (pgn == cfg.diag_pgn || cfg.promisc) {
                    if (tx_pos + 4 <= tx_len) {
                        tx_buf[tx_pos++] = (uint8_t)(pgn >> 8);
                        tx_buf[tx_pos++] = (uint8_t)(pgn & 0xffU);
                        tx_buf[tx_pos++] = (uint8_t)sa_claimed;
                        tx_buf[tx_pos++] = (uint8_t)prio;
                    }
                    acc += pgn * 7U;
                }
                break;
            }
            case 8: { /* DM1 active diagnostic trouble code */
                uint32_t spn = ((uint32_t)cur[2] << 8) | cur[3];
                uint32_t fmi = cur[4] & 0x1fU;
                int r = sub_0010b860(sa_claimed, cfg.diag_pgn, spn, fmi);
                acc ^= (uint32_t)r + (spn ^ fmi);
                break;
            }
            case 9: { /* Retry stalled CTS session */
                if (sess[slot].state == 2 && retries < cfg.retry_limit) {
                    retries++;
                    int r = sub_0010b850(sa_claimed, slot, sess[slot].pgn, retries);
                    acc += (uint32_t)r;
                }
                break;
            }
            case 10: { /* Broadcast status snapshot */
                if (tx_pos + 4 <= tx_len) {
                    tx_buf[tx_pos++] = (uint8_t)completed;
                    tx_buf[tx_pos++] = (uint8_t)aborted;
                    tx_buf[tx_pos++] = (uint8_t)retries;
                    tx_buf[tx_pos++] = (uint8_t)sa_claimed;
                }
                acc ^= (completed << 16) | (aborted << 8) | retries;
                break;
            }
            case 11: { /* Sweep & age idle sessions */
                uint32_t active = 0;
                for (uint32_t s = 0; s < cfg.max_sessions; s++) {
                    if (sess[s].state != 0) {
                        active++;
                        sess[s].hash ^= (s + 1U) * 19U;
                    }
                }
                acc += active * 41U;
                break;
            }
            default: {
                aborted++;
                acc ^= ((uint32_t)op << 24) | pgn;
                break;
            }
        }

        cur += plen;
        rem -= plen;
    }

    /* Stage 5: Finalize & emit summary */
    uint32_t sess_digest = 0;
    for (int s = 0; s < 16; s++) {
        sess_digest = (sess_digest * 17U) ^ sess[s].hash ^ sess[s].rx_bytes;
    }
    int fin = sub_0010b860(sa_claimed, cfg.pgn_filter, completed ^ aborted, sess_digest);
    acc ^= (uint32_t)fin + (bam_cnt << 10);

    if (tx_pos + 4 <= tx_len) {
        tx_buf[tx_pos++] = (uint8_t)(acc >> 24);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 16);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 8);
        tx_buf[tx_pos++] = (uint8_t)(acc & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010b840(uint32_t pref_sa, uint32_t name_lo, uint32_t auto_claim);
extern int sub_0010b850(int sa, uint32_t slot, uint32_t pgn, uint32_t ctrl);
extern int sub_0010b860(int sa, uint32_t pgn, uint32_t len, uint32_t digest);
""",
        mock_impl_c="""
int sub_0010b840(uint32_t pref_sa, uint32_t name_lo, uint32_t auto_claim) {
    int sa = (int)((pref_sa + (name_lo & 0x1fU) + auto_claim) & 0xfdU);
    __rosetta_trace_record(0xb840U, (uint64_t)pref_sa, (uint64_t)name_lo, (uint64_t)(uint32_t)sa);
    return sa;
}
int sub_0010b850(int sa, uint32_t slot, uint32_t pgn, uint32_t ctrl) {
    uint32_t r = ((uint32_t)sa * 23U) ^ (slot * 17U) ^ pgn ^ (ctrl << 5);
    __rosetta_trace_record(0xb850U, (uint64_t)slot, (uint64_t)pgn, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
int sub_0010b860(int sa, uint32_t pgn, uint32_t len, uint32_t digest) {
    uint32_t r = ((uint32_t)sa + len * 7U) ^ pgn ^ digest;
    __rosetta_trace_record(0xb860U, (uint64_t)pgn, (uint64_t)len, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010b840": "Perform SAE J1939 address claim negotiation for preferred source address",
            "sub_0010b850": "Update or abort J1939 BAM/RTS/CTS transport session state",
            "sub_0010b860": "Dispatch reassembled J1939 PGN payload or DM1 diagnostic frame",
        },
        tags=["v10_large_daemon_main", "xlarge", "j1939", "dev"],
    ))

    return items


def get_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # Eval 1: BLE GATT Server Daemon (ble_gatt_daemon_main)
    items.append(_make_xl_item(
        "v10_xl_ble_gatt_daemon_main",
        "ble_gatt_daemon_main",
        """
int ble_gatt_daemon_main(const char *cli_args, const uint8_t *rx_buf, int rx_len, uint8_t *tx_buf, int tx_len, int flags) {
    if (!rx_buf || rx_len < 8 || !tx_buf || tx_len < 32) return -1;

    struct ble_gatt_cfg {
        uint32_t hci_dev;
        uint32_t mtu;
        uint32_t adv_interval_ms;
        uint32_t conn_timeout_ms;
        uint32_t sec_level;
        uint32_t max_conns;
        uint32_t notify_budget;
        uint32_t phy_mask;
        uint32_t privacy_en;
        uint32_t bond_en;
        uint32_t svc_uuid16;
        uint32_t mode;
    } cfg;
    cfg.hci_dev = 0U;
    cfg.mtu = 247U;
    cfg.adv_interval_ms = 100U;
    cfg.conn_timeout_ms = 4000U;
    cfg.sec_level = 2U;
    cfg.max_conns = 4U;
    cfg.notify_budget = 32U;
    cfg.phy_mask = 0x03U;
    cfg.privacy_en = 1U;
    cfg.bond_en = 1U;
    cfg.svc_uuid16 = 0x180dU;
    cfg.mode = (uint32_t)(flags & 0xff);

    /* Stage 1: getopt-style CLI parser */
    if (cli_args) {
        int i = 0;
        while (cli_args[i] != '\\0' && i < 256) {
            if (cli_args[i] == '-' && cli_args[i + 1] != '\\0') {
                char opt = cli_args[i + 1];
                i += 2;
                while (cli_args[i] == ' ' || cli_args[i] == '=') i++;
                uint32_t val = 0;
                int digits = 0;
                while (cli_args[i] >= '0' && cli_args[i] <= '9' && digits < 7) {
                    val = val * 10U + (uint32_t)(cli_args[i] - '0');
                    i++;
                    digits++;
                }
                if (opt == 'i') {
                    cfg.hci_dev = val & 7U;
                } else if (opt == 'm') {
                    cfg.mtu = (val >= 23U && val <= 517U) ? val : 247U;
                } else if (opt == 'a') {
                    cfg.adv_interval_ms = (val >= 20U && val <= 4000U) ? val : 100U;
                } else if (opt == 't') {
                    cfg.conn_timeout_ms = (val >= 500U && val <= 32000U) ? val : 4000U;
                } else if (opt == 's') {
                    cfg.sec_level = val & 3U;
                } else if (opt == 'c') {
                    cfg.max_conns = (val >= 1U && val <= 8U) ? val : 4U;
                } else if (opt == 'n') {
                    cfg.notify_budget = (val >= 4U && val <= 256U) ? val : 32U;
                } else if (opt == 'p') {
                    cfg.phy_mask = (val & 7U) ? (val & 7U) : 3U;
                } else if (opt == 'r') {
                    cfg.privacy_en = val & 1U;
                } else if (opt == 'b') {
                    cfg.bond_en = val & 1U;
                } else if (opt == 'u') {
                    cfg.svc_uuid16 = val & 0xffffU;
                } else if (opt == 'f') {
                    cfg.mode ^= (val & 0xffU);
                }
            } else {
                i++;
            }
        }
    }

    /* Stage 2: GATT attribute handle table + ATT bearer open */
    struct gatt_attr {
        uint16_t handle;
        uint16_t uuid16;
        uint8_t perms;
        uint8_t ccc_bits;
        uint8_t val_len;
        uint8_t dirty;
        uint32_t value;
    } attrs[16];
    for (int a = 0; a < 16; a++) {
        attrs[a].handle = (uint16_t)(0x0010 + a * 2);
        attrs[a].uuid16 = (uint16_t)(cfg.svc_uuid16 + a);
        attrs[a].perms = (uint8_t)((a & 1) ? 0x07 : 0x03);
        attrs[a].ccc_bits = 0;
        attrs[a].val_len = 4;
        attrs[a].dirty = 0;
        attrs[a].value = 0x2000U + (uint32_t)a * 0x111U;
    }

    int bearer = sub_0010b880(cfg.hci_dev, cfg.mtu, cfg.phy_mask, cfg.sec_level);
    if (bearer < 0) return -2;

    /* Stage 3: Pass 1 pre-scan of ATT PDUs */
    const uint8_t *cur = rx_buf;
    int rem = rx_len;
    uint32_t op_mask = 0;
    uint32_t pdu_cnt = 0;
    uint32_t write_cnt = 0;
    uint32_t pre_hash = (uint32_t)bearer ^ cfg.svc_uuid16;

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        op_mask |= (1U << op);
        pdu_cnt++;
        if (op == 3U || op == 4U || op == 5U) write_cnt++;
        for (int k = 0; k < plen; k++) {
            pre_hash = ((pre_hash << 3) ^ cur[k]) + 0x27d4U;
        }
        cur += plen;
        rem -= plen;
    }
    if (pdu_cnt == 0) return -3;

    /* Stage 4: Pass 2 cursor reset + 12-case ATT/GATT switch */
    cur = rx_buf;
    rem = rx_len;
    int tx_pos = 0;
    uint32_t acc = pre_hash ^ op_mask;
    uint32_t notified = 0;
    uint32_t denied = 0;
    uint32_t neg_mtu = cfg.mtu;

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        uint8_t conn_id = (cur[0] >> 4) & 0x07U;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        uint32_t slot = cur[2] & 0x0fU;
        uint32_t req_sec = (cur[2] >> 4) & 0x03U;
        uint32_t arg_word = ((uint32_t)cur[3] << 8) | (uint32_t)(plen > 4 ? cur[4] : 0U);

        switch (op) {
            case 0: { /* ATT Exchange MTU Request */
                uint32_t client_mtu = 23U + (arg_word & 0x1ffU);
                if (client_mtu < neg_mtu) neg_mtu = client_mtu;
                if (tx_pos + 3 <= tx_len) {
                    tx_buf[tx_pos++] = 0x03U;
                    tx_buf[tx_pos++] = (uint8_t)(neg_mtu & 0xffU);
                    tx_buf[tx_pos++] = (uint8_t)(neg_mtu >> 8);
                }
                acc ^= neg_mtu * 13U;
                break;
            }
            case 1: { /* ATT Find Information / Discover Characteristics */
                int r = sub_0010b890(bearer, attrs[slot].handle, attrs[slot].uuid16, 0U);
                acc += (uint32_t)r;
                if (tx_pos + 4 <= tx_len) {
                    tx_buf[tx_pos++] = (uint8_t)(attrs[slot].handle & 0xffU);
                    tx_buf[tx_pos++] = (uint8_t)(attrs[slot].handle >> 8);
                    tx_buf[tx_pos++] = (uint8_t)(attrs[slot].uuid16 & 0xffU);
                    tx_buf[tx_pos++] = (uint8_t)(attrs[slot].uuid16 >> 8);
                }
                break;
            }
            case 2: { /* ATT Read Request */
                if ((attrs[slot].perms & 1U) == 0U || req_sec < (cfg.sec_level & 1U)) {
                    denied++;
                } else {
                    uint32_t v = attrs[slot].value;
                    if (tx_pos + 4 <= tx_len) {
                        tx_buf[tx_pos++] = (uint8_t)(v & 0xffU);
                        tx_buf[tx_pos++] = (uint8_t)(v >> 8);
                        tx_buf[tx_pos++] = (uint8_t)(v >> 16);
                        tx_buf[tx_pos++] = (uint8_t)(v >> 24);
                    }
                    acc ^= v + slot;
                }
                break;
            }
            case 3: { /* ATT Write Request */
                if ((attrs[slot].perms & 2U) == 0U) {
                    denied++;
                } else {
                    uint32_t nv = arg_word;
                    for (int k = 4; k < plen; k++) {
                        nv = (nv * 31U) ^ cur[k];
                    }
                    attrs[slot].value = nv;
                    attrs[slot].dirty = 1;
                    int r = sub_0010b890(bearer, attrs[slot].handle, nv, 1U);
                    acc ^= (uint32_t)r;
                }
                break;
            }
            case 4: { /* ATT Write Command (no response) */
                attrs[slot].value ^= (arg_word << 4) | conn_id;
                attrs[slot].dirty = 1;
                acc += attrs[slot].value & 0xffffU;
                break;
            }
            case 5: { /* CCCD Enable/Disable Notifications & Indications */
                attrs[slot].ccc_bits = cur[3] & 0x03U;
                int r = sub_0010b890(bearer, attrs[slot].handle, attrs[slot].ccc_bits, 2U);
                acc ^= (uint32_t)r + ((uint32_t)attrs[slot].ccc_bits << 8);
                break;
            }
            case 6: { /* Send Handle Value Notification */
                if ((attrs[slot].ccc_bits & 1U) && notified < cfg.notify_budget) {
                    int r = sub_0010b8a0(bearer, conn_id, attrs[slot].handle, attrs[slot].value);
                    acc += (uint32_t)r;
                    attrs[slot].dirty = 0;
                    notified++;
                } else {
                    denied++;
                }
                break;
            }
            case 7: { /* Send Handle Value Indication */
                if ((attrs[slot].ccc_bits & 2U) && notified < cfg.notify_budget) {
                    int r = sub_0010b8a0(bearer, conn_id | 0x80U, attrs[slot].handle, attrs[slot].value);
                    acc ^= (uint32_t)r;
                    notified++;
                } else {
                    denied++;
                }
                break;
            }
            case 8: { /* Prepare/Execute Write Queue flush */
                uint32_t flushed = 0;
                for (int a = 0; a < 16; a++) {
                    if (attrs[a].dirty) {
                        attrs[a].dirty = 0;
                        flushed++;
                        acc ^= attrs[a].value;
                    }
                }
                acc += flushed * 19U;
                break;
            }
            case 9: { /* Connection parameter update */
                cfg.adv_interval_ms = 20U + (arg_word & 0x3ffU);
                if (conn_id >= cfg.max_conns) denied++;
                acc ^= cfg.adv_interval_ms + conn_id;
                break;
            }
            case 10: { /* Security / Bond elevation */
                if (cfg.bond_en && req_sec <= 3U) {
                    cfg.sec_level = req_sec;
                    int r = sub_0010b890(bearer, 0xffffU, cfg.sec_level, cfg.privacy_en);
                    acc ^= (uint32_t)r;
                }
                break;
            }
            case 11: { /* Read Multiple Variable Handles */
                uint32_t agg = 0;
                for (int a = 0; a < 4; a++) {
                    uint32_t idx = (slot + (uint32_t)a) & 0x0fU;
                    agg = (agg * 17U) ^ attrs[idx].value;
                }
                acc ^= agg;
                break;
            }
            default: {
                denied++;
                acc ^= ((uint32_t)op << 20) | arg_word;
                break;
            }
        }

        cur += plen;
        rem -= plen;
    }

    /* Stage 5: Post-dispatch attribute digest, dirty flush & teardown */
    uint32_t db_hash = 0;
    uint32_t dirty_rem = 0;
    for (int a = 0; a < 16; a++) {
        db_hash = (db_hash * 33U) ^ attrs[a].value ^ attrs[a].ccc_bits;
        if (attrs[a].dirty && (attrs[a].ccc_bits & 3U)) {
            int nret = sub_0010b8a0(bearer, (uint32_t)a, attrs[a].handle, attrs[a].value);
            acc ^= (uint32_t)nret;
            attrs[a].dirty = 0;
            dirty_rem++;
        }
        if (tx_pos + 2 <= tx_len && (attrs[a].ccc_bits != 0)) {
            tx_buf[tx_pos++] = (uint8_t)(attrs[a].handle & 0xffU);
            tx_buf[tx_pos++] = attrs[a].ccc_bits;
        }
    }
    int fin = sub_0010b8a0(bearer, 0xffU, notified ^ denied ^ dirty_rem, db_hash);
    acc ^= (uint32_t)fin + (write_cnt << 9) + (neg_mtu << 3);
    if (tx_pos + 4 <= tx_len) {
        tx_buf[tx_pos++] = (uint8_t)(acc >> 24);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 16);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 8);
        tx_buf[tx_pos++] = (uint8_t)(acc & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010b880(uint32_t hci_dev, uint32_t mtu, uint32_t phy_mask, uint32_t sec_lvl);
extern int sub_0010b890(int bearer, uint32_t handle, uint32_t val, uint32_t op_kind);
extern int sub_0010b8a0(int bearer, uint32_t conn_id, uint32_t handle, uint32_t payload);
""",
        mock_impl_c="""
int sub_0010b880(uint32_t hci_dev, uint32_t mtu, uint32_t phy_mask, uint32_t sec_lvl) {
    int b = (int)((hci_dev * 11U + mtu + phy_mask * 5U + sec_lvl) & 0x3ffU) + 1;
    __rosetta_trace_record(0xb880U, (uint64_t)hci_dev, (uint64_t)mtu, (uint64_t)(uint32_t)b);
    return b;
}
int sub_0010b890(int bearer, uint32_t handle, uint32_t val, uint32_t op_kind) {
    uint32_t r = ((uint32_t)bearer * 13U) ^ (handle * 7U) ^ val ^ (op_kind << 4);
    __rosetta_trace_record(0xb890U, (uint64_t)handle, (uint64_t)val, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
int sub_0010b8a0(int bearer, uint32_t conn_id, uint32_t handle, uint32_t payload) {
    uint32_t r = ((uint32_t)bearer + conn_id * 19U) ^ handle ^ (payload * 3U);
    __rosetta_trace_record(0xb8a0U, (uint64_t)conn_id, (uint64_t)handle, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010b880": "Open BLE HCI/L2CAP ATT bearer with MTU, PHY, and security level",
            "sub_0010b890": "Validate or update GATT attribute table entry or security state",
            "sub_0010b8a0": "Transmit BLE ATT notification, indication, or final digest",
        },
        tags=["v10_large_daemon_main", "xlarge", "ble_gatt", "eval"],
    ))

    # Eval 2: Zigbee 3.0 PAN Coordinator Daemon (zigbee_coord_main)
    items.append(_make_xl_item(
        "v10_xl_zigbee_coord_main",
        "zigbee_coord_main",
        """
int zigbee_coord_main(const char *cli_args, const uint8_t *rx_buf, int rx_len, uint8_t *tx_buf, int tx_len, int flags) {
    if (!rx_buf || rx_len < 8 || !tx_buf || tx_len < 32) return -1;

    struct zbee_cfg {
        uint32_t channel;
        uint32_t pan_id;
        uint32_t tx_power_dbm;
        uint32_t permit_join_s;
        uint32_t max_children;
        uint32_t lqi_thresh;
        uint32_t nwk_key_seq;
        uint32_t beacon_order;
        uint32_t tc_policy;
        uint32_t aps_retries;
        uint32_t zcl_profile;
        uint32_t mode;
    } cfg;
    cfg.channel = 15U;
    cfg.pan_id = 0x1a62U;
    cfg.tx_power_dbm = 8U;
    cfg.permit_join_s = 60U;
    cfg.max_children = 16U;
    cfg.lqi_thresh = 80U;
    cfg.nwk_key_seq = 1U;
    cfg.beacon_order = 15U;
    cfg.tc_policy = 1U;
    cfg.aps_retries = 3U;
    cfg.zcl_profile = 0x0104U;
    cfg.mode = (uint32_t)(flags & 0xff);

    /* Stage 1: getopt-style CLI parser */
    if (cli_args) {
        int i = 0;
        while (cli_args[i] != '\\0' && i < 256) {
            if (cli_args[i] == '-' && cli_args[i + 1] != '\\0') {
                char opt = cli_args[i + 1];
                i += 2;
                while (cli_args[i] == ' ' || cli_args[i] == '=') i++;
                uint32_t val = 0;
                int digits = 0;
                while (cli_args[i] >= '0' && cli_args[i] <= '9' && digits < 7) {
                    val = val * 10U + (uint32_t)(cli_args[i] - '0');
                    i++;
                    digits++;
                }
                if (opt == 'c') {
                    cfg.channel = (val >= 11U && val <= 26U) ? val : 15U;
                } else if (opt == 'p') {
                    cfg.pan_id = (val & 0xffffU) ? (val & 0xffffU) : 0x1a62U;
                } else if (opt == 'w') {
                    cfg.tx_power_dbm = (val <= 20U) ? val : 8U;
                } else if (opt == 'j') {
                    cfg.permit_join_s = (val <= 255U) ? val : 60U;
                } else if (opt == 'n') {
                    cfg.max_children = (val >= 2U && val <= 16U) ? val : 16U;
                } else if (opt == 'q') {
                    cfg.lqi_thresh = val & 0xffU;
                } else if (opt == 'k') {
                    cfg.nwk_key_seq = val & 0xffU;
                } else if (opt == 'b') {
                    cfg.beacon_order = val & 0x0fU;
                } else if (opt == 't') {
                    cfg.tc_policy = val & 3U;
                } else if (opt == 'r') {
                    cfg.aps_retries = (val >= 1U && val <= 7U) ? val : 3U;
                } else if (opt == 'z') {
                    cfg.zcl_profile = val & 0xffffU;
                } else if (opt == 'm') {
                    cfg.mode ^= (val & 0xffU);
                }
            } else {
                i++;
            }
        }
    }

    /* Stage 2: NWK neighbor/routing table + PAN coordinator start */
    struct zbee_node {
        uint16_t short_addr;
        uint16_t next_hop;
        uint8_t lqi;
        uint8_t depth;
        uint8_t state;
        uint8_t seq;
        uint32_t last_cluster;
    } nodes[16];
    for (int n = 0; n < 16; n++) {
        nodes[n].short_addr = (uint16_t)(0x1000 + n * 0x10);
        nodes[n].next_hop = 0x0000;
        nodes[n].lqi = (uint8_t)(120 + n * 4);
        nodes[n].depth = (uint8_t)((n & 3) + 1);
        nodes[n].state = 1;
        nodes[n].seq = 0;
        nodes[n].last_cluster = 0x0006U;
    }

    int pan_fd = sub_0010b8c0(cfg.channel, cfg.pan_id, cfg.tx_power_dbm, cfg.permit_join_s);
    if (pan_fd < 0) return -2;

    /* Stage 3: Pass 1 pre-scan */
    const uint8_t *cur = rx_buf;
    int rem = rx_len;
    uint32_t op_mask = 0;
    uint32_t frame_cnt = 0;
    uint32_t weak_cnt = 0;
    uint32_t pre_crc = (uint32_t)pan_fd ^ cfg.pan_id;

    while (rem >= 5) {
        uint8_t op = cur[0] & 0x0fU;
        int plen = 5 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        op_mask |= (1U << op);
        frame_cnt++;
        if (cur[4] < cfg.lqi_thresh) weak_cnt++;
        for (int k = 0; k < plen; k++) {
            pre_crc = (pre_crc * 31U) ^ cur[k];
        }
        cur += plen;
        rem -= plen;
    }
    if (frame_cnt == 0) return -3;

    /* Stage 4: Pass 2 cursor reset + 12-case Zigbee NWK/APS/ZCL switch */
    cur = rx_buf;
    rem = rx_len;
    int tx_pos = 0;
    uint32_t acc = pre_crc ^ op_mask;
    uint32_t joined = 0;
    uint32_t routed = 0;
    uint32_t dropped = 0;

    while (rem >= 5) {
        uint8_t op = cur[0] & 0x0fU;
        uint8_t ep = (cur[0] >> 4) & 0x0fU;
        int plen = 5 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        uint16_t cluster = (uint16_t)(((uint32_t)cur[2] << 8) | cur[3]);
        uint8_t lqi = cur[4];
        uint32_t slot = (uint32_t)(cur[2] & 0x0fU);
        if (slot >= cfg.max_children) slot %= cfg.max_children;

        switch (op) {
            case 0: { /* Beacon / Permit-Join Association Request */
                if (cfg.permit_join_s == 0U || lqi < cfg.lqi_thresh) {
                    dropped++;
                } else {
                    nodes[slot].short_addr = (uint16_t)(0x2000U + (cluster & 0x0fffU));
                    nodes[slot].lqi = lqi;
                    nodes[slot].state = 2;
                    joined++;
                    int r = sub_0010b8d0(pan_fd, slot, nodes[slot].short_addr, lqi);
                    acc ^= (uint32_t)r;
                }
                break;
            }
            case 1: { /* NWK Route Discovery */
                nodes[slot].next_hop = (uint16_t)(cluster & 0x7fffU);
                nodes[slot].lqi = lqi;
                int r = sub_0010b8d0(pan_fd, slot, nodes[slot].next_hop, 1U);
                acc += (uint32_t)r;
                routed++;
                break;
            }
            case 2: { /* APS Unicast Data Frame */
                if (nodes[slot].state == 0) {
                    dropped++;
                } else {
                    nodes[slot].seq++;
                    nodes[slot].last_cluster = cluster;
                    int r = sub_0010b8e0(pan_fd, nodes[slot].short_addr, cluster, (uint32_t)(plen - 5));
                    acc ^= (uint32_t)r + ep;
                    routed++;
                    if (tx_pos + 4 <= tx_len) {
                        tx_buf[tx_pos++] = (uint8_t)(nodes[slot].short_addr >> 8);
                        tx_buf[tx_pos++] = (uint8_t)(nodes[slot].short_addr & 0xffU);
                        tx_buf[tx_pos++] = cur[2];
                        tx_buf[tx_pos++] = cur[3];
                    }
                }
                break;
            }
            case 3: { /* ZCL On/Off or Level Control Command */
                uint32_t cmd_val = (plen > 5) ? cur[5] : ep;
                int r = sub_0010b8e0(pan_fd, nodes[slot].short_addr, 0x0006U, cmd_val);
                acc += (uint32_t)r ^ cluster;
                break;
            }
            case 4: { /* ZCL Report Attributes */
                uint32_t attr_acc = cluster;
                for (int k = 5; k < plen; k++) {
                    attr_acc = (attr_acc * 17U) ^ cur[k];
                }
                nodes[slot].last_cluster = attr_acc & 0xffffU;
                acc ^= attr_acc;
                break;
            }
            case 5: { /* Trust Center NWK Key Switch */
                if (cfg.tc_policy != 0U) {
                    cfg.nwk_key_seq = (cfg.nwk_key_seq + 1U) & 0xffU;
                    int r = sub_0010b8d0(pan_fd, 0xffU, cfg.nwk_key_seq, cfg.pan_id);
                    acc ^= (uint32_t)r;
                }
                break;
            }
            case 6: { /* NWK Leave / Child Eviction */
                nodes[slot].state = 0;
                nodes[slot].lqi = 0;
                dropped++;
                int r = sub_0010b8d0(pan_fd, slot, 0U, 0xffU);
                acc += (uint32_t)r;
                break;
            }
            case 7: { /* Link Status LQI Refresh */
                nodes[slot].lqi = (uint8_t)(((uint32_t)nodes[slot].lqi + lqi) >> 1);
                acc ^= ((uint32_t)nodes[slot].lqi << 8) | slot;
                break;
            }
            case 8: { /* ZDO Active Endpoint / Simple Descriptor */
                if (tx_pos + 4 <= tx_len) {
                    tx_buf[tx_pos++] = ep;
                    tx_buf[tx_pos++] = (uint8_t)(cfg.zcl_profile >> 8);
                    tx_buf[tx_pos++] = (uint8_t)(cfg.zcl_profile & 0xffU);
                    tx_buf[tx_pos++] = nodes[slot].depth;
                }
                acc += cfg.zcl_profile ^ ep;
                break;
            }
            case 9: { /* Permit Join Timer Update */
                cfg.permit_join_s = lqi;
                acc ^= (cfg.permit_join_s << 4) | cfg.channel;
                break;
            }
            case 10: { /* APS ACK / Retry accounting */
                uint32_t retry_c = (uint32_t)(cur[1] >> 4) & 0x07U;
                if (retry_c > cfg.aps_retries) {
                    dropped++;
                } else {
                    routed++;
                }
                acc ^= (retry_c << 12) | cluster;
                break;
            }
            case 11: { /* Neighbor Table Sweep */
                uint32_t alive = 0;
                for (uint32_t n = 0; n < cfg.max_children; n++) {
                    if (nodes[n].state != 0 && nodes[n].lqi >= cfg.lqi_thresh) {
                        alive++;
                    }
                }
                acc += alive * 37U;
                break;
            }
            default: {
                dropped++;
                acc ^= ((uint32_t)op << 20) | cluster;
                break;
            }
        }

        cur += plen;
        rem -= plen;
    }

    /* Stage 5: Finalize PAN telemetry */
    uint32_t tbl_sum = 0;
    for (int n = 0; n < 16; n++) {
        tbl_sum = (tbl_sum * 19U) ^ nodes[n].short_addr ^ nodes[n].lqi ^ nodes[n].last_cluster;
    }
    int fin = sub_0010b8e0(pan_fd, cfg.pan_id, joined ^ routed, tbl_sum);
    acc ^= (uint32_t)fin + (weak_cnt << 8);

    if (tx_pos + 4 <= tx_len) {
        tx_buf[tx_pos++] = (uint8_t)(acc >> 24);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 16);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 8);
        tx_buf[tx_pos++] = (uint8_t)(acc & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010b8c0(uint32_t channel, uint32_t pan_id, uint32_t tx_pwr, uint32_t permit_join);
extern int sub_0010b8d0(int pan_fd, uint32_t slot, uint32_t addr, uint32_t meta);
extern int sub_0010b8e0(int pan_fd, uint32_t dst_addr, uint32_t cluster, uint32_t arg);
""",
        mock_impl_c="""
int sub_0010b8c0(uint32_t channel, uint32_t pan_id, uint32_t tx_pwr, uint32_t permit_join) {
    int fd = (int)((channel * 13U + (pan_id & 0xffU) + tx_pwr + permit_join) & 0x3ffU) + 1;
    __rosetta_trace_record(0xb8c0U, (uint64_t)channel, (uint64_t)pan_id, (uint64_t)(uint32_t)fd);
    return fd;
}
int sub_0010b8d0(int pan_fd, uint32_t slot, uint32_t addr, uint32_t meta) {
    uint32_t r = ((uint32_t)pan_fd * 17U) ^ (slot * 29U) ^ addr ^ (meta << 3);
    __rosetta_trace_record(0xb8d0U, (uint64_t)slot, (uint64_t)addr, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
int sub_0010b8e0(int pan_fd, uint32_t dst_addr, uint32_t cluster, uint32_t arg) {
    uint32_t r = ((uint32_t)pan_fd + dst_addr * 7U) ^ (cluster * 5U) ^ arg;
    __rosetta_trace_record(0xb8e0U, (uint64_t)dst_addr, (uint64_t)cluster, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010b8c0": "Start IEEE 802.15.4 Zigbee PAN coordinator on channel and PAN ID",
            "sub_0010b8d0": "Update Zigbee NWK neighbor/routing table or Trust Center key",
            "sub_0010b8e0": "Transmit Zigbee APS/ZCL cluster frame or finalize PAN telemetry",
        },
        tags=["v10_large_daemon_main", "xlarge", "zigbee", "eval"],
    ))

    # Eval 3: OBD-II / ISO-15765 Diagnostic Scanner Daemon (obd2_scanner_main)
    items.append(_make_xl_item(
        "v10_xl_obd2_scanner_main",
        "obd2_scanner_main",
        """
int obd2_scanner_main(const char *cli_args, const uint8_t *rx_buf, int rx_len, uint8_t *tx_buf, int tx_len, int flags) {
    if (!rx_buf || rx_len < 8 || !tx_buf || tx_len < 32) return -1;

    struct obd_cfg {
        uint32_t proto_id;
        uint32_t req_id;
        uint32_t resp_id;
        uint32_t p2_timeout_ms;
        uint32_t poll_hz;
        uint32_t vin_req;
        uint32_t clear_dtc;
        uint32_t freeze_en;
        uint32_t max_pids;
        uint32_t ext_addr;
        uint32_t pad_byte;
        uint32_t mode;
    } cfg;
    cfg.proto_id = 6U;
    cfg.req_id = 0x7dfU;
    cfg.resp_id = 0x7e8U;
    cfg.p2_timeout_ms = 50U;
    cfg.poll_hz = 10U;
    cfg.vin_req = 1U;
    cfg.clear_dtc = 0U;
    cfg.freeze_en = 1U;
    cfg.max_pids = 16U;
    cfg.ext_addr = 0U;
    cfg.pad_byte = 0x55U;
    cfg.mode = (uint32_t)(flags & 0xff);

    /* Stage 1: getopt-style CLI parser */
    if (cli_args) {
        int i = 0;
        while (cli_args[i] != '\\0' && i < 256) {
            if (cli_args[i] == '-' && cli_args[i + 1] != '\\0') {
                char opt = cli_args[i + 1];
                i += 2;
                while (cli_args[i] == ' ' || cli_args[i] == '=') i++;
                uint32_t val = 0;
                int digits = 0;
                while (cli_args[i] >= '0' && cli_args[i] <= '9' && digits < 7) {
                    val = val * 10U + (uint32_t)(cli_args[i] - '0');
                    i++;
                    digits++;
                }
                if (opt == 'p') {
                    cfg.proto_id = (val >= 1U && val <= 9U) ? val : 6U;
                } else if (opt == 'q') {
                    cfg.req_id = (val & 0x7ffU) ? (val & 0x7ffU) : 0x7dfU;
                } else if (opt == 'r') {
                    cfg.resp_id = (val & 0x7ffU) ? (val & 0x7ffU) : 0x7e8U;
                } else if (opt == 't') {
                    cfg.p2_timeout_ms = (val >= 10U && val <= 5000U) ? val : 50U;
                } else if (opt == 'z') {
                    cfg.poll_hz = (val >= 1U && val <= 100U) ? val : 10U;
                } else if (opt == 'v') {
                    cfg.vin_req = val & 1U;
                } else if (opt == 'c') {
                    cfg.clear_dtc = val & 1U;
                } else if (opt == 'f') {
                    cfg.freeze_en = val & 1U;
                } else if (opt == 'n') {
                    cfg.max_pids = (val >= 2U && val <= 16U) ? val : 16U;
                } else if (opt == 'e') {
                    cfg.ext_addr = val & 1U;
                } else if (opt == 'b') {
                    cfg.pad_byte = val & 0xffU;
                } else if (opt == 'm') {
                    cfg.mode ^= (val & 0xffU);
                }
            } else {
                i++;
            }
        }
    }

    /* Stage 2: PID & DTC cache table + ISO-TP link open */
    struct pid_entry {
        uint8_t sid;
        uint8_t pid;
        uint16_t raw_val;
        uint16_t min_val;
        uint16_t max_val;
        uint32_t samples;
    } pids[16];
    for (int p = 0; p < 16; p++) {
        pids[p].sid = 0x01;
        pids[p].pid = (uint8_t)(0x04 + p);
        pids[p].raw_val = 0;
        pids[p].min_val = 0xffff;
        pids[p].max_val = 0;
        pids[p].samples = 0;
    }

    int link = sub_0010b900(cfg.proto_id, cfg.req_id, cfg.resp_id, cfg.p2_timeout_ms);
    if (link < 0) return -2;

    /* Stage 3: Pass 1 pre-scan */
    const uint8_t *cur = rx_buf;
    int rem = rx_len;
    uint32_t op_mask = 0;
    uint32_t msg_cnt = 0;
    uint32_t dtc_cnt = 0;
    uint32_t pre_sum = (uint32_t)link ^ cfg.req_id;

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        op_mask |= (1U << op);
        msg_cnt++;
        if (op == 3U || op == 7U) dtc_cnt++;
        for (int k = 0; k < plen; k++) {
            pre_sum = (pre_sum * 29U) ^ cur[k];
        }
        cur += plen;
        rem -= plen;
    }
    if (msg_cnt == 0) return -3;

    /* Stage 4: Pass 2 cursor reset + 12-case OBD-II Service switch */
    cur = rx_buf;
    rem = rx_len;
    int tx_pos = 0;
    uint32_t acc = pre_sum ^ op_mask;
    uint32_t stored_dtcs = 0;
    uint32_t neg_resp = 0;

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        uint8_t ecu_idx = (cur[0] >> 4) & 0x07U;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        uint8_t pid_id = cur[2];
        uint16_t raw = (uint16_t)(((uint32_t)cur[3] << 8) | (uint32_t)(plen > 4 ? cur[4] : cfg.pad_byte));
        uint32_t slot = (uint32_t)(pid_id & 0x0fU);
        if (slot >= cfg.max_pids) slot %= cfg.max_pids;

        switch (op) {
            case 0: { /* Service 0x01: Show current data */
                pids[slot].sid = 0x01;
                pids[slot].pid = pid_id;
                pids[slot].raw_val = raw;
                if (raw < pids[slot].min_val) pids[slot].min_val = raw;
                if (raw > pids[slot].max_val) pids[slot].max_val = raw;
                pids[slot].samples++;
                int r = sub_0010b910(link, 0x01U, pid_id, raw);
                acc ^= (uint32_t)r;
                break;
            }
            case 1: { /* Service 0x02: Freeze-frame data */
                if (cfg.freeze_en) {
                    pids[slot].sid = 0x02;
                    pids[slot].raw_val = raw;
                    if (tx_pos + 4 <= tx_len) {
                        tx_buf[tx_pos++] = 0x42U;
                        tx_buf[tx_pos++] = pid_id;
                        tx_buf[tx_pos++] = (uint8_t)(raw >> 8);
                        tx_buf[tx_pos++] = (uint8_t)(raw & 0xffU);
                    }
                    acc += (uint32_t)raw * 7U + pid_id;
                }
                break;
            }
            case 2: { /* Service 0x03: Stored DTCs */
                stored_dtcs++;
                int r = sub_0010b910(link, 0x03U, ecu_idx, raw);
                acc ^= (uint32_t)r + raw;
                if (tx_pos + 3 <= tx_len) {
                    tx_buf[tx_pos++] = 0x43U;
                    tx_buf[tx_pos++] = (uint8_t)(raw >> 8);
                    tx_buf[tx_pos++] = (uint8_t)(raw & 0xffU);
                }
                break;
            }
            case 3: { /* Service 0x04: Clear DTCs and MIL */
                if (cfg.clear_dtc) {
                    stored_dtcs = 0;
                    int r = sub_0010b920(link, 0x04U, ecu_idx, 0U);
                    acc ^= (uint32_t)r;
                } else {
                    neg_resp++;
                }
                break;
            }
            case 4: { /* Service 0x05/0x06: O2 & On-board monitor test */
                uint32_t scaled = ((uint32_t)raw * cfg.poll_hz) ^ pid_id;
                acc = (acc * 13U) ^ scaled;
                break;
            }
            case 5: { /* Service 0x07: Pending DTCs */
                stored_dtcs += 1U + (cur[3] & 1U);
                int r = sub_0010b910(link, 0x07U, pid_id, raw);
                acc += (uint32_t)r;
                break;
            }
            case 6: { /* Service 0x09: Vehicle Information (VIN) */
                if (cfg.vin_req) {
                    uint32_t vin_h = cfg.resp_id;
                    for (int k = 2; k < plen; k++) {
                        vin_h = (vin_h * 33U) ^ cur[k];
                    }
                    acc ^= vin_h;
                }
                break;
            }
            case 7: { /* Service 0x0A: Permanent DTCs */
                int r = sub_0010b910(link, 0x0aU, ecu_idx, raw);
                acc ^= (uint32_t)r + (ecu_idx << 8);
                break;
            }
            case 8: { /* Negative Response (0x7F) handling */
                neg_resp++;
                if (neg_resp > 4U) {
                    cfg.p2_timeout_ms += 25U;
                }
                acc ^= (neg_resp << 16) | pid_id;
                break;
            }
            case 9: { /* Supported PID bitmask query */
                uint32_t mask = 0;
                for (uint32_t p = 0; p < cfg.max_pids; p++) {
                    if (pids[p].samples > 0U) mask |= (1U << p);
                }
                acc ^= mask;
                break;
            }
            case 10: { /* ECU TesterPresent keepalive */
                int r = sub_0010b920(link, 0x3eU, cfg.req_id, cfg.poll_hz);
                acc += (uint32_t)r;
                break;
            }
            case 11: { /* Reset min/max telemetry bounds */
                for (uint32_t p = 0; p < cfg.max_pids; p++) {
                    pids[p].min_val = pids[p].raw_val;
                    pids[p].max_val = pids[p].raw_val;
                }
                acc ^= (cfg.max_pids << 12) | stored_dtcs;
                break;
            }
            default: {
                neg_resp++;
                acc ^= ((uint32_t)op << 20) | raw;
                break;
            }
        }

        cur += plen;
        rem -= plen;
    }

    /* Stage 5: PID range audit, DTC summary & scan report commit */
    uint32_t pid_digest = 0;
    uint32_t span_total = 0;
    for (int p = 0; p < 16; p++) {
        pid_digest = (pid_digest * 17U) ^ pids[p].raw_val ^ pids[p].samples;
        if (pids[p].samples > 0U && pids[p].max_val >= pids[p].min_val) {
            uint32_t span = (uint32_t)(pids[p].max_val - pids[p].min_val);
            span_total += span;
            if (span > 0x0400U) {
                int aret = sub_0010b910(link, 0x08U, pids[p].pid, span);
                acc ^= (uint32_t)aret;
            }
            if (tx_pos + 3 <= tx_len) {
                tx_buf[tx_pos++] = pids[p].pid;
                tx_buf[tx_pos++] = (uint8_t)(span >> 8);
                tx_buf[tx_pos++] = (uint8_t)(span & 0xffU);
            }
        }
    }
    int fin = sub_0010b920(link, stored_dtcs ^ span_total, neg_resp, pid_digest);
    acc ^= (uint32_t)fin + (dtc_cnt << 11) + (cfg.p2_timeout_ms << 2);
    if (tx_pos + 4 <= tx_len) {
        tx_buf[tx_pos++] = (uint8_t)(acc >> 24);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 16);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 8);
        tx_buf[tx_pos++] = (uint8_t)(acc & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010b900(uint32_t proto_id, uint32_t req_id, uint32_t resp_id, uint32_t p2_ms);
extern int sub_0010b910(int link, uint32_t sid, uint32_t pid, uint32_t raw_val);
extern int sub_0010b920(int link, uint32_t arg1, uint32_t arg2, uint32_t digest);
""",
        mock_impl_c="""
int sub_0010b900(uint32_t proto_id, uint32_t req_id, uint32_t resp_id, uint32_t p2_ms) {
    int l = (int)((proto_id * 19U + (req_id & 0xffU) + (resp_id & 0xffU) + p2_ms) & 0x3ffU) + 1;
    __rosetta_trace_record(0xb900U, (uint64_t)proto_id, (uint64_t)req_id, (uint64_t)(uint32_t)l);
    return l;
}
int sub_0010b910(int link, uint32_t sid, uint32_t pid, uint32_t raw_val) {
    uint32_t r = ((uint32_t)link * 11U) ^ (sid << 8) ^ (pid * 7U) ^ raw_val;
    __rosetta_trace_record(0xb910U, (uint64_t)sid, (uint64_t)pid, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
int sub_0010b920(int link, uint32_t arg1, uint32_t arg2, uint32_t digest) {
    uint32_t r = ((uint32_t)link + arg1 * 23U) ^ (arg2 * 5U) ^ digest;
    __rosetta_trace_record(0xb920U, (uint64_t)arg1, (uint64_t)arg2, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010b900": "Initialize ISO-15765 / OBD-II diagnostic link with request/response IDs",
            "sub_0010b910": "Query or decode OBD-II PID telemetry or DTC fault record",
            "sub_0010b920": "Commit OBD-II scan report, clear DTCs, or send TesterPresent",
        },
        tags=["v10_large_daemon_main", "xlarge", "obd2", "eval"],
    ))

    # Eval 4: Camera MIPI-CSI2 ISP Pipeline Daemon (camera_isp_daemon_main)
    items.append(_make_xl_item(
        "v10_xl_camera_isp_daemon_main",
        "camera_isp_daemon_main",
        """
int camera_isp_daemon_main(const char *cli_args, const uint8_t *rx_buf, int rx_len, uint8_t *tx_buf, int tx_len, int flags) {
    if (!rx_buf || rx_len < 8 || !tx_buf || tx_len < 32) return -1;

    struct isp_cfg {
        uint32_t width;
        uint32_t height;
        uint32_t fps;
        uint32_t csi_lanes;
        uint32_t bayer_fmt;
        uint32_t ae_target;
        uint32_t awb_mode;
        uint32_t hdr_en;
        uint32_t nr_strength;
        uint32_t sharp_lvl;
        uint32_t dma_rings;
        uint32_t mode;
    } cfg;
    cfg.width = 1920U;
    cfg.height = 1080U;
    cfg.fps = 30U;
    cfg.csi_lanes = 4U;
    cfg.bayer_fmt = 10U;
    cfg.ae_target = 128U;
    cfg.awb_mode = 1U;
    cfg.hdr_en = 0U;
    cfg.nr_strength = 4U;
    cfg.sharp_lvl = 3U;
    cfg.dma_rings = 8U;
    cfg.mode = (uint32_t)(flags & 0xff);

    /* Stage 1: getopt-style CLI parser */
    if (cli_args) {
        int i = 0;
        while (cli_args[i] != '\\0' && i < 256) {
            if (cli_args[i] == '-' && cli_args[i + 1] != '\\0') {
                char opt = cli_args[i + 1];
                i += 2;
                while (cli_args[i] == ' ' || cli_args[i] == '=') i++;
                uint32_t val = 0;
                int digits = 0;
                while (cli_args[i] >= '0' && cli_args[i] <= '9' && digits < 7) {
                    val = val * 10U + (uint32_t)(cli_args[i] - '0');
                    i++;
                    digits++;
                }
                if (opt == 'w') {
                    cfg.width = (val >= 320U && val <= 4096U) ? val : 1920U;
                } else if (opt == 'h') {
                    cfg.height = (val >= 240U && val <= 2160U) ? val : 1080U;
                } else if (opt == 'f') {
                    cfg.fps = (val >= 5U && val <= 120U) ? val : 30U;
                } else if (opt == 'l') {
                    cfg.csi_lanes = (val >= 1U && val <= 4U) ? val : 4U;
                } else if (opt == 'b') {
                    cfg.bayer_fmt = (val == 8U || val == 10U || val == 12U) ? val : 10U;
                } else if (opt == 'e') {
                    cfg.ae_target = (val >= 16U && val <= 240U) ? val : 128U;
                } else if (opt == 'a') {
                    cfg.awb_mode = val & 3U;
                } else if (opt == 'r') {
                    cfg.hdr_en = val & 1U;
                } else if (opt == 'n') {
                    cfg.nr_strength = val & 15U;
                } else if (opt == 's') {
                    cfg.sharp_lvl = val & 15U;
                } else if (opt == 'd') {
                    cfg.dma_rings = (val >= 2U && val <= 16U) ? val : 8U;
                } else if (opt == 'm') {
                    cfg.mode ^= (val & 0xffU);
                }
            } else {
                i++;
            }
        }
    }

    /* Stage 2: DMA buffer descriptor ring + ISP pipeline init */
    struct isp_buf_desc {
        uint32_t phys_addr;
        uint32_t seq_no;
        uint16_t gain_q8;
        uint16_t exp_us;
        uint8_t state;
        uint8_t ccm_idx;
        uint16_t luma_avg;
    } ring[16];
    for (int d = 0; d < 16; d++) {
        ring[d].phys_addr = 0x80000000U + (uint32_t)d * 0x00400000U;
        ring[d].seq_no = 0;
        ring[d].gain_q8 = 256;
        ring[d].exp_us = 8000;
        ring[d].state = 0;
        ring[d].ccm_idx = (uint8_t)(d & 3);
        ring[d].luma_avg = 128;
    }

    int isp_fd = sub_0010b940(cfg.width, cfg.height, cfg.fps, cfg.csi_lanes);
    if (isp_fd < 0) return -2;

    /* Stage 3: Pass 1 pre-scan of ISP control/stats packets */
    const uint8_t *cur = rx_buf;
    int rem = rx_len;
    uint32_t op_mask = 0;
    uint32_t pkt_cnt = 0;
    uint32_t stats_cnt = 0;
    uint32_t pre_acc = (uint32_t)isp_fd ^ (cfg.width + cfg.height);

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        op_mask |= (1U << op);
        pkt_cnt++;
        if (op <= 3U) stats_cnt++;
        for (int k = 0; k < plen; k++) {
            pre_acc = (pre_acc * 31U) ^ cur[k];
        }
        cur += plen;
        rem -= plen;
    }
    if (pkt_cnt == 0) return -3;

    /* Stage 4: Pass 2 cursor reset + 12-case ISP control switch */
    cur = rx_buf;
    rem = rx_len;
    int tx_pos = 0;
    uint32_t acc = pre_acc ^ op_mask;
    uint32_t queued = 0;
    uint32_t dropped = 0;
    uint32_t frame_seq = 1U;

    while (rem >= 4) {
        uint8_t op = cur[0] & 0x0fU;
        uint8_t pipe_id = (cur[0] >> 4) & 0x03U;
        int plen = 4 + (cur[1] & 0x0f);
        if (plen > rem) plen = rem;
        uint32_t slot = cur[2] & 0x0fU;
        if (slot >= cfg.dma_rings) slot %= cfg.dma_rings;
        uint32_t param = ((uint32_t)cur[3] << 4) | (uint32_t)(plen > 4 ? (cur[4] & 0x0fU) : 0U);

        switch (op) {
            case 0: { /* AE (Auto-Exposure) stats update */
                uint16_t luma = (uint16_t)(cur[3]);
                ring[slot].luma_avg = luma;
                if (luma < cfg.ae_target && ring[slot].exp_us < 30000U) {
                    ring[slot].exp_us += 500U;
                } else if (luma > cfg.ae_target && ring[slot].exp_us > 1000U) {
                    ring[slot].exp_us -= 500U;
                }
                int r = sub_0010b950(isp_fd, 0x01U, ring[slot].exp_us, ring[slot].gain_q8);
                acc ^= (uint32_t)r;
                break;
            }
            case 1: { /* AWB (Auto White Balance) gain update */
                uint32_t rgain = 256U + (param & 0xffU);
                uint32_t bgain = 256U + ((param >> 4) & 0xffU);
                int r = sub_0010b950(isp_fd, 0x02U, rgain, bgain);
                acc += (uint32_t)r ^ cfg.awb_mode;
                break;
            }
            case 2: { /* AF (Auto-Focus) VCM lens step */
                uint32_t lens_pos = param & 0x3ffU;
                int r = sub_0010b950(isp_fd, 0x03U, lens_pos, pipe_id);
                acc ^= (uint32_t)r + lens_pos;
                break;
            }
            case 3: { /* CCM (Color Correction Matrix) select */
                ring[slot].ccm_idx = (uint8_t)(param & 7U);
                int r = sub_0010b950(isp_fd, 0x04U, ring[slot].ccm_idx, cfg.bayer_fmt);
                acc += (uint32_t)r;
                break;
            }
            case 4: { /* Queue DMA buffer descriptor */
                ring[slot].seq_no = frame_seq++;
                ring[slot].state = 1;
                queued++;
                int r = sub_0010b960(isp_fd, slot, ring[slot].phys_addr, ring[slot].seq_no);
                acc ^= (uint32_t)r;
                break;
            }
            case 5: { /* Dequeue completed DMA buffer */
                if (ring[slot].state == 1) {
                    ring[slot].state = 2;
                    if (tx_pos + 4 <= tx_len) {
                        tx_buf[tx_pos++] = (uint8_t)slot;
                        tx_buf[tx_pos++] = (uint8_t)(ring[slot].seq_no & 0xffU);
                        tx_buf[tx_pos++] = (uint8_t)(ring[slot].luma_avg & 0xffU);
                        tx_buf[tx_pos++] = ring[slot].ccm_idx;
                    }
                    acc += ring[slot].seq_no * 13U;
                } else {
                    dropped++;
                }
                break;
            }
            case 6: { /* Update sensor analog gain */
                ring[slot].gain_q8 = (uint16_t)(128U + (param & 0x3ffU));
                acc ^= ((uint32_t)ring[slot].gain_q8 << 4) | slot;
                break;
            }
            case 7: { /* Toggle HDR / WDR merge mode */
                cfg.hdr_en ^= 1U;
                int r = sub_0010b950(isp_fd, 0x07U, cfg.hdr_en, cfg.nr_strength);
                acc ^= (uint32_t)r;
                break;
            }
            case 8: { /* 2D/3D Noise Reduction & Sharpening tune */
                cfg.nr_strength = param & 15U;
                cfg.sharp_lvl = (param >> 4) & 15U;
                acc += (cfg.nr_strength << 8) | cfg.sharp_lvl;
                break;
            }
            case 9: { /* CSI-2 frame-drop / CRC error recovery */
                dropped++;
                ring[slot].state = 0;
                int r = sub_0010b960(isp_fd, slot, 0U, dropped);
                acc ^= (uint32_t)r;
                break;
            }
            case 10: { /* Stream geometry / FPS query */
                if (tx_pos + 4 <= tx_len) {
                    tx_buf[tx_pos++] = (uint8_t)(cfg.width >> 4);
                    tx_buf[tx_pos++] = (uint8_t)(cfg.height >> 4);
                    tx_buf[tx_pos++] = (uint8_t)cfg.fps;
                    tx_buf[tx_pos++] = (uint8_t)cfg.csi_lanes;
                }
                acc ^= cfg.width + cfg.height + cfg.fps;
                break;
            }
            case 11: { /* Flush all queued DMA descriptors */
                uint32_t flushed = 0;
                for (uint32_t d = 0; d < cfg.dma_rings; d++) {
                    if (ring[d].state != 0) {
                        ring[d].state = 0;
                        flushed++;
                    }
                }
                acc += flushed * 23U;
                break;
            }
            default: {
                dropped++;
                acc ^= ((uint32_t)op << 20) | param;
                break;
            }
        }

        cur += plen;
        rem -= plen;
    }

    /* Stage 5: Finalize ISP ring, reclaim active buffers & emit telemetry */
    uint32_t ring_sum = 0;
    uint32_t active_bufs = 0;
    for (int d = 0; d < 16; d++) {
        ring_sum = (ring_sum * 19U) ^ ring[d].seq_no ^ ring[d].exp_us ^ ring[d].gain_q8;
        if (ring[d].state != 0) {
            active_bufs++;
            int rret = sub_0010b960(isp_fd, (uint32_t)d, ring[d].phys_addr, ring[d].luma_avg);
            acc ^= (uint32_t)rret;
            ring[d].state = 0;
        }
        if (tx_pos + 2 <= tx_len && ring[d].seq_no > 0U) {
            tx_buf[tx_pos++] = (uint8_t)(ring[d].seq_no & 0xffU);
            tx_buf[tx_pos++] = (uint8_t)(ring[d].luma_avg & 0xffU);
        }
    }
    int fin = sub_0010b960(isp_fd, 0xffU, queued ^ dropped ^ active_bufs, ring_sum);
    acc ^= (uint32_t)fin + (stats_cnt << 10) + (cfg.hdr_en << 7);
    if (tx_pos + 4 <= tx_len) {
        tx_buf[tx_pos++] = (uint8_t)(acc >> 24);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 16);
        tx_buf[tx_pos++] = (uint8_t)(acc >> 8);
        tx_buf[tx_pos++] = (uint8_t)(acc & 0xffU);
    }
    return (int)(acc & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010b940(uint32_t width, uint32_t height, uint32_t fps, uint32_t lanes);
extern int sub_0010b950(int isp_fd, uint32_t block_id, uint32_t arg1, uint32_t arg2);
extern int sub_0010b960(int isp_fd, uint32_t slot, uint32_t phys_addr, uint32_t meta);
""",
        mock_impl_c="""
int sub_0010b940(uint32_t width, uint32_t height, uint32_t fps, uint32_t lanes) {
    int fd = (int)(((width >> 4) + (height >> 4) + fps * 3U + lanes) & 0x3ffU) + 1;
    __rosetta_trace_record(0xb940U, (uint64_t)width, (uint64_t)height, (uint64_t)(uint32_t)fd);
    return fd;
}
int sub_0010b950(int isp_fd, uint32_t block_id, uint32_t arg1, uint32_t arg2) {
    uint32_t r = ((uint32_t)isp_fd * 17U) ^ (block_id << 8) ^ arg1 ^ (arg2 * 3U);
    __rosetta_trace_record(0xb950U, (uint64_t)block_id, (uint64_t)arg1, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
int sub_0010b960(int isp_fd, uint32_t slot, uint32_t phys_addr, uint32_t meta) {
    uint32_t r = ((uint32_t)isp_fd + slot * 29U) ^ (phys_addr >> 12) ^ meta;
    __rosetta_trace_record(0xb960U, (uint64_t)slot, (uint64_t)meta, (uint64_t)r);
    return (int)(r & 0x7fffffffU);
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010b940": "Initialize MIPI-CSI2 sensor and ISP pipeline with geometry and FPS",
            "sub_0010b950": "Apply 3A (AE/AWB/AF), CCM, or HDR register block to ISP",
            "sub_0010b960": "Enqueue, reset, or flush ISP DMA video buffer descriptor",
        },
        tags=["v10_large_daemon_main", "xlarge", "camera_isp", "eval"],
    ))

    return items

"""Rosetta v10 Target 2: `v10_canary_goto_epilogue` (14 train + 4 dev + 6 eval = 24 items).

Targets the `gpiomon.c:FUN_00101780` stack-canary `goto LAB_epilogue` vs `break` failure mode:
- Every function sets `stack_protector=True` and reads/writes a local stack array (>= 64 bytes)
  whose address is also passed into external helpers, guaranteeing `aarch64-linux-gnu-gcc -O2
  -fstack-protector-strong` emits `___stack_chk_guard` and a shared `LAB_epilogue: __stack_chk_fail`.
- Every function contains a `while` / `for` / `do-while` loop that:
  1. Invokes a mock step/poll/read helper `sub_0010XXXX` recording `__rosetta_trace_record`,
  2. Has 2 early `return <computed_val>;` exits inside the loop (compiling to `goto LAB_epilogue;`),
  3. Is immediately followed after the loop by a side-effecting cleanup/error helper `sub_0010YYYY`
     recording a distinct `0xDEAD....` trace tag and returning a different error/cleanup code.
- Converting `goto LAB_epilogue;` into `break;` falls through into `sub_0010YYYY` and immediately
  fails differential and trace verification.

All `sub_0010XXXX` addresses reside exclusively in `0x0010a400`–`0x0010a6ff` (within the reserved
`0x0010a400`–`0x0010a9ff` range) with zero collisions and strict zero leakage across splits.
"""

from __future__ import annotations

from typing import Any

FAMILY = "v10_canary_goto_epilogue"


def _make_item(
    base_id: str,
    func_name: str,
    ref_code: str,
    *,
    split: str,
    extra_deps: str,
    mock_impl_c: str,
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
        "stack_protector": True,
        "rename_sub_to_fun": True,
        "callee_role_hints": dict(callee_role_hints),
        "tags": list(tags or [FAMILY, "firmware_v10", split, "stack_canary"]),
    }


# =============================================================================
# Train split: 14 items (0x0010a400 - 0x0010a5bf)
# =============================================================================


def get_train() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # TR01: GPIO edge monitor (gpiomon signalfd pattern)
    items.append(_make_item(
        "v10_can_tr01_gpio_mon",
        "gpiomon_watch_edges",
        """
int gpiomon_watch_edges(int line_fd, int sig_fd, uint32_t edge_mask, int target_edges) {
    uint8_t ev_buf[64];
    memset(ev_buf, 0, sizeof(ev_buf));
    int remaining = (target_edges & 7) + 2;
    int max_polls = ((line_fd & 7) + 4);
    uint32_t edge_sum = edge_mask ^ 0x13572468U;
    int polls = 0;

    while (polls < max_polls) {
        int ev_kind = sub_0010a400(line_fd, ev_buf, (int)sizeof(ev_buf), edge_mask + (uint32_t)polls);
        ev_buf[polls & 63] ^= (uint8_t)(ev_kind & 0xff);
        edge_sum = (edge_sum * 33U) ^ ((uint32_t)ev_buf[0] << 8) ^ (uint32_t)ev_buf[(polls + 3) & 63];
        if (ev_kind == 7) {
            return (int)((edge_sum ^ 0x2a00U) & 0x3fffffffU);
        }
        if (ev_kind > 0) {
            remaining--;
            if (remaining <= 0) {
                return (int)((edge_sum + (uint32_t)polls) & 0x3fffffffU);
            }
        }
        polls++;
    }

    int close_rc = sub_0010a410(sig_fd, line_fd, (int)(ev_buf[1] ^ ev_buf[62]));
    return -(100 + (close_rc & 0x3ff));
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a400(int line_fd, uint8_t *ev_buf, int buf_sz, uint32_t seq);
extern int sub_0010a410(int sig_fd, int line_fd, int diag_byte);
""",
        mock_impl_c="""
int sub_0010a400(int line_fd, uint8_t *ev_buf, int buf_sz, uint32_t seq) {
    uint32_t h = ((uint32_t)line_fd * 2654435761U) ^ (seq * 2246822519U) ^ 0x41a01U;
    h ^= h >> 16;
    if (ev_buf && buf_sz > 0) {
        int n = buf_sz < 64 ? buf_sz : 64;
        for (int i = 0; i < n; i++) {
            ev_buf[i] = (uint8_t)((h + (uint32_t)(i * 19)) & 0xffU);
        }
    }
    int ev_kind = (int)(h & 7U);
    __rosetta_trace_record(0x10400001U, (uint64_t)(uint32_t)line_fd, (uint64_t)seq, (uint64_t)(uint32_t)ev_kind);
    return ev_kind;
}
int sub_0010a410(int sig_fd, int line_fd, int diag_byte) {
    uint32_t code = (((uint32_t)sig_fd ^ (uint32_t)line_fd) + (uint32_t)(diag_byte & 0xff)) & 0x1ffU;
    __rosetta_trace_record(0xDEAD0001U, (uint64_t)(uint32_t)sig_fd, (uint64_t)(uint32_t)line_fd, (uint64_t)code);
    return (int)code;
}
""",
        callee_role_hints={
            "sub_0010a400": "poll_gpio_line_event",
            "sub_0010a410": "close_signalfd_and_line",
        },
    ))

    # TR02: SocketCAN RX poll burst
    items.append(_make_item(
        "v10_can_tr02_can_poll",
        "can_socket_poll_burst",
        """
uint32_t can_socket_poll_burst(int sock_id, const uint8_t *filter_cfg, int cfg_len, unsigned int max_polls) {
    if (!filter_cfg || cfg_len <= 0) return 0x80000001U;
    uint8_t can_frame[72];
    memset(can_frame, 0x5a, sizeof(can_frame));
    int copy_n = cfg_len < 16 ? cfg_len : 16;
    memcpy(can_frame, filter_cfg, (size_t)copy_n);

    unsigned int rounds = (max_polls & 7U) + 3U;
    uint32_t crc_fold = 0x9e3779b9U ^ (uint32_t)filter_cfg[0];

    for (unsigned int turn = 0; turn < rounds; turn++) {
        uint32_t arb_id = sub_0010a420(sock_id, can_frame, (int)sizeof(can_frame), turn);
        uint32_t pay_word = ((uint32_t)can_frame[turn & 63] << 8) | (uint32_t)can_frame[(turn + 5U) & 63];
        crc_fold = ((crc_fold << 5) | (crc_fold >> 27)) ^ arb_id ^ pay_word;
        if ((arb_id & 0x1fU) == 0x1dU) {
            return (crc_fold & 0x0fffffffU) | 0x10000000U;
        }
        if ((pay_word & 0x0f0fU) == 0x0505U && turn >= 1U) {
            return (crc_fold & 0x0fffffffU) | 0x20000000U;
        }
    }

    uint32_t drop_stat = sub_0010a430(sock_id, crc_fold, (int)can_frame[70]);
    return 0xe0000000U | (drop_stat & 0x00ffffffU);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a420(int sock_id, uint8_t *frame_buf, int cap, unsigned int turn);
extern uint32_t sub_0010a430(int sock_id, uint32_t digest, int tail_byte);
""",
        mock_impl_c="""
uint32_t sub_0010a420(int sock_id, uint8_t *frame_buf, int cap, unsigned int turn) {
    uint32_t seed = ((uint32_t)sock_id * 0x45d9f3bU) ^ (turn * 0x119de1f3U);
    if (frame_buf && cap > 0) {
        seed ^= (uint32_t)frame_buf[0] * 131U;
        int lim = cap < 72 ? cap : 72;
        for (int k = 0; k < lim; k++) {
            frame_buf[k] = (uint8_t)(((seed >> (k & 15)) ^ (uint32_t)(k * 29)) & 0xffU);
        }
    }
    uint32_t arb = (seed ^ (seed >> 11)) & 0x7ffU;
    __rosetta_trace_record(0x10420001U, (uint64_t)(uint32_t)sock_id, (uint64_t)turn, (uint64_t)arb);
    return arb;
}
uint32_t sub_0010a430(int sock_id, uint32_t digest, int tail_byte) {
    uint32_t res = (digest ^ ((uint32_t)sock_id << 4) ^ (uint32_t)(tail_byte & 0xff)) & 0x00ffffffU;
    __rosetta_trace_record(0xDEAD0002U, (uint64_t)(uint32_t)sock_id, (uint64_t)digest, (uint64_t)res);
    return res;
}
""",
        callee_role_hints={
            "sub_0010a420": "recv_can_frame_poll",
            "sub_0010a430": "drop_can_filter_and_close",
        },
    ))

    # TR03: V4L2 video stream DQBUF loop
    items.append(_make_item(
        "v10_can_tr03_v4l2_dqbuf",
        "v4l2_stream_dqbuf_loop",
        """
int64_t v4l2_stream_dqbuf_loop(int dev_fd, const uint32_t *plane_ids, int n_planes, uint32_t min_bytes) {
    if (!plane_ids || n_planes <= 0) return -11;
    uint32_t vbuf_meta[20];
    for (int i = 0; i < 20; i++) {
        vbuf_meta[i] = plane_ids[i % n_planes] ^ (uint32_t)(i * 0x101U);
    }

    int64_t total_bytes = 0;
    int64_t goal = (int64_t)((min_bytes & 0x3ffU) + 128U);
    int spins = 0;
    int spin_cap = (n_planes & 7) + 3;

    do {
        int dq_rc = sub_0010a440(dev_fd, vbuf_meta, 20, spins);
        uint32_t flags = vbuf_meta[spins % 20];
        if (dq_rc > 0) {
            total_bytes += (int64_t)(dq_rc & 0x1ff);
        }
        if ((flags & 0x0fU) == 0x0aU) {
            return total_bytes + (int64_t)(flags & 0xffffU) + 1000;
        }
        if (total_bytes >= goal) {
            return total_bytes + (int64_t)spins * 7;
        }
        vbuf_meta[(spins + 1) % 20] ^= (uint32_t)dq_rc;
        spins++;
    } while (spins < spin_cap);

    int64_t off_rc = sub_0010a450(dev_fd, vbuf_meta[19], total_bytes);
    return -2000 - (off_rc & 0xfff);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a440(int dev_fd, uint32_t *vbuf_meta, int n_words, int seq);
extern int64_t sub_0010a450(int dev_fd, uint32_t last_meta, int64_t accum);
""",
        mock_impl_c="""
int sub_0010a440(int dev_fd, uint32_t *vbuf_meta, int n_words, int seq) {
    uint32_t v = ((uint32_t)dev_fd * 0x27d4eb2dU) ^ ((uint32_t)seq * 0x85ebca6bU);
    if (vbuf_meta && n_words > 0) {
        v ^= vbuf_meta[0];
        int lim = n_words < 20 ? n_words : 20;
        for (int i = 0; i < lim; i++) {
            v = (v * 1664525U) + 1013904223U;
            vbuf_meta[i] = v ^ (uint32_t)(i << 3);
        }
    }
    int bytes = (int)((v >> 8) & 0xffU);
    __rosetta_trace_record(0x10440001U, (uint64_t)(uint32_t)dev_fd, (uint64_t)(uint32_t)seq, (uint64_t)(uint32_t)bytes);
    return bytes;
}
int64_t sub_0010a450(int dev_fd, uint32_t last_meta, int64_t accum) {
    int64_t code = (int64_t)(((uint32_t)dev_fd ^ last_meta ^ (uint32_t)(accum & 0xffff)) & 0x7ffU);
    __rosetta_trace_record(0xDEAD0003U, (uint64_t)(uint32_t)dev_fd, (uint64_t)last_meta, (uint64_t)code);
    return code;
}
""",
        callee_role_hints={
            "sub_0010a440": "v4l2_ioctl_dqbuf",
            "sub_0010a450": "v4l2_streamoff_and_release",
        },
    ))

    # TR04: I2C SMBus block read with NAK retry
    items.append(_make_item(
        "v10_can_tr04_i2c_retry",
        "i2c_smbus_block_retry",
        """
int i2c_smbus_block_retry(int bus_no, uint32_t dev_addr, uint8_t *dst_buf, int dst_len, int retries) {
    if (!dst_buf || dst_len <= 0) return -3;
    uint8_t smbus_blk[68];
    memset(smbus_blk, 0, sizeof(smbus_blk));
    int cap = dst_len < 64 ? dst_len : 64;
    int max_try = (retries & 7) + 2;
    int attempt = 0;

    while (attempt < max_try) {
        int rx_n = sub_0010a460(bus_no, dev_addr & 0x7fU, smbus_blk, cap, attempt);
        if (rx_n > 0) {
            int n_clamped = rx_n < cap ? rx_n : cap;
            uint32_t pec = sub_0010a468(smbus_blk, n_clamped, dev_addr);
            if ((pec & 7U) == 3U) {
                memcpy(dst_buf, smbus_blk, (size_t)n_clamped);
                return (int)((pec << 6) | (uint32_t)n_clamped) & 0x3fffffff;
            }
            if ((smbus_blk[0] & 0x3fU) == 0x24U) {
                dst_buf[0] = smbus_blk[0];
                return 4096 + n_clamped + attempt;
            }
        }
        smbus_blk[64 + (attempt & 3)] = (uint8_t)(rx_n & 0xff);
        attempt++;
    }

    int rec_rc = sub_0010a470(bus_no, dev_addr & 0x7fU, (int)smbus_blk[64]);
    dst_buf[0] = (uint8_t)(rec_rc & 0xff);
    return -(500 + (rec_rc & 0xff));
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a460(int bus_no, uint32_t addr, uint8_t *blk, int cap, int attempt);
extern uint32_t sub_0010a468(const uint8_t *blk, int len, uint32_t addr);
extern int sub_0010a470(int bus_no, uint32_t addr, int err_hint);
""",
        mock_impl_c="""
int sub_0010a460(int bus_no, uint32_t addr, uint8_t *blk, int cap, int attempt) {
    uint32_t x = ((uint32_t)bus_no * 31337U) ^ (addr * 197U) ^ ((uint32_t)attempt * 0x517cc1b7U);
    int n = (int)((x & 15U) + 1U);
    if (n > cap) n = cap;
    if (blk && n > 0) {
        for (int i = 0; i < n; i++) {
            blk[i] = (uint8_t)((x + (uint32_t)(i * 37)) & 0xffU);
        }
    }
    if ((x & 0x30U) == 0x30U) n = 0;
    __rosetta_trace_record(0x10460001U, (uint64_t)(uint32_t)bus_no, (uint64_t)addr, (uint64_t)(uint32_t)n);
    return n;
}
uint32_t sub_0010a468(const uint8_t *blk, int len, uint32_t addr) {
    uint32_t pec = addr & 0xffU;
    if (blk && len > 0) {
        for (int i = 0; i < len; i++) {
            pec = ((pec << 3) ^ (pec >> 5) ^ (uint32_t)blk[i]) & 0xfffU;
        }
    }
    __rosetta_trace_record(0x10468001U, (uint64_t)(uint32_t)len, (uint64_t)addr, (uint64_t)pec);
    return pec;
}
int sub_0010a470(int bus_no, uint32_t addr, int err_hint) {
    int rc = (int)((((uint32_t)bus_no * 17U) ^ addr ^ (uint32_t)(err_hint & 0xff)) & 0xffU);
    __rosetta_trace_record(0xDEAD0004U, (uint64_t)(uint32_t)bus_no, (uint64_t)addr, (uint64_t)(uint32_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a460": "i2c_smbus_xfer_block",
            "sub_0010a468": "smbus_compute_pec",
            "sub_0010a470": "i2c_bus_recover_and_unlock",
        },
    ))

    # TR05: SPI flash DMA completion wait
    items.append(_make_item(
        "v10_can_tr05_spi_dma",
        "spi_dma_transfer_wait",
        """
uint64_t spi_dma_transfer_wait(int ctrl_idx, const uint8_t *tx_cmd, int tx_len, uint32_t poll_cap) {
    if (!tx_cmd || tx_len <= 0) return 0xdead000000000001ULL;
    uint8_t dma_desc[80];
    memset(dma_desc, 0, sizeof(dma_desc));
    int n_hdr = tx_len < 12 ? tx_len : 12;
    memcpy(dma_desc, tx_cmd, (size_t)n_hdr);

    uint32_t limit = (poll_cap & 7U) + 3U;
    uint64_t xfer_sig = ((uint64_t)tx_cmd[0] << 16) ^ 0x55aa33ccULL;

    for (uint32_t tick = 0; tick < limit; tick++) {
        uint32_t sts = sub_0010a480(ctrl_idx, dma_desc, (int)sizeof(dma_desc), tick);
        xfer_sig = (xfer_sig * 1315423911ULL) ^ (uint64_t)sts ^ (uint64_t)dma_desc[(tick * 7U) & 63U];
        if ((sts & 0x07U) == 0x05U) {
            return (xfer_sig & 0x00ffffffffffffffULL) | 0x1100000000000000ULL;
        }
        if ((sts & 0x18U) == 0x18U && tick > 0U) {
            return (xfer_sig & 0x00ffffffffffffffULL) | 0x2200000000000000ULL;
        }
        dma_desc[64 + (tick & 15U)] = (uint8_t)(sts & 0xffU);
    }

    uint64_t abort_tag = sub_0010a490(ctrl_idx, dma_desc[64], xfer_sig);
    return 0xff00000000000000ULL | (abort_tag & 0x00ffffffffffffffULL);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a480(int ctrl_idx, uint8_t *desc, int desc_sz, uint32_t tick);
extern uint64_t sub_0010a490(int ctrl_idx, uint8_t last_sts, uint64_t xfer_sig);
""",
        mock_impl_c="""
uint32_t sub_0010a480(int ctrl_idx, uint8_t *desc, int desc_sz, uint32_t tick) {
    uint32_t r = ((uint32_t)ctrl_idx * 0x9e3779b1U) ^ (tick * 0x7feb352dU);
    if (desc && desc_sz > 0) {
        r ^= (uint32_t)desc[0] * 257U;
        int m = desc_sz < 64 ? desc_sz : 64;
        for (int i = 0; i < m; i++) {
            desc[i] = (uint8_t)((r ^ (uint32_t)(i * 13)) & 0xffU);
        }
    }
    uint32_t sts = (r >> 4) & 0xffU;
    __rosetta_trace_record(0x10480001U, (uint64_t)(uint32_t)ctrl_idx, (uint64_t)tick, (uint64_t)sts);
    return sts;
}
uint64_t sub_0010a490(int ctrl_idx, uint8_t last_sts, uint64_t xfer_sig) {
    uint64_t out = (xfer_sig ^ ((uint64_t)(uint32_t)ctrl_idx << 8) ^ (uint64_t)last_sts) & 0x0000ffffffffffffULL;
    __rosetta_trace_record(0xDEAD0005U, (uint64_t)(uint32_t)ctrl_idx, (uint64_t)last_sts, out);
    return out;
}
""",
        callee_role_hints={
            "sub_0010a480": "spi_dma_poll_status",
            "sub_0010a490": "spi_dma_abort_and_deassert_cs",
        },
    ))

    # TR06: Hardware watchdog window service
    items.append(_make_item(
        "v10_can_tr06_wdt_kick",
        "watchdog_window_service",
        """
int watchdog_window_service(int wdt_ch, const int *beat_deltas, int n_beats, int low_bound) {
    if (!beat_deltas || n_beats <= 0) return -7;
    int32_t audit_log[24];
    for (int j = 0; j < 24; j++) {
        audit_log[j] = (int32_t)(j * 3);
    }

    int healthy = 0;
    int lim = n_beats < 10 ? n_beats : 10;
    int floor_ms = (low_bound & 31) + 4;
    int idx = 0;

    while (idx < lim) {
        int raw_d = beat_deltas[idx];
        int clamped = (raw_d & 63);
        int ping_rc = sub_0010a4a0(wdt_ch, clamped, audit_log, 24);
        audit_log[idx % 24] = (int32_t)(ping_rc ^ clamped);
        if (ping_rc == 9) {
            return 2000 + healthy * 31 + (audit_log[idx % 24] & 0xff);
        }
        if (clamped >= floor_ms && (ping_rc & 3) == 1) {
            healthy++;
            if (healthy >= 2) {
                return 1000 + idx * 19 + (audit_log[0] & 0x7f);
            }
        }
        idx++;
    }

    int panic_code = sub_0010a4b0(wdt_ch, healthy, audit_log[lim % 24]);
    return -(900 + (panic_code & 0x1ff));
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a4a0(int wdt_ch, int delta_ms, int32_t *audit_log, int log_len);
extern int sub_0010a4b0(int wdt_ch, int healthy_cnt, int32_t last_entry);
""",
        mock_impl_c="""
int sub_0010a4a0(int wdt_ch, int delta_ms, int32_t *audit_log, int log_len) {
    uint32_t mix = ((uint32_t)wdt_ch * 0x5bd1e995U) ^ ((uint32_t)delta_ms * 0x1b873593U);
    if (audit_log && log_len > 0) {
        audit_log[0] = (int32_t)(mix & 0x7fffU);
        if (log_len > 1) audit_log[log_len - 1] = (int32_t)((mix >> 8) & 0x7fffU);
    }
    int rc = (int)(mix & 15U);
    __rosetta_trace_record(0x104a0001U, (uint64_t)(uint32_t)wdt_ch, (uint64_t)(uint32_t)delta_ms, (uint64_t)(uint32_t)rc);
    return rc;
}
int sub_0010a4b0(int wdt_ch, int healthy_cnt, int32_t last_entry) {
    int code = (int)((((uint32_t)wdt_ch << 3) ^ (uint32_t)healthy_cnt ^ (uint32_t)last_entry) & 0x1ffU);
    __rosetta_trace_record(0xDEAD0006U, (uint64_t)(uint32_t)wdt_ch, (uint64_t)(uint32_t)healthy_cnt, (uint64_t)(uint32_t)code);
    return code;
}
""",
        callee_role_hints={
            "sub_0010a4a0": "watchdog_kick_and_log",
            "sub_0010a4b0": "watchdog_arm_panic_and_close",
        },
    ))

    # TR07: ISO-14229 UDS diagnostic session pump
    items.append(_make_item(
        "v10_can_tr07_uds_session",
        "uds_diag_session_pump",
        """
uint32_t uds_diag_session_pump(int tp_link, const uint8_t *req_pdu, int req_len, uint32_t seed_salt) {
    if (!req_pdu || req_len <= 0) return 0xf0000001U;
    uint8_t resp_pdu[96];
    memset(resp_pdu, 0, sizeof(resp_pdu));
    int pdu_n = req_len < 32 ? req_len : 32;
    memcpy(resp_pdu, req_pdu, (size_t)pdu_n);

    int pending = 0;
    int max_pending = (int)(seed_salt & 7U) + 2;
    uint32_t diag_acc = seed_salt ^ ((uint32_t)req_pdu[0] << 24);

    do {
        int rx_sz = sub_0010a4c0(tp_link, resp_pdu, (int)sizeof(resp_pdu), seed_salt + (uint32_t)pending);
        uint8_t sid = resp_pdu[0];
        uint8_t sub_rc = resp_pdu[2];
        diag_acc = ((diag_acc * 31U) ^ ((uint32_t)sid << 8) ^ (uint32_t)sub_rc) + (uint32_t)(rx_sz & 0x7f);
        if (sid == 0x50U || sid == 0x67U) {
            return (diag_acc & 0x0fffffffU) | 0x30000000U;
        }
        if (rx_sz > 4 && (sub_rc & 0x0fU) == 0x0cU) {
            return (diag_acc & 0x0fffffffU) | 0x40000000U;
        }
        pending++;
    } while (pending < max_pending);

    uint32_t rev_rc = sub_0010a4d0(tp_link, resp_pdu[0], diag_acc);
    return 0xd0000000U | (rev_rc & 0x00ffffffU);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a4c0(int tp_link, uint8_t *pdu, int cap, uint32_t salt);
extern uint32_t sub_0010a4d0(int tp_link, uint8_t last_sid, uint32_t diag_acc);
""",
        mock_impl_c="""
int sub_0010a4c0(int tp_link, uint8_t *pdu, int cap, uint32_t salt) {
    uint32_t z = ((uint32_t)tp_link * 0x85ebca6bU) ^ (salt * 0xc2b2ae35U);
    if (pdu && cap >= 4) {
        z ^= (uint32_t)pdu[0] * 17U;
        uint8_t sid = ((z & 7U) == 2U) ? 0x50U : (((z & 7U) == 5U) ? 0x67U : 0x7fU);
        pdu[0] = sid;
        pdu[1] = (uint8_t)((z >> 4) & 0xffU);
        pdu[2] = (uint8_t)((z >> 12) & 0xffU);
        pdu[3] = (uint8_t)((z >> 20) & 0xffU);
    }
    int len = (int)((z & 15U) + 3U);
    __rosetta_trace_record(0x104c0001U, (uint64_t)(uint32_t)tp_link, (uint64_t)salt, (uint64_t)(uint32_t)len);
    return len;
}
uint32_t sub_0010a4d0(int tp_link, uint8_t last_sid, uint32_t diag_acc) {
    uint32_t out = (diag_acc ^ ((uint32_t)last_sid << 12) ^ (uint32_t)tp_link) & 0x00ffffffU;
    __rosetta_trace_record(0xDEAD0007U, (uint64_t)(uint32_t)tp_link, (uint64_t)last_sid, (uint64_t)out);
    return out;
}
""",
        callee_role_hints={
            "sub_0010a4c0": "uds_isotp_exchange_pdu",
            "sub_0010a4d0": "uds_revert_default_session",
        },
    ))

    # TR08: SAE J1939 address claim arbitration
    items.append(_make_item(
        "v10_can_tr08_j1939_claim",
        "j1939_address_claim_wait",
        """
int j1939_address_claim_wait(int net_if, uint64_t ecu_name, uint32_t pref_sa, int probe_rounds) {
    uint8_t pgn_scratch[64];
    memset(pgn_scratch, 0, sizeof(pgn_scratch));
    uint32_t cand_sa = pref_sa & 0xfdU;
    int max_r = (probe_rounds & 7) + 2;
    int quiet_ticks = 0;

    for (int r = 0; r < max_r; r++) {
        int arb = sub_0010a4e0(net_if, ecu_name, cand_sa, pgn_scratch);
        pgn_scratch[(r * 5) & 63] ^= (uint8_t)(arb & 0xff);
        if (arb == 0) {
            quiet_ticks++;
            if (quiet_ticks >= 2) {
                return (int)((cand_sa << 8) | (uint32_t)pgn_scratch[0]);
            }
        } else if (arb == 2) {
            cand_sa = (cand_sa + 1U) & 0xfdU;
            return (int)(0x10000U | (cand_sa << 8) | (uint32_t)pgn_scratch[1]);
        } else {
            quiet_ticks = 0;
            cand_sa = (cand_sa + 3U) & 0xfdU;
        }
    }

    int fail_rc = sub_0010a4f0(net_if, ecu_name, (int)cand_sa);
    return -(300 + (fail_rc & 0xff));
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a4e0(int net_if, uint64_t ecu_name, uint32_t sa, uint8_t *pgn_buf);
extern int sub_0010a4f0(int net_if, uint64_t ecu_name, int failed_sa);
""",
        mock_impl_c="""
int sub_0010a4e0(int net_if, uint64_t ecu_name, uint32_t sa, uint8_t *pgn_buf) {
    uint32_t lo = (uint32_t)(ecu_name ^ (ecu_name >> 32));
    uint32_t h = ((uint32_t)net_if * 2654435761U) ^ lo ^ (sa * 131U);
    if (pgn_buf) {
        for (int i = 0; i < 64; i++) {
            pgn_buf[i] = (uint8_t)((h + (uint32_t)(i * 11)) & 0xffU);
        }
    }
    int arb = (int)(h & 3U);
    __rosetta_trace_record(0x104e0001U, (uint64_t)(uint32_t)net_if, (uint64_t)sa, (uint64_t)(uint32_t)arb);
    return arb;
}
int sub_0010a4f0(int net_if, uint64_t ecu_name, int failed_sa) {
    int rc = (int)(((uint32_t)net_if ^ (uint32_t)ecu_name ^ (uint32_t)failed_sa) & 0xffU);
    __rosetta_trace_record(0xDEAD0008U, (uint64_t)(uint32_t)net_if, (uint64_t)(uint32_t)failed_sa, (uint64_t)(uint32_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a4e0": "j1939_rx_claim_pgn",
            "sub_0010a4f0": "j1939_emit_cannot_claim_and_unbind",
        },
    ))

    # TR09: SoC thermal zone trip poller
    items.append(_make_item(
        "v10_can_tr09_thermal_poll",
        "thermal_zone_trip_scan",
        """
int64_t thermal_zone_trip_scan(int zone_id, const int *sensor_bias, int n_sensors, int crit_mdeg) {
    if (!sensor_bias || n_sensors <= 0) return -41;
    int32_t temp_hist[28];
    for (int i = 0; i < 28; i++) {
        temp_hist[i] = (int32_t)(sensor_bias[i % n_sensors] & 0x3fff);
    }

    int64_t crit_lim = (int64_t)(55000 + (crit_mdeg & 0x7fff));
    int64_t sum_temp = 0;
    int sample_n = (n_sensors & 7) + 3;
    int k = 0;

    while (k < sample_n) {
        int32_t t_mdeg = sub_0010a500(zone_id, temp_hist, 28, k);
        temp_hist[k % 28] = t_mdeg;
        sum_temp += (int64_t)t_mdeg;
        if ((int64_t)t_mdeg < crit_lim - 12000 && k >= 1) {
            return sum_temp + (int64_t)k * 100;
        }
        if ((t_mdeg & 0x1f) == 0x13) {
            return (int64_t)t_mdeg + (int64_t)temp_hist[0];
        }
        k++;
    }

    int64_t clamp_rc = sub_0010a510(zone_id, temp_hist[sample_n % 28], sum_temp);
    return -900000 - (clamp_rc & 0x3fff);
}
""",
        split="train",
        extra_deps="""
extern int32_t sub_0010a500(int zone_id, int32_t *hist, int n_hist, int step);
extern int64_t sub_0010a510(int zone_id, int32_t peak_mdeg, int64_t sum_temp);
""",
        mock_impl_c="""
int32_t sub_0010a500(int zone_id, int32_t *hist, int n_hist, int step) {
    uint32_t s = ((uint32_t)zone_id * 0x45d9f3bU) ^ ((uint32_t)step * 0x27d4eb2dU);
    if (hist && n_hist > 0) s ^= (uint32_t)hist[0];
    int32_t mdeg = (int32_t)(38000U + (s & 0x7fffU));
    if (hist && n_hist > 1) hist[n_hist - 1] = mdeg;
    __rosetta_trace_record(0x10500001U, (uint64_t)(uint32_t)zone_id, (uint64_t)(uint32_t)step, (uint64_t)(uint32_t)mdeg);
    return mdeg;
}
int64_t sub_0010a510(int zone_id, int32_t peak_mdeg, int64_t sum_temp) {
    int64_t rc = (int64_t)(((uint32_t)zone_id ^ (uint32_t)peak_mdeg ^ (uint32_t)(sum_temp & 0xffff)) & 0x3fffU);
    __rosetta_trace_record(0xDEAD0009U, (uint64_t)(uint32_t)zone_id, (uint64_t)(uint32_t)peak_mdeg, (uint64_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a500": "read_thermal_zone_millideg",
            "sub_0010a510": "engage_thermal_throttle_clamp",
        },
    ))

    # TR10: PMIC buck rail power-good ramp
    items.append(_make_item(
        "v10_can_tr10_pmic_rail",
        "pmic_regulator_ramp_wait",
        """
unsigned int pmic_regulator_ramp_wait(int rail_sel, uint32_t target_uv, int step_budget, unsigned int mode_bits) {
    uint8_t reg_snap[64];
    memset(reg_snap, 0xa5, sizeof(reg_snap));
    uint32_t goal_uv = 700000U + (target_uv & 0x3ffffU);
    int steps = (step_budget & 7) + 2;
    int s = 0;
    unsigned int accum = mode_bits & 0xffffU;

    do {
        uint32_t cur_uv = sub_0010a520(rail_sel, reg_snap, (int)sizeof(reg_snap), mode_bits + (unsigned int)s);
        accum = ((accum << 3) ^ (cur_uv & 0xfffU) ^ (unsigned int)reg_snap[s & 63]) & 0x0fffffffU;
        if ((reg_snap[0] & 0x07U) == 0x06U) {
            return 0x10000000U | accum;
        }
        if (cur_uv >= goal_uv) {
            return 0x20000000U | ((cur_uv - goal_uv) & 0xffffU) | ((unsigned int)s << 16);
        }
        reg_snap[(s + 9) & 63] ^= (uint8_t)(cur_uv & 0xffU);
        s++;
    } while (s < steps);

    unsigned int uvlo = sub_0010a530(rail_sel, reg_snap[0], accum);
    return 0xf0000000U | (uvlo & 0x00ffffffU);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a520(int rail_sel, uint8_t *reg_snap, int snap_sz, unsigned int mode);
extern unsigned int sub_0010a530(int rail_sel, uint8_t stat_byte, unsigned int accum);
""",
        mock_impl_c="""
uint32_t sub_0010a520(int rail_sel, uint8_t *reg_snap, int snap_sz, unsigned int mode) {
    uint32_t v = ((uint32_t)rail_sel * 0x1b873593U) ^ ((uint32_t)mode * 0xcc9e2d51U);
    if (reg_snap && snap_sz > 0) {
        int lim = snap_sz < 64 ? snap_sz : 64;
        for (int i = 0; i < lim; i++) {
            reg_snap[i] = (uint8_t)((v + (uint32_t)(i * 23)) & 0xffU);
        }
    }
    uint32_t uv = 650000U + ((v >> 3) & 0x7ffffU);
    __rosetta_trace_record(0x10520001U, (uint64_t)(uint32_t)rail_sel, (uint64_t)mode, (uint64_t)uv);
    return uv;
}
unsigned int sub_0010a530(int rail_sel, uint8_t stat_byte, unsigned int accum) {
    unsigned int code = (accum ^ ((unsigned int)(uint32_t)rail_sel << 8) ^ (unsigned int)stat_byte) & 0x00ffffffU;
    __rosetta_trace_record(0xDEAD000aU, (uint64_t)(uint32_t)rail_sel, (uint64_t)stat_byte, (uint64_t)code);
    return code;
}
""",
        callee_role_hints={
            "sub_0010a520": "pmic_read_pgood_and_vout",
            "sub_0010a530": "pmic_disable_fet_and_latch_uvlo",
        },
    ))

    # TR11: UART modem AT-command response expect
    items.append(_make_item(
        "v10_can_tr11_uart_at",
        "uart_modem_at_expect",
        """
int uart_modem_at_expect(int tty_fd, const char *cmd_str, int max_lines, uint32_t baud_code) {
    if (!cmd_str) return -9;
    char rx_line[88];
    memset(rx_line, 0, sizeof(rx_line));
    uint32_t cmd_hash = baud_code ^ 0x4154U;
    for (int c = 0; c < 32 && cmd_str[c] != '\\0'; c++) {
        cmd_hash = (cmd_hash * 33U) ^ (uint32_t)(unsigned char)cmd_str[c];
    }

    int line_cap = (max_lines & 7) + 2;
    int seen = 0;

    while (seen < line_cap) {
        int n_ch = sub_0010a540(tty_fd, rx_line, (int)sizeof(rx_line) - 1, cmd_hash + (uint32_t)seen);
        rx_line[87] = '\\0';
        if (n_ch >= 2 && rx_line[0] == 'O' && rx_line[1] == 'K') {
            return (int)((cmd_hash ^ (uint32_t)n_ch) & 0x1fffffffU);
        }
        if (n_ch >= 3 && rx_line[0] == '+' && rx_line[1] == 'C') {
            return 50000 + seen * 17 + (int)(unsigned char)rx_line[2];
        }
        cmd_hash ^= ((uint32_t)(unsigned char)rx_line[0] << 4);
        seen++;
    }

    int flush_rc = sub_0010a550(tty_fd, (int)(unsigned char)rx_line[0], cmd_hash);
    return -(1200 + (flush_rc & 0x1ff));
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a540(int tty_fd, char *line_buf, int cap, uint32_t hint);
extern int sub_0010a550(int tty_fd, int last_ch, uint32_t cmd_hash);
""",
        mock_impl_c="""
int sub_0010a540(int tty_fd, char *line_buf, int cap, uint32_t hint) {
    uint32_t h = ((uint32_t)tty_fd * 0x2c1b3c6dU) ^ (hint * 0x297a2d39U);
    int n = (int)((h & 7U) + 3U);
    if (n >= cap) n = cap > 1 ? cap - 1 : 0;
    if (line_buf && n > 0) {
        if ((h & 0x1cU) == 0x04U && n >= 2) {
            line_buf[0] = 'O';
            line_buf[1] = 'K';
            for (int i = 2; i < n; i++) line_buf[i] = (char)('0' + ((h + (uint32_t)i) & 7U));
        } else if ((h & 0x1cU) == 0x0cU && n >= 3) {
            line_buf[0] = '+';
            line_buf[1] = 'C';
            for (int i = 2; i < n; i++) line_buf[i] = (char)('A' + ((h + (uint32_t)i) % 26U));
        } else {
            for (int i = 0; i < n; i++) line_buf[i] = (char)('a' + ((h + (uint32_t)(i * 5)) % 26U));
        }
        line_buf[n] = '\\0';
    }
    __rosetta_trace_record(0x10540001U, (uint64_t)(uint32_t)tty_fd, (uint64_t)hint, (uint64_t)(uint32_t)n);
    return n;
}
int sub_0010a550(int tty_fd, int last_ch, uint32_t cmd_hash) {
    int rc = (int)((((uint32_t)tty_fd ^ cmd_hash) + (uint32_t)(last_ch & 0xff)) & 0x1ffU);
    __rosetta_trace_record(0xDEAD000bU, (uint64_t)(uint32_t)tty_fd, (uint64_t)(uint32_t)last_ch, (uint64_t)(uint32_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a540": "uart_readline_nonblock",
            "sub_0010a550": "uart_flush_fifo_drop_dtr",
        },
    ))

    # TR12: SD/MMC ACMD41 card ready loop
    items.append(_make_item(
        "v10_can_tr12_mmc_cmd",
        "sdmmc_card_init_acmd",
        """
uint32_t sdmmc_card_init_acmd(int host_slot, uint32_t ocr_mask, int try_limit, uint32_t clk_khz) {
    uint32_t resp_words[16];
    for (int i = 0; i < 16; i++) {
        resp_words[i] = ocr_mask ^ ((uint32_t)i * 0x01010101U);
    }

    int tries = (try_limit & 7) + 2;
    uint32_t arg = (ocr_mask & 0x00ffffffU) | 0x40000000U;

    for (int t = 0; t < tries; t++) {
        uint32_t r3 = sub_0010a560(host_slot, arg, resp_words, 16);
        resp_words[t & 15] = r3;
        if ((r3 & 0x80000000U) != 0U) {
            uint32_t ccs = (r3 >> 30) & 1U;
            return (ccs << 28) | ((r3 ^ clk_khz) & 0x0fffffffU);
        }
        if ((r3 & 0x0000000fU) == 0x00000009U && t > 0) {
            return 0x30000000U | (resp_words[0] & 0x00ffffffU);
        }
        arg ^= (r3 & 0xffU);
    }

    uint32_t gate_rc = sub_0010a570(host_slot, resp_words[tries & 15], clk_khz);
    return 0xc0000000U | (gate_rc & 0x00ffffffU);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a560(int host_slot, uint32_t acmd_arg, uint32_t *resp_words, int n_words);
extern uint32_t sub_0010a570(int host_slot, uint32_t last_ocr, uint32_t clk_khz);
""",
        mock_impl_c="""
uint32_t sub_0010a560(int host_slot, uint32_t acmd_arg, uint32_t *resp_words, int n_words) {
    uint32_t w = ((uint32_t)host_slot * 0x9e3779b9U) ^ (acmd_arg * 0x85ebca6bU);
    if (resp_words && n_words > 0) {
        w ^= resp_words[0];
        resp_words[n_words - 1] = w;
    }
    uint32_t r3 = ((w & 7U) == 1U) ? (0x80000000U | (w & 0x7fffffffU)) : (w & 0x7fffffffU);
    __rosetta_trace_record(0x10560001U, (uint64_t)(uint32_t)host_slot, (uint64_t)acmd_arg, (uint64_t)r3);
    return r3;
}
uint32_t sub_0010a570(int host_slot, uint32_t last_ocr, uint32_t clk_khz) {
    uint32_t rc = (last_ocr ^ clk_khz ^ ((uint32_t)host_slot << 16)) & 0x00ffffffU;
    __rosetta_trace_record(0xDEAD000cU, (uint64_t)(uint32_t)host_slot, (uint64_t)last_ocr, (uint64_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a560": "sdmmc_issue_acmd41",
            "sub_0010a570": "sdmmc_power_gate_slot",
        },
    ))

    # TR13: NVMe admin completion queue reaper
    items.append(_make_item(
        "v10_can_tr13_nvme_cq",
        "nvme_admin_cq_reap",
        """
uint64_t nvme_admin_cq_reap(int qid, const uint32_t *cids, int n_cids, uint32_t spin_max) {
    if (!cids || n_cids <= 0) return 0x8000000000000001ULL;
    uint32_t cqe_blk[20];
    for (int i = 0; i < 20; i++) {
        cqe_blk[i] = cids[i % n_cids];
    }

    uint32_t spins = (spin_max & 7U) + 2U;
    uint32_t cur = 0;
    uint64_t reap_acc = 0x10203040ULL;

    while (cur < spins) {
        int hit = sub_0010a580(qid, cqe_blk, 20, cur);
        uint32_t cid_got = cqe_blk[2];
        uint32_t sf = cqe_blk[3] & 0xffffU;
        reap_acc = (reap_acc * 65599ULL) ^ ((uint64_t)cid_got << 16) ^ (uint64_t)sf;
        if (hit > 0 && (cid_got & 7U) == (cids[cur % (uint32_t)n_cids] & 7U)) {
            return (reap_acc & 0x00ffffffffffffffULL) | 0x0100000000000000ULL;
        }
        if (sf == 0U && hit != 0) {
            return (reap_acc & 0x00ffffffffffffffULL) | 0x0200000000000000ULL;
        }
        cqe_blk[(cur + 4U) % 20U] ^= (uint32_t)hit;
        cur++;
    }

    uint64_t dead_rc = sub_0010a590(qid, cqe_blk[3], reap_acc);
    return 0xee00000000000000ULL | (dead_rc & 0x00ffffffffffffffULL);
}
""",
        split="train",
        extra_deps="""
extern int sub_0010a580(int qid, uint32_t *cqe_blk, int n_words, uint32_t spin);
extern uint64_t sub_0010a590(int qid, uint32_t last_sf, uint64_t reap_acc);
""",
        mock_impl_c="""
int sub_0010a580(int qid, uint32_t *cqe_blk, int n_words, uint32_t spin) {
    uint32_t h = ((uint32_t)qid * 0x7feb352dU) ^ (spin * 0x846ca68bU);
    if (cqe_blk && n_words >= 4) {
        h ^= cqe_blk[0];
        cqe_blk[0] = h;
        cqe_blk[1] = h >> 7;
        cqe_blk[2] = (h >> 11) & 0xffffU;
        cqe_blk[3] = ((h & 0x1fU) == 0x15U) ? 0U : ((h >> 16) & 0x3ffU);
    }
    int hit = (int)(h & 3U);
    __rosetta_trace_record(0x10580001U, (uint64_t)(uint32_t)qid, (uint64_t)spin, (uint64_t)(uint32_t)hit);
    return hit;
}
uint64_t sub_0010a590(int qid, uint32_t last_sf, uint64_t reap_acc) {
    uint64_t v = (reap_acc ^ ((uint64_t)(uint32_t)qid << 20) ^ (uint64_t)last_sf) & 0x0000ffffffffffffULL;
    __rosetta_trace_record(0xDEAD000dU, (uint64_t)(uint32_t)qid, (uint64_t)last_sf, v);
    return v;
}
""",
        callee_role_hints={
            "sub_0010a580": "nvme_poll_cq_entry",
            "sub_0010a590": "nvme_abort_doorbell_mark_dead",
        },
    ))

    # TR14: Ethernet PHY MDIO auto-negotiation poll
    items.append(_make_item(
        "v10_can_tr14_eth_mdio",
        "eth_phy_autoneg_poll",
        """
int eth_phy_autoneg_poll(int mdio_bus, uint32_t phy_id, int poll_cycles, uint32_t adv_caps) {
    uint16_t mii_regs[32];
    for (int i = 0; i < 32; i++) {
        mii_regs[i] = (uint16_t)((adv_caps + (uint32_t)(i * 17)) & 0xffffU);
    }

    int max_c = (poll_cycles & 7) + 2;
    int cyc = 0;

    do {
        uint32_t bmsr = sub_0010a5a0(mdio_bus, phy_id & 0x1fU, mii_regs, 32);
        mii_regs[cyc & 31] = (uint16_t)(bmsr & 0xffffU);
        if ((bmsr & 0x0024U) == 0x0024U) {
            return (int)(((bmsr & 0xffffU) << 8) | (uint32_t)(mii_regs[5] & 0xffU));
        }
        if ((bmsr & 0x0004U) != 0U && (adv_caps & 3U) == 1U) {
            return 0x01000000 + (int)(bmsr & 0xffffU) + cyc;
        }
        cyc++;
    } while (cyc < max_c);

    int iso_rc = sub_0010a5b0(mdio_bus, phy_id & 0x1fU, (int)mii_regs[1]);
    return -(4000 + (iso_rc & 0x3ff));
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a5a0(int mdio_bus, uint32_t phy_id, uint16_t *mii_regs, int n_regs);
extern int sub_0010a5b0(int mdio_bus, uint32_t phy_id, int bmsr_last);
""",
        mock_impl_c="""
uint32_t sub_0010a5a0(int mdio_bus, uint32_t phy_id, uint16_t *mii_regs, int n_regs) {
    uint32_t q = ((uint32_t)mdio_bus * 0x45d9f3bU) ^ (phy_id * 0x27d4eb2dU);
    if (mii_regs && n_regs > 5) {
        q ^= (uint32_t)mii_regs[0];
        mii_regs[1] = (uint16_t)(q & 0xffffU);
        mii_regs[5] = (uint16_t)((q >> 8) & 0xffffU);
    }
    uint32_t bmsr = q & 0xffffU;
    __rosetta_trace_record(0x105a0001U, (uint64_t)(uint32_t)mdio_bus, (uint64_t)phy_id, (uint64_t)bmsr);
    return bmsr;
}
int sub_0010a5b0(int mdio_bus, uint32_t phy_id, int bmsr_last) {
    int rc = (int)((((uint32_t)mdio_bus << 5) ^ phy_id ^ (uint32_t)(bmsr_last & 0xffff)) & 0x3ffU);
    __rosetta_trace_record(0xDEAD000eU, (uint64_t)(uint32_t)mdio_bus, (uint64_t)phy_id, (uint64_t)(uint32_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a5a0": "mdio_read_bmsr_and_lpa",
            "sub_0010a5b0": "mdio_isolate_and_powerdown_phy",
        },
    ))

    return items


# =============================================================================
# Dev split: 4 items (0x0010a5c0 - 0x0010a63f) — distinct domains & vocabulary
# =============================================================================


def get_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # DV01: Battery-backed RTC shadow register sync
    items.append(_make_item(
        "v10_can_dv01_rtc_alarm",
        "rtc_alarm_sync_barrier",
        """
int64_t rtc_alarm_sync_barrier(int rtc_unit, uint64_t epoch_hint, int tick_window, uint32_t tz_bias) {
    uint8_t bcd_shadow[76];
    for (int z = 0; z < 76; z++) {
        bcd_shadow[z] = (uint8_t)(((epoch_hint >> (z & 31)) ^ (uint64_t)(z * 7)) & 0xffU);
    }

    int quota = (tick_window & 7) + 2;
    int pass = 0;
    uint64_t prev_sec = epoch_hint & 0x3ffULL;

    while (pass < quota) {
        uint64_t latched = sub_0010a5c0(rtc_unit, bcd_shadow, 76, tz_bias + (uint32_t)pass);
        uint64_t sec_part = latched & 0x3ffULL;
        bcd_shadow[(pass * 9) % 76] ^= (uint8_t)(sec_part & 0xffU);
        if (sec_part == prev_sec) {
            return (int64_t)((latched & 0x00ffffffULL) + (uint64_t)bcd_shadow[pass % 76]);
        }
        if ((latched & 0x1c00ULL) == 0x1400ULL) {
            return (int64_t)(0x4000000ULL | (latched & 0x00ffffffULL));
        }
        prev_sec = sec_part;
        pass++;
    }

    int64_t clr_stat = sub_0010a5d0(rtc_unit, prev_sec, (uint32_t)bcd_shadow[75]);
    return -7000000 - (clr_stat & 0x7fff);
}
""",
        split="dev",
        extra_deps="""
extern uint64_t sub_0010a5c0(int rtc_unit, uint8_t *shadow_mem, int shadow_len, uint32_t tz_arg);
extern int64_t sub_0010a5d0(int rtc_unit, uint64_t stale_sec, uint32_t last_bcd);
""",
        mock_impl_c="""
uint64_t sub_0010a5c0(int rtc_unit, uint8_t *shadow_mem, int shadow_len, uint32_t tz_arg) {
    uint64_t k = ((uint64_t)(uint32_t)rtc_unit * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)tz_arg * 0xbf58476d1ce4e5b9ULL);
    if (shadow_mem && shadow_len > 0) {
        k ^= (uint64_t)shadow_mem[0] << 5;
        int bound = shadow_len < 76 ? shadow_len : 76;
        for (int p = 0; p < bound; p++) {
            shadow_mem[p] = (uint8_t)(((k >> (p & 31)) + (uint64_t)p) & 0xffU);
        }
    }
    uint64_t stamp = (k >> 13) & 0x00ffffffULL;
    __rosetta_trace_record(0x205c0001U, (uint64_t)(uint32_t)rtc_unit, (uint64_t)tz_arg, stamp);
    return stamp;
}
int64_t sub_0010a5d0(int rtc_unit, uint64_t stale_sec, uint32_t last_bcd) {
    int64_t v = (int64_t)((stale_sec ^ ((uint64_t)(uint32_t)rtc_unit << 6) ^ (uint64_t)last_bcd) & 0x7fffULL);
    __rosetta_trace_record(0xDEAD0011U, (uint64_t)(uint32_t)rtc_unit, stale_sec, (uint64_t)v);
    return v;
}
""",
        callee_role_hints={
            "sub_0010a5c0": "rtc_latch_bcd_shadow",
            "sub_0010a5d0": "rtc_clear_alarm_irq_disable_trickle",
        },
    ))

    # DV02: BLE GATT indication confirmation drain
    items.append(_make_item(
        "v10_can_dv02_ble_gatt",
        "ble_gatt_indication_drain",
        """
uint32_t ble_gatt_indication_drain(int conn_h, const uint8_t *att_seed, int seed_sz, uint32_t mtu_hint) {
    if (!att_seed || seed_sz <= 0) return 0xa0000001U;
    uint8_t gatt_pdu[84];
    for (int m = 0; m < 84; m++) {
        gatt_pdu[m] = att_seed[m % seed_sz] ^ (uint8_t)(m * 3);
    }

    uint32_t quota = (mtu_hint & 7U) + 3U;
    uint32_t att_roll = (mtu_hint & 0xffffU) ^ 0x1e00U;

    for (uint32_t hop = 0; hop < quota; hop++) {
        int octets = sub_0010a5e0(conn_h, gatt_pdu, 84, hop);
        uint8_t op = gatt_pdu[0];
        uint16_t handle = (uint16_t)(((uint16_t)gatt_pdu[1] << 8) | gatt_pdu[2]);
        att_roll = ((att_roll * 17U) ^ (uint32_t)handle ^ (uint32_t)(octets & 0xff)) & 0x0fffffffU;
        if (op == 0x1eU) {
            return 0x50000000U | att_roll;
        }
        if (op == 0x03U && octets >= 3) {
            return 0x60000000U | ((uint32_t)handle << 8) | (uint32_t)(octets & 0xff);
        }
        gatt_pdu[(hop + 11U) % 84U] ^= (uint8_t)(att_roll & 0xffU);
    }

    uint32_t disc_err = sub_0010a5f0(conn_h, att_roll, gatt_pdu[83]);
    return 0xb0000000U | (disc_err & 0x00ffffffU);
}
""",
        split="dev",
        extra_deps="""
extern int sub_0010a5e0(int conn_h, uint8_t *pdu_mem, int pdu_cap, uint32_t hop);
extern uint32_t sub_0010a5f0(int conn_h, uint32_t att_roll, uint8_t last_oct);
""",
        mock_impl_c="""
int sub_0010a5e0(int conn_h, uint8_t *pdu_mem, int pdu_cap, uint32_t hop) {
    uint32_t w = ((uint32_t)conn_h * 0x517cc1b7U) ^ (hop * 0x369dea0fU);
    if (pdu_mem && pdu_cap >= 4) {
        w ^= (uint32_t)pdu_mem[0] * 41U;
        uint8_t op = ((w & 7U) == 3U) ? 0x1eU : (((w & 7U) == 6U) ? 0x03U : (uint8_t)(0x10U + (w & 0x0fU)));
        pdu_mem[0] = op;
        pdu_mem[1] = (uint8_t)((w >> 5) & 0xffU);
        pdu_mem[2] = (uint8_t)((w >> 13) & 0xffU);
        pdu_mem[3] = (uint8_t)((w >> 21) & 0xffU);
    }
    int octets = (int)((w & 31U) + 2U);
    __rosetta_trace_record(0x205e0001U, (uint64_t)(uint32_t)conn_h, (uint64_t)hop, (uint64_t)(uint32_t)octets);
    return octets;
}
uint32_t sub_0010a5f0(int conn_h, uint32_t att_roll, uint8_t last_oct) {
    uint32_t r = (att_roll ^ ((uint32_t)conn_h << 10) ^ (uint32_t)last_oct) & 0x00ffffffU;
    __rosetta_trace_record(0xDEAD0012U, (uint64_t)(uint32_t)conn_h, (uint64_t)att_roll, (uint64_t)r);
    return r;
}
""",
        callee_role_hints={
            "sub_0010a5e0": "ble_l2cap_dequeue_att",
            "sub_0010a5f0": "ble_terminate_l2cap_free_credit",
        },
    ))

    # DV03: Raw NAND flash page program + ECC status
    items.append(_make_item(
        "v10_can_dv03_nand_ecc",
        "nand_page_program_wait",
        """
int nand_page_program_wait(int chip_sel, uint8_t *oob_out, int oob_cap, uint32_t page_row) {
    if (!oob_out || oob_cap <= 0) return -19;
    uint8_t ecc_synd[72];
    memset(ecc_synd, 0xff, sizeof(ecc_synd));
    int copy_lim = oob_cap < 32 ? oob_cap : 32;
    int max_checks = (int)((page_row >> 2) & 7U) + 2;
    int probe = 0;

    do {
        uint32_t sr = sub_0010a600(chip_sel, page_row + (uint32_t)probe, ecc_synd, 72);
        int flips = (int)((sr >> 8) & 15U);
        if ((sr & 0x41U) == 0x40U) {
            memcpy(oob_out, ecc_synd, (size_t)copy_lim);
            return (int)((sr & 0xffffU) + (uint32_t)(probe * 13));
        }
        if ((sr & 0x40U) != 0U && flips <= 2) {
            oob_out[0] = ecc_synd[probe & 63];
            return 0x20000 + flips * 64 + (int)ecc_synd[1];
        }
        ecc_synd[64 + (probe & 7)] = (uint8_t)(sr & 0xffU);
        probe++;
    } while (probe < max_checks);

    int bad_rc = sub_0010a610(chip_sel, page_row, ecc_synd[64]);
    oob_out[0] = (uint8_t)(bad_rc & 0xff);
    return -(6000 + (bad_rc & 0x3ff));
}
""",
        split="dev",
        extra_deps="""
extern uint32_t sub_0010a600(int chip_sel, uint32_t row_addr, uint8_t *ecc_buf, int buf_sz);
extern int sub_0010a610(int chip_sel, uint32_t row_addr, uint8_t fail_sr);
""",
        mock_impl_c="""
uint32_t sub_0010a600(int chip_sel, uint32_t row_addr, uint8_t *ecc_buf, int buf_sz) {
    uint32_t g = ((uint32_t)chip_sel * 0x165667b1U) ^ (row_addr * 0x9e3779b1U);
    if (ecc_buf && buf_sz > 0) {
        int lim = buf_sz < 64 ? buf_sz : 64;
        for (int i = 0; i < lim; i++) {
            ecc_buf[i] = (uint8_t)(((g >> (i & 7)) ^ (uint32_t)(i * 43)) & 0xffU);
        }
    }
    uint32_t sr = (g & 0x0fffU);
    __rosetta_trace_record(0x20600001U, (uint64_t)(uint32_t)chip_sel, (uint64_t)row_addr, (uint64_t)sr);
    return sr;
}
int sub_0010a610(int chip_sel, uint32_t row_addr, uint8_t fail_sr) {
    int rc = (int)((((uint32_t)chip_sel * 29U) ^ row_addr ^ (uint32_t)fail_sr) & 0x3ffU);
    __rosetta_trace_record(0xDEAD0013U, (uint64_t)(uint32_t)chip_sel, (uint64_t)row_addr, (uint64_t)(uint32_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a600": "nand_read_status_and_oob",
            "sub_0010a610": "nand_mark_block_bad_deselect_ce",
        },
    ))

    # DV04: IEEE-1588 PTP hardware clock servo convergence
    items.append(_make_item(
        "v10_can_dv04_ptp_clock",
        "ptp_servo_offset_converge",
        """
int64_t ptp_servo_offset_converge(int phc_idx, const int *delay_ns, int n_delays, int64_t max_drift) {
    if (!delay_ns || n_delays <= 0) return -88;
    int64_t stamp_pair[12];
    for (int u = 0; u < 12; u++) {
        stamp_pair[u] = (int64_t)(delay_ns[u % n_delays] & 0x3fff);
    }

    int64_t tol = 64 + (max_drift & 0x1ff);
    int bound = n_delays < 8 ? n_delays : 8;
    int step = 0;
    int64_t integral = 0;

    while (step < bound) {
        int64_t offset = sub_0010a620(phc_idx, stamp_pair, 12, delay_ns[step] & 0x7ff);
        int64_t abs_off = offset < 0 ? -offset : offset;
        integral += (offset / 4);
        stamp_pair[step % 12] = offset;
        if (abs_off <= tol) {
            return integral + offset + (int64_t)(step * 37);
        }
        if ((abs_off & 0x1f) == 0x1b) {
            return 500000 + offset + stamp_pair[0];
        }
        step++;
    }

    int64_t frz = sub_0010a630(phc_idx, integral, stamp_pair[11]);
    return -5000000 - (frz & 0xffff);
}
""",
        split="dev",
        extra_deps="""
extern int64_t sub_0010a620(int phc_idx, int64_t *stamps, int n_stamps, int path_delay);
extern int64_t sub_0010a630(int phc_idx, int64_t integral, int64_t tail_stamp);
""",
        mock_impl_c="""
int64_t sub_0010a620(int phc_idx, int64_t *stamps, int n_stamps, int path_delay) {
    uint32_t h = ((uint32_t)phc_idx * 0x27d4eb2dU) ^ ((uint32_t)path_delay * 0x165667b1U);
    if (stamps && n_stamps > 0) {
        h ^= (uint32_t)(stamps[0] & 0xffff);
        stamps[n_stamps - 1] = (int64_t)(int32_t)((int32_t)(h & 0xfffU) - 2048);
    }
    int64_t off = (int64_t)((int32_t)(h & 0xfffU) - 2048);
    __rosetta_trace_record(0x20620001U, (uint64_t)(uint32_t)phc_idx, (uint64_t)(uint32_t)path_delay, (uint64_t)off);
    return off;
}
int64_t sub_0010a630(int phc_idx, int64_t integral, int64_t tail_stamp) {
    int64_t rc = (int64_t)((((uint64_t)(uint32_t)phc_idx << 8) ^ (uint64_t)integral ^ (uint64_t)tail_stamp) & 0xffffULL);
    __rosetta_trace_record(0xDEAD0014U, (uint64_t)(uint32_t)phc_idx, (uint64_t)integral, (uint64_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a620": "ptp_sample_hw_timestamps",
            "sub_0010a630": "ptp_freeze_adjfreq_drop_mcast",
        },
    ))

    return items


# =============================================================================
# Eval split: 6 items (0x0010a640 - 0x0010a6ff) — distinct domains & vocabulary
# =============================================================================


def get_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # EV01: USB EP0 control transfer stage machine
    items.append(_make_item(
        "v10_can_ev01_usb_urb",
        "usb_ep0_control_settle",
        """
int usb_ep0_control_settle(int hub_port, const uint8_t *setup_pkt, int setup_sz, unsigned int ep_flags) {
    if (!setup_pkt || setup_sz <= 0) return -53;
    uint8_t urb_slab[68];
    memset(urb_slab, 0x33, sizeof(urb_slab));
    int hdr_take = setup_sz < 8 ? setup_sz : 8;
    memcpy(urb_slab, setup_pkt, (size_t)hdr_take);

    unsigned int stage_lim = (ep_flags & 7U) + 2U;
    uint32_t xact_sum = (uint32_t)setup_pkt[0] ^ (ep_flags << 4);

    for (unsigned int stg = 0; stg < stage_lim; stg++) {
        int actual = sub_0010a640(hub_port, urb_slab, 68, stg);
        xact_sum = (xact_sum * 29U) ^ (uint32_t)(actual & 0xff) ^ (uint32_t)urb_slab[(stg * 5U) & 63U];
        if (actual == 0 && (urb_slab[1] & 3U) == 2U) {
            return (int)(xact_sum & 0x1fffffffU);
        }
        if (actual > 0 && actual < 8) {
            return 0x20000000 + actual * 256 + (int)(urb_slab[actual & 63]);
        }
        urb_slab[60 + (stg & 7U)] = (uint8_t)(actual & 0xff);
    }

    int halt_rc = sub_0010a650(hub_port, (int)urb_slab[60], xact_sum);
    return -(8000 + (halt_rc & 0x3ff));
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010a640(int hub_port, uint8_t *urb_buf, int slab_sz, unsigned int stage);
extern int sub_0010a650(int hub_port, int last_len, uint32_t xact_sum);
""",
        mock_impl_c="""
int sub_0010a640(int hub_port, uint8_t *urb_buf, int slab_sz, unsigned int stage) {
    uint32_t v = ((uint32_t)hub_port * 0x62a9d9edU) ^ ((uint32_t)stage * 0x94d049bbU);
    if (urb_buf && slab_sz > 0) {
        v ^= (uint32_t)urb_buf[0] * 73U;
        int n = slab_sz < 60 ? slab_sz : 60;
        for (int i = 0; i < n; i++) {
            urb_buf[i] = (uint8_t)((v + (uint32_t)(i * 31)) & 0xffU);
        }
    }
    int actual = ((v & 7U) == 0U) ? 0 : (int)((v >> 3) & 31U);
    __rosetta_trace_record(0x30640001U, (uint64_t)(uint32_t)hub_port, (uint64_t)stage, (uint64_t)(uint32_t)actual);
    return actual;
}
int sub_0010a650(int hub_port, int last_len, uint32_t xact_sum) {
    int rc = (int)((((uint32_t)hub_port << 4) ^ (uint32_t)(last_len & 0xff) ^ xact_sum) & 0x3ffU);
    __rosetta_trace_record(0xDEAD0021U, (uint64_t)(uint32_t)hub_port, (uint64_t)(uint32_t)last_len, (uint64_t)(uint32_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a640": "usb_reap_ep0_urb",
            "sub_0010a650": "usb_stall_ep0_unlink_urb",
        },
    ))

    # EV02: Automotive LIN 2.x master schedule slot collector
    items.append(_make_item(
        "v10_can_ev02_lin_sched",
        "lin_bus_frame_collect",
        """
unsigned int lin_bus_frame_collect(int lin_uart, uint32_t pid_table, int slot_quota, uint32_t baud_div) {
    uint8_t lin_wire[64];
    for (int b = 0; b < 64; b++) {
        lin_wire[b] = (uint8_t)((pid_table >> (b & 15)) & 0xffU);
    }

    int max_slots = (slot_quota & 7) + 2;
    int slot = 0;
    int ok_quorum = 0;
    unsigned int bus_digest = (unsigned int)(baud_div & 0xffffU);

    while (slot < max_slots) {
        uint32_t pid = ((pid_table >> ((slot * 4) & 24)) & 0x3fU);
        int csum_ok = sub_0010a660(lin_uart, pid, lin_wire, 64);
        bus_digest = ((bus_digest * 19U) ^ (unsigned int)lin_wire[slot & 63] ^ (unsigned int)pid) & 0x0fffffffU;
        if (pid == 0x3dU && csum_ok > 0) {
            return 0x40000000U | bus_digest;
        }
        if (csum_ok > 0) {
            ok_quorum++;
            if (ok_quorum >= 2) {
                return 0x20000000U | bus_digest | ((unsigned int)slot << 24);
            }
        }
        slot++;
    }

    unsigned int sleep_rc = sub_0010a670(lin_uart, baud_div, lin_wire[63]);
    return 0xe0000000U | (sleep_rc & 0x00ffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010a660(int lin_uart, uint32_t pid, uint8_t *wire_buf, int wire_len);
extern unsigned int sub_0010a670(int lin_uart, uint32_t baud_div, uint8_t tail_csum);
""",
        mock_impl_c="""
int sub_0010a660(int lin_uart, uint32_t pid, uint8_t *wire_buf, int wire_len) {
    uint32_t s = ((uint32_t)lin_uart * 0x3243f6a8U) ^ (pid * 0x885a308dU);
    if (wire_buf && wire_len > 0) {
        s ^= (uint32_t)wire_buf[0];
        int lim = wire_len < 64 ? wire_len : 64;
        for (int i = 0; i < lim; i++) {
            wire_buf[i] = (uint8_t)(((s >> (i & 7)) + (uint32_t)(i * 17)) & 0xffU);
        }
    }
    int ok = (s & 3U) == 1U ? 1 : 0;
    __rosetta_trace_record(0x30660001U, (uint64_t)(uint32_t)lin_uart, (uint64_t)pid, (uint64_t)(uint32_t)ok);
    return ok;
}
unsigned int sub_0010a670(int lin_uart, uint32_t baud_div, uint8_t tail_csum) {
    unsigned int rc = (unsigned int)((((uint32_t)lin_uart << 6) ^ baud_div ^ (uint32_t)tail_csum) & 0x00ffffffU);
    __rosetta_trace_record(0xDEAD0022U, (uint64_t)(uint32_t)lin_uart, (uint64_t)baud_div, (uint64_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a660": "lin_transact_schedule_slot",
            "sub_0010a670": "lin_broadcast_sleep_disable_trx",
        },
    ))

    # EV03: TPM 2.0 TIS locality request & command completion
    items.append(_make_item(
        "v10_can_ev03_tpm_pcr",
        "tpm_locality_command_wait",
        """
uint64_t tpm_locality_command_wait(int locality, const uint32_t *pcr_mask, int n_masks, uint32_t auth_nonce) {
    if (!pcr_mask || n_masks <= 0) return 0xdead000000000099ULL;
    uint8_t tis_fifo[92];
    for (int i = 0; i < 92; i++) {
        tis_fifo[i] = (uint8_t)((pcr_mask[i % n_masks] >> ((i & 3) * 8)) & 0xffU);
    }

    int tries = (int)(auth_nonce & 7U) + 2;
    int iter = 0;
    uint64_t pcr_fold = ((uint64_t)auth_nonce << 12) ^ 0x2020U;

    do {
        uint32_t tpm_rc = sub_0010a680(locality & 7, tis_fifo, 92, auth_nonce + (uint32_t)iter);
        pcr_fold = (pcr_fold * 257ULL) ^ (uint64_t)tpm_rc ^ (uint64_t)tis_fifo[(iter * 11) % 92];
        if (tpm_rc == 0U) {
            return (pcr_fold & 0x00ffffffffffffffULL) | 0x0700000000000000ULL;
        }
        if ((tpm_rc & 0x0ffU) == 0x0a5U) {
            return (pcr_fold & 0x00ffffffffffffffULL) | 0x0900000000000000ULL;
        }
        tis_fifo[(iter + 2) % 92] ^= (uint8_t)(tpm_rc & 0xffU);
        iter++;
    } while (iter < tries);

    uint64_t rel_code = sub_0010a690(locality & 7, tis_fifo[91], pcr_fold);
    return 0xfd00000000000000ULL | (rel_code & 0x00ffffffffffffffULL);
}
""",
        split="eval",
        extra_deps="""
extern uint32_t sub_0010a680(int locality, uint8_t *fifo_mem, int fifo_sz, uint32_t nonce);
extern uint64_t sub_0010a690(int locality, uint8_t tail_byte, uint64_t pcr_fold);
""",
        mock_impl_c="""
uint32_t sub_0010a680(int locality, uint8_t *fifo_mem, int fifo_sz, uint32_t nonce) {
    uint32_t x = ((uint32_t)locality * 0x7a143589U) ^ (nonce * 0x2545f491U);
    if (fifo_mem && fifo_sz > 0) {
        x ^= (uint32_t)fifo_mem[0] * 193U;
        int bound = fifo_sz < 92 ? fifo_sz : 92;
        for (int i = 0; i < bound; i++) {
            fifo_mem[i] = (uint8_t)((x ^ (uint32_t)(i * 53)) & 0xffU);
        }
    }
    uint32_t rc = ((x & 7U) == 4U) ? 0U : (((x & 7U) == 6U) ? 0x10a5U : (x & 0x3ffU) + 1U);
    __rosetta_trace_record(0x30680001U, (uint64_t)(uint32_t)locality, (uint64_t)nonce, (uint64_t)rc);
    return rc;
}
uint64_t sub_0010a690(int locality, uint8_t tail_byte, uint64_t pcr_fold) {
    uint64_t out = (pcr_fold ^ ((uint64_t)(uint32_t)locality << 16) ^ (uint64_t)tail_byte) & 0x0000ffffffffffffULL;
    __rosetta_trace_record(0xDEAD0023U, (uint64_t)(uint32_t)locality, (uint64_t)tail_byte, out);
    return out;
}
""",
        callee_role_hints={
            "sub_0010a680": "tpm_tis_poll_sts_and_read_fifo",
            "sub_0010a690": "tpm_relinquish_locality_zeroize",
        },
    ))

    # EV04: IEEE 802.15.4 / Zigbee CSMA-CA CCA backoff
    items.append(_make_item(
        "v10_can_ev04_zigbee_cca",
        "zigbee_mac_csma_backoff",
        """
int zigbee_mac_csma_backoff(int radio_ch, uint8_t *ack_dst, int ack_len, uint32_t pan_id) {
    if (!ack_dst || ack_len <= 0) return -61;
    uint8_t psdu_buf[80];
    memset(psdu_buf, 0x7e, sizeof(psdu_buf));
    int out_n = ack_len < 16 ? ack_len : 16;
    uint8_t dsn = (uint8_t)(pan_id & 0xffU);
    int max_nb = (int)((pan_id >> 8) & 7U) + 2;

    for (int nb = 0; nb < max_nb; nb++) {
        int cca_rc = sub_0010a6a0(radio_ch & 31, pan_id & 0xffffU, psdu_buf, nb);
        if (cca_rc == 1 && psdu_buf[2] == dsn) {
            memcpy(ack_dst, psdu_buf, (size_t)out_n);
            return 0x1000 + nb * 64 + (int)psdu_buf[0];
        }
        if (cca_rc == 2) {
            ack_dst[0] = psdu_buf[1];
            return 0x4000 + ((int)psdu_buf[3] << 4) + nb;
        }
        psdu_buf[72 + (nb & 7)] = (uint8_t)(cca_rc & 0xff);
    }

    int off_rc = sub_0010a6b0(radio_ch & 31, pan_id & 0xffffU, psdu_buf[72]);
    ack_dst[0] = (uint8_t)(off_rc & 0xff);
    return -(9500 + (off_rc & 0x1ff));
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010a6a0(int radio_ch, uint32_t pan_id, uint8_t *psdu, int backoff_nb);
extern int sub_0010a6b0(int radio_ch, uint32_t pan_id, uint8_t last_cca);
""",
        mock_impl_c="""
int sub_0010a6a0(int radio_ch, uint32_t pan_id, uint8_t *psdu, int backoff_nb) {
    uint32_t r = ((uint32_t)radio_ch * 0x4cf5ad43U) ^ (pan_id * 0x2f6e2b1U) ^ ((uint32_t)backoff_nb * 0x9e3779b9U);
    if (psdu) {
        for (int i = 0; i < 72; i++) {
            psdu[i] = (uint8_t)((r + (uint32_t)(i * 29)) & 0xffU);
        }
        if ((r & 7U) == 1U) psdu[2] = (uint8_t)(pan_id & 0xffU);
    }
    int rc = (int)(r & 3U);
    __rosetta_trace_record(0x306a0001U, (uint64_t)(uint32_t)radio_ch, (uint64_t)pan_id, (uint64_t)(uint32_t)rc);
    return rc;
}
int sub_0010a6b0(int radio_ch, uint32_t pan_id, uint8_t last_cca) {
    int rc = (int)((((uint32_t)radio_ch << 3) ^ pan_id ^ (uint32_t)last_cca) & 0x1ffU);
    __rosetta_trace_record(0xDEAD0024U, (uint64_t)(uint32_t)radio_ch, (uint64_t)pan_id, (uint64_t)(uint32_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a6a0": "zigbee_run_cca_tx_wait_ack",
            "sub_0010a6b0": "zigbee_force_trx_off_purge_fifo",
        },
    ))

    # EV05: DALI lighting ballast Manchester backward-frame scan
    items.append(_make_item(
        "v10_can_ev05_dali_bus",
        "dali_ballast_query_scan",
        """
uint32_t dali_ballast_query_scan(int dali_line, const char *zone_tag, int short_addr, uint32_t gear_mask) {
    if (!zone_tag) return 0xc0000001U;
    char manch_bits[76];
    memset(manch_bits, '0', sizeof(manch_bits));
    uint32_t tag_mix = gear_mask ^ 0xda11U;
    for (int i = 0; i < 24 && zone_tag[i] != '\\0'; i++) {
        tag_mix = (tag_mix * 37U) ^ (uint32_t)(unsigned char)zone_tag[i];
    }

    int addr_cur = short_addr & 63;
    int scans = (int)((gear_mask >> 4) & 7U) + 2;
    int step = 0;

    while (step < scans) {
        int bframe = sub_0010a6c0(dali_line, addr_cur, manch_bits, 76);
        tag_mix = ((tag_mix << 4) | (tag_mix >> 28)) ^ (uint32_t)(bframe & 0xff) ^ (uint32_t)(unsigned char)manch_bits[step % 76];
        if (bframe == 0xff) {
            return 0x10000000U | ((uint32_t)addr_cur << 16) | (tag_mix & 0xffffU);
        }
        if (bframe > 0 && bframe < 0x80 && manch_bits[0] == '1') {
            return 0x20000000U | ((uint32_t)bframe << 8) | (uint32_t)addr_cur;
        }
        addr_cur = (addr_cur + 1) & 63;
        step++;
    }

    uint32_t q_rc = sub_0010a6d0(dali_line, addr_cur, tag_mix);
    return 0xf8000000U | (q_rc & 0x00ffffffU);
}
""",
        split="eval",
        extra_deps="""
extern int sub_0010a6c0(int dali_line, int short_addr, char *manch_buf, int buf_sz);
extern uint32_t sub_0010a6d0(int dali_line, int last_addr, uint32_t tag_mix);
""",
        mock_impl_c="""
int sub_0010a6c0(int dali_line, int short_addr, char *manch_buf, int buf_sz) {
    uint32_t p = ((uint32_t)dali_line * 0x5f356495U) ^ ((uint32_t)short_addr * 0x1d872b41U);
    if (manch_buf && buf_sz > 0) {
        int lim = buf_sz < 76 ? buf_sz : 76;
        for (int i = 0; i < lim; i++) {
            manch_buf[i] = ((p >> (i & 15)) & 1U) ? '1' : '0';
        }
    }
    int bf = ((p & 7U) == 2U) ? 0xff : (int)((p >> 3) & 0xffU);
    __rosetta_trace_record(0x306c0001U, (uint64_t)(uint32_t)dali_line, (uint64_t)(uint32_t)short_addr, (uint64_t)(uint32_t)bf);
    return bf;
}
uint32_t sub_0010a6d0(int dali_line, int last_addr, uint32_t tag_mix) {
    uint32_t rc = (tag_mix ^ ((uint32_t)dali_line << 8) ^ (uint32_t)last_addr) & 0x00ffffffU;
    __rosetta_trace_record(0xDEAD0025U, (uint64_t)(uint32_t)dali_line, (uint64_t)(uint32_t)last_addr, (uint64_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a6c0": "dali_sample_backward_frame",
            "sub_0010a6d0": "dali_quiesce_rail_clear_collision",
        },
    ))

    # EV06: FPGA JTAG / Slave-Serial DONE pin configuration monitor
    items.append(_make_item(
        "v10_can_ev06_fpga_jtag",
        "fpga_jtag_bitstream_done",
        """
int64_t fpga_jtag_bitstream_done(int tap_port, const uint32_t *cfg_words, int n_words, uint32_t idcode_exp) {
    if (!cfg_words || n_words <= 0) return -77;
    uint32_t ir_dr_buf[24];
    for (int i = 0; i < 24; i++) {
        ir_dr_buf[i] = cfg_words[i % n_words] ^ idcode_exp;
    }

    int max_shifts = (n_words & 7) + 2;
    int sh = 0;
    int64_t bit_crc = (int64_t)(idcode_exp & 0x0fffffffU);

    do {
        uint32_t pins = sub_0010a6e0(tap_port, ir_dr_buf, 24, cfg_words[sh % n_words]);
        ir_dr_buf[sh % 24] = pins;
        bit_crc = ((bit_crc * 13) ^ (int64_t)(pins & 0xffffU)) & 0x0fffffffffffLL;
        if ((pins & 0x03U) == 0x03U) {
            return bit_crc + (int64_t)(sh * 1024);
        }
        if ((pins & 0x1cU) == 0x14U) {
            return 0x10000000LL + (int64_t)(ir_dr_buf[0] & 0xffffffU) + (int64_t)sh;
        }
        sh++;
    } while (sh < max_shifts);

    int64_t rst_rc = sub_0010a6f0(tap_port, ir_dr_buf[23], bit_crc);
    return -10000000LL - (rst_rc & 0xffffLL);
}
""",
        split="eval",
        extra_deps="""
extern uint32_t sub_0010a6e0(int tap_port, uint32_t *dr_buf, int n_dr, uint32_t cfg_word);
extern int64_t sub_0010a6f0(int tap_port, uint32_t last_pins, int64_t bit_crc);
""",
        mock_impl_c="""
uint32_t sub_0010a6e0(int tap_port, uint32_t *dr_buf, int n_dr, uint32_t cfg_word) {
    uint32_t t = ((uint32_t)tap_port * 0x85ebca77U) ^ (cfg_word * 0xc2b2ae3dU);
    if (dr_buf && n_dr > 0) {
        t ^= dr_buf[0];
        dr_buf[n_dr - 1] = t;
    }
    uint32_t pins = (t >> 5) & 0xffffU;
    __rosetta_trace_record(0x306e0001U, (uint64_t)(uint32_t)tap_port, (uint64_t)cfg_word, (uint64_t)pins);
    return pins;
}
int64_t sub_0010a6f0(int tap_port, uint32_t last_pins, int64_t bit_crc) {
    int64_t rc = (int64_t)((((uint64_t)(uint32_t)tap_port << 12) ^ (uint64_t)last_pins ^ (uint64_t)bit_crc) & 0xffffULL);
    __rosetta_trace_record(0xDEAD0026U, (uint64_t)(uint32_t)tap_port, (uint64_t)last_pins, (uint64_t)rc);
    return rc;
}
""",
        callee_role_hints={
            "sub_0010a6e0": "jtag_shift_dr_sample_done_pin",
            "sub_0010a6f0": "fpga_pulse_progb_tristate_tck",
        },
    ))

    return items

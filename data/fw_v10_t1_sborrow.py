"""v10 Firmware/Systems C Corpus — Target 1: `v10_sborrow_signed_cmp`
(14 train + 4 dev + 6 eval = 24 standalone C99 firmware functions).

Targets `aarch64-linux-gnu-gcc -O1/-O2` -> Ghidra `SBORROW4`, `SBORROW8`,
`SCARRY4`, `SCARRY8`, `CARRY4`, `CARRY8`, and `SUB41` predicates:
- Exact `cangen.c:FUN_001026c0` signed comparison of runtime expressions/products
  (`n > out_cap * 2`, `n >= cap * 2`, `n <= lim`, `n < lim`) that emit `subs`/`cmp`
  + `b.gt`/`b.le`/`b.ge`/`b.lt` and Ghidra `SBORROW4`.
- Signed 64-bit `int64_t` window/delta checks and overflow checks (`SBORROW8`, `SCARRY8`).
- Unsigned 32-bit/64-bit carry addition (`uint32_t s = a + b; if (s < a)` -> `CARRY4`/`CARRY8`).
- Signed 32-bit overflow checks (`__builtin_add_overflow`/`__builtin_sub_overflow` -> `SCARRY4`/`SBORROW4`).
- Narrowing 32-bit values into `uint8_t` slots/arguments (`SUB41`).

All `sub_0010XXXX` helper addresses reside exclusively in `0x0010a010`–`0x0010a3ff`
with zero collisions. Half of each split uses `stack_protector=True`, half `False`.
Strictly zero leakage between train, dev, and eval splits.
"""

from __future__ import annotations

from typing import Any

FAMILY = "v10_sborrow_signed_cmp"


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
    tags: list[str],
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
        "tags": list(tags),
    }


# =============================================================================
# TRAIN (14 items): mock addresses 0x0010a010 - 0x0010a1ff
# =============================================================================


def get_train() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # TR01: CAN-FD ASCII hex nibble packer (cangen.c exact n > out_cap * 2 + SUB41)
    items.append(_make_item(
        "v10_sb_tr01_can_hex_cap",
        "pack_can_hex_payload",
        """
int pack_can_hex_payload(const uint8_t *src, int n, uint8_t *dst, int out_cap, int mode) {
    if (!src || !dst) return -1;
    if (out_cap <= 0 || out_cap > 0x3fffffff) return -2;
    if (n < 0) return -3;

    int double_cap = out_cap * 2;
    if (n > double_cap) {
        int excess = 0;
        int ov = __builtin_sub_overflow(n, double_cap, &excess);
        uint32_t rej = sub_0010a010((uint8_t)(mode & 0xff), (uint8_t)(ov ? 0xffU : (uint32_t)(excess & 0xff)));
        return -(int)((rej & 0x3fffU) + 10U);
    }

    int exact_hit = (n >= double_cap) ? 1 : 0;
    int low_guard = (mode & 3) * 2;
    int written = 0;
    uint32_t acc = (uint32_t)(exact_hit ? 0x1357U : 0x2468U);

    for (int i = 0; i + 1 < n; i += 2) {
        uint32_t packed = sub_0010a010(src[i], src[i + 1]);
        uint8_t octet = (uint8_t)(packed & 0xffU);
        dst[written++] = octet;
        acc = ((acc << 5) ^ (acc >> 3)) + (uint32_t)octet;
    }

    if ((n & 1) != 0 && written < out_cap) {
        uint32_t tail = sub_0010a010(src[n - 1], (uint8_t)(mode & 0x0f));
        dst[written++] = (uint8_t)(tail & 0xffU);
        acc ^= tail;
    }

    if (n <= low_guard) {
        acc += 0x9e37U;
    } else if (n < double_cap) {
        acc ^= (uint32_t)(double_cap - n);
    } else {
        acc += (uint32_t)(written * 19 + 7);
    }

    return (int)((acc ^ (uint32_t)(written << 8)) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010a010(uint8_t hi_ch, uint8_t lo_ch);",
        mock_impl_c="""
uint32_t sub_0010a010(uint8_t hi_ch, uint8_t lo_ch) {
    uint32_t hi = (uint32_t)(hi_ch & 0x0fU);
    uint32_t lo = (uint32_t)(lo_ch & 0x0fU);
    uint32_t val = ((hi << 4) | lo) ^ ((uint32_t)(hi_ch ^ lo_ch) << 8);
    __rosetta_trace_record(0xa010U, (uint64_t)hi_ch, (uint64_t)lo_ch, (uint64_t)val);
    return val;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a010": "Pack two CAN ASCII hex nibbles into an encoded byte and status word",
        },
        tags=[FAMILY, "sborrow4", "sub41", "can", "train"],
    ))

    # TR02: UART fractional baud rate skew & signed overflow guard (SBORROW4 + SCARRY4 + SUB41)
    items.append(_make_item(
        "v10_sb_tr02_uart_baud_delta",
        "tune_uart_baud_divisor",
        """
int tune_uart_baud_divisor(int target_hz, int actual_hz, int tol_step, uint8_t *cfg_out, int cfg_len) {
    if (!cfg_out || cfg_len < 4) return -1;
    uint8_t frame[16];
    memset(frame, 0, sizeof(frame));

    int err_diff = 0;
    int sub_ov = __builtin_sub_overflow(target_hz, actual_hz, &err_diff);
    if (sub_ov) {
        uint32_t code = sub_0010a020(frame, 16, -99);
        cfg_out[0] = (uint8_t)(code & 0xffU);
        return -500 - (int)(code & 0xffU);
    }

    int span_lim = (tol_step < 0 || tol_step > 0x3fffffff) ? 64 : (tol_step * 2);
    int trim = 0;
    int add_ov = __builtin_add_overflow(err_diff, tol_step, &trim);

    int status = 0;
    if (err_diff > span_lim) {
        status = 3;
    } else if (err_diff >= tol_step) {
        status = 2;
    } else if (err_diff < -span_lim) {
        status = -3;
    } else if (err_diff <= -tol_step) {
        status = -2;
    } else {
        status = 1;
    }

    uint32_t word = sub_0010a030(status, add_ov ? 0 : trim, span_lim);
    frame[0] = (uint8_t)(word & 0xffU);
    frame[1] = (uint8_t)((word >> 8) & 0xffU);
    frame[2] = (uint8_t)((word >> 16) & 0xffU);
    frame[3] = (uint8_t)((status + 16) & 0xff);

    uint32_t digest = sub_0010a020(frame, 8, status);
    int copy_n = cfg_len < 8 ? cfg_len : 8;
    for (int i = 0; i < copy_n; i++) {
        cfg_out[i] = frame[i];
    }

    if (status < 0) {
        return -(int)(((digest ^ (uint32_t)(-status * 31)) & 0x7fffU) + 1U);
    }
    return (int)(((digest + (uint32_t)(status * 17)) & 0x7fffffffU));
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a020(uint8_t *scratch, int n, int tag);
extern uint32_t sub_0010a030(int status, int trim, int span_lim);
""",
        mock_impl_c="""
uint32_t sub_0010a020(uint8_t *scratch, int n, int tag) {
    uint32_t h = 0x51a7U ^ (uint32_t)(tag * 29);
    if (scratch && n > 0) {
        for (int i = 0; i < n; i++) {
            scratch[i] ^= (uint8_t)((h + (uint32_t)i * 7U) & 0xffU);
            h = (h * 33U) ^ scratch[i];
        }
    }
    __rosetta_trace_record(0xa020U, (uint64_t)(uint32_t)n, (uint64_t)(uint32_t)tag, (uint64_t)h);
    return h;
}
uint32_t sub_0010a030(int status, int trim, int span_lim) {
    uint32_t w = ((uint32_t)(status + 8) << 20) ^ ((uint32_t)trim * 13U) ^ (uint32_t)span_lim;
    __rosetta_trace_record(0xa030U, (uint64_t)(uint32_t)status, (uint64_t)(uint32_t)trim, (uint64_t)w);
    return w;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a020": "Scramble and hash UART baud calibration staging frame",
            "sub_0010a030": "Encode fractional baud register word from status and trim",
        },
        tags=[FAMILY, "sborrow4", "scarry4", "sub41", "uart", "train"],
    ))

    # TR03: RTC 64-bit monotonic epoch drift window (SBORROW8 + SCARRY8)
    items.append(_make_item(
        "v10_sb_tr03_rtc_epoch_window",
        "validate_rtc_drift_window",
        """
int64_t validate_rtc_drift_window(int64_t base_us, int64_t sample_us, int64_t half_span, int flags) {
    int64_t delta = 0;
    int sub_ov = __builtin_sub_overflow(sample_us, base_us, &delta);
    if (sub_ov) {
        return sub_0010a040(-7, base_us ^ sample_us, (uint32_t)flags);
    }

    int64_t span_cap = (half_span <= 0 || half_span > 0x3fffffffffffffffLL) ? 1000LL : (half_span * 2LL);
    int64_t upper_bound = 0;
    int add_ov = __builtin_add_overflow(base_us, span_cap, &upper_bound);

    int zone = 0;
    if (delta > span_cap) {
        zone = 4;
    } else if (delta >= half_span) {
        zone = 3;
    } else if (delta < -span_cap) {
        zone = -4;
    } else if (delta <= -half_span) {
        zone = -3;
    } else if (delta == 0) {
        zone = 0;
    } else if (delta > 0) {
        zone = 1;
    } else {
        zone = -1;
    }

    int64_t witness = add_ov ? (delta ^ span_cap) : (upper_bound - sample_us);
    int64_t res = sub_0010a040(zone, witness, (uint32_t)flags);
    if (zone < 0) {
        return -(res & 0x00ffffffLL) - (int64_t)(-zone) * 1000LL;
    }
    return (res & 0x00ffffffLL) + (int64_t)(zone * 500 + (flags & 15));
}
""",
        split="train",
        extra_deps="extern int64_t sub_0010a040(int zone, int64_t witness, uint32_t flags);",
        mock_impl_c="""
int64_t sub_0010a040(int zone, int64_t witness, uint32_t flags) {
    uint64_t u = ((uint64_t)witness ^ ((uint64_t)(uint32_t)(zone + 16) << 24)) * 11400714819323198485ULL;
    u ^= (uint64_t)flags * 2654435761ULL;
    int64_t out = (int64_t)(u & 0x000fffffffffffffULL);
    __rosetta_trace_record(0xa040U, (uint64_t)(uint32_t)zone, (uint64_t)witness, (uint64_t)out);
    return out;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a040": "Compute signed 64-bit RTC drift correction token for window zone",
        },
        tags=[FAMILY, "sborrow8", "scarry8", "rtc", "train"],
    ))

    # TR04: Ones-complement 32-bit carry fold checksum (CARRY4 + SBORROW4 + SUB41)
    items.append(_make_item(
        "v10_sb_tr04_crc_carry_fold",
        "fold_ip_carry_checksum",
        """
uint32_t fold_ip_carry_checksum(const uint32_t *words, int n_words, uint32_t seed, uint8_t *tail, int tail_len) {
    if (!words || n_words <= 0 || !tail || tail_len < 4) return 0xffffffffU;
    uint8_t lane[16];
    memset(lane, 0, sizeof(lane));

    int cap_lim = tail_len > 0x3fffffff ? 0x3fffffff : (tail_len * 2);
    int over_cap = (n_words > cap_lim) ? 1 : 0;
    int exact_cap = (n_words >= cap_lim && !over_cap) ? 1 : 0;

    uint32_t acc = seed;
    uint32_t carries = 0;
    int scan_n = over_cap ? cap_lim : n_words;
    if (scan_n > 64) scan_n = 64;

    for (int i = 0; i < scan_n; i++) {
        uint32_t w = words[i] ^ (uint32_t)(i * 0x101U);
        uint32_t next = acc + w;
        if (next < acc) {
            carries++;
            next += 1U;
        }
        acc = next;
    }

    uint32_t folded = acc + carries;
    if (folded < acc) {
        folded += 1U;
        carries += 2U;
    }

    uint32_t mix = sub_0010a050(folded, carries, over_cap ? -1 : exact_cap);
    lane[0] = (uint8_t)(mix & 0xffU);
    lane[1] = (uint8_t)((mix >> 8) & 0xffU);
    lane[2] = (uint8_t)((mix >> 16) & 0xffU);
    lane[3] = (uint8_t)((mix >> 24) & 0xffU);
    uint32_t sig = sub_0010a060(lane, 4, (uint8_t)(carries & 0xffU));

    for (int j = 0; j < 4; j++) {
        tail[j] = lane[j];
    }
    return over_cap ? (sig ^ 0xa5a50000U) : (exact_cap ? (sig ^ 0x5a5a0000U) : sig);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a050(uint32_t folded, uint32_t carries, int mode_flag);
extern uint32_t sub_0010a060(uint8_t *lane, int n, uint8_t carry_lo);
""",
        mock_impl_c="""
uint32_t sub_0010a050(uint32_t folded, uint32_t carries, int mode_flag) {
    uint32_t r = (folded * 2654435761U) ^ (carries << 9) ^ (uint32_t)(mode_flag * 131);
    __rosetta_trace_record(0xa050U, (uint64_t)folded, (uint64_t)carries, (uint64_t)r);
    return r;
}
uint32_t sub_0010a060(uint8_t *lane, int n, uint8_t carry_lo) {
    uint32_t h = 0x811c9dc5U ^ carry_lo;
    if (lane && n > 0) {
        for (int i = 0; i < n; i++) {
            lane[i] = (uint8_t)(lane[i] ^ (uint8_t)(carry_lo + (uint8_t)(i * 19U)));
            h = (h ^ lane[i]) * 16777619U;
        }
    }
    __rosetta_trace_record(0xa060U, (uint64_t)(uint32_t)n, (uint64_t)carry_lo, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a050": "Mix carry-folded checksum word with carry count and boundary flag",
            "sub_0010a060": "Finalize 4-byte checksum trailer with carry byte",
        },
        tags=[FAMILY, "carry4", "sborrow4", "sub41", "checksum", "train"],
    ))

    # TR05: Motor inverter PWM deadtime vs 2x period bound (SBORROW4 + SCARRY4)
    items.append(_make_item(
        "v10_sb_tr05_pwm_duty_clamp",
        "compute_pwm_deadtime_ticks",
        """
int compute_pwm_deadtime_ticks(int req_ticks, int half_period, int deadband, int phase_id) {
    if (half_period <= 0 || half_period > 0x3fffffff) return -1;
    int full_period = half_period * 2;
    int band = (deadband < 0) ? 0 : (deadband > half_period ? half_period : deadband);

    int eff_ticks = 0;
    int add_ov = __builtin_add_overflow(req_ticks, band, &eff_ticks);
    if (add_ov) {
        uint32_t f = sub_0010a070(phase_id, -1, full_period);
        return -(int)((f & 0x1fffU) + 200U);
    }

    int reg_val = 0;
    if (req_ticks > full_period) {
        reg_val = -20 - (int)(sub_0010a070(phase_id, 4, req_ticks - full_period) & 0x3ffU);
        return reg_val;
    }
    if (req_ticks >= full_period) {
        uint32_t rail = sub_0010a070(phase_id, 3, full_period);
        return (int)((rail & 0x0fffU) + 0x4000U);
    }
    if (req_ticks <= band) {
        uint32_t floor_v = sub_0010a070(phase_id, 1, band);
        return (int)(floor_v & 0x03ffU);
    }

    int margin = 0;
    int sub_ov = __builtin_sub_overflow(full_period, eff_ticks, &margin);
    if (sub_ov || margin < band) {
        uint32_t clamp_v = sub_0010a070(phase_id, 2, half_period);
        return (int)((clamp_v & 0x0fffU) + 0x2000U);
    }

    uint32_t normal_v = sub_0010a070(phase_id, 0, margin ^ eff_ticks);
    return (int)(((normal_v & 0x1fffU) + (uint32_t)(eff_ticks & 0x0fff)) + 0x1000U);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010a070(int phase_id, int mode, int ticks);",
        mock_impl_c="""
uint32_t sub_0010a070(int phase_id, int mode, int ticks) {
    uint32_t r = ((uint32_t)(phase_id & 0xff) << 12) ^ ((uint32_t)(mode + 5) * 97U) ^ (uint32_t)ticks;
    r = (r ^ (r >> 11)) * 0x45d9f3bU;
    __rosetta_trace_record(0xa070U, (uint64_t)(uint32_t)phase_id, (uint64_t)(uint32_t)mode, (uint64_t)r);
    return r;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a070": "Program PWM inverter phase deadtime register and return status word",
        },
        tags=[FAMILY, "sborrow4", "scarry4", "pwm", "train"],
    ))

    # TR06: SPI NOR flash 64-bit erase range carry & signed quota check (CARRY8 + SBORROW8 + SUB41)
    items.append(_make_item(
        "v10_sb_tr06_flash_page_span",
        "plan_nor_sector_erase",
        """
uint64_t plan_nor_sector_erase(uint64_t start_addr, uint64_t byte_span, int64_t max_quota, int sector_kb) {
    uint8_t cmd_buf[16];
    memset(cmd_buf, 0, sizeof(cmd_buf));

    int64_t s_kb = (sector_kb <= 0) ? 4LL : (int64_t)(sector_kb & 0x3ff);
    uint64_t end_addr = start_addr + byte_span;
    int wrapped = (end_addr < start_addr) ? 1 : 0;

    int64_t signed_span = (byte_span > 0x3fffffffffffffffULL) ? 0x3fffffffffffffffLL : (int64_t)byte_span;
    int64_t double_quota = (max_quota <= 0 || max_quota > 0x1fffffffffffffffLL) ? (s_kb * 2048LL) : (max_quota * 2LL);

    int64_t rem_quota = 0;
    int sub_ov = __builtin_sub_overflow(double_quota, signed_span, &rem_quota);

    int verdict = 0;
    if (wrapped) {
        verdict = -3;
    } else if (signed_span > double_quota) {
        verdict = -2;
    } else if (signed_span >= double_quota) {
        verdict = 2;
    } else if (sub_ov || rem_quota < s_kb * 1024LL) {
        verdict = 1;
    } else {
        verdict = 0;
    }

    uint32_t hdr = sub_0010a080(verdict, (uint32_t)(end_addr & 0xffffffffULL), (uint32_t)(byte_span >> 12));
    cmd_buf[0] = (uint8_t)(hdr & 0xffU);
    cmd_buf[1] = (uint8_t)((hdr >> 8) & 0xffU);
    cmd_buf[2] = (uint8_t)((hdr >> 16) & 0xffU);
    cmd_buf[3] = (uint8_t)((verdict + 8) & 0xff);
    uint64_t token = sub_0010a090(cmd_buf, 8, end_addr ^ (uint64_t)rem_quota);

    return wrapped ? (token | 0x8000000000000000ULL) : (token & 0x7fffffffffffffffULL);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a080(int verdict, uint32_t end_lo, uint32_t pages);
extern uint64_t sub_0010a090(uint8_t *cmd_buf, int n, uint64_t mix_in);
""",
        mock_impl_c="""
uint32_t sub_0010a080(int verdict, uint32_t end_lo, uint32_t pages) {
    uint32_t v = ((uint32_t)(verdict + 16) << 24) ^ (end_lo * 17U) ^ (pages * 131U);
    __rosetta_trace_record(0xa080U, (uint64_t)(uint32_t)verdict, (uint64_t)end_lo, (uint64_t)v);
    return v;
}
uint64_t sub_0010a090(uint8_t *cmd_buf, int n, uint64_t mix_in) {
    uint64_t h = mix_in ^ 0x9e3779b97f4a7c15ULL;
    if (cmd_buf && n > 0) {
        for (int i = 0; i < n; i++) {
            cmd_buf[i] ^= (uint8_t)((h >> ((i & 7) * 8)) & 0xffU);
            h = (h * 6364136223846793005ULL) ^ (uint64_t)cmd_buf[i];
        }
    }
    __rosetta_trace_record(0xa090U, (uint64_t)(uint32_t)n, mix_in, h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a080": "Build NOR flash erase command header word from verdict and page range",
            "sub_0010a090": "Commit 8-byte SPI NOR erase descriptor and return plan token",
        },
        tags=[FAMILY, "carry8", "sborrow8", "sub41", "nor_flash", "train"],
    ))

    # TR07: 12-bit SAR ADC signed array calibration with overflow saturation (SBORROW4 + SCARRY4)
    items.append(_make_item(
        "v10_sb_tr07_adc_cal_bias",
        "apply_adc_slope_offsets",
        """
int apply_adc_slope_offsets(const int *samples, int count, int bias, int gain_cap) {
    if (!samples || count <= 0) return -1;
    if (gain_cap <= 0 || gain_cap > 0x3fffffff) return -2;

    int cap2 = gain_cap * 2;
    if (count > cap2) {
        uint32_t r = sub_0010a0a0(-1, count - cap2, gain_cap);
        return -(int)((r & 0x3fffU) + 50U);
    }

    int clipped_hi = 0;
    int clipped_lo = 0;
    int total = 0;
    int lim = count > 48 ? 48 : count;

    for (int i = 0; i < lim; i++) {
        int shifted = 0;
        int add_ov = __builtin_add_overflow(samples[i], bias, &shifted);
        if (add_ov) {
            if (samples[i] >= 0) {
                shifted = 4095;
                clipped_hi++;
            } else {
                shifted = -4096;
                clipped_lo++;
            }
        }
        int diff = 0;
        int sub_ov = __builtin_sub_overflow(shifted, gain_cap, &diff);
        if (!sub_ov && diff >= 0) {
            clipped_hi++;
            shifted = gain_cap;
        } else if (shifted < -gain_cap) {
            clipped_lo++;
            shifted = -gain_cap;
        }
        int next_tot = 0;
        if (__builtin_add_overflow(total, shifted, &next_tot)) {
            total = (shifted >= 0) ? 0x3fffffff : -0x3fffffff;
        } else {
            total = next_tot;
        }
    }

    int boundary_tag = (count >= cap2) ? 2 : ((count <= gain_cap) ? 0 : 1);
    uint32_t out = sub_0010a0a0(boundary_tag, total, (clipped_hi << 8) | (clipped_lo & 0xff));
    return (int)((out ^ (uint32_t)(clipped_hi * 23 - clipped_lo * 11)) & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010a0a0(int tag, int total, int clip_stats);",
        mock_impl_c="""
uint32_t sub_0010a0a0(int tag, int total, int clip_stats) {
    uint32_t v = ((uint32_t)(tag + 9) << 18) ^ (uint32_t)total ^ ((uint32_t)clip_stats * 41U);
    v = (v * 2654435761U) ^ (v >> 13);
    __rosetta_trace_record(0xa0a0U, (uint64_t)(uint32_t)tag, (uint64_t)(uint32_t)total, (uint64_t)v);
    return v;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a0a0": "Report SAR ADC calibrated accumulator and clipping counters",
        },
        tags=[FAMILY, "sborrow4", "scarry4", "adc", "train"],
    ))

    # TR08: Scatter-gather DMA descriptor ring burst sizing (CARRY4 + SBORROW4 + SUB41)
    items.append(_make_item(
        "v10_sb_tr08_dma_ring_avail",
        "schedule_dma_ring_burst",
        """
unsigned int schedule_dma_ring_burst(uint32_t bus_base, uint32_t xfer_bytes, int burst_n, int slots, uint8_t *desc, int desc_len) {
    if (!desc || desc_len < 6) return 0U;
    if (slots <= 0 || slots > 0x3fffffff) return 1U;
    uint8_t staging[20];
    memset(staging, 0, sizeof(staging));

    uint32_t end_bus = bus_base + xfer_bytes;
    int addr_carry = (end_bus < bus_base) ? 1 : 0;

    int max_burst = slots * 2;
    int state = 0;
    if (addr_carry) {
        state = -3;
    } else if (burst_n > max_burst) {
        state = -2;
    } else if (burst_n <= 0) {
        state = -1;
    } else if (burst_n >= max_burst) {
        state = 2;
    } else if (burst_n < slots) {
        state = 1;
    } else {
        state = 3;
    }

    uint32_t ctrl = sub_0010a0b0(end_bus, (uint32_t)addr_carry, state);
    staging[0] = (uint8_t)(ctrl & 0xffU);
    staging[1] = (uint8_t)((ctrl >> 8) & 0xffU);
    staging[2] = (uint8_t)((ctrl >> 16) & 0xffU);
    staging[3] = (uint8_t)((ctrl >> 24) & 0xffU);
    staging[4] = (uint8_t)((state + 16) & 0xff);
    staging[5] = (uint8_t)(burst_n & 0xff);

    uint32_t fin = sub_0010a0c0(staging, 6, (uint8_t)(slots & 0xff));
    for (int i = 0; i < 6; i++) {
        desc[i] = staging[i];
    }
    return (unsigned int)(state < 0 ? (fin | 0x80000000U) : (fin & 0x7fffffffU));
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a0b0(uint32_t end_bus, uint32_t carry_bit, int state);
extern uint32_t sub_0010a0c0(uint8_t *staging, int n, uint8_t slots_lo);
""",
        mock_impl_c="""
uint32_t sub_0010a0b0(uint32_t end_bus, uint32_t carry_bit, int state) {
    uint32_t c = end_bus ^ (carry_bit << 31) ^ ((uint32_t)(state + 12) * 0x1003U);
    __rosetta_trace_record(0xa0b0U, (uint64_t)end_bus, (uint64_t)carry_bit, (uint64_t)c);
    return c;
}
uint32_t sub_0010a0c0(uint8_t *staging, int n, uint8_t slots_lo) {
    uint32_t h = 0x3c6ef372U ^ ((uint32_t)slots_lo << 16);
    if (staging && n > 0) {
        for (int i = 0; i < n; i++) {
            staging[i] = (uint8_t)(staging[i] + (uint8_t)(i * 11U + slots_lo));
            h = ((h << 7) | (h >> 25)) ^ staging[i];
        }
    }
    __rosetta_trace_record(0xa0c0U, (uint64_t)(uint32_t)n, (uint64_t)slots_lo, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a0b0": "Compute DMA control word from end bus address, carry flag, and burst state",
            "sub_0010a0c0": "Seal 6-byte scatter-gather DMA descriptor",
        },
        tags=[FAMILY, "carry4", "sborrow4", "sub41", "dma", "train"],
    ))

    # TR09: Closed-loop servo PID 64-bit integrator anti-windup (SBORROW8 + SCARRY8)
    items.append(_make_item(
        "v10_sb_tr09_pid_integrator",
        "step_servo_pid_accum",
        """
int64_t step_servo_pid_accum(int64_t setpoint, int64_t measured, int64_t accum_in, int64_t clamp_lim) {
    int64_t lim = (clamp_lim <= 0 || clamp_lim > 0x3fffffffffffffffLL) ? 10000LL : clamp_lim;
    int64_t double_lim = lim * 2LL;

    int64_t err = 0;
    int err_ov = __builtin_sub_overflow(setpoint, measured, &err);
    if (err_ov) {
        int64_t fb = sub_0010a0d0(-9, accum_in, lim);
        return -(fb & 0x0fffffffLL) - 1000LL;
    }

    int64_t next_acc = 0;
    int acc_ov = __builtin_add_overflow(accum_in, err, &next_acc);
    int mode = 0;
    if (acc_ov) {
        next_acc = (err >= 0) ? double_lim : -double_lim;
        mode = 5;
    } else if (next_acc > double_lim) {
        next_acc = double_lim;
        mode = 4;
    } else if (next_acc >= lim) {
        mode = 3;
    } else if (next_acc < -double_lim) {
        next_acc = -double_lim;
        mode = -4;
    } else if (next_acc <= -lim) {
        mode = -3;
    } else {
        mode = (err >= 0) ? 1 : -1;
    }

    int64_t drive = sub_0010a0d0(mode, next_acc, err);
    if (mode < 0) {
        return -(drive & 0x00ffffffLL) - (int64_t)(-mode * 64);
    }
    return (drive & 0x00ffffffLL) + (int64_t)(mode * 64);
}
""",
        split="train",
        extra_deps="extern int64_t sub_0010a0d0(int mode, int64_t next_acc, int64_t err);",
        mock_impl_c="""
int64_t sub_0010a0d0(int mode, int64_t next_acc, int64_t err) {
    uint64_t x = ((uint64_t)next_acc ^ ((uint64_t)err << 3)) + ((uint64_t)(uint32_t)(mode + 16) * 0x9e3779b97f4a7c15ULL);
    x ^= (x >> 29);
    int64_t out = (int64_t)(x & 0x00ffffffffffffffULL);
    __rosetta_trace_record(0xa0d0U, (uint64_t)(uint32_t)mode, (uint64_t)next_acc, (uint64_t)out);
    return out;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a0d0": "Convert saturated 64-bit PID integrator state into servo drive command",
        },
        tags=[FAMILY, "sborrow8", "scarry8", "pid", "train"],
    ))

    # TR10: Audio I2S FIFO high/low watermark verification (SBORROW4 + SUB41)
    items.append(_make_item(
        "v10_sb_tr10_i2s_fifo_thresh",
        "arm_i2s_fifo_watermarks",
        """
int arm_i2s_fifo_watermarks(int frames, int fifo_half, int low_wm, int high_wm, uint8_t *out, int out_len) {
    if (!out || out_len < 4) return -1;
    if (fifo_half <= 0 || fifo_half > 0x3fffffff) return -2;
    uint8_t regs[12];
    memset(regs, 0, sizeof(regs));

    int full_depth = fifo_half * 2;
    if (low_wm >= high_wm) {
        uint32_t bad = sub_0010a0e0(low_wm, high_wm, -1);
        out[0] = (uint8_t)(bad & 0xffU);
        return -(int)((bad & 0x1fffU) + 10U);
    }

    int band = 0;
    if (frames > full_depth) {
        band = -4;
    } else if (frames >= high_wm) {
        band = 3;
    } else if (frames <= low_wm) {
        band = 1;
    } else if (frames < fifo_half) {
        band = 2;
    } else {
        band = 4;
    }

    int gap = 0;
    int ov = __builtin_sub_overflow(high_wm, low_wm, &gap);
    uint32_t cfg = sub_0010a0e0(frames, ov ? 0 : gap, band);
    regs[0] = (uint8_t)(cfg & 0xffU);
    regs[1] = (uint8_t)((cfg >> 8) & 0xffU);
    regs[2] = (uint8_t)((cfg >> 16) & 0xffU);
    regs[3] = (uint8_t)((band + 8) & 0xff);

    uint32_t crc = sub_0010a0f0(regs, 4, (uint8_t)(full_depth & 0xff));
    for (int i = 0; i < 4; i++) {
        out[i] = regs[i];
    }
    return band < 0 ? -(int)((crc & 0x3fffU) + 100U) : (int)(crc & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a0e0(int a, int b, int band);
extern uint32_t sub_0010a0f0(uint8_t *regs, int n, uint8_t depth_lo);
""",
        mock_impl_c="""
uint32_t sub_0010a0e0(int a, int b, int band) {
    uint32_t w = ((uint32_t)a * 19U) ^ ((uint32_t)b * 37U) ^ ((uint32_t)(band + 16) << 20);
    __rosetta_trace_record(0xa0e0U, (uint64_t)(uint32_t)a, (uint64_t)(uint32_t)b, (uint64_t)w);
    return w;
}
uint32_t sub_0010a0f0(uint8_t *regs, int n, uint8_t depth_lo) {
    uint32_t s = 0x1021U ^ depth_lo;
    if (regs && n > 0) {
        for (int i = 0; i < n; i++) {
            regs[i] ^= (uint8_t)(depth_lo + (uint8_t)(i * 13U));
            s = (s * 31U) + regs[i];
        }
    }
    __rosetta_trace_record(0xa0f0U, (uint64_t)(uint32_t)n, (uint64_t)depth_lo, (uint64_t)s);
    return s;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a0e0": "Compute I2S FIFO threshold register word from frame level and watermark gap",
            "sub_0010a0f0": "Commit 4-byte I2S register block and return checksum",
        },
        tags=[FAMILY, "sborrow4", "sub41", "i2s", "train"],
    ))

    # TR11: EV battery pack cell millivolt imbalance detector (SBORROW4 + SCARRY4)
    items.append(_make_item(
        "v10_sb_tr11_bms_cell_delta",
        "score_battery_cell_skew",
        """
int score_battery_cell_skew(const int *mv_arr, int n, int bank_lim, int trip_mv) {
    if (!mv_arr || n <= 0) return -1;
    if (bank_lim <= 0 || bank_lim > 0x3fffffff) return -2;

    int max_cells = bank_lim * 2;
    if (n > max_cells) {
        uint32_t ov_code = sub_0010a100(-2, n - max_cells, trip_mv);
        return -(int)((ov_code & 0x1fffU) + 300U);
    }

    int lo = mv_arr[0];
    int hi = mv_arr[0];
    int count = n > 64 ? 64 : n;
    for (int i = 1; i < count; i++) {
        if (mv_arr[i] < lo) lo = mv_arr[i];
        if (mv_arr[i] > hi) hi = mv_arr[i];
    }

    int spread = 0;
    int sub_ov = __builtin_sub_overflow(hi, lo, &spread);
    int trip = (trip_mv <= 0 || trip_mv > 0x3fffffff) ? 120 : trip_mv;
    int crit_trip = trip * 2;

    int severity = 0;
    if (sub_ov || spread > crit_trip) {
        severity = 3;
    } else if (spread >= trip) {
        severity = 2;
    } else if (n >= max_cells) {
        severity = 1;
    } else {
        severity = 0;
    }

    int sum_ends = 0;
    int add_ov = __builtin_add_overflow(hi, lo, &sum_ends);
    uint32_t rep = sub_0010a100(severity, sub_ov ? -1 : spread, add_ov ? 0 : sum_ends);
    if (severity >= 2) {
        return -(int)((rep & 0x7fffU) + (uint32_t)(severity * 100));
    }
    return (int)(rep & 0x7fffffffU);
}
""",
        split="train",
        extra_deps="extern uint32_t sub_0010a100(int severity, int spread, int aux);",
        mock_impl_c="""
uint32_t sub_0010a100(int severity, int spread, int aux) {
    uint32_t h = ((uint32_t)(severity + 5) << 16) ^ ((uint32_t)spread * 53U) ^ (uint32_t)aux;
    h = (h ^ (h >> 15)) * 0x85ebca6bU;
    __rosetta_trace_record(0xa100U, (uint64_t)(uint32_t)severity, (uint64_t)(uint32_t)spread, (uint64_t)h);
    return h;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a100": "Classify EV BMS cell voltage skew and compute fault telemetry word",
        },
        tags=[FAMILY, "sborrow4", "scarry4", "bms", "train"],
    ))

    # TR12: BLE advertising PDU payload encoder with carry-chained checksum (SBORROW4 + CARRY4 + SUB41)
    items.append(_make_item(
        "v10_sb_tr12_ble_adv_pack",
        "encode_ble_beacon_slice",
        """
uint32_t encode_ble_beacon_slice(const uint8_t *raw, int n, uint8_t *pdu, int pdu_cap, uint32_t salt) {
    if (!raw || !pdu || pdu_cap <= 0 || pdu_cap > 0x3fffffff) return 0U;
    if (n < 0) return 1U;
    uint8_t work[24];
    memset(work, 0, sizeof(work));

    int pair_limit = pdu_cap * 2;
    if (n > pair_limit) {
        uint32_t rej = sub_0010a110(salt, (uint32_t)(n - pair_limit), (uint8_t)(pdu_cap & 0xff));
        return rej | 0x80000000U;
    }

    int emit = 0;
    uint32_t sum = salt;
    uint32_t carry_cnt = 0;
    for (int i = 0; i + 1 < n && emit < pdu_cap; i += 2) {
        uint32_t term = ((uint32_t)raw[i] << 8) | (uint32_t)raw[i + 1];
        uint32_t next = sum + (term * 0x10001U);
        if (next < sum) {
            carry_cnt++;
            next += 3U;
        }
        sum = next;
        uint32_t enc = sub_0010a110(sum, carry_cnt, raw[i]);
        uint8_t b = (uint8_t)(enc & 0xffU);
        pdu[emit] = b;
        if (emit < 24) work[emit] = b;
        emit++;
    }

    if ((n & 1) != 0 && emit < pdu_cap) {
        uint32_t enc_last = sub_0010a110(sum ^ 0x55U, carry_cnt, raw[n - 1]);
        uint8_t lb = (uint8_t)(enc_last & 0xffU);
        pdu[emit] = lb;
        if (emit < 24) work[emit] = lb;
        emit++;
    }

    int exact_fill = (n >= pair_limit) ? 1 : 0;
    uint32_t tag = sub_0010a120(work, emit < 24 ? emit : 24, exact_fill ? 2 : (n <= pdu_cap ? 0 : 1));
    return (tag ^ sum ^ (carry_cnt << 4)) & 0x7fffffffU;
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a110(uint32_t sum, uint32_t carry_cnt, uint8_t sample);
extern uint32_t sub_0010a120(uint8_t *work, int len, int fill_kind);
""",
        mock_impl_c="""
uint32_t sub_0010a110(uint32_t sum, uint32_t carry_cnt, uint8_t sample) {
    uint32_t v = (sum ^ ((uint32_t)sample << 11) ^ (carry_cnt * 257U)) * 0x27d4eb2dU;
    __rosetta_trace_record(0xa110U, (uint64_t)sum, (uint64_t)carry_cnt, (uint64_t)v);
    return v;
}
uint32_t sub_0010a120(uint8_t *work, int len, int fill_kind) {
    uint32_t h = 0x12345678U ^ ((uint32_t)fill_kind << 24);
    if (work && len > 0) {
        for (int i = 0; i < len; i++) {
            h = ((h << 5) + h) ^ work[i];
        }
    }
    __rosetta_trace_record(0xa120U, (uint64_t)(uint32_t)len, (uint64_t)(uint32_t)fill_kind, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a110": "Whiten BLE advertising pair using carry-chained checksum state",
            "sub_0010a120": "Finalize BLE beacon staging slice with capacity fill class",
        },
        tags=[FAMILY, "sborrow4", "carry4", "sub41", "ble", "train"],
    ))

    # TR13: Storage NVMe LBA signed/unsigned fence validation (CARRY8 + SBORROW8)
    items.append(_make_item(
        "v10_sb_tr13_nvme_lba_fence",
        "check_nvme_lba_barrier",
        """
int64_t check_nvme_lba_barrier(uint64_t lba_lo, uint64_t blk_cnt, int64_t journal_head, int64_t journal_tail) {
    uint64_t lba_end = lba_lo + blk_cnt;
    int lba_wrap = (lba_end < lba_lo) ? 1 : 0;

    int64_t span = 0;
    int span_ov = __builtin_sub_overflow(journal_head, journal_tail, &span);
    if (lba_wrap || span_ov) {
        int64_t r = sub_0010a130(lba_wrap ? -5 : -6, lba_end, (int64_t)(blk_cnt & 0xffffULL));
        return -(r & 0x00ffffffLL) - 500LL;
    }

    int64_t blk_s = (blk_cnt > 0x3fffffffffffffffULL) ? 0x3fffffffffffffffLL : (int64_t)blk_cnt;
    int64_t half_span = span / 2;
    int64_t double_blk = (blk_s > 0x1fffffffffffffffLL) ? 0x3fffffffffffffffLL : (blk_s * 2LL);

    int cls = 0;
    if (span < 0) {
        cls = -2;
    } else if (span > double_blk) {
        cls = 3;
    } else if (span >= double_blk) {
        cls = 2;
    } else if (half_span <= 0) {
        cls = 0;
    } else {
        cls = 1;
    }

    int64_t tok = sub_0010a130(cls, lba_end, span);
    return cls < 0 ? -(tok & 0x00ffffffLL) - 10LL : (tok & 0x00ffffffLL) + (int64_t)(cls * 256);
}
""",
        split="train",
        extra_deps="extern int64_t sub_0010a130(int cls, uint64_t lba_end, int64_t span);",
        mock_impl_c="""
int64_t sub_0010a130(int cls, uint64_t lba_end, int64_t span) {
    uint64_t v = (lba_end ^ (uint64_t)span ^ ((uint64_t)(uint32_t)(cls + 16) << 40)) * 2862933555777941757ULL;
    v ^= (v >> 31);
    int64_t out = (int64_t)(v & 0x00ffffffffffffffULL);
    __rosetta_trace_record(0xa130U, (uint64_t)(uint32_t)cls, lba_end, (uint64_t)out);
    return out;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a130": "Evaluate NVMe LBA barrier class against journal span",
        },
        tags=[FAMILY, "carry8", "sborrow8", "nvme", "train"],
    ))

    # TR14: SPI master burst frame builder (SBORROW4 + CARRY4 + SUB41)
    items.append(_make_item(
        "v10_sb_tr14_spi_crc_burst",
        "transmit_spi_word_burst",
        """
uint32_t transmit_spi_word_burst(const uint32_t *tx_words, int n_words, int lane_cap, uint8_t *wire, int wire_len) {
    if (!tx_words || n_words <= 0 || !wire || wire_len < 4) return 0U;
    if (lane_cap <= 0 || lane_cap > 0x3fffffff) return 1U;
    uint8_t pkt[16];
    memset(pkt, 0, sizeof(pkt));

    int lim2 = lane_cap * 2;
    if (n_words > lim2) {
        uint32_t drop = sub_0010a140((uint32_t)(n_words - lim2), 0U, -1);
        wire[0] = (uint8_t)(drop & 0xffU);
        return drop | 0x80000000U;
    }

    uint32_t acc = 0x13579bdfU;
    uint32_t overflows = 0;
    int take = n_words > 32 ? 32 : n_words;
    for (int i = 0; i < take; i++) {
        uint32_t nxt = acc + tx_words[i];
        if (nxt < acc) {
            overflows++;
            nxt ^= 0x105U;
        }
        acc = nxt;
    }

    int bound_flag = (n_words >= lim2) ? 2 : ((n_words <= lane_cap) ? 0 : 1);
    uint32_t w = sub_0010a140(acc, overflows, bound_flag);
    pkt[0] = (uint8_t)(w & 0xffU);
    pkt[1] = (uint8_t)((w >> 8) & 0xffU);
    pkt[2] = (uint8_t)((w >> 16) & 0xffU);
    pkt[3] = (uint8_t)((overflows & 0x3fU) | ((uint32_t)bound_flag << 6));

    uint32_t res = sub_0010a150(pkt, 4, (uint8_t)(take & 0xff));
    for (int k = 0; k < 4; k++) {
        wire[k] = pkt[k];
    }
    return res & 0x7fffffffU;
}
""",
        split="train",
        extra_deps="""
extern uint32_t sub_0010a140(uint32_t acc, uint32_t overflows, int bound_flag);
extern uint32_t sub_0010a150(uint8_t *pkt, int n, uint8_t take_lo);
""",
        mock_impl_c="""
uint32_t sub_0010a140(uint32_t acc, uint32_t overflows, int bound_flag) {
    uint32_t r = (acc ^ (overflows * 0x9e37U)) + ((uint32_t)(bound_flag + 4) << 24);
    __rosetta_trace_record(0xa140U, (uint64_t)acc, (uint64_t)overflows, (uint64_t)r);
    return r;
}
uint32_t sub_0010a150(uint8_t *pkt, int n, uint8_t take_lo) {
    uint32_t h = 0x7f4a7c15U ^ take_lo;
    if (pkt && n > 0) {
        for (int i = 0; i < n; i++) {
            pkt[i] ^= (uint8_t)(take_lo + (uint8_t)(i * 23U));
            h = (h * 65599U) ^ pkt[i];
        }
    }
    __rosetta_trace_record(0xa150U, (uint64_t)(uint32_t)n, (uint64_t)take_lo, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a140": "Assemble SPI burst summary word from carry count and lane bound class",
            "sub_0010a150": "Serialize 4-byte SPI wire header and return burst digest",
        },
        tags=[FAMILY, "sborrow4", "carry4", "sub41", "spi", "train"],
    ))

    return items


# =============================================================================
# DEV (4 items): mock addresses 0x0010a200 - 0x0010a28f
# Completely distinct domains, identifiers, constants, and control flow from train
# =============================================================================


def get_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # DV01: IEEE-1588 PTP grandmaster nanosecond phase slew (SBORROW8 + SCARRY8)
    items.append(_make_item(
        "v10_sb_dv01_ptp_clock_slew",
        "adjust_ptp_servo_offset",
        """
int64_t adjust_ptp_servo_offset(int64_t master_ns, int64_t local_ns, int64_t slew_cap, int domain_id) {
    int64_t phase_err = 0;
    int diff_ov = __builtin_sub_overflow(master_ns, local_ns, &phase_err);
    if (diff_ov) {
        return -sub_0010a200(domain_id, 9, master_ns ^ local_ns) - 4096LL;
    }

    int64_t cap = (slew_cap <= 0 || slew_cap > 0x1fffffffffffffffLL) ? 50000LL : slew_cap;
    int64_t twice_cap = cap * 2LL;

    int64_t damped = 0;
    int damp_ov = __builtin_add_overflow(phase_err, cap, &damped);

    int regime = 0;
    if (phase_err > twice_cap) {
        regime = 6;
    } else if (phase_err >= twice_cap) {
        regime = 5;
    } else if (phase_err < -twice_cap) {
        regime = -6;
    } else if (phase_err <= -cap) {
        regime = -3;
    } else if (phase_err > cap) {
        regime = 3;
    } else {
        regime = 1;
    }

    int64_t knob = sub_0010a200(domain_id, regime, damp_ov ? phase_err : damped);
    if (regime < 0) {
        return -((knob & 0x003fffffLL) + (int64_t)(-regime * 128));
    }
    return (knob & 0x003fffffLL) + (int64_t)(regime * 128);
}
""",
        split="dev",
        extra_deps="extern int64_t sub_0010a200(int domain_id, int regime, int64_t arg_ns);",
        mock_impl_c="""
int64_t sub_0010a200(int domain_id, int regime, int64_t arg_ns) {
    uint64_t z = ((uint64_t)arg_ns * 0xd6e8feb86659fd93ULL) ^ ((uint64_t)(uint32_t)(domain_id & 0xff) << 32);
    z ^= ((uint64_t)(uint32_t)(regime + 12) << 16);
    int64_t out = (int64_t)(z & 0x000fffffffffffffULL);
    __rosetta_trace_record(0xa200U, (uint64_t)(uint32_t)domain_id, (uint64_t)(uint32_t)regime, (uint64_t)out);
    return out;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a200": "Compute PTP clock oscillator frequency ppb correction from slew regime",
        },
        tags=[FAMILY, "sborrow8", "scarry8", "ptp", "dev"],
    ))

    # DV02: Industrial Modbus RTU coil reply framer (SBORROW4 + CARRY4 + SUB41)
    items.append(_make_item(
        "v10_sb_dv02_modbus_coil_pack",
        "marshal_modbus_coil_reply",
        """
int marshal_modbus_coil_reply(const uint8_t *coils, int coil_count, uint8_t *adu, int adu_cap, uint32_t unit_tag) {
    if (!coils || !adu) return -1;
    if (adu_cap <= 0 || adu_cap > 0x3fffffff) return -2;
    if (coil_count < 0) return -3;
    uint8_t scratch[24];
    memset(scratch, 0, sizeof(scratch));

    int coil_limit = adu_cap * 2;
    if (coil_count > coil_limit) {
        uint32_t err_w = sub_0010a210(unit_tag, (uint32_t)(coil_count - coil_limit), (uint8_t)0xe1U);
        adu[0] = (uint8_t)(err_w & 0xffU);
        return -(int)((err_w & 0x0fffU) + 64U);
    }

    uint32_t lrc = unit_tag ^ 0x4d42U;
    uint32_t wrap_hits = 0;
    int out_idx = 0;

    for (int pos = 0; pos + 1 < coil_count && out_idx < adu_cap; pos += 2) {
        uint32_t nibble_pair = ((uint32_t)(coils[pos] & 0x0fU) << 4) | (uint32_t)(coils[pos + 1] & 0x0fU);
        uint32_t step = lrc + (nibble_pair * 0x01010101U);
        if (step < lrc) {
            wrap_hits++;
            step += 7U;
        }
        lrc = step;
        uint32_t shaped = sub_0010a210(lrc, wrap_hits, (uint8_t)(nibble_pair & 0xffU));
        uint8_t cell = (uint8_t)(shaped & 0xffU);
        adu[out_idx] = cell;
        if (out_idx < 24) scratch[out_idx] = cell;
        out_idx++;
    }

    if ((coil_count & 1) != 0 && out_idx < adu_cap) {
        uint32_t odd_w = sub_0010a210(lrc, wrap_hits + 1U, coils[coil_count - 1]);
        uint8_t cell = (uint8_t)(odd_w & 0xffU);
        adu[out_idx] = cell;
        if (out_idx < 24) scratch[out_idx] = cell;
        out_idx++;
    }

    int edge = (coil_count >= coil_limit) ? 2 : ((coil_count < adu_cap) ? 0 : 1);
    uint32_t chk = sub_0010a220(scratch, out_idx < 24 ? out_idx : 24, edge);
    return (int)((chk ^ (wrap_hits << 10) ^ (uint32_t)out_idx) & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern uint32_t sub_0010a210(uint32_t lrc, uint32_t wraps, uint8_t pair_byte);
extern uint32_t sub_0010a220(uint8_t *scratch, int len, int edge_class);
""",
        mock_impl_c="""
uint32_t sub_0010a210(uint32_t lrc, uint32_t wraps, uint8_t pair_byte) {
    uint32_t m = (lrc ^ ((uint32_t)pair_byte * 0x10101U) ^ (wraps * 79U)) * 0x1b873593U;
    __rosetta_trace_record(0xa210U, (uint64_t)lrc, (uint64_t)wraps, (uint64_t)m);
    return m;
}
uint32_t sub_0010a220(uint8_t *scratch, int len, int edge_class) {
    uint32_t a = 0x55aa33ccU ^ ((uint32_t)edge_class << 20);
    if (scratch && len > 0) {
        for (int i = 0; i < len; i++) {
            a = ((a << 3) | (a >> 29)) + scratch[i];
        }
    }
    __rosetta_trace_record(0xa220U, (uint64_t)(uint32_t)len, (uint64_t)(uint32_t)edge_class, (uint64_t)a);
    return a;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a210": "Encode Modbus coil nibble pair with carry-tracked LRC state",
            "sub_0010a220": "Finalize Modbus ADU reply digest for coil capacity class",
        },
        tags=[FAMILY, "sborrow4", "carry4", "sub41", "modbus", "dev"],
    ))

    # DV03: Automotive LiDAR echo intensity differential gate (SBORROW4 + SCARRY4)
    items.append(_make_item(
        "v10_sb_dv03_lidar_echo_gate",
        "filter_lidar_return_peaks",
        """
int filter_lidar_return_peaks(const int *echo_bins, int bin_count, int gate_half, int floor_db) {
    if (!echo_bins || bin_count <= 0) return -1;
    if (gate_half <= 0 || gate_half > 0x3fffffff) return -2;

    int gate_span = gate_half * 2;
    if (bin_count > gate_span) {
        uint32_t drop = sub_0010a230(-3, bin_count - gate_span, floor_db);
        return -(int)((drop & 0x3fffU) + 128U);
    }

    int hits = 0;
    int drops = 0;
    int energy = 0;
    int lim = bin_count > 40 ? 40 : bin_count;

    for (int k = 0; k < lim; k++) {
        int above = 0;
        int sub_ov = __builtin_sub_overflow(echo_bins[k], floor_db, &above);
        if (sub_ov) {
            drops++;
            continue;
        }
        if (above >= gate_half) {
            hits++;
            int next_e = 0;
            if (!__builtin_add_overflow(energy, above, &next_e)) {
                energy = next_e;
            }
        } else if (above <= -gate_half) {
            drops++;
        }
    }

    int fill_tier = (bin_count >= gate_span) ? 2 : ((bin_count <= gate_half) ? 0 : 1);
    uint32_t score = sub_0010a230(fill_tier, energy, (hits << 6) ^ drops);
    if (drops > hits && fill_tier == 0) {
        return -(int)((score & 0x1fffU) + 5U);
    }
    return (int)((score + (uint32_t)(hits * 13)) & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="extern uint32_t sub_0010a230(int tier, int energy, int counters);",
        mock_impl_c="""
uint32_t sub_0010a230(int tier, int energy, int counters) {
    uint32_t q = ((uint32_t)(tier + 11) << 19) ^ ((uint32_t)energy * 109U) ^ ((uint32_t)counters * 7U);
    q ^= (q >> 14);
    __rosetta_trace_record(0xa230U, (uint64_t)(uint32_t)tier, (uint64_t)(uint32_t)energy, (uint64_t)q);
    return q;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a230": "Score LiDAR return cluster energy and hit/drop counts by gate tier",
        },
        tags=[FAMILY, "sborrow4", "scarry4", "lidar", "dev"],
    ))

    # DV04: RTOS fixed-block slab allocator accounting (CARRY4 + SBORROW4 + SUB41)
    items.append(_make_item(
        "v10_sb_dv04_zephyr_slab_quota",
        "reserve_rtos_slab_blocks",
        """
uint32_t reserve_rtos_slab_blocks(uint32_t used_bytes, uint32_t req_bytes, int req_blks, int free_pairs, uint8_t *audit, int audit_len) {
    if (!audit || audit_len < 4) return 0U;
    if (free_pairs <= 0 || free_pairs > 0x3fffffff) return 1U;
    uint8_t note[16];
    memset(note, 0, sizeof(note));

    uint32_t next_used = used_bytes + req_bytes;
    int byte_carry = (next_used < used_bytes) ? 1 : 0;

    int avail_blks = free_pairs * 2;
    int decision = 0;
    if (byte_carry) {
        decision = -4;
    } else if (req_blks > avail_blks) {
        decision = -3;
    } else if (req_blks <= 0) {
        decision = -1;
    } else if (req_blks >= avail_blks) {
        decision = 3;
    } else if (req_blks < free_pairs) {
        decision = 1;
    } else {
        decision = 2;
    }

    int slack = 0;
    int slack_ov = __builtin_sub_overflow(avail_blks, req_blks, &slack);
    uint32_t rec = sub_0010a240(next_used, (uint32_t)byte_carry, decision);
    note[0] = (uint8_t)(rec & 0xffU);
    note[1] = (uint8_t)((rec >> 8) & 0xffU);
    note[2] = (uint8_t)((rec >> 16) & 0xffU);
    note[3] = (uint8_t)(slack_ov ? 0xffU : (uint32_t)(slack & 0xff));

    uint32_t tok = sub_0010a250(note, 4, (uint8_t)((decision + 8) & 0xff));
    for (int i = 0; i < 4; i++) {
        audit[i] = note[i];
    }
    return decision < 0 ? (tok | 0x80000000U) : (tok & 0x7fffffffU);
}
""",
        split="dev",
        extra_deps="""
extern uint32_t sub_0010a240(uint32_t next_used, uint32_t carry_flag, int decision);
extern uint32_t sub_0010a250(uint8_t *note, int n, uint8_t dec_byte);
""",
        mock_impl_c="""
uint32_t sub_0010a240(uint32_t next_used, uint32_t carry_flag, int decision) {
    uint32_t w = (next_used * 0x045d9f3bU) ^ (carry_flag << 30) ^ ((uint32_t)(decision + 16) << 12);
    __rosetta_trace_record(0xa240U, (uint64_t)next_used, (uint64_t)carry_flag, (uint64_t)w);
    return w;
}
uint32_t sub_0010a250(uint8_t *note, int n, uint8_t dec_byte) {
    uint32_t h = 0x6a09e667U ^ dec_byte;
    if (note && n > 0) {
        for (int i = 0; i < n; i++) {
            note[i] ^= (uint8_t)((dec_byte * 3U + (uint8_t)i * 17U) & 0xffU);
            h = ((h << 9) | (h >> 23)) ^ note[i];
        }
    }
    __rosetta_trace_record(0xa250U, (uint64_t)(uint32_t)n, (uint64_t)dec_byte, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a240": "Build RTOS slab reservation descriptor from new usage, carry bit, and decision",
            "sub_0010a250": "Commit 4-byte slab allocator audit record and return receipt",
        },
        tags=[FAMILY, "carry4", "sborrow4", "sub41", "rtos_slab", "dev"],
    ))

    return items


# =============================================================================
# EVAL (6 items): mock addresses 0x0010a300 - 0x0010a3ef
# Completely distinct domains, identifiers, constants, and control flow from train & dev
# =============================================================================


def get_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # EV01: GNSS satellite Doppler search grid slicer (SBORROW4 + SCARRY4)
    items.append(_make_item(
        "v10_sb_ev01_gnss_doppler_bin",
        "quantize_gnss_doppler_grid",
        """
int quantize_gnss_doppler_grid(int carrier_hz, int ref_hz, int bins, int half_span) {
    if (half_span <= 0 || half_span > 0x3fffffff) return -1;
    int full_span = half_span * 2;

    int doppler = 0;
    int sub_ov = __builtin_sub_overflow(carrier_hz, ref_hz, &doppler);
    if (sub_ov) {
        uint32_t f = sub_0010a300(-8, bins, full_span);
        return -(int)((f & 0x1fffU) + 700U);
    }

    if (bins > full_span) {
        uint32_t rej = sub_0010a300(-4, bins - full_span, doppler);
        return -(int)((rej & 0x1fffU) + 400U);
    }

    int shifted = 0;
    int add_ov = __builtin_add_overflow(doppler, half_span, &shifted);

    int sector = 0;
    if (bins < 0) {
        sector = -2;
    } else if (bins >= full_span) {
        sector = 4;
    } else if (bins <= half_span) {
        sector = 1;
    } else if (!add_ov && shifted > full_span) {
        sector = 3;
    } else {
        sector = 2;
    }

    uint32_t cell = sub_0010a300(sector, add_ov ? doppler : shifted, bins);
    if (sector < 0) {
        return -(int)((cell & 0x0fffU) + 16U);
    }
    return (int)(((cell & 0x0fffffffU) ^ (uint32_t)(sector * 997)));
}
""",
        split="eval",
        extra_deps="extern uint32_t sub_0010a300(int sector, int freq_arg, int bins);",
        mock_impl_c="""
uint32_t sub_0010a300(int sector, int freq_arg, int bins) {
    uint32_t u = ((uint32_t)(sector + 13) << 21) ^ ((uint32_t)freq_arg * 2246822519U) ^ ((uint32_t)bins * 3266489917U);
    u ^= (u >> 16);
    __rosetta_trace_record(0xa300U, (uint64_t)(uint32_t)sector, (uint64_t)(uint32_t)freq_arg, (uint64_t)u);
    return u;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a300": "Quantize GNSS Doppler acquisition bin and return correlator key",
        },
        tags=[FAMILY, "sborrow4", "scarry4", "gnss", "eval"],
    ))

    # EV02: Stage lighting DMX-512 universe dimmer packet serializer (SBORROW4 + CARRY4 + SUB41)
    items.append(_make_item(
        "v10_sb_ev02_dmx_dimmer_frame",
        "build_dmx512_slot_packet",
        """
int build_dmx512_slot_packet(const uint8_t *levels, int level_len, uint8_t *tx_pkt, int pkt_cap, uint32_t univ_seed) {
    if (!levels || !tx_pkt) return -1;
    if (pkt_cap <= 0 || pkt_cap > 0x3fffffff) return -2;
    if (level_len < 0) return -3;
    uint8_t cues[20];
    memset(cues, 0, sizeof(cues));

    int slot_ceiling = pkt_cap * 2;
    if (level_len > slot_ceiling) {
        uint32_t fault = sub_0010a310(univ_seed, (uint32_t)(level_len - slot_ceiling), (uint8_t)0xfeU);
        tx_pkt[0] = (uint8_t)(fault & 0xffU);
        return -(int)((fault & 0x0fffU) + 90U);
    }

    uint32_t mix = univ_seed ^ 0x5120U;
    uint32_t carries = 0;
    int emitted = 0;

    for (int ch = 0; ch + 1 < level_len && emitted < pkt_cap; ch += 2) {
        uint32_t fused = ((uint32_t)levels[ch] << 4) ^ (uint32_t)levels[ch + 1];
        uint32_t sum = mix + (fused * 0x00100001U);
        if (sum < mix) {
            carries++;
            sum += 5U;
        }
        mix = sum;
        uint32_t dim = sub_0010a310(mix, carries, (uint8_t)(fused & 0xffU));
        uint8_t out_b = (uint8_t)(dim & 0xffU);
        tx_pkt[emitted] = out_b;
        if (emitted < 20) cues[emitted] = out_b;
        emitted++;
    }

    if ((level_len & 1) != 0 && emitted < pkt_cap) {
        uint32_t rem_w = sub_0010a310(mix ^ 0x33U, carries, levels[level_len - 1]);
        uint8_t out_b = (uint8_t)(rem_w & 0xffU);
        tx_pkt[emitted] = out_b;
        if (emitted < 20) cues[emitted] = out_b;
        emitted++;
    }

    int cap_band = (level_len >= slot_ceiling) ? 2 : ((level_len <= pkt_cap) ? 0 : 1);
    uint32_t sig = sub_0010a320(cues, emitted < 20 ? emitted : 20, cap_band);
    return (int)((sig ^ (carries << 7) ^ (uint32_t)(emitted * 3)) & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="""
extern uint32_t sub_0010a310(uint32_t mix, uint32_t carries, uint8_t cue_byte);
extern uint32_t sub_0010a320(uint8_t *cues, int count, int cap_band);
""",
        mock_impl_c="""
uint32_t sub_0010a310(uint32_t mix, uint32_t carries, uint8_t cue_byte) {
    uint32_t v = (mix ^ ((uint32_t)cue_byte << 12) ^ (carries * 193U)) * 0xcc9e2d51U;
    __rosetta_trace_record(0xa310U, (uint64_t)mix, (uint64_t)carries, (uint64_t)v);
    return v;
}
uint32_t sub_0010a320(uint8_t *cues, int count, int cap_band) {
    uint32_t h = 0xbb67ae85U ^ ((uint32_t)cap_band << 22);
    if (cues && count > 0) {
        for (int i = 0; i < count; i++) {
            h = ((h << 6) | (h >> 26)) ^ (uint32_t)cues[i];
        }
    }
    __rosetta_trace_record(0xa320U, (uint64_t)(uint32_t)count, (uint64_t)(uint32_t)cap_band, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a310": "Transform DMX-512 dimmer cue pair using carry-tracked universe state",
            "sub_0010a320": "Checksum DMX-512 cue staging slice for packet capacity band",
        },
        tags=[FAMILY, "sborrow4", "carry4", "sub41", "dmx512", "eval"],
    ))

    # EV03: CCSDS spacecraft telemetry 64-bit mission-elapsed-time lag estimator (SBORROW8 + SCARRY8 + CARRY8)
    items.append(_make_item(
        "v10_sb_ev03_telemetry_ring_lag",
        "measure_telemetry_epoch_lag",
        """
int64_t measure_telemetry_epoch_lag(int64_t ground_met, int64_t craft_met, int64_t guard_band, uint64_t seq_base, uint64_t seq_step) {
    uint64_t seq_next = seq_base + seq_step;
    int seq_wrapped = (seq_next < seq_base) ? 1 : 0;

    int64_t lag = 0;
    int lag_ov = __builtin_sub_overflow(ground_met, craft_met, &lag);
    if (lag_ov) {
        int64_t e = sub_0010a330(-9, seq_next, (int64_t)seq_wrapped);
        return -(e & 0x00ffffffLL) - 8192LL;
    }

    int64_t band = (guard_band <= 0 || guard_band > 0x1fffffffffffffffLL) ? 2048LL : guard_band;
    int64_t double_band = band * 2LL;

    int64_t projected = 0;
    int proj_ov = __builtin_add_overflow(lag, band, &projected);

    int bucket = 0;
    if (seq_wrapped) {
        bucket = -5;
    } else if (lag > double_band) {
        bucket = 4;
    } else if (lag >= double_band) {
        bucket = 3;
    } else if (lag < -double_band) {
        bucket = -4;
    } else if (lag <= -band) {
        bucket = -2;
    } else {
        bucket = (lag >= 0) ? 1 : -1;
    }

    int64_t stamp = sub_0010a330(bucket, seq_next, proj_ov ? lag : projected);
    if (bucket < 0) {
        return -((stamp & 0x007fffffLL) + (int64_t)(-bucket * 250));
    }
    return (stamp & 0x007fffffLL) + (int64_t)(bucket * 250);
}
""",
        split="eval",
        extra_deps="extern int64_t sub_0010a330(int bucket, uint64_t seq_next, int64_t metric);",
        mock_impl_c="""
int64_t sub_0010a330(int bucket, uint64_t seq_next, int64_t metric) {
    uint64_t x = (seq_next ^ (uint64_t)metric) * 0xbf58476d1ce4e5b9ULL;
    x ^= ((uint64_t)(uint32_t)(bucket + 16) << 36);
    int64_t out = (int64_t)(x & 0x000fffffffffffffULL);
    __rosetta_trace_record(0xa330U, (uint64_t)(uint32_t)bucket, seq_next, (uint64_t)out);
    return out;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a330": "Compute CCSDS telemetry epoch synchronization tag from lag bucket and sequence",
        },
        tags=[FAMILY, "sborrow8", "scarry8", "carry8", "telemetry", "eval"],
    ))

    # EV04: eMMC boot partition extent carry-folded verifier (CARRY4 + SBORROW4 + SUB41)
    items.append(_make_item(
        "v10_sb_ev04_emmc_boot_sum",
        "digest_emmc_boot_extents",
        """
uint32_t digest_emmc_boot_extents(const uint32_t *ext_words, int n_words, int half_lim, uint32_t init_iv, uint8_t *sig, int sig_len) {
    if (!ext_words || n_words <= 0 || !sig || sig_len < 4) return 0U;
    if (half_lim <= 0 || half_lim > 0x3fffffff) return 1U;
    uint8_t digest_box[16];
    memset(digest_box, 0, sizeof(digest_box));

    int max_ext = half_lim * 2;
    if (n_words > max_ext) {
        uint32_t rej = sub_0010a340(init_iv, (uint32_t)(n_words - max_ext), -2);
        sig[0] = (uint8_t)(rej & 0xffU);
        return rej | 0x80000000U;
    }

    uint32_t state = init_iv;
    uint32_t carry_acc = 0;
    int take = n_words > 48 ? 48 : n_words;
    for (int idx = 0; idx < take; idx++) {
        uint32_t nxt = state + (ext_words[idx] ^ 0x55aa55aaU);
        if (nxt < state) {
            carry_acc++;
            nxt += 9U;
        }
        state = nxt;
    }

    int ext_class = (n_words >= max_ext) ? 2 : ((n_words < half_lim) ? 0 : 1);
    uint32_t w = sub_0010a340(state, carry_acc, ext_class);
    digest_box[0] = (uint8_t)(w & 0xffU);
    digest_box[1] = (uint8_t)((w >> 8) & 0xffU);
    digest_box[2] = (uint8_t)((w >> 16) & 0xffU);
    digest_box[3] = (uint8_t)((w >> 24) & 0xffU);

    uint32_t out = sub_0010a350(digest_box, 4, (uint8_t)((carry_acc & 0x1fU) | ((uint32_t)ext_class << 5)));
    for (int j = 0; j < 4; j++) {
        sig[j] = digest_box[j];
    }
    return out & 0x7fffffffU;
}
""",
        split="eval",
        extra_deps="""
extern uint32_t sub_0010a340(uint32_t state, uint32_t carry_acc, int ext_class);
extern uint32_t sub_0010a350(uint8_t *digest_box, int n, uint8_t meta_byte);
""",
        mock_impl_c="""
uint32_t sub_0010a340(uint32_t state, uint32_t carry_acc, int ext_class) {
    uint32_t v = (state * 0x85ebca6bU) ^ (carry_acc * 331U) ^ ((uint32_t)(ext_class + 7) << 24);
    __rosetta_trace_record(0xa340U, (uint64_t)state, (uint64_t)carry_acc, (uint64_t)v);
    return v;
}
uint32_t sub_0010a350(uint8_t *digest_box, int n, uint8_t meta_byte) {
    uint32_t h = 0x3c6ef372U ^ meta_byte;
    if (digest_box && n > 0) {
        for (int i = 0; i < n; i++) {
            digest_box[i] ^= (uint8_t)(meta_byte + (uint8_t)(i * 29U));
            h = (h * 131U) ^ digest_box[i];
        }
    }
    __rosetta_trace_record(0xa350U, (uint64_t)(uint32_t)n, (uint64_t)meta_byte, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a340": "Mix eMMC boot extent carry-folded state with extent count class",
            "sub_0010a350": "Finalize 4-byte eMMC boot signature block",
        },
        tags=[FAMILY, "carry4", "sborrow4", "sub41", "emmc", "eval"],
    ))

    # EV05: 6-DoF MEMS gyroscope signed sample outlier & drift integrator (SBORROW4 + SCARRY4)
    items.append(_make_item(
        "v10_sb_ev05_imu_gyro_bias",
        "reconcile_imu_gyro_samples",
        """
int reconcile_imu_gyro_samples(const int *gyro_raw, int sample_count, int pair_budget, int zero_offset) {
    if (!gyro_raw || sample_count <= 0) return -1;
    if (pair_budget <= 0 || pair_budget > 0x3fffffff) return -2;

    int cap_samples = pair_budget * 2;
    if (sample_count > cap_samples) {
        uint32_t rej = sub_0010a360(-5, sample_count - cap_samples, zero_offset);
        return -(int)((rej & 0x1fffU) + 250U);
    }

    int drift_sum = 0;
    int pos_outliers = 0;
    int neg_outliers = 0;
    int scan = sample_count > 44 ? 44 : sample_count;

    for (int i = 0; i < scan; i++) {
        int centered = 0;
        int sub_ov = __builtin_sub_overflow(gyro_raw[i], zero_offset, &centered);
        if (sub_ov) {
            if (gyro_raw[i] >= 0) pos_outliers++; else neg_outliers++;
            continue;
        }
        if (centered > cap_samples) {
            pos_outliers++;
            centered = cap_samples;
        } else if (centered < -cap_samples) {
            neg_outliers++;
            centered = -cap_samples;
        }
        int next_sum = 0;
        if (!__builtin_add_overflow(drift_sum, centered, &next_sum)) {
            drift_sum = next_sum;
        }
    }

    int quota_state = (sample_count >= cap_samples) ? 2 : ((sample_count <= pair_budget) ? 0 : 1);
    uint32_t digest = sub_0010a360(quota_state, drift_sum, (pos_outliers << 8) | (neg_outliers & 0xff));
    if (neg_outliers > pos_outliers) {
        return -(int)((digest & 0x3fffU) + 12U);
    }
    return (int)(digest & 0x7fffffffU);
}
""",
        split="eval",
        extra_deps="extern uint32_t sub_0010a360(int quota_state, int drift_sum, int outlier_pack);",
        mock_impl_c="""
uint32_t sub_0010a360(int quota_state, int drift_sum, int outlier_pack) {
    uint32_t r = ((uint32_t)(quota_state + 9) << 20) ^ ((uint32_t)drift_sum * 151U) ^ ((uint32_t)outlier_pack * 19U);
    r = (r ^ (r >> 12)) * 0x9e3779b1U;
    __rosetta_trace_record(0xa360U, (uint64_t)(uint32_t)quota_state, (uint64_t)(uint32_t)drift_sum, (uint64_t)r);
    return r;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010a360": "Fuse MEMS gyro bias drift sum and outlier counts into calibration word",
        },
        tags=[FAMILY, "sborrow4", "scarry4", "imu_gyro", "eval"],
    ))

    # EV06: LoRaWAN sub-GHz regional airtime duty-cycle scheduler (CARRY4 + SBORROW4 + SUB41)
    items.append(_make_item(
        "v10_sb_ev06_lora_airtime_cap",
        "pack_lora_duty_schedule",
        """
unsigned int pack_lora_duty_schedule(uint32_t used_ms, uint32_t tx_ms, int pkt_len, int sym_cap, int min_guard, uint8_t *hdr, int hdr_len) {
    if (!hdr || hdr_len < 4) return 0U;
    if (sym_cap <= 0 || sym_cap > 0x3fffffff) return 1U;
    uint8_t meta[16];
    memset(meta, 0, sizeof(meta));

    uint32_t next_ms = used_ms + tx_ms;
    int air_carry = (next_ms < used_ms) ? 1 : 0;

    int max_pkt = sym_cap * 2;
    int guard = (min_guard < 0) ? 0 : (min_guard > sym_cap ? sym_cap : min_guard);
    int grant = 0;
    if (air_carry) {
        grant = -5;
    } else if (pkt_len > max_pkt) {
        grant = -4;
    } else if (pkt_len <= guard) {
        grant = -2;
    } else if (pkt_len >= max_pkt) {
        grant = 3;
    } else if (pkt_len < sym_cap) {
        grant = 1;
    } else {
        grant = 2;
    }

    int headroom = 0;
    int h_ov = __builtin_sub_overflow(max_pkt, pkt_len, &headroom);
    uint32_t sched = sub_0010a370(next_ms, (uint32_t)air_carry, grant);
    meta[0] = (uint8_t)(sched & 0xffU);
    meta[1] = (uint8_t)((sched >> 8) & 0xffU);
    meta[2] = (uint8_t)((sched >> 16) & 0xffU);
    meta[3] = (uint8_t)(h_ov ? 0xeeU : (uint32_t)(headroom & 0xff));

    uint32_t out = sub_0010a380(meta, 4, (uint8_t)((grant + 12) & 0xff));
    for (int i = 0; i < 4; i++) {
        hdr[i] = meta[i];
    }
    return (unsigned int)(grant < 0 ? (out | 0x80000000U) : (out & 0x7fffffffU));
}
""",
        split="eval",
        extra_deps="""
extern uint32_t sub_0010a370(uint32_t next_ms, uint32_t air_carry, int grant);
extern uint32_t sub_0010a380(uint8_t *meta, int n, uint8_t grant_code);
""",
        mock_impl_c="""
uint32_t sub_0010a370(uint32_t next_ms, uint32_t air_carry, int grant) {
    uint32_t s = (next_ms * 0x27d4eb2dU) ^ (air_carry << 31) ^ ((uint32_t)(grant + 16) << 14);
    __rosetta_trace_record(0xa370U, (uint64_t)next_ms, (uint64_t)air_carry, (uint64_t)s);
    return s;
}
uint32_t sub_0010a380(uint8_t *meta, int n, uint8_t grant_code) {
    uint32_t h = 0x510e527fU ^ grant_code;
    if (meta && n > 0) {
        for (int i = 0; i < n; i++) {
            meta[i] ^= (uint8_t)(grant_code + (uint8_t)(i * 31U));
            h = ((h << 11) | (h >> 21)) ^ meta[i];
        }
    }
    __rosetta_trace_record(0xa380U, (uint64_t)(uint32_t)n, (uint64_t)grant_code, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010a370": "Schedule LoRaWAN airtime slot from accumulated ms, carry bit, and grant state",
            "sub_0010a380": "Emit 4-byte LoRaWAN duty-cycle header and return schedule token",
        },
        tags=[FAMILY, "carry4", "sborrow4", "sub41", "lorawan", "eval"],
    ))

    return items

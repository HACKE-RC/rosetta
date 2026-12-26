"""Strictly disjoint, hand-crafted v9 firmware evaluation (28) and dev (12) C functions.

Every function in this module is independently authored with distinct algorithms,
identifiers, helper contracts, and control flow so that 5-gram token shingle
Jaccard similarity remains strictly below 0.50 against `fw_v9_part_a.py`,
`fw_v9_part_b.py`, all existing `datasets_built/eval_*.jsonl`, and between the
eval and dev splits inside this module.
"""

from __future__ import annotations

from typing import Any


def _entry(
    base_id: str,
    family: str,
    func_name: str,
    ref_code: str,
    *,
    is_dev: bool = False,
    extra_deps: str = "",
    mock_impl_c: str = "",
    stack_protector: bool = False,
    rename_sub_to_fun: bool = True,
    callee_role_hints: dict[str, str] | None = None,
    crash_inputs_args: list[Any] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "base_id": base_id,
        "family": family,
        "orig_func_name": func_name,
        "func_name": func_name,
        "ref_code": ref_code.strip() + "\n",
        "extra_deps": extra_deps.strip(),
        "mock_impl_c": mock_impl_c.strip(),
        "source_slice": "firmware_v9_dev" if is_dev else "firmware_v9_eval",
        "source_repo": f"synth_fw_v9_heldout/{family}",
        "license": "MIT",
        "stack_protector": stack_protector,
        "rename_sub_to_fun": rename_sub_to_fun,
        "callee_role_hints": dict(callee_role_hints or {}),
        "tags": list(tags or [family, "firmware_v9_heldout"]),
    }
    if crash_inputs_args is not None:
        rec["crash_inputs_args"] = crash_inputs_args
    return rec


# =============================================================================
# Family 1: opaque_fun_helpers (4 eval + 2 dev)
# =============================================================================

def _family1_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 1E-1: NVRAM KV arena realloc growth + whitespace trimmer returning len+1
    items.append(_entry(
        "fwev_op_nvram_kv",
        "opaque_fun_helpers",
        "ingest_nvram_kv_pairs",
        """
int ingest_nvram_kv_pairs(const char *raw_key, const char *raw_val, int initial_rows) {
    if (!raw_key || !raw_val) return -1;
    int rows = (initial_rows < 0) ? 0 : (initial_rows % 24);
    void *arena = calloc(12U, 40U);
    if (!arena) return -2;

    char kcopy[80];
    char vcopy[80];
    size_t klen = strnlen(raw_key, sizeof(kcopy) - 1U);
    size_t vlen = strnlen(raw_val, sizeof(vcopy) - 1U);
    memcpy(kcopy, raw_key, klen);
    kcopy[klen] = '\\0';
    memcpy(vcopy, raw_val, vlen);
    vcopy[vlen] = '\\0';

    uint32_t digest = 0x811c9dc5U;
    int pass = 0;
    do {
        rows++;
        if ((rows & 3) == 0) {
            void *expanded = sub_0010e020(arena, (size_t)rows + (size_t)pass);
            if (!expanded) {
                free(arena);
                return -3;
            }
            arena = expanded;
        }
        int k_with_nul = sub_0010e060(kcopy);
        int v_with_nul = sub_0010e060(vcopy);
        size_t need = (size_t)k_with_nul + (size_t)v_with_nul + 1U;
        char *joined = (char *)malloc(need);
        if (!joined) {
            free(arena);
            return -4;
        }
        memcpy(joined, kcopy, (size_t)(k_with_nul - 1));
        joined[k_with_nul - 1] = '=';
        memcpy(joined + k_with_nul, vcopy, (size_t)v_with_nul);
        for (size_t i = 0; joined[i] != '\\0'; i++) {
            digest = (digest ^ (uint8_t)joined[i]) * 16777619U;
        }
        digest ^= (uint32_t)(k_with_nul * 13 + v_with_nul * 7 + pass);
        free(joined);
        pass++;
    } while (pass < 4);

    free(arena);
    return (int)((digest ^ (uint32_t)rows) & 0x7fffffffU);
}
""",
        extra_deps="""
extern void *sub_0010e020(void *arena, size_t entries);
extern int sub_0010e060(char *text);
""",
        mock_impl_c="""
void *sub_0010e020(void *arena, size_t entries) {
    size_t sz = (entries + 12U) * 40U;
    __rosetta_trace_record(0xe020U, (uint64_t)entries, (uint64_t)sz, (uint64_t)(arena != NULL));
    return realloc(arena, sz);
}
int sub_0010e060(char *text) {
    if (!text) return 1;
    size_t n = strlen(text);
    while (n > 0 && (text[n - 1] == ' ' || text[n - 1] == '\\t' || text[n - 1] == '\\r' || text[n - 1] == '\\n')) {
        text[--n] = '\\0';
    }
    __rosetta_trace_record(0xe060U, (uint64_t)n, (uint64_t)(n + 1U), (uint64_t)(n > 0 ? (unsigned char)text[n - 1] : 0U));
    return (int)(n + 1U);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010e020": "grows NVRAM arena via realloc(arena, (entries + 12) * 40)",
            "sub_0010e060": "strips trailing whitespace in place and returns trimmed_len + 1",
        },
        tags=["opaque_fun_helpers", "realloc_trim", "firmware_v9_heldout"],
    ))

    # 1E-2: Boot chunk multi-slice checksum + attestation reporter
    items.append(_entry(
        "fwev_op_boot_attest",
        "opaque_fun_helpers",
        "attest_boot_chunk",
        """
int attest_boot_chunk(const uint8_t *img, int img_len, int bank_sel, int hdr_skip) {
    if (!img || img_len < 2) return -1;
    int start = (hdr_skip > 0 && hdr_skip < img_len) ? hdr_skip : 0;
    int avail = img_len - start;
    const uint8_t *body = img + start;

    uint32_t iv = ((uint32_t)(bank_sel & 0x3f) << 12) ^ (uint32_t)avail ^ 0x424f4f54U;
    uint32_t full_mac = sub_0010e110(body, avail, iv);
    uint32_t split_mac = full_mac;

    if (avail >= 8) {
        int mid = avail >> 1;
        uint32_t lo_mac = sub_0010e110(body, mid, full_mac ^ 0xa5a5U);
        uint32_t hi_mac = sub_0010e110(body + mid, avail - mid, lo_mac ^ 0x3c3cU);
        split_mac = lo_mac ^ ((hi_mac << 5) | (hi_mac >> 27));
    }

    uint32_t meta_word = ((uint32_t)body[0] << 8) | (uint32_t)(avail & 0xff) | (start > 0 ? 0x10000U : 0U);
    int rc = sub_0010e150(bank_sel & 7, full_mac ^ split_mac, meta_word);
    return (int)(((uint32_t)rc + (split_mac & 0x7ffU)) & 0x7fffffffU);
}
""",
        extra_deps="""
extern uint32_t sub_0010e110(const uint8_t *ptr, int nbytes, uint32_t init_crc);
extern int sub_0010e150(int bank, uint32_t mac, uint32_t meta);
""",
        mock_impl_c="""
uint32_t sub_0010e110(const uint8_t *ptr, int nbytes, uint32_t init_crc) {
    uint32_t c = init_crc ^ 0xedb88320U;
    if (ptr && nbytes > 0) {
        for (int i = 0; i < nbytes; i++) {
            c = ((c << 3) | (c >> 29)) ^ ((uint32_t)ptr[i] * 257U);
        }
    }
    __rosetta_trace_record(0xe110U, (uint64_t)(nbytes > 0 ? nbytes : 0), (uint64_t)init_crc, (uint64_t)c);
    return c;
}
int sub_0010e150(int bank, uint32_t mac, uint32_t meta) {
    __rosetta_trace_record(0xe150U, (uint64_t)(uint32_t)bank, (uint64_t)mac, (uint64_t)meta);
    return (int)((mac ^ meta ^ (uint32_t)(bank * 41)) & 0x3fffU);
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010e110": "computes rotated boot-image MAC over (ptr, nbytes, init_crc)",
            "sub_0010e150": "commits attestation MAC for flash bank and metadata word",
        },
    ))

    # 1E-3: NOR flash multi-step page programming transaction
    items.append(_entry(
        "fwev_op_nor_prog",
        "opaque_fun_helpers",
        "program_nor_pages",
        """
int program_nor_pages(int bus_num, uint32_t erase_opts, const uint8_t *page_data, int total_bytes) {
    if (!page_data || total_bytes <= 0) return -5;
    int tok = sub_0010e210(bus_num, erase_opts | 0x400U);
    if (tok < 0) return -6;

    int page_idx = 0;
    int written_score = 0;
    int fail_code = 0;
    int cursor = 0;
    while (cursor < total_bytes) {
        int left = total_bytes - cursor;
        int burst = (left > 12) ? 12 : left;
        int st = sub_0010e250(tok, page_data + cursor, burst, page_idx);
        if (st < 0) {
            fail_code = st;
            break;
        }
        written_score += st + page_idx * 3;
        cursor += burst;
        page_idx++;
    }

    sub_0010e290(tok, fail_code != 0 ? fail_code : page_idx);
    return (fail_code < 0) ? fail_code : written_score;
}
""",
        extra_deps="""
extern int sub_0010e210(int bus, uint32_t opts);
extern int sub_0010e250(int tok, const uint8_t *chunk, int nbytes, int page_idx);
extern void sub_0010e290(int tok, int status_word);
""",
        mock_impl_c="""
int sub_0010e210(int bus, uint32_t opts) {
    __rosetta_trace_record(0xe210U, (uint64_t)(uint32_t)bus, (uint64_t)opts, 1U);
    if ((bus & 7) == 6) return -1;
    return ((bus & 0x3f) << 2) + (int)(opts & 3U) + 1;
}
int sub_0010e250(int tok, const uint8_t *chunk, int nbytes, int page_idx) {
    uint32_t s = (uint32_t)page_idx * 19U;
    if (chunk && nbytes > 0) {
        for (int i = 0; i < nbytes; i++) s = (s * 7U) ^ (uint32_t)chunk[i];
    }
    __rosetta_trace_record(0xe250U, (uint64_t)(uint32_t)tok, (uint64_t)(uint32_t)page_idx, (uint64_t)(s & 0xffffU));
    return (nbytes <= 0) ? -2 : (int)(s & 0x1ffU);
}
void sub_0010e290(int tok, int status_word) {
    __rosetta_trace_record(0xe290U, (uint64_t)(uint32_t)tok, (uint64_t)(uint32_t)status_word, 2U);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010e210": "locks SPI NOR bus and returns transaction token or <0",
            "sub_0010e250": "programs up to 12-byte NOR page burst at page_idx",
            "sub_0010e290": "unlocks SPI NOR bus with final page count or error code",
        },
    ))

    # 1E-4: Three-argument command-line compactor with dynamic realloc + trim
    items.append(_entry(
        "fwev_op_cmdline_pack",
        "opaque_fun_helpers",
        "compact_cmdline_args",
        """
int compact_cmdline_args(const char *arg_a, const char *arg_b, const char *arg_c, int cap_hint) {
    if (!arg_a || !arg_b || !arg_c) return -1;
    const char *inputs[3] = { arg_a, arg_b, arg_c };
    size_t cap = (cap_hint > 8 && cap_hint < 128) ? (size_t)cap_hint : 24U;
    char *vec = (char *)malloc(cap);
    if (!vec) return -2;

    size_t used = 0;
    int non_empty = 0;
    for (int idx = 0; idx < 3; idx++) {
        char local_tok[72];
        size_t sl = strnlen(inputs[idx], sizeof(local_tok) - 1U);
        memcpy(local_tok, inputs[idx], sl);
        local_tok[sl] = '\\0';

        int tok_sz = sub_0010e350(local_tok);
        if (tok_sz <= 1) continue;
        non_empty++;

        if (used + (size_t)tok_sz + 2U > cap) {
            size_t next_cap = used + (size_t)tok_sz + 64U;
            char *grown = (char *)sub_0010e310(vec, next_cap);
            if (!grown) {
                free(vec);
                return -3;
            }
            vec = grown;
            cap = next_cap;
        }
        memcpy(vec + used, local_tok, (size_t)tok_sz);
        used += (size_t)tok_sz;
    }

    uint32_t acc = (uint32_t)(non_empty * 97);
    for (size_t i = 0; i < used; i++) {
        acc = (acc * 31U) + (uint8_t)vec[i];
    }
    free(vec);
    return (int)(acc & 0x7fffffffU);
}
""",
        extra_deps="""
extern void *sub_0010e310(void *old_buf, size_t need_bytes);
extern int sub_0010e350(char *buf);
""",
        mock_impl_c="""
void *sub_0010e310(void *old_buf, size_t need_bytes) {
    size_t alloc_sz = need_bytes + 32U;
    __rosetta_trace_record(0xe310U, (uint64_t)need_bytes, (uint64_t)alloc_sz, (uint64_t)(old_buf != NULL));
    return realloc(old_buf, alloc_sz);
}
int sub_0010e350(char *buf) {
    if (!buf) return 1;
    size_t len = strlen(buf);
    while (len > 0 && (buf[len - 1] == ' ' || buf[len - 1] == '\\t' || buf[len - 1] == '\\n' || buf[len - 1] == '\\r')) {
        buf[--len] = '\\0';
    }
    __rosetta_trace_record(0xe350U, (uint64_t)len, (uint64_t)(len + 1U), (uint64_t)(len > 0 ? (unsigned char)buf[0] : 0U));
    return (int)(len + 1U);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010e310": "resizes packed argument buffer via realloc(old_buf, need_bytes + 32)",
            "sub_0010e350": "trims trailing whitespace and returns trimmed length plus NUL terminator",
        },
    ))

    return items


def _family1_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 1D-1: Telemetry block dual-pass checksum + publisher
    items.append(_entry(
        "fwdev_op_telem_seal",
        "opaque_fun_helpers",
        "seal_telemetry_block",
        """
int seal_telemetry_block(const uint8_t *raw, int raw_len, int stream_id, int flags) {
    if (!raw || raw_len <= 0) return -1;
    uint32_t seed_a = (uint32_t)(stream_id & 0x1f) | ((uint32_t)(flags & 0xff) << 8);
    uint32_t main_ck = sub_0010e410(raw, raw_len, seed_a);

    uint32_t aux_ck = 0;
    if ((flags & 2) != 0 && raw_len >= 4) {
        uint8_t sampled[32];
        int k = 0;
        for (int i = 0; i < raw_len && k < 32; i += 2) {
            sampled[k++] = raw[i];
        }
        aux_ck = sub_0010e410(sampled, k, main_ck ^ 0x1357U);
    }

    int pub = sub_0010e450(stream_id, main_ck ^ aux_ck, (flags & 0x1f) | ((raw_len >= 16) ? 0x20 : 0));
    return pub + (int)((main_ck + aux_ck) & 0x1ffU);
}
""",
        is_dev=True,
        extra_deps="""
extern uint32_t sub_0010e410(const uint8_t *src, int n, uint32_t iv);
extern int sub_0010e450(int sid, uint32_t cksum, int mode_bits);
""",
        mock_impl_c="""
uint32_t sub_0010e410(const uint8_t *src, int n, uint32_t iv) {
    uint32_t a = (iv & 0xffffU) + 1U;
    uint32_t b = (iv >> 16) & 0xffffU;
    if (src && n > 0) {
        for (int i = 0; i < n; i++) {
            a = (a + src[i]) % 65521U;
            b = (b + a) % 65521U;
        }
    }
    uint32_t out = (b << 16) | a;
    __rosetta_trace_record(0xe410U, (uint64_t)(n > 0 ? n : 0), (uint64_t)iv, (uint64_t)out);
    return out;
}
int sub_0010e450(int sid, uint32_t cksum, int mode_bits) {
    __rosetta_trace_record(0xe450U, (uint64_t)(uint32_t)sid, (uint64_t)cksum, (uint64_t)(uint32_t)mode_bits);
    return (int)((cksum ^ (uint32_t)(sid * 23 + mode_bits * 5)) & 0x3fffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010e410": "computes Adler32-like checksum over (src, n, iv)",
            "sub_0010e450": "publishes telemetry stream checksum and returns status token",
        },
    ))

    # 1D-2: PMIC register burst exchange transaction
    items.append(_entry(
        "fwdev_op_pmic_regs",
        "opaque_fun_helpers",
        "exchange_pmic_regs",
        """
int exchange_pmic_regs(int rail_id, uint32_t ctrl_word, const uint8_t *regs, int n_regs) {
    if (!regs || n_regs <= 0) return -4;
    int sess = sub_0010e510(rail_id, ctrl_word & 0x0fffU);
    if (sess < 0) return -5;

    int tally = 0;
    int err = 0;
    for (int off = 0; off < n_regs; off += 4) {
        int seg = (n_regs - off > 4) ? 4 : (n_regs - off);
        int rv = sub_0010e550(sess, regs + off, seg);
        if (rv < 0) {
            err = rv;
            break;
        }
        if ((rv & 1) != 0 && seg >= 2) {
            rv += sub_0010e550(sess, regs + off, 2);
        }
        tally += rv;
    }

    sub_0010e590(sess, err != 0 ? err : tally);
    return (err < 0) ? err : tally;
}
""",
        is_dev=True,
        extra_deps="""
extern int sub_0010e510(int rail, uint32_t ctrl);
extern int sub_0010e550(int h, const uint8_t *pair, int cnt);
extern void sub_0010e590(int h, int result_code);
""",
        mock_impl_c="""
int sub_0010e510(int rail, uint32_t ctrl) {
    __rosetta_trace_record(0xe510U, (uint64_t)(uint32_t)rail, (uint64_t)ctrl, 1U);
    if ((rail & 7) == 5) return -1;
    return (rail & 0x1f) * 3 + (int)(ctrl & 7U) + 2;
}
int sub_0010e550(int h, const uint8_t *pair, int cnt) {
    uint32_t x = (uint32_t)h;
    if (pair && cnt > 0) {
        for (int i = 0; i < cnt; i++) x = (x * 11U) + pair[i];
    }
    __rosetta_trace_record(0xe550U, (uint64_t)(uint32_t)h, (uint64_t)(cnt > 0 ? cnt : 0), (uint64_t)(x & 0xffU));
    return (int)(x & 0x7fU);
}
void sub_0010e590(int h, int result_code) {
    __rosetta_trace_record(0xe590U, (uint64_t)(uint32_t)h, (uint64_t)(uint32_t)result_code, 3U);
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010e510": "opens PMIC rail control session",
            "sub_0010e550": "exchanges up to 4 PMIC register bytes over session",
            "sub_0010e590": "closes PMIC rail session with status",
        },
    ))

    return items


# =============================================================================
# Family 2: stack_struct_alias (4 eval + 1 dev)
# =============================================================================

def _family2_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 2E-1: NVMe queue state ioctl over 112-byte stack buffer
    items.append(_entry(
        "fwev_sa_nvme_q",
        "stack_struct_alias",
        "probe_nvme_queue_state",
        """
int probe_nvme_queue_state(int dev_fd, const uint8_t *cfg_in, int cfg_len, int mode_sel) {
    uint8_t st[112];
    memset(st, 0, sizeof(st));
    if (cfg_in && cfg_len > 0) {
        size_t take = (cfg_len < (int)sizeof(st)) ? (size_t)cfg_len : sizeof(st);
        memcpy(st, cfg_in, take);
    }

    int r1 = sub_0010e610(dev_fd, 0xc0704e41U, st);
    if (r1 < 0) return -1;

    uint16_t qdepth = 0;
    uint32_t cq_head = 0;
    uint64_t lba_max = 0;
    uint32_t err_flags = 0;
    memcpy(&qdepth, st + 12, sizeof(qdepth));
    memcpy(&cq_head, st + 28, sizeof(cq_head));
    memcpy(&lba_max, st + 64, sizeof(lba_max));
    memcpy(&err_flags, st + 96, sizeof(err_flags));

    int summary = sub_0010e650((uint32_t)qdepth, cq_head ^ err_flags, lba_max);
    if (mode_sel == 2 || (err_flags & 1U) != 0U) {
        uint32_t ack = cq_head + (uint32_t)qdepth;
        memcpy(st + 8, &ack, sizeof(ack));
        int r2 = sub_0010e610(dev_fd, 0x40184e42U, st);
        if (r2 < 0) return -2;
        uint32_t fresh_head = 0;
        memcpy(&fresh_head, st + 28, sizeof(fresh_head));
        summary ^= (int)(fresh_head & 0x7ffU);
    }
    return summary;
}
""",
        extra_deps="""
extern int sub_0010e610(int fd, uint32_t ioctl_cmd, void *buf);
extern int sub_0010e650(uint32_t depth, uint32_t head_xor, uint64_t lba);
""",
        mock_impl_c="""
int sub_0010e610(int fd, uint32_t ioctl_cmd, void *buf) {
    uint8_t *p = (uint8_t *)buf;
    if (!p) return -1;
    uint32_t base = ((uint32_t)p[0] * 13U) ^ ((uint32_t)p[1] << 7) ^ (uint32_t)(fd & 0xff);
    uint16_t qd = (uint16_t)(((base + (ioctl_cmd & 0xffU)) & 0x03ffU) + 16U);
    uint32_t ch = (base * 29U) ^ (ioctl_cmd >> 12);
    uint64_t lba = ((uint64_t)ch << 14) | (uint64_t)qd | ((uint64_t)p[2] << 4);
    uint32_t ef = (base ^ p[3]) & 0x1fU;
    memcpy(p + 12, &qd, sizeof(qd));
    memcpy(p + 28, &ch, sizeof(ch));
    memcpy(p + 64, &lba, sizeof(lba));
    memcpy(p + 96, &ef, sizeof(ef));
    __rosetta_trace_record(0xe610U, (uint64_t)(uint32_t)fd, (uint64_t)ioctl_cmd, (uint64_t)qd);
    return (fd < 0) ? -1 : 0;
}
int sub_0010e650(uint32_t depth, uint32_t head_xor, uint64_t lba) {
    __rosetta_trace_record(0xe650U, (uint64_t)depth, (uint64_t)head_xor, lba & 0xffffffffU);
    return (int)((depth + (head_xor & 0xffffU) + (uint32_t)(lba & 0xfffU)) & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010e610": "NVMe admin ioctl filling 112-byte stack struct (+12, +28, +64, +96)",
            "sub_0010e650": "aggregates NVMe queue depth, CQ head/flags, and max LBA",
        },
    ))

    # 2E-2: eMMC EXT_CSD query over 128-byte stack buffer
    items.append(_entry(
        "fwev_sa_emmc_csd",
        "stack_struct_alias",
        "inspect_emmc_extcsd",
        """
int inspect_emmc_extcsd(int blk_fd, const uint8_t *cmd_seed, int seed_sz, int refresh_bit) {
    uint8_t st[128];
    memset(st, 0, sizeof(st));
    if (cmd_seed && seed_sz > 0) {
        int lim = (seed_sz > 64) ? 64 : seed_sz;
        memcpy(st, cmd_seed, (size_t)lim);
    }

    if (sub_0010e710(blk_fd, 0xc080b300U, st) != 0) {
        return -1;
    }

    uint32_t sec_cnt = 0;
    uint32_t boot_sz = 0;
    uint64_t life_est = 0;
    uint16_t rev_code = 0;
    memcpy(&sec_cnt, st + 16, sizeof(sec_cnt));
    memcpy(&boot_sz, st + 44, sizeof(boot_sz));
    memcpy(&life_est, st + 80, sizeof(life_est));
    memcpy(&rev_code, st + 108, sizeof(rev_code));

    uint32_t combined = (sec_cnt & 0xffffU) + ((boot_sz & 0xffU) << 8) + (uint32_t)rev_code;
    if ((refresh_bit & 3) == 1) {
        uint32_t token = sec_cnt ^ boot_sz;
        memcpy(st + 8, &token, sizeof(token));
        if (sub_0010e710(blk_fd, 0x4008b301U, st) != 0) {
            return -2;
        }
        uint64_t life2 = 0;
        memcpy(&life2, st + 80, sizeof(life2));
        life_est ^= life2;
    }

    int score = sub_0010e750(combined, (uint32_t)(life_est & 0xffffffffU), (uint32_t)(life_est >> 32));
    return score;
}
""",
        extra_deps="""
extern int sub_0010e710(int fd, uint32_t req, void *arg);
extern int sub_0010e750(uint32_t geom, uint32_t life_lo, uint32_t life_hi);
""",
        mock_impl_c="""
int sub_0010e710(int fd, uint32_t req, void *arg) {
    uint8_t *b = (uint8_t *)arg;
    if (!b) return -1;
    uint32_t s = (uint32_t)b[0] ^ ((uint32_t)b[4] << 8) ^ (uint32_t)fd;
    uint32_t sc = (s * 37U + 512U) & 0x7ffffU;
    uint32_t bs = ((req >> 8) ^ (s * 7U)) & 0x3fffU;
    uint64_t le = ((uint64_t)sc << 20) ^ ((uint64_t)bs << 4) ^ (uint64_t)b[1];
    uint16_t rv = (uint16_t)((s + req) & 0x0fffU);
    memcpy(b + 16, &sc, sizeof(sc));
    memcpy(b + 44, &bs, sizeof(bs));
    memcpy(b + 80, &le, sizeof(le));
    memcpy(b + 108, &rv, sizeof(rv));
    __rosetta_trace_record(0xe710U, (uint64_t)(uint32_t)fd, (uint64_t)req, (uint64_t)rv);
    return (fd < 0) ? -1 : 0;
}
int sub_0010e750(uint32_t geom, uint32_t life_lo, uint32_t life_hi) {
    __rosetta_trace_record(0xe750U, (uint64_t)geom, (uint64_t)life_lo, (uint64_t)life_hi);
    return (int)((geom ^ life_lo ^ (life_hi << 3)) & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010e710": "MMC ioctl populating 128-byte EXT_CSD stack struct (+16, +44, +80, +108)",
            "sub_0010e750": "evaluates eMMC geometry and wear-life counters",
        },
    ))

    # 2E-3: Hardware watchdog configuration over 92-byte stack buffer
    items.append(_entry(
        "fwev_sa_wdt_cfg",
        "stack_struct_alias",
        "arm_hw_watchdog_cfg",
        """
int arm_hw_watchdog_cfg(int wdt_fd, const uint8_t *init_blob, int blob_len, int pretimeout) {
    uint8_t st[92];
    memset(st, 0, sizeof(st));
    if (init_blob && blob_len > 0) {
        size_t n = (blob_len < 48) ? (size_t)blob_len : 48U;
        memcpy(st, init_blob, n);
    }
    uint32_t pt = (uint32_t)(pretimeout < 0 ? 0 : (pretimeout & 0xff));
    memcpy(st + 4, &pt, sizeof(pt));

    if (sub_0010e810(wdt_fd, 0x805c5700U, st) < 0) {
        return -1;
    }

    uint32_t opts = 0;
    uint32_t fw_ver = 0;
    uint64_t expires_ns = 0;
    memcpy(&opts, st + 16, sizeof(opts));
    memcpy(&fw_ver, st + 36, sizeof(fw_ver));
    memcpy(&expires_ns, st + 56, sizeof(expires_ns));

    int res = sub_0010e850(opts, fw_ver, expires_ns);
    if ((opts & 4U) != 0U) {
        uint32_t arm_magic = fw_ver ^ 0x57445431U;
        memcpy(st + 20, &arm_magic, sizeof(arm_magic));
        if (sub_0010e810(wdt_fd, 0x40045706U, st) < 0) {
            return -2;
        }
        uint32_t post_opts = 0;
        memcpy(&post_opts, st + 16, sizeof(post_opts));
        res += (int)(post_opts & 0xffU);
    }
    return res;
}
""",
        extra_deps="""
extern int sub_0010e810(int fd, uint32_t cmd, void *arg);
extern int sub_0010e850(uint32_t opts, uint32_t ver, uint64_t expires);
""",
        mock_impl_c="""
int sub_0010e810(int fd, uint32_t cmd, void *arg) {
    uint8_t *m = (uint8_t *)arg;
    if (!m) return -1;
    uint32_t pt = 0;
    memcpy(&pt, m + 4, sizeof(pt));
    uint32_t opts = (pt * 5U) ^ (uint32_t)m[0] ^ ((cmd >> 16) & 0xffU);
    uint32_t ver = ((uint32_t)m[1] << 8) | (uint32_t)(fd & 0xff) | 0x0100U;
    uint64_t exp = ((uint64_t)(pt + 10U) * 1000000ULL) ^ ((uint64_t)opts << 8);
    memcpy(m + 16, &opts, sizeof(opts));
    memcpy(m + 36, &ver, sizeof(ver));
    memcpy(m + 56, &exp, sizeof(exp));
    __rosetta_trace_record(0xe810U, (uint64_t)(uint32_t)fd, (uint64_t)cmd, (uint64_t)opts);
    return (fd < 0) ? -1 : 0;
}
int sub_0010e850(uint32_t opts, uint32_t ver, uint64_t expires) {
    __rosetta_trace_record(0xe850U, (uint64_t)opts, (uint64_t)ver, expires & 0xffffffffU);
    return (int)((opts * 3U + ver + (uint32_t)(expires & 0x3ffU)) & 0x7fffffffU);
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010e810": "watchdog ioctl updating 92-byte stack struct (+16, +36, +56)",
            "sub_0010e850": "validates watchdog capability bits, firmware version, and expiry",
        },
    ))

    # 2E-4: PTP hardware clock offset sampler over 104-byte stack buffer
    items.append(_entry(
        "fwev_sa_ptp_clk",
        "stack_struct_alias",
        "sample_ptp_clock_adj",
        """
int sample_ptp_clock_adj(int ptp_fd, const uint8_t *req_bytes, int req_len, int adjust_mode) {
    uint8_t st[104];
    memset(st, 0, sizeof(st));
    if (req_bytes && req_len > 0) {
        size_t cp = (req_len < 40) ? (size_t)req_len : 40U;
        memcpy(st, req_bytes, cp);
    }

    int rc = sub_0010e910(ptp_fd, 0xc0683d05U, st);
    if (rc < 0) return -1;

    uint64_t mono_ns = 0;
    uint64_t real_ns = 0;
    uint32_t drift_ppb = 0;
    uint32_t status = 0;
    memcpy(&mono_ns, st + 16, sizeof(mono_ns));
    memcpy(&real_ns, st + 40, sizeof(real_ns));
    memcpy(&drift_ppb, st + 72, sizeof(drift_ppb));
    memcpy(&status, st + 88, sizeof(status));

    uint64_t skew = (real_ns >= mono_ns) ? (real_ns - mono_ns) : (mono_ns - real_ns);
    if ((adjust_mode & 1) != 0) {
        uint32_t corr = drift_ppb ^ (uint32_t)(skew & 0xffffU);
        memcpy(st + 4, &corr, sizeof(corr));
        if (sub_0010e910(ptp_fd, 0x40103d06U, st) < 0) return -2;
        memcpy(&status, st + 88, sizeof(status));
    }
    return sub_0010e950(skew, drift_ppb, status);
}
""",
        extra_deps="""
extern int sub_0010e910(int fd, uint32_t req, void *arg);
extern int sub_0010e950(uint64_t skew_ns, uint32_t drift_ppb, uint32_t status);
""",
        mock_impl_c="""
int sub_0010e910(int fd, uint32_t req, void *arg) {
    uint8_t *p = (uint8_t *)arg;
    if (!p) return -1;
    uint32_t k = (uint32_t)p[0] + ((uint32_t)p[2] << 6) + (uint32_t)(fd & 0x3f);
    uint64_t mono = 1000000ULL + (uint64_t)k * 97ULL;
    uint64_t real = mono + (uint64_t)((req & 0xffU) * 13U + p[1]);
    uint32_t ppb = (k * 17U) & 0x7fffU;
    uint32_t st = ((req >> 16) ^ k) & 0xffU;
    memcpy(p + 16, &mono, sizeof(mono));
    memcpy(p + 40, &real, sizeof(real));
    memcpy(p + 72, &ppb, sizeof(ppb));
    memcpy(p + 88, &st, sizeof(st));
    __rosetta_trace_record(0xe910U, (uint64_t)(uint32_t)fd, (uint64_t)req, (uint64_t)ppb);
    return (fd < 0) ? -1 : 0;
}
int sub_0010e950(uint64_t skew_ns, uint32_t drift_ppb, uint32_t status) {
    __rosetta_trace_record(0xe950U, skew_ns & 0xffffffffU, (uint64_t)drift_ppb, (uint64_t)status);
    return (int)(((uint32_t)(skew_ns & 0xffffU) + drift_ppb + status) & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010e910": "PTP sys-offset ioctl over 104-byte stack struct (+16, +40, +72, +88)",
            "sub_0010e950": "computes clock-adjustment score from skew, drift, and status",
        },
    ))

    return items


def _family2_dev() -> list[dict[str, Any]]:
    return [_entry(
        "fwdev_sa_thermal",
        "stack_struct_alias",
        "query_thermal_trip_pts",
        """
int query_thermal_trip_pts(int tz_fd, const uint8_t *seed_buf, int seed_n, int zone_flag) {
    uint8_t st[96];
    memset(st, 0, sizeof(st));
    if (seed_buf && seed_n > 0) {
        size_t take = (seed_n < 32) ? (size_t)seed_n : 32U;
        memcpy(st, seed_buf, take);
    }

    if (sub_0010ea10(tz_fd, 0xc0605410U, st) < 0) {
        return -1;
    }

    uint32_t temp_mc = 0;
    uint32_t crit_mc = 0;
    uint64_t hyst_mask = 0;
    memcpy(&temp_mc, st + 12, sizeof(temp_mc));
    memcpy(&crit_mc, st + 32, sizeof(crit_mc));
    memcpy(&hyst_mask, st + 64, sizeof(hyst_mask));

    int margin = (crit_mc > temp_mc) ? (int)(crit_mc - temp_mc) : 0;
    if ((zone_flag & 2) != 0) {
        uint32_t lim = crit_mc > 5000U ? (crit_mc - 5000U) : crit_mc;
        memcpy(st + 8, &lim, sizeof(lim));
        if (sub_0010ea10(tz_fd, 0x40085411U, st) < 0) return -2;
        memcpy(&hyst_mask, st + 64, sizeof(hyst_mask));
    }
    return sub_0010ea50((uint32_t)margin, temp_mc, hyst_mask);
}
""",
        is_dev=True,
        extra_deps="""
extern int sub_0010ea10(int fd, uint32_t cmd, void *arg);
extern int sub_0010ea50(uint32_t margin_mc, uint32_t temp_mc, uint64_t hyst_mask);
""",
        mock_impl_c="""
int sub_0010ea10(int fd, uint32_t cmd, void *arg) {
    uint8_t *z = (uint8_t *)arg;
    if (!z) return -1;
    uint32_t b = ((uint32_t)z[0] * 19U) ^ ((uint32_t)z[1] << 4) ^ (uint32_t)(fd & 0x1f);
    uint32_t temp = 35000U + (b & 0x7fffU);
    uint32_t crit = 95000U + ((cmd >> 8) & 0x1fffU);
    uint64_t hyst = ((uint64_t)temp << 16) ^ (uint64_t)crit ^ (uint64_t)z[2];
    memcpy(z + 12, &temp, sizeof(temp));
    memcpy(z + 32, &crit, sizeof(crit));
    memcpy(z + 64, &hyst, sizeof(hyst));
    __rosetta_trace_record(0xea10U, (uint64_t)(uint32_t)fd, (uint64_t)cmd, (uint64_t)temp);
    return (fd < 0) ? -1 : 0;
}
int sub_0010ea50(uint32_t margin_mc, uint32_t temp_mc, uint64_t hyst_mask) {
    __rosetta_trace_record(0xea50U, (uint64_t)margin_mc, (uint64_t)temp_mc, hyst_mask & 0xffffffffU);
    return (int)((margin_mc ^ temp_mc ^ (uint32_t)(hyst_mask & 0xffffU)) & 0x7fffffffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010ea10": "thermal zone ioctl over 96-byte stack struct (+12, +32, +64)",
            "sub_0010ea50": "computes thermal headroom score from margin, temp, and hysteresis",
        },
    )]


# =============================================================================
# Family 3: strided_struct_arrays (4 eval + 1 dev)
# =============================================================================

def _family3_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 3E-1: 16B IOMMU scatter-gather table with reverse unmap in mode 2
    items.append(_entry(
        "fwev_str_iommu16",
        "strided_struct_arrays",
        "unmap_iommu_scatter16",
        """
int unmap_iommu_scatter16(const uint64_t *entries, int n_words, int dom_fd, unsigned int op_mode) {
    if (!entries || n_words < 2) return -1;
    int acc = 0;
    if ((unsigned int)(op_mode - 1U) < 2U) {
        int q = sub_0010eb10(dom_fd, 0x40083b65U, (int)op_mode);
        if (q < 0) return -2;
        acc += q;
    }

    int count = n_words / 2;
    switch (op_mode) {
        case 1U:
            for (int k = 0; k < count; k++) {
                uint64_t iova = entries[(size_t)k * 2U];
                uint64_t bytes = entries[(size_t)k * 2U + 1U];
                acc += sub_0010eb50(iova, bytes, 1);
            }
            break;
        case 2U:
            for (int k = count - 1; k >= 0; k--) {
                uint64_t iova = entries[(size_t)k * 2U];
                uint64_t bytes = entries[(size_t)k * 2U + 1U] & ~0x0fULL;
                acc += sub_0010eb50(iova, bytes, 2);
            }
            break;
        default:
            for (int k = 0; k < count; k++) {
                uint64_t iova = entries[(size_t)k * 2U];
                uint64_t bytes = entries[(size_t)k * 2U + 1U];
                acc += (int)((iova ^ (bytes >> 2)) & 0x7fU);
            }
            break;
    }
    return acc;
}
""",
        extra_deps="""
extern int sub_0010eb10(int dom_fd, uint32_t ioc, int op_mode);
extern int sub_0010eb50(uint64_t iova, uint64_t byte_len, int flush_kind);
""",
        mock_impl_c="""
int sub_0010eb10(int dom_fd, uint32_t ioc, int op_mode) {
    __rosetta_trace_record(0xeb10U, (uint64_t)(uint32_t)dom_fd, (uint64_t)ioc, (uint64_t)(uint32_t)op_mode);
    return (dom_fd < 0) ? -1 : ((dom_fd + op_mode) & 0x1f);
}
int sub_0010eb50(uint64_t iova, uint64_t byte_len, int flush_kind) {
    __rosetta_trace_record(0xeb50U, iova & 0xffffffffU, byte_len & 0xffffffffU, (uint64_t)(uint32_t)flush_kind);
    return (int)(((iova >> 4) ^ byte_len ^ (uint64_t)(uint32_t)flush_kind) & 0xffU);
}
""",
        callee_role_hints={
            "sub_0010eb10": "pauses IOMMU domain (cmd 0x40083b65) for op_mode in [1, 2]",
            "sub_0010eb50": "unmaps 16-byte (iova, byte_len) scatter-gather entry",
        },
    ))

    # 3E-2: 24B NIC RX ring descriptor reaper
    items.append(_entry(
        "fwev_str_nic24",
        "strided_struct_arrays",
        "reap_nic_rx_ring24",
        """
int reap_nic_rx_ring24(const uint64_t *ring, int n_words, int nic_fd, unsigned int ring_op) {
    if (!ring || n_words < 3) return -1;
    int score = 0;
    if ((unsigned int)(ring_op - 1U) < 3U) {
        int halted = sub_0010ec10(nic_fd, 0x401889f1U, (int)ring_op);
        if (halted < 0) return -3;
        score += halted;
    }

    int descs = n_words / 3;
    if ((unsigned int)(ring_op - 1U) < 2U) {
        for (int idx = 0; idx < descs; idx++) {
            size_t off = (size_t)idx * 3U;
            uint64_t dma_addr = ring[off];
            uint64_t pkt_meta = ring[off + 1U];
            uint64_t ctrl_word = ring[off + 2U];
            score += sub_0010ec50(dma_addr, pkt_meta, (uint32_t)(ctrl_word & 0xffffffffU));
        }
    } else if (ring_op == 3U) {
        for (int idx = 0; idx < descs; idx++) {
            size_t off = (size_t)idx * 3U;
            uint64_t dma_addr = ring[off];
            uint64_t pkt_meta = ring[off + 1U];
            uint64_t ctrl_word = ring[off + 2U];
            if ((ctrl_word & 1ULL) == 0ULL) {
                score += (int)(pkt_meta & 0x1fU);
            } else {
                score += sub_0010ec50(dma_addr, pkt_meta ^ 0x3fULL, (uint32_t)(ctrl_word >> 1));
            }
        }
    } else {
        for (int idx = 0; idx < descs; idx++) {
            size_t off = (size_t)idx * 3U;
            score += (int)(((ring[off] ^ ring[off + 1U]) + ring[off + 2U]) & 0x7fU);
        }
    }
    return score;
}
""",
        extra_deps="""
extern int sub_0010ec10(int nic_fd, uint32_t ioc, int ring_op);
extern int sub_0010ec50(uint64_t dma_addr, uint64_t pkt_meta, uint32_t ctrl_lo);
""",
        mock_impl_c="""
int sub_0010ec10(int nic_fd, uint32_t ioc, int ring_op) {
    __rosetta_trace_record(0xec10U, (uint64_t)(uint32_t)nic_fd, (uint64_t)ioc, (uint64_t)(uint32_t)ring_op);
    return (nic_fd < 0) ? -1 : ((nic_fd * 3 + ring_op) & 0x3f);
}
int sub_0010ec50(uint64_t dma_addr, uint64_t pkt_meta, uint32_t ctrl_lo) {
    __rosetta_trace_record(0xec50U, dma_addr & 0xffffffffU, pkt_meta & 0xffffffffU, (uint64_t)ctrl_lo);
    return (int)((dma_addr + pkt_meta + ctrl_lo) & 0xffU);
}
""",
        callee_role_hints={
            "sub_0010ec10": "quiesces NIC RX ring (cmd 0x401889f1) when ring_op in [1, 3]",
            "sub_0010ec50": "reaps 24-byte NIC RX descriptor (dma_addr, pkt_meta, ctrl_lo)",
        },
    ))

    # 3E-3: 32B NVMe completion queue slot retirement
    items.append(_entry(
        "fwev_str_nvme32",
        "strided_struct_arrays",
        "retire_nvme_cq32",
        """
int retire_nvme_cq32(const uint64_t *slots, int n_words, int ctrl_fd, unsigned int drain_mode) {
    if (!slots || n_words < 4) return -1;
    int total = 0;
    if ((unsigned int)(drain_mode - 2U) < 2U) {
        int s = sub_0010ed10(ctrl_fd, 0x40204e48U, (int)drain_mode);
        if (s < 0) return -4;
        total += s;
    }

    int n_cq = n_words / 4;
    for (int i = 0; i < n_cq; i++) {
        size_t pos = (size_t)i * 4U;
        uint64_t cid = slots[pos];
        uint64_t prp1 = slots[pos + 1U];
        uint64_t prp2 = slots[pos + 2U];
        uint64_t cqe = slots[pos + 3U];
        if (drain_mode == 2U) {
            total += sub_0010ed50(cid, prp1 ^ prp2, (uint32_t)(cqe & 0xffffU));
        } else if (drain_mode == 3U) {
            total += sub_0010ed50(cid, prp1 + prp2, (uint32_t)((cqe >> 16) & 0xffffU));
        } else {
            total += (int)((cid ^ prp1 ^ prp2 ^ cqe) & 0xffU);
        }
    }
    return total;
}
""",
        extra_deps="""
extern int sub_0010ed10(int ctrl_fd, uint32_t req, int drain_mode);
extern int sub_0010ed50(uint64_t cmd_id, uint64_t prp_mix, uint32_t status16);
""",
        mock_impl_c="""
int sub_0010ed10(int ctrl_fd, uint32_t req, int drain_mode) {
    __rosetta_trace_record(0xed10U, (uint64_t)(uint32_t)ctrl_fd, (uint64_t)req, (uint64_t)(uint32_t)drain_mode);
    return (ctrl_fd < 0) ? -1 : ((ctrl_fd ^ drain_mode) & 0x1f);
}
int sub_0010ed50(uint64_t cmd_id, uint64_t prp_mix, uint32_t status16) {
    __rosetta_trace_record(0xed50U, cmd_id & 0xffffffffU, prp_mix & 0xffffffffU, (uint64_t)status16);
    return (int)(((cmd_id ^ prp_mix) + status16) & 0x1ffU);
}
""",
        callee_role_hints={
            "sub_0010ed10": "drains NVMe CQ (cmd 0x40204e48) when drain_mode in [2, 3]",
            "sub_0010ed50": "retires 32-byte NVMe completion entry",
        },
    ))

    # 3E-4: Byte-addressed 24-byte codec descriptor table
    items.append(_entry(
        "fwev_str_codec_raw24",
        "strided_struct_arrays",
        "sweep_codec_bufs_raw24",
        """
int sweep_codec_bufs_raw24(const uint8_t *raw_tbl, int raw_bytes, int vdec_fd, unsigned int policy) {
    if (!raw_tbl || raw_bytes < 24) return -1;
    int accum = 0;
    if ((unsigned int)(policy - 1U) < 2U) {
        int rc = sub_0010ee10(vdec_fd, 0x40185690U, (int)policy);
        if (rc < 0) return -2;
        accum += rc;
    }

    int pos = 0;
    while (pos + 24 <= raw_bytes) {
        uint64_t addr = 0;
        uint64_t span = 0;
        uint32_t tag = 0;
        uint32_t flg = 0;
        memcpy(&addr, raw_tbl + pos, sizeof(addr));
        memcpy(&span, raw_tbl + pos + 8, sizeof(span));
        memcpy(&tag, raw_tbl + pos + 16, sizeof(tag));
        memcpy(&flg, raw_tbl + pos + 20, sizeof(flg));
        if ((unsigned int)(policy - 1U) < 2U) {
            accum += sub_0010ee50(addr, span, tag ^ (flg & 0xffU));
        } else {
            accum += (int)((addr + span + tag + flg) & 0xffU);
        }
        pos += 24;
    }
    return accum;
}
""",
        extra_deps="""
extern int sub_0010ee10(int vdec_fd, uint32_t cmd, int policy);
extern int sub_0010ee50(uint64_t addr, uint64_t span, uint32_t tag_mix);
""",
        mock_impl_c="""
int sub_0010ee10(int vdec_fd, uint32_t cmd, int policy) {
    __rosetta_trace_record(0xee10U, (uint64_t)(uint32_t)vdec_fd, (uint64_t)cmd, (uint64_t)(uint32_t)policy);
    return (vdec_fd < 0) ? -1 : ((vdec_fd + policy * 5) & 0x3f);
}
int sub_0010ee50(uint64_t addr, uint64_t span, uint32_t tag_mix) {
    __rosetta_trace_record(0xee50U, addr & 0xffffffffU, span & 0xffffffffU, (uint64_t)tag_mix);
    return (int)(((addr ^ span) + tag_mix) & 0xffU);
}
""",
        callee_role_hints={
            "sub_0010ee10": "stops video decoder queue (cmd 0x40185690) when policy in [1, 2]",
            "sub_0010ee50": "releases 24-byte codec buffer descriptor (addr, span, tag_mix)",
        },
    ))

    return items


def _family3_dev() -> list[dict[str, Any]]:
    return [_entry(
        "fwdev_str_pcm16",
        "strided_struct_arrays",
        "quiesce_audio_dma16",
        """
int quiesce_audio_dma16(const uint64_t *descs, int n_words, int pcm_fd, unsigned int state_cmd) {
    if (!descs || n_words < 2) return -1;
    int sum = 0;
    if ((unsigned int)(state_cmd - 1U) < 2U) {
        int r = sub_0010ef10(pcm_fd, 0x40044140U, (int)state_cmd);
        if (r < 0) return -2;
        sum += r;
    }

    int periods = n_words / 2;
    for (int p = 0; p < periods; p++) {
        uint64_t buf_id = descs[(size_t)p * 2U];
        uint64_t period_sz = descs[(size_t)p * 2U + 1U];
        if (period_sz == 0ULL) continue;
        if (state_cmd == 1U) {
            sum += sub_0010ef50(buf_id, period_sz, 1);
        } else if (state_cmd == 2U) {
            sum += sub_0010ef50(buf_id, period_sz >> 1, 2);
        } else {
            sum += (int)((buf_id ^ period_sz) & 0x7fU);
        }
    }
    return sum;
}
""",
        is_dev=True,
        extra_deps="""
extern int sub_0010ef10(int pcm_fd, uint32_t req, int state_cmd);
extern int sub_0010ef50(uint64_t buf_id, uint64_t period_sz, int mode);
""",
        mock_impl_c="""
int sub_0010ef10(int pcm_fd, uint32_t req, int state_cmd) {
    __rosetta_trace_record(0xef10U, (uint64_t)(uint32_t)pcm_fd, (uint64_t)req, (uint64_t)(uint32_t)state_cmd);
    return (pcm_fd < 0) ? -1 : ((pcm_fd * 2 + state_cmd) & 0x1f);
}
int sub_0010ef50(uint64_t buf_id, uint64_t period_sz, int mode) {
    __rosetta_trace_record(0xef50U, buf_id & 0xffffffffU, period_sz & 0xffffffffU, (uint64_t)(uint32_t)mode);
    return (int)(((buf_id + period_sz) ^ (uint64_t)(uint32_t)mode) & 0xffU);
}
""",
        callee_role_hints={
            "sub_0010ef10": "stops ALSA PCM stream (cmd 0x40044140) when state_cmd in [1, 2]",
            "sub_0010ef50": "releases 16-byte audio DMA period descriptor",
        },
    )]


# =============================================================================
# Family 4: ptr_scaling_parsers (4 eval + 1 dev)
# =============================================================================

def _family4_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 4E-1: FlexRay slot word comparator using int* + 1 (byte +4) scaling
    items.append(_entry(
        "fwev_ptr_flexray",
        "ptr_scaling_parsers",
        "audit_flexray_slot_words",
        """
int audit_flexray_slot_words(const int *ref_slot, const int *obs_slot, int word_cnt, uint32_t cycle_mask) {
    if (!ref_slot || !obs_slot || word_cnt < 3) return -1;
    uint32_t ref_id = (uint32_t)(*ref_slot) & (cycle_mask | 0xffU);
    uint32_t obs_id = (uint32_t)(*obs_slot) & (cycle_mask | 0xffU);

    uint8_t ref_len = *(const uint8_t *)(ref_slot + 1);
    uint8_t obs_len = *(const uint8_t *)(obs_slot + 1);
    uint8_t obs_chan = *((const uint8_t *)(obs_slot + 1) + 1);
    uint8_t obs_cycle = *((const uint8_t *)(obs_slot + 1) + 2);

    int avail = (word_cnt - 2) * 4;
    int span = (int)(obs_len < ref_len ? obs_len : ref_len);
    if (span > 24) span = 24;
    if (span > avail) span = avail;

    const uint8_t *rp = (const uint8_t *)(ref_slot + 2);
    const uint8_t *op = (const uint8_t *)(obs_slot + 2);
    uint32_t delta_sum = (ref_id == obs_id) ? 0U : 0x1000U;
    for (int k = 0; k < span; k++) {
        uint8_t diff = (uint8_t)(rp[k] ^ op[k]);
        delta_sum += (uint32_t)diff * (uint32_t)(k + 1);
    }
    return (int)((delta_sum + ((uint32_t)obs_chan << 4) + (uint32_t)obs_cycle) & 0x7fffffffU);
}
""",
        tags=["ptr_scaling_parsers", "flexray", "firmware_v9_heldout"],
    ))

    # 4E-2: Ethernet timestamp header comparator with int* + 1 byte & halfword scaling
    items.append(_entry(
        "fwev_ptr_eth_ts",
        "ptr_scaling_parsers",
        "verify_eth_ts_header",
        """
int verify_eth_ts_header(const int *tx_hdr, const int *rx_hdr, int n_ints, unsigned int seq_delta) {
    if (!tx_hdr || !rx_hdr || n_ints < 3) return -1;
    uint32_t tx_seq = (uint32_t)(*tx_hdr);
    uint32_t rx_seq = (uint32_t)(*rx_hdr);
    uint32_t seq_err = (rx_seq - tx_seq) ^ seq_delta;

    uint8_t tx_ver = *(const uint8_t *)(tx_hdr + 1);
    uint8_t rx_ver = *(const uint8_t *)(rx_hdr + 1);
    uint8_t rx_pri = *((const uint8_t *)(rx_hdr + 1) + 1);
    uint16_t rx_port = 0;
    memcpy(&rx_port, (const uint8_t *)(rx_hdr + 1) + 2, sizeof(rx_port));

    int pay_cap = (n_ints - 2) * 4;
    int check_n = (int)(rx_ver & 0x1fU);
    if (check_n > pay_cap) check_n = pay_cap;

    const uint8_t *tpay = (const uint8_t *)(tx_hdr + 2);
    const uint8_t *rpay = (const uint8_t *)(rx_hdr + 2);
    uint32_t syn = (tx_ver == rx_ver) ? 0U : 0x400U;
    for (int i = 0; i < check_n; i++) {
        syn = ((syn << 2) ^ (uint32_t)(tpay[i] + rpay[i])) & 0x0fffffffU;
    }
    return (int)((syn ^ (seq_err & 0xffffU) ^ ((uint32_t)rx_pri << 8) ^ (uint32_t)rx_port) & 0x7fffffffU);
}
""",
        tags=["ptr_scaling_parsers", "eth_ts", "firmware_v9_heldout"],
    ))

    # 4E-3: 64-byte keyblock stack-buffer Feistel-like dump
    items.append(_entry(
        "fwev_ptr_keyblk64",
        "ptr_scaling_parsers",
        "fingerprint_keyblock_64b",
        """
int fingerprint_keyblock_64b(const uint32_t *src_words, int n_u32, uint8_t *dst_blk, int dst_len) {
    if (!src_words || !dst_blk || n_u32 <= 0 || dst_len < 64) return -1;
    uint8_t kblk[64];
    memset(kblk, 0, sizeof(kblk));
    int nbytes = n_u32 * 4;
    if (nbytes > 64) nbytes = 64;
    memcpy(kblk, src_words, (size_t)nbytes);

    int hi_cnt = 0;
    uint32_t h = 0x243f6a88U;
    for (int i = 0; i < 64; i++) {
        uint8_t cur = kblk[i];
        uint8_t nbr = kblk[(i + 17) & 63];
        uint8_t mixed = (uint8_t)((cur ^ (nbr >> 1)) + (uint8_t)(i * 5 + 3));
        dst_blk[i] = mixed;
        if ((cur & 0x80U) != 0U) hi_cnt++;
        h = (h * 33U) ^ (uint32_t)mixed;
    }
    return (int)((h + (uint32_t)(hi_cnt << 6) + (uint32_t)kblk[0x19] + (uint32_t)kblk[0x37]) & 0x7fffffffU);
}
""",
        stack_protector=True,
        tags=["ptr_scaling_parsers", "stack_dump64", "firmware_v9_heldout"],
    ))

    # 4E-4: sscanf field writeback into 64-byte CAN timing register map
    items.append(_entry(
        "fwev_ptr_can_sscanf",
        "ptr_scaling_parsers",
        "parse_can_timing_spec",
        """
int parse_can_timing_spec(const char *cfg_line, uint8_t *reg_map, int map_sz) {
    if (!cfg_line || !reg_map || map_sz < 64) return -1;
    memset(reg_map, 0, 64U);
    unsigned int a = 0, b = 0, c = 0, d = 0;
    int got = sscanf(cfg_line, "%u,%u,%x,%x", &a, &b, &c, &d);
    if (got < 2) {
        got = sscanf(cfg_line, "%x %x %x %x", &a, &b, &c, &d);
    }
    if (got < 2) return -2;

    reg_map[0] = (uint8_t)(a & 0xffU);
    reg_map[1] = (uint8_t)(b & 0xffU);
    reg_map[2] = (uint8_t)(c & 0xffU);
    reg_map[3] = (uint8_t)(d & 0xffU);
    reg_map[0x1c] = (uint8_t)((a ^ c) & 0x7fU);
    reg_map[0x2e] = (uint8_t)((b + d) & 0xffU);
    reg_map[0x3f] = (uint8_t)(got & 0x0f);

    uint32_t cksum = 0;
    for (int i = 0; i < 64; i++) {
        cksum = ((cksum << 1) | (cksum >> 31)) ^ (uint32_t)reg_map[i];
    }
    return (int)(cksum & 0x7fffffffU);
}
""",
        stack_protector=True,
        tags=["ptr_scaling_parsers", "sscanf_wb", "firmware_v9_heldout"],
    ))

    return items


def _family4_dev() -> list[dict[str, Any]]:
    return [_entry(
        "fwdev_ptr_spi_sscanf",
        "ptr_scaling_parsers",
        "decode_spi_timing_wb",
        """
int decode_spi_timing_wb(const char *line, uint8_t *out_regs, int out_sz) {
    if (!line || !out_regs || out_sz < 64) return -1;
    memset(out_regs, 0, 64U);
    unsigned int r0 = 0, r1 = 0, r2 = 0, r3 = 0;
    int cnt = sscanf(line, "%x %x %x %x", &r0, &r1, &r2, &r3);
    if (cnt < 2) {
        cnt = sscanf(line, "%u:%u:%u", &r0, &r1, &r2);
    }
    if (cnt < 2) return -2;

    out_regs[0] = (uint8_t)(r0 & 0xffU);
    out_regs[1] = (uint8_t)(r1 & 0xffU);
    out_regs[2] = (uint8_t)(r2 & 0xffU);
    out_regs[3] = (uint8_t)(r3 & 0xffU);
    out_regs[0x14] = (uint8_t)((r0 + r1) & 0xffU);
    out_regs[0x2c] = (uint8_t)((r2 ^ r3) & 0xffU);
    out_regs[0x3b] = (uint8_t)cnt;

    int acc = 0;
    for (int i = 0; i < 64; i++) {
        acc += (int)out_regs[i] * ((i & 3) + 1);
    }
    return acc;
}
""",
        is_dev=True,
        stack_protector=True,
        tags=["ptr_scaling_parsers", "sscanf_wb", "firmware_v9_heldout"],
    )]


# =============================================================================
# Family 5: vla_alloca_stack (3 eval + 1 dev)
# =============================================================================

def _family5_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 5E-1: 3-segment sysfs path builder with __builtin_alloca + optional uppercasing
    items.append(_entry(
        "fwev_vla_sysfs_attr",
        "vla_alloca_stack",
        "assemble_sysfs_attr_path",
        """
int assemble_sysfs_attr_path(const char *subsys, const char *dev_id, const char *attr, int uppercase_attr) {
    if (!subsys || !dev_id || !attr) return -1;
    size_t l0 = strlen(subsys);
    size_t l1 = strlen(dev_id);
    size_t l2 = strlen(attr);
    size_t need = l0 + l1 + l2 + 4U;
    if (need > 16384U) return -2;

    char *buf = (char *)__builtin_alloca(need);
    size_t p = 0;
    memcpy(buf + p, subsys, l0);
    p += l0;
    buf[p++] = '/';
    memcpy(buf + p, dev_id, l1);
    p += l1;
    buf[p++] = '/';
    for (size_t i = 0; i < l2; i++) {
        char c = attr[i];
        if ((uppercase_attr & 1) != 0 && c >= 'a' && c <= 'z') {
            c = (char)(c - 'a' + 'A');
        }
        buf[p++] = c;
    }
    buf[p] = '\\0';
    int tag = sub_0010f010(buf, p);
    return tag + (int)p;
}
""",
        extra_deps="extern int sub_0010f010(const char *path_str, size_t path_len);",
        mock_impl_c="""
int sub_0010f010(const char *path_str, size_t path_len) {
    uint32_t h = 5381U;
    if (path_str) {
        for (size_t i = 0; i < path_len && path_str[i] != '\\0'; i++) {
            h = ((h << 5) + h) ^ (uint8_t)path_str[i];
        }
    }
    __rosetta_trace_record(0xf010U, (uint64_t)path_len, (uint64_t)h, 0U);
    return (int)(h & 0x7fffU);
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010f010": "commits/hashes constructed sysfs attribute path"},
    ))

    # 5E-2: C99 VLA structured "[ns]key=val\n" record builder
    items.append(_entry(
        "fwev_vla_env_rec",
        "vla_alloca_stack",
        "pack_env_kv_record",
        """
int pack_env_kv_record(const char *ns_str, const char *key_str, const char *val_str) {
    if (!ns_str || !key_str || !val_str) return -1;
    size_t n0 = strlen(ns_str);
    size_t n1 = strlen(key_str);
    size_t n2 = strlen(val_str);
    size_t need = n0 + n1 + n2 + 6U;
    if (need > 16384U) return -2;

    char rec[need];
    size_t pos = 0;
    rec[pos++] = '[';
    memcpy(rec + pos, ns_str, n0);
    pos += n0;
    rec[pos++] = ']';
    memcpy(rec + pos, key_str, n1);
    pos += n1;
    rec[pos++] = '=';
    memcpy(rec + pos, val_str, n2);
    pos += n2;
    rec[pos++] = '\\n';
    rec[pos] = '\\0';

    int rc = sub_0010f050(rec, pos, (int)(n0 + n1));
    return rc ^ (int)(n2 & 0xffU);
}
""",
        extra_deps="extern int sub_0010f050(const char *record, size_t rec_len, int hdr_len);",
        mock_impl_c="""
int sub_0010f050(const char *record, size_t rec_len, int hdr_len) {
    uint32_t s = (uint32_t)hdr_len * 131U;
    if (record) {
        for (size_t i = 0; i < rec_len; i++) {
            s = (s * 17U) ^ (uint8_t)record[i];
        }
    }
    __rosetta_trace_record(0xf050U, (uint64_t)rec_len, (uint64_t)(uint32_t)hdr_len, (uint64_t)(s & 0xffffU));
    return (int)(s & 0x7fffU);
}
""",
        stack_protector=False,
        callee_role_hints={"sub_0010f050": "ingests formatted '[ns]key=val\\n' record into env ring"},
    ))

    # 5E-3: Dynamic alloca log-entry escaper
    items.append(_entry(
        "fwev_vla_log_esc",
        "vla_alloca_stack",
        "escape_and_emit_log_entry",
        """
int escape_and_emit_log_entry(const char *tag, const char *msg, int flags) {
    if (!tag || !msg) return -1;
    size_t tlen = strlen(tag);
    size_t mlen = strlen(msg);
    if (tlen > 4096U || mlen > 4096U) return -2;
    size_t need = tlen + mlen * 2U + 8U;
    if (need > 16384U) return -2;

    char *out = (char *)__builtin_alloca(need);
    size_t w = 0;
    memcpy(out, tag, tlen);
    w += tlen;
    out[w++] = ':';
    out[w++] = ' ';

    int esc_cnt = 0;
    for (size_t i = 0; i < mlen; i++) {
        char ch = msg[i];
        if (ch == '\\n' || ch == '\\r' || ch == '\\t') {
            out[w++] = '\\\\';
            out[w++] = (ch == '\\n') ? 'n' : ((ch == '\\t') ? 't' : 'r');
            esc_cnt++;
        } else if ((flags & 1) != 0 && ch == ' ') {
            out[w++] = '_';
            esc_cnt++;
        } else {
            out[w++] = ch;
        }
    }
    out[w] = '\\0';
    return sub_0010f090(out, w, esc_cnt);
}
""",
        extra_deps="extern int sub_0010f090(const char *line, size_t len, int escaped_count);",
        mock_impl_c="""
int sub_0010f090(const char *line, size_t len, int escaped_count) {
    uint32_t h = 0x9e3779b9U ^ (uint32_t)escaped_count;
    if (line) {
        for (size_t i = 0; i < len && line[i] != '\\0'; i++) {
            h = (h * 33U) + (uint8_t)line[i];
        }
    }
    __rosetta_trace_record(0xf090U, (uint64_t)len, (uint64_t)(uint32_t)escaped_count, (uint64_t)(h & 0xffffU));
    return (int)(h & 0x7fffU);
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010f090": "emits escaped log line with length and escape counter"},
    ))

    return items


def _family5_dev() -> list[dict[str, Any]]:
    return [_entry(
        "fwdev_vla_devpath",
        "vla_alloca_stack",
        "collapse_devpath_vla",
        """
int collapse_devpath_vla(const char *prefix, const char *rel_path) {
    if (!prefix || !rel_path) return -1;
    size_t pl = strlen(prefix);
    size_t rl = strlen(rel_path);
    size_t need = pl + rl + 3U;
    if (need > 16384U) return -2;

    char norm[need];
    size_t dst = 0;
    for (size_t i = 0; i < pl; i++) {
        if (prefix[i] == '/' && dst > 0 && norm[dst - 1] == '/') continue;
        norm[dst++] = prefix[i];
    }
    if (dst == 0 || norm[dst - 1] != '/') {
        norm[dst++] = '/';
    }
    for (size_t j = 0; j < rl; j++) {
        if (rel_path[j] == '/' && norm[dst - 1] == '/') continue;
        norm[dst++] = rel_path[j];
    }
    norm[dst] = '\\0';
    return sub_0010f0d0(norm, dst) + (int)dst;
}
""",
        is_dev=True,
        extra_deps="extern int sub_0010f0d0(const char *canon_path, size_t len);",
        mock_impl_c="""
int sub_0010f0d0(const char *canon_path, size_t len) {
    uint32_t acc = 2166136261U;
    if (canon_path) {
        for (size_t i = 0; i < len && canon_path[i] != '\\0'; i++) {
            acc = (acc ^ (uint8_t)canon_path[i]) * 16777619U;
        }
    }
    __rosetta_trace_record(0xf0d0U, (uint64_t)len, (uint64_t)acc, 0U);
    return (int)(acc & 0x7fffU);
}
""",
        stack_protector=True,
        callee_role_hints={"sub_0010f0d0": "looks up canonicalized device path"},
    )]


# =============================================================================
# Family 6: goto_cfg_and_boundaries (3 eval + 2 dev)
# =============================================================================

def _family6_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 6E-1: Unaligned prefix + 8B word loop (memcpy) + 1..7B tail via goto
    items.append(_entry(
        "fwev_gt_sram_crc8",
        "goto_cfg_and_boundaries",
        "copy_and_crc_sram_window",
        """
int copy_and_crc_sram_window(const uint8_t *sram, int sram_len, int skip_off, uint8_t *out, int out_len) {
    if (!sram || !out || sram_len <= 0 || out_len <= 0) return -1;
    int base = (skip_off > 0 && skip_off < sram_len) ? skip_off : 0;
    int rem = sram_len - base;
    if (rem > out_len) rem = out_len;

    const uint8_t *rd = sram + base;
    uint8_t *wr = out;
    uint32_t crc = 0x1d0fU;

    if (((uintptr_t)rd & 7U) == 0U) goto bulk_u64;
    while (rem > 0 && (((uintptr_t)rd & 7U) != 0U)) {
        uint8_t b = *rd++;
        *wr++ = (uint8_t)(b ^ 0x3aU);
        crc = ((crc << 1) ^ (uint32_t)b) & 0xffffU;
        rem--;
    }
    if (rem < 8) goto tail_bytes;

bulk_u64:
    while (rem >= 8) {
        uint64_t lane = 0;
        memcpy(&lane, rd, 8U);
        uint64_t scrambled = lane ^ 0x3a3a3a3a3a3a3a3aULL;
        memcpy(wr, &scrambled, 8U);
        uint32_t lo = (uint32_t)(lane & 0xffffffffU);
        uint32_t hi = (uint32_t)(lane >> 32);
        crc = (crc + (lo & 0xffU) + (hi & 0xffU) + ((lo >> 8) & 0xffU)) & 0xffffU;
        rd += 8;
        wr += 8;
        rem -= 8;
    }

tail_bytes:
    while (rem > 0) {
        uint8_t b = *rd++;
        *wr++ = (uint8_t)(b ^ 0x3aU);
        crc = ((crc << 1) ^ (uint32_t)b) & 0xffffU;
        rem--;
    }

    return (int)crc + (int)(wr - out) * 17;
}
""",
        tags=["goto_cfg_and_boundaries", "aligned8_goto", "firmware_v9_heldout"],
    ))

    # 6E-2: LIN hex decoder tracking exact decoded_bytes vs cap_bytes on early break
    items.append(_entry(
        "fwev_gt_lin_hex",
        "goto_cfg_and_boundaries",
        "unpack_lin_hex_payload",
        """
static int _nibble_val(char ch) {
    if (ch >= '0' && ch <= '9') return (int)(ch - '0');
    if (ch >= 'a' && ch <= 'f') return (int)(ch - 'a' + 10);
    if (ch >= 'A' && ch <= 'F') return (int)(ch - 'A' + 10);
    return -1;
}

int unpack_lin_hex_payload(const char *ascii_hex, int extended_flag, uint8_t *dst_pkt, int dst_sz) {
    if (!ascii_hex || !dst_pkt || dst_sz < 12) return -1;
    int zero_n = (dst_sz < 40) ? dst_sz : 40;
    memset(dst_pkt, 0, (size_t)zero_n);

    int cap_bytes = (extended_flag & 1) ? 24 : 8;
    if (cap_bytes > dst_sz - 4) cap_bytes = dst_sz - 4;

    int pos = 0;
    int decoded = 0;
    int last_valid = 0;
    while (ascii_hex[pos] != '\\0') {
        char c = ascii_hex[pos];
        if (c == ' ' || c == ':' || c == '-') {
            pos++;
            continue;
        }
        if (c == '0' && (ascii_hex[pos + 1] == 'x' || ascii_hex[pos + 1] == 'X')) {
            pos += 2;
            continue;
        }
        int hi = _nibble_val(ascii_hex[pos]);
        if (hi < 0 || ascii_hex[pos + 1] == '\\0') break;
        int lo = _nibble_val(ascii_hex[pos + 1]);
        if (lo < 0) break;

        dst_pkt[4 + decoded] = (uint8_t)((hi << 4) | lo);
        pos += 2;
        decoded++;
        last_valid = decoded;
        if (decoded >= cap_bytes) break;
    }

    dst_pkt[2] = (uint8_t)last_valid;
    uint32_t csum = (uint32_t)last_valid * 29U;
    for (int i = 0; i < last_valid; i++) {
        csum += (uint32_t)dst_pkt[4 + i];
        if (csum >= 256U) csum = (csum & 0xffU) + 1U;
    }
    dst_pkt[3] = (uint8_t)(~csum & 0xffU);
    return (int)dst_pkt[3] + last_valid * 31;
}
""",
        tags=["goto_cfg_and_boundaries", "hex_last_count", "firmware_v9_heldout"],
    ))

    # 6E-3: 4-stage camera pipeline bringup with multi-label goto resource unwind
    items.append(_entry(
        "fwev_gt_cam_unwind",
        "goto_cfg_and_boundaries",
        "bringup_camera_pipeline",
        """
int bringup_camera_pipeline(int sensor_id, int fault_bits, int lane_cfg) {
    int h_sen = -1;
    int h_csi = -1;
    int h_isp = -1;
    int h_dma = -1;
    int status = 0;

    h_sen = sub_0010f110(0, sensor_id, fault_bits);
    if (h_sen < 0) {
        status = -10;
        goto exit_done;
    }
    h_csi = sub_0010f110(1, sensor_id + (lane_cfg & 3), fault_bits);
    if (h_csi < 0) {
        status = -11;
        goto err_sensor;
    }
    h_isp = sub_0010f110(2, sensor_id + 4, fault_bits);
    if (h_isp < 0) {
        status = -12;
        goto err_csi;
    }
    h_dma = sub_0010f110(3, sensor_id + 8, fault_bits);
    if (h_dma < 0) {
        status = -13;
        goto err_isp;
    }

    status = (h_sen * 3 + h_csi * 5 + h_isp * 7 + h_dma * 11) ^ (lane_cfg & 0x7f);
    if (status < 0) status = -status;

    sub_0010f150(3, h_dma);
err_isp:
    sub_0010f150(2, h_isp);
err_csi:
    sub_0010f150(1, h_csi);
err_sensor:
    sub_0010f150(0, h_sen);
exit_done:
    return status;
}
""",
        extra_deps="""
extern int sub_0010f110(int stage, int dev_idx, int fault_mask);
extern void sub_0010f150(int stage, int handle);
""",
        mock_impl_c="""
int sub_0010f110(int stage, int dev_idx, int fault_mask) {
    __rosetta_trace_record(0xf110U, (uint64_t)(uint32_t)stage, (uint64_t)(uint32_t)dev_idx, (uint64_t)(uint32_t)fault_mask);
    if ((fault_mask & (1 << (stage & 3))) != 0) return -1;
    return (stage + 1) * 16 + (dev_idx & 0xf) + 1;
}
void sub_0010f150(int stage, int handle) {
    __rosetta_trace_record(0xf150U, (uint64_t)(uint32_t)stage, (uint64_t)(uint32_t)handle, 0U);
}
""",
        callee_role_hints={
            "sub_0010f110": "acquires camera pipeline resource for stage 0..3",
            "sub_0010f150": "releases camera pipeline resource during goto unwind",
        },
    ))

    return items


def _family6_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 6D-1: Aligned 8-byte MMIO invert+bias blit with goto tail
    items.append(_entry(
        "fwdev_gt_mmio_inv8",
        "goto_cfg_and_boundaries",
        "blt_mmio_invert_aligned",
        """
int blt_mmio_invert_aligned(const uint8_t *in_mem, int in_sz, int bias, uint8_t *dst_mem, int dst_sz) {
    if (!in_mem || !dst_mem || in_sz <= 0 || dst_sz <= 0) return -1;
    int total = (in_sz < dst_sz) ? in_sz : dst_sz;
    int left = total;
    const uint8_t *sp = in_mem;
    uint8_t *dp = dst_mem;
    uint8_t b_adj = (uint8_t)(bias & 0xff);
    uint32_t tally = 0;

    if (((uintptr_t)sp & 7U) == 0U) goto phase_words;
    while (left > 0 && (((uintptr_t)sp & 7U) != 0U)) {
        uint8_t v = (uint8_t)(~(*sp++) + b_adj);
        *dp++ = v;
        tally += v;
        left--;
    }
    if (left < 8) goto phase_rem;

phase_words:
    while (left >= 8) {
        uint64_t w = 0;
        memcpy(&w, sp, 8U);
        w = ~w;
        memcpy(dp, &w, 8U);
        tally += (uint32_t)(w & 0xffU) + (uint32_t)((w >> 24) & 0xffU) + (uint32_t)(w >> 56);
        sp += 8;
        dp += 8;
        left -= 8;
    }

phase_rem:
    while (left > 0) {
        uint8_t v = (uint8_t)(~(*sp++) + b_adj);
        *dp++ = v;
        tally += v;
        left--;
    }
    return (int)(tally & 0x7fffffffU) + total;
}
""",
        is_dev=True,
        tags=["goto_cfg_and_boundaries", "aligned8_goto", "firmware_v9_heldout"],
    ))

    # 6D-2: S-record hex line decoder combining early-break count + goto finish/error
    items.append(_entry(
        "fwdev_gt_srec_hex",
        "goto_cfg_and_boundaries",
        "parse_srec_hex_line",
        """
static int _hex_digit_srec(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

int parse_srec_hex_line(const char *text, int max_limit, uint8_t *buf, int buf_cap) {
    if (!text || !buf || buf_cap < 8) return -1;
    int lim = (max_limit > 0 && max_limit < buf_cap - 2) ? max_limit : (buf_cap - 2);
    if (lim > 32) lim = 32;

    int i = 0;
    int n_out = 0;
    int err = 0;
    if (text[0] == 'S' && text[1] >= '0' && text[1] <= '9') {
        i = 2;
    }

    while (text[i] != '\\0') {
        if (text[i] == ' ' || text[i] == '\\t') {
            i++;
            continue;
        }
        if (text[i] == '\\n' || text[i] == '\\r') goto finish_line;
        int h = _hex_digit_srec(text[i]);
        if (h < 0 || text[i + 1] == '\\0') {
            err = 1;
            goto bad_syntax;
        }
        int l = _hex_digit_srec(text[i + 1]);
        if (l < 0) {
            err = 2;
            goto bad_syntax;
        }
        buf[2 + n_out] = (uint8_t)((h << 4) | l);
        n_out++;
        i += 2;
        if (n_out >= lim) goto finish_line;
    }

bad_syntax:
    buf[1] = (uint8_t)err;
finish_line:
    buf[0] = (uint8_t)n_out;
    int sum = (int)buf[0] * 13 + (int)buf[1] * 7;
    for (int k = 0; k < n_out; k++) {
        sum += (int)buf[2 + k];
    }
    return sum;
}
""",
        is_dev=True,
        tags=["goto_cfg_and_boundaries", "hex_goto", "firmware_v9_heldout"],
    ))

    return items


# =============================================================================
# Family 7: large_firmware_handlers (4 eval + 2 dev)
# =============================================================================

def _family7_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 7E-1: Firmware Image / ELF-like Section Header Verifier (~155 lines)
    items.append(_entry(
        "fwev_lg_elf_sec",
        "large_firmware_handlers",
        "verify_fw_image_sections",
        """
int verify_fw_image_sections(int dev_fd, const uint8_t *img, int img_len, uint8_t *report, int rep_cap) {
    if (!img || !report || img_len < 12 || rep_cap < 40) return -1;
    memset(report, 0, (size_t)(rep_cap < 64 ? rep_cap : 64));

    uint8_t mpu_req[96];
    memset(mpu_req, 0, sizeof(mpu_req));
    uint8_t img_ver = img[0] & 0x0fU;
    int n_secs = (int)(img[1] & 0x07U) + 1;
    uint32_t hdr_magic = ((uint32_t)img[2] << 24) | ((uint32_t)img[3] << 16) |
                         ((uint32_t)img[4] << 8) | (uint32_t)img[5];
    uint16_t entry_off = (uint16_t)((uint16_t)img[6] << 8) | (uint16_t)img[7];
    uint32_t hdr_flags = ((uint32_t)img[8] << 8) | (uint32_t)img[9];
    uint32_t span_lo[12];
    uint32_t span_hi[12];
    uint8_t sec_perm[12];
    memset(span_lo, 0, sizeof(span_lo));
    memset(span_hi, 0, sizeof(span_hi));
    memset(sec_perm, 0, sizeof(sec_perm));

    int accepted = 0;
    int overlaps = 0;
    int faults = 0;
    int sig_verified = 0;
    int exec_bytes = 0;
    int ro_bytes = 0;
    uint32_t chain_hash = hdr_magic ^ ((uint32_t)entry_off << 16) ^ (uint32_t)img_len;

    int cur = 10;
    int rep_w = 0;
    for (int s = 0; s < n_secs && cur + 6 <= img_len; s++) {
        uint8_t stype = (img[cur] & 0x07U) + 1U;
        uint8_t perm = img[cur + 1] & 0x07U;
        uint16_t vaddr = (uint16_t)img[cur + 2] | ((uint16_t)img[cur + 3] << 8);
        uint16_t slen = (uint16_t)(img[cur + 4] & 0x3fU) + 4U;
        uint8_t align_shift = img[cur + 5] & 3U;
        cur += 6;

        int pay_avail = img_len - cur;
        int pay_len = ((int)slen <= pay_avail) ? (int)slen : pay_avail;
        if (pay_len < 0) pay_len = 0;
        const uint8_t *sec_data = img + cur;

        uint32_t align_mask = (1U << align_shift) - 1U;
        if ((vaddr & align_mask) != 0U) {
            faults++;
            vaddr = (uint16_t)(vaddr & ~align_mask);
        }

        uint32_t lo = (uint32_t)vaddr;
        uint32_t hi = lo + (uint32_t)pay_len;
        int hit_ov = 0;
        for (int p = 0; p < accepted; p++) {
            if (lo < span_hi[p] && span_lo[p] < hi) {
                hit_ov = 1;
                overlaps++;
                if (((sec_perm[p] | perm) & 3U) == 3U) {
                    faults += 2;
                }
            }
        }

        uint32_t sec_hash = sub_0010f210(sec_data, pay_len, chain_hash ^ ((uint32_t)stype << 24));
        switch (stype) {
            case 1U: { /* CODE */
                exec_bytes += pay_len;
                uint32_t insn_sum = 0;
                for (int k = 0; k + 3 < pay_len; k += 4) {
                    uint32_t w = (uint32_t)sec_data[k] | ((uint32_t)sec_data[k + 1] << 8) |
                                 ((uint32_t)sec_data[k + 2] << 16) | ((uint32_t)sec_data[k + 3] << 24);
                    if ((w & 0x1fU) == 0x1fU) faults++;
                    insn_sum ^= (w >> 4) + (w << 3);
                }
                chain_hash ^= sec_hash ^ insn_sum;
                break;
            }
            case 2U: { /* RODATA */
                ro_bytes += pay_len;
                int printable = 0;
                for (int k = 0; k < pay_len; k++) {
                    if (sec_data[k] >= 0x20U && sec_data[k] <= 0x7eU) printable++;
                }
                chain_hash = (chain_hash + sec_hash) ^ (uint32_t)(printable * 17);
                break;
            }
            case 3U: { /* BSS */
                uint32_t zero_need = ((uint32_t)slen + 15U) & ~15U;
                memcpy(mpu_req + 12, &lo, sizeof(lo));
                memcpy(mpu_req + 16, &zero_need, sizeof(zero_need));
                int mr = sub_0010f250(dev_fd, 0xc0604503U, mpu_req);
                if (mr < 0) faults++;
                else chain_hash ^= (uint32_t)mr * 31U;
                break;
            }
            case 4U: { /* SIGNATURE */
                uint32_t expected_tag = (pay_len >= 4)
                    ? ((uint32_t)sec_data[0] | ((uint32_t)sec_data[1] << 8) |
                       ((uint32_t)sec_data[2] << 16) | ((uint32_t)sec_data[3] << 24))
                    : 0U;
                uint32_t verify_val = sub_0010f210(sec_data, pay_len, expected_tag ^ hdr_flags);
                if ((verify_val & 3U) != 3U) sig_verified++;
                else faults++;
                chain_hash ^= verify_val;
                break;
            }
            case 5U: { /* SYMTAB */
                int syms = pay_len / 4;
                for (int k = 0; k < syms; k++) {
                    uint16_t s_off = (uint16_t)sec_data[k * 4] | ((uint16_t)sec_data[k * 4 + 1] << 8);
                    uint8_t s_bind = sec_data[k * 4 + 2] & 0x0fU;
                    uint8_t s_vis = sec_data[k * 4 + 3] & 0x03U;
                    chain_hash = ((chain_hash << 3) | (chain_hash >> 29)) ^ (uint32_t)(s_off + s_bind * 7 + s_vis);
                }
                break;
            }
            case 6U: { /* DTB */
                uint32_t dt_nodes = 0;
                for (int k = 0; k < pay_len; k++) {
                    if (sec_data[k] == 0x01U || sec_data[k] == 0x03U) dt_nodes++;
                }
                memcpy(mpu_req + 24, &dt_nodes, sizeof(dt_nodes));
                int dr = sub_0010f250(dev_fd, 0xc0604506U, mpu_req);
                if (dr < 0) faults++;
                else chain_hash += (uint32_t)dr + dt_nodes * 19U;
                break;
            }
            case 7U: { /* PATCH */
                for (int k = 0; k + 1 < pay_len; k += 2) {
                    uint8_t op = sec_data[k] & 3U;
                    uint8_t val = sec_data[k + 1];
                    if (op == 0U) chain_hash += val;
                    else if (op == 1U) chain_hash ^= (uint32_t)val << 8;
                    else if (op == 2U) chain_hash = (chain_hash * 5U) + val;
                    else chain_hash -= (uint32_t)(val & 0x3fU);
                }
                break;
            }
            default: { /* MANIFEST */
                uint32_t m_acc = (uint32_t)img_ver * 257U;
                for (int k = 0; k < pay_len; k++) {
                    m_acc = (m_acc * 13U) ^ sec_data[k];
                }
                chain_hash ^= m_acc;
                break;
            }
        }

        if (!hit_ov && accepted < 12) {
            span_lo[accepted] = lo;
            span_hi[accepted] = hi;
            sec_perm[accepted] = perm;
            accepted++;
        }

        if (rep_w + 4 <= rep_cap - 8) {
            report[rep_w++] = stype;
            report[rep_w++] = (uint8_t)(perm | (hit_ov ? 0x80U : 0U));
            report[rep_w++] = (uint8_t)(sec_hash & 0xffU);
            report[rep_w++] = (uint8_t)((sec_hash >> 8) & 0xffU);
        }
        cur += pay_len;
    }

    memcpy(mpu_req + 0, &chain_hash, sizeof(chain_hash));
    memcpy(mpu_req + 4, &accepted, sizeof(accepted));
    memcpy(mpu_req + 8, &faults, sizeof(faults));
    int fin = sub_0010f250(dev_fd, 0xc06045ffU, mpu_req);
    if (fin < 0) faults++;

    uint32_t mpu_seal = 0;
    memcpy(&mpu_seal, mpu_req + 48, sizeof(mpu_seal));
    uint32_t final_digest = sub_0010f210(report, rep_w, chain_hash ^ mpu_seal ^ (uint32_t)(exec_bytes + ro_bytes));
    if (rep_w + 8 <= rep_cap) {
        report[rep_w++] = (uint8_t)(accepted & 0xff);
        report[rep_w++] = (uint8_t)(overlaps & 0xff);
        report[rep_w++] = (uint8_t)(faults & 0xff);
        report[rep_w++] = (uint8_t)(sig_verified & 0xff);
        report[rep_w++] = (uint8_t)(final_digest & 0xffU);
        report[rep_w++] = (uint8_t)((final_digest >> 8) & 0xffU);
        report[rep_w++] = (uint8_t)((final_digest >> 16) & 0xffU);
        report[rep_w++] = (uint8_t)((final_digest >> 24) & 0xffU);
    }
    return (int)((final_digest ^ (uint32_t)(faults << 12) ^ (uint32_t)rep_w) & 0x7fffffffU);
}
""",
        extra_deps="""
extern uint32_t sub_0010f210(const uint8_t *data, int len, uint32_t iv);
extern int sub_0010f250(int dev_fd, uint32_t ioc, void *mpu_arg);
""",
        mock_impl_c="""
uint32_t sub_0010f210(const uint8_t *data, int len, uint32_t iv) {
    uint32_t h = iv ^ 0x517cc1b7U;
    if (data && len > 0) {
        for (int i = 0; i < len; i++) {
            h = ((h << 5) | (h >> 27)) ^ ((uint32_t)data[i] * 131U);
        }
    }
    __rosetta_trace_record(0xf210U, (uint64_t)(len > 0 ? len : 0), (uint64_t)iv, (uint64_t)h);
    return h;
}
int sub_0010f250(int dev_fd, uint32_t ioc, void *mpu_arg) {
    uint8_t *m = (uint8_t *)mpu_arg;
    if (!m) return -1;
    uint32_t s = ((uint32_t)m[0] | ((uint32_t)m[1] << 8)) ^ (ioc & 0xffffU) ^ (uint32_t)(dev_fd & 0xff);
    uint32_t seal = (s * 2654435761U) ^ (ioc >> 8);
    memcpy(m + 48, &seal, sizeof(seal));
    __rosetta_trace_record(0xf250U, (uint64_t)(uint32_t)dev_fd, (uint64_t)ioc, (uint64_t)(seal & 0xffffU));
    return (dev_fd < 0) ? -1 : (int)(seal & 0x3ffU);
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010f210": "hashes firmware section bytes with running IV",
            "sub_0010f250": "programs MPU region / seals verification over 96-byte stack struct",
        },
        tags=["large_firmware_handlers", "elf_verifier", "aarch64_large", "firmware_v9_heldout"],
    ))

    # 7E-2: CANopen SDO Segmented Transfer State Machine (~160 lines)
    items.append(_entry(
        "fwev_lg_canopen_sdo",
        "large_firmware_handlers",
        "step_canopen_sdo_fsm",
        """
int step_canopen_sdo_fsm(int bus_fd, const uint8_t *frames, int total_len, uint8_t *od_out, int od_cap) {
    if (!frames || !od_out || total_len < 8 || od_cap < 32) return -1;
    memset(od_out, 0, (size_t)(od_cap < 64 ? od_cap : 64));

    uint16_t od_idx[8];
    uint8_t od_sub[8];
    uint32_t od_val[8];
    for (int i = 0; i < 8; i++) {
        od_idx[i] = (uint16_t)(0x2000U + (uint16_t)(i * 4));
        od_sub[i] = (uint8_t)(i & 3);
        od_val[i] = (uint32_t)(0x1000U + i * 0x111U);
    }

    uint8_t reasm[64];
    memset(reasm, 0, sizeof(reasm));
    int fsm_state = 0; /* 0=IDLE, 1=DL_SEG, 2=UL_SEG, 3=BLK_DL, 4=ABORT */
    int toggle = 0;
    int reasm_len = 0;
    int expected_len = 0;
    uint16_t active_idx = 0;
    uint8_t active_sub = 0;
    uint8_t blk_seq = 0;
    int aborts = 0;
    int commits = 0;
    uint32_t diag = 0x53444f31U;

    int n_frames = total_len / 8;
    if (n_frames > 16) n_frames = 16;

    for (int f = 0; f < n_frames; f++) {
        const uint8_t *fr = frames + f * 8;
        uint8_t cmd = fr[0];
        uint8_t ccs = (cmd >> 5) & 7U;
        uint8_t tx_frame[8];
        memset(tx_frame, 0, sizeof(tx_frame));

        switch (ccs) {
            case 1U: { /* Initiate Download */
                active_idx = (uint16_t)fr[1] | ((uint16_t)fr[2] << 8);
                active_sub = fr[3];
                int expedited = (cmd >> 1) & 1;
                int size_ind = cmd & 1;
                int unused_n = (cmd >> 2) & 3;
                if (expedited) {
                    int nbytes = size_ind ? (4 - unused_n) : 4;
                    uint32_t val = 0;
                    for (int b = 0; b < nbytes; b++) {
                        val |= ((uint32_t)fr[4 + b] << (b * 8));
                    }
                    int slot = (int)((active_idx + active_sub) & 7U);
                    od_idx[slot] = active_idx;
                    od_sub[slot] = active_sub;
                    od_val[slot] = val;
                    commits += sub_0010f350(active_idx, active_sub, val);
                    tx_frame[0] = 0x60U;
                    tx_frame[1] = fr[1];
                    tx_frame[2] = fr[2];
                    tx_frame[3] = active_sub;
                    fsm_state = 0;
                    diag ^= val + (uint32_t)active_idx;
                } else {
                    expected_len = size_ind ? (int)(fr[4] | ((int)fr[5] << 8)) : 28;
                    if (expected_len > 64) expected_len = 64;
                    reasm_len = 0;
                    toggle = 0;
                    fsm_state = 1;
                    tx_frame[0] = 0x60U;
                    tx_frame[1] = fr[1];
                    tx_frame[2] = fr[2];
                    tx_frame[3] = active_sub;
                }
                sub_0010f310(bus_fd, 0x581U, tx_frame, 8);
                break;
            }
            case 0U: { /* Download Segment */
                int rx_tog = (cmd >> 4) & 1;
                int last_seg = cmd & 1;
                int n_unused = (cmd >> 1) & 7;
                if (fsm_state != 1 || rx_tog != toggle) {
                    aborts++;
                    fsm_state = 4;
                    tx_frame[0] = 0x80U;
                    tx_frame[4] = 0x00U;
                    tx_frame[5] = 0x00U;
                    tx_frame[6] = 0x03U;
                    tx_frame[7] = 0x05U;
                    sub_0010f310(bus_fd, 0x581U, tx_frame, 8);
                    break;
                }
                int seg_bytes = 7 - n_unused;
                if (seg_bytes < 0) seg_bytes = 0;
                for (int b = 0; b < seg_bytes && reasm_len < 64; b++) {
                    reasm[reasm_len++] = fr[1 + b];
                }
                toggle ^= 1;
                tx_frame[0] = (uint8_t)(0x20U | ((uint8_t)rx_tog << 4));
                sub_0010f310(bus_fd, 0x581U, tx_frame, 8);
                if (last_seg || reasm_len >= expected_len) {
                    uint32_t folded = 0;
                    for (int k = 0; k < reasm_len; k++) {
                        folded = (folded * 31U) ^ reasm[k];
                    }
                    int slot = (int)((active_idx + active_sub) & 7U);
                    od_val[slot] = folded;
                    commits += sub_0010f350(active_idx, active_sub, folded);
                    diag ^= folded;
                    fsm_state = 0;
                }
                break;
            }
            case 2U: { /* Initiate Upload */
                active_idx = (uint16_t)fr[1] | ((uint16_t)fr[2] << 8);
                active_sub = fr[3];
                int slot = (int)((active_idx + active_sub) & 7U);
                uint32_t v = od_val[slot];
                if ((v & 0x80000000U) != 0U) {
                    fsm_state = 2;
                    toggle = 0;
                    tx_frame[0] = 0x41U;
                    tx_frame[4] = 14U;
                } else {
                    fsm_state = 0;
                    tx_frame[0] = 0x43U;
                    tx_frame[4] = (uint8_t)(v & 0xffU);
                    tx_frame[5] = (uint8_t)((v >> 8) & 0xffU);
                    tx_frame[6] = (uint8_t)((v >> 16) & 0xffU);
                    tx_frame[7] = (uint8_t)((v >> 24) & 0xffU);
                }
                tx_frame[1] = fr[1];
                tx_frame[2] = fr[2];
                tx_frame[3] = active_sub;
                sub_0010f310(bus_fd, 0x581U, tx_frame, 8);
                diag += v & 0xffffU;
                break;
            }
            case 3U: { /* Upload Segment */
                int rx_tog = (cmd >> 4) & 1;
                if (fsm_state != 2 || rx_tog != toggle) {
                    aborts++;
                    fsm_state = 4;
                    tx_frame[0] = 0x80U;
                    tx_frame[7] = 0x05U;
                } else {
                    tx_frame[0] = (uint8_t)(((uint8_t)toggle << 4) | 1U);
                    int slot = (int)((active_idx + active_sub) & 7U);
                    uint32_t v = od_val[slot];
                    for (int b = 0; b < 7; b++) {
                        tx_frame[1 + b] = (uint8_t)((v >> ((b & 3) * 8)) ^ (uint8_t)(b * 11));
                    }
                    toggle ^= 1;
                    fsm_state = 0;
                }
                sub_0010f310(bus_fd, 0x581U, tx_frame, 8);
                break;
            }
            case 4U: { /* Abort Transfer */
                uint32_t abort_code = (uint32_t)fr[4] | ((uint32_t)fr[5] << 8) |
                                      ((uint32_t)fr[6] << 16) | ((uint32_t)fr[7] << 24);
                aborts++;
                fsm_state = 0;
                reasm_len = 0;
                diag ^= abort_code;
                break;
            }
            case 6U: { /* Block Download */
                if ((cmd & 1U) == 0U) {
                    active_idx = (uint16_t)fr[1] | ((uint16_t)fr[2] << 8);
                    active_sub = fr[3];
                    blk_seq = 0;
                    reasm_len = 0;
                    fsm_state = 3;
                    tx_frame[0] = 0xa4U;
                    tx_frame[4] = 8U;
                } else {
                    uint16_t rx_crc = (uint16_t)fr[1] | ((uint16_t)fr[2] << 8);
                    uint16_t calc = 0xffffU;
                    for (int k = 0; k < reasm_len; k++) {
                        calc = (uint16_t)((calc << 4) ^ reasm[k] ^ (calc >> 12));
                    }
                    if ((calc & 0x0fU) == (rx_crc & 0x0fU)) {
                        commits += sub_0010f350(active_idx, active_sub, (uint32_t)calc);
                    } else {
                        aborts++;
                    }
                    fsm_state = 0;
                    tx_frame[0] = 0xa1U;
                }
                sub_0010f310(bus_fd, 0x581U, tx_frame, 8);
                break;
            }
            default: { /* Block sub-segment or unknown */
                if (fsm_state == 3) {
                    uint8_t seq = cmd & 0x7fU;
                    if (seq == (uint8_t)(blk_seq + 1U)) {
                        blk_seq = seq;
                        for (int b = 0; b < 7 && reasm_len < 64; b++) {
                            reasm[reasm_len++] = fr[1 + b];
                        }
                    } else {
                        aborts++;
                    }
                } else {
                    diag ^= (uint32_t)cmd * 37U;
                }
                break;
            }
        }
    }

    int w = 0;
    for (int i = 0; i < 8 && w + 4 <= od_cap - 4; i++) {
        od_out[w++] = (uint8_t)(od_val[i] & 0xffU);
        od_out[w++] = (uint8_t)((od_val[i] >> 8) & 0xffU);
        od_out[w++] = (uint8_t)(od_idx[i] & 0xffU);
        od_out[w++] = od_sub[i];
    }
    if (w + 4 <= od_cap) {
        od_out[w++] = (uint8_t)(fsm_state & 0xff);
        od_out[w++] = (uint8_t)(aborts & 0xff);
        od_out[w++] = (uint8_t)(commits & 0xff);
        od_out[w++] = (uint8_t)(reasm_len & 0xff);
    }
    return (int)((diag ^ (uint32_t)(commits << 8) ^ (uint32_t)aborts) & 0x7fffffffU);
}
""",
        extra_deps="""
extern int sub_0010f310(int bus_fd, uint32_t cob_id, const uint8_t *frame, int dlc);
extern int sub_0010f350(uint16_t od_index, uint8_t sub_idx, uint32_t value);
""",
        mock_impl_c="""
int sub_0010f310(int bus_fd, uint32_t cob_id, const uint8_t *frame, int dlc) {
    uint32_t mix = cob_id;
    if (frame && dlc > 0) {
        for (int i = 0; i < dlc; i++) mix = (mix * 19U) ^ frame[i];
    }
    __rosetta_trace_record(0xf310U, (uint64_t)(uint32_t)bus_fd, (uint64_t)cob_id, (uint64_t)(mix & 0xffffU));
    return (bus_fd < 0) ? -1 : (int)(mix & 0xffU);
}
int sub_0010f350(uint16_t od_index, uint8_t sub_idx, uint32_t value) {
    __rosetta_trace_record(0xf350U, (uint64_t)od_index, (uint64_t)sub_idx, (uint64_t)value);
    return (int)(((uint32_t)od_index + sub_idx + (value & 0xffU)) & 0x3fU) + 1;
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010f310": "transmits 8-byte CANopen SDO response frame on bus_fd",
            "sub_0010f350": "commits Object Dictionary (index, subindex, value) write",
        },
        tags=["large_firmware_handlers", "canopen_sdo", "aarch64_large", "firmware_v9_heldout"],
    ))

    # 7E-3: USB HID Report Descriptor + Global Push/Pop Stack Parser (~160 lines)
    items.append(_entry(
        "fwev_lg_usb_hid",
        "large_firmware_handlers",
        "parse_usb_hid_descriptor",
        """
int parse_usb_hid_descriptor(const uint8_t *desc, int desc_len, uint8_t *layout_out, int out_cap, int parser_opts) {
    if (!desc || !layout_out || desc_len < 4 || out_cap < 32) return -1;
    memset(layout_out, 0, (size_t)(out_cap < 64 ? out_cap : 64));

    /* Global state + 4-deep PUSH/POP stack */
    uint32_t g_usage_page = 1U;
    int32_t g_log_min = 0;
    int32_t g_log_max = 255;
    uint32_t g_rep_size = 8U;
    uint32_t g_rep_count = 1U;
    uint8_t g_rep_id = 0U;

    uint32_t stk_up[4];
    int32_t stk_lmin[4];
    int32_t stk_lmax[4];
    uint32_t stk_rsz[4];
    uint32_t stk_rcnt[4];
    uint8_t stk_rid[4];
    int sp = 0;

    /* Local state */
    uint32_t usage_q[8];
    int uq_len = 0;
    uint32_t usage_min = 0U;
    uint32_t usage_max = 0U;
    int coll_depth = 0;
    int err_cnt = 0;
    int in_bits = 0;
    int out_bits = 0;
    int feat_bits = 0;
    int field_idx = 0;
    uint32_t accum_sig = 0x48494430U ^ (uint32_t)(parser_opts & 0xff);

    int pos = 0;
    int out_w = 0;
    while (pos < desc_len) {
        uint8_t prefix = desc[pos++];
        if (prefix == 0xfeU) {
            /* Long item */
            if (pos + 2 > desc_len) { err_cnt++; break; }
            int lsz = (int)desc[pos];
            pos += 2;
            if (pos + lsz > desc_len) { err_cnt++; break; }
            pos += lsz;
            continue;
        }
        uint8_t bsize_code = prefix & 3U;
        uint8_t btype = (prefix >> 2) & 3U;
        uint8_t btag = (prefix >> 4) & 0x0fU;
        int dsz = (bsize_code == 3U) ? 4 : (int)bsize_code;
        if (pos + dsz > desc_len) {
            err_cnt++;
            break;
        }

        uint32_t uval = 0U;
        for (int i = 0; i < dsz; i++) {
            uval |= ((uint32_t)desc[pos + i] << (i * 8));
        }
        int32_t sval = (int32_t)uval;
        if (dsz == 1 && (uval & 0x80U) != 0U) sval = (int32_t)(uval | 0xffffff00U);
        else if (dsz == 2 && (uval & 0x8000U) != 0U) sval = (int32_t)(uval | 0xffff0000U);
        pos += dsz;

        if (btype == 0U) {
            /* MAIN items */
            switch (btag) {
                case 8U:   /* Input */
                case 9U:   /* Output */
                case 11U: { /* Feature */
                    uint32_t bits = (g_rep_size & 0x3fU) * (g_rep_count & 0x3fU);
                    if (btag == 8U) in_bits += (int)bits;
                    else if (btag == 9U) out_bits += (int)bits;
                    else feat_bits += (int)bits;

                    uint32_t prim_usage = (uq_len > 0) ? usage_q[0] : (usage_min ^ usage_max);
                    uint32_t range_span = (g_log_max >= g_log_min) ? (uint32_t)(g_log_max - g_log_min) : 0U;
                    int reg_rc = sub_0010f410((int)btag, (g_usage_page << 16) | (prim_usage & 0xffffU), bits ^ (uval & 0xffU));
                    accum_sig = (accum_sig * 17U) ^ (uint32_t)reg_rc ^ range_span ^ g_rep_id;
                    field_idx++;
                    if (out_w + 4 <= out_cap - 8) {
                        layout_out[out_w++] = btag;
                        layout_out[out_w++] = g_rep_id;
                        layout_out[out_w++] = (uint8_t)(bits & 0xffU);
                        layout_out[out_w++] = (uint8_t)(prim_usage & 0xffU);
                    }
                    break;
                }
                case 10U: /* Collection */
                    coll_depth++;
                    accum_sig ^= (uval + (uint32_t)coll_depth * 23U);
                    break;
                case 12U: /* End Collection */
                    if (coll_depth > 0) coll_depth--;
                    else err_cnt++;
                    break;
                default:
                    err_cnt++;
                    break;
            }
            /* Clear local items after every MAIN item per HID spec */
            uq_len = 0;
            usage_min = 0U;
            usage_max = 0U;
        } else if (btype == 1U) {
            /* GLOBAL items */
            switch (btag) {
                case 0U: g_usage_page = uval & 0xffffU; break;
                case 1U: g_log_min = sval; break;
                case 2U: g_log_max = sval; break;
                case 7U: g_rep_size = (uval <= 64U) ? uval : 64U; break;
                case 8U: g_rep_id = (uint8_t)(uval & 0xffU); break;
                case 9U: g_rep_count = (uval <= 64U) ? uval : 64U; break;
                case 10U: /* PUSH */
                    if (sp < 4) {
                        stk_up[sp] = g_usage_page;
                        stk_lmin[sp] = g_log_min;
                        stk_lmax[sp] = g_log_max;
                        stk_rsz[sp] = g_rep_size;
                        stk_rcnt[sp] = g_rep_count;
                        stk_rid[sp] = g_rep_id;
                        sp++;
                    } else {
                        err_cnt++;
                    }
                    break;
                case 11U: /* POP */
                    if (sp > 0) {
                        sp--;
                        g_usage_page = stk_up[sp];
                        g_log_min = stk_lmin[sp];
                        g_log_max = stk_lmax[sp];
                        g_rep_size = stk_rsz[sp];
                        g_rep_count = stk_rcnt[sp];
                        g_rep_id = stk_rid[sp];
                    } else {
                        err_cnt++;
                    }
                    break;
                default:
                    accum_sig ^= uval ^ ((uint32_t)btag << 4);
                    break;
            }
        } else if (btype == 2U) {
            /* LOCAL items */
            if (btag == 0U && uq_len < 8) {
                usage_q[uq_len++] = uval;
            } else if (btag == 1U) {
                usage_min = uval;
            } else if (btag == 2U) {
                usage_max = uval;
            } else {
                accum_sig += (uval & 0xffU) + btag;
            }
        } else {
            err_cnt++;
        }
    }

    if ((parser_opts & 1) != 0 && coll_depth != 0) {
        err_cnt += coll_depth;
    }
    uint32_t fin_h = sub_0010f450(layout_out, out_w, accum_sig ^ (uint32_t)(in_bits + out_bits + feat_bits));
    if (out_w + 8 <= out_cap) {
        layout_out[out_w++] = (uint8_t)(in_bits & 0xff);
        layout_out[out_w++] = (uint8_t)(out_bits & 0xff);
        layout_out[out_w++] = (uint8_t)(feat_bits & 0xff);
        layout_out[out_w++] = (uint8_t)(field_idx & 0xff);
        layout_out[out_w++] = (uint8_t)(err_cnt & 0xff);
        layout_out[out_w++] = (uint8_t)(sp & 0xff);
        layout_out[out_w++] = (uint8_t)(fin_h & 0xffU);
        layout_out[out_w++] = (uint8_t)((fin_h >> 8) & 0xffU);
    }
    return (int)((fin_h ^ (uint32_t)(field_idx << 10) ^ (uint32_t)err_cnt) & 0x7fffffffU);
}
""",
        extra_deps="""
extern int sub_0010f410(int item_tag, uint32_t full_usage, uint32_t bits_and_flags);
extern uint32_t sub_0010f450(const uint8_t *layout, int len, uint32_t state);
""",
        mock_impl_c="""
int sub_0010f410(int item_tag, uint32_t full_usage, uint32_t bits_and_flags) {
    __rosetta_trace_record(0xf410U, (uint64_t)(uint32_t)item_tag, (uint64_t)full_usage, (uint64_t)bits_and_flags);
    return (int)(((full_usage ^ bits_and_flags) + (uint32_t)(item_tag * 13)) & 0x3fffU);
}
uint32_t sub_0010f450(const uint8_t *layout, int len, uint32_t state) {
    uint32_t h = state ^ 0x9e3779b1U;
    if (layout && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 33U) ^ layout[i];
    }
    __rosetta_trace_record(0xf450U, (uint64_t)(len > 0 ? len : 0), (uint64_t)state, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010f410": "registers parsed USB HID report field (tag, usage, bit-width/flags)",
            "sub_0010f450": "computes final HID layout digest",
        },
        tags=["large_firmware_handlers", "usb_hid", "aarch64_large", "firmware_v9_heldout"],
    ))

    # 7E-4: Automotive UDS (ISO 14229) Diagnostic Service Router (~160 lines)
    items.append(_entry(
        "fwev_lg_uds_diag",
        "large_firmware_handlers",
        "route_uds_diag_session",
        """
int route_uds_diag_session(int ecu_fd, const uint8_t *req_stream, int stream_len, uint8_t *tx_buf, int tx_cap) {
    if (!req_stream || !tx_buf || stream_len < 3 || tx_cap < 32) return -1;
    memset(tx_buf, 0, (size_t)(tx_cap < 64 ? tx_cap : 64));

    uint8_t hw_ioc[88];
    memset(hw_ioc, 0, sizeof(hw_ioc));
    uint16_t did_key[8] = { 0xf186U, 0xf187U, 0xf18aU, 0xf190U, 0xf195U, 0x0100U, 0x0201U, 0x0302U };
    uint32_t did_val[8] = { 0x01020304U, 0x11223344U, 0x22334455U, 0x33445566U, 0x44556677U, 0x5500U, 0x6600U, 0x7700U };
    uint32_t dtc_id[6] = { 0x010100U, 0x020413U, 0x042000U, 0xC07388U, 0xD00010U, 0x056216U };
    uint8_t dtc_st[6] = { 0x09U, 0x28U, 0x01U, 0x89U, 0x04U, 0x29U };

    int session = 1; /* 1=default, 2=prog, 3=extended */
    int sec_unlocked = 0;
    uint32_t pending_seed = 0U;
    int tx_pos = 0;
    int nrc_cnt = 0;
    uint32_t audit_acc = 0x55445331U;

    int pos = 0;
    int max_pdus = 12;
    while (pos + 2 <= stream_len && max_pdus-- > 0) {
        int pdu_len = (int)(req_stream[pos] & 0x1fU);
        pos++;
        if (pdu_len == 0) continue;
        if (pos + pdu_len > stream_len) pdu_len = stream_len - pos;
        const uint8_t *pdu = req_stream + pos;
        pos += pdu_len;

        uint8_t raw_sid = pdu[0];
        /* Map arbitrary fuzz bytes deterministically onto core UDS SIDs */
        static const uint8_t sid_map[10] = {
            0x10U, 0x11U, 0x14U, 0x19U, 0x22U, 0x27U, 0x2eU, 0x31U, 0x3eU, 0x85U
        };
        uint8_t sid = sid_map[raw_sid % 10U];
        uint8_t nrc = 0U;

        switch (sid) {
            case 0x10U: { /* DiagnosticSessionControl */
                uint8_t target = (pdu_len >= 2) ? (uint8_t)((pdu[1] & 3U) + 1U) : 1U;
                if (target > 3U) {
                    nrc = 0x12U;
                } else {
                    session = (int)target;
                    if (session == 1) sec_unlocked = 0;
                    if (tx_pos + 3 <= tx_cap) {
                        tx_buf[tx_pos++] = 0x50U;
                        tx_buf[tx_pos++] = target;
                        tx_buf[tx_pos++] = 0x32U;
                    }
                    audit_acc ^= ((uint32_t)target << 8);
                }
                break;
            }
            case 0x11U: { /* ECUReset */
                uint8_t rtype = (pdu_len >= 2) ? (uint8_t)(pdu[1] & 3U) : 1U;
                hw_ioc[0] = rtype;
                hw_ioc[1] = (uint8_t)session;
                int rr = sub_0010f510(ecu_fd, 0xc0585511U, hw_ioc);
                if (rr < 0) nrc = 0x22U;
                else {
                    session = 1;
                    sec_unlocked = 0;
                    audit_acc += (uint32_t)rr;
                    if (tx_pos + 2 <= tx_cap) {
                        tx_buf[tx_pos++] = 0x51U;
                        tx_buf[tx_pos++] = rtype;
                    }
                }
                break;
            }
            case 0x14U: { /* ClearDiagnosticInformation */
                if (session < 2) {
                    nrc = 0x7eU;
                } else {
                    for (int d = 0; d < 6; d++) dtc_st[d] = 0U;
                    audit_acc ^= 0x1400U;
                    if (tx_pos + 1 <= tx_cap) tx_buf[tx_pos++] = 0x54U;
                }
                break;
            }
            case 0x19U: { /* ReadDTCInformation */
                uint8_t mask = (pdu_len >= 2) ? pdu[1] : 0xffU;
                int matched = 0;
                for (int d = 0; d < 6; d++) {
                    if ((dtc_st[d] & mask) != 0U) {
                        matched++;
                        audit_acc ^= dtc_id[d] + dtc_st[d];
                    }
                }
                if (tx_pos + 2 <= tx_cap) {
                    tx_buf[tx_pos++] = 0x59U;
                    tx_buf[tx_pos++] = (uint8_t)matched;
                }
                break;
            }
            case 0x22U: { /* ReadDataByIdentifier */
                int idx = (pdu_len >= 2) ? (int)(pdu[1] & 7U) : 0;
                uint32_t v = did_val[idx];
                audit_acc = (audit_acc * 13U) ^ v ^ did_key[idx];
                if (tx_pos + 4 <= tx_cap) {
                    tx_buf[tx_pos++] = 0x62U;
                    tx_buf[tx_pos++] = (uint8_t)(did_key[idx] & 0xffU);
                    tx_buf[tx_pos++] = (uint8_t)(v & 0xffU);
                    tx_buf[tx_pos++] = (uint8_t)((v >> 8) & 0xffU);
                }
                break;
            }
            case 0x27U: { /* SecurityAccess */
                uint8_t subfn = (pdu_len >= 2) ? (pdu[1] & 1U) : 1U;
                if (subfn == 1U) {
                    pending_seed = sub_0010f550(1, (uint32_t)session, audit_acc);
                    if (tx_pos + 3 <= tx_cap) {
                        tx_buf[tx_pos++] = 0x67U;
                        tx_buf[tx_pos++] = (uint8_t)(pending_seed & 0xffU);
                        tx_buf[tx_pos++] = (uint8_t)((pending_seed >> 8) & 0xffU);
                    }
                } else {
                    uint32_t expected = sub_0010f550(2, pending_seed, 0x5a5aU);
                    uint32_t supplied = (pdu_len >= 4) ? ((uint32_t)pdu[2] | ((uint32_t)pdu[3] << 8)) : 0U;
                    if (((expected ^ supplied) & 3U) == 0U) {
                        sec_unlocked = 1;
                        if (tx_pos + 2 <= tx_cap) {
                            tx_buf[tx_pos++] = 0x67U;
                            tx_buf[tx_pos++] = 0x02U;
                        }
                    } else {
                        nrc = 0x35U;
                    }
                }
                break;
            }
            case 0x2eU: { /* WriteDataByIdentifier */
                if (!sec_unlocked && session != 3) {
                    nrc = 0x33U;
                } else {
                    int idx = (pdu_len >= 2) ? (int)(pdu[1] & 7U) : 0;
                    uint32_t nv = (pdu_len >= 4)
                        ? ((uint32_t)pdu[2] | ((uint32_t)pdu[3] << 8))
                        : (audit_acc & 0xffffU);
                    did_val[idx] = nv;
                    audit_acc ^= nv * 7U;
                    if (tx_pos + 2 <= tx_cap) {
                        tx_buf[tx_pos++] = 0x6eU;
                        tx_buf[tx_pos++] = (uint8_t)(did_key[idx] & 0xffU);
                    }
                }
                break;
            }
            case 0x31U: { /* RoutineControl */
                uint8_t ctrl = (pdu_len >= 2) ? (pdu[1] & 3U) : 1U;
                uint16_t rid = (pdu_len >= 4) ? (uint16_t)((uint16_t)pdu[2] | ((uint16_t)pdu[3] << 8)) : 0x0202U;
                memcpy(hw_ioc + 4, &rid, sizeof(rid));
                hw_ioc[6] = ctrl;
                int rt = sub_0010f510(ecu_fd, 0xc0585531U, hw_ioc);
                if (rt < 0) nrc = 0x22U;
                else {
                    uint32_t out_st = 0;
                    memcpy(&out_st, hw_ioc + 32, sizeof(out_st));
                    audit_acc ^= out_st + (uint32_t)rt;
                    if (tx_pos + 3 <= tx_cap) {
                        tx_buf[tx_pos++] = 0x71U;
                        tx_buf[tx_pos++] = ctrl;
                        tx_buf[tx_pos++] = (uint8_t)(out_st & 0xffU);
                    }
                }
                break;
            }
            case 0x3eU: { /* TesterPresent */
                if (tx_pos + 2 <= tx_cap) {
                    tx_buf[tx_pos++] = 0x7eU;
                    tx_buf[tx_pos++] = 0x00U;
                }
                audit_acc += 3U;
                break;
            }
            default: { /* ControlDTCSetting 0x85 */
                uint8_t mode = (pdu_len >= 2) ? (pdu[1] & 1U) : 0U;
                if (mode) {
                    for (int d = 0; d < 6; d++) dtc_st[d] &= 0x7fU;
                }
                if (tx_pos + 2 <= tx_cap) {
                    tx_buf[tx_pos++] = 0xc5U;
                    tx_buf[tx_pos++] = mode;
                }
                break;
            }
        }

        if (nrc != 0U) {
            nrc_cnt++;
            if (tx_pos + 3 <= tx_cap) {
                tx_buf[tx_pos++] = 0x7fU;
                tx_buf[tx_pos++] = sid;
                tx_buf[tx_pos++] = nrc;
            }
        }
    }

    uint32_t tag = sub_0010f550(3, audit_acc, (uint32_t)(tx_pos + (nrc_cnt << 8)));
    return (int)((tag ^ (uint32_t)(session << 16) ^ (uint32_t)sec_unlocked) & 0x7fffffffU);
}
""",
        extra_deps="""
extern int sub_0010f510(int ecu_fd, uint32_t ioc, void *hw_buf);
extern uint32_t sub_0010f550(int op, uint32_t arg0, uint32_t arg1);
""",
        mock_impl_c="""
int sub_0010f510(int ecu_fd, uint32_t ioc, void *hw_buf) {
    uint8_t *p = (uint8_t *)hw_buf;
    if (!p) return -1;
    uint32_t st = ((uint32_t)p[0] * 17U) ^ ((uint32_t)p[4] << 4) ^ (ioc & 0xffffU) ^ (uint32_t)(ecu_fd & 0xff);
    memcpy(p + 32, &st, sizeof(st));
    __rosetta_trace_record(0xf510U, (uint64_t)(uint32_t)ecu_fd, (uint64_t)ioc, (uint64_t)(st & 0xffffU));
    return (ecu_fd < 0) ? -1 : (int)(st & 0xffU);
}
uint32_t sub_0010f550(int op, uint32_t arg0, uint32_t arg1) {
    uint32_t out = ((arg0 * 2654435761U) ^ (arg1 * 2246822519U)) + (uint32_t)(op * 97);
    __rosetta_trace_record(0xf550U, (uint64_t)(uint32_t)op, (uint64_t)arg0, (uint64_t)(out & 0xffffU));
    return out;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010f510": "executes ECU hardware ioctl over 88-byte stack buffer",
            "sub_0010f550": "derives UDS security seed/key or final session audit tag",
        },
        tags=["large_firmware_handlers", "uds_diag", "aarch64_large", "firmware_v9_heldout"],
    ))

    return items


def _family7_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 7D-1: Bitstream Marker & Quantization Table Unpacker (~155 lines)
    items.append(_entry(
        "fwdev_lg_bitstream_qt",
        "large_firmware_handlers",
        "unpack_jpeg_marker_stream",
        """
int unpack_jpeg_marker_stream(const uint8_t *bs, int bs_len, uint8_t *meta_out, int meta_cap, int decode_opts) {
    if (!bs || !meta_out || bs_len < 6 || meta_cap < 32) return -1;
    memset(meta_out, 0, (size_t)(meta_cap < 64 ? meta_cap : 64));

    static const uint8_t zz_idx[64] = {
        0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
    };
    uint16_t qtab[64];
    for (int i = 0; i < 64; i++) qtab[i] = 16U;

    uint16_t width = 0;
    uint16_t height = 0;
    uint8_t n_comp = 0;
    uint16_t dri = 0;
    int dqt_cnt = 0;
    int dht_cnt = 0;
    int sos_bytes = 0;
    int stuffed_zeros = 0;
    int seen_eoi = 0;
    uint32_t stream_sig = 0x4a504547U ^ (uint32_t)(decode_opts & 0xff);

    int pos = 0;
    int segs = 0;
    while (pos + 2 <= bs_len && segs < 14 && !seen_eoi) {
        segs++;
        uint8_t tag_byte = bs[pos++];
        if (tag_byte == 0xffU && pos < bs_len) tag_byte = bs[pos++];
        uint8_t mkind = tag_byte & 0x07U;
        if (pos >= bs_len) break;
        int seg_len = (int)(bs[pos++] & 0x3fU);
        if (pos + seg_len > bs_len) seg_len = bs_len - pos;
        const uint8_t *sp = bs + pos;

        switch (mkind) {
            case 0U: { /* DQT: Quantization table with zig-zag unpack */
                int prec = (seg_len > 0 && (sp[0] & 0x10U) != 0U) ? 2 : 1;
                int tq = (seg_len > 0) ? (int)(sp[0] & 3U) : 0;
                int off = 1;
                int k = 0;
                while (off + prec <= seg_len && k < 64) {
                    uint16_t qv = (prec == 2)
                        ? (uint16_t)(((uint16_t)sp[off] << 8) | sp[off + 1])
                        : (uint16_t)sp[off];
                    if (qv == 0U) qv = 1U;
                    qtab[zz_idx[k]] = qv;
                    off += prec;
                    k++;
                }
                dqt_cnt++;
                int qrc = sub_0010f610(tq, qtab, k);
                stream_sig ^= (uint32_t)qrc + (uint32_t)(k << 4);
                break;
            }
            case 1U: { /* SOF: Frame geometry */
                if (seg_len >= 5) {
                    height = (uint16_t)(((uint16_t)sp[1] << 8) | sp[2]);
                    width = (uint16_t)(((uint16_t)sp[3] << 8) | sp[4]);
                    n_comp = (seg_len >= 6) ? (uint8_t)((sp[5] & 3U) + 1U) : 3U;
                    if ((decode_opts & 2) != 0) {
                        if (width > 4096U) width = 4096U;
                        if (height > 4096U) height = 4096U;
                    }
                    stream_sig = (stream_sig * 17U) ^ ((uint32_t)width << 12) ^ height ^ n_comp;
                }
                break;
            }
            case 2U: { /* DHT: Huffman length histogram check */
                uint8_t bits_hist[16];
                memset(bits_hist, 0, sizeof(bits_hist));
                int n_lens = (seg_len - 1 < 16) ? (seg_len - 1) : 16;
                uint32_t kraft = 0;
                int total_syms = 0;
                for (int i = 0; i < n_lens; i++) {
                    bits_hist[i] = sp[1 + i] & 0x0fU;
                    total_syms += bits_hist[i];
                    kraft = (kraft << 1) + bits_hist[i];
                }
                dht_cnt++;
                stream_sig ^= (kraft & 0xffffU) ^ (uint32_t)(total_syms * 29);
                break;
            }
            case 3U: { /* DRI: Restart interval */
                if (seg_len >= 2) {
                    dri = (uint16_t)(((uint16_t)sp[0] << 8) | sp[1]);
                    stream_sig += (uint32_t)dri * 3U;
                }
                break;
            }
            case 4U: { /* SOS: Entropy slice with 0xFF 0x00 destuffing + DC delta */
                uint8_t clean[64];
                int clen = 0;
                int dc = 0;
                for (int i = 0; i < seg_len && clen < 64; i++) {
                    uint8_t b = sp[i];
                    if (b == 0xffU && i + 1 < seg_len && sp[i + 1] == 0x00U) {
                        stuffed_zeros++;
                        i++;
                    }
                    int d = (int)(int8_t)b;
                    dc += d;
                    clean[clen++] = (uint8_t)(dc & 0xff);
                }
                sos_bytes += clen;
                uint32_t ec = sub_0010f650(clean, clen, stream_sig);
                stream_sig = ((stream_sig << 3) | (stream_sig >> 29)) ^ ec;
                break;
            }
            case 5U: { /* APP metadata */
                uint32_t app_h = 0x41505030U;
                for (int i = 0; i < seg_len; i++) {
                    app_h = (app_h * 31U) + sp[i];
                }
                stream_sig ^= app_h;
                break;
            }
            case 6U: { /* COM comment */
                int ascii_cnt = 0;
                for (int i = 0; i < seg_len; i++) {
                    if (sp[i] >= 32U && sp[i] < 127U) ascii_cnt++;
                }
                stream_sig += (uint32_t)ascii_cnt * 13U;
                break;
            }
            default: { /* EOI */
                seen_eoi = 1;
                break;
            }
        }
        pos += seg_len;
    }

    uint32_t q_sum = 0;
    for (int i = 0; i < 64; i++) q_sum += qtab[i];
    uint32_t final_ck = sub_0010f650(meta_out, 8, stream_sig ^ q_sum);

    meta_out[0] = (uint8_t)(width & 0xffU);
    meta_out[1] = (uint8_t)((width >> 8) & 0xffU);
    meta_out[2] = (uint8_t)(height & 0xffU);
    meta_out[3] = (uint8_t)((height >> 8) & 0xffU);
    meta_out[4] = n_comp;
    meta_out[5] = (uint8_t)(dqt_cnt & 0xff);
    meta_out[6] = (uint8_t)(dht_cnt & 0xff);
    meta_out[7] = (uint8_t)(sos_bytes & 0xff);
    meta_out[8] = (uint8_t)(stuffed_zeros & 0xff);
    meta_out[9] = (uint8_t)(dri & 0xffU);
    meta_out[10] = (uint8_t)(final_ck & 0xffU);
    meta_out[11] = (uint8_t)((final_ck >> 8) & 0xffU);

    return (int)((final_ck ^ (uint32_t)(q_sum & 0xffffU) ^ (uint32_t)(seen_eoi << 20)) & 0x7fffffffU);
}
""",
        is_dev=True,
        extra_deps="""
extern int sub_0010f610(int table_id, const uint16_t *qtab, int count);
extern uint32_t sub_0010f650(const uint8_t *buf, int len, uint32_t state);
""",
        mock_impl_c="""
int sub_0010f610(int table_id, const uint16_t *qtab, int count) {
    uint32_t s = (uint32_t)table_id * 131U;
    if (qtab && count > 0) {
        for (int i = 0; i < count && i < 64; i++) s = (s * 17U) ^ qtab[i];
    }
    __rosetta_trace_record(0xf610U, (uint64_t)(uint32_t)table_id, (uint64_t)(count > 0 ? count : 0), (uint64_t)(s & 0xffffU));
    return (int)(s & 0x3fffU);
}
uint32_t sub_0010f650(const uint8_t *buf, int len, uint32_t state) {
    uint32_t h = state ^ 0x85ebca6bU;
    if (buf && len > 0) {
        for (int i = 0; i < len; i++) h = (h * 33U) ^ buf[i];
    }
    __rosetta_trace_record(0xf650U, (uint64_t)(len > 0 ? len : 0), (uint64_t)state, (uint64_t)h);
    return h;
}
""",
        stack_protector=True,
        callee_role_hints={
            "sub_0010f610": "commits unpacked quantization table entries to codec",
            "sub_0010f650": "computes entropy slice / metadata digest",
        },
        tags=["large_firmware_handlers", "bitstream_qt", "aarch64_large", "firmware_v9_heldout"],
    ))

    # 7D-2: Watchdog / Power-Domain Sequencer with Fault-Ring Logger (~155 lines)
    items.append(_entry(
        "fwdev_lg_pwr_seq",
        "large_firmware_handlers",
        "run_power_domain_sequencer",
        """
int run_power_domain_sequencer(int pmc_fd, const uint8_t *script, int script_len, uint8_t *fault_log, int log_cap) {
    if (!script || !fault_log || script_len < 4 || log_cap < 32) return -1;
    memset(fault_log, 0, (size_t)(log_cap < 64 ? log_cap : 64));

    uint8_t rail_st[8] = { 1, 0, 0, 0, 0, 0, 0, 0 }; /* 0=OFF, 1=ON, 2=FAULT */
    uint16_t rail_mv[8] = { 3300, 1800, 1200, 1100, 900, 1800, 3300, 5000 };
    static const uint8_t rail_deps[8] = { 0x00U, 0x01U, 0x03U, 0x02U, 0x04U, 0x01U, 0x01U, 0x40U };

    uint32_t ring_ev[16];
    memset(ring_ev, 0, sizeof(ring_ev));
    int ring_head = 0;
    int ring_total = 0;

    uint8_t pmc_ioc[96];
    memset(pmc_ioc, 0, sizeof(pmc_ioc));
    int wdt_budget = 64;
    int temp_c = 42;
    int emergency_cnt = 0;
    uint32_t seq_hash = 0x504d4331U;

    int pc = 0;
    int max_steps = 18;
    while (pc + 2 <= script_len && max_steps-- > 0) {
        uint8_t op = script[pc] & 7U;
        uint8_t arg0 = script[pc + 1];
        uint8_t arg1 = (pc + 2 < script_len) ? script[pc + 2] : 0U;
        pc += (pc + 2 < script_len) ? 3 : 2;
        wdt_budget -= 3;

        int rail = (int)(arg0 & 7U);
        switch (op) {
            case 0U: { /* RAIL_ENABLE with dependency mask check */
                uint8_t req = rail_deps[rail];
                int deps_ok = 1;
                for (int r = 0; r < 8; r++) {
                    if ((req & (1U << r)) != 0U && rail_st[r] != 1U) {
                        deps_ok = 0;
                        break;
                    }
                }
                if (!deps_ok) {
                    rail_st[rail] = 2U;
                    ring_ev[ring_head & 15] = 0x01000000U | ((uint32_t)rail << 8) | req;
                    ring_head++;
                    ring_total++;
                } else {
                    pmc_ioc[0] = (uint8_t)rail;
                    pmc_ioc[1] = 1U;
                    int pr = sub_0010f710(pmc_fd, 0xc0605001U, pmc_ioc);
                    if (pr < 0) {
                        rail_st[rail] = 2U;
                        ring_ev[ring_head & 15] = 0x02000000U | (uint32_t)rail;
                        ring_head++;
                        ring_total++;
                    } else {
                        rail_st[rail] = 1U;
                        seq_hash ^= (uint32_t)pr + rail_mv[rail];
                    }
                }
                break;
            }
            case 1U: { /* RAIL_DISABLE checking reverse dependents */
                int blocked = 0;
                for (int r = 0; r < 8; r++) {
                    if (rail_st[r] == 1U && (rail_deps[r] & (1U << rail)) != 0U) {
                        blocked = 1;
                        break;
                    }
                }
                if (blocked) {
                    ring_ev[ring_head & 15] = 0x03000000U | (uint32_t)rail;
                    ring_head++;
                    ring_total++;
                } else {
                    rail_st[rail] = 0U;
                    pmc_ioc[0] = (uint8_t)rail;
                    pmc_ioc[1] = 0U;
                    sub_0010f710(pmc_fd, 0xc0605002U, pmc_ioc);
                    seq_hash ^= (uint32_t)(rail * 31 + 7);
                }
                break;
            }
            case 2U: { /* SET_VOLTAGE with ramp clamp */
                uint16_t want_mv = (uint16_t)(600U + (uint16_t)arg1 * 20U);
                int diff = (int)want_mv - (int)rail_mv[rail];
                if (diff > 500) want_mv = (uint16_t)(rail_mv[rail] + 500U);
                else if (diff < -500) want_mv = (uint16_t)(rail_mv[rail] - 500U);
                rail_mv[rail] = want_mv;
                memcpy(pmc_ioc + 8, &want_mv, sizeof(want_mv));
                int vr = sub_0010f710(pmc_fd, 0xc0605003U, pmc_ioc);
                if (vr >= 0) seq_hash = (seq_hash * 7U) ^ want_mv ^ (uint32_t)vr;
                break;
            }
            case 3U: { /* WDT_KICK */
                wdt_budget = 64 + (int)(arg1 & 0x3fU);
                seq_hash ^= (uint32_t)wdt_budget << 4;
                break;
            }
            case 4U: { /* WAIT_PGOOD poll */
                pmc_ioc[0] = (uint8_t)rail;
                int pg = sub_0010f710(pmc_fd, 0xc0605004U, pmc_ioc);
                uint32_t pgood_bits = 0;
                memcpy(&pgood_bits, pmc_ioc + 24, sizeof(pgood_bits));
                if (pg < 0 || (pgood_bits & 1U) == 0U) {
                    ring_ev[ring_head & 15] = 0x04000000U | ((uint32_t)rail << 8) | (pgood_bits & 0xffU);
                    ring_head++;
                    ring_total++;
                } else {
                    seq_hash += pgood_bits & 0x3ffU;
                }
                break;
            }
            case 5U: { /* THERMAL_CHECK */
                temp_c = 25 + (int)(arg0 & 0x7fU);
                if (temp_c > 95) {
                    for (int r = 7; r >= 2; r--) {
                        if (rail_st[r] == 1U) rail_mv[r] = (uint16_t)(rail_mv[r] - 50U);
                    }
                    ring_ev[ring_head & 15] = 0x05000000U | (uint32_t)temp_c;
                    ring_head++;
                    ring_total++;
                }
                seq_hash ^= (uint32_t)(temp_c * 19);
                break;
            }
            case 6U: { /* BROWNOUT_RECOVER: reverse-order shutdown of rails 7..1 */
                emergency_cnt++;
                for (int r = 7; r >= 1; r--) {
                    if (rail_st[r] != 0U) {
                        rail_st[r] = 0U;
                    }
                }
                ring_ev[ring_head & 15] = 0x06000000U | (uint32_t)emergency_cnt;
                ring_head++;
                ring_total++;
                seq_hash ^= 0xb007U;
                break;
            }
            default: { /* SNAPSHOT_LOG */
                uint32_t mask = 0;
                for (int r = 0; r < 8; r++) {
                    if (rail_st[r] == 1U) mask |= (1U << r);
                }
                int sr = sub_0010f750(mask, (uint32_t)ring_total, (uint32_t)(temp_c & 0xff));
                seq_hash ^= (uint32_t)sr;
                break;
            }
        }

        if (wdt_budget <= 0) {
            emergency_cnt++;
            ring_ev[ring_head & 15] = 0x07000000U | (uint32_t)(pc & 0xff);
            ring_head++;
            ring_total++;
            wdt_budget = 32;
        }
    }

    uint32_t on_mask = 0;
    for (int r = 0; r < 8; r++) {
        if (rail_st[r] == 1U) on_mask |= (1U << r);
    }
    int fin = sub_0010f750(on_mask, seq_hash, (uint32_t)ring_total);

    int lw = 0;
    int emit_n = (ring_total < 6) ? ring_total : 6;
    for (int i = 0; i < emit_n && lw + 4 <= log_cap - 8; i++) {
        uint32_t ev = ring_ev[(ring_head - emit_n + i) & 15];
        fault_log[lw++] = (uint8_t)(ev & 0xffU);
        fault_log[lw++] = (uint8_t)((ev >> 8) & 0xffU);
        fault_log[lw++] = (uint8_t)((ev >> 16) & 0xffU);
        fault_log[lw++] = (uint8_t)((ev >> 24) & 0xffU);
    }
    if (lw + 6 <= log_cap) {
        fault_log[lw++] = (uint8_t)(on_mask & 0xffU);
        fault_log[lw++] = (uint8_t)(ring_total & 0xff);
        fault_log[lw++] = (uint8_t)(emergency_cnt & 0xff);
        fault_log[lw++] = (uint8_t)(temp_c & 0xff);
        fault_log[lw++] = (uint8_t)(fin & 0xff);
        fault_log[lw++] = (uint8_t)((fin >> 8) & 0xff);
    }
    return (int)(((uint32_t)fin ^ seq_hash ^ (on_mask << 12)) & 0x7fffffffU);
}
""",
        is_dev=True,
        extra_deps="""
extern int sub_0010f710(int pmc_fd, uint32_t req, void *arg);
extern int sub_0010f750(uint32_t rail_mask, uint32_t fault_info, uint32_t aux);
""",
        mock_impl_c="""
int sub_0010f710(int pmc_fd, uint32_t req, void *arg) {
    uint8_t *p = (uint8_t *)arg;
    if (!p) return -1;
    uint32_t pg = ((uint32_t)p[0] * 13U) ^ ((uint32_t)p[1] << 3) ^ (req & 0xffU) ^ (uint32_t)(pmc_fd & 0xff);
    memcpy(p + 24, &pg, sizeof(pg));
    __rosetta_trace_record(0xf710U, (uint64_t)(uint32_t)pmc_fd, (uint64_t)req, (uint64_t)(pg & 0xffffU));
    return (pmc_fd < 0) ? -1 : (int)(pg & 0xffU);
}
int sub_0010f750(uint32_t rail_mask, uint32_t fault_info, uint32_t aux) {
    __rosetta_trace_record(0xf750U, (uint64_t)rail_mask, (uint64_t)fault_info, (uint64_t)aux);
    return (int)(((rail_mask * 37U) ^ fault_info ^ (aux << 5)) & 0x7fffU);
}
""",
        stack_protector=False,
        callee_role_hints={
            "sub_0010f710": "PMC power-rail ioctl over 96-byte stack struct (+24 pgood)",
            "sub_0010f750": "logs power-domain rail mask and fault ring summary",
        },
        tags=["large_firmware_handlers", "power_sequencer", "aarch64_large", "firmware_v9_heldout"],
    ))

    return items


# =============================================================================
# Family 8: bitmask_canary_and_crash_parity (2 eval + 2 dev)
# =============================================================================

def _family8_eval() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 8E-1: Bitmask flag decoder with stack canary
    items.append(_entry(
        "fwev_bm_pcie_flags",
        "bitmask_canary_and_crash_parity",
        "decode_pcie_link_flags",
        """
int decode_pcie_link_flags(uint32_t cap_reg, char *dst_text, int dst_cap) {
    if (!dst_text || dst_cap < 8) return -1;
    static const uint32_t masks[9] = {
        0x00000001U, 0x00000004U, 0x00000010U, 0x00000040U, 0x00000100U,
        0x00000400U, 0x00001000U, 0x00004000U, 0x00010000U
    };
    static const char *names[9] = {
        "ASPM_L0S", "ASPM_L1", "CLKPM", "SLOT_CLK", "DLL_ACT",
        "RETRAIN", "ARI_FWD", "ATOMIC", "LTR_EN"
    };

    char scratch[160];
    int gen = (int)((cap_reg >> 20) & 7U) + 1;
    int lanes = 1 << (int)((cap_reg >> 24) & 3U);
    int w = snprintf(scratch, sizeof(scratch), "GEN%d_x%d:", gen, lanes);
    if (w < 0 || w >= (int)sizeof(scratch)) return -2;

    int added = 0;
    for (int i = 0; i < 9; i++) {
        if ((cap_reg & masks[i]) == 0U) continue;
        int n = snprintf(scratch + w, sizeof(scratch) - (size_t)w, "%s%s", added > 0 ? "|" : "", names[i]);
        if (n < 0 || w + n >= (int)sizeof(scratch)) break;
        w += n;
        added++;
    }

    int cp = (w < dst_cap - 1) ? w : (dst_cap - 1);
    memcpy(dst_text, scratch, (size_t)cp);
    dst_text[cp] = '\\0';
    return cp;
}
""",
        stack_protector=True,
        tags=["bitmask_canary_and_crash_parity", "pcie_flags", "firmware_v9_heldout"],
    ))

    # 8E-2: Crash-Parity eval (deliberate CWE-787 stack overflow when payload_len > 40)
    items.append(_entry(
        "fwev_cp_stage_burst",
        "bitmask_canary_and_crash_parity",
        "stage_can_diag_burst",
        """
int stage_can_diag_burst(const uint8_t *payload, int payload_len, uint32_t xor_key) {
    if (!payload || payload_len <= 0) return -1;
    uint8_t local_stage[20];
    uint8_t mask = (uint8_t)(xor_key & 0xffU);
    /* Deliberate CWE-787: writes payload_len bytes into fixed 20-byte stack buffer */
    for (int idx = 0; idx < payload_len; idx++) {
        local_stage[idx] = (uint8_t)(payload[idx] ^ mask);
    }
    int check_lim = (payload_len < 20) ? payload_len : 20;
    uint32_t digest = xor_key & 0xffffU;
    for (int k = 0; k < check_lim; k++) {
        digest = (digest * 17U) + local_stage[k];
    }
    return (int)(digest & 0x7fffffffU);
}
""",
        stack_protector=False,
        crash_inputs_args=[
            [[11] * 32, 32, 0x25],
            [[22] * 28, 28, 0x7a],
        ],
        tags=["bitmask_canary_and_crash_parity", "crash_parity", "firmware_v9_heldout"],
    ))

    return items


def _family8_dev() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 8D-1: Stack-canary uppercase colon-hex digest formatter
    items.append(_entry(
        "fwdev_bm_hash_fmt",
        "bitmask_canary_and_crash_parity",
        "render_fw_hash_record",
        """
int render_fw_hash_record(uint32_t slot_id, const uint8_t *hash_bytes, int hash_len, char *out_str, int out_cap) {
    if (!hash_bytes || !out_str || out_cap < 20) return -1;
    static const char hex_lut[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'A', 'B', 'C', 'D', 'E', 'F'
    };
    int take = hash_len;
    if (take < 0) take = 0;
    if (take > 28) take = 28;

    char formatted[96];
    int p = 0;
    for (int i = 0; i < take; i++) {
        if (i > 0) formatted[p++] = ':';
        formatted[p++] = hex_lut[(hash_bytes[i] >> 4) & 0x0fU];
        formatted[p++] = hex_lut[hash_bytes[i] & 0x0fU];
    }
    formatted[p] = '\\0';

    int n = snprintf(out_str, (size_t)out_cap, "[slot=0x%04x len=%d] %s", slot_id & 0xffffU, take, formatted);
    return (n < 0) ? -2 : n;
}
""",
        is_dev=True,
        stack_protector=True,
        tags=["bitmask_canary_and_crash_parity", "hex_canary", "firmware_v9_heldout"],
    ))

    # 8D-2: Crash-Parity dev (deliberate CWE-125 unchecked bank*2 + sel LUT read)
    items.append(_entry(
        "fwdev_cp_calib_oob",
        "bitmask_canary_and_crash_parity",
        "fetch_calib_lut_entry",
        """
int fetch_calib_lut_entry(const uint16_t *lut, int lut_len, int mode, int sel) {
    if (!lut || lut_len < 4 || mode < 0 || sel < 0) return -1;
    /* Deliberate CWE-125: computes (mode * 2) + sel without checking < lut_len */
    int pos = mode * 2 + sel;
    uint16_t val = lut[pos];
    return (int)val + (mode << 4) + sel;
}
""",
        is_dev=True,
        stack_protector=False,
        crash_inputs_args=[
            [[100, 200, 300, 400], 4, 8, 5],
            [[10, 20, 30, 40, 50, 60], 6, 12, 3],
        ],
        tags=["bitmask_canary_and_crash_parity", "crash_parity", "firmware_v9_heldout"],
    ))

    return items


# =============================================================================
# Public API
# =============================================================================

def get_fw_eval_bases() -> list[dict[str, Any]]:
    return (
        _family1_eval()
        + _family2_eval()
        + _family3_eval()
        + _family4_eval()
        + _family5_eval()
        + _family6_eval()
        + _family7_eval()
        + _family8_eval()
    )


def get_fw_dev_bases() -> list[dict[str, Any]]:
    return (
        _family1_dev()
        + _family2_dev()
        + _family3_dev()
        + _family4_dev()
        + _family5_dev()
        + _family6_dev()
        + _family7_dev()
        + _family8_dev()
    )


if __name__ == "__main__":
    ev = get_fw_eval_bases()
    dv = get_fw_dev_bases()
    print(f"fw_v9_eval: eval={len(ev)}, dev={len(dv)}")

"""Security figures: crash absence (with compiled/total denominators) and independent Qwen3.8-27B ASan-verified PoCs."""

from __future__ import annotations

from style import (
    BLUE, BLUE_SOFT, FS_LABEL, FS_TICK, GRAY1, GRAY2, GRAY3, GRAY4, INK, MUTED, ORANGE, ORANGE_SOFT,
    PDATA, SEC, SUPP, TEXT, Linear, Svg, grid_x, legend, text_width,
)

CVE_N = 48  # CVE-modeled vulnerable builds


def build_crash_absence() -> None:
    M = PDATA["models"]
    gray, fast, plus = (GRAY1, GRAY3), (BLUE_SOFT, BLUE), (ORANGE_SOFT, ORANGE)
    rows = [
        ("LLM4Decompile-6.7B", M["llm4decompile_6.7b_v2_full"], gray),
        ("AutoDecompiler-6.7B", M["autodecompiler_6.7b_pscode_full"], gray),
        ("SK2Decompile-6.7B", M["sk2decompile_6.7b_full"], gray),
        ("Rosetta-Fast (e = 0)", M["v4_direct_s40_8bench_nosig_1shot"], fast),
        ("GPT-6 Astra (thinking: medium)", M["omp_astra_ood_nosig_1shot"], gray),
        ("Claude Opus 5.5 (thinking: medium)", M["omp_opus55_ood_nosig_1shot"], gray),
        ("Base (e = 0.95, no RL)", M["base_plus_ood_e95"], gray),
        ("Rosetta (e = 0.95)", M["rosetta_v8_s45_8bench_e95"], plus),
    ]

    row_h, bar_h, pair_gap = 20.0, 6.0, 2.2
    top = 22.0
    lx = max(text_width(l, FS_LABEL, True) for l, _, _ in rows) + 2.0
    x0 = lx + 6.0
    W = 468.0
    sx = Linear(0, 50, x0, W - 56.0)
    bottom = top + len(rows) * row_h
    H = bottom + 22.0
    s = Svg(W, H)

    legend(s, sx(50), 8.0, [
        ("bar", GRAY1, "Crash-Parity (of compiling builds)"),
        ("bar", GRAY3, "RealWorld-CVE (of compiling builds)"),
    ], anchor="end")
    grid_x(s, sx, [0, 10, 20, 30, 40, 50], top - 3, bottom, fmt=lambda v: f"{v:g}%", base=0)

    for i, (label, m, (soft, full)) in enumerate(rows):
        cy = top + i * row_h + row_h / 2
        ours = full != GRAY3
        s.text(lx, cy + FS_LABEL * 0.35, label, size=FS_LABEL, anchor="end", fill=INK if ours else TEXT,
               bold=full == ORANGE)
        cp_m = m["crash_parity"]
        rw_m = m["realworld_cve"]
        for val, ca_k, cp_n, color, by, lab_fill in (
            (float(cp_m["ca_pct"] or 0.0), int(cp_m["ca_k"]), int(cp_m["cp_n"]), soft, cy - pair_gap / 2 - bar_h, MUTED),
            (float(rw_m["ca_pct"] or 0.0), int(rw_m["ca_k"]), int(rw_m["cp_n"]), full, cy + pair_gap / 2, full if ours else MUTED),
        ):
            w = sx(val) - x0
            if w > 0:
                s.rect(x0, by, w, bar_h, fill=color, rx=0.8)
            s.text(x0 + w + 3.0, by + bar_h / 2 + FS_TICK * 0.32, f"{val:.1f}% ({ca_k}/{cp_n})", size=FS_TICK, fill=lab_fill)

    s.text((x0 + sx(50)) / 2, bottom + 18, "Crash absence among compiling builds (%, lower preserves more bugs)", size=FS_LABEL, fill=TEXT,
           anchor="middle")
    s.save("fig_crash_absence")


def build_poc() -> None:
    sa = SEC["systems"]
    n_vuln = int(SEC.get("n_vulnerable", 108))

    def audit(key: str) -> tuple[int, float]:
        s = sa[key]
        tp, fp = int(s["tp"]), int(s["fp"])
        prec = tp / max(tp + fp, 1)
        rec = tp / float(n_vuln)
        f1 = 100.0 * (2 * prec * rec / max(prec + rec, 1e-9))
        return int(s["poc_verified_count"]), round(f1, 1)

    base, ref, ours, comp = "base", "ref", "ours", "comp"
    repair_key = (
        "rosetta_v8_s45_8bench_repair3_blind"
        if "rosetta_v8_s45_8bench_repair3_blind" in sa
        else "rosetta_v8_s45_8bench_repair3"
    )
    repair_label = (
        "Rosetta-Repair (blind 3-turn)"
        if repair_key.endswith("_blind")
        else "Rosetta-Repair (3-turn)"
    )
    groups = [
        [
            ("Raw Ghidra", *audit("raw_ghidra"), GRAY1, base),
            ("LLM4Decompile-6.7B", *audit("llm4decompile_6.7b_v2_full"), GRAY2, base),
            ("AutoDecompiler-6.7B", *audit("autodecompiler_6.7b_pscode_full"), GRAY2, base),
            ("SK2Decompile-6.7B", *audit("sk2decompile_6.7b_full"), GRAY2, base),
            ("Base (e = 0.95, no RL)", *audit("base_plus_ood_e95"), GRAY3, base),
            ("Rosetta (e = 0.55)", *audit("rosetta_v8_s45_8bench_e55"), ORANGE, ours),
            ("Rosetta (e = 0.95)", *audit("rosetta_v8_s45_8bench_e95"), ORANGE, ours),
            ("GPT-6 Astra (thinking: medium)", *audit("omp_astra_ood_nosig_1shot"), GRAY4, base),
            ("Claude Opus 5.5 (thinking: medium)", *audit("omp_opus55_ood_nosig_1shot"), GRAY4, base),
        ],
        [
            ("Ground-truth source C (no comments)", *audit("ground_truth_ref"), GRAY4, ref),
            (repair_label, *audit(repair_key), BLUE, comp),
        ],
    ]
    best_blind = max(k for _, k, _, _, kind in groups[0] if kind == ours)
    gt_k = int(sa["ground_truth_ref"]["poc_verified_count"])

    row_h, bar_h, group_gap = 12.0, 7.0, 5.5
    top = 18.0
    lx = max(text_width(r[0], FS_LABEL, True) for g in groups for r in g) + 2.0
    x0 = lx + 6.0
    W = 468.0
    f1_x = W - 2.0
    sx = Linear(0, 108, x0, f1_x - 32.0)
    n_rows = sum(len(g) for g in groups)
    bottom = top + n_rows * row_h + (len(groups) - 1) * group_gap
    H = bottom + 22.0
    s = Svg(W, H)

    grid_x(s, sx, [0, 20, 40, 60, 80, 100], top - 3, bottom, base=0)
    gx = sx(gt_k)
    s.text(gx, top - 6, f"Ground truth ({gt_k})", size=FS_TICK, fill=MUTED, anchor="middle")
    s.text(f1_x, top - 6, "F1", size=FS_TICK, fill=MUTED, anchor="end")
    line_y = top - 3

    y = top
    for gi, group in enumerate(groups):
        for label, k, f1, color, kind in group:
            cy = y + row_h / 2
            mine = kind in (ours, comp)
            is_best = kind == ours and k == best_blind
            s.text(lx, cy + FS_LABEL * 0.35, label, size=FS_LABEL, anchor="end",
                   fill=INK if mine else TEXT, bold=is_best)
            w = sx(k) - x0
            if kind == ref:
                s.rect(x0, cy - bar_h / 2, w, bar_h, fill="#ffffff", stroke=GRAY3, width=0.6, dash="2 1.4", rx=1)
            else:
                s.rect(x0, cy - bar_h / 2, w, bar_h, fill=color, rx=1)
            lab = f"{k} / {n_vuln}"
            lab_x = x0 + w + 3.5
            s.text(lab_x, cy + FS_TICK * 0.35, lab, size=FS_TICK, fill=color if mine else MUTED, bold=is_best)
            if lab_x - 1.5 <= gx <= lab_x + text_width(lab, FS_TICK, is_best) + 1.5:
                s.line(gx, line_y, gx, cy - 4.5, stroke=GRAY4, width=0.6, dash="2 1.6")
                line_y = cy + 4.5
            s.text(f1_x, cy + FS_TICK * 0.35, f"{f1:.1f}%", size=FS_TICK, fill=MUTED, anchor="end")
            y += row_h
        y += group_gap if gi < len(groups) - 1 else 0
    s.line(gx, line_y, gx, bottom, stroke=GRAY4, width=0.6, dash="2 1.6")

    s.text((x0 + sx(108)) / 2, bottom + 18, f"Symbolized func0 ASan-verified PoCs (out of {n_vuln}, Qwen3.8-27B auditor)", size=FS_LABEL,
           fill=TEXT, anchor="middle")
    s.save("fig_poc")


if __name__ == "__main__":
    build_crash_absence()
    build_poc()

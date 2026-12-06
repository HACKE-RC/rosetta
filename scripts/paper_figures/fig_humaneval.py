"""HumanEval-Decompile figures: single-pass comparison bars and per-optimization-level lines."""

from __future__ import annotations

from style import (
    AXIS, BLUE, FS_LABEL, FS_TICK, GRAY2, GRAY3, GRID, INK, MUTED, ORANGE, PDATA, TEXT,
    Linear, Svg, grid_x, grid_y, legend, spread, text_width,
)


def _effort() -> tuple[dict, dict, dict]:
    es = PDATA["v4_effort_scaling"]
    tb = {r["tag"]: r for r in es["track_b"]}
    ta = {r["tag"]: r for r in es["track_a"]}
    return es, tb, ta


def build_humaneval() -> None:
    es, tb, ta = _effort()
    models = PDATA["models"]
    anc = {a["id"]: a for a in PDATA["published_sota_anchors"]}

    local, published, ours = "local", "published", "ours"
    groups = [
        [
            ("LLM4Decompile-6.7B (Ghidra)", models["llm4decompile_6.7b_v2_full"]["humaneval_fullabi"]["re_exe_pct2"], GRAY2, local),
            ("SK2Decompile-6.7B (Ghidra)", models["sk2decompile_6.7b_full"]["humaneval_fullabi"]["re_exe_pct2"], GRAY2, local),
            ("Base (e = 0.95, no RL)", es["controls"]["base_plus_track_b_e95"]["re_exe_pct"], GRAY2, local),
            ("Base (e = 0.35, no RL)", es["controls"]["base_plus_track_b_e35"]["re_exe_pct"], GRAY2, local),
        ],
        [
            ("GPT-5.6 (IDA Pro)", anc["gpt56_ida"]["re_exe_pct"], GRAY3, published),
            ("AutoDecompiler-30B (Ghidra, 3-turn)", anc["autodecompiler_30b"]["re_exe_pct"], GRAY3, published),
            ("Codex (IDA Pro)", anc["codex_ida"]["re_exe_pct"], GRAY3, published),
            ("SK2Decompile-6.7B (IDA Pro)", anc["sk2decompile_6.7b_ida"]["re_exe_pct"], GRAY3, published),
            ("DeepSeek-V4 (IDA Pro)", anc["deepseek_v4_ida"]["re_exe_pct"], GRAY3, published),
        ],
        [
            ("Rosetta-Fast (e = 0)", tb["v4_direct_s40_track_b_nosig_1shot"]["re_exe_pct"], BLUE, ours),
            ("Rosetta Track A (e = 0.95)", ta["rosetta_v8_s45_8bench_e95"]["re_exe_pct"], BLUE, ours),
            ("Rosetta (e = 0.35)", tb["rosetta_v8_s45_track_b_e35"]["re_exe_pct"], ORANGE, ours),
            ("Rosetta (e = 0.55)", tb["rosetta_v8_s45_track_b_e55"]["re_exe_pct"], ORANGE, ours),
            ("Rosetta (e = 0.95)", tb["rosetta_v8_s45_track_b_e95"]["re_exe_pct"], ORANGE, ours),
        ],
    ]
    best = max(v for g in groups for _, v, _, kind in g if kind == ours)

    W = 468.0
    row_h, bar_h, group_gap = 11.6, 6.8, 5.0
    top = 20.0
    lx, x0 = 140.0, 146.0
    sx = Linear(0, 100, x0, 446.0)
    n_rows = sum(len(g) for g in groups)
    bottom = top + n_rows * row_h + (len(groups) - 1) * group_gap
    H = bottom + 22.0
    s = Svg(W, H)

    legend(s, sx(100), 8.0, [
        ("bar", ORANGE, "Rosetta (Track B)"),
        ("bar", BLUE, "Rosetta-Fast, Track A"),
        ("bar", GRAY2, "Local open baselines"),
        ("bar-outline", GRAY3, "Published (IDA Pro or multi-turn)"),
    ], anchor="end")
    grid_x(s, sx, [0, 20, 40, 60, 80, 100], top - 3, bottom, fmt=lambda v: f"{v:g}%", base=0)

    y = top
    ref_y = None
    for gi, group in enumerate(groups):
        for label, val, color, kind in group:
            cy = y + row_h / 2
            is_best = kind == ours and val == best and label.endswith("0.95)")
            s.text(lx, cy + FS_LABEL * 0.35, label, size=FS_LABEL, anchor="end",
                   fill=INK if kind == ours else TEXT, bold=is_best)
            w = sx(val) - x0
            if kind == published:
                s.rect(x0, cy - bar_h / 2, w, bar_h, fill="#ffffff", stroke=color, width=0.6, dash="2 1.4", rx=1)
            else:
                s.rect(x0, cy - bar_h / 2, w, bar_h, fill=color, rx=1)
            s.text(x0 + w + 3.5, cy + FS_TICK * 0.35, f"{val:.1f}%", size=FS_TICK,
                   fill=color if kind == ours else MUTED, bold=is_best)
            if label.startswith("DeepSeek-V4"):
                ref_y, ref_x = cy + bar_h / 2, sx(val)
            y += row_h
        y += group_gap if gi < len(groups) - 1 else 0
    if ref_y is not None:
        s.line(ref_x, ref_y, ref_x, bottom, stroke=GRAY3, width=0.6, dash="2 1.6")

    s.text((x0 + sx(100)) / 2, bottom + 18, "Re-executability on HumanEval-Decompile (%)", size=FS_LABEL,
           fill=TEXT, anchor="middle")
    s.save("fig_humaneval")


def build_opt_levels() -> None:
    es, tb, ta = _effort()
    sk2 = PDATA["models"]["sk2decompile_6.7b_full"]["humaneval_fullabi"]["by_opt"]
    base_hi = es["controls"]["base_plus_track_b_e95"]["by_opt"]
    base_lo = es["controls"]["base_plus_track_b_e35"]["by_opt"]
    opts = ["O0", "O1", "O2", "O3"]

    series = [
        ("Rosetta (e = 0.95)", [tb["rosetta_v8_s45_track_b_e95"]["by_opt"][o]["re_exe_pct"] for o in opts], ORANGE, 1.6, None, True),
        ("Rosetta (e = 0.35)", [tb["rosetta_v8_s45_track_b_e35"]["by_opt"][o]["re_exe_pct"] for o in opts], ORANGE, 1.0, "3 2", False),
        ("Base (e = 0.35, no RL)", [base_lo[o]["re_exe_pct"] for o in opts], GRAY2, 1.0, "3 2", False),
        ("Rosetta Track A (e = 0.95)", [ta["rosetta_v8_s45_8bench_e95"]["by_opt"][o]["re_exe_pct"] for o in opts], BLUE, 1.0, "3 2", False),
        ("Rosetta-Fast (e = 0)", [tb["v4_direct_s40_track_b_nosig_1shot"]["by_opt"][o]["re_exe_pct"] for o in opts], BLUE, 1.2, None, False),
        ("Base (e = 0.95, no RL)", [base_hi[o]["re_exe_pct"] for o in opts], GRAY2, 1.0, None, False),
        ("SK2Decompile-6.7B", [sk2[o]["ship_re_exe"] for o in opts], GRAY3, 1.0, None, False),
    ]

    W, H = 300.0, 176.0
    px0, px1 = 30.0, 160.0
    py0, py1 = 10.0, 156.0
    sx = Linear(0, 3, px0, px1)
    sy = Linear(40, 100, py1, py0)
    s = Svg(W, H)

    grid_y(s, sy, [40, 50, 60, 70, 80, 90, 100], px0 - 6, px1 + 6, fmt=lambda v: f"{v:g}%", base=40)
    for i, o in enumerate(opts):
        s.text(sx(i), py1 + 10, f"-{o}", size=FS_TICK, fill=MUTED, anchor="middle")

    for label, vals, color, width, dash, _ in reversed(series):
        pts = [(sx(i), sy(v)) for i, v in enumerate(vals)]
        s.polyline(pts, stroke=color, width=width, dash=dash)
        for x, y in pts:
            s.circle(x, y, 2.0 if width >= 1.5 else 1.6, fill=color, stroke="#ffffff", width=0.5)

    lead = series[0]
    s.text(sx(0), sy(lead[1][0]) - 5, f"{lead[1][0]:.1f}%", size=FS_TICK, fill=ORANGE, bold=True, anchor="middle")

    ends = [sy(vals[-1]) for _, vals, *_ in series]
    label_y = spread(ends, 8.4, lo=py0, hi=py1)
    tx = px1 + 12
    for (label, vals, color, _, _, bold), y_end, y_lab in zip(series, ends, label_y):
        if abs(y_lab - y_end) > 1.2:
            s.line(px1 + 3, y_end, tx - 2.5, y_lab, stroke=GRID if color == GRAY2 else AXIS, width=0.5)
        name_fill = MUTED if color in (GRAY2, GRAY3) else color
        s.spans(tx, y_lab + FS_TICK * 0.35, [
            (label, {"fill": name_fill, "bold": bold}),
            (f"  {vals[-1]:.1f}%", {"fill": MUTED}),
        ], size=FS_TICK)
    assert tx + max(text_width(f"{l}  {v[-1]:.1f}%", FS_TICK, b) for l, v, _, _, _, b in series) <= W, "end labels overflow"
    s.save("fig_opt_levels")


if __name__ == "__main__":
    build_humaneval()
    build_opt_levels()

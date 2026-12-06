"""HumanEval-Decompile figures: single-pass comparison bars (with 95% clustered CIs) and per-opt-level lines."""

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


def _ci_bounds(rec: dict) -> tuple[float, float] | None:
    ci = rec.get("ci95_re_exe_clustered") or rec.get("ci95_re_exe")
    if isinstance(ci, dict) and "ci95_lo" in ci and "ci95_hi" in ci:
        return float(ci["ci95_lo"]), float(ci["ci95_hi"])
    return None


def build_humaneval() -> None:
    es, tb, ta = _effort()
    models = PDATA["models"]
    anc = {a["id"]: a for a in PDATA["published_sota_anchors"]}

    local, published, ours = "local", "published", "ours"
    groups = [
        [
            ("Raw Ghidra 12.2 (Track B)", 49.85, GRAY2, local, None),
            ("LLM4Decompile-6.7B (Ghidra)", models["llm4decompile_6.7b_v2_full"]["humaneval_fullabi"]["re_exe_pct2"], GRAY2, local, None),
            ("SK2Decompile-6.7B (Ghidra)", models["sk2decompile_6.7b_full"]["humaneval_fullabi"]["re_exe_pct2"], GRAY2, local, None),
            ("Base (e = 0.95, no RL)", es["controls"]["base_plus_track_b_e95"]["re_exe_pct"], GRAY2, local, _ci_bounds(es["controls"]["base_plus_track_b_e95"])),
            ("Base (e = 0.35, no RL)", es["controls"]["base_plus_track_b_e35"]["re_exe_pct"], GRAY2, local, _ci_bounds(es["controls"]["base_plus_track_b_e35"])),
        ],
        [
            ("GPT-5.6 (IDA Pro)", anc["gpt56_ida"]["re_exe_pct"], GRAY3, published, None),
            ("AutoDecompiler-30B (Ghidra, 3-turn)", anc["autodecompiler_30b"]["re_exe_pct"], GRAY3, published, None),
            ("Codex (agent harness, pub.)", anc["codex_ida"]["re_exe_pct"], GRAY3, published, None),
            ("SK2Decompile-6.7B (IDA Pro)", anc["sk2decompile_6.7b_ida"]["re_exe_pct"], GRAY3, published, None),
            ("DeepSeek-V4 (IDA Pro, 1-pass)", anc["deepseek_v4_ida"]["re_exe_pct"], GRAY3, published, None),
        ],
        [
            ("Rosetta-Fast (e = 0)", tb["v4_direct_s40_track_b_nosig_1shot"]["re_exe_pct"], BLUE, ours, _ci_bounds(tb["v4_direct_s40_track_b_nosig_1shot"])),
            ("Rosetta Track A (e = 0.95)", ta["rosetta_v8_s45_8bench_e95"]["re_exe_pct"], BLUE, ours, _ci_bounds(ta["rosetta_v8_s45_8bench_e95"])),
            ("Rosetta (e = 0.35)", tb["rosetta_v8_s45_track_b_e35"]["re_exe_pct"], ORANGE, ours, _ci_bounds(tb["rosetta_v8_s45_track_b_e35"])),
            ("Rosetta (e = 0.55)", tb["rosetta_v8_s45_track_b_e55"]["re_exe_pct"], ORANGE, ours, _ci_bounds(tb["rosetta_v8_s45_track_b_e55"])),
            ("Rosetta (e = 0.95)", tb["rosetta_v8_s45_track_b_e95"]["re_exe_pct"], ORANGE, ours, _ci_bounds(tb["rosetta_v8_s45_track_b_e95"])),
        ],
    ]
    best = max(v for g in groups for _, v, _, kind, _ in g if kind == ours)

    W = 468.0
    row_h, bar_h, group_gap = 11.6, 6.8, 5.0
    top = 20.0
    lx, x0 = 144.0, 150.0
    sx = Linear(0, 100, x0, 444.0)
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

    # Full-height DeepSeek-V4 reference line (drawn behind bars so readers see Base above it also exceeds 72.0%)
    ref_x = sx(float(anc["deepseek_v4_ida"]["re_exe_pct"]))
    s.line(ref_x, top - 3, ref_x, bottom, stroke=GRAY3, width=0.65, dash="2 1.6")

    y = top
    for gi, group in enumerate(groups):
        for label, val, color, kind, ci in group:
            cy = y + row_h / 2
            is_best = kind == ours and val == best and label.endswith("0.95)")
            s.text(lx, cy + FS_LABEL * 0.35, label, size=FS_LABEL, anchor="end",
                   fill=INK if kind == ours else TEXT, bold=is_best)
            w = sx(val) - x0
            if kind == published:
                s.rect(x0, cy - bar_h / 2, w, bar_h, fill="#ffffff", stroke=color, width=0.6, dash="2 1.4", rx=1)
            else:
                s.rect(x0, cy - bar_h / 2, w, bar_h, fill=color, rx=1)
            val_x = x0 + w + 3.5
            if ci is not None:
                lo, hi = ci
                x_lo, x_hi = sx(lo), sx(hi)
                s.line(x_lo, cy, x_hi, cy, stroke=INK, width=0.75)
                s.line(x_lo, cy - 2.0, x_lo, cy + 2.0, stroke=INK, width=0.75)
                s.line(x_hi, cy - 2.0, x_hi, cy + 2.0, stroke=INK, width=0.75)
                val_x = max(val_x, x_hi + 3.0)
            s.text(val_x, cy + FS_TICK * 0.35, f"{val:.1f}%", size=FS_TICK,
                   fill=color if kind == ours else MUTED, bold=is_best)
            y += row_h
        y += group_gap if gi < len(groups) - 1 else 0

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
        ("Rosetta (e = 0.55)", [tb["rosetta_v8_s45_track_b_e55"]["by_opt"][o]["re_exe_pct"] for o in opts], ORANGE, 1.2, "4 2", False),
        ("Rosetta (e = 0.35)", [tb["rosetta_v8_s45_track_b_e35"]["by_opt"][o]["re_exe_pct"] for o in opts], ORANGE, 0.9, "1.5 1.8", False),
        ("Base (e = 0.35, no RL)", [base_lo[o]["re_exe_pct"] for o in opts], GRAY2, 1.0, "3 2", False),
        ("Rosetta Track A (e = 0.95)", [ta["rosetta_v8_s45_8bench_e95"]["by_opt"][o]["re_exe_pct"] for o in opts], BLUE, 1.0, "3 2", False),
        ("Rosetta-Fast (e = 0)", [tb["v4_direct_s40_track_b_nosig_1shot"]["by_opt"][o]["re_exe_pct"] for o in opts], BLUE, 1.2, None, False),
        ("Base (e = 0.95, no RL)", [base_hi[o]["re_exe_pct"] for o in opts], GRAY2, 1.0, None, False),
        ("SK2Decompile-6.7B", [sk2[o]["ship_re_exe"] for o in opts], GRAY3, 1.0, None, False),
    ]

    W, H = 312.0, 190.0
    px0, px1 = 38.0, 168.0
    py0, py1 = 12.0, 158.0
    sx = Linear(0, 3, px0, px1)
    sy = Linear(40, 100, py1, py0)
    s = Svg(W, H)

    grid_y(s, sy, [40, 50, 60, 70, 80, 90, 100], px0 - 6, px1 + 6, fmt=lambda v: f"{v:g}%", base=40)
    for i, o in enumerate(opts):
        s.text(sx(i), py1 + 11, f"-{o}", size=FS_TICK, fill=MUTED, anchor="middle")
    s.text((px0 + px1) / 2, py1 + 24, "Compiler optimization level", size=FS_LABEL, fill=TEXT, anchor="middle")
    s.text(10.0, (py0 + py1) / 2, "Re-executability (%)", size=FS_LABEL, fill=TEXT, anchor="middle", rotate=-90)

    for label, vals, color, width, dash, _ in reversed(series):
        pts = [(sx(i), sy(v)) for i, v in enumerate(vals)]
        s.polyline(pts, stroke=color, width=width, dash=dash)
        for x, y in pts:
            s.circle(x, y, 2.0 if width >= 1.5 else 1.5, fill=color, stroke="#ffffff", width=0.5)

    # Annotate top -O0 value accurately (e=0.55 / e=0.35 tie at 93.3% > e=0.95 92.7%)
    top_o0 = max(v[0] for _, v, *_ in series[:3])
    s.text(sx(0) + 4, sy(top_o0) - 5.5, f"-O0 peak: {top_o0:.1f}%", size=FS_TICK, fill=ORANGE, bold=True, anchor="start")

    ends = [sy(vals[-1]) for _, vals, *_ in series]
    label_y = spread(ends, 8.6, lo=py0, hi=py1)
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

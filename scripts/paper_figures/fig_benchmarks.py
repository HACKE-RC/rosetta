"""Eight-benchmark figures: per-benchmark dot plot and accuracy-vs-tokens Pareto ladders."""

from __future__ import annotations

from style import (
    AXIS, BLUE, FS_LABEL, FS_TICK, GRAY2, GRAY3, GRAY4, HAIRLINE, INK, MUTED, ORANGE, PDATA, TEXT,
    Linear, Log, Svg, grid_x, grid_y, legend, legend_width, panel_title,
)

W = 468.0


def _cross(s: Svg, x: float, y: float, r: float, color: str) -> None:
    s.line(x - r, y - r, x + r, y + r, stroke=color, width=1.1, cap="round")
    s.line(x - r, y + r, x + r, y - r, stroke=color, width=1.1, cap="round")


def _k(tokens: float) -> str:
    return f"{tokens / 1000:.1f}K"


def build_benchmarks() -> None:
    M = PDATA["models"]
    splits = [
        ("humaneval_fullabi", "HumanEval (Track A)"),
        ("mbpp", "MBPP"),
        ("github2025", "GitHub-2025"),
        ("exebench_test", "ExeBench"),
        ("zerocontam", "Zero-Contam"),
        ("crash_parity", "Crash-Parity"),
        ("arm64_cross_isa", "ARM64"),
        ("realworld_cve", "RealWorld-CVE"),
        ("POOLED", "Pooled"),
    ]
    lead = "rosetta_v8_s45_8bench_e95"
    repair_tag = (
        "rosetta_v8_s45_8bench_repair3_blind"
        if "rosetta_v8_s45_8bench_repair3_blind" in M
        else "rosetta_v8_s45_8bench_repair3"
    )
    base_tag = (
        "base_plus_8bench_e35"
        if "base_plus_8bench_e35" in M
        else ("base_plus_8bench_e95" if "base_plus_8bench_e95" in M else "base_8bench_nosig_1shot_think8k")
    )
    series = [
        ("raw_ghidra", "Raw Ghidra", GRAY2, "circle", 2.3),
        ("sk2decompile_6.7b_full", "SK2Decompile-6.7B", GRAY4, "square", 2.1),
        (base_tag, "Base (BF, no RL)", GRAY3, "triangle", 2.2),
        ("v4_direct_s40_8bench_nosig_1shot", "Rosetta-Fast", BLUE, "circle", 2.3),
        (repair_tag, "Rosetta-Repair (blind)", BLUE, "diamond", 2.3),
        (lead, "Rosetta (e = 0.95)", ORANGE, "circle", 2.9),
    ]

    def value(tag: str, key: str) -> float:
        rec = M[tag][key]
        if key != "POOLED":
            return float(rec["fuzz_pct"])
        v = rec.get("fuzz_pct2")
        return float(v if v is not None else rec["fuzz_pct"])

    row_h, group_gap = 15.5, 6.0
    top = 30.0
    lx, x0, x1 = 98.0, 106.0, 424.0
    vx = W - 4.0
    sx = Linear(20, 100, x0, x1)
    bottom = top + len(splits) * row_h + group_gap
    H = bottom + 26.0
    s = Svg(W, H)

    items = [("dot" if k == "circle" else k, c, lbl) for _, lbl, c, k, _ in series]
    legend(s, W / 2, 8.0, items, gap=7.5, anchor="middle")
    assert legend_width(items, gap=7.5) <= W - 4, "legend overflows"

    grid_x(s, sx, [20, 40, 60, 80, 100], top - 4, bottom, fmt=lambda v: f"{v:g}%")
    s.text(vx, top - 3, "Rosetta", size=FS_TICK, fill=ORANGE, anchor="end")

    for i, (key, name) in enumerate(splits):
        is_pool = key == "POOLED"
        cy = top + i * row_h + row_h / 2 + (group_gap if is_pool else 0)
        n = M[lead][key]["n_rows"] if is_pool else M[lead][key]["fuzz_n"]
        s.spans(lx, cy + FS_LABEL * 0.35, [
            (name, {"fill": INK if is_pool else TEXT, "bold": is_pool}),
            (f"  {n:,}", {"fill": MUTED}),
        ], size=FS_LABEL, anchor="end")

        vals = [(tag, value(tag, key), color, kind, r) for tag, _, color, kind, r in series]
        xs = [sx(v) for _, v, *_ in vals]
        s.line(min(xs), cy, max(xs), cy, stroke=HAIRLINE, width=1.0)

        # Dodge threshold >= 5.8 pt (> 2*r_max) so no two markers ever collide
        dodge: dict[str, float] = {}
        order = sorted(vals, key=lambda t: t[1])
        clusters: list[list[tuple]] = []
        for t in order:
            if clusters and sx(t[1]) - sx(clusters[-1][-1][1]) < 5.8:
                clusters[-1].append(t)
            else:
                clusters.append([t])
        for c in clusters:
            if len(c) > 1:
                rest = [t for t in c if t[0] != lead]
                if len(rest) < len(c):
                    offsets = [-4.6, 4.6, -8.4, 8.4]
                    for j, t in enumerate(rest):
                        dodge[t[0]] = offsets[j % len(offsets)]
                else:
                    for j, t in enumerate(rest):
                        dodge[t[0]] = (j - (len(c) - 1) / 2) * 4.8

        for tag, v, color, kind, r in vals:
            y = cy + dodge.get(tag, 0.0)
            s.marker(kind, sx(v), y, r, fill=color, stroke="#ffffff", width=0.6)

        lv = value(lead, key)
        s.text(vx, cy + FS_TICK * 0.35, f"{lv:.1f}", size=FS_TICK, fill=ORANGE, anchor="end", bold=is_pool)

    s.text((x0 + x1) / 2, bottom + 20, "Strict differential-fuzz exact match (%)", size=FS_LABEL,
           fill=TEXT, anchor="middle")
    s.save("fig_benchmarks")


def build_pareto() -> None:
    es = PDATA["v4_effort_scaling"]
    tb = {r["tag"]: r for r in es["track_b"]}
    ta = {r["tag"]: r for r in es["track_a"]}
    b8 = {r["tag"]: r for r in es["bench8"]}
    models = PDATA["models"]
    base_tb_lo = es["controls"]["base_plus_track_b_e35"]
    base_tb_hi = es["controls"]["base_plus_track_b_e95"]
    base_8_tag = (
        "base_plus_8bench_e35"
        if "base_plus_8bench_e35" in models
        else ("base_plus_8bench_e95" if "base_plus_8bench_e95" in models else "base_8bench_nosig_1shot_think8k")
    )
    base_8 = models[base_8_tag]["POOLED"]
    repair_tag = (
        "rosetta_v8_s45_8bench_repair3_blind"
        if "rosetta_v8_s45_8bench_repair3_blind" in models
        else "rosetta_v8_s45_8bench_repair3"
    )
    rrep_8 = models[repair_tag]["POOLED"]
    sk2_8 = models["sk2decompile_6.7b_full"]["POOLED"]
    ds_v4 = {a["id"]: a for a in PDATA["published_sota_anchors"]}["deepseek_v4_ida"]

    pw, top, ph = 180.0, 22.0, 152.0
    bottom = top + ph
    H = bottom + 30.0
    pa, pb = 34.0, 278.0
    s = Svg(W, H)
    sy = Linear(48, 96, bottom, top)

    def frame(px: float, letter: str, title: str, y_title: str) -> Log:
        sx = Log(150, 25000, px, px + pw)
        panel_title(s, px - 28, 9.0, letter, title)
        grid_y(s, sy, [50, 60, 70, 80, 90], px, px + pw, fmt=lambda v: f"{v:g}%")
        grid_x(s, sx, [200, 500, 1000, 2000, 5000, 10000], top, bottom,
               fmt=lambda v: f"{v / 1000:g}K" if v >= 1000 else f"{v:g}")
        s.line(px, bottom, px + pw, bottom, stroke=AXIS, width=0.6)
        s.text(px + pw / 2, bottom + 21, "Generated tokens per function", size=FS_LABEL, fill=TEXT, anchor="middle")
        s.text(px - 24, (top + bottom) / 2, y_title, size=FS_LABEL, fill=TEXT, anchor="middle", rotate=-90)
        return sx

    def label(x: float, y: float, where: str, parts: list[tuple[str, dict]]) -> None:
        dx, dy, anchor = {
            "ul": (-3.5, -4.5, "end"), "ur": (3.5, -4.5, "start"),
            "ll": (-3.5, 9.0, "end"), "lr": (3.5, 9.0, "start"),
            "l": (-5.5, 2.2, "end"), "r": (5.5, 2.2, "start"),
            "u": (0.0, -5.0, "middle"), "b": (0.0, 10.5, "middle"),
        }[where]
        s.spans(x + dx, y + dy, parts, size=FS_TICK, anchor=anchor, halo=True)

    def ladder(sx: Log, pts: list[tuple[dict, str, str, bool]], key: str, color: str, dash: str | None,
               name: str) -> None:
        xy = [(sx(r["avg_tokens"]), sy(r[key])) for r, *_ in pts]
        s.polyline(xy, stroke=color, width=1.4, dash=dash)
        for (x, y), (r, where, _, show_e) in zip(xy, pts):
            s.circle(x, y, 2.3, fill=color, stroke="#ffffff", width=0.6)
        for (x, y), (r, where, _, show_e) in zip(xy, pts):
            e = f"e = {r['effort']:g}  " if show_e else ""
            label(x, y, where, [(e, {"fill": MUTED}), (f"{r[key]:.1f}%", {"fill": color})])
        x, y = xy[-1]
        s.text(x + 4, y + FS_TICK * 0.35, name, size=FS_TICK, fill=color, bold=True)

    def reference(sx: Log, px: float, v: float, text: str, below: bool, align_right: bool = False, x_offset: float = 2.0) -> None:
        y = sy(v)
        s.line(px, y, px + pw, y, stroke=GRAY3, width=0.6, dash="2 1.6")
        tx = px + pw - 2 if align_right else px + x_offset
        anc = "end" if align_right else "start"
        s.spans(tx, y + (8.0 if below else -3.0), [(text, {"fill": MUTED}), (f"  {v:.1f}%", {"fill": GRAY3})],
                size=FS_TICK, anchor=anc, halo=True)

    # a: HumanEval-Decompile, re-executability
    sxa = frame(pa, "a", "HumanEval-Decompile", "Re-executability (%)")
    # Place DeepSeek-V4 label in open mid span (x ~ 1.2K..3.8K) below 72.0% line, clear of both curves and Base
    reference(sxa, pa, float(ds_v4["re_exe_pct"]), "DeepSeek-V4", below=True, align_right=False, x_offset=64.0)
    for lbl_b, rec_b, where_b in [
        ("Base e = 0.35", base_tb_lo, "b"),
        ("Base e = 0.95", base_tb_hi, "b"),
    ]:
        xb, yb = sxa(float(rec_b["avg_tokens"])), sy(float(rec_b["re_exe_pct"]))
        _cross(s, xb, yb, 2.2, GRAY3)
        label(xb, yb, where_b, [(f"{lbl_b}  ", {"fill": MUTED}), (f"{rec_b['re_exe_pct']:.1f}%", {"fill": GRAY3})])
    ladder(sxa, [
        (ta["v4_direct_s40_track_a_nosig_1shot"], "lr", "", False),
        (ta["rosetta_v8_s45_8bench_e55"], "ul", "", False),
        (ta["rosetta_v8_s45_8bench_e95"], "u", "", False),
    ], "re_exe_pct", BLUE, "3 2", "Track A")
    ladder(sxa, [
        (tb["v4_direct_s40_track_b_nosig_1shot"], "ur", "", True),
        (tb["rosetta_v8_s45_track_b_e35"], "l", "", True),
        (tb["rosetta_v8_s45_track_b_e55"], "ul", "", True),
        (tb["rosetta_v8_s45_track_b_e95"], "ur", "", True),
    ], "re_exe_pct", ORANGE, None, "Track B")

    # b: eight benchmarks pooled, strict fuzz
    sxb = frame(pb, "b", "Eight benchmarks pooled (N = 1,481)", "Fuzz exact match (%)")
    reference(sxb, pb, float(sk2_8["fuzz_pct2"]), "SK2Decompile-6.7B (1,481)", below=False)
    xb8, yb8 = sxb(float(base_8["tok_per_row"])), sy(float(base_8["fuzz_pct2"]))
    _cross(s, xb8, yb8, 2.2, GRAY3)
    label(xb8, yb8, "b", [("Base (BF, no RL)  ", {"fill": MUTED}), (f"{base_8['fuzz_pct2']:.1f}%", {"fill": GRAY3}),
                          (f", {_k(base_8['tok_per_row'])}", {"fill": MUTED})])
    ladder(sxb, [
        (b8["v4_direct_s40_8bench_nosig_1shot"], "ur", "", True),
        (b8["rosetta_v8_s45_8bench_e55"], "lr", "", True),
        (b8["rosetta_v8_s45_8bench_e95"], "lr", "", True),
    ], "fuzz_pct", ORANGE, None, "Blind")
    xr, yr = sxb(rrep_8["tok_per_row"]), sy(rrep_8["fuzz_pct2"])
    s.marker("diamond", xr, yr, 2.4, fill=BLUE, stroke="#ffffff", width=0.6)
    label(xr, yr, "u", [("Rosetta-Repair (blind)  ", {"fill": BLUE}), (f"{rrep_8['fuzz_pct2']:.1f}%", {"fill": BLUE})])

    s.save("fig_pareto")


if __name__ == "__main__":
    build_benchmarks()
    build_pareto()

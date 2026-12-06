"""Frontier comparison figures: OOD-454 dot plot (raw vs typedef-dedup + Raw Ghidra) and -O0 memorization probe."""

from __future__ import annotations

from style import (
    BLUE, BLUE_SOFT, FS_LABEL, FS_TICK, GRAY1, GRAY2, GRAY3, GRAY4, INK, MEM, MUTED, ORANGE, ORANGE_SOFT,
    PDATA, SUPP, TEXT, Linear, Svg, grid_x, text_width,
)

R_ROSETTA, R_FRONTIER, R_BASE = 3.2, 2.5, 1.9


def _swatch_legend(svg: Svg, x: float, y: float, items: list[tuple[float, object, str]], *,
                   gap: float = 10.0, anchor: str = "start") -> None:
    """One-row legend whose swatches are drawn by callables: (swatch width, draw(svg, x, cy), label)."""
    total = sum(w + 3.5 + text_width(lbl, FS_TICK) for w, _, lbl in items) + gap * (len(items) - 1)
    x = x - total if anchor == "end" else x - total / 2 if anchor == "middle" else x
    assert x >= 0 and x + total <= svg.width, "legend overflows"
    cy = y - FS_TICK * 0.34
    for w, draw, lbl in items:
        draw(svg, x, cy)
        svg.text(x + w + 3.5, y, lbl, size=FS_TICK, fill=TEXT)
        x += w + 3.5 + text_width(lbl, FS_TICK) + gap


def _frontier_marker(svg: Svg, kind: str, x: float, y: float, color: str, filled: bool) -> None:
    if filled:
        svg.marker(kind, x, y, R_FRONTIER, fill=color, stroke="#ffffff", width=0.5)
    else:
        svg.marker(kind, x, y, R_FRONTIER, fill="#ffffff", stroke=color, width=0.8)


def build_ood() -> None:
    ded = SUPP["ood_typedef_dedup"]
    fh = PDATA["frontier_head_to_head"]["ood_454"]
    M = PDATA["models"]
    rp = fh["rosetta_v8_s45_8bench_e95"]
    opus = fh["omp_opus55_ood_nosig_1shot"]
    astra = fh["omp_astra_ood_nosig_1shot"]
    base = fh["base_plus_ood_e95"]
    rawg = M["raw_ghidra"]

    def split(rec: dict, key: str) -> float:
        return rec["splits"][key]["fuzz_pct"]

    # label, Rosetta, Opus raw, Opus dedup, Astra raw, Astra dedup, Base, Raw Ghidra
    groups = [
        [
            ("RealWorld-CVE (96)", split(rp, "realworld_cve"), split(opus, "realworld_cve"), ded["opus55"]["rw_dedup_pct"],
             split(astra, "realworld_cve"), ded["astra"]["rw_dedup_pct"], split(base, "realworld_cve"), float(rawg["realworld_cve"]["fuzz_pct2"])),
            ("Zero-Contam (118)", split(rp, "zerocontam"), split(opus, "zerocontam"), None,
             split(astra, "zerocontam"), None, split(base, "zerocontam"), float(rawg["zerocontam"]["fuzz_pct2"])),
            ("Crash-Parity (60)", split(rp, "crash_parity"), split(opus, "crash_parity"), None,
             split(astra, "crash_parity"), None, split(base, "crash_parity"), float(rawg["crash_parity"]["fuzz_pct2"])),
            ("ARM64 (180)", split(rp, "arm64_cross_isa"), split(opus, "arm64_cross_isa"), None,
             split(astra, "arm64_cross_isa"), None, split(base, "arm64_cross_isa"), float(rawg["arm64_cross_isa"]["fuzz_pct2"])),
        ],
        [
            ("Pooled OOD-454", rp["fuzz_pct"], opus["fuzz_pct"], ded["opus55"]["ood_dedup_pct"],
             astra["fuzz_pct"], ded["astra"]["ood_dedup_pct"], base["fuzz_pct"], float(rawg["OOD_454"]["fuzz_pct"])),
        ],
    ]

    W = 468.0
    row_h, group_gap, off = 24.0, 6.0, 6.0
    top = 31.0
    lx, x0, x1 = 84.0, 92.0, 426.0
    vx = W - 4.0
    sx = Linear(30, 100, x0, x1)
    n_rows = sum(len(g) for g in groups)
    bottom = top + n_rows * row_h + (len(groups) - 1) * group_gap
    H = bottom + 24.0
    s = Svg(W, H)

    _swatch_legend(s, vx, 9.0, [
        (6.0, lambda v, x, cy: v.circle(x + 3, cy, R_ROSETTA * 0.85, fill=ORANGE), "Rosetta (e = 0.95)"),
        (6.0, lambda v, x, cy: _frontier_marker(v, "triangle", x + 3, cy + 0.6, GRAY4, True), "Claude Opus 5.5"),
        (6.0, lambda v, x, cy: _frontier_marker(v, "square", x + 3, cy, GRAY3, True), "GPT-6 Astra"),
        (6.0, lambda v, x, cy: v.circle(x + 3, cy, R_BASE, fill=GRAY2), "Base (e = 0.95)"),
        (6.0, lambda v, x, cy: v.marker("diamond", x + 3, cy, R_BASE, fill="#ffffff", stroke=GRAY3, width=0.8), "Raw Ghidra"),
    ], gap=8.5, anchor="end")
    _swatch_legend(s, vx, 18.5, [
        (14.0, lambda v, x, cy: (_frontier_marker(v, "triangle", x + 3, cy + 0.6, GRAY4, False),
                                 _frontier_marker(v, "square", x + 11, cy, GRAY3, False)), "Raw strict harness"),
        (14.0, lambda v, x, cy: (_frontier_marker(v, "triangle", x + 3, cy + 0.6, GRAY4, True),
                                 _frontier_marker(v, "square", x + 11, cy, GRAY3, True)), "Typedef-dedup"),
    ], anchor="end")
    grid_x(s, sx, [30, 40, 50, 60, 70, 80, 90, 100], top - 3, bottom, fmt=lambda v: f"{v:g}%")

    def connector(y: float, xa: float, xb: float, color: str) -> None:
        s.arrow(xa + R_FRONTIER * 1.2 + 0.8, y, xb - R_FRONTIER * 1.2 - 0.8, y, stroke=color, width=0.6, head=2.6)

    y = top
    for gi, group in enumerate(groups):
        pooled = gi == len(groups) - 1
        for label, v_rp, op_raw, op_ded, as_raw, as_ded, v_base, v_rawg in group:
            cy = y + row_h / 2
            s.text(lx, cy + FS_LABEL * 0.35, label, size=FS_LABEL, anchor="end",
                   fill=INK if pooled else TEXT, bold=pooled)
            s.marker("diamond", sx(v_rawg), cy, R_BASE, fill="#ffffff", stroke=GRAY3, width=0.8)
            s.circle(sx(v_base), cy, R_BASE, fill=GRAY2)
            oy, ay = cy - off, cy + off
            if op_ded is not None:
                connector(oy, sx(op_raw), sx(op_ded), GRAY4)
                _frontier_marker(s, "triangle", sx(op_raw), oy + 0.6, GRAY4, False)
                _frontier_marker(s, "triangle", sx(op_ded), oy + 0.6, GRAY4, True)
            else:
                _frontier_marker(s, "triangle", sx(op_raw), oy + 0.6, GRAY4, True)
            if as_ded is not None:
                connector(ay, sx(as_raw), sx(as_ded), GRAY3)
                _frontier_marker(s, "square", sx(as_raw), ay, GRAY3, False)
                _frontier_marker(s, "square", sx(as_ded), ay, GRAY3, True)
            else:
                _frontier_marker(s, "square", sx(as_raw), ay, GRAY3, True)
            if pooled:
                ci = rp.get("ci95_clustered") or rp.get("ci95")
                if isinstance(ci, dict) and "ci95_lo" in ci:
                    x_lo, x_hi = sx(float(ci["ci95_lo"])), sx(float(ci["ci95_hi"]))
                    s.line(x_lo, cy, x_hi, cy, stroke=ORANGE, width=0.9)
                    s.line(x_lo, cy - 2.2, x_lo, cy + 2.2, stroke=ORANGE, width=0.9)
                    s.line(x_hi, cy - 2.2, x_hi, cy + 2.2, stroke=ORANGE, width=0.9)
            s.circle(sx(v_rp), cy, R_ROSETTA, fill=ORANGE, stroke="#ffffff", width=0.7)
            s.text(vx, cy + FS_TICK * 0.35, f"{v_rp:.1f}%", size=FS_TICK, fill=ORANGE, anchor="end", bold=pooled)
            y += row_h
        y += group_gap if not pooled else 0

    assert lx - max(text_width(r[0], FS_LABEL, True) for g in groups for r in g) >= 2, "row labels clipped"
    assert vx - text_width("100.0%", FS_TICK, True) > x1 + 8, "value column collides with the plot"
    s.text((x0 + x1) / 2, bottom + 20, "Strict fuzz-oracle match (%)", size=FS_LABEL, fill=TEXT, anchor="middle")
    s.save("fig_ood")


def build_memorization() -> None:
    ms = MEM["systems"]
    n_all, n_rare = MEM["n_o0_tasks"], MEM["n_rare_tasks"]

    def sys(key: str) -> tuple[float, float]:
        return ms[key]["exact_tuple_pct"], ms[key]["rare_tuple_pct"]

    base_mem = SUPP["base_mem_probe"]
    base_rare = base_mem.get("rare_tuple_pct", 3.51)

    rows = [
        ("Claude Opus 5.5 (thinking: medium)", *sys("omp_opus55_track_b_nosig_1shot"), GRAY1, GRAY3, False),
        ("Rosetta (e = 0.95)", *sys("rosetta_v8_s45_track_b_e95"), ORANGE_SOFT, ORANGE, True),
        ("Rosetta-Fast (e = 0)", *sys("v4_direct_s40_track_b_nosig_1shot"), BLUE_SOFT, BLUE, True),
        ("Base (e = 0.35, no RL)", float(base_mem["exact_tuple_pct"]), float(base_rare), GRAY1, GRAY3, False),
        ("GPT-6 Astra (thinking: medium)", *sys("omp_astra_track_b_nosig_1shot"), GRAY1, GRAY3, False),
    ]
    rows.sort(key=lambda r: -r[1])

    bar_h, bar_gap, row_gap = 5.4, 1.2, 6.4
    row_h = 2 * bar_h + bar_gap + row_gap
    top = 22.0
    lx = max(text_width(r[0], FS_LABEL, True) for r in rows) + 2.0
    x0 = lx + 6.0
    W = x0 + 236.0
    sx = Linear(0, 100, x0, W - 12.0)
    bottom = top + len(rows) * row_h - row_gap + 3.0
    H = bottom + 24.0
    s = Svg(W, H)

    def tri_swatch(colors: tuple[str, str, str]):
        def draw(v: Svg, x: float, cy: float) -> None:
            for i, c in enumerate(colors):
                v.rect(x + 3.0 * i, cy - 3, 3.0, 6, fill=c)
        return draw

    _swatch_legend(s, sx(100), 9.0, [
        (9.0, tri_swatch((ORANGE_SOFT, BLUE_SOFT, GRAY1)), f"All -O0 tuples (N = {n_all})"),
        (9.0, tri_swatch((ORANGE, BLUE, GRAY3)), f"Rare multi-argument tuples (N = {n_rare})"),
    ], anchor="end")
    grid_x(s, sx, [0, 25, 50, 75, 100], top - 3, bottom, fmt=lambda v: f"{v:g}%", base=0)

    y = top
    for label, v_all, v_rare, light, dark, ours in rows:
        mid = y + bar_h + bar_gap / 2
        head = label.startswith("Rosetta (")
        s.text(lx, mid + FS_LABEL * 0.35, label, size=FS_LABEL, anchor="end", fill=INK if ours else TEXT, bold=head)
        for i, (v, color, label_fill) in enumerate([(v_all, light, MUTED), (v_rare, dark, dark if ours else MUTED)]):
            if v is None:
                continue
            by = y + i * (bar_h + bar_gap)
            w = sx(v) - x0
            s.rect(x0, by, w, bar_h, fill=color, rx=0.8)
            s.text(x0 + w + 3.0, by + bar_h / 2 + FS_TICK * 0.35, f"{v:.1f}%", size=FS_TICK, fill=label_fill,
                   bold=head and i == 1)
        y += row_h

    assert lx - max(text_width(r[0], FS_LABEL, True) for r in rows) >= 2, "row labels clipped"
    assert all(sx(max(r[1], r[2] or 0)) + 3 + text_width("100.0%", FS_TICK) <= W for r in rows), "value labels clipped"
    s.text((x0 + sx(100)) / 2, bottom + 20, "Exact parameter-name tuple match (%)", size=FS_LABEL, fill=TEXT,
           anchor="middle")
    s.save("fig_memorization")


if __name__ == "__main__":
    build_ood()
    build_memorization()

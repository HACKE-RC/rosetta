"""Blind readability judge: position-swapped pairwise verdict shares."""

from __future__ import annotations

from style import (
    BLUE, FS_LABEL, FS_TICK, GRAY3, INK, MUTED, ORANGE, PDATA, TEXT, Linear, Svg, grid_x, legend,
    text_width,
)

TIE = "#e5e5e5"


def build_judge() -> None:
    j8 = PDATA["judge_v8"]
    j3 = PDATA["judge_v3"]
    groups = [
        [
            ("Rosetta vs. Raw Ghidra 12.2", "HumanEval", j8["judge_rosetta_v8_vs_ghidra"], ORANGE),
            ("Rosetta vs. SK2Decompile-6.7B", "HumanEval", j8["judge_rosetta_v8_vs_sk2"], ORANGE),
        ],
        [
            ("Rosetta-Repair (v3) vs. Raw Ghidra", "HumanEval", j3["judge_v3_vs_ghidra"], BLUE),
            ("Rosetta-Repair (v3) vs. Raw Ghidra", "ExeBench", j3["judge_v3_vs_ghidra_exebench"], BLUE),
            ("Rosetta-Repair (v3) vs. SK2Decompile", "MBPP", j3["judge_v3_vs_sk2_mbpp"], BLUE),
            ("Rosetta-Repair (v3) vs. SK2Decompile", "HumanEval", j3["judge_v3_vs_sk2"], BLUE),
        ],
    ]

    def wlt(d: dict) -> str:
        return f"{int(d['wins_a'])}–{int(d['wins_b'])}–{int(d['ties'])}"

    def mean(d: dict) -> str:
        return f"{d['mean_score_a']:.2f} vs {d['mean_score_b']:.2f}"

    rows = [r for g in groups for r in g]
    W = 468.0
    row_h, bar_h, group_gap = 14.0, 9.0, 5.0
    top = 24.0
    lx = max(text_width(n, FS_LABEL) + 3.5 + text_width(b, FS_LABEL) for n, b, _, _ in rows) + 2.0
    x0 = lx + 6.0
    mean_x = W - 2.0
    mean_w = max(text_width(mean(d), FS_TICK) for *_, d, _ in rows)
    wlt_x = mean_x - max(mean_w, text_width("Mean score", FS_TICK)) - 14.0
    wlt_w = max(max(text_width(wlt(d), FS_TICK) for *_, d, _ in rows), text_width("W–L–T", FS_TICK))
    sx = Linear(0, 100, x0, wlt_x - wlt_w - 16.0)
    n_rows = len(rows)
    bottom = top + n_rows * row_h + (len(groups) - 1) * group_gap
    H = bottom + 22.0
    s = Svg(W, H)

    legend(s, sx(100), 8.0, [
        ("bar", ORANGE, "Rosetta (e = 0.95) wins"),
        ("bar", BLUE, "Rosetta-Repair (v3) wins"),
        ("bar", TIE, "Tie"),
        ("bar", GRAY3, "Baseline wins"),
    ], anchor="end")
    grid_x(s, sx, [0, 20, 40, 60, 80, 100], top - 3, bottom, fmt=lambda v: f"{v:g}%")
    s.text(wlt_x, top - 5, "W–L–T", size=FS_TICK, fill=MUTED, anchor="end")
    s.text(mean_x, top - 5, "Mean score", size=FS_TICK, fill=MUTED, anchor="end")

    y = top
    for gi, group in enumerate(groups):
        for name, bench, d, color in group:
            cy = y + row_h / 2
            bench_w = text_width(bench, FS_LABEL)
            s.text(lx, cy + FS_LABEL * 0.35, bench, size=FS_LABEL, fill=MUTED, anchor="end")
            s.text(lx - bench_w - 3.5, cy + FS_LABEL * 0.35, name, size=FS_LABEL, anchor="end",
                   fill=INK if color == ORANGE else TEXT)
            wa, wb, wt = float(d["wins_a"]), float(d["wins_b"]), float(d["ties"])
            tot = wa + wb + wt
            x = x0
            for cnt, fill, lab in ((wa, color, "#ffffff"), (wt, TIE, TEXT), (wb, GRAY3, "#ffffff")):
                if cnt <= 0:
                    continue
                share = 100.0 * cnt / tot
                w = sx(share) - x0
                s.rect(x, cy - bar_h / 2, w, bar_h, fill=fill)
                txt = f"{share:.1f}%"
                if text_width(txt, FS_TICK) + 8.0 <= w:
                    s.text(x + w / 2, cy + FS_TICK * 0.35, txt, size=FS_TICK, fill=lab, anchor="middle")
                x += w
            s.text(wlt_x, cy + FS_TICK * 0.35, wlt(d), size=FS_TICK, fill=TEXT, anchor="end")
            s.text(mean_x, cy + FS_TICK * 0.35, mean(d), size=FS_TICK, fill=TEXT, anchor="end")
            y += row_h
        y += group_gap if gi < len(groups) - 1 else 0

    s.text((x0 + sx(100)) / 2, bottom + 18, "Share of position-swapped verdicts (%)", size=FS_LABEL, fill=TEXT,
           anchor="middle")
    s.save("fig_judge")


if __name__ == "__main__":
    build_judge()

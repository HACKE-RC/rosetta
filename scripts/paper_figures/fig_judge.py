"""Independent cross-family readability judge (Qwen3.8-27B): position-swapped strict-AB verdicts."""

from __future__ import annotations

import json
from pathlib import Path

from style import (
    BLUE, FS_LABEL, FS_TICK, GRAY3, INK, MUTED, ORANGE, PDATA, REPO, TEXT, Linear, Svg, grid_x, legend,
    text_width,
)

TIE = "#dcdcdc"


def _load_judge(rel: str, fallback: dict) -> dict:
    p = REPO / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else fallback


def build_judge() -> None:
    j8 = PDATA["judge_v8"]
    jq_gh = _load_judge("runs/evals/judge_qwen38_v8_vs_ghidra.json", j8["judge_rosetta_v8_vs_ghidra"])
    jq_sk = _load_judge("runs/evals/judge_qwen38_v8_vs_sk2.json", j8["judge_rosetta_v8_vs_sk2"])

    groups = [
        [
            ("Rosetta vs. Raw Ghidra 12.2", "7-Bench matched (N=60)", jq_gh, ORANGE),
            ("Rosetta vs. SK2Decompile-6.7B", "7-Bench matched (N=60)", jq_sk, ORANGE),
        ],
    ]

    def wtl(d: dict) -> str:
        return f"{int(d['wins_a'])}–{int(d['ties'])}–{int(d['wins_b'])}"

    def mean(d: dict) -> str:
        return f"{d['mean_score_a']:.2f} vs {d['mean_score_b']:.2f}"

    rows = [r for g in groups for r in g]
    W = 468.0
    row_h, bar_h, group_gap = 16.0, 10.0, 5.0
    top = 26.0
    lx = max(text_width(n, FS_LABEL) + 4.0 + text_width(b, FS_TICK) for n, b, _, _ in rows) + 2.0
    x0 = lx + 6.0
    mean_x = W - 2.0
    mean_w = max(text_width(mean(d), FS_TICK) for *_, d, _ in rows)
    wtl_x = mean_x - max(mean_w, text_width("Mean score", FS_TICK)) - 12.0
    wtl_w = max(max(text_width(wtl(d), FS_TICK) for *_, d, _ in rows), text_width("W–T–L", FS_TICK))
    sx = Linear(0, 100, x0, wtl_x - wtl_w - 14.0)
    n_rows = len(rows)
    bottom = top + n_rows * row_h + (len(groups) - 1) * group_gap
    H = bottom + 22.0
    s = Svg(W, H)

    legend(s, sx(100), 8.0, [
        ("bar", ORANGE, "Rosetta (e = 0.95) wins"),
        ("bar", TIE, "Tie / AB-BA split"),
        ("bar", GRAY3, "Baseline wins"),
    ], anchor="end")
    grid_x(s, sx, [0, 20, 40, 60, 80, 100], top - 3, bottom, fmt=lambda v: f"{v:g}%")
    s.text(wtl_x, top - 5, "W–T–L", size=FS_TICK, fill=MUTED, anchor="end")
    s.text(mean_x, top - 5, "Mean score", size=FS_TICK, fill=MUTED, anchor="end")

    y = top
    for gi, group in enumerate(groups):
        for name, bench, d, color in group:
            cy = y + row_h / 2
            bench_w = text_width(bench, FS_TICK)
            s.text(lx, cy + FS_TICK * 0.35, bench, size=FS_TICK, fill=MUTED, anchor="end")
            s.text(lx - bench_w - 4.0, cy + FS_LABEL * 0.35, name, size=FS_LABEL, anchor="end",
                   fill=INK if color == ORANGE else TEXT)
            wa, wt, wb = float(d["wins_a"]), float(d["ties"]), float(d["wins_b"])
            tot = wa + wt + wb
            x = x0
            for cnt, fill, lab in ((wa, color, "#ffffff"), (wt, TIE, INK), (wb, GRAY3, "#ffffff")):
                if cnt <= 0:
                    continue
                share = 100.0 * cnt / tot
                w = sx(share) - x0
                s.rect(x, cy - bar_h / 2, w, bar_h, fill=fill)
                txt = f"{share:.1f}%"
                if text_width(txt, FS_TICK) + 6.0 <= w:
                    s.text(x + w / 2, cy + FS_TICK * 0.35, txt, size=FS_TICK, fill=lab, anchor="middle")
                x += w
            s.text(wtl_x, cy + FS_TICK * 0.35, wtl(d), size=FS_TICK, fill=TEXT, anchor="end")
            s.text(mean_x, cy + FS_TICK * 0.35, mean(d), size=FS_TICK, fill=TEXT, anchor="end")
            y += row_h
        y += group_gap if gi < len(groups) - 1 else 0

    s.text((x0 + sx(100)) / 2, bottom + 18, "Share of strict position-swapped verdicts (%, Qwen3.8-27B judge)", size=FS_LABEL, fill=TEXT,
           anchor="middle")
    s.save("fig_judge")


if __name__ == "__main__":
    build_judge()

"""Training dynamics of the two v4 GSPO runs, stacked on a shared step axis."""

from __future__ import annotations

from style import (
    BLUE, FS_LABEL, FS_TICK, MUTED, ORANGE, PDATA, TEXT,
    Linear, Svg, grid_y, panel_title, text_width,
)


def _moving_avg(rows: list[dict], key: str, w: int = 9) -> list[tuple[float, float]]:
    vals = [float(r[key]) for r in rows]
    out = []
    for i, r in enumerate(rows):
        lo = max(0, i - w + 1)
        out.append((float(r["step"]), sum(vals[lo:i + 1]) / (i - lo + 1)))
    return out


def build_training() -> None:
    v4t = PDATA["v4_training"]
    think, direct = v4t["rl_v4_think_s100"], v4t["rl_v4_direct_s140"]
    runs = [
        # label, run, color, line width
        ("Rosetta-Fast (e = 0)", direct, BLUE, 1.1),
        ("Rosetta (e = 0.35)", think, ORANGE, 1.4),
    ]
    best = {
        id(run): max(run["dev_curve"], key=lambda p: p["dev_combined_reward"])
        for _, run, _, _ in runs
    }

    W = 468.0
    x0, x1 = 34.0, 392.0
    sx = Linear(0, 140, x0, x1)
    assert x1 + 5 + max(text_width(label, FS_LABEL) for label, *_ in runs) <= W, "end labels overflow"

    rows = {
        "a": (20.0, 80.0),    # dev exact match
        "b": (108.0, 138.0),  # truncation rate
        "c": (166.0, 216.0),  # generated tokens
    }
    H = rows["c"][1] + 26.0
    s = Svg(W, H)

    # Selected checkpoints: faint guides through every row
    for _, run, color, _ in runs:
        x = sx(best[id(run)]["step"])
        for key, (top, bot) in rows.items():
            if key != "b" or run is think:
                s.line(x, top, x, bot, stroke=color, width=0.5, dash="1.2 1.8", opacity=0.55)

    # a — held-out blind dev exact match
    top, bot = rows["a"]
    panel_title(s, 0, top - 10, "a", "Held-out blind dev exact match")
    sy = Linear(60, 90, bot, top)
    grid_y(s, sy, [60, 70, 80, 90], x0 - 4, x1, fmt=lambda v: f"{v:g}%", base=60)
    for label, run, color, width in runs:
        pts = [(sx(p["step"]), sy(p["dev_nosig_all_match_pct"])) for p in run["dev_curve"]]
        s.polyline(pts, stroke=color, width=width)
        for x, y in pts:
            s.circle(x, y, 1.6, fill=color, stroke="#ffffff", width=0.5)
        b = best[id(run)]
        bx, by = sx(b["step"]), sy(b["dev_nosig_all_match_pct"])
        s.circle(bx, by, 3.3, fill="#ffffff", stroke=color, width=1.0)
        s.circle(bx, by, 1.6, fill=color)
        below = run is direct
        s.text(bx, by + 10 if below else by - 6, f"{b['dev_nosig_all_match_pct']:.1f}%", size=FS_TICK, fill=color,
               bold=True, anchor="middle", halo=True)
        lx, ly = pts[-1]
        s.text(lx + 5, ly + FS_LABEL * 0.35, label, size=FS_LABEL, fill=color)

    # b — 4K truncation rate of the thinking run
    top, bot = rows["b"]
    panel_title(s, 0, top - 10, "b", "Rosetta dev outputs cut off at the 4K-token cap")
    sy = Linear(0, 15, bot, top)
    grid_y(s, sy, [0, 5, 10, 15], x0 - 4, x1, fmt=lambda v: f"{v:g}%", base=0)
    curve = think["dev_curve"]
    pts = [(sx(p["step"]), sy(p["dev_nosig_forbidden_pct"])) for p in curve]
    s.polyline(pts, stroke=ORANGE, width=1.2)
    for x, y in pts:
        s.circle(x, y, 1.6, fill=ORANGE, stroke="#ffffff", width=0.5)
    first, sel = curve[0], best[id(think)]
    s.text(sx(first["step"]) + 4, sy(first["dev_nosig_forbidden_pct"]) - 1.5, f"{first['dev_nosig_forbidden_pct']:.1f}%",
           size=FS_TICK, fill=ORANGE, bold=True, halo=True)
    s.text(sx(sel["step"]), sy(sel["dev_nosig_forbidden_pct"]) + 8, f"{sel['dev_nosig_forbidden_pct']:.2f}%",
           size=FS_TICK, fill=ORANGE, bold=True, anchor="middle", halo=True)

    # c — mean generated tokens per rollout (raw per step + 9-step moving average)
    top, bot = rows["c"]
    panel_title(s, 0, top - 4, "c", "Mean generated tokens per rollout")
    sy = Linear(0, 1400, bot, top)
    grid_y(s, sy, [0, 400, 800, 1200], x0 - 4, x1, fmt=lambda v: f"{v:,.0f}", base=0)
    for label, run, color, width in runs:
        raw = [(sx(r["step"]), sy(r["train_mean_gen_tokens"])) for r in run["train_curve"]]
        s.polyline(raw, stroke=color, width=0.45, opacity=0.25)
        ma = [(sx(st), sy(v)) for st, v in _moving_avg(run["train_curve"], "train_mean_gen_tokens")]
        s.polyline(ma, stroke=color, width=width)
        lx, ly = ma[-1]
        s.text(lx + 5, ly + FS_LABEL * 0.35, label, size=FS_LABEL, fill=color)

    for v in range(0, 141, 20):
        s.text(sx(v), bot + 9, str(v), size=FS_TICK, fill=MUTED, anchor="middle")
    s.text((x0 + x1) / 2, bot + 20, "GSPO step", size=FS_LABEL, fill=TEXT, anchor="middle")
    s.save("fig_training")


if __name__ == "__main__":
    build_training()

"""Render the README figures into figures/, each in a light and a dark variant.

    pip install -e ".[eval]"
    python scripts/make_readme_figures.py

The numbers are copied from docs/results.md (sections 1 and 4A); change both together.
Text is set in IBM Plex, the project page's typeface, when it is installed or its TTF
files are in fonts/. Otherwise matplotlib falls back to its bundled DejaVu fonts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"

WIDTH = 8.8  # inches: 880 px at README scale, saved at twice that
DPI = 200
PAD = 0.3

Theme = dict[str, str]

# The project page's palette on GitHub's canvas colours. Both variants are opaque, so a
# figure stays readable when a page's theme and the browser's colour scheme disagree.
THEMES: dict[str, Theme] = {
    "light": {
        "bg": "#ffffff",
        "fg": "#0a0a0a",
        "muted": "#525252",
        "grid": "#e5e5e5",
        "ours": "#171717",
        "frontier": "#585858",
        "other": "#929292",
    },
    "dark": {
        "bg": "#0d1117",
        "fg": "#c0caf5",
        "muted": "#a9b1d6",
        "grid": "#262b40",
        "ours": "#c0caf5",
        "frontier": "#828bb8",
        "other": "#545c82",
    },
}

# Pooled OOD-454 fuzz match (%): name, note, score, kind.
OOD454 = [
    ("Rosetta-Repair", "Rosetta with up to two repair turns", 95.59, "repair"),
    ("Claude Opus 5.5", "medium reasoning", 94.93, "frontier"),
    ("DeepSeek-V4.1-Flash", "552B (16B active), high effort", 93.39, "frontier"),
    ("DeepSeek-V4-Pro", "1.6T (49B active), high effort", 93.17, "frontier"),
    ("Rosetta", "26B (3.4B active), high effort", 91.41, "ours"),
    ("GLM-5.4", "~750B MoE, high effort", 91.41, "frontier"),
    ("GPT-6 Astra", "medium reasoning", 91.41, "frontier"),
    ("Rosetta", "medium effort", 89.87, "ours"),
    ("Raw Ghidra", "no rewriting", 88.99, "other"),
    ("Base model", "no adapter, high effort", 87.67, "other"),
    ("Rosetta-Fast", "no thinking", 83.48, "ours"),
    ("SK2Decompile-6.7B", "open-weight decompiler", 50.44, "other"),
]
OOD454_LEGEND = [
    ("ours", "Rosetta, single pass"),
    ("repair", "Rosetta with repair loop"),
    ("frontier", "Frontier & flagship open models"),
    ("other", "Open decompilers and controls"),
]

# HumanEval-Decompile Track B: effort, average tokens per function, Re-exe (%).
ROSETTA = [("low", 2048.0, 85.37), ("medium", 2941.8, 86.59), ("high", 8783.0, 86.59)]
ROSETTA_FAST = (315.4, 73.63)
BASE = [("low", 5422.7, 76.83), ("high", 14402.0, 72.87)]

# GLM-5.3-Flash comparison figures (numbers from docs/glm53_flash.md).
GLM53_OOD454 = [
    ("Rosetta-Repair", "Inkling-2-Mini with up to two repair turns", 95.59, "repair"),
    ("Claude Opus 5.5", "medium reasoning, typedefs deduplicated", 94.93, "frontier"),
    ("Rosetta-GLM-5.3 (Stage-2)", "max effort, cum. s90, single pass", 93.61, "ours"),
    ("DeepSeek-V4.1-Flash", "552B (16B active), high effort", 93.39, "frontier"),
    ("DeepSeek-V4-Pro", "1.6T (49B active), high effort", 93.17, "frontier"),
    ("Rosetta-GLM-5.3 (Stage-2)", "high effort, cum. s90, single pass", 92.51, "ours"),
    ("Rosetta (Inkling-2-Mini)", "high effort, single pass", 91.41, "other"),
    ("GLM-5.4", "~750B MoE, high effort", 91.41, "frontier"),
    ("GPT-6 Astra", "medium reasoning, typedefs deduplicated", 91.41, "frontier"),
    ("Rosetta-GLM-5.3 (Stage-1)", "high effort, s60, single pass", 90.75, "ours"),
    ("Raw Ghidra 12.2", "no rewriting", 88.99, "other"),
    ("Base GLM-5.3-Flash", "no adapter, high effort", 88.33, "other"),
    ("SK2Decompile-6.7B", "open-weight decompiler", 50.44, "other"),
]
GLM53_OOD454_LEGEND = [
    ("ours", "Rosetta-GLM-5.3, single pass"),
    ("repair", "Rosetta-Repair (3 turns)"),
    ("frontier", "Frontier & open models"),
    ("other", "Inkling, base & controls"),
]

# Track B accuracy vs tokens for GLM-5.3-Flash alongside Inkling Rosetta.
GLM53_BASE = [("low", 376.3, 80.64), ("high", 1866.7, 90.40)]
GLM53_RL = [("Stage-1 (s60)", 2797.3, 91.77), ("Stage-2 (s90, high)", 4983.2, 94.21), ("Stage-2 (s90, max)", 16026.3, 94.97)]
GLM53_FAST = (154.5, 82.32)


def use_fonts() -> None:
    """Prefer IBM Plex, installed or from fonts/; matplotlib falls back to DejaVu."""
    for path in sorted((ROOT / "fonts").glob("*.[ot]tf")):
        font_manager.fontManager.addfont(path)
    plt.rcParams["font.sans-serif"] = ["IBM Plex Sans", "DejaVu Sans"]
    plt.rcParams["font.monospace"] = ["IBM Plex Mono", "DejaVu Sans Mono"]
    plt.rcParams["hatch.linewidth"] = 1.1


def new_canvas(height: float) -> tuple[Figure, Axes]:
    """A figure covered by one axes whose units are inches, with y pointing down."""
    fig = plt.figure(figsize=(WIDTH, height), dpi=DPI)
    canvas = fig.add_axes((0, 0, 1, 1))
    canvas.set_xlim(0, WIDTH)
    canvas.set_ylim(height, 0)
    canvas.axis("off")
    return fig, canvas


def header(canvas: Axes, theme: Theme, title: str, subtitle: str) -> None:
    canvas.text(PAD, 0.26, title, color=theme["fg"], fontsize=13.5, fontweight=600, va="top")
    canvas.text(PAD, 0.61, subtitle, color=theme["muted"], fontsize=10, va="top")


def bar(canvas: Axes, theme: Theme, kind: str, x: float, y: float, width: float, height: float) -> None:
    """A rounded bar. The repair loop is hatched to keep it apart from the single-pass rows."""
    shape = f"round,pad=0,rounding_size={min(0.03, width / 2)}"
    if kind == "repair":
        patch = FancyBboxPatch((x, y), width, height, boxstyle=shape, facecolor="none", edgecolor=theme["ours"], hatch="/////")
    else:
        patch = FancyBboxPatch((x, y), width, height, boxstyle=shape, facecolor=theme[kind], edgecolor="none")
    canvas.add_patch(patch)


def ood454_figure(theme: Theme) -> Figure:
    top, pitch, bar_height = 1.43, 0.43, 0.22
    bar_x, bar_full = 3.1, 4.75
    fig, canvas = new_canvas(top + pitch * len(OOD454) + 0.14)
    header(
        canvas,
        theme,
        "OOD-454: 454 function builds outside the public benchmarks",
        "Share of functions whose rewritten C matches the binary on every fuzz input. Duplicate prompt typedefs stripped.",
    )

    x = PAD
    for kind, label in OOD454_LEGEND:
        bar(canvas, theme, kind, x, 1.01, 0.13, 0.13)
        text = canvas.text(x + 0.2, 1.075, label, color=theme["muted"], fontsize=9.6, va="center")
        x += 0.2 + text.get_window_extent().width / fig.dpi + 0.3

    for row, (name, note, score, kind) in enumerate(OOD454):
        y = top + pitch * (row + 0.5)
        ours = kind in ("ours", "repair")
        weight = 600 if ours else 400
        canvas.text(PAD, y - 0.012, name, color=theme["fg"], fontsize=10.8, fontweight=weight, va="bottom")
        canvas.text(PAD, y + 0.028, note, color=theme["muted"], fontsize=9, va="top")
        length = bar_full * score / 100
        bar(canvas, theme, kind, bar_x, y - bar_height / 2, length, bar_height)
        canvas.text(
            bar_x + length + 0.1,
            y,
            f"{score:.2f}%",
            color=theme["fg"] if ours else theme["muted"],
            family="monospace",
            fontsize=10.4,
            fontweight=weight,
            va="center",
        )
    return fig


def tokens_figure(theme: Theme) -> Figure:
    height = 4.9
    left, right, top, bottom = 0.72, 0.3, 1.1, 0.76
    fig, canvas = new_canvas(height)
    header(
        canvas,
        theme,
        "HumanEval-Decompile from stripped binaries (Track B)",
        "Share of 656 tasks that pass the benchmark's unit tests, against tokens generated. One blind attempt each.",
    )

    ax = fig.add_axes((left / WIDTH, bottom / height, 1 - (left + right) / WIDTH, 1 - (top + bottom) / height))
    ax.set_facecolor("none")
    ax.set_xscale("log")
    ax.set_xlim(220, 21000)
    ax.set_ylim(68, 90)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([250, 500, 1000, 2000, 4000, 8000, 16000], labels=["250", "500", "1,000", "2,000", "4,000", "8,000", "16,000"])
    ax.set_yticks([70, 75, 80, 85, 90], labels=["70%", "75%", "80%", "85%", "90%"])
    ax.minorticks_off()
    ax.tick_params(length=0, colors=theme["muted"], labelsize=9.6, pad=7)
    ax.yaxis.grid(True, color=theme["grid"], linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_xlabel("Average tokens generated per function (log scale)", color=theme["muted"], fontsize=9.8, labelpad=9)

    def label(x: float, y: float, text: str, offset: tuple[float, float], ha: str, va: str, ours: bool) -> None:
        ax.annotate(
            text,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=10.4,
            fontweight=600 if ours else 400,
            color=theme["fg"] if ours else theme["muted"],
        )

    # Base model: one model at two effort settings.
    (_, low_x, low_y), (_, high_x, high_y) = BASE
    ax.plot([low_x, high_x], [low_y, high_y], color=theme["frontier"], linewidth=1.6, marker="o", markersize=6.5)
    label(low_x, low_y, f"Base model, low effort · {low_y:.2f}%", (-11, 0), "right", "center", False)
    label(high_x, high_y, f"high · {high_y:.2f}%", (9, -10), "right", "top", False)

    # Rosetta: one adapter at three effort settings. Rosetta-Fast is a separate adapter, hence the dashes.
    fast_x, fast_y = ROSETTA_FAST
    xs, ys = [x for _, x, _ in ROSETTA], [y for _, _, y in ROSETTA]
    ax.plot([fast_x, xs[0]], [fast_y, ys[0]], color=theme["ours"], linewidth=1.3, linestyle=(0, (3, 3)))
    ax.plot(xs, ys, color=theme["ours"], linewidth=2.2, marker="o", markersize=7.5)
    ax.plot([fast_x], [fast_y], color=theme["ours"], marker="o", markersize=7.5)
    label(fast_x, fast_y, f"Rosetta-Fast, no thinking · {fast_y:.2f}%", (-4, -11), "left", "top", True)
    label(xs[0], ys[0], f"Rosetta, low effort · {ys[0]:.2f}%", (-11, 4), "right", "bottom", True)
    label(xs[1], ys[1], f"medium · {ys[1]:.2f}%", (0, 10), "center", "bottom", True)
    label(xs[2], ys[2], f"high · {ys[2]:.2f}%", (0, 10), "center", "bottom", True)
    return fig


def glm53_ood454_figure(theme: Theme) -> Figure:
    top, pitch, bar_height = 1.43, 0.43, 0.22
    bar_x, bar_full = 3.2, 4.65
    fig, canvas = new_canvas(top + pitch * len(GLM53_OOD454) + 0.14)
    header(
        canvas,
        theme,
        "OOD-454: 454 unseen function builds (Rosetta-GLM-5.3-Flash)",
        "Share of functions whose rewritten C matches the binary on every fuzz input. No ground-truth signatures.",
    )

    x = PAD
    for kind, label in GLM53_OOD454_LEGEND:
        bar(canvas, theme, kind, x, 1.01, 0.13, 0.13)
        text = canvas.text(x + 0.2, 1.075, label, color=theme["muted"], fontsize=9.4, va="center")
        x += 0.2 + text.get_window_extent().width / fig.dpi + 0.24

    for row, (name, note, score, kind) in enumerate(GLM53_OOD454):
        y = top + pitch * (row + 0.5)
        ours = kind in ("ours", "repair")
        weight = 600 if ours else 400
        canvas.text(PAD, y - 0.012, name, color=theme["fg"], fontsize=10.6, fontweight=weight, va="bottom")
        canvas.text(PAD, y + 0.028, note, color=theme["muted"], fontsize=8.9, va="top")
        length = bar_full * score / 100
        bar(canvas, theme, kind, bar_x, y - bar_height / 2, length, bar_height)
        canvas.text(
            bar_x + length + 0.1,
            y,
            f"{score:.2f}%",
            color=theme["fg"] if ours else theme["muted"],
            family="monospace",
            fontsize=10.3,
            fontweight=weight,
            va="center",
        )
    return fig


def glm53_tokens_figure(theme: Theme) -> Figure:
    height = 5.0
    left, right, top, bottom = 0.72, 0.3, 1.1, 0.76
    fig, canvas = new_canvas(height)
    header(
        canvas,
        theme,
        "HumanEval-Decompile from stripped binaries (Track B)",
        "Share of 656 tasks passing unit tests against tokens generated. One blind greedy attempt each.",
    )

    ax = fig.add_axes((left / WIDTH, bottom / height, 1 - (left + right) / WIDTH, 1 - (top + bottom) / height))
    ax.set_facecolor("none")
    ax.set_xscale("log")
    ax.set_xlim(110, 24000)
    ax.set_ylim(78, 97)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(
        [150, 300, 600, 1200, 2500, 5000, 10000, 16000],
        labels=["150", "300", "600", "1,200", "2,500", "5,000", "10,000", "16,000"],
    )
    ax.set_yticks([80, 85, 90, 95], labels=["80%", "85%", "90%", "95%"])
    ax.minorticks_off()
    ax.tick_params(length=0, colors=theme["muted"], labelsize=9.6, pad=7)
    ax.yaxis.grid(True, color=theme["grid"], linewidth=0.9)
    ax.set_axisbelow(True)
    ax.set_xlabel("Average tokens generated per function (log scale)", color=theme["muted"], fontsize=9.8, labelpad=9)

    def label(x: float, y: float, text: str, offset: tuple[float, float], ha: str, va: str, ours: bool) -> None:
        ax.annotate(
            text,
            (x, y),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=10.1,
            fontweight=600 if ours else 400,
            color=theme["fg"] if ours else theme["muted"],
        )

    # Inkling-2-Mini Rosetta reference curve (muted dashed)
    ink_xs, ink_ys = [x for _, x, _ in ROSETTA], [y for _, _, y in ROSETTA]
    ax.plot(ink_xs, ink_ys, color=theme["other"], linewidth=1.4, linestyle=(0, (3, 3)), marker="s", markersize=5.5)
    label(ink_xs[0], ink_ys[0], f"Inkling Rosetta (low) · {ink_ys[0]:.2f}%", (8, -12), "left", "top", False)
    label(ink_xs[2], ink_ys[2], f"Inkling Rosetta (high) · {ink_ys[2]:.2f}%", (0, 10), "center", "bottom", False)

    # Base GLM-5.3-Flash
    (_, bl_x, bl_y), (_, bh_x, bh_y) = GLM53_BASE
    ax.plot([bl_x, bh_x], [bl_y, bh_y], color=theme["frontier"], linewidth=1.7, marker="o", markersize=6.5)
    label(bl_x, bl_y, f"Base GLM-5.3 (low) · {bl_y:.2f}%", (8, -10), "left", "top", False)
    label(bh_x, bh_y, f"Base GLM-5.3 (high) · {bh_y:.2f}%", (-10, 4), "right", "bottom", False)

    # Rosetta-GLM-5.3-Flash RL progression
    fast_x, fast_y = GLM53_FAST
    rl_xs, rl_ys = [x for _, x, _ in GLM53_RL], [y for _, _, y in GLM53_RL]
    ax.plot([fast_x, rl_xs[0]], [fast_y, rl_ys[0]], color=theme["ours"], linewidth=1.3, linestyle=(0, (3, 3)))
    ax.plot(rl_xs, rl_ys, color=theme["ours"], linewidth=2.3, marker="o", markersize=7.5)
    ax.plot([fast_x], [fast_y], color=theme["ours"], marker="o", markersize=7.0)
    label(fast_x, fast_y, f"GLM-5.3 fast (low s30) · {fast_y:.2f}%", (0, 11), "left", "bottom", True)
    label(rl_xs[0], rl_ys[0], f"Stage-1 (s60) · {rl_ys[0]:.2f}%", (10, -8), "left", "top", True)
    label(rl_xs[1], rl_ys[1], f"Stage-2 (s90, high) · {rl_ys[1]:.2f}%", (0, 10), "center", "bottom", True)
    label(rl_xs[2], rl_ys[2], f"Stage-2 (s90, max) · {rl_ys[2]:.2f}%", (6, -11), "right", "top", True)
    return fig


FIGURES = {
    "ood454": ood454_figure,
    "humaneval_tokens": tokens_figure,
    "glm53_ood454": glm53_ood454_figure,
    "glm53_humaneval_tokens": glm53_tokens_figure,
}


def main() -> None:
    use_fonts()
    OUT.mkdir(exist_ok=True)
    for name, draw in FIGURES.items():
        for variant, theme in THEMES.items():
            fig = draw(theme)
            path = OUT / (f"{name}.png" if variant == "light" else f"{name}_{variant}.png")
            fig.savefig(path, facecolor=theme["bg"])
            plt.close(fig)
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()

"""Shared style and SVG primitives for the PAPER.typ figures.

Every figure is drawn at print size: one SVG unit is one typographic point. `Svg.save`
writes width/height in pt, so PAPER.typ includes each figure at its natural size (full
text width is TEXT_WIDTH = 468 pt; narrower figures are centred) and the type scale below
is the type size on the printed page.

Visual system:
  - white ground, horizontal hairline grids, no plot frames, no chart titles inside
    single-panel figures (the caption carries the description)
  - sentence-case labels, series named directly at the data where possible
  - two data accents: orange for Rosetta / Rosetta+ (blind, thinking) and blue for
    Rosetta-Fast, Track A and the signature/multi-turn companions; every baseline in
    a neutral gray ramp
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

REPO = Path(__file__).resolve().parents[2]
FIGS = REPO / "figures"
TEXT_WIDTH = 468.0


def _load(rel: str) -> dict[str, Any]:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


PDATA = _load("paper_data.json")
SUPP = _load("runs/evals/paper_verification_supplement.json")
MEM = _load("runs/evals/frontier_memorization_audit.json")
_SEC_Q38 = REPO / "runs/evals/security_audit_qwen38.json"
SEC = _load("runs/evals/security_audit_qwen38.json") if _SEC_Q38.exists() else _load("runs/evals/security_audit_study.json")

# IBM Plex Sans / IBM Plex Mono (SIL OFL 1.1), vendored in fonts/. Typst resolves SVG text from its
# font book, so compile with `typst compile --font-path fonts PAPER.typ` (or install fonts/ system-wide).
FONT = "IBM Plex Sans"
MONO = "IBM Plex Mono"
# Typst matches SVG fonts by their legacy family name (name ID 1), where Plex files every weight under its
# own family; `font-weight` would fall back to Regular. Emphasis therefore switches family to SemiBold.
BOLD_FAMILY = "IBM Plex Sans SmBld"

# ── Palette ──────────────────────────────────────────────────────────────────
INK = "#1c1c1c"        # primary text, emphasised labels
TEXT = "#3a3a3a"       # regular labels
MUTED = "#6f6f6f"      # secondary text, tick labels
FAINT = "#a3a3a3"      # tertiary text
AXIS = "#bdbdbd"       # baselines
GRID = "#ebebeb"       # gridlines
HAIRLINE = "#d9d9d9"   # box outlines, separators
SURFACE = "#f6f6f6"    # quiet fills

ORANGE = "#c85200"     # Rosetta (high-contrast burnt orange)
ORANGE_SOFT = "#f2bfa0"
ORANGE_TINT = "#fdf5ef"
BLUE = "#005a96"       # Rosetta-Fast / Track A / Rosetta-Repair (deep blue, distinct luminance)
BLUE_SOFT = "#9ec4df"
BLUE_TINT = "#eff6fb"
GRAY1 = "#d6d6d6"      # neutral baseline ramp, wide tonal separation for B&W print
GRAY2 = "#a8a8a8"
GRAY3 = "#737373"
GRAY4 = "#3f3f3f"

# ── Type scale (pt on the printed page) ──────────────────────────────────────
FS_TICK = 6.2
FS_LABEL = 6.8
FS_TITLE = 7.6
LINE_GAP = 8.6         # baseline-to-baseline distance for FS_TICK text blocks

# ── Text metrics (IBM Plex advance widths, units per 1000 em) ─────────────────
_ASCII = "".join(chr(c) for c in range(32, 127))
_PLEX = [
    236, 284, 419, 713, 598, 927, 694, 242, 335, 335, 450, 600, 272, 399, 272, 383,
    600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 292, 292, 600, 600, 600, 477,
    891, 641, 653, 621, 671, 583, 559, 695, 707, 400, 510, 634, 501, 812, 707, 708,
    606, 708, 640, 581, 572, 678, 609, 891, 613, 593, 580, 317, 383, 317, 600, 565,
    600, 534, 580, 503, 580, 549, 324, 528, 568, 250, 250, 527, 272, 873, 568, 560,
    580, 580, 367, 487, 351, 568, 492, 768, 507, 499, 464, 343, 314, 343, 600,
]
_PLEX_SEMIBOLD = [
    236, 309, 471, 656, 600, 960, 713, 260, 337, 337, 556, 600, 298, 402, 298, 437,
    600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 318, 318, 600, 600, 600, 493,
    899, 672, 663, 642, 689, 600, 577, 712, 719, 423, 545, 678, 521, 816, 719, 712,
    641, 712, 664, 611, 580, 690, 638, 949, 655, 632, 599, 329, 437, 329, 600, 559,
    600, 559, 600, 513, 600, 558, 350, 545, 588, 276, 276, 562, 294, 888, 588, 563,
    600, 600, 393, 499, 374, 588, 524, 819, 544, 524, 502, 363, 376, 363, 600,
]
_EXTRA = {"–": 588, "—": 780, "·": 326, "×": 600, "→": 820, "←": 820, "≤": 600, "≥": 600,
          "−": 600, "±": 600, "≈": 600, "…": 803, "↺": 820, "“": 475, "”": 474}
_W_REG = dict(zip(_ASCII, _PLEX))
_W_BOLD = dict(zip(_ASCII, _PLEX_SEMIBOLD))
MONO_ADVANCE = 0.6     # IBM Plex Mono advance width, em


def text_width(s: str, size: float, bold: bool = False, mono: bool = False) -> float:
    """Rendered width of `s` in pt."""
    if mono:
        return len(s) * MONO_ADVANCE * size
    table = _W_BOLD if bold else _W_REG
    return sum(table.get(ch, _EXTRA.get(ch, 600)) for ch in s) * size / 1000.0


# ── Scales ───────────────────────────────────────────────────────────────────
class Linear:
    def __init__(self, d0: float, d1: float, r0: float, r1: float) -> None:
        self.d0, self.d1, self.r0, self.r1 = d0, d1, r0, r1

    def __call__(self, v: float) -> float:
        return self.r0 + (v - self.d0) / (self.d1 - self.d0) * (self.r1 - self.r0)


class Log:
    def __init__(self, d0: float, d1: float, r0: float, r1: float) -> None:
        self.l0, self.l1, self.r0, self.r1 = math.log10(d0), math.log10(d1), r0, r1

    def __call__(self, v: float) -> float:
        return self.r0 + (math.log10(v) - self.l0) / (self.l1 - self.l0) * (self.r1 - self.r0)


# ── SVG builder ──────────────────────────────────────────────────────────────
def _n(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def _attrs(**kw: Any) -> str:
    out = []
    for k, v in kw.items():
        if v is None:
            continue
        key = k.rstrip("_").replace("_", "-")
        out.append(f'{key}="{_n(v) if isinstance(v, float) else v}"')
    return " ".join(out)


class Svg:
    def __init__(self, width: float, height: float) -> None:
        self.width, self.height = width, height
        self.parts: list[str] = []

    def add(self, el: str) -> None:
        self.parts.append(el)

    # text --------------------------------------------------------------------
    def _knockout(self, x: float, y: float, width: float, size: float, anchor: str) -> None:
        """White plate behind a label so lines under it do not cross the glyphs (typst ignores paint-order)."""
        left = x - width if anchor == "end" else x - width / 2 if anchor == "middle" else x
        self.rect(left - 1.5, y - size * 0.8, width + 3.0, size * 1.05, fill="#ffffff")

    def text(self, x: float, y: float, s: str, *, size: float = FS_LABEL, fill: str = TEXT,
             bold: bool = False, anchor: str = "start", italic: bool = False, halo: bool = False,
             mono: bool = False, opacity: float | None = None, rotate: float | None = None) -> None:
        if halo:
            self._knockout(x, y, text_width(s, size, bold, mono), size, anchor)
        tf = f"rotate({rotate:g} {float(x):.2f} {float(y):.2f})" if rotate is not None else None
        self.add(
            f"<text {_attrs(x=float(x), y=float(y), font_size=float(size), fill=fill, text_anchor=anchor if anchor != 'start' else None, font_style='italic' if italic else None, font_family=MONO if mono else BOLD_FAMILY if bold else None, opacity=opacity, transform=tf)}"
            + f">{html.escape(s, quote=False)}</text>"
        )

    def spans(self, x: float, y: float, parts: Sequence[tuple[str, dict[str, Any]]], *,
              size: float = FS_LABEL, anchor: str = "start", halo: bool = False) -> None:
        """One text line made of differently styled runs: [(text, {fill, bold, mono}), ...]."""
        if halo:
            width = sum(text_width(t, size, bool(st.get("bold")), bool(st.get("mono"))) for t, st in parts)
            self._knockout(x, y, width, size, anchor)
        runs = []
        for s, st in parts:
            runs.append(
                f"<tspan {_attrs(fill=st.get('fill', TEXT), font_family=MONO if st.get('mono') else BOLD_FAMILY if st.get('bold') else None, font_style='italic' if st.get('italic') else None)}>"
                f"{html.escape(s, quote=False)}</tspan>"
            )
        self.add(
            f"<text {_attrs(x=float(x), y=float(y), font_size=float(size), text_anchor=anchor if anchor != 'start' else None)}"
            + ">" + "".join(runs) + "</text>"
        )

    def mono_runs(self, x: float, y: float, runs: Sequence[tuple[int, str, str, bool]], *, size: float) -> None:
        """One monospace line placed by column: runs are (column, text, fill, italic). Every run gets
        an explicit x, so indentation and spacing survive SVG whitespace collapsing."""
        cw = MONO_ADVANCE * size
        body = "".join(
            f"<tspan {_attrs(x=float(x + col * cw), fill=fill, font_style='italic' if italic else None)}>"
            f"{html.escape(t, quote=False)}</tspan>"
            for col, t, fill, italic in runs
        )
        self.add(f'<text {_attrs(y=float(y), font_size=float(size), font_family=MONO)}>{body}</text>')

    # shapes ------------------------------------------------------------------
    def line(self, x1: float, y1: float, x2: float, y2: float, *, stroke: str = AXIS,
             width: float = 0.6, dash: str | None = None, cap: str | None = None,
             opacity: float | None = None) -> None:
        self.add(f"<line {_attrs(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), stroke=stroke, stroke_width=float(width), stroke_dasharray=dash, stroke_linecap=cap, opacity=opacity)}/>")

    def polyline(self, pts: Iterable[tuple[float, float]], *, stroke: str, width: float = 1.2,
                 dash: str | None = None, opacity: float | None = None) -> None:
        p = " ".join(f"{_n(x)},{_n(y)}" for x, y in pts)
        self.add(f'<polyline points="{p}" {_attrs(fill="none", stroke=stroke, stroke_width=float(width), stroke_dasharray=dash, stroke_linejoin="round", stroke_linecap="round", opacity=opacity)}/>')

    def path(self, d: str, *, stroke: str = "none", fill: str = "none", width: float = 0.8,
             dash: str | None = None, opacity: float | None = None) -> None:
        self.add(f'<path d="{d}" {_attrs(fill=fill, stroke=stroke, stroke_width=float(width) if stroke != "none" else None, stroke_dasharray=dash, stroke_linejoin="round", stroke_linecap="round", opacity=opacity)}/>')

    def rect(self, x: float, y: float, w: float, h: float, *, fill: str = "none", stroke: str = "none",
             width: float = 0.6, rx: float = 0.0, dash: str | None = None, opacity: float | None = None) -> None:
        self.add(f"<rect {_attrs(x=float(x), y=float(y), width=float(w), height=float(h), rx=float(rx) if rx else None, fill=fill, stroke=stroke, stroke_width=float(width) if stroke != 'none' else None, stroke_dasharray=dash, opacity=opacity)}/>")

    def circle(self, cx: float, cy: float, r: float, *, fill: str, stroke: str = "none",
               width: float = 0.6, opacity: float | None = None) -> None:
        self.add(f"<circle {_attrs(cx=float(cx), cy=float(cy), r=float(r), fill=fill, stroke=stroke, stroke_width=float(width) if stroke != 'none' else None, opacity=opacity)}/>")

    def marker(self, kind: str, x: float, y: float, r: float, *, fill: str, stroke: str = "#ffffff",
               width: float = 0.6) -> None:
        """Data marker of radius `r`: circle | square | diamond | triangle | ring."""
        if kind == "circle":
            self.circle(x, y, r, fill=fill, stroke=stroke, width=width)
        elif kind == "ring":
            self.circle(x, y, r, fill="#ffffff", stroke=fill, width=max(width, 0.9))
        elif kind == "square":
            a = r * 0.9
            self.rect(x - a, y - a, 2 * a, 2 * a, fill=fill, stroke=stroke, width=width)
        elif kind == "diamond":
            a = r * 1.25
            self.path(f"M{_n(x)} {_n(y - a)}L{_n(x + a)} {_n(y)}L{_n(x)} {_n(y + a)}L{_n(x - a)} {_n(y)}Z",
                      fill=fill, stroke=stroke, width=width)
        elif kind == "triangle":
            a = r * 1.2
            self.path(f"M{_n(x)} {_n(y - a)}L{_n(x + a)} {_n(y + a * 0.75)}L{_n(x - a)} {_n(y + a * 0.75)}Z",
                      fill=fill, stroke=stroke, width=width)
        else:
            raise ValueError(kind)

    def arrow(self, x1: float, y1: float, x2: float, y2: float, *, stroke: str = GRAY3,
              width: float = 0.8, head: float = 3.6, dash: str | None = None) -> None:
        """Straight arrow ending exactly at (x2, y2) with a small filled head."""
        ang = math.atan2(y2 - y1, x2 - x1)
        bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
        self.line(x1, y1, bx, by, stroke=stroke, width=width, dash=dash)
        self.arrow_head(x2, y2, ang, fill=stroke, head=head)

    def arrow_head(self, x: float, y: float, ang: float, *, fill: str, head: float = 3.6) -> None:
        w = head * 0.62
        px, py = -math.sin(ang), math.cos(ang)
        bx, by = x - head * math.cos(ang), y - head * math.sin(ang)
        self.path(f"M{_n(x)} {_n(y)}L{_n(bx + w * px)} {_n(by + w * py)}L{_n(bx - w * px)} {_n(by - w * py)}Z", fill=fill)

    # output ------------------------------------------------------------------
    def save(self, stem: str) -> Path:
        """Write figures/<stem>.svg. Width/height carry `pt` units, so Typst's natural image size is the
        print size (one viewBox unit = one point) and PAPER.typ places every figure without a width."""
        FIGS.mkdir(parents=True, exist_ok=True)
        out = FIGS / f"{stem}.svg"
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_n(self.width)}pt" height="{_n(self.height)}pt" '
                f'viewBox="0 0 {_n(self.width)} {_n(self.height)}" font-family="{FONT}">')
        out.write_text("\n".join([head, *self.parts, "</svg>"]) + "\n", encoding="utf-8")
        print(f"wrote {out.relative_to(REPO)}  ({_n(self.width)}x{_n(self.height)} pt)")
        return out


# ── Chart helpers ────────────────────────────────────────────────────────────
def grid_y(svg: Svg, scale: Linear | Log, ticks: Sequence[float], x0: float, x1: float, *,
           fmt=lambda v: f"{v:g}", base: float | None = None, label_gap: float = 4.0) -> None:
    """Horizontal gridlines with right-aligned tick labels left of x0; `base` gets the darker baseline."""
    for v in ticks:
        y = scale(v)
        is_base = base is not None and v == base
        svg.line(x0, y, x1, y, stroke=AXIS if is_base else GRID, width=0.6 if is_base else 0.5)
        svg.text(x0 - label_gap, y + FS_TICK * 0.35, fmt(v), size=FS_TICK, fill=MUTED, anchor="end")


def grid_x(svg: Svg, scale: Linear | Log, ticks: Sequence[float], y0: float, y1: float, *,
           fmt=lambda v: f"{v:g}", base: float | None = None, label_gap: float = 8.0,
           lines: bool = True) -> None:
    """Vertical gridlines between y0 (top) and y1 (bottom) with tick labels under y1."""
    for v in ticks:
        x = scale(v)
        if lines:
            is_base = base is not None and v == base
            svg.line(x, y0, x, y1, stroke=AXIS if is_base else GRID, width=0.6 if is_base else 0.5)
        svg.text(x, y1 + label_gap, fmt(v), size=FS_TICK, fill=MUTED, anchor="middle")


def panel_title(svg: Svg, x: float, y: float, letter: str, title: str) -> None:
    svg.spans(x, y, [(letter, {"fill": INK, "bold": True}), ("  " + title, {"fill": INK})], size=FS_TITLE)


def spread(targets: Sequence[float], gap: float, lo: float | None = None, hi: float | None = None) -> list[float]:
    """Nudge 1-D label positions apart by at least `gap`, keeping order and staying near targets."""
    order = sorted(range(len(targets)), key=lambda i: targets[i])
    pos = [float(targets[i]) for i in order]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            overlap = gap - (pos[i] - pos[i - 1])
            if overlap > 1e-6:
                pos[i - 1] -= overlap / 2
                pos[i] += overlap / 2
                moved = True
        if lo is not None and pos and pos[0] < lo:
            shift = lo - pos[0]
            pos = [p + shift for p in pos]
        if hi is not None and pos and pos[-1] > hi:
            shift = pos[-1] - hi
            pos = [p - shift for p in pos]
        if not moved:
            break
    out = [0.0] * len(targets)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def _swatch_width(kind: str) -> float:
    return 9.0 if kind.startswith("bar") else 12.0 if kind.startswith("line") else 6.0


def legend_width(items: Sequence[tuple[str, str, str]], *, gap: float = 12.0, size: float = FS_TICK) -> float:
    return sum(_swatch_width(k) + 3.5 + text_width(lbl, size) for k, _, lbl in items) + gap * (len(items) - 1)


def legend(svg: Svg, x: float, y: float, items: Sequence[tuple[str, str, str]], *, gap: float = 12.0,
           size: float = FS_TICK, anchor: str = "start") -> float:
    """Single-row legend. items: (kind, color, label); kind in
    bar | bar-outline | line | line-dashed | dot | square | diamond | triangle | ring.
    `y` is the text baseline; `anchor` = start | middle | end positions the row at `x`.
    Returns the x after the last item."""
    total = legend_width(items, gap=gap, size=size)
    x = x - total if anchor == "end" else x - total / 2 if anchor == "middle" else x
    cy = y - size * 0.34
    for kind, color, label in items:
        sw = _swatch_width(kind)
        if kind == "bar":
            svg.rect(x, cy - 3, 9, 6, fill=color, rx=1)
        elif kind == "bar-outline":
            svg.rect(x + 0.3, cy - 2.7, 8.4, 5.4, fill="#ffffff", stroke=color, width=0.6, dash="1.6 1.1", rx=1)
        elif kind in ("line", "line-dashed"):
            svg.line(x, cy, x + 12, cy, stroke=color, width=1.3, dash="3 1.8" if kind == "line-dashed" else None)
        else:
            svg.marker("circle" if kind == "dot" else kind, x + 3, cy, 2.4, fill=color, stroke="none")
        svg.text(x + sw + 3.5, y, label, size=size, fill=TEXT)
        x += sw + 3.5 + text_width(label, size) + gap
    return x - gap


def pct(v: float, d: int = 1) -> str:
    return f"{v:.{d}f}%"


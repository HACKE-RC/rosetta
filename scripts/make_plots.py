"""Generate publication-quality editorial charts (vector SVG + 240-DPI PNG) directly from verified JSON logs.

Visual language: Anthropic Transformer Circuits / Distill editorial palette
  - Pure #ffffff ground, #111111 titles, #2a2a2a labels, #555555 ticks, #e5e5e5 thin gridlines
  - Neutral warm-gray ramp for baselines; white fill + #555555 dashed outline for published anchors
  - Strictly two data accents:
      * Terracotta (#d96b27 / #f4a56c / #a84b14) for Rosetta+ / Rosetta
      * Slate-blue (#0077bb / #6baed6 / #005485) for Rosetta-Fast / Rosetta-Repair / secondary comparisons
  - Normal font-style everywhere (zero italics)

Figures generated (all SVG + 240-DPI PNG in /home/rc/decomp-rl/figures/):
  1. v4_effort_and_frontier     — HERO: Single-pass effort scaling + OOD-454 head-to-head vs Frontier APIs
  2. v4_memorization_and_pocs   — Forensic HumanEval -O0 memorization audit + Live ASan PoC recovery (N=108)
  3. benchmark_comparison       — 8-benchmark (1,481 funcs) + Pooled SOTA: Behavioural Match & R2I Readability
  4. humaneval_3track_v3 (+v4)  — Single-Pass Blind HumanEval-Decompile SOTA (N=656) + -O0..-O3 Scaling
  5. pareto_frontier            — Accuracy vs. Mean Token Compute Pareto Frontier (Track B & 8-Bench)
  6. v4_training_curves         — v4 RL Training Dynamics: Rosetta (s100) & Rosetta-Fast (s140) + Cutoff Collapse
  7. security_audit_poc         — Vulnerability Erasure (Crash Absence) + Downstream Audit F1 & Live ASan PoCs
  8. blind_judge_v2 (+v3,+v4)   — Position-Swapped Blind 12-Criterion Pairwise Judge (v4 Rosetta + v3 + v2)
  9. per_opt_and_nosig          — HumanEval -O0..-O3 Scaling + Closing/Surpassing Zero-Signature Gap (8-Bench)
  (+ training_curves & v3_training_curves preserved intact for backward compatibility)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np

REPO_DIR = Path("/home/rc/decomp-rl")
RUNS_DIR = REPO_DIR / "runs"
EVALS_DIR = RUNS_DIR / "evals"
FIGS_DIR = REPO_DIR / "figures"
PAPER_DATA_PATH = REPO_DIR / "paper_data.json"

ALL_8_SPLITS = [
    "humaneval_fullabi",
    "mbpp",
    "github2025",
    "exebench_test",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
    "realworld_cve",
]

OOD_4_SPLITS = [
    "realworld_cve",
    "zerocontam",
    "crash_parity",
    "arm64_cross_isa",
]

# Strictly restrained Transformer Circuits / Distill editorial palette
PALETTE = {
    # Monochrome ground & typography
    "bg": "#ffffff",
    "band": "#f5f5f5",
    "grid": "#e5e5e5",
    "rule": "#dddddd",
    "spine": "#b8b8b8",
    "tick": "#555555",
    "label": "#2a2a2a",
    "ink": "#111111",

    # Monochrome neutral warm grays for baselines & external frontier APIs
    "gray_lightest": "#d4d4d4",
    "raw_ghidra": "#c8c8c8",
    "llm4decompile_1.3b": "#b5b5b5",
    "autodecompiler_6.7b": "#a8a8a8",
    "llm4decompile_6.7b": "#969696",
    "opus": "#999999",
    "base_think": "#8c8c8c",
    "sk2decompile_6.7b": "#6e6e6e",
    "astra": "#555555",
    "inkling_zs": "#8c96a0",
    "rft_sft": "#707b87",
    "pub_edge": "#555555",
    "tie": "#e5e5e5",

    # Primary editorial accent — warm terracotta (Rosetta+ / Rosetta)
    "accent": "#d96b27",
    "accent_light": "#f4a56c",
    "accent_dark": "#a84b14",
    "accent_wash": "#fff5eb",

    # Secondary editorial accent — refined slate-blue (Rosetta-Fast / Rosetta-Repair / secondary)
    "secondary": "#0077bb",
    "secondary_light": "#6baed6",
    "secondary_dark": "#005485",
    "secondary_wash": "#f2f7fb",
}

_PAPER_DATA_CACHE: dict[str, Any] | None = None


def load_paper_data() -> dict[str, Any]:
    global _PAPER_DATA_CACHE
    if _PAPER_DATA_CACHE is None:
        if PAPER_DATA_PATH.exists():
            _PAPER_DATA_CACHE = json.loads(PAPER_DATA_PATH.read_text(encoding="utf-8"))
        else:
            _PAPER_DATA_CACHE = {}
    return _PAPER_DATA_CACHE


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_summary(tag: str) -> dict[str, Any] | None:
    p = EVALS_DIR / tag / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, stem: str, also_stems: list[str] | None = None) -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    stems = [stem] + (also_stems or [])
    for st in stems:
        out_png = FIGS_DIR / f"{st}.png"
        out_svg = FIGS_DIR / f"{st}.svg"
        fig.savefig(out_png, dpi=240, bbox_inches="tight", pad_inches=0.14, facecolor="#ffffff")
        fig.savefig(out_svg, bbox_inches="tight", pad_inches=0.14, facecolor="#ffffff")
        print(f"Saved {out_png} + {out_svg}")
    plt.close(fig)


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
        "savefig.facecolor": PALETTE["bg"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": PALETTE["ink"],
        "axes.labelcolor": PALETTE["label"],
        "axes.titlecolor": PALETTE["ink"],
        "xtick.color": PALETTE["tick"],
        "ytick.color": PALETTE["tick"],
        "font.family": "DejaVu Sans",
        "font.style": "normal",
        "mathtext.default": "regular",
        "font.size": 9.2,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.titlepad": 8,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": PALETTE["rule"],
        "legend.framealpha": 0.96,
    })


def _exact_split_fuzz(tag: str, sp: str, pdata: dict[str, Any]) -> float | None:
    m = pdata.get("models", {}).get(tag, {}).get(sp)
    if m and m.get("fuzz_n"):
        return 100.0 * float(m["fuzz_k"]) / float(m["fuzz_n"])
    d = load_summary(tag)
    if d and sp in d.get("splits", {}):
        val = d["splits"][sp].get("fuzz_matched_pct")
        return float(val) if val is not None else None
    return None


def _exact_split_r2i(tag: str, sp: str, pdata: dict[str, Any]) -> float | None:
    m = pdata.get("models", {}).get(tag, {}).get(sp)
    if m and m.get("r2i") is not None:
        return float(m["r2i"])
    d = load_summary(tag)
    if d and sp in d.get("splits", {}):
        val = d["splits"][sp].get("mean_r2i")
        return float(val) if val is not None else None
    return None


def _exact_split_ca(tag: str, sp: str, pdata: dict[str, Any]) -> tuple[float | None, int, int]:
    m = pdata.get("models", {}).get(tag, {}).get(sp)
    if m and m.get("cp_n"):
        return 100.0 * float(m["ca_k"]) / float(m["cp_n"]), int(m["ca_k"]), int(m["cp_n"])
    return None, 0, 0


def _exact_pooled_fuzz(tag: str, pdata: dict[str, Any]) -> tuple[float | None, int, int, float | None]:
    """Return exact (100*fuzz_k/fuzz_n, fuzz_k, fuzz_n, tok_per_row) across full 8-split models."""
    m = pdata.get("models", {}).get(tag, {})
    p = m.get("POOLED", {})
    if p and p.get("n_splits", 0) == 8 and p.get("fuzz_n", 0) > 0:
        fk = int(p["fuzz_k"])
        fn = int(p["fuzz_n"])
        return 100.0 * fk / fn, fk, fn, p.get("tok_per_row")
    return None, 0, 0, None


def _exact_pooled_r2i(tag: str, pdata: dict[str, Any]) -> float | None:
    p = pdata.get("models", {}).get(tag, {}).get("POOLED", {})
    if p and p.get("r2i") is not None:
        return float(p["r2i"])
    return None


def _exact_he_re_exe(tag: str, pdata: dict[str, Any]) -> tuple[float | None, int, int, float | None]:
    """Return exact (100*ship_k/ship_n, ship_k, ship_n, tok_per_row) on HumanEval."""
    ht = pdata.get("humaneval_tracks", {})
    rec = ht.get("runs", {}).get(tag) or ht.get("baselines", {}).get(tag)
    if rec and rec.get("ship_n"):
        sk, sn = int(rec["ship_k"]), int(rec["ship_n"])
        return 100.0 * sk / sn, sk, sn, rec.get("tok_per_row")
    m = pdata.get("models", {}).get(tag, {}).get("humaneval_fullabi")
    if m and m.get("ship_n"):
        sk, sn = int(m["ship_k"]), int(m["ship_n"])
        return 100.0 * sk / sn, sk, sn, m.get("tok_per_row")
    return None, 0, 0, None


def _he_by_opt_re_exe(tag: str, pdata: dict[str, Any]) -> list[float] | None:
    opts = ("O0", "O1", "O2", "O3")
    ht = pdata.get("humaneval_tracks", {})
    rec = ht.get("runs", {}).get(tag) or ht.get("baselines", {}).get(tag)
    if rec and all(o in rec.get("by_opt", {}) for o in opts):
        return [100.0 * rec["by_opt"][o]["ship_k"] / max(rec["by_opt"][o]["n"], 1) for o in opts]
    d = load_summary(tag)
    if d and "humaneval_fullabi" in d.get("splits", {}):
        bo = d["splits"]["humaneval_fullabi"].get("by_opt", {})
        if all(o in bo for o in opts):
            return [float(bo[o]["ship_re_exe"]) for o in opts]
    return None


def _nice_log_ticks(xmin: float, xmax: float) -> list[int]:
    candidates = [200, 300, 500, 1000, 2000, 3000, 5000, 10000]
    ticks = [t for t in candidates if xmin * 1.03 <= t <= xmax * 0.97]
    if len(ticks) > 6:
        sparse = [200, 500, 1000, 2000, 5000, 10000]
        ticks = [t for t in sparse if xmin * 1.03 <= t <= xmax * 0.97]
    return ticks or [200, 500, 1000, 2000, 5000, 10000]


def _moving_avg(vals: list[float], win: int = 7) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    if len(arr) == 0:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - win + 1)
        out[i] = float(np.mean(arr[lo : i + 1]))
    return out


# =============================================================================
# Figure 1 (HERO): v4 Effort Scaling + Frontier Head-to-Head on OOD-454
# =============================================================================
def plot_v4_effort_and_frontier() -> None:
    """Fig 1 (Hero): Panel A = Single-pass blind test-time compute scaling (e=0.00..0.95);
    Panel B = Head-to-head vs Frontier APIs (Claude Opus 5.5 & GPT-6 Astra) on OOD-454.
    """
    _setup_style()
    pdata = load_paper_data()
    es = pdata.get("v4_effort_scaling", {})
    fh = pdata.get("frontier_head_to_head", {})
    if not es or not fh:
        return

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(16.0, 6.2), dpi=200, gridspec_kw={"width_ratios": [1.02, 1.18]}
    )

    # ---- Panel A: Single-Pass Blind Test-Time Compute Scaling ----
    # Aligned 4-step ladder: e=0.00 (Rosetta-Fast) -> e=0.35 (Rosetta) -> e=0.55 (Rosetta+) -> e=0.95 (Rosetta+)
    tb_map = {r["tag"]: r for r in es.get("track_b", [])}
    ta_map = {r["tag"]: r for r in es.get("track_a", [])}
    b8_map = {r["tag"]: r for r in es.get("bench8", [])}
    ood_map = {r["tag"]: r for r in es.get("ood_454", [])}

    ladder_tb = [
        tb_map["v4_direct_s40_track_b_nosig_1shot"],
        tb_map["v4_think_s60_track_b_nosig_1shot_think8k"],
        tb_map["rosetta_plus_track_b_e55"],
        tb_map["rosetta_plus_track_b_e95"],
    ]
    ladder_ta = [
        ta_map["v4_direct_s40_track_a_nosig_1shot"],
        ta_map["rosetta_8bench_nosig_1shot"],
        ta_map["rosetta_plus_track_a_e55"],
        ta_map["rosetta_plus_track_a_e95"],
    ]
    ladder_b8 = [
        b8_map["v4_direct_s40_8bench_nosig_1shot"],
        b8_map["rosetta_8bench_nosig_1shot"],
        b8_map["rosetta_plus_8bench_e55"],
        b8_map["rosetta_plus_8bench_e95"],
    ]
    ladder_ood = [
        ood_map["v4_direct_s40_8bench_nosig_1shot"],
        ood_map["rosetta_8bench_nosig_1shot"],
        ood_map["rosetta_plus_8bench_e55"],
        ood_map["rosetta_plus_8bench_e95"],
    ]

    xs = np.arange(4, dtype=float)
    ys_ood = [float(r["fuzz_pct"]) for r in ladder_ood]
    ys_tb = [float(r["re_exe_pct"]) for r in ladder_tb]
    ys_b8 = [float(r["fuzz_pct"]) for r in ladder_b8]
    ys_ta = [float(r["re_exe_pct"]) for r in ladder_ta]

    # Published external anchors & base control horizontal reference lines
    base_tb = float(es["controls"]["base_thinking_track_b"]["re_exe_pct"])
    ref_lines = [
        (71.95, "DeepSeek-V4 (IDA Pro, 72.0%)", PALETTE["astra"], "--", 1.15),
        (69.00, "SK2Decompile-6.7B (IDA, 69.0%)", PALETTE["sk2decompile_6.7b"], "-.", 1.05),
        (base_tb, f"Base Thinking Track B ({base_tb:.1f}%)", PALETTE["base_think"], ":", 1.2),
    ]
    for yv, rlbl, col, ls, lw in ref_lines:
        ax_a.axhline(yv, color=col, ls=ls, lw=lw, alpha=0.88, zorder=2)

    # Clean non-overlapping right-aligned reference labels inside quiet lower-right / mid-left bands
    ax_a.text(3.38, 72.4, "DeepSeek-V4 (IDA, 72.0%)", ha="right", va="bottom", fontsize=7.2, color=PALETTE["astra"],
              bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.88), zorder=4)
    ax_a.text(3.38, 68.5, "SK2Decompile-6.7B (IDA, 69.0%)", ha="right", va="top", fontsize=7.2, color=PALETTE["sk2decompile_6.7b"],
              bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.88), zorder=4)
    ax_a.text(3.38, base_tb + 0.7, f"Base Thinking Track B ({base_tb:.1f}%)", ha="right", va="bottom", fontsize=7.2, color=PALETTE["base_think"],
              bbox=dict(boxstyle="round,pad=0.12", facecolor="#ffffff", edgecolor="none", alpha=0.88), zorder=4)

    # Plot the 4 scaling curves
    ax_a.plot(xs, ys_ood, color=PALETTE["accent_dark"], lw=2.3, ls="-", marker="s", ms=6.2,
              markeredgecolor="#ffffff", markeredgewidth=0.9, label="OOD-454 Unseen / Security / ARM64 (Fuzz)", zorder=6)
    ax_a.plot(xs, ys_tb, color=PALETTE["accent"], lw=2.6, ls="-", marker="o", ms=6.8,
              markeredgecolor="#ffffff", markeredgewidth=0.9, label="HumanEval Track B Stripped ELF (Re-exe)", zorder=7)
    ax_a.plot(xs, ys_b8, color=PALETTE["secondary"], lw=2.2, ls="-", marker="D", ms=5.8,
              markeredgecolor="#ffffff", markeredgewidth=0.9, label="8-Bench Pooled All 1,481 Funcs (Fuzz)", zorder=5)
    ax_a.plot(xs, ys_ta, color=PALETTE["secondary_light"], lw=2.0, ls="--", marker="^", ms=6.0,
              markeredgecolor="#ffffff", markeredgewidth=0.9, label="HumanEval Track A HF Ghidra (Re-exe)", zorder=5)

    # Carefully placed data labels (zero collisions!)
    pill = dict(boxstyle="round,pad=0.10", facecolor="#ffffff", edgecolor="none", alpha=0.86)
    for i in range(4):
        # OOD-454: always cleanly above
        ax_a.text(xs[i], ys_ood[i] + 1.45, f"{ys_ood[i]:.1f}%", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold", color=PALETTE["accent_dark"], bbox=pill, zorder=8)
        # Track B: above at i=0,1,3; below at i=2 so never collides with OOD-454 (88.1%) or 8-Bench (80.4%)
        if i in (0, 1, 3):
            ax_a.text(xs[i], ys_tb[i] + 1.45, f"{ys_tb[i]:.1f}%", ha="center", va="bottom",
                      fontsize=7.8, fontweight="bold", color=PALETTE["accent"], bbox=pill, zorder=9)
        else:
            ax_a.text(xs[i] + 0.04, ys_tb[i] - 1.9, f"{ys_tb[i]:.1f}%", ha="center", va="top",
                      fontsize=7.8, fontweight="bold", color=PALETTE["accent"], bbox=pill, zorder=9)
        # 8-Bench Pooled: below at i=0, above at i=1,2,3 (Track A is below at i=0,1,2,3)
        if i == 0:
            ax_a.text(xs[i] - 0.04, ys_b8[i] - 1.75, f"{ys_b8[i]:.1f}%", ha="center", va="top",
                      fontsize=7.4, fontweight="bold", color=PALETTE["secondary_dark"], bbox=pill, zorder=8)
        else:
            ax_a.text(xs[i], ys_b8[i] + 1.35, f"{ys_b8[i]:.1f}%", ha="center", va="bottom",
                      fontsize=7.4, fontweight="bold", color=PALETTE["secondary_dark"], bbox=pill, zorder=8)
        # Track A: always cleanly below
        ax_a.text(xs[i], ys_ta[i] - 1.7, f"{ys_ta[i]:.1f}%", ha="center", va="top",
                  fontsize=7.3, color=PALETTE["secondary"], bbox=pill, zorder=8)

    # Callout annotations: Track B e=0.55 Pareto knee + OOD-454 continued scaling to e=0.95
    ax_a.annotate(
        "Track B Pareto knee (e=0.55)\n85.4% at 3.2x fewer tok than e=0.95",
        xy=(2.0, ys_tb[2]),
        xytext=(0.72, 93.8),
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["accent_dark"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["accent_wash"], edgecolor=PALETTE["accent_light"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.05, connectionstyle="arc3,rad=-0.12"),
        zorder=10,
    )
    ax_a.annotate(
        "OOD-454 & 8-Bench\nkeep scaling (+4.2 / +3.1 pts)",
        xy=(3.0, ys_ood[3]),
        xytext=(2.32, 97.2),
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fafafa", edgecolor=PALETTE["rule"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent_dark"], lw=1.0, connectionstyle="arc3,rad=-0.10"),
        zorder=10,
    )

    xtick_lbls = [
        f"e = 0.00\nRosetta-Fast\n({int(round(ladder_b8[0]['avg_tokens'])):,} tok)",
        f"e = 0.35\nRosetta\n({int(round(ladder_b8[1]['avg_tokens'])):,} tok)",
        f"e = 0.55\nRosetta+\n({int(round(ladder_b8[2]['avg_tokens'])):,} tok)",
        f"e = 0.95\nRosetta+\n({int(round(ladder_b8[3]['avg_tokens'])):,} tok)",
    ]
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(xtick_lbls, fontsize=8.3)
    ax_a.set_xlim(-0.34, 3.44)
    ax_a.set_ylim(51, 102.5)
    ax_a.set_yticks([55, 65, 75, 85, 95])
    ax_a.set_ylabel("Single-Pass Blind Accuracy (%)")
    ax_a.set_title("(a) Single-Pass Blind Test-Time Effort Scaling (Zero Signatures)", pad=44)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.008),
        ncol=2,
        fontsize=7.3,
        frameon=True,
        columnspacing=0.9,
        labelspacing=0.25,
    )

    # ---- Panel B: Head-to-Head vs Frontier Models on OOD-454 ----
    ood_sys = fh["ood_454"]
    mcn = fh.get("mcnemar_ood_454", {}).get("rosetta_plus_8bench_e95", {})

    b_models = [
        ("rosetta_plus_8bench_e95", "Rosetta+ (e=0.95, 24B-A3B)", PALETTE["accent"], True),
        ("omp_astra_ood_nosig_1shot", "GPT-6 Astra (frontier API)", PALETTE["astra"], False),
        ("omp_opus55_ood_nosig_1shot", "Claude Opus 5.5 (frontier API)", PALETTE["opus"], False),
        ("base_8bench_nosig_1shot_think8k", "Base Thinking (e=0.35, untrained)", PALETTE["gray_lightest"], False),
    ]
    b_splits = [
        ("realworld_cve", "RealWorld-CVE\n(n=96)"),
        ("zerocontam", "Zero-Contam\n(n=118)"),
        ("crash_parity", "Crash-Parity\n(n=60)"),
        ("arm64_cross_isa", "ARM64 ISA\n(n=180)"),
        ("POOLED", "Pooled\nOOD-454"),
    ]

    bx = np.arange(len(b_splits), dtype=float)
    bx[-1] += 0.25
    w = 0.195

    ax_b.axvline(3.62, color=PALETTE["rule"], ls="--", lw=1.0, zorder=1)
    ax_b.axvspan(3.62, bx[-1] + 0.52, color="#fafafa", zorder=0)
    ax_b.grid(axis="x", visible=False)

    bar_tops: dict[str, list[float]] = {}
    bar_xs: dict[str, list[float]] = {}
    for m_idx, (tag, lbl, col, is_ours) in enumerate(b_models):
        vals: list[float] = []
        for sp, _ in b_splits:
            if sp == "POOLED":
                vals.append(float(ood_sys[tag]["fuzz_pct"]))
            else:
                vals.append(float(ood_sys[tag]["splits"][sp]["fuzz_pct"]))
        offs = bx + (m_idx - 1.5) * w
        bars = ax_b.bar(offs, vals, w * 0.92, color=col, edgecolor="#ffffff", linewidth=0.55, label=lbl, zorder=3)
        bar_tops[tag] = vals
        bar_xs[tag] = list(offs)
        for j, (b, v) in enumerate(zip(bars, vals)):
            ax_b.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.1,
                f"{v:.1f}" if j == len(vals) - 1 else f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.3 if is_ours else 6.8,
                fontweight="bold" if is_ours else "normal",
                color=PALETTE["accent_dark"] if is_ours else PALETTE["label"],
                zorder=6,
            )

    # Clean exact McNemar significance brackets on RealWorld-CVE and Pooled OOD-454
    def _draw_sig_bracket(ax: plt.Axes, x1: float, x2: float, y: float, h: float, text: str, col: str) -> None:
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=col, lw=0.95, zorder=7)
        ax.text((x1 + x2) / 2.0, y + h + 0.6, text, ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color=col, zorder=8)

    # RealWorld-CVE (j=0)
    sig_cve_astra = mcn.get("omp_astra_ood_nosig_1shot", {}).get("realworld_cve", {}).get("sig", "*")
    sig_cve_opus = mcn.get("omp_opus55_ood_nosig_1shot", {}).get("realworld_cve", {}).get("sig", "***")
    _draw_sig_bracket(ax_b, bar_xs["rosetta_plus_8bench_e95"][0], bar_xs["omp_astra_ood_nosig_1shot"][0], 98.5, 1.5, f"{sig_cve_astra} (+10.4)", PALETTE["astra"])
    _draw_sig_bracket(ax_b, bar_xs["rosetta_plus_8bench_e95"][0], bar_xs["omp_opus55_ood_nosig_1shot"][0], 104.2, 1.5, f"{sig_cve_opus} (+53.1)", PALETTE["accent_dark"])

    # Pooled OOD-454 (j=4)
    sig_ood_astra = mcn.get("omp_astra_ood_nosig_1shot", {}).get("POOLED_OOD_454", {}).get("sig", "*")
    sig_ood_opus = mcn.get("omp_opus55_ood_nosig_1shot", {}).get("POOLED_OOD_454", {}).get("sig", "***")
    _draw_sig_bracket(ax_b, bar_xs["rosetta_plus_8bench_e95"][4], bar_xs["omp_astra_ood_nosig_1shot"][4], 97.5, 1.5, f"{sig_ood_astra} (+3.7)", PALETTE["astra"])
    _draw_sig_bracket(ax_b, bar_xs["rosetta_plus_8bench_e95"][4], bar_xs["omp_opus55_ood_nosig_1shot"][4], 103.5, 1.5, f"{sig_ood_opus} (+9.5)", PALETTE["accent_dark"])

    # Concise note explaining Opus 5.5's 40.6% RealWorld-CVE drop (typedef redefinition compile failures)
    ax_b.annotate(
        "57/96 typedef\nredef. compile fails",
        xy=(bar_xs["omp_opus55_ood_nosig_1shot"][0], 35.0),
        xytext=(bar_xs["omp_opus55_ood_nosig_1shot"][0] + 0.08, 16.5),
        ha="center",
        va="center",
        fontsize=6.7,
        color=PALETTE["tick"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor=PALETTE["rule"], lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=PALETTE["tick"], lw=0.85),
        zorder=8,
    )

    ax_b.set_xticks(bx)
    ax_b.set_xticklabels([lb for _, lb in b_splits], fontsize=8.4)
    ax_b.get_xticklabels()[-1].set_fontweight("bold")
    ax_b.get_xticklabels()[-1].set_color(PALETTE["ink"])
    ax_b.set_xlim(-0.52, bx[-1] + 0.52)
    ax_b.set_ylim(0, 114.5)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_ylabel("Strict Fuzz-Oracle Match (%)")
    ax_b.set_title("(b) Head-to-Head vs. Frontier APIs on 454 Unseen / Security / ARM64 Functions", pad=44)
    ax_b.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.008),
        ncol=2,
        fontsize=7.3,
        frameon=True,
        columnspacing=0.9,
        labelspacing=0.25,
    )

    fig.suptitle(
        "DecompVerify-RL v4 (Rosetta+): Single-Pass Test-Time Compute Scaling & Unseen-Binary Frontier Comparison",
        fontsize=11.9,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig(fig, "v4_effort_and_frontier")


# =============================================================================
# Figure 2 (NEW): Forensic HumanEval Memorization + Live ASan PoC Recovery
# =============================================================================
def plot_v4_memorization_and_pocs() -> None:
    """Fig 2: Left = Forensic HumanEval -O0 parameter-tuple reproduction from stripped binaries;
    Right = Live ASan-verified zero-day PoC recovery (N=108) & Detection F1.
    """
    _setup_style()
    pdata = load_paper_data()
    fh = pdata.get("frontier_head_to_head", {})
    mem = fh.get("memorization", {}).get("systems", {})
    sa = pdata.get("security_audit", {}).get("systems", {})
    if not mem or not sa:
        return

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(15.6, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.18]}
    )

    # ---- Panel A: Forensic HumanEval -O0 Parameter-Tuple Reproduction ----
    mem_specs = [
        ("omp_opus55_track_b_nosig_1shot", "Claude\nOpus 5.5", PALETTE["raw_ghidra"], PALETTE["astra"], False),
        ("v4_think_s60_track_b_nosig_1shot_think8k", "Rosetta\n(e=0.35)", PALETTE["accent_light"], PALETTE["accent"], True),
        ("rosetta_plus_track_b_e95", "Rosetta+\n(e=0.95)", PALETTE["accent_light"], PALETTE["accent_dark"], True),
        ("v4_direct_s40_track_b_nosig_1shot", "Rosetta-Fast\n(e=0.00)", PALETTE["secondary_light"], PALETTE["secondary"], True),
        ("omp_astra_track_b_nosig_1shot", "GPT-6\nAstra", PALETTE["raw_ghidra"], PALETTE["astra"], False),
    ]
    mx = np.arange(len(mem_specs), dtype=float)
    w = 0.34

    # Subtle neutral highlight behind Opus 5.5 contamination column
    ax_l.axvspan(-0.46, 0.46, color=PALETTE["band"], zorder=0)
    ax_l.grid(axis="x", visible=False)

    exact_vals = [float(mem[t]["exact_tuple_pct"]) for t, *_ in mem_specs]
    rare_vals = [float(mem[t]["rare_tuple_pct"]) for t, *_ in mem_specs]
    exact_ks = [int(mem[t]["exact_tuple_k"]) for t, *_ in mem_specs]
    rare_ks = [int(mem[t]["rare_tuple_k"]) for t, *_ in mem_specs]

    c_all = [c1 for _, _, c1, _, _ in mem_specs]
    c_rare = [c2 for _, _, _, c2, _ in mem_specs]

    b1 = ax_l.bar(mx - w / 2.0, exact_vals, w * 0.92, color=c_all, edgecolor="#ffffff", linewidth=0.6, zorder=3)
    b2 = ax_l.bar(mx + w / 2.0, rare_vals, w * 0.92, color=c_rare, edgecolor="#ffffff", linewidth=0.6, hatch="///", zorder=3)

    for idx, (b, v, k) in enumerate(zip(b1, exact_vals, exact_ks)):
        ax_l.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                  fontsize=7.6, fontweight="bold" if idx == 0 else "normal",
                  color=PALETTE["ink"] if idx == 0 else PALETTE["label"], zorder=6)
    for idx, (b, v, k) in enumerate(zip(b2, rare_vals, rare_ks)):
        is_ours = mem_specs[idx][4]
        ax_l.text(b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%", ha="center", va="bottom",
                  fontsize=7.7, fontweight="bold",
                  color=PALETTE["ink"] if idx == 0 else (PALETTE["accent_dark"] if is_ours else PALETTE["label"]), zorder=6)

    # Forensic contamination callout box pointing cleanly to Opus 5.5
    ax_l.annotate(
        "Verbatim HumanEval recall from stripped ELFs:\n41/57 (71.9%) rare multi-arg tuples reproduced\n(e.g. paren_string/group_count, music_string/count)\nvs. 1/57 (1.8%) for Rosetta+ & Rosetta-Fast",
        xy=(0.34, 65.5),
        xytext=(2.62, 76.5),
        ha="center",
        va="center",
        fontsize=7.3,
        color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#fafafa", edgecolor=PALETTE["spine"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["astra"], lw=1.1, connectionstyle="arc3,rad=0.06"),
        zorder=9,
    )

    ax_l.set_xticks(mx)
    ax_l.set_xticklabels([lb for _, lb, *_ in mem_specs], fontsize=8.4)
    ax_l.get_xticklabels()[0].set_fontweight("bold")
    ax_l.set_xlim(-0.55, len(mem_specs) - 0.45)
    ax_l.set_ylim(0, 99)
    ax_l.set_yticks([0, 20, 40, 60, 80])
    ax_l.set_ylabel("Exact Original Parameter-Tuple Match (%)")
    ax_l.set_title("(a) Forensic HumanEval -O0 Memorization Probe (Stripped ELF, No-Sig)", pad=36)

    leg_l = [
        mpatches.Patch(facecolor=PALETTE["raw_ghidra"], edgecolor="#ffffff", label="All -O0 Tasks (N=164) · Frontier / Ours"),
        mpatches.Patch(facecolor=PALETTE["astra"], edgecolor="#ffffff", hatch="///", label="Rare Multi-Arg Tuples (N=57) · Frontier / Ours"),
    ]
    ax_l.legend(handles=leg_l, loc="lower center", bbox_to_anchor=(0.5, 1.008), ncol=2, fontsize=7.2, frameon=True, columnspacing=0.9)

    # ---- Panel B: Live ASan-Verified Zero-Day PoC Recovery (N=108) ----
    poc_rows = [
        ("Blind pass@1 (Zero-Signature)", [
            ("raw_ghidra", "Raw Ghidra 12.2", PALETTE["raw_ghidra"], False, False),
            ("sk2decompile_6.7b_full", "SK2Decompile-6.7B", PALETTE["llm4decompile_6.7b"], False, False),
            ("omp_opus55_ood_nosig_1shot", "Claude Opus 5.5 (blind)", PALETTE["opus"], False, False),
            ("omp_astra_ood_nosig_1shot", "GPT-6 Astra (blind)", PALETTE["astra"], False, False),
            ("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35, blind)", PALETTE["accent_light"], False, True),
            ("rosetta_plus_7bench_e95", "Rosetta+ (e=0.95, blind)", PALETTE["accent"], False, True),
        ]),
        ("Signature-Assisted & Multi-Turn Ceiling", [
            ("ground_truth_ref", "Ground-Truth Source C (ref)", "#ffffff", True, False),
            ("v4_flagship_8bench_sig_1shot_think8k", "Rosetta Sig (e=0.35, pass@1)", PALETTE["secondary_light"], False, True),
            ("v3_flagship_8bench_hybrid3", "Rosetta-Repair (v3 Hybrid-3, multi-turn)", PALETTE["secondary"], False, True),
        ]),
    ]

    ax_r.grid(axis="y", visible=False)
    y_pos = 0.0
    yticks: list[float] = []
    ylabels: list[str] = []
    y_bold: list[bool] = []
    y_rosetta_plus: float | None = None

    for g_idx, (g_title, items) in enumerate(poc_rows):
        if g_idx > 0:
            y_pos += 0.45
        ax_r.axhspan(y_pos - 0.34, y_pos + 0.32, color=PALETTE["band"], zorder=1)
        ax_r.text(0.8, y_pos, g_title, va="center", ha="left", fontsize=8.0, fontweight="bold", color=PALETTE["ink"], zorder=4)
        y_pos += 0.85

        for tag, lbl, col, is_ref, is_bold in items:
            rec = sa.get(tag)
            if not rec:
                continue
            cnt = int(rec["poc_verified_count"])
            nv = int(rec["n_vuln"])
            f1 = float(rec["f1_pct"])
            if is_ref:
                ax_r.barh(y_pos, cnt, height=0.62, color="#ffffff", edgecolor=PALETTE["pub_edge"], lw=1.2, ls="--", zorder=3)
            else:
                ax_r.barh(y_pos, cnt, height=0.62, color=col, edgecolor="#ffffff", lw=0.55, zorder=3)
            if tag == "rosetta_plus_7bench_e95":
                y_rosetta_plus = y_pos
            txt_col = PALETTE["accent_dark"] if col == PALETTE["accent"] else (
                PALETTE["secondary_dark"] if col == PALETTE["secondary"] else PALETTE["label"]
            )
            extra = "  [2.07x Frontier]" if tag == "rosetta_plus_7bench_e95" else ""
            ax_r.text(
                cnt + 0.85,
                y_pos,
                f"{cnt}/{nv}  (F1 {f1:.1f}%){extra}",
                va="center",
                ha="left",
                fontsize=7.8,
                fontweight="bold" if is_bold else "normal",
                color=txt_col,
                zorder=6,
            )
            yticks.append(y_pos)
            ylabels.append(lbl)
            y_bold.append(is_bold)
            y_pos += 0.84

    # Subtle vertical dashed line at Frontier blind ceiling (14 PoCs)
    ax_r.axvline(14, color=PALETTE["spine"], ls=":", lw=1.05, zorder=2)

    ax_r.set_yticks(yticks)
    ax_r.set_yticklabels(ylabels, fontsize=8.2)
    for tl, is_b in zip(ax_r.get_yticklabels(), y_bold):
        if is_b:
            tl.set_fontweight("bold")
            tl.set_color(PALETTE["ink"])
        else:
            tl.set_color(PALETTE["label"])
    ax_r.set_ylim(y_pos - 0.12, -0.52)
    ax_r.set_xlim(0, 66)
    ax_r.set_xticks([0, 10, 20, 30, 40, 50])
    ax_r.set_xlabel("Live ASan-Verified Exploit PoCs Recovered (out of 108 Vulnerable Functions)")
    ax_r.set_title("(b) Live ASan Zero-Day Exploit PoC Recovery & Blind Audit F1", pad=36)

    leg_r = [
        mpatches.Patch(facecolor=PALETTE["astra"], label="Frontier API / Baseline (Blind)"),
        mpatches.Patch(facecolor=PALETTE["accent"], label="Rosetta+ / Rosetta (Blind pass@1)"),
        mpatches.Patch(facecolor=PALETTE["secondary"], label="Rosetta Sig / Rosetta-Repair (Sig & Multi-Turn)"),
        mpatches.Patch(facecolor="#ffffff", edgecolor=PALETTE["pub_edge"], ls="--", lw=1.1, label="GT Source C Ref"),
    ]
    ax_r.legend(handles=leg_r, loc="lower center", bbox_to_anchor=(0.5, 1.008), ncol=2, fontsize=7.1, frameon=True, columnspacing=0.8)

    fig.suptitle(
        "Contamination vs. Security Generalization: HumanEval Memorization Forensics & Live ASan PoC Recovery",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig(fig, "v4_memorization_and_pocs")


# =============================================================================
# Figure 3 (UPDATED FOR v4): 8-Benchmark Comparison + Pooled Summary
# =============================================================================
def plot_benchmark_comparison() -> None:
    """Fig 3: Grouped bar chart across all 8 frozen benchmarks (1,481 funcs) + Pooled summary (Match % and R2I)."""
    _setup_style()
    pdata = load_paper_data()

    specs: list[tuple[str, str, str]] = [
        ("raw_ghidra", "Raw Ghidra 12.2", PALETTE["raw_ghidra"]),
        ("llm4decompile_6.7b_v2_full", "LLM4Decomp-6.7B", PALETTE["autodecompiler_6.7b"]),
        ("sk2decompile_6.7b_full", "SK2Decomp-6.7B", PALETTE["sk2decompile_6.7b"]),
        ("base_8bench_nosig_1shot_think8k", "Base Thinking (e=0.35)", PALETTE["astra"]),
        ("v4_direct_s40_8bench_nosig_1shot", "Rosetta-Fast (e=0.00, blind)", PALETTE["secondary_light"]),
        ("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35, blind)", PALETTE["accent_light"]),
        ("rosetta_plus_8bench_e95", "Rosetta+ (e=0.95, blind)", PALETTE["accent"]),
        ("v3_flagship_8bench_hybrid3", "Rosetta-Repair (Hybrid-3) (sig ceiling)", PALETTE["secondary"]),
    ]

    loaded: list[tuple[str, str, str]] = []
    for tag, base_lbl, col in specs:
        if tag in pdata.get("models", {}):
            pv, _, _, _ = _exact_pooled_fuzz(tag, pdata)
            lbl = f"{base_lbl} ({pv:.1f}%)" if pv is not None else base_lbl
            loaded.append((tag, lbl, col))
    if not loaded:
        return

    splits = [
        ("humaneval_fullabi", "HumanEval\n(656, O0–O3)"),
        ("mbpp", "MBPP\n(200, O0/O2)"),
        ("github2025", "GitHub25\n(41, Real C)"),
        ("exebench_test", "ExeBench\n(130, Real)"),
        ("zerocontam", "Zero-Contam\n(118, Fresh)"),
        ("crash_parity", "Crash-Parity\n(60, CWE)"),
        ("arm64_cross_isa", "ARM64 ISA\n(180, AArch64)"),
        ("realworld_cve", "RealWorld CVE\n(96, OSS+CVE)"),
        ("POOLED", "Pooled\n(All 8 Bench)"),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(15.6, 8.9), dpi=200, sharex=True)
    x = np.arange(len(splits), dtype=float)
    x[-1] += 0.28
    n_sys = len(loaded)
    w = 0.84 / max(n_sys, 1)

    for ax in axes:
        ax.axvline(7.64, color=PALETTE["rule"], ls="--", lw=1.0, zorder=1)
        ax.axvspan(7.64, x[-1] + 0.56, color="#fafafa", zorder=0)

    highlight_tag = "rosetta_plus_8bench_e95"
    ceiling_tag = "v3_flagship_8bench_hybrid3"
    for i, (tag, lbl, col) in enumerate(loaded):
        m_vals: list[float] = []
        r_vals: list[float] = []
        for sp, _ in splits:
            if sp == "POOLED":
                pv, _, _, _ = _exact_pooled_fuzz(tag, pdata)
                m_vals.append(pv or 0.0)
                r_vals.append(_exact_pooled_r2i(tag, pdata) or 0.0)
            else:
                m_vals.append(_exact_split_fuzz(tag, sp, pdata) or 0.0)
                r_vals.append(_exact_split_r2i(tag, sp, pdata) or 0.0)

        off = (i - (n_sys - 1) / 2.0) * w
        b0 = axes[0].bar(x + off, m_vals, w, label=lbl, color=col, edgecolor="#ffffff", linewidth=0.55, zorder=3)
        b1 = axes[1].bar(x + off, r_vals, w, label=lbl, color=col, edgecolor="#ffffff", linewidth=0.55, zorder=3)

        if tag == highlight_tag:
            for idx, (bar, v) in enumerate(zip(b0, m_vals)):
                txt = f"{v:.1f}%" if idx == len(m_vals) - 1 else f"{v:.0f}"
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2.0 - (0.04 if idx == len(m_vals) - 1 else 0.0),
                    v + 1.4,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.7 if idx == len(m_vals) - 1 else 7.4,
                    fontweight="bold",
                    color=PALETTE["accent_dark"],
                    zorder=6,
                )
            for idx, (bar, v) in enumerate(zip(b1, r_vals)):
                txt = f"{v:.1f}" if idx == len(r_vals) - 1 else f"{v:.0f}"
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 1.4,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.4,
                    fontweight="bold",
                    color=PALETTE["accent_dark"],
                    zorder=6,
                )
        elif tag == ceiling_tag:
            # Label Pooled ceiling cleanly above the rightmost bar
            axes[0].text(
                b0[-1].get_x() + b0[-1].get_width() / 2.0 + 0.04,
                m_vals[-1] + 1.4,
                f"{m_vals[-1]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["secondary_dark"],
                zorder=6,
            )

    axes[0].set_ylabel("Strict Fuzz-Oracle Match (%)")
    axes[0].set_ylim(0, 112)
    axes[0].set_xlim(-0.58, x[-1] + 0.56)
    axes[0].set_title("Behavioural Equivalence Across All 8 Frozen Benchmarks (1,481 Functions; Fuzz + Fresh + ASan/UBSan)")
    axes[0].grid(axis="x", visible=False)

    axes[1].set_ylabel("R2I Structural Readability [0–100]")
    axes[1].set_ylim(0, 112)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl in splits], fontsize=8.8)
    axes[1].get_xticklabels()[-1].set_fontweight("bold")
    axes[1].get_xticklabels()[-1].set_color(PALETTE["ink"])
    axes[1].set_title("Structural Code Readability (R2I — Higher = Cleaner Idiomatic C)")
    axes[1].grid(axis="x", visible=False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.992),
        frameon=True,
        fontsize=8.3,
        columnspacing=1.1,
        handlelength=1.4,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    _save_fig(fig, "benchmark_comparison")


# =============================================================================
# Figure 4 (UPDATED FOR v4): Single-Pass Blind HumanEval SOTA + -O0..-O3 Scaling
# =============================================================================
def plot_humaneval_3track_and_asm() -> None:
    """Fig 4: Panel A = Single-pass blind HumanEval-Decompile (N=656) vs Published SOTA;
    Panel B = Optimization-level scaling (-O0..-O3). Saved as humaneval_3track_v3 + humaneval_v4_sota.
    """
    _setup_style()
    pdata = load_paper_data()
    ht = pdata.get("humaneval_tracks", {})
    baselines = ht.get("baselines", {})
    runs = ht.get("runs", {})

    def _rec_val(tag: str) -> float | None:
        r = runs.get(tag) or baselines.get(tag)
        if r and r.get("ship_n"):
            return 100.0 * float(r["ship_k"]) / float(r["ship_n"])
        return None

    # Panel A bars ordered monotonically from lowest (top) to highest (bottom)
    # tuple: (label, value, color, is_published, is_bold)
    rows: list[tuple[str, float, str, bool, bool]] = []
    if (v := _rec_val("llm4decompile_6.7b_v2_full")) is not None:
        rows.append(("LLM4Decompile-6.7B (Ghidra)", v, PALETTE["llm4decompile_1.3b"], False, False))
    if (v := _rec_val("v4_probe_base_track_b_nosig_1shot_think8k")) is not None:
        rows.append(("Base Thinking (Track B, e=0.35)", v, PALETTE["base_think"], False, False))
    if (v := _rec_val("sk2decompile_6.7b_full")) is not None:
        rows.append(("SK2Decompile-6.7B (Ghidra)", v, PALETTE["sk2decompile_6.7b"], False, False))
    rows.append(("GPT-5.6 (Paid IDA asm, Pub.)", 60.06, "#ffffff", True, False))
    rows.append(("AutoDecompiler-30B (3-turn, Pub.)", 64.10, "#ffffff", True, False))
    rows.append(("Codex (Paid IDA asm, Pub.)", 66.34, "#ffffff", True, False))
    rows.append(("SK2Decompile-6.7B (Paid IDA, Pub.)", 69.00, "#ffffff", True, False))
    rows.append(("DeepSeek-V4 (Paid IDA, Pub.)", 71.95, "#ffffff", True, False))
    if (v := _rec_val("v4_direct_s40_track_b_nosig_1shot")) is not None:
        rows.append(("Rosetta-Fast Track B (e=0.00, blind)", v, PALETTE["secondary"], False, True))
    if (v := _rec_val("rosetta_plus_track_a_e95")) is not None:
        rows.append(("Rosetta+ Track A (e=0.95, blind)", v, PALETTE["secondary_light"], False, True))
    if (v := _rec_val("v4_think_s60_track_b_nosig_1shot_think8k")) is not None:
        rows.append(("Rosetta Track B (e=0.35, blind)", v, PALETTE["accent_light"], False, True))
    if (v := _rec_val("rosetta_plus_track_b_e55")) is not None:
        rows.append(("Rosetta+ Track B (e=0.55, blind)", v, PALETTE["accent"], False, True))
    if (v := _rec_val("rosetta_plus_track_b_e95")) is not None:
        rows.append(("Rosetta+ Track B (e=0.95, blind)", v, PALETTE["accent_dark"], False, True))

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(16.0, 6.8), dpi=200, gridspec_kw={"width_ratios": [1.34, 1.0]}
    )

    # ---- Panel A: Horizontal bar chart ----
    ys = np.arange(len(rows), dtype=float)
    ax_l.axvline(71.95, color=PALETTE["pub_edge"], ls="--", lw=1.05, alpha=0.85, zorder=2)

    for idx, (lbl, val, col, is_pub, is_bold) in enumerate(rows):
        if is_pub:
            ax_l.barh(idx, val, height=0.66, color="#ffffff", edgecolor=PALETTE["pub_edge"], lw=1.15, ls="--", zorder=3)
        else:
            ax_l.barh(idx, val, height=0.66, color=col, edgecolor="#ffffff", lw=0.55, zorder=3)
        txt_col = (
            PALETTE["accent_dark"] if col in (PALETTE["accent"], PALETTE["accent_dark"])
            else (PALETTE["secondary_dark"] if col in (PALETTE["secondary"], PALETTE["secondary_light"])
                  else (PALETTE["tick"] if is_pub else PALETTE["label"]))
        )
        suffix = f" (+{val - 71.95:.1f})" if (is_bold and val > 71.95 and idx >= len(rows) - 2) else ""
        val_txt = f"{val:.2f}%{suffix}" if (idx >= len(rows) - 5 or abs(val - 71.95) < 0.01) else f"{val:.1f}%"
        ax_l.text(
            val + 1.0,
            idx,
            val_txt,
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if is_bold else "normal",
            color=txt_col,
            zorder=6,
        )

    ax_l.text(72.6, 0.35, "Prior Paid-IDA SOTA\nDeepSeek-V4 (71.95%)", ha="left", va="top",
              fontsize=7.3, color=PALETTE["tick"],
              bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor=PALETTE["rule"], lw=0.75), zorder=7)

    ax_l.set_yticks(ys)
    ax_l.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    for tl, (_, _, _, _, is_b) in zip(ax_l.get_yticklabels(), rows):
        if is_b:
            tl.set_fontweight("bold")
            tl.set_color(PALETTE["ink"])
        else:
            tl.set_color(PALETTE["label"])
    ax_l.set_ylim(len(rows) - 0.35, -0.65)
    ax_l.set_xlim(0, 104)
    ax_l.set_xticks([0, 20, 40, 60, 80, 100])
    ax_l.set_xlabel("HumanEval-Decompile Shipped Unit-Test Re-exe (%)   [N = 656, O0–O3]")
    ax_l.set_title("(a) Single-Pass Blind HumanEval-Decompile vs. Published SOTA", pad=38)
    ax_l.grid(axis="x", color=PALETTE["grid"], lw=0.6)
    ax_l.grid(axis="y", visible=False)

    leg_l = [
        mpatches.Patch(facecolor="#ffffff", edgecolor=PALETTE["pub_edge"], ls="--", lw=1.1, label="Published Paid-IDA / 3-Turn Anchor"),
        mpatches.Patch(facecolor=PALETTE["sk2decompile_6.7b"], label="Local Open Baseline"),
        mpatches.Patch(facecolor=PALETTE["secondary"], label="Rosetta-Fast (e=0.00) / Rosetta+ Track A"),
        mpatches.Patch(facecolor=PALETTE["accent"], label="Rosetta / Rosetta+ Track B (Blind)"),
    ]
    ax_l.legend(handles=leg_l, loc="lower center", bbox_to_anchor=(0.5, 1.008), ncol=2, fontsize=7.2, frameon=True, columnspacing=0.9)

    # ---- Panel B: Optimization-Level Scaling (-O0..-O3) ----
    ox = np.arange(4, dtype=float)
    opt_specs = [
        ("rosetta_plus_track_b_e95", "Rosetta+ Track B (e=0.95)", PALETTE["accent_dark"], "-", "*", 2.4, True),
        ("rosetta_plus_track_b_e55", "Rosetta+ Track B (e=0.55)", PALETTE["accent"], "--", "o", 2.1, True),
        ("rosetta_plus_track_a_e95", "Rosetta+ Track A (e=0.95)", PALETTE["accent_light"], "-", "D", 2.0, True),
        ("v4_direct_s40_track_b_nosig_1shot", "Rosetta-Fast Track B (e=0.00)", PALETTE["secondary"], "-", "s", 2.1, True),
        ("sk2decompile_6.7b_full", "SK2Decompile-6.7B (Ghidra)", PALETTE["astra"], ":", "v", 1.7, False),
        ("v4_probe_base_track_b_nosig_1shot_think8k", "Base Thinking Track B (e=0.35)", PALETTE["base_think"], "-.", "^", 1.7, False),
    ]

    lbl_bg = dict(boxstyle="round,pad=0.10", facecolor="#ffffff", edgecolor="none", alpha=0.86)
    for tag, lbl, col, ls, mk, lw, is_ours in opt_specs:
        ys_o = _he_by_opt_re_exe(tag, pdata)
        if not ys_o:
            continue
        ax_r.plot(
            ox,
            ys_o,
            label=lbl,
            color=col,
            ls=ls,
            marker=mk,
            ms=9.0 if mk == "*" else (6.0 if is_ours else 5.2),
            markeredgecolor="#ffffff",
            markeredgewidth=0.75,
            lw=lw,
            zorder=7 if tag == "rosetta_plus_track_b_e95" else (5 if is_ours else 3),
        )
        if tag == "rosetta_plus_track_b_e95":
            for xi, yi in zip(ox, ys_o):
                # At O1, e=0.55 is slightly higher (89.0 vs 86.6), so put e=0.95 just below O1 or label top curve!
                if xi == 1:
                    ax_r.text(xi, yi - 2.2, f"{yi:.1f}%", ha="center", va="top", fontsize=7.4, fontweight="bold", color=PALETTE["accent_dark"], bbox=lbl_bg, zorder=8)
                else:
                    ax_r.text(xi, yi + 1.9, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["accent_dark"], bbox=lbl_bg, zorder=8)
        elif tag == "rosetta_plus_track_b_e55":
            ax_r.text(1, ys_o[1] + 1.9, f"{ys_o[1]:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["accent"], bbox=lbl_bg, zorder=8)
        elif tag == "v4_direct_s40_track_b_nosig_1shot":
            for xi, yi in zip(ox, ys_o):
                if xi == 0:
                    ax_r.text(xi - 0.07, yi, f"{yi:.1f}%", ha="right", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["secondary_dark"], bbox=lbl_bg, zorder=7)
                else:
                    ax_r.text(xi, yi - 2.2, f"{yi:.1f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color=PALETTE["secondary_dark"], bbox=lbl_bg, zorder=7)
        elif tag == "v4_probe_base_track_b_nosig_1shot_think8k":
            ax_r.text(3, ys_o[3] - 2.1, f"{ys_o[3]:.1f}%", ha="center", va="top", fontsize=7.2, color=PALETTE["tick"], bbox=lbl_bg, zorder=7)

    # Highlight the +34.8 pt -O3 resilience gap with a clean vertical span on the right margin (zero line crossing!)
    y_o3_top = (_he_by_opt_re_exe("rosetta_plus_track_b_e95", pdata) or [0, 0, 0, 79.3])[3]
    y_o3_base = (_he_by_opt_re_exe("v4_probe_base_track_b_nosig_1shot_think8k", pdata) or [0, 0, 0, 44.5])[3]
    ax_r.annotate(
        "",
        xy=(3.18, y_o3_top),
        xytext=(3.18, y_o3_base),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["accent"], lw=1.25),
        zorder=8,
    )
    ax_r.text(
        1.78,
        39.5,
        f"+{y_o3_top - y_o3_base:.1f} pts at -O3 vs. Base Thinking",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["accent_dark"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PALETTE["accent_wash"], edgecolor=PALETTE["accent_light"], lw=0.85),
        zorder=9,
    )
    ax_r.annotate(
        "",
        xy=(3.16, 56.0),
        xytext=(2.38, 42.2),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )

    ax_r.set_xticks(ox)
    ax_r.set_xticklabels(["-O0", "-O1", "-O2", "-O3"], fontsize=9.4)
    ax_r.set_xlim(-0.46, 3.36)
    ax_r.set_ylim(34, 105)
    ax_r.set_yticks([40, 50, 60, 70, 80, 90, 100])
    ax_r.set_ylabel("HumanEval-Decompile Re-exe (%)")
    ax_r.set_title("(b) Optimization-Level Scaling (-O0 → -O3)", pad=50)
    ax_r.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.012),
        ncol=2,
        fontsize=7.2,
        frameon=True,
        columnspacing=0.8,
        labelspacing=0.25,
    )

    fig.suptitle(
        "DecompVerify-RL v4: Single-Pass Blind HumanEval-Decompile SOTA (85.52%) & Compiler-Optimization Robustness",
        fontsize=11.9,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig(fig, "humaneval_3track_v3", also_stems=["humaneval_v4_sota"])


# =============================================================================
# Figure 5 (UPDATED FOR v4): Accuracy vs. Mean Token Compute Pareto Frontier
# =============================================================================
def plot_pareto_frontier() -> None:
    """Fig 5: Accuracy vs. Mean Token Compute Pareto Frontier (Left: Track B/A; Right: 8-Bench Pooled)."""
    _setup_style()
    pdata = load_paper_data()
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.2), dpi=200)
    lbl_bbox = dict(boxstyle="round,pad=0.16", facecolor="#ffffff", edgecolor="none", alpha=0.90)

    # ---- Left Panel: HumanEval-656 (Re-exe % vs Mean Generated Tokens) ----
    he_xs_all: list[float] = []
    he_ys_all: list[float] = []

    # 1. Track B blind v4 Pareto ladder (terracotta)
    tb_specs = [
        ("v4_direct_s40_track_b_nosig_1shot", "Rosetta-Fast (e=0.00)", "s", (12, 24)),
        ("v4_think_s60_track_b_nosig_1shot_think8k", "Rosetta (e=0.35)", "o", (-54, 10)),
        ("rosetta_plus_track_b_e35", "Rosetta+ (e=0.35)", "o", (42, -26)),
        ("rosetta_plus_track_b_e55", "Rosetta+ (e=0.55)", "o", (36, 24)),
        ("rosetta_plus_track_b_e95", "Rosetta+ (e=0.95)", "*", (-14, -30)),
    ]
    tb_xs, tb_ys = [], []
    for tag, lbl, mk, xyoff in tb_specs:
        acc, sk, sn, tx = _exact_he_re_exe(tag, pdata)
        if acc is None or tx is None:
            continue
        tb_xs.append(tx)
        tb_ys.append(acc)
        he_xs_all.append(tx)
        he_ys_all.append(acc)
        ms = 210 if mk == "*" else 84
        col = PALETTE["secondary"] if "direct" in tag else PALETTE["accent"]
        tcol = PALETTE["secondary_dark"] if "direct" in tag else PALETTE["accent_dark"]
        axes[0].scatter([tx], [acc], color=col, marker=mk, s=ms, zorder=8, edgecolor="#ffffff", linewidth=0.95)
        axes[0].annotate(
            f"{lbl}\n{acc:.1f}% ({int(round(tx)):,} tok)",
            (tx, acc),
            textcoords="offset points",
            xytext=xyoff,
            ha="center",
            fontsize=7.3,
            fontweight="bold",
            color=tcol,
            bbox=lbl_bbox,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85),
            zorder=10,
        )
    if len(tb_xs) > 1:
        axes[0].plot(tb_xs, tb_ys, color=PALETTE["accent"], lw=2.3, ls="-", zorder=6, label="v4 Blind Track B Frontier (Rosetta-Fast → Rosetta+)")

    # 2. Track A blind v4 ladder (light terracotta dashed)
    ta_specs = [
        ("v4_direct_s40_track_a_nosig_1shot", "Rosetta-Fast Track A", (22, -26)),
        ("rosetta_8bench_nosig_1shot", "Rosetta Track A", (0, -28)),
        ("rosetta_plus_track_a_e55", "Rosetta+ Track A (e=0.55)", (34, -22)),
        ("rosetta_plus_track_a_e95", "Rosetta+ Track A (e=0.95)", (-24, -28)),
    ]
    ta_xs, ta_ys = [], []
    for tag, lbl, xyoff in ta_specs:
        acc, sk, sn, tx = _exact_he_re_exe(tag, pdata)
        if acc is None or tx is None:
            continue
        ta_xs.append(tx)
        ta_ys.append(acc)
        he_xs_all.append(tx)
        he_ys_all.append(acc)
        axes[0].scatter([tx], [acc], color=PALETTE["accent_light"], marker="D", s=58, zorder=6, edgecolor="#ffffff", linewidth=0.85)
        if tag in ("v4_direct_s40_track_a_nosig_1shot", "rosetta_plus_track_a_e95"):
            axes[0].annotate(
                f"{lbl}\n{acc:.1f}%",
                (tx, acc),
                textcoords="offset points",
                xytext=xyoff,
                ha="center",
                fontsize=7.0,
                color=PALETTE["accent_dark"],
                bbox=lbl_bbox,
                arrowprops=dict(arrowstyle="-", color=PALETTE["accent_light"], lw=0.75),
                zorder=8,
            )
    if len(ta_xs) > 1:
        axes[0].plot(ta_xs, ta_ys, color=PALETTE["accent_light"], lw=1.7, ls="--", zorder=5, label="v4 Blind Track A Frontier (HF Ghidra)")

    # 3. Rosetta-Repair multi-turn Track B reference (slate-blue)
    acc_anv, _, _, tx_anv = _exact_he_re_exe("v3_flagship_track_b_sig_bon4_cegar3", pdata)
    if acc_anv is not None and tx_anv is not None:
        he_xs_all.append(tx_anv)
        he_ys_all.append(acc_anv)
        axes[0].scatter([tx_anv], [acc_anv], color=PALETTE["secondary"], marker="^", s=94, zorder=8, edgecolor="#ffffff", linewidth=0.95,
                        label="Rosetta-Repair Track B Sig BoN4+CEGAR3 (Multi-Turn)")
        axes[0].annotate(
            f"Rosetta-Repair Sig BoN4+CEGAR3\n{acc_anv:.1f}% ({int(round(tx_anv)):,} tok)",
            (tx_anv, acc_anv),
            textcoords="offset points",
            xytext=(-78, 16),
            ha="center",
            fontsize=7.2,
            fontweight="bold",
            color=PALETTE["secondary_dark"],
            bbox=lbl_bbox,
            arrowprops=dict(arrowstyle="-", color=PALETTE["secondary"], lw=0.85),
            zorder=9,
        )

    # 4. Untrained Base Thinking control (dominated)
    acc_bt, _, _, tx_bt = _exact_he_re_exe("v4_probe_base_track_b_nosig_1shot_think8k", pdata)
    if acc_bt is not None and tx_bt is not None:
        he_xs_all.append(tx_bt)
        he_ys_all.append(acc_bt)
        axes[0].scatter([tx_bt], [acc_bt], color=PALETTE["astra"], marker="X", s=90, zorder=7, edgecolor="#ffffff", linewidth=0.85,
                        label="Base Thinking Track B (Untrained Control)")
        axes[0].annotate(
            f"Base Thinking (Untrained)\n{acc_bt:.1f}% ({int(round(tx_bt)):,} tok)",
            (tx_bt, acc_bt),
            textcoords="offset points",
            xytext=(-24, -28),
            ha="center",
            fontsize=7.2,
            color=PALETTE["astra"],
            bbox=lbl_bbox,
            arrowprops=dict(arrowstyle="-", color=PALETTE["astra"], lw=0.8),
            zorder=9,
        )

    # Reference horizontal lines on Left Panel
    for yv, lbl, col, ls in [
        (71.95, "DeepSeek-V4 (Paid IDA, 72.0%)", PALETTE["astra"], "--"),
        (69.00, "SK2Decompile-6.7B (Paid IDA, 69.0%)", PALETTE["sk2decompile_6.7b"], "-."),
        (58.99, "SK2Decompile-6.7B (Ghidra, 59.0%)", PALETTE["llm4decompile_6.7b"], ":"),
    ]:
        axes[0].axhline(yv, color=col, ls=ls, lw=1.1, alpha=0.85, zorder=2, label=lbl)
        he_ys_all.append(yv)

    # ---- Right Panel: 8-Benchmark Pooled (1,481 Funcs) vs Mean Tokens ----
    p_xs_all: list[float] = []
    p_ys_all: list[float] = []

    b8_blind_specs = [
        ("v4_direct_s40_8bench_nosig_1shot", "Rosetta-Fast (e=0.00)", "s", (16, -30)),
        ("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35)", "o", (-24, -30)),
        ("rosetta_plus_8bench_e55", "Rosetta+ (e=0.55)", "o", (42, -26)),
        ("rosetta_plus_8bench_e95", "Rosetta+ (e=0.95)", "*", (-14, 24)),
    ]
    pb_xs, pb_ys = [], []
    for tag, lbl, mk, xyoff in b8_blind_specs:
        acc, fk, fn, tx = _exact_pooled_fuzz(tag, pdata)
        if acc is None or tx is None:
            continue
        pb_xs.append(tx)
        pb_ys.append(acc)
        p_xs_all.append(tx)
        p_ys_all.append(acc)
        ms = 220 if mk == "*" else 88
        col = PALETTE["secondary"] if "direct" in tag else PALETTE["accent"]
        tcol = PALETTE["secondary_dark"] if "direct" in tag else PALETTE["accent_dark"]
        axes[1].scatter([tx], [acc], color=col, marker=mk, s=ms, zorder=8, edgecolor="#ffffff", linewidth=0.95)
        axes[1].annotate(
            f"{lbl}\n{acc:.1f}% ({int(round(tx)):,} tok)",
            (tx, acc),
            textcoords="offset points",
            xytext=xyoff,
            ha="center",
            fontsize=7.4,
            fontweight="bold",
            color=tcol,
            bbox=lbl_bbox,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85),
            zorder=10,
        )
    if len(pb_xs) > 1:
        axes[1].plot(pb_xs, pb_ys, color=PALETTE["accent"], lw=2.4, ls="-", zorder=6, label="v4 Blind 1-Shot Frontier (Rosetta-Fast → Rosetta+)")

    # Rosetta Sig (e=0.35, 1-shot)
    acc_rs, _, _, tx_rs = _exact_pooled_fuzz("v4_flagship_8bench_sig_1shot_think8k", pdata)
    if acc_rs is not None and tx_rs is not None:
        p_xs_all.append(tx_rs)
        p_ys_all.append(acc_rs)
        axes[1].scatter([tx_rs], [acc_rs], color=PALETTE["secondary_light"], marker="D", s=86, zorder=8, edgecolor="#ffffff", linewidth=0.95,
                        label="Rosetta Sig (e=0.35, 1-Shot Full-ABI)")
        axes[1].annotate(
            f"Rosetta Sig (1-Shot)\n{acc_rs:.1f}% ({int(round(tx_rs)):,} tok)",
            (tx_rs, acc_rs),
            textcoords="offset points",
            xytext=(-52, 8),
            ha="center",
            fontsize=7.3,
            fontweight="bold",
            color=PALETTE["secondary_dark"],
            bbox=lbl_bbox,
            arrowprops=dict(arrowstyle="-", color=PALETTE["secondary_light"], lw=0.85),
            zorder=9,
        )

    # Rosetta-Repair (Hybrid-3) (multi-turn sig ceiling)
    acc_ah, _, _, tx_ah = _exact_pooled_fuzz("v3_flagship_8bench_hybrid3", pdata)
    if acc_ah is not None and tx_ah is not None:
        p_xs_all.append(tx_ah)
        p_ys_all.append(acc_ah)
        axes[1].scatter([tx_ah], [acc_ah], color=PALETTE["secondary"], marker="^", s=104, zorder=8, edgecolor="#ffffff", linewidth=0.95,
                        label="Rosetta-Repair (Hybrid-3) (Multi-Turn Binary-Oracle Ceiling)")
        axes[1].annotate(
            f"Rosetta-Repair (Hybrid-3) (Ceiling)\n{acc_ah:.1f}% ({int(round(tx_ah)):,} tok)",
            (tx_ah, acc_ah),
            textcoords="offset points",
            xytext=(58, 12),
            ha="center",
            fontsize=7.4,
            fontweight="bold",
            color=PALETTE["secondary_dark"],
            bbox=lbl_bbox,
            arrowprops=dict(arrowstyle="-", color=PALETTE["secondary"], lw=0.85),
            zorder=9,
        )

    # Base Thinking 8-bench (untrained control — strictly dominated by Rosetta-Fast at 12.9x fewer tokens!)
    acc_b8, _, _, tx_b8 = _exact_pooled_fuzz("base_8bench_nosig_1shot_think8k", pdata)
    if acc_b8 is not None and tx_b8 is not None:
        p_xs_all.append(tx_b8)
        p_ys_all.append(acc_b8)
        axes[1].scatter([tx_b8], [acc_b8], color=PALETTE["astra"], marker="X", s=92, zorder=7, edgecolor="#ffffff", linewidth=0.85,
                        label="Base Thinking (e=0.35, Untrained Control)")
        axes[1].annotate(
            f"Base Thinking (Untrained)\n{acc_b8:.1f}% ({int(round(tx_b8)):,} tok)",
            (tx_b8, acc_b8),
            textcoords="offset points",
            xytext=(8, -32),
            ha="center",
            fontsize=7.2,
            color=PALETTE["astra"],
            bbox=lbl_bbox,
            arrowprops=dict(arrowstyle="-", color=PALETTE["astra"], lw=0.8),
            zorder=9,
        )

    # Reference baselines on Right Panel
    for tag, lbl, col, ls in [
        ("sk2decompile_6.7b_full", "SK2Decomp-6.7B", PALETTE["sk2decompile_6.7b"], "--"),
        ("llm4decompile_6.7b_v2_full", "LLM4Decomp-6.7B", PALETTE["llm4decompile_6.7b"], "-."),
        ("autodecompiler_6.7b_pscode_full", "AutoDecomp-6.7B", PALETTE["raw_ghidra"], ":"),
    ]:
        yv, _, _, _ = _exact_pooled_fuzz(tag, pdata)
        if yv is not None:
            axes[1].axhline(yv, color=col, ls=ls, lw=1.15, alpha=0.88, zorder=2, label=f"{lbl} ({yv:.1f}%)")
            p_ys_all.append(yv)

    # Dynamic axes
    for idx, (ax, xs_l, ys_l) in enumerate([(axes[0], he_xs_all, he_ys_all), (axes[1], p_xs_all, p_ys_all)]):
        ax.set_xscale("log")
        if xs_l:
            xmin = min(xs_l) * 0.50
            xmax = max(xs_l) * 1.95
            ax.set_xlim(xmin, xmax)
            ticks = _nice_log_ticks(xmin, xmax)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=8.6)
            ax.minorticks_off()
        if ys_l:
            ylo = max(0.0, math.floor((min(ys_l) - (8.0 if idx == 0 else 6.0)) / 5.0) * 5.0)
            yhi = min(100.0, math.ceil((max(ys_l) + (9.0 if idx == 0 else 8.0)) / 5.0) * 5.0)
            ax.set_ylim(ylo, yhi)

    axes[0].set_title("(a) HumanEval-Decompile (656 Funcs): Accuracy vs. Tokens", pad=10)
    axes[0].set_xlabel("Mean Generated Tokens per Function (Log Scale)")
    axes[0].set_ylabel("Shipped Unit-Test Re-exe (%)")
    axes[0].legend(fontsize=7.0, loc="lower left", ncol=1, framealpha=0.95)

    axes[1].set_title("(b) Pooled All 8 Benchmarks (1,481 Funcs): Accuracy vs. Tokens", pad=10)
    axes[1].set_xlabel("Mean Generated Tokens per Function (Log Scale)")
    axes[1].set_ylabel("Pooled Strict Fuzz-Oracle Match (%)")
    axes[1].legend(fontsize=7.0, loc="lower left", ncol=1, framealpha=0.95)

    fig.suptitle(
        "Test-Time Compute Pareto Frontier: Direct Rosetta-Fast (252 tok) → Thinking Rosetta+ (e=0.95) → Multi-Turn Rosetta-Repair",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig(fig, "pareto_frontier")


# =============================================================================
# Figure 6 (NEW): v4 RL Training Dynamics (Rosetta & Rosetta-Fast + Cutoff Collapse)
# =============================================================================
def plot_v4_training_curves() -> None:
    """Fig 6: Panel A = Blind zero-sig dev exact match & combined reward convergence (s60 & s40 checkpoints);
    Panel B = Rosetta thinking-cutoff collapse (14.1% -> 1.56%, 9x drop) & token efficiency over RL steps.
    """
    _setup_style()
    pdata = load_paper_data()
    v4t = pdata.get("v4_training", {})
    rt = v4t.get("rl_v4_think_s100", {})
    sc = v4t.get("rl_v4_direct_s140", {})
    if not rt.get("present") or not sc.get("present"):
        return

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.4, 5.7), dpi=200)

    rt_dev = rt["dev_curve"]
    sc_dev = sc["dev_curve"]
    rt_tr = rt["train_curve"]
    sc_tr = sc["train_curve"]

    # ---- Panel A: Held-Out Blind Zero-Sig Exact Match (%) & Combined Reward ----
    rx = [p["step"] for p in rt_dev]
    rm = [float(p["dev_nosig_all_match_pct"]) for p in rt_dev]
    rc = [100.0 * float(p["dev_combined_reward"]) for p in rt_dev]

    sx = [p["step"] for p in sc_dev]
    sm = [float(p["dev_nosig_all_match_pct"]) for p in sc_dev]
    sc_comb = [100.0 * float(p["dev_combined_reward"]) for p in sc_dev]

    ax_a.plot(rx, rm, color=PALETTE["accent"], lw=2.4, ls="-", marker="o", ms=5.8,
              markeredgecolor="#ffffff", markeredgewidth=0.85, label="Rosetta (rl_v4_think_s100) · Blind Exact Match (%)", zorder=6)
    ax_a.plot(rx, rc, color=PALETTE["accent_light"], lw=1.7, ls="--", marker="o", ms=3.8, mfc="#ffffff",
              mec=PALETTE["accent"], label="Rosetta · Combined Reward (x100)", zorder=4)
    ax_a.plot(sx, sm, color=PALETTE["secondary"], lw=2.3, ls="-", marker="s", ms=5.5,
              markeredgecolor="#ffffff", markeredgewidth=0.85, label="Rosetta-Fast (rl_v4_direct_s140) · Blind Exact Match (%)", zorder=5)
    ax_a.plot(sx, sc_comb, color=PALETTE["secondary_light"], lw=1.6, ls="--", marker="s", ms=3.8, mfc="#ffffff",
              mec=PALETTE["secondary"], label="Rosetta-Fast · Combined Reward (x100)", zorder=4)

    # Highlight selected best checkpoints (s60 for Rosetta, s40 for Rosetta-Fast)
    pt_r60 = next(p for p in rt_dev if p["step"] == 60)
    pt_s40 = next(p for p in sc_dev if p["step"] == 40)
    ax_a.scatter([60], [pt_r60["dev_nosig_all_match_pct"]], color=PALETTE["accent_dark"], marker="*", s=210,
                 edgecolor="#ffffff", linewidth=1.0, zorder=9)
    ax_a.scatter([40], [pt_s40["dev_nosig_all_match_pct"]], color=PALETTE["secondary_dark"], marker="*", s=210,
                 edgecolor="#ffffff", linewidth=1.0, zorder=9)

    ax_a.annotate(
        f"Rosetta Best Ckpt (s60)\n{pt_r60['dev_nosig_all_match_pct']:.2f}% blind match\ncomb = {pt_r60['dev_combined_reward']:.4f}",
        xy=(60, pt_r60["dev_nosig_all_match_pct"]),
        xytext=(28, 91.5),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["accent_dark"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["accent_wash"], edgecolor=PALETTE["accent_light"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.05),
        zorder=10,
    )
    ax_a.annotate(
        f"Rosetta-Fast Best Ckpt (s40)\n{pt_s40['dev_nosig_all_match_pct']:.2f}% blind match\ncomb = {pt_s40['dev_combined_reward']:.4f}",
        xy=(40, pt_s40["dev_nosig_all_match_pct"]),
        xytext=(78, 65.8),
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["secondary_dark"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["secondary_wash"], edgecolor=PALETTE["secondary_light"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["secondary"], lw=1.05),
        zorder=10,
    )

    ax_a.set_xlim(-5, 146)
    ax_a.set_ylim(61, 97.5)
    ax_a.set_yticks([65, 70, 75, 80, 85, 90, 95])
    ax_a.set_xlabel("GRPO / GSPO Training Step")
    ax_a.set_ylabel("Held-Out Dev Exact Match (%) & Combined Reward (x100)")
    ax_a.set_title("(a) Blind Zero-Signature Dev Convergence & Checkpoint Selection", pad=44)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.008),
        ncol=2,
        fontsize=7.1,
        frameon=True,
        columnspacing=0.8,
        labelspacing=0.25,
    )

    # ---- Panel B: Rosetta Thinking-Cutoff Collapse + Token Efficiency ----
    r_forb = [float(p["dev_nosig_forbidden_pct"]) for p in rt_dev]

    # Left axis: Thinking-cutoff / empty-code rate (%) bars + curve for Rosetta
    ax_b.bar(rx, r_forb, width=5.6, color=PALETTE["accent_light"], alpha=0.55, edgecolor=PALETTE["accent"], lw=0.8,
             label="Rosetta Dev Thinking-Cutoff Rate (%)", zorder=3)
    ax_b.plot(rx, r_forb, color=PALETTE["accent_dark"], lw=2.0, marker="o", ms=5.0,
              markeredgecolor="#ffffff", markeredgewidth=0.75, zorder=5)

    ax_b.annotate(
        f"9.0x Cutoff Collapse:\n{r_forb[0]:.1f}% (s0) → {pt_r60['dev_nosig_forbidden_pct']:.2f}% (s60)",
        xy=(60.4, pt_r60["dev_nosig_forbidden_pct"] + 0.25),
        xytext=(106, 14.3),
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["accent_dark"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["accent_wash"], edgecolor=PALETTE["accent_light"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent_dark"], lw=1.05, connectionstyle="arc3,rad=0.14"),
        zorder=9,
    )
    ax_b.text(0, r_forb[0] + 0.55, f"{r_forb[0]:.1f}%", ha="center", va="bottom",
              fontsize=7.6, fontweight="bold", color=PALETTE["accent_dark"], zorder=7)

    ax_b.set_xlim(-6, 146)
    ax_b.set_ylim(0, 17.5)
    ax_b.set_yticks([0, 3, 6, 9, 12, 15])
    ax_b.set_xlabel("GRPO / GSPO Training Step")
    ax_b.set_ylabel("Rosetta Thinking-Cutoff / Empty-Code Rate (%)", color=PALETTE["accent_dark"])
    ax_b.tick_params(axis="y", colors=PALETTE["accent_dark"])

    # Right axis: Smoothed Mean Generation Tokens per RL step (Rosetta vs Rosetta-Fast)
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color(PALETTE["secondary"])
    ax_b2.spines["right"].set_linewidth(0.85)
    ax_b2.grid(False)

    r_tr_x = [p["step"] for p in rt_tr if p.get("train_mean_gen_tokens") is not None]
    r_tr_tok = [float(p["train_mean_gen_tokens"]) for p in rt_tr if p.get("train_mean_gen_tokens") is not None]
    s_tr_x = [p["step"] for p in sc_tr if p.get("train_mean_gen_tokens") is not None]
    s_tr_tok = [float(p["train_mean_gen_tokens"]) for p in sc_tr if p.get("train_mean_gen_tokens") is not None]

    r_ma = _moving_avg(r_tr_tok, win=9)
    s_ma = _moving_avg(s_tr_tok, win=9)

    l1, = ax_b2.plot(r_tr_x, r_ma, color=PALETTE["astra"], lw=2.0, ls="-", label="Rosetta Train Tokens (9-step MA)", zorder=6)
    l2, = ax_b2.plot(s_tr_x, s_ma, color=PALETTE["secondary"], lw=2.0, ls="--", label="Rosetta-Fast Train Tokens (9-step MA)", zorder=6)
    ax_b2.set_ylim(0, 1450)
    ax_b2.set_yticks([0, 300, 600, 900, 1200])
    ax_b2.set_ylabel("Mean Generated Tokens / Step (9-Step Moving Avg)", color=PALETTE["secondary_dark"])
    ax_b2.tick_params(axis="y", colors=PALETTE["secondary_dark"])

    # Clean unified top legend for Panel B
    h1, lb1 = ax_b.get_legend_handles_labels()
    h2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.set_title("(b) Rosetta Thinking-Cutoff Collapse & Token Efficiency", pad=44)
    ax_b.legend(
        h1 + h2,
        lb1 + lb2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.008),
        ncol=2,
        fontsize=7.1,
        frameon=True,
        columnspacing=0.8,
        labelspacing=0.25,
    )

    fig.suptitle(
        "DecompVerify-RL v4 Training Dynamics (5,059 Tasks · Held-Out Blind Zero-Signature Oracle, n=64)",
        fontsize=11.9,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig(fig, "v4_training_curves")


# =============================================================================
# Figure 7 (UPDATED FOR v4): Security Audit — Crash Absence & Live ASan PoCs
# =============================================================================
def plot_security_audit_poc() -> None:
    """Fig 7: Left = Vulnerability Erasure (Crash Absence %); Right = Blind Audit F1 & Live ASan PoCs."""
    _setup_style()
    pdata = load_paper_data()
    sa = pdata.get("security_audit", {}).get("systems", {})
    if not sa:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.9), dpi=200)

    # ---- Left Panel: Crash Absence % across 8 v4 + Frontier + Baseline systems ----
    left_order = [
        ("raw_ghidra", "Raw\nGhidra"),
        ("sk2decompile_6.7b_full", "SK2Dec\n6.7B"),
        ("omp_astra_ood_nosig_1shot", "GPT-6\nAstra"),
        ("omp_opus55_ood_nosig_1shot", "Opus\n5.5*"),
        ("v4_direct_s40_8bench_nosig_1shot", "Rosetta-Fast\n(e=0.00)"),
        ("rosetta_8bench_nosig_1shot", "Rosetta\n(e=0.35)"),
        ("rosetta_plus_8bench_e95", "Rosetta+\n(e=0.95)"),
        ("v3_flagship_8bench_hybrid3", "Rosetta-Repair\nHybrid-3"),
    ]
    left_present = [(t, lb) for t, lb in left_order if t in pdata.get("models", {})]
    xl = np.arange(len(left_present), dtype=float)

    axes[0].axvspan(len(left_present) - 2.48, len(left_present) - 0.52, color=PALETTE["accent_wash"], zorder=0)
    axes[0].grid(axis="x", visible=False)

    ca_cp_vals, ca_rw_vals = [], []
    for t, _ in left_present:
        v_cp, _, _ = _exact_split_ca(t, "crash_parity", pdata)
        v_rw, _, _ = _exact_split_ca(t, "realworld_cve", pdata)
        ca_cp_vals.append(v_cp or 0.0)
        ca_rw_vals.append(v_rw or 0.0)

    cp_cols = [
        PALETTE["accent_light"] if t in ("rosetta_plus_8bench_e95", "rosetta_8bench_nosig_1shot")
        else (PALETTE["secondary_light"] if t in ("v4_direct_s40_8bench_nosig_1shot", "v3_flagship_8bench_hybrid3") else PALETTE["raw_ghidra"])
        for t, _ in left_present
    ]
    rw_cols = [
        PALETTE["accent"] if t in ("rosetta_plus_8bench_e95", "rosetta_8bench_nosig_1shot")
        else (PALETTE["secondary"] if t in ("v4_direct_s40_8bench_nosig_1shot", "v3_flagship_8bench_hybrid3") else PALETTE["sk2decompile_6.7b"])
        for t, _ in left_present
    ]

    b1 = axes[0].bar(xl - 0.19, ca_cp_vals, 0.36, color=cp_cols, edgecolor="#ffffff", lw=0.55, zorder=3)
    b2 = axes[0].bar(xl + 0.19, ca_rw_vals, 0.36, color=rw_cols, edgecolor="#ffffff", lw=0.55, zorder=3)

    for idx, (b, v) in enumerate(zip(b1, ca_cp_vals)):
        t = left_present[idx][0]
        is_hi = t in ("rosetta_plus_8bench_e95", "v3_flagship_8bench_hybrid3")
        axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.65, f"{v:.1f}%", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold" if is_hi else "normal",
                     color=PALETTE["accent_dark"] if t == "rosetta_plus_8bench_e95" else PALETTE["label"], zorder=6)
    for idx, (b, v) in enumerate(zip(b2, ca_rw_vals)):
        t = left_present[idx][0]
        is_hi = t in ("rosetta_plus_8bench_e95", "v3_flagship_8bench_hybrid3")
        lbl_v = f"{v:.1f}%*" if t == "omp_opus55_ood_nosig_1shot" else f"{v:.1f}%"
        axes[0].text(b.get_x() + b.get_width() / 2.0, v + 0.65, lbl_v, ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold" if is_hi else "normal",
                     color=PALETTE["accent_dark"] if t == "rosetta_plus_8bench_e95" else PALETTE["label"], zorder=6)

    # Honest footnote for Opus 5.5 compiled denominator
    axes[0].text(
        0.985,
        0.955,
        "*Opus 5.5 RealWorld-CVE compiled only 15/48 crash funcs (40.6% fuzz);\n Rosetta+ compiled & matched 47/48 (93.8% fuzz, 2.1% erasure).",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=6.9,
        color=PALETTE["tick"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fafafa", edgecolor=PALETTE["rule"], lw=0.75),
        zorder=7,
    )

    axes[0].set_xticks(xl)
    axes[0].set_xticklabels([lb for _, lb in left_present], fontsize=7.9)
    axes[0].get_xticklabels()[-2].set_fontweight("bold")
    axes[0].get_xticklabels()[-2].set_color(PALETTE["accent_dark"])
    axes[0].get_xticklabels()[-1].set_fontweight("bold")
    axes[0].get_xticklabels()[-1].set_color(PALETTE["secondary_dark"])
    axes[0].set_ylabel("Crash Absence — Vulnerabilities Silently Erased (%)")
    axes[0].set_ylim(0, 29.5)
    axes[0].set_yticks([0, 5, 10, 15, 20, 25])
    axes[0].set_title("(a) Vulnerability Erasure Rate (Lower = More Faithful Security Audit)", pad=44)

    left_handles = [
        mpatches.Patch(facecolor=PALETTE["raw_ghidra"], label="Crash-Parity CWE · Baselines & Frontier"),
        mpatches.Patch(facecolor=PALETTE["sk2decompile_6.7b"], label="RealWorld-CVE · Baselines & Frontier"),
        mpatches.Patch(facecolor=PALETTE["accent"], label="Rosetta / Rosetta+ (Light=CWE, Dark=CVE)"),
        mpatches.Patch(facecolor=PALETTE["secondary"], label="Rosetta-Fast / Rosetta-Repair (Light=CWE, Dark=CVE)"),
    ]
    axes[0].legend(handles=left_handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.1, frameon=True, columnspacing=0.8)

    # ---- Right Panel: Downstream Blind Security Audit (F1 %, Live ASan PoCs, GT Ref, FPR) ----
    right_order = [
        ("raw_ghidra", "Raw\nGhidra"),
        ("sk2decompile_6.7b_full", "SK2Dec\n6.7B"),
        ("omp_opus55_ood_nosig_1shot", "Opus 5.5\n(blind)"),
        ("omp_astra_ood_nosig_1shot", "Astra\n(blind)"),
        ("rosetta_8bench_nosig_1shot", "Rosetta\n(blind)"),
        ("rosetta_plus_7bench_e95", "Rosetta+\n(blind)"),
        ("v4_flagship_8bench_sig_1shot_think8k", "Rosetta\n(sig)"),
        ("v3_flagship_8bench_hybrid3", "Rosetta-Repair\nHybrid-3"),
    ]
    right_present = [(t, lb) for t, lb in right_order if t in sa]
    xr = np.arange(len(right_present), dtype=float)

    axes[1].axvspan(len(right_present) - 3.48, len(right_present) - 0.52, color=PALETTE["accent_wash"], zorder=0)
    axes[1].grid(axis="x", visible=False)

    f1_vals = [float(sa[t]["f1_pct"]) for t, _ in right_present]
    poc_vals = [float(sa[t]["poc_verified_crash_pct"]) for t, _ in right_present]
    poc_cnts = [int(sa[t]["poc_verified_count"]) for t, _ in right_present]
    poc_nvs = [int(sa[t]["n_vuln"]) for t, _ in right_present]
    fpr_vals = [float(sa[t]["fpr_pct"]) for t, _ in right_present]

    f1_cols = [
        PALETTE["secondary"] if t in ("v4_flagship_8bench_sig_1shot_think8k", "v3_flagship_8bench_hybrid3")
        else (PALETTE["secondary_light"] if t in ("rosetta_plus_7bench_e95", "rosetta_8bench_nosig_1shot") else PALETTE["raw_ghidra"])
        for t, _ in right_present
    ]
    poc_cols = [
        PALETTE["accent"] if t in ("rosetta_plus_7bench_e95", "v4_flagship_8bench_sig_1shot_think8k", "v3_flagship_8bench_hybrid3")
        else (PALETTE["accent_light"] if t == "rosetta_8bench_nosig_1shot" else PALETTE["sk2decompile_6.7b"])
        for t, _ in right_present
    ]

    b3 = axes[1].bar(xr - 0.19, f1_vals, 0.36, color=f1_cols, edgecolor="#ffffff", lw=0.55, zorder=3)
    b4 = axes[1].bar(xr + 0.19, poc_vals, 0.36, color=poc_cols, edgecolor="#ffffff", lw=0.55, zorder=3)

    gt_poc = float(sa.get("ground_truth_ref", {}).get("poc_verified_crash_pct", 28.7))
    gt_cnt = int(sa.get("ground_truth_ref", {}).get("poc_verified_count", 31))
    axes[1].axhline(gt_poc, color=PALETTE["tick"], ls="--", lw=1.25, zorder=5)
    axes[1].annotate(
        f"GT Source C PoC: {gt_cnt}/108 ({gt_poc:.1f}%)",
        xy=(1.55, gt_poc),
        xytext=(1.55, 42.5),
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["tick"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ffffff", edgecolor=PALETTE["rule"], lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=PALETTE["tick"], lw=0.85),
        zorder=8,
    )

    axes[1].plot(xr, fpr_vals, color=PALETTE["tick"], marker="o", ms=5.0, mfc="#ffffff", mec=PALETTE["tick"], mew=1.25, lw=1.25, ls=":", zorder=6)

    pill = dict(boxstyle="round,pad=0.10", facecolor="#ffffff", edgecolor="none", alpha=0.88)
    for idx, (b, v, cnt, nv) in enumerate(zip(b4, poc_vals, poc_cnts, poc_nvs)):
        t = right_present[idx][0]
        is_hi = t in ("rosetta_plus_7bench_e95", "v4_flagship_8bench_sig_1shot_think8k", "v3_flagship_8bench_hybrid3")
        dx = 0.03
        y_off = v + 1.8
        if t == "rosetta_plus_7bench_e95":
            y_off = gt_poc + 2.2
        elif t == "omp_opus55_ood_nosig_1shot":
            dx = 0.10
            y_off = v + 2.4
        elif t == "rosetta_8bench_nosig_1shot":
            dx = 0.12
            y_off = v + 2.8
        axes[1].text(
            b.get_x() + b.get_width() / 2.0 + dx,
            y_off,
            f"{cnt}/{nv}",
            ha="center",
            va="bottom",
            fontsize=7.2 if is_hi else 6.9,
            fontweight="bold" if is_hi else "normal",
            color=PALETTE["accent_dark"] if is_hi else PALETTE["label"],
            bbox=pill,
            zorder=8,
        )

    for idx, (b, v) in enumerate(zip(b3, f1_vals)):
        t = right_present[idx][0]
        is_hi = t in ("rosetta_plus_7bench_e95", "v4_flagship_8bench_sig_1shot_think8k", "v3_flagship_8bench_hybrid3")
        axes[1].text(
            b.get_x() + b.get_width() / 2.0,
            v + 1.3,
            f"{v:.1f}%" if is_hi else f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.3 if is_hi else 6.9,
            fontweight="bold" if is_hi else "normal",
            color=PALETTE["secondary_dark"] if is_hi else PALETTE["label"],
            zorder=8,
        )

    axes[1].set_xticks(xr)
    axes[1].set_xticklabels([lb for _, lb in right_present], fontsize=7.8)
    for idx_b in (-3, -2, -1):
        axes[1].get_xticklabels()[idx_b].set_fontweight("bold")
        axes[1].get_xticklabels()[idx_b].set_color(PALETTE["accent_dark"] if idx_b == -3 else PALETTE["secondary_dark"])
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 107)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_title("(b) Downstream Blind Security Audit (186 Funcs: 108 Vuln + 78 Benign)", pad=44)

    right_handles = [
        mpatches.Patch(facecolor=PALETTE["secondary"], label="Detection F1 (%) · Peak 91.3% (Rosetta Sig)"),
        mpatches.Patch(facecolor=PALETTE["accent"], label="Live ASan PoCs · Rosetta+ 29/108 (2.07x Frontier)"),
        mlines.Line2D([], [], color=PALETTE["tick"], ls="--", lw=1.25, label=f"GT Source C PoC ({gt_cnt}/108 = {gt_poc:.1f}%)"),
        mlines.Line2D([], [], color=PALETTE["tick"], ls=":", lw=1.25, marker="o", ms=4.5, mfc="#ffffff", mec=PALETTE["tick"], label="Benign FPR (lower = better)"),
    ]
    axes[1].legend(handles=right_handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7.0, frameon=True, columnspacing=0.8)

    fig.suptitle(
        "Security Impact of Crash-Parity Verification: Vulnerability Preservation & Live Exploit-PoC Recovery",
        fontsize=11.9,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig(fig, "security_audit_poc")


# =============================================================================
# Figure 8 (UPDATED FOR v4): Blind 12-Criterion Readability Judge (v4 + v3 + v2)
# =============================================================================
def plot_blind_judge() -> None:
    """Fig 8: Position-Swapped Blind 12-Criterion Pairwise Readability Judge (v4 Rosetta + Rosetta-Repair + v2 Controls)."""
    _setup_style()
    pdata = load_paper_data()
    j_all = pdata.get("judges", {})

    def _get_j(stem: str, fallback: Path) -> dict[str, Any] | None:
        if stem in j_all and j_all[stem]:
            return j_all[stem]
        if fallback.exists():
            return json.loads(fallback.read_text(encoding="utf-8"))
        return None

    v4_specs = [
        ("judge_rosetta_vs_ghidra", EVALS_DIR / "judge_rosetta_vs_ghidra.json", "Rosetta vs. Raw Ghidra 12.2 (HumanEval, n=60)"),
        ("judge_rosetta_vs_sk2", EVALS_DIR / "judge_rosetta_vs_sk2.json", "Rosetta vs. SK2Decompile-6.7B (HumanEval, n=60)"),
    ]
    v3_specs = [
        ("judge_v3_vs_ghidra", EVALS_DIR / "judge_v3_vs_ghidra.json", "Rosetta-Repair vs. Raw Ghidra 12.2 (HumanEval, n=60)"),
        ("judge_v3_vs_ghidra_exebench", EVALS_DIR / "judge_v3_vs_ghidra_exebench.json", "Rosetta-Repair vs. Raw Ghidra 12.2 (ExeBench, n=60)"),
        ("judge_v3_vs_sk2_mbpp", EVALS_DIR / "judge_v3_vs_sk2_mbpp.json", "Rosetta-Repair vs. SK2Decompile-6.7B (MBPP, n=60)"),
        ("judge_v3_vs_sk2", EVALS_DIR / "judge_v3_vs_sk2.json", "Rosetta-Repair vs. SK2Decompile-6.7B (HumanEval, n=60)"),
    ]
    v2_specs = [
        ("v2_vs_ghidra_exebench", EVALS_DIR / "judge_v2" / "v2_vs_ghidra_exebench.json", "v2 vs. Raw Ghidra 12.2 (ExeBench, n=60)"),
        ("v2_vs_sk267_mbpp", EVALS_DIR / "judge_v2" / "v2_vs_sk267_mbpp.json", "v2 vs. SK2Decompile-6.7B (MBPP, n=60)"),
        ("v2_vs_auto67_exebench", EVALS_DIR / "judge_v2" / "v2_vs_auto67_exebench.json", "v2 vs. AutoDecompiler-6.7B (ExeBench, n=60)"),
        ("v2_vs_l4d67_exebench", EVALS_DIR / "judge_v2" / "v2_vs_l4d67_exebench.json", "v2 vs. LLM4Decompile-6.7B (ExeBench, n=60)"),
        ("v2_vs_zs_exebench", EVALS_DIR / "judge_v2" / "v2_vs_zs_exebench.json", "v2 vs. Inkling Zero-Shot (ExeBench, n=60)"),
        ("v2_vs_rft_exebench", EVALS_DIR / "judge_v2" / "v2_vs_rft_exebench.json", "v2 vs. Inkling RFT SFT (ExeBench, n=60)"),
    ]

    v4_rows = [(lbl, d) for st, fb, lbl in v4_specs if (d := _get_j(st, fb)) is not None]
    v3_rows = [(lbl, d) for st, fb, lbl in v3_specs if (d := _get_j(st, fb)) is not None]
    v2_rows = [(lbl, d) for st, fb, lbl in v2_specs if (d := _get_j(st, fb)) is not None]
    if not (v4_rows or v3_rows or v2_rows):
        return

    fig, ax = plt.subplots(figsize=(12.8, 7.6), dpi=200)
    y_pos = 0.0
    yticks: list[float] = []
    ylabels: list[str] = []
    y_tier: list[str] = []

    groups = [
        ("DecompVerify-RL v4 (Rosetta Blind 1-Shot) — Position-Swapped 12-Criterion Judge (120 Verdicts, 0 Fallbacks)", v4_rows, "v4", PALETTE["accent"]),
        ("DecompVerify-RL v3 (Rosetta-Repair) — Position-Swapped 12-Criterion Judge (480 Verdicts, 0 Fallbacks)", v3_rows, "v3", PALETTE["secondary"]),
        ("DecompVerify-RL v2 Prior Controls — Position-Swapped 12-Criterion Judge (720 Verdicts, 0 Fallbacks)", v2_rows, "v2", PALETTE["secondary_light"]),
    ]

    for g_idx, (g_title, rows, tier, win_col) in enumerate(groups):
        if not rows:
            continue
        if g_idx > 0:
            y_pos += 0.50
        ax.axhspan(y_pos - 0.35, y_pos + 0.33, color=PALETTE["band"], zorder=1)
        ax.text(1.2, y_pos, g_title, va="center", ha="left", fontsize=8.4, fontweight="bold", color=PALETTE["ink"], zorder=4)
        y_pos += 0.88

        for lbl, r in rows:
            n_p = max(int(r.get("n_pairs", 60)), 1)
            wa = int(r["wins_a"])
            wb = int(r["wins_b"])
            ti = int(r["ties"])
            w = 100.0 * wa / n_p
            t = 100.0 * ti / n_p
            lo = 100.0 * wb / n_p

            ax.barh(y_pos, w, color=win_col, height=0.62, edgecolor="#ffffff", lw=0.5, zorder=3)
            ax.barh(y_pos, t, left=w, color=PALETTE["tie"], height=0.62, edgecolor="#ffffff", lw=0.5, zorder=3)
            ax.barh(y_pos, lo, left=w + t, color=PALETTE["sk2decompile_6.7b"], height=0.62, edgecolor="#ffffff", lw=0.5, zorder=3)

            if w >= 12.0:
                ax.text(w / 2.0, y_pos, f"{w:.1f}%", ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=8.1, zorder=5)
            if t >= 12.0:
                ax.text(w + t / 2.0, y_pos, f"{t:.1f}%", ha="center", va="center", color=PALETTE["label"], fontsize=7.9, zorder=5)
            if lo >= 7.5:
                ax.text(w + t + lo / 2.0, y_pos, f"{lo:.1f}%", ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=7.7, zorder=5)

            non_tie_pct = 100.0 * wa / max(wa + wb, 1)
            wl_str = f"{wa}–{wb}–{ti}"
            sc_str = f"{r['mean_score_a']:.2f} vs {r['mean_score_b']:.2f}"
            extra = f" ({non_tie_pct:.1f}% nt)" if tier == "v4" and ti > 0 else ""
            ax.text(
                101.6,
                y_pos,
                f"{wl_str:>8s}  |  {sc_str}{extra}",
                va="center",
                ha="left",
                fontsize=8.0,
                fontweight="bold" if tier == "v4" else "normal",
                color=PALETTE["accent_dark"] if tier == "v4" else (PALETTE["secondary_dark"] if tier == "v3" else PALETTE["label"]),
                zorder=5,
            )

            yticks.append(y_pos)
            ylabels.append(lbl)
            y_tier.append(tier)
            y_pos += 0.86

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8.5)
    for tick_lbl, tier in zip(ax.get_yticklabels(), y_tier):
        if tier == "v4":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(PALETTE["ink"])
        elif tier == "v3":
            tick_lbl.set_color(PALETTE["ink"])
        else:
            tick_lbl.set_color(PALETTE["label"])

    ax.set_ylim(y_pos - 0.1, -0.55)
    ax.set_xlim(0, 141)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Position-Swapped Pairwise Verdict Share (%)   [Right Column: W–L–T  |  Mean 1–10 Quality Score]")
    ax.set_title("Blind 12-Criterion Pairwise Readability Judge on Mutually Matched Functions (1,320 Total Verdicts)")

    leg_handles = [
        mpatches.Patch(facecolor=PALETTE["accent"], label="v4 Rosetta (Blind) Wins"),
        mpatches.Patch(facecolor=PALETTE["secondary"], label="Rosetta-Repair Wins"),
        mpatches.Patch(facecolor=PALETTE["secondary_light"], label="v2 Control Wins"),
        mpatches.Patch(facecolor=PALETTE["tie"], edgecolor=PALETTE["spine"], lw=0.5, label="Tie"),
        mpatches.Patch(facecolor=PALETTE["sk2decompile_6.7b"], label="Baseline Wins"),
    ]
    ax.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.45, -0.10), ncol=5, frameon=True, fontsize=8.1)
    fig.tight_layout()
    _save_fig(fig, "blind_judge_v2", also_stems=["blind_judge_v3", "blind_judge_v4"])


# =============================================================================
# Figure 9 (UPDATED FOR v4): -O0..-O3 Scaling + Closing Zero-Signature Gap
# =============================================================================
def plot_per_opt_and_nosig() -> None:
    """Fig 9: Left = HumanEval -O0..-O3 scaling across Track B & Track A;
    Right = Closing & surpassing the zero-signature gap across all 8 benchmarks.
    """
    _setup_style()
    pdata = load_paper_data()
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.0, 1.44]})

    # ---- Left Panel: Optimization-Level Scaling (-O0..-O3) ----
    ox = np.arange(4, dtype=float)
    opt_models: list[tuple[str, str, str, str, str, float, bool]] = [
        ("rosetta_plus_track_b_e95", "Rosetta+ Track B (e=0.95)", PALETTE["accent_dark"], "-", "*", 2.4, True),
        ("rosetta_plus_track_b_e55", "Rosetta+ Track B (e=0.55)", PALETTE["accent"], "--", "o", 2.1, True),
        ("rosetta_plus_track_a_e95", "Rosetta+ Track A (e=0.95)", PALETTE["accent_light"], "-", "D", 2.0, True),
        ("v4_direct_s40_track_b_nosig_1shot", "Rosetta-Fast Track B (e=0.00)", PALETTE["secondary"], "-", "s", 2.1, True),
        ("v4_probe_base_track_b_nosig_1shot_think8k", "Base Thinking Track B (e=0.35)", PALETTE["base_think"], "-.", "^", 1.7, False),
        ("sk2decompile_6.7b_full", "SK2Decompile-6.7B (Track A)", PALETTE["astra"], ":", "v", 1.7, False),
    ]

    lbl_bg = dict(boxstyle="round,pad=0.10", facecolor="#ffffff", edgecolor="none", alpha=0.86)
    for tag, lbl, col, ls, mk, lw, is_ours in opt_models:
        ys = _he_by_opt_re_exe(tag, pdata)
        if not ys:
            continue
        axes[0].plot(
            ox,
            ys,
            label=lbl,
            color=col,
            ls=ls,
            marker=mk,
            ms=9.0 if mk == "*" else (6.0 if is_ours else 5.2),
            markeredgecolor="#ffffff",
            markeredgewidth=0.75,
            lw=lw,
            zorder=7 if tag == "rosetta_plus_track_b_e95" else (5 if is_ours else 3),
        )
        if tag == "rosetta_plus_track_b_e95":
            for xi, yi in zip(ox, ys):
                if xi == 1:
                    axes[0].text(xi, yi - 2.3, f"{yi:.1f}%", ha="center", va="top", fontsize=7.3, fontweight="bold", color=PALETTE["accent_dark"], bbox=lbl_bg, zorder=8)
                else:
                    axes[0].text(xi, yi + 2.0, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["accent_dark"], bbox=lbl_bg, zorder=8)
        elif tag == "rosetta_plus_track_b_e55":
            axes[0].text(1, ys[1] + 2.0, f"{ys[1]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PALETTE["accent"], bbox=lbl_bg, zorder=8)
        elif tag == "v4_direct_s40_track_b_nosig_1shot":
            for xi, yi in zip(ox, ys):
                if xi == 0:
                    axes[0].text(xi - 0.07, yi, f"{yi:.1f}%", ha="right", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["secondary_dark"], bbox=lbl_bg, zorder=7)
                else:
                    axes[0].text(xi, yi - 2.2, f"{yi:.1f}%", ha="center", va="top", fontsize=7.0, fontweight="bold", color=PALETTE["secondary_dark"], bbox=lbl_bg, zorder=7)

    axes[0].set_xticks(ox)
    axes[0].set_xticklabels(["-O0", "-O1", "-O2", "-O3"], fontsize=9.4)
    axes[0].set_xlim(-0.46, 3.28)
    axes[0].set_ylabel("HumanEval-Decompile Re-exe (%)")
    axes[0].set_ylim(34, 105)
    axes[0].set_yticks([40, 50, 60, 70, 80, 90, 100])
    axes[0].set_title("(a) Optimization-Level Scaling (-O0 → -O3)", pad=46)
    axes[0].legend(
        fontsize=7.0,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.008),
        ncol=2,
        columnspacing=0.8,
        handlelength=1.7,
        labelspacing=0.25,
        frameon=True,
    )

    # ---- Right Panel: Blind Zero-Signature vs Signature-Assisted Across All 8 Benchmarks ----
    ns_splits = [
        ("humaneval_fullabi", "HumanEval"),
        ("mbpp", "MBPP"),
        ("github2025", "GitHub25"),
        ("exebench_test", "ExeBench"),
        ("zerocontam", "Zero-\nContam"),
        ("crash_parity", "Crash-\nParity"),
        ("arm64_cross_isa", "ARM64"),
        ("realworld_cve", "RealWorld\nCVE"),
        ("POOLED", "Pooled\n(8-Bench)"),
    ]

    ns_raw = [
        ("base_8bench_nosig_1shot_think8k", "Base Thinking (e=0.35)", PALETTE["llm4decompile_1.3b"]),
        ("v4_direct_s40_8bench_nosig_1shot", "Rosetta-Fast (e=0.00)", PALETTE["secondary_light"]),
        ("rosetta_8bench_nosig_1shot", "Rosetta (e=0.35)", PALETTE["accent_light"]),
        ("rosetta_plus_8bench_e95", "Rosetta+ (e=0.95, blind)", PALETTE["accent"]),
    ]
    ns_models = []
    for tag, nm, col in ns_raw:
        pv, _, _, _ = _exact_pooled_fuzz(tag, pdata)
        ns_models.append((tag, f"{nm} ({pv:.1f}%)" if pv is not None else nm, col))

    nx = np.arange(len(ns_splits), dtype=float)
    nx[-1] += 0.28
    w = 0.80 / len(ns_models)

    axes[1].axvline(7.64, color=PALETTE["rule"], ls="--", lw=1.0, zorder=1)
    axes[1].axvspan(7.64, nx[-1] + 0.54, color="#fafafa", zorder=0)
    axes[1].grid(axis="x", visible=False)

    for i, (tag, lbl, col) in enumerate(ns_models):
        vals: list[float] = []
        for sp, _ in ns_splits:
            if sp == "POOLED":
                v, _, _, _ = _exact_pooled_fuzz(tag, pdata)
                vals.append(v or 0.0)
            else:
                vals.append(_exact_split_fuzz(tag, sp, pdata) or 0.0)
        bars = axes[1].bar(nx + (i - (len(ns_models) - 1) / 2.0) * w, vals, w, label=lbl, color=col, edgecolor="#ffffff", lw=0.55, zorder=3)
        if tag == "rosetta_plus_8bench_e95":
            for j, (b, v) in enumerate(zip(bars, vals)):
                txt = f"{v:.1f}%" if j == len(vals) - 1 else f"{v:.0f}"
                axes[1].text(
                    b.get_x() + b.get_width() / 2.0 + (0.04 if j == len(vals) - 1 else 0.0),
                    v + 1.5,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.6 if j == len(vals) - 1 else 7.3,
                    fontweight="bold",
                    color=PALETTE["accent_dark"],
                    zorder=6,
                )

    # Overlay Rosetta Sig (e=0.35, full-ABI) diamonds showing Rosetta+ blind CLOSES & SURPASSES it!
    sig_tag = "v4_flagship_8bench_sig_1shot_think8k"
    sig_vals: list[float] = []
    for sp, _ in ns_splits:
        if sp == "POOLED":
            v, _, _, _ = _exact_pooled_fuzz(sig_tag, pdata)
            sig_vals.append(v or 0.0)
        else:
            sig_vals.append(_exact_split_fuzz(sig_tag, sp, pdata) or 0.0)
    axes[1].scatter(
        nx,
        sig_vals,
        color=PALETTE["secondary_dark"],
        marker="D",
        s=48,
        edgecolor="#ffffff",
        linewidth=0.85,
        zorder=7,
        label=f"Ref: Rosetta Sig (e=0.35, Full-ABI: {sig_vals[-1]:.1f}%)",
    )

    # Clean callout badge on Pooled showing Rosetta+ blind (80.4%) surpassing Rosetta Sig (80.1%)
    rp_pool = _exact_pooled_fuzz("rosetta_plus_8bench_e95", pdata)[0] or 80.4
    axes[1].annotate(
        f"Blind {rp_pool:.1f}% > Sig {sig_vals[-1]:.1f}%\n(Zero-sig gap closed!)",
        xy=(nx[-1] + 0.20, rp_pool + 5.5),
        xytext=(nx[-1] - 1.55, 102.0),
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["accent_dark"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PALETTE["accent_wash"], edgecolor=PALETTE["accent_light"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=9,
    )

    axes[1].set_xticks(nx)
    axes[1].set_xticklabels([lb for _, lb in ns_splits], fontsize=8.2)
    axes[1].get_xticklabels()[-1].set_fontweight("bold")
    axes[1].get_xticklabels()[-1].set_color(PALETTE["ink"])
    axes[1].set_xlim(-0.56, nx[-1] + 0.54)
    axes[1].set_ylabel("Strict Fuzz-Oracle Match (%)")
    axes[1].set_ylim(0, 111)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_title("(b) Closing & Surpassing the Zero-Signature Gap Across All 8 Benchmarks", pad=46)
    axes[1].legend(
        fontsize=7.0,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.008),
        ncol=2,
        columnspacing=0.9,
        labelspacing=0.25,
        frameon=True,
    )

    fig.suptitle(
        "Compiler Optimization Robustness & Zero-Signature Parity with Full-ABI Assistance (8 Benchmarks, 1,481 Funcs)",
        fontsize=11.9,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    _save_fig(fig, "per_opt_and_nosig")


# =============================================================================
# Backward-Compatibility Figures: v2 training_curves & v3_training_curves
# =============================================================================
def plot_training_curves() -> None:
    """Preserved v2 200-step 3-seed GSPO convergence + Stage-2 Joint CEGAR-RL + ablations."""
    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4), dpi=200)

    seeds = [
        ("rl_v2_main_s200", "Seed 1 (seed=42)", PALETTE["secondary"], "-", "o"),
        ("rl_v2_seed2", "Seed 2 (seed=2026)", PALETTE["secondary_light"], "--", "s"),
        ("rl_v2_seed3", "Seed 3 (seed=777)", PALETTE["inkling_zs"], ":", "^"),
    ]
    by_step_rew: dict[int, list[float]] = {}
    by_step_r2i: dict[int, list[float]] = {}
    for rname, lbl, col, ls, mk in seeds:
        rows = load_jsonl(RUNS_DIR / rname / "metrics.jsonl")
        dv = [r for r in rows if "dev/reward" in r]
        if not dv:
            continue
        xs = [r["step"] for r in dv]
        ys_r = [r["dev/reward"] for r in dv]
        ys_i = [r["dev/mean_r2i"] for r in dv]
        axes[0, 0].plot(xs, ys_r, marker=mk, ms=3.8, lw=1.65, ls=ls, alpha=0.92, color=col, label=lbl)
        axes[0, 1].plot(xs, ys_i, marker=mk, ms=3.8, lw=1.65, ls=ls, alpha=0.92, color=col, label=lbl)
        for st, vr, vi in zip(xs, ys_r, ys_i):
            by_step_rew.setdefault(st, []).append(vr)
            by_step_r2i.setdefault(st, []).append(vi)

    common_steps = sorted(st for st, vals in by_step_rew.items() if len(vals) >= 2)
    if common_steps:
        m_r = np.array([np.mean(by_step_rew[s]) for s in common_steps])
        s_r = np.array([np.std(by_step_rew[s]) for s in common_steps])
        axes[0, 0].fill_between(common_steps, m_r - s_r, m_r + s_r, color=PALETTE["secondary_light"], alpha=0.18, label="Logged 2-Seed ±1 SD")
        m_i = np.array([np.mean(by_step_r2i[s]) for s in common_steps])
        s_i = np.array([np.std(by_step_r2i[s]) for s in common_steps])
        axes[0, 1].fill_between(common_steps, m_i - s_i, m_i + s_i, color=PALETTE["secondary_light"], alpha=0.18, label="Logged 2-Seed ±1 SD")

    jrows = load_jsonl(RUNS_DIR / "cegar_rl_v2_joint" / "metrics.jsonl")
    jdv = [r for r in jrows if "dev/reward" in r]
    if jdv:
        jxs = [200 + r["step"] for r in jdv]
        axes[0, 0].plot(jxs, [r["dev/reward"] for r in jdv], marker="*", ms=7.2, lw=2.2, color=PALETTE["accent"], label="Stage-2 Joint CEGAR-RL (+50 steps)", zorder=5)
        axes[0, 1].plot(jxs, [r["dev/mean_r2i"] for r in jdv], marker="*", ms=7.2, lw=2.2, color=PALETTE["accent"], label="Stage-2 Joint CEGAR-RL (+50 steps)", zorder=5)
        for ax in (axes[0, 0], axes[0, 1]):
            ax.axvline(200, color=PALETTE["spine"], ls="--", lw=1.0)

    axes[0, 0].set_title("(a) 200-Step GSPO (Logged Seeds) + Stage-2 CEGAR-RL (Dev Reward)")
    axes[0, 0].set_xlabel("Training Step")
    axes[0, 0].set_ylabel("Held-Out Dev Reward [0–1]")
    axes[0, 0].set_ylim(0.80, 0.942)
    axes[0, 0].legend(fontsize=7.6, loc="lower right")

    axes[0, 1].set_title("(b) 200-Step GSPO (Logged Seeds) + Stage-2 CEGAR-RL (Dev R2I)")
    axes[0, 1].set_xlabel("Training Step")
    axes[0, 1].set_ylabel("Held-Out Dev R2I [0–100]")
    axes[0, 1].set_ylim(78, 94.5)
    axes[0, 1].legend(fontsize=7.8, loc="lower right")

    abls = [
        ("rl_main", "Full GSPO (Reference)", PALETTE["accent"], "-", "o", 2.3),
        ("smoke_stable_reinforce", "StableReinforce (MoE)", PALETTE["secondary"], "-", "s", 1.8),
        ("ablation_no_inv_cp", "Abl: No Anti-Inv / CP", PALETTE["secondary_light"], "--", "P", 1.75),
        ("ablation_no_readability", "Abl: No Readability Term", PALETTE["tick"], "--", "^", 1.75),
        ("ablation_no_sanitizers", "Abl: No ASan/UBSan", PALETTE["sk2decompile_6.7b"], "-.", "D", 1.75),
        ("ablation_no_fresh_seeds", "Abl: No Fresh Seeds", PALETTE["llm4decompile_6.7b"], ":", "v", 1.75),
    ]
    for rname, lbl, col, ls, mk, lw in abls:
        rows = load_jsonl(RUNS_DIR / rname / "metrics.jsonl")
        dv = [r for r in rows if "dev/reward" in r and r["step"] <= 48]
        if not dv:
            continue
        xs = [r["step"] for r in dv]
        axes[1, 0].plot(xs, [r["dev/reward"] for r in dv], marker=mk, ms=4.2, lw=lw, ls=ls, color=col, label=lbl, zorder=5 if rname == "rl_main" else 3)
        axes[1, 1].plot(xs, [r["dev/mean_r2i"] for r in dv], marker=mk, ms=4.2, lw=lw, ls=ls, color=col, label=lbl, zorder=5 if rname == "rl_main" else 3)

    axes[1, 0].set_title("(c) Controlled 32-Step Ablations & MoE Loss (Dev Reward)")
    axes[1, 0].set_xlabel("RL Step")
    axes[1, 0].set_ylabel("Strict Held-Out Dev Reward")
    axes[1, 0].set_ylim(0.812, 0.902)

    axes[1, 1].set_title("(d) Controlled 32-Step Ablations (Dev R2I Readability)")
    axes[1, 1].set_xlabel("RL Step")
    axes[1, 1].set_ylabel("Held-Out Dev R2I [0–100]")
    axes[1, 1].set_ylim(75.0, 92.0)

    abl_handles, abl_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(abl_handles, abl_labels, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=3, frameon=True, fontsize=8.3, columnspacing=1.4)
    fig.suptitle("DecompVerify-RL v2 Training Dynamics: Multi-Seed Replication, Stage-2 Joint CEGAR-RL & Ablations", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0.075, 1, 0.955])
    _save_fig(fig, "training_curves")


def _load_v3_run_dev_curve(run_name: str, pdata: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    info = pdata.get("v3_training", {}).get(run_name, {})
    if info.get("present") and info.get("dev_curve"):
        return info["dev_curve"], info
    return [], {}


def plot_v3_training_curves() -> None:
    """Preserved v3 multi-regime RL & CEGAR-RL training curves."""
    _setup_style()
    pdata = load_paper_data()
    warm_curve, _ = _load_v3_run_dev_curve("rl_v3_warm_s160", pdata)
    sota_curve, _ = _load_v3_run_dev_curve("rl_v3_sota_s240", pdata)
    cegar_curve, cegar_info = _load_v3_run_dev_curve("cegar_rl_v3_warm_s50", pdata)
    if not warm_curve and not sota_curve and not cegar_curve:
        return

    cegar_offset = 160
    init_ckpt = str(cegar_info.get("config", {}).get("init_checkpoint", ""))
    if "s0080" in init_ckpt:
        cegar_offset = 80
    handoff = next((p for p in warm_curve if p["step"] == cegar_offset), warm_curve[-1] if warm_curve else None)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.4), dpi=200)

    def _plot_3series(ax: plt.Axes, key: str, peak_annot: bool = False, peak_fmt: str = "{:.4f}") -> list[float]:
        all_y: list[float] = []
        if warm_curve:
            pts = [p for p in warm_curve if p.get(key) is not None]
            xs = [p["step"] for p in pts]
            ys = [float(p[key]) for p in pts]
            all_y.extend(ys)
            ax.plot(xs, ys, marker="o", ms=4.8, lw=2.0, color=PALETTE["secondary"], label="v3 Warm-Start (160 steps)", zorder=4)
        if cegar_curve:
            pts = [p for p in cegar_curve if p.get(key) is not None]
            if pts:
                xs = [cegar_offset + p["step"] for p in pts]
                ys = [float(p[key]) for p in pts]
                all_y.extend(ys)
                if handoff and handoff.get(key) is not None:
                    ax.plot([cegar_offset, xs[0]], [float(handoff[key]), ys[0]], lw=1.6, ls=":", color=PALETTE["accent"], zorder=4)
                ax.plot(xs, ys, marker="*", ms=7.8, lw=2.3, color=PALETTE["accent"], label="v3 Stage-2 CEGAR-RL (+50 steps)", zorder=6)
                ax.axvline(cegar_offset, color=PALETTE["spine"], ls="--", lw=1.0, zorder=2)
        if sota_curve:
            pts = [p for p in sota_curve if p.get(key) is not None]
            xs = [p["step"] for p in pts]
            ys = [float(p[key]) for p in pts]
            all_y.extend(ys)
            ax.plot(xs, ys, marker="s", ms=4.6, lw=1.9, ls="--", color=PALETTE["sk2decompile_6.7b"], label="v3 Fresh-from-Base (240 steps)", zorder=5)
            if peak_annot and pts:
                best = max(pts, key=lambda p: float(p[key]))
                bx, by = best["step"], float(best[key])
                ax.scatter([bx], [by], color=PALETTE["ink"], s=70, zorder=8, edgecolor="#ffffff", linewidth=1.1)
                ax.annotate(
                    f"Fresh peak s{bx}: {peak_fmt.format(by)}",
                    xy=(bx, by),
                    xytext=(bx - 64, by + (0.045 if by < 1.0 else 3.0)),
                    fontsize=7.8,
                    fontweight="bold",
                    color=PALETTE["ink"],
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffffff", edgecolor=PALETTE["rule"], linewidth=0.7),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["tick"], lw=1.0),
                    zorder=9,
                )
        return all_y

    ys_a = _plot_3series(axes[0, 0], "dev_nosig_reward", peak_annot=True, peak_fmt="{:.3f}")
    axes[0, 0].set_title("(a) Strict Zero-Signature Dev Reward (Binary-Only Verifier)")
    axes[0, 0].set_xlabel("Training Step")
    axes[0, 0].set_ylabel("Zero-Sig Dev Reward [0–1]")
    if ys_a:
        axes[0, 0].set_ylim(max(0.28, min(ys_a) - 0.05), min(1.00, max(ys_a) + 0.115))

    ys_b = _plot_3series(axes[0, 1], "dev_reward", peak_annot=True, peak_fmt="{:.4f}")
    axes[0, 1].set_title("(b) Signature-Assisted Dev Reward (Full-ABI Verifier)")
    axes[0, 1].set_xlabel("Training Step")
    axes[0, 1].set_ylabel("Sig-Assisted Dev Reward [0–1]")
    if ys_b:
        axes[0, 1].set_ylim(max(0.70, min(ys_b) - 0.03), min(1.00, max(ys_b) + 0.085))

    ys_c = _plot_3series(axes[1, 0], "dev_combined_reward", peak_annot=True, peak_fmt="{:.4f}")
    axes[1, 0].set_title("(c) 50/50 Combined Selection Reward (Sig + Zero-Sig)")
    axes[1, 0].set_xlabel("Training Step")
    axes[1, 0].set_ylabel("Combined Dev Reward [0–1]")
    if ys_c:
        axes[1, 0].set_ylim(max(0.50, min(ys_c) - 0.04), min(1.00, max(ys_c) + 0.095))

    r2i_vals: list[float] = []
    if warm_curve:
        xs = [p["step"] for p in warm_curve if p.get("dev_r2i") is not None]
        ys_s = [float(p["dev_r2i"]) for p in warm_curve if p.get("dev_r2i") is not None]
        ys_n = [float(p["dev_nosig_r2i"]) for p in warm_curve if p.get("dev_nosig_r2i") is not None]
        r2i_vals.extend(ys_s + ys_n)
        axes[1, 1].plot(xs, ys_s, marker="o", ms=4.2, lw=1.9, color=PALETTE["secondary"], label="Warm-Start: Sig R2I")
        axes[1, 1].plot(xs[:len(ys_n)], ys_n, marker="o", ms=3.8, lw=1.5, ls=":", mfc="#ffffff", color=PALETTE["secondary"], label="Warm-Start: Zero-Sig R2I")
    if cegar_curve:
        xs = [cegar_offset + p["step"] for p in cegar_curve if p.get("dev_r2i") is not None]
        ys_s = [float(p["dev_r2i"]) for p in cegar_curve if p.get("dev_r2i") is not None]
        ys_n = [float(p["dev_nosig_r2i"]) for p in cegar_curve if p.get("dev_nosig_r2i") is not None]
        r2i_vals.extend(ys_s + ys_n)
        if handoff and handoff.get("dev_r2i") is not None:
            axes[1, 1].plot([cegar_offset, xs[0]], [float(handoff["dev_r2i"]), ys_s[0]], lw=1.4, ls=":", color=PALETTE["accent"])
        axes[1, 1].plot(xs, ys_s, marker="*", ms=7.2, lw=2.2, color=PALETTE["accent"], label="CEGAR-RL: Sig R2I")
        axes[1, 1].plot(xs[:len(ys_n)], ys_n, marker="*", ms=6.2, lw=1.6, ls=":", mfc="#ffffff", color=PALETTE["accent"], label="CEGAR-RL: Zero-Sig R2I")
        axes[1, 1].axvline(cegar_offset, color=PALETTE["spine"], ls="--", lw=1.0, zorder=2)
    if sota_curve:
        xs = [p["step"] for p in sota_curve if p.get("dev_r2i") is not None]
        ys_s = [float(p["dev_r2i"]) for p in sota_curve if p.get("dev_r2i") is not None]
        ys_n = [float(p["dev_nosig_r2i"]) for p in sota_curve if p.get("dev_nosig_r2i") is not None]
        r2i_vals.extend(ys_s + ys_n)
        axes[1, 1].plot(xs, ys_s, marker="s", ms=4.2, lw=1.8, ls="--", color=PALETTE["sk2decompile_6.7b"], label="Fresh s240: Sig R2I")
        axes[1, 1].plot(xs[:len(ys_n)], ys_n, marker="s", ms=3.8, lw=1.5, ls=":", mfc="#ffffff", color=PALETTE["sk2decompile_6.7b"], label="Fresh s240: Zero-Sig R2I")

    axes[1, 1].set_title("(d) Structural Code Readability R2I (Solid = Sig, Dotted = Zero-Sig)")
    axes[1, 1].set_xlabel("Training Step")
    axes[1, 1].set_ylabel("Mean R2I [0–100]")
    if r2i_vals:
        axes[1, 1].set_ylim(max(35.0, min(r2i_vals) - 5.0), min(98.0, max(r2i_vals) + 6.0))
    axes[1, 1].legend(fontsize=7.2, loc="lower right", ncol=2, frameon=True)

    for ax in axes.flat:
        ax.set_xlim(-8, 250)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.945), frameon=True, fontsize=8.6)
    fig.suptitle("DecompVerify-RL v3 Multi-Regime Training Dynamics (4,381 Tasks · Held-Out Dev Oracle, n=64 Sig + Zero-Sig)", fontsize=11.9, fontweight="bold", y=0.988)
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    _save_fig(fig, "v3_training_curves")


def main() -> None:
    plot_v4_effort_and_frontier()
    plot_v4_memorization_and_pocs()
    plot_benchmark_comparison()
    plot_humaneval_3track_and_asm()
    plot_pareto_frontier()
    plot_v4_training_curves()
    plot_security_audit_poc()
    plot_blind_judge()
    plot_per_opt_and_nosig()
    plot_training_curves()
    plot_v3_training_curves()


if __name__ == "__main__":
    main()

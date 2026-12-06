"""Method figures: the verifier scoring two real decompilations of one CVE function, and
single-trajectory budget forcing in Rosetta+."""

from __future__ import annotations

import json
import re

from style import (
    FS_LABEL, FS_TICK, GRAY1, GRAY3, GRAY4, HAIRLINE, INK, MONO_ADVANCE, MUTED, ORANGE, ORANGE_SOFT, PDATA,
    REPO, Svg, text_width,
)

TASK = "cve_2020_12403_chunk_neg_O0"
CODE_FS, CODE_LH, CODE_PX, CODE_PY = 5.0, 6.1, 5.0, 4.0
CODE_BG = "#f6f6f4"
AMBER = "#fbedc0"      # the unchecked out-of-bounds read
RED = "#b42318"
RED_TINT = "#fbe3df"   # the guard that removes it

# Syntax colours: quiet light theme, punctuation dimmed so identifiers carry the line.
SYN = {
    "plain": "#24292f",
    "keyword": "#a0328c",
    "type": "#1d6c86",
    "func": "#2f56b0",
    "number": "#9a5800",
    "string": "#2f7d32",
    "comment": "#8a8a8a",
    "punct": "#7a7a7a",
}
C_KEYWORDS = {"if", "else", "return", "for", "while", "do", "switch", "case", "default", "break",
              "continue", "goto", "sizeof"}
C_TYPES = {"int", "unsigned", "signed", "char", "short", "long", "float", "double", "void", "const", "bool",
           "struct", "union", "enum", "static", "size_t", "ulong", "uint", "ushort", "uchar", "byte",
           "undefined", "undefined1", "undefined2", "undefined4", "undefined8",
           *(f"{p}int{n}_t" for p in ("", "u") for n in (8, 16, 32, 64))}
_C_TOKEN = re.compile(r"""(?P<ws>\s+)|(?P<comment>//.*|/\*.*?\*/)|(?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')"""
                      r"""|(?P<number>0[xX][0-9a-fA-F]+[uUlL]*|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?[fFuUlL]*)"""
                      r"""|(?P<ident>[A-Za-z_]\w*)|(?P<punct>.)""")


def _highlight(line: str) -> list[tuple[int, str, str, bool]]:
    """Tokenise one line of C into (column, text, colour, italic) runs; adjacent same-colour tokens merge."""
    runs: list[tuple[int, str, str, bool]] = []
    for m in _C_TOKEN.finditer(line):
        kind = m.lastgroup
        if kind == "ws":
            continue
        tok = m.group()
        if kind == "ident":
            kind = ("keyword" if tok in C_KEYWORDS else "type" if tok in C_TYPES
                    else "func" if line[m.end():].lstrip().startswith("(") else "plain")
        col, fill = m.start(), SYN[kind]
        if runs and runs[-1][2] == fill and runs[-1][0] + len(runs[-1][1]) == col:
            c0, t0, _, it = runs[-1]
            runs[-1] = (c0, t0 + tok, fill, it)
        else:
            runs.append((col, tok, fill, kind == "comment"))
    return runs


def _jsonl_record(rel: str, task: str) -> dict:
    with (REPO / rel).open(encoding="utf-8") as fh:
        for line in fh:
            if f'"{task}"' in line:
                rec = json.loads(line)
                if rec["task_id"] == task:
                    return rec
    raise KeyError(f"{task} not in {rel}")


def _lines(src: str) -> list[str]:
    return [ln.rstrip() for ln in src.splitlines() if ln.strip()]


def _find(lines: list[str], needle: str) -> int:
    hits = [i for i, ln in enumerate(lines) if needle in ln]
    assert len(hits) == 1, (needle, hits)
    return hits[0]


def _code_width(lines: list[str]) -> float:
    return max(len(ln) for ln in lines) * MONO_ADVANCE * CODE_FS + 2 * CODE_PX


def _code_block(s: Svg, x: float, y: float, w: float, lines: list[str],
                marks: dict[int, tuple[str, str, str]]) -> float:
    """Monospace block; marks: line -> (band colour, note, note colour). Returns the block height."""
    cw = MONO_ADVANCE * CODE_FS
    h = len(lines) * CODE_LH + 2 * CODE_PY
    s.rect(x, y, w, h, fill=CODE_BG, rx=2)
    for i, ln in enumerate(lines):
        top = y + CODE_PY + i * CODE_LH
        if i in marks:
            band, note, note_fill = marks[i]
            s.rect(x + 2, top - 0.3, w - 4, CODE_LH, fill=band, rx=1)
            if note:
                nx = x + CODE_PX + len(ln) * cw + 5
                s.text(nx, top + CODE_FS * 0.9, note, size=5.4, fill=note_fill)
                assert nx + text_width(note, 5.4) <= x + w - 3, f"note overflows block: {note!r}"
        s.mono_runs(x + CODE_PX, top + CODE_FS * 0.9, _highlight(ln), size=CODE_FS)
    return h


def _reward_terms(g: dict) -> str:
    """The composite reward of §3.3 for one verified candidate, recomputed from its verifier record."""
    p_behav = 0.75 * g["fuzz_pass_rate"] + 0.25 * g["crash_parity_rate"]
    exact = g["fuzz_all_match"] and g["crash_parity_rate"] == 1.0
    r = 0.10 + 0.70 * p_behav + (0.20 * g["readability_gain"] if exact else 0.0) - min(0.32, 0.08 * g["inventions"])
    assert abs(r - g["fuzz_reward"]) < 5e-4, (r, g["fuzz_reward"])
    terms = ["0.10", "0.70" if p_behav == 1 else f"0.70×{p_behav:.2f}"]
    if exact:
        terms.append("0.20" if g["readability_gain"] == 1 else f"0.20×{g['readability_gain']:.2f}")
    return " + ".join(terms)


def _verdict(s: Svg, x: float, x_end: float, y: float, g: dict) -> None:
    crash_ok = round(g["crash_parity_rate"] * g["n_crash_cases"])
    rows = [
        ("AST guard", "pass" if g["forbidden"] is None else "fail", INK),
        ("compiles", "yes" if g["fuzz_compiled"] else "no", INK),
        ("normal inputs", f"{g['fuzz_pass_rate'] * 100:.0f}%", INK),
        ("crash inputs", f"{crash_ok}/{g['n_crash_cases']}", INK if crash_ok == g["n_crash_cases"] else RED),
        ("invented symbols", str(g["inventions"]), INK),
    ]
    step = 9.0
    base = y + 6.5
    for label, value, fill in rows:
        s.text(x, base, label, size=FS_TICK, fill=MUTED)
        s.text(x_end, base, value, size=FS_TICK, fill=fill, anchor="end", bold=fill == RED)
        assert x + text_width(label, FS_TICK) + 4 + text_width(value, FS_TICK) <= x_end, label
        base += step
    s.line(x, base - 5.5, x_end, base - 5.5, stroke=HAIRLINE, width=0.5)
    r = g["fuzz_reward"]
    s.text(x, base + 2, "reward", size=FS_LABEL, fill=INK)
    s.text(x_end, base + 2, f"{r:.3f}".rstrip("0") if r < 1 else f"{r:.2f}", size=FS_LABEL, fill=INK, bold=True,
           anchor="end")
    terms = _reward_terms(g)
    s.text(x_end, base + 10.5, terms, size=5.0, fill=MUTED, mono=True, anchor="end")
    assert text_width(terms, 5.0, mono=True) <= x_end - x, terms


def build_verifier() -> None:
    task = _jsonl_record("datasets_built/eval_realworld_cve.jsonl", TASK)
    ours = _jsonl_record("runs/evals/rosetta_v8_s45_8bench_e95/realworld_cve_records.jsonl", TASK)["greedy"]
    sk2 = _jsonl_record("runs/evals/sk2decompile_6.7b_full/realworld_cve_records.jsonl", TASK)["greedy"]

    ghidra = _lines(task["ghidra_pseudo"])
    a_lines, b_lines = _lines(ours["code"]), _lines(sk2["code"])

    W = 468.0
    gw = _code_width(ghidra)
    cw = max(_code_width(a_lines), _code_width(b_lines))
    vw = 70.0                                     # verifier column
    cx = W - vw - 10.0 - cw                       # candidate column
    assert cx - gw >= 22, "no room for the connectors"
    vx, v_end = W - vw, W - 1.5                   # keep values off the figure edge

    label_y, top = 8.0, 13.0
    s = Svg(W, 10.0)

    # input
    s.text(0, label_y, f"Ghidra 12.2 on the stripped {task['arch'].replace('_', '-')} -{task['opt']} binary",
           size=FS_TICK, fill=MUTED)
    g_h = _code_block(s, 0, top, gw, ghidra, {
        _find(ghidra, "param_3 + -1"): (AMBER, "", ""),
    })
    note_y = top + g_h + 10
    s.text(0, note_y, "A negative param_3 passes both checks and the highlighted", size=FS_TICK, fill=MUTED)
    s.text(0, note_y + 8.6, f"read runs before the buffer: {task['cve']} ({task['cwe']}).", size=FS_TICK, fill=MUTED)

    # candidates
    s.text(cx, label_y, "Rosetta (e = 0.95)", size=FS_LABEL, fill=ORANGE)
    a_h = _code_block(s, cx, top, cw, a_lines, {
        _find(a_lines, "return data[idx - 1]"): (AMBER, "← same unchecked read", MUTED),
    })
    b_label = top + a_h + 14
    b_top = b_label + 5
    s.text(cx, b_label, "SK2Decompile-6.7B", size=FS_LABEL, fill=GRAY4)
    b_h = _code_block(s, cx, b_top, cw, b_lines, {
        _find(b_lines, "if (param3 > 0)"): (RED_TINT, "← new guard hides the crash", RED),
        _find(b_lines, "param1[param3 - 1]"): (AMBER, "", ""),
    })

    # connectors: one input, two decompilations
    sx, sy = gw + 3, top + g_h / 2
    for ty in (top + a_h / 2, b_top + b_h / 2):
        ex = cx - 3
        mid = (sx + ex) / 2
        s.path(f"M{sx:.2f} {sy:.2f}C{mid:.2f} {sy:.2f} {mid:.2f} {ty:.2f} {ex - 3:.2f} {ty:.2f}", stroke=GRAY3, width=0.7)
        s.arrow_head(ex, ty, 0.0, fill=GRAY3, head=3.2)

    # verifier verdicts, aligned with each candidate
    s.text(vx, label_y, "Verifier", size=FS_LABEL, fill=INK)
    _verdict(s, vx, v_end, top, ours)
    _verdict(s, vx, v_end, b_top, sk2)

    s.height = max(b_top + b_h, note_y + 8.6) + 2
    s.save("fig_verifier")


def build_budget_forcing() -> None:
    ladder = [r for r in PDATA["v4_effort_scaling"]["track_b"] if r["tag"].startswith("rosetta_v8_s45_track_b")]
    ladder.sort(key=lambda r: r["effort"])
    n_total = {r["n_total"] for r in ladder}
    assert len(n_total) == 1
    n_total = n_total.pop()

    W, H = 468.0, 50.0
    s = Svg(W, H)
    y0, h = 20.0, 8.0
    pitch, cell = 2.6, 1.9

    def cells(x: float, n: int, fill: str) -> float:
        for i in range(n):
            s.rect(x + i * pitch, y0, cell, h, fill=fill)
        return x + n * pitch - (pitch - cell)

    segs = []
    x = 0.0
    for name, n, fill, gap in [
        ("prompt", 18, GRAY1, 5.0),
        ("thinking", 58, ORANGE_SOFT, 7.0),
        ("appended cue", 18, ORANGE, 0.7),
        ("", 1, INK, 5.0),
        ("C answer", 26, GRAY3, 0.0),
    ]:
        end = cells(x, n, fill)
        segs.append((name, x, end))
        x = end + gap
    strip_end = segs[-1][2]

    label_y = y0 - 5
    for name, start, _ in segs:
        if name:
            s.text(start, label_y, name, size=FS_TICK, fill=INK)
    names = [(n, st) for n, st, _ in segs if n]
    for (n1, x1), (_, x2) in zip(names, names[1:]):
        assert x1 + text_width(n1, FS_TICK) + 4 <= x2, f"label {n1!r} overlaps the next"

    # the cap: thinking stops here
    think_end = segs[1][2]
    cap_x = think_end + 3.5
    s.line(cap_x, y0 - 3, cap_x, y0 + h + 3, stroke=INK, width=0.8)
    below = y0 + h + 9.5
    s.text(cap_x - 3, below, "token cap reached", size=FS_TICK, fill=MUTED, anchor="end")
    s.text(segs[0][1], below, "Ghidra, asm, ABI rules", size=FS_TICK, fill=MUTED)
    cue = "“I have traced the complete logic. …” 200004"   # black cell: end-of-thinking token
    cue_x = segs[2][1]
    s.text(cue_x, below, cue, size=5.0, fill=MUTED, mono=True)
    assert cap_x - 3 - text_width("token cap reached", FS_TICK) > segs[0][1] + text_width("Ghidra, asm, ABI rules", FS_TICK) + 6

    # how often the cap is reached, per effort (Track B)
    tx = strip_end + 26
    cols = [tx, tx + 66, W]   # effort | mean tokens | cap reached
    hy = 8.0
    s.text(cols[0], hy, "effort", size=FS_TICK, fill=MUTED)
    s.text(cols[1], hy, "tokens / fn", size=FS_TICK, fill=MUTED, anchor="end")
    s.text(cols[2], hy, "cap reached", size=FS_TICK, fill=MUTED, anchor="end")
    s.line(cols[0], hy + 3, W, hy + 3, stroke=HAIRLINE, width=0.5)
    ry = hy + 11.5
    for r in ladder:
        s.text(cols[0], ry, f"e = {r['effort']:.2f}", size=FS_TICK, fill=INK)
        s.text(cols[1], ry, f"{r['avg_tokens']:,.0f}", size=FS_TICK, fill=INK, anchor="end")
        s.text(cols[2], ry, f"{r['budget_forced_count']} / {n_total}", size=FS_TICK, fill=INK, anchor="end")
        ry += 9.5
    assert cols[1] - text_width("tokens / fn", FS_TICK) > cols[0] + text_width("e = 0.95", FS_TICK) + 4
    assert strip_end < tx - 10 and cue_x + text_width(cue, 5.0, mono=True) < tx - 6
    s.height = max(ry - 9.5, below) + 3
    s.save("fig_budget_forcing")


if __name__ == "__main__":
    build_verifier()
    build_budget_forcing()

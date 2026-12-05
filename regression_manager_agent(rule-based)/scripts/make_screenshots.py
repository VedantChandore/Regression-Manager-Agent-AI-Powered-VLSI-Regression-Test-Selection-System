"""
Render real Regression Manager terminal output to SVG "screenshots" for the README.

Each command is run with colour forced at a fixed width; its ANSI output is converted to an
SVG that looks like a terminal window (exact character grid, truecolour, bold/italic/dim).

    cd "regression_manager_agent(rule-based)"
    ../.venv/bin/python scripts/make_screenshots.py          # writes ../docs/screenshots/*.svg
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import sys
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
OUT = AGENT.parent / "docs" / "screenshots"
PY = sys.executable
COLS = 124

FONT = 14            # px
CW = FONT * 0.6      # monospace advance
LH = FONT * 1.32     # line height
PAD_X, PAD_TOP, PAD_BOTTOM = 18, 44, 18
BG, FG = "#161821", "#dfe2ea"

SGR = re.compile(r"\x1b\[([0-9;]*)m")


def _256(n: int) -> str:
    if n < 16:
        base = ["000000", "cd3131", "0dbc79", "e5e510", "2472c8", "bc3fbc", "11a8cd", "e5e5e5",
                "666666", "f14c4c", "23d18b", "f5f543", "3b8eea", "d670d6", "29b8db", "ffffff"]
        return "#" + base[n]
    if n >= 232:
        v = 8 + (n - 232) * 10
        return f"#{v:02x}{v:02x}{v:02x}"
    n -= 16
    r, g, b = n // 36, (n // 6) % 6, n % 6
    f = lambda c: 0 if c == 0 else 55 + c * 40
    return f"#{f(r):02x}{f(g):02x}{f(b):02x}"


def parse(line: str):
    """Yield (text, style) runs for one line of ANSI text."""
    st = {"fg": None, "bg": None, "b": False, "i": False, "d": False, "u": False}
    pos = 0
    for m in SGR.finditer(line):
        if m.start() > pos:
            yield line[pos:m.start()], dict(st)
        codes = [int(c) if c else 0 for c in m.group(1).split(";")] or [0]
        k = 0
        while k < len(codes):
            c = codes[k]
            if c == 0:
                st = {"fg": None, "bg": None, "b": False, "i": False, "d": False, "u": False}
            elif c == 1:
                st["b"] = True
            elif c == 2:
                st["d"] = True
            elif c == 3:
                st["i"] = True
            elif c == 4:
                st["u"] = True
            elif c in (38, 48) and k + 1 < len(codes):
                key = "fg" if c == 38 else "bg"
                if codes[k + 1] == 2 and k + 4 < len(codes):
                    st[key] = "#%02x%02x%02x" % tuple(codes[k + 2:k + 5])
                    k += 4
                elif codes[k + 1] == 5 and k + 2 < len(codes):
                    st[key] = _256(codes[k + 2])
                    k += 2
            k += 1
        pos = m.end()
    if pos < len(line):
        yield line[pos:], dict(st)


def merged(line: str):
    """parse() with adjacent runs of identical style joined (smaller SVGs)."""
    cur_t, cur_s = "", None
    for t, st in parse(line):
        if st == cur_s:
            cur_t += t
        else:
            if cur_t:
                yield cur_t, cur_s
            cur_t, cur_s = t, st
    if cur_t:
        yield cur_t, cur_s


def to_svg(ansi: str, title: str) -> str:
    lines = ansi.rstrip("\n").split("\n")
    while lines and not SGR.sub("", lines[0]).strip():
        lines.pop(0)
    # The block-letter banner relies on a terminal's tight line spacing; in the SVG it is drawn
    # as a real gradient title occupying the same rows.
    # Banner rows mix full blocks with box-drawing shadows (╗ ║ ╚ ═); plain bar charts have no shadows.
    marks = [i for i, l in enumerate(lines[:20]) if any(c in SGR.sub("", l) for c in "╗╔╝╚║═")
             and ("█" in SGR.sub("", l) or "╚═" in SGR.sub("", l))]
    banner = list(range(marks[0], marks[-1] + 1)) if marks else []
    width = int(PAD_X * 2 + COLS * CW)
    height = int(PAD_TOP + len(lines) * LH + PAD_BOTTOM)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="Menlo, Monaco, Consolas, \'DejaVu Sans Mono\', monospace" '
           f'font-size="{FONT}">',
           f'<rect width="{width}" height="{height}" rx="10" fill="{BG}"/>',
           f'<rect width="{width}" height="30" rx="10" fill="#22252f"/>',
           f'<rect y="20" width="{width}" height="10" fill="#22252f"/>',
           '<circle cx="20" cy="15" r="6" fill="#ff5f57"/><circle cx="40" cy="15" r="6" fill="#febc2e"/>'
           '<circle cx="60" cy="15" r="6" fill="#28c840"/>',
           f'<text x="{width / 2}" y="19" fill="#8a90a6" font-size="12" text-anchor="middle">{html.escape(title)}</text>']
    if banner:
        top = PAD_TOP + banner[0] * LH - FONT
        h = (banner[-1] - banner[0] + 1) * LH
        size = h * 0.36
        out += ['<defs><linearGradient id="g" x1="0" x2="1" y1="0" y2="0">'
                '<stop offset="0" stop-color="#c6d4e4"/><stop offset="0.5" stop-color="#7aa2cc"/>'
                '<stop offset="1" stop-color="#8a9bb0"/></linearGradient></defs>',
                f'<text x="{width / 2}" y="{top + h * 0.45:.1f}" text-anchor="middle" font-size="{size:.1f}" '
                f'font-weight="900" letter-spacing="{size * 0.12:.1f}" fill="url(#g)">REGRESSION</text>',
                f'<text x="{width / 2}" y="{top + h * 0.92:.1f}" text-anchor="middle" font-size="{size:.1f}" '
                f'font-weight="900" letter-spacing="{size * 0.12:.1f}" fill="url(#g)">MANAGER</text>']
    for row, line in enumerate(lines):
        if row in banner:
            continue
        y = PAD_TOP + row * LH
        col = 0
        texts = []
        for text, st in merged(line):
            n = len(text)
            if not n:
                continue
            x = PAD_X + col * CW
            if st["bg"]:
                out.append(f'<rect x="{x:.1f}" y="{y - FONT + 1:.1f}" width="{n * CW:.1f}" height="{LH:.1f}" '
                           f'fill="{st["bg"]}"/>')
            if text.strip():
                attrs = [f'x="{x:.1f}"', f'y="{y + 1:.1f}"', f'fill="{st["fg"] or FG}"',
                         f'textLength="{n * CW:.1f}"', 'lengthAdjust="spacingAndGlyphs"']
                if st["b"]:
                    attrs.append('font-weight="bold"')
                if st["i"]:
                    attrs.append('font-style="italic"')
                if st["d"]:
                    attrs.append('opacity="0.6"')
                if st["u"]:
                    attrs.append('text-decoration="underline"')
                texts.append(f'<text {" ".join(attrs)} xml:space="preserve">{html.escape(text)}</text>')
            col += n
        out += texts
    out.append("</svg>")
    return "\n".join(out)


def run(args, stop_after: str = "") -> str:
    env = dict(os.environ, FORCE_COLOR="1", COLUMNS=str(COLS), COLORTERM="truecolor")
    env.pop("NO_COLOR", None)
    res = subprocess.run([PY, "-m", "regression_manager", *args], cwd=AGENT, env=env,
                         capture_output=True, text=True, check=True)
    text = res.stdout
    if stop_after:   # crop: keep everything up to and including the panel whose title contains stop_after
        lines, keep, seen = text.split("\n"), [], False
        for l in lines:
            keep.append(l)
            plain = SGR.sub("", l)
            if stop_after in plain:
                seen = True
            if seen and plain.startswith("╰"):
                break
        text = "\n".join(keep)
    return text


SHOTS = [
    # (file, title, args, crop-after-panel)
    ("01_guide", "regression_manager guide", ["guide"], ""),
    ("02_dashboard_glance", "regression_manager dashboard --touched counter comparator",
     ["dashboard", "--touched", "counter", "comparator", "--lines", "80"], "AT A GLANCE"),
    ("03_history", "regression_manager generate --commits 150",
     ["generate", "--commits", "150", "--db", "output/regression_manager/regression.db"], ""),
    ("04_health", "regression_manager status", ["status"], ""),
    ("05_plan", "regression_manager select --touched counter comparator --lines 80",
     ["select", "--touched", "counter", "comparator", "--lines", "80", "--top", "12"], ""),
    ("06_triage", "regression_manager triage --commit 146", ["triage", "--commit", "146"], ""),
    ("07_coverage", "regression_manager holes", ["holes"], ""),
    ("08_trust", "regression_manager evaluate --budget 0.1 0.2", ["evaluate", "--budget", "0.1", "0.2"], ""),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for name, title, args, crop in SHOTS:
        if only and name not in only:
            continue
        svg = to_svg(run(args, crop), title)
        (OUT / f"{name}.svg").write_text(svg)
        print(f"wrote {OUT / (name + '.svg')}")


if __name__ == "__main__":
    main()

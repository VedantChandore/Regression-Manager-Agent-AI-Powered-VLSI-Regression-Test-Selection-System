"""
Terminal rendering toolkit (pure ANSI, no dependencies).

Truecolor when the terminal advertises it, 256-colour otherwise, plain text when output is
not a TTY or NO_COLOR is set (FORCE_COLOR=1 overrides). Everything returns strings / lists
of lines so views can compose panels inside panels.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

RGB = Tuple[int, int, int]
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class _Cfg:
    color = (sys.stdout.isatty() and "NO_COLOR" not in os.environ) or bool(os.environ.get("FORCE_COLOR"))
    truecolor = os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit") \
        or os.environ.get("TERM_PROGRAM") in ("iTerm.app", "vscode", "WezTerm") or bool(os.environ.get("FORCE_COLOR"))


def configure(color: Optional[bool] = None) -> None:
    if color is not None:
        _Cfg.color = color


# ── palette ─────────────────────────────────────────────────────────────────
# Restrained scheme: neutrals for text and frames, one steel-blue accent for structure,
# and desaturated green / amber / red used only where a value means good / watch / bad.
ACCENT: RGB = (122, 162, 204)
ACCENT_SOFT: RGB = (168, 190, 214)
CYAN: RGB = ACCENT          # legacy names: every "decorative" hue now maps to the accent
BLUE: RGB = ACCENT
VIOLET: RGB = ACCENT
MAGENTA: RGB = ACCENT
GREEN: RGB = (118, 178, 132)
LIME: RGB = (150, 178, 128)
YELLOW: RGB = (206, 176, 106)
ORANGE: RGB = (206, 148, 100)
RED: RGB = (208, 104, 104)
WHITE: RGB = (222, 225, 232)
GREY: RGB = (136, 142, 158)
DIM: RGB = (82, 87, 102)
TRACK: RGB = (52, 55, 66)
BLACK: RGB = (16, 18, 26)

# Design blocks get quiet, low-saturation tints: enough to tell them apart, not enough to shout.
BLOCK_COLORS = {"jk_ff": (122, 162, 204), "t_ff": (150, 150, 190), "counter": (190, 160, 120),
                "comparator": (176, 140, 164), "subtractor": (130, 170, 150)}


def _code(c: RGB, bg: bool = False) -> str:
    if _Cfg.truecolor:
        return f"{48 if bg else 38};2;{c[0]};{c[1]};{c[2]}"
    r, g, b = (round(v / 255 * 5) for v in c)
    return f"{48 if bg else 38};5;{16 + 36 * r + 6 * g + b}"


def paint(text: str, fg: Optional[RGB] = None, bg: Optional[RGB] = None, bold: bool = False,
          dim: bool = False, italic: bool = False, underline: bool = False) -> str:
    if not _Cfg.color or text == "":
        return text
    codes = []
    if bold:
        codes.append("1")
    if dim:
        codes.append("2")
    if italic:
        codes.append("3")
    if underline:
        codes.append("4")
    if fg:
        codes.append(_code(fg))
    if bg:
        codes.append(_code(bg, True))
    return f"\x1b[{';'.join(codes)}m{text}\x1b[0m" if codes else text


def mix(a: RGB, b: RGB, t: float) -> RGB:
    t = min(max(t, 0.0), 1.0)
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))  # type: ignore[return-value]


def ramp(t: float, stops: Sequence[RGB] = (RED, YELLOW, GREEN)) -> RGB:
    """Colour along a multi-stop scale, t in [0, 1]."""
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return mix(stops[i], stops[i + 1], t - i)


def gradient(text: str, stops: Sequence[RGB] = (ACCENT_SOFT, ACCENT), bold: bool = True) -> str:
    if not _Cfg.color:
        return text
    n = max(len(text) - 1, 1)
    return "".join(c if c == " " else paint(c, ramp(i / n, stops), bold=bold) for i, c in enumerate(text))


def vlen(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def pad(s: str, w: int, align: str = "<") -> str:
    gap = max(w - vlen(s), 0)
    if align == ">":
        return " " * gap + s
    if align == "^":
        return " " * (gap // 2) + s + " " * (gap - gap // 2)
    return s + " " * gap


def clip(s: str, w: int) -> str:
    """Truncate plain text to w columns with an ellipsis."""
    return s if len(s) <= w else s[: max(w - 1, 0)] + "…"


def clip_ansi(s: str, w: int) -> str:
    """Truncate a coloured string to w visible columns, keeping its colours, with an ellipsis."""
    if vlen(s) <= w:
        return s
    out, n, i = [], 0, 0
    while i < len(s) and n < w - 1:
        m = ANSI_RE.match(s, i)
        if m:
            out.append(m.group())
            i = m.end()
            continue
        out.append(s[i])
        n += 1
        i += 1
    return "".join(out) + ("\x1b[0m" if _Cfg.color else "") + paint("…", GREY)


_TOKEN_RE = re.compile(r"(\x1b\[[0-9;]*m)")


def wrap_ansi(s: str, w: int, indent: int = 0) -> List[str]:
    """Word-wrap a coloured string to w visible columns. Colours that are open at a line break
    are closed on that line and re-opened on the next; continuation lines get `indent` spaces."""
    if vlen(s) <= w:
        return [s]
    words: List[List[str]] = [[]]          # each word = list of tokens (codes and text)
    for tok in _TOKEN_RE.split(s):
        if not tok:
            continue
        if _TOKEN_RE.fullmatch(tok):
            words[-1].append(tok)
            continue
        parts = tok.split(" ")
        for k, part in enumerate(parts):
            if k:
                words.append([])
            if part:
                words[-1].append(part)
    lines, cur, cur_len, active = [], "", 0, ""
    for word in words:
        wl = sum(len(t) for t in word if not _TOKEN_RE.fullmatch(t))
        limit = w - (indent if lines else 0)
        if cur_len and cur_len + 1 + wl > limit:
            lines.append(cur + ("\x1b[0m" if active and _Cfg.color else ""))
            cur, cur_len = active, 0
        sep = " " if cur_len else ""
        cur += sep + "".join(word)
        cur_len += len(sep) + wl
        for t in word:
            if _TOKEN_RE.fullmatch(t):
                active = "" if t == "\x1b[0m" else active + t
    lines.append(cur)
    return [lines[0]] + [" " * indent + l for l in lines[1:]]


def fit_columns(blocks: Sequence[List[str]], avail: int, gaps: Sequence[int] = (6, 4, 2)) -> List[str]:
    """Side by side if they fit in `avail` columns, otherwise wrap blocks onto further rows."""
    for g in gaps:
        lines = columns(blocks, g)
        if max((vlen(l) for l in lines), default=0) <= avail:
            return lines
    out: List[str] = []
    row: List[List[str]] = []
    for b in blocks:
        trial = columns(row + [b], gaps[-1]) if row else b
        if row and max(vlen(l) for l in trial) > avail:
            out += columns(row, gaps[-1])
            row = [b]
        else:
            row.append(b)
    if row:
        out += columns(row, gaps[-1])
    return out


def width() -> int:
    return max(84, min(shutil.get_terminal_size((120, 40)).columns, 132))


# ── glyph widgets ───────────────────────────────────────────────────────────
_PART = " ▏▎▍▌▋▊▉"
_SPARK = "▁▂▃▄▅▆▇█"


def bar(frac: float, w: int, color: Optional[RGB] = None, track: RGB = TRACK) -> str:
    frac = min(max(frac, 0.0), 1.0)
    color = color or ramp(frac)
    cells = frac * w
    full = int(cells)
    part = _PART[int((cells - full) * 8)] if full < w else ""
    body = "█" * full + (part if part.strip() else "")
    rest = w - vlen(body)
    if not _Cfg.color:
        return "█" * full + "░" * (w - full)
    return paint(body, color) + paint("━" * rest, track)


def gauge(label: str, frac: float, w: int, value: str, color: Optional[RGB] = None, lw: int = 16) -> str:
    return f"{paint(pad(label, lw), GREY)} {bar(frac, w, color)}  {paint(value, WHITE, bold=True)}"


def sparkline(values: Sequence[float], color_fn: Optional[Callable[[float], RGB]] = None) -> str:
    if not values:
        return ""
    hi = max(values) or 1
    out = []
    for v in values:
        ch = _SPARK[min(int(v / hi * (len(_SPARK) - 1) + (0.999 if v > 0 else 0)), len(_SPARK) - 1)] if v else "▁"
        out.append(paint(ch, color_fn(v) if color_fn else CYAN) if v else paint(ch, DIM))
    return "".join(out)


def chip(text: str, color: RGB, fg: RGB = BLACK) -> str:
    if not _Cfg.color:
        return f"[{text}]"
    return paint(f" {text} ", fg, color, bold=True)


def dot(color: RGB, ch: str = "●") -> str:
    return paint(ch, color)


def block_chip(block: str) -> str:
    return paint("■ ", BLOCK_COLORS.get(block, GREY)) + paint(block, WHITE)


# ── layout ──────────────────────────────────────────────────────────────────

FRAME: RGB = (78, 84, 100)


def panel(title: str, body: Iterable[str], color: RGB = CYAN, w: Optional[int] = None,
          subtitle: str = "", icon: str = "◆", title_color: Optional[RGB] = None) -> List[str]:
    """Rounded box. With `title_color` the frame is `color` and the title a solid colour;
    otherwise the title is drawn as a gradient."""
    w = w or width()
    inner = w - 4
    head = f" {icon} {title} " if title and icon else (f" {title} " if title else "")
    sub = f" {subtitle} " if subtitle else ""
    top_fill = w - 2 - vlen(head) - vlen(sub) - 1
    title_txt = paint(head, title_color, bold=True) if title_color else gradient(head)
    top = (paint("╭─", color) + (title_txt if title else "") + paint("─" * max(top_fill, 0), color)
           + paint(sub, GREY, italic=True) + paint("╮", color))
    lines = [top]
    for line in body:
        if vlen(line) > inner:          # never break the frame: truncate, keeping colours
            line = clip_ansi(line, inner)
        lines.append(paint("│ ", color) + pad(line, inner) + paint(" │", color))
    lines.append(paint("╰" + "─" * (w - 2) + "╯", color))
    return lines


def columns(blocks: Sequence[List[str]], gap: int = 2) -> List[str]:
    """Place already-rendered line blocks side by side."""
    h = max(len(b) for b in blocks)
    ws = [max((vlen(l) for l in b), default=0) for b in blocks]
    out = []
    for i in range(h):
        out.append((" " * gap).join(pad(b[i] if i < len(b) else "", ws[k]) for k, b in enumerate(blocks)))
    return out


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], aligns: str = "",
          header_color: RGB = CYAN, zebra: bool = True) -> List[str]:
    n = len(headers)
    aligns = (aligns or "<" * n).ljust(n, "<")
    ws = [max([vlen(h) for h in [headers[i]]] + [vlen(r[i]) for r in rows]) for i in range(n)]
    sep = paint(" │ ", DIM)
    out = [sep.join(paint(pad(h, ws[i], aligns[i]), header_color, bold=True) for i, h in enumerate(headers)),
           paint("─┼─".join("─" * w for w in ws), DIM)]
    for k, r in enumerate(rows):
        out.append(sep.join(pad(c, ws[i], aligns[i]) for i, c in enumerate(r)))
    return out


def rule(title: str = "", color: RGB = DIM, w: Optional[int] = None) -> str:
    w = w or width()
    if not title:
        return paint("─" * w, color)
    t = f" {title} "
    return paint("──", color) + gradient(t) + paint("─" * (w - 2 - vlen(t)), color)


_FONT = {
    "R": ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔══██╗", "██║  ██║", "╚═╝  ╚═╝"],
    "E": ["███████╗", "██╔════╝", "█████╗  ", "██╔══╝  ", "███████╗", "╚══════╝"],
    "G": [" ██████╗ ", "██╔════╝ ", "██║  ███╗", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
    "S": ["███████╗", "██╔════╝", "███████╗", "╚════██║", "███████║", "╚══════╝"],
    "I": ["██╗", "██║", "██║", "██║", "██║", "╚═╝"],
    "O": [" ██████╗ ", "██╔═══██╗", "██║   ██║", "██║   ██║", "╚██████╔╝", " ╚═════╝ "],
    "N": ["███╗   ██╗", "████╗  ██║", "██╔██╗ ██║", "██║╚██╗██║", "██║ ╚████║", "╚═╝  ╚═══╝"],
    "M": ["███╗   ███╗", "████╗ ████║", "██╔████╔██║", "██║╚██╔╝██║", "██║ ╚═╝ ██║", "╚═╝     ╚═╝"],
    "A": [" █████╗ ", "██╔══██╗", "███████║", "██╔══██║", "██║  ██║", "╚═╝  ╚═╝"],
}


def big_text(word: str) -> List[str]:
    """Render a word in the 6-row block font (letters of REGRESSION MANAGER)."""
    return ["".join(_FONT[ch][row] for ch in word) for row in range(6)]


TITLE = "Regression Manager"


def banner(tagline: str, info: Sequence[str] = ()) -> List[str]:
    """REGRESSION / MANAGER stacked in a gradient block font (one line title on narrow terminals)."""
    w = width()
    out = [""]
    rows = big_text("REGRESSION") + big_text("MANAGER")
    if w < max(len(r) for r in rows) + 4:
        out.append(pad(gradient(f"◆  {TITLE.upper()}  ◆"), w, "^"))
    else:
        for i, line in enumerate(rows):
            t = i / (len(rows) - 1)
            stops = (mix(ACCENT_SOFT, WHITE, 0.3), ACCENT, mix(ACCENT, GREY, 0.4))
            out.append(pad(gradient(line, stops), w, "^"))
    out.append("")
    out.append(pad(paint(tagline, GREY, italic=True), w, "^"))
    if info:
        out.append(pad(paint("  ·  ", DIM).join(info), w, "^"))
    out.append("")
    return out


def emit(lines: Iterable[str]) -> None:
    for l in lines:
        print(l)


# ── progress ────────────────────────────────────────────────────────────────

def progress(items: Sequence, label: str, color: RGB = CYAN):
    """Wrap a sequence; draws an animated progress bar with ETA on stderr (TTY only)."""
    total = len(items)
    tty = sys.stderr.isatty()
    start = time.time()
    spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    for i, it in enumerate(items):
        if tty:
            done = i / total if total else 1
            el = time.time() - start
            eta = el / i * (total - i) if i else 0
            sys.stderr.write(f"\r  {paint(spin[i % len(spin)], color)} {paint(pad(label, 26), WHITE)} "
                             f"{bar(done, 34, color)} {paint(f'{i:>4}/{total}', GREY)} "
                             f"{paint(f'eta {eta:4.0f}s', DIM)}  ")
            sys.stderr.flush()
        yield it
    if tty:
        sys.stderr.write(f"\r  {paint('✔', GREEN)} {paint(pad(label, 26), WHITE)} {bar(1, 34, GREEN)} "
                         f"{paint(f'{total:>4}/{total}', GREY)} {paint(f'{time.time() - start:5.1f}s', DIM)}\x1b[K\n")
        sys.stderr.flush()

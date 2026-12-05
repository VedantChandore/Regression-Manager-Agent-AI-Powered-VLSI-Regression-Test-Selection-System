"""
agent.py
========
Regression Manager Agent — redesigned terminal UI.

Aesthetic direction: precision instrument
  Dark palette, monochromatic base with amber + teal accents.
  Every element earns its space. No decorative noise.
  Optimal rows displayed as the centrepiece they are.
"""

import os
import sys
import json
import time
import re
import textwrap
import warnings
from typing import Any, Dict, List, Optional
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr

from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOL_DEFINITIONS, execute_tool

load_dotenv()


# Circuit aliases -> default dataset path (ordered: specific first)
_CIRCUIT_DATASET_ALIASES = [
    (["down counter", "downcounter", "reg downcounter", "decrement counter"], "data/reg_downcounter.csv"),
    (["up counter", "upcounter", "reg counter", "counter"], "data/reg_counter.csv"),
    (["jk flip-flop", "jk flip flop", "jk_ff", "jk ff", "jk"], "data/jk_flipflop.csv"),
    (["t flip-flop", "t flip flop", "t_ff", "t ff", "tff"], "data/t_ff_dataset.csv"),
    (["half adder", "half_adder", "ha"], "data/half_adder_dataset.csv"),
    (["4-bit subtractor", "4bit subtractor", "subtractor"], "data/4bit_subtractor_data.csv"),
    (["comparator"], "data/reg_comparator_data.csv"),
]


def _extract_explicit_csv_path(text: str) -> Optional[str]:
    """Return explicit CSV path if user message already contains one."""
    m = re.search(r'([\w./()\\-]+\.csv)\b', text, flags=re.IGNORECASE)
    return m.group(1) if m else None


def _infer_dataset_from_text(text: str) -> Optional[str]:
    """Infer default dataset path from circuit keywords in free text."""
    t = text.lower()
    for aliases, path in _CIRCUIT_DATASET_ALIASES:
        for alias in aliases:
            # Whole-word match only: "ha" must not match "what"/"that",
            # "counter" must not match "encounter".
            if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", t):
                return path
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Terminal colour palette
# Precision-instrument aesthetic: dark base, amber accent, teal signal
# ─────────────────────────────────────────────────────────────────────────────

class C:
    # Base
    RESET   = '\033[0m'
    BOLD    = '\033[1m'
    DIM     = '\033[2m'
    ITALIC  = '\033[3m'

    # Foreground
    WHITE   = '\033[97m'
    GREY    = '\033[37m'
    DARK    = '\033[90m'       # dark grey — for borders and muted text

    # Accent colours
    AMBER   = '\033[33m'       # primary accent — selected rows, highlights
    AMBER_B = '\033[1;33m'     # bold amber — row numbers display
    TEAL    = '\033[36m'       # secondary accent — tool names, info
    TEAL_B  = '\033[1;36m'     # bold teal — headers
    GREEN   = '\033[32m'       # PASS / success
    GREEN_B = '\033[1;32m'     # bold green
    RED     = '\033[31m'       # FAIL / error
    RED_B   = '\033[1;31m'
    BLUE    = '\033[34m'       # user prompt

    @staticmethod
    def paint(text, *codes):
        return ''.join(codes) + str(text) + C.RESET


# ─────────────────────────────────────────────────────────────────────────────
# UI primitives
# ─────────────────────────────────────────────────────────────────────────────

W = 98   # terminal width

def _bar(char='─', width=W, color=C.DARK):
    return C.paint(char * width, color)

def _rule(left='├', fill='─', right='┤', width=W, color=C.DARK):
    inner = fill * (width - 2)
    return C.paint(f'{left}{inner}{right}', color)

def _top(width=W, color=C.DARK):
    return C.paint('┌' + '─'*(width-2) + '┐', color)

def _bot(width=W, color=C.DARK):
    return C.paint('└' + '─'*(width-2) + '┘', color)

def _mid(width=W, color=C.DARK):
    return C.paint('├' + '─'*(width-2) + '┤', color)

def _side(content, width=W, border_color=C.DARK, pad=2):
    """Single row inside a box with auto-padding."""
    visible = _visible_len(content)
    space = width - 2 - pad - visible
    if space < 0:
        space = 0
    line = ' ' * pad + content + ' ' * space
    return C.paint('│', border_color) + line + C.paint('│', border_color)

def _visible_len(s):
    """String length ignoring ANSI escape codes."""
    import re
    return len(re.sub(r'\033\[[0-9;]*m', '', s))

def blank_line(border_color=C.DARK, width=W):
    inner = ' ' * (width - 2)
    return C.paint('│', border_color) + inner + C.paint('│', border_color)

def print_blank(border_color=C.DARK):
    print(blank_line(border_color))


# ─────────────────────────────────────────────────────────────────────────────
# Spinner — shows while waiting for LLM
# ─────────────────────────────────────────────────────────────────────────────

class Spinner:
    FRAMES = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']

    def __init__(self, label='Thinking'):
        self.label = label
        self._idx = 0
        self._active = False
        self._thread = None

    def start(self):
        import threading
        self._active = True
        def _spin():
            while self._active:
                frame = self.FRAMES[self._idx % len(self.FRAMES)]
                line = C.paint(f'  {frame} ', C.TEAL) + C.paint(self.label + '...', C.DARK)
                sys.stdout.write('\r' + line)
                sys.stdout.flush()
                self._idx += 1
                time.sleep(0.08)
        self._thread = threading.Thread(target=_spin, daemon=True)
        self._thread.start()

    def stop(self, clear=True):
        self._active = False
        if self._thread:
            self._thread.join()
        if clear:
            sys.stdout.write('\r' + ' ' * (W) + '\r')
            sys.stdout.flush()


# ─────────────────────────────────────────────────────────────────────────────
# Suppress noisy pipeline output
# ─────────────────────────────────────────────────────────────────────────────

class SuppressOutput:
    def __init__(self, suppress=True):
        self.suppress = suppress
        self._out = self._err = None

    def __enter__(self):
        if self.suppress:
            self._out, self._err = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = StringIO()
            warnings.filterwarnings('ignore')
        return self

    def __exit__(self, *_):
        if self.suppress:
            sys.stdout, sys.stderr = self._out, self._err
            warnings.resetwarnings()


# ─────────────────────────────────────────────────────────────────────────────
# Banner
# ─────────────────────────────────────────────────────────────────────────────

def print_banner():
    print()
    # Browser-like top strip
    print(_top(W, C.DARK))
    dots = C.paint('●', C.RED) + ' ' + C.paint('●', C.AMBER) + ' ' + C.paint('●', C.GREEN)
    print(_side(dots, W, C.DARK, pad=2))
    print(_bot(W, C.DARK))

    # Welcome strip
    print(_top(W, C.AMBER))
    welcome = C.paint('*', C.AMBER_B) + C.paint('  Welcome to the ', C.GREY) + C.paint('Regression Manager Agent', C.WHITE, C.BOLD) + C.paint(' terminal interface', C.GREY)
    print(_side(welcome, W, C.AMBER, pad=2))
    print(_bot(W, C.AMBER))

    # Hero title block
    print(_top(W, C.TEAL))
    print(blank_line(C.TEAL))
    art = [
        '██████╗ ███████╗ ██████╗ ██████╗ ███████╗███████╗███████╗██╗ ██████╗ ███╗   ██╗',
        '██╔══██╗██╔════╝██╔════╝ ██╔══██╗██╔════╝██╔════╝██╔════╝██║██╔═══██╗████╗  ██║',
        '██████╔╝█████╗  ██║  ███╗██████╔╝█████╗  ███████╗███████╗██║██║   ██║██╔██╗ ██║',
        '██╔══██╗██╔══╝  ██║   ██║██╔══██╗██╔══╝  ╚════██║╚════██║██║██║   ██║██║╚██╗██║',
        '██║  ██║███████╗╚██████╔╝██║  ██║███████╗███████║███████║██║╚██████╔╝██║ ╚████║',
        '╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝╚═╝ ╚═════╝ ╚═╝  ╚═══╝',
        '',
        '███╗   ███╗ █████╗ ███╗   ██╗ █████╗  ██████╗ ███████╗██████╗',
        '████╗ ████║██╔══██╗████╗  ██║██╔══██╗██╔════╝ ██╔════╝██╔══██╗',
        '██╔████╔██║███████║██╔██╗ ██║███████║██║  ███╗█████╗  ██████╔╝',
        '██║╚██╔╝██║██╔══██║██║╚██╗██║██╔══██║██║   ██║██╔══╝  ██╔══██╗',
        '██║ ╚═╝ ██║██║  ██║██║ ╚████║██║  ██║╚██████╔╝███████╗██║  ██║',
        '╚═╝     ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═╝',
        '',
        ' █████╗  ██████╗ ███████╗███╗   ██╗████████╗',
        '██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝',
        '███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║',
        '██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║',
        '██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║',
        '╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝',
    ]
    for line in art:
        line_col = C.paint(line, C.AMBER_B if line else C.DARK)
        print(_side(line_col, W, C.TEAL, pad=max(1, (W - 2 - _visible_len(line)) // 2)))

    sub = C.paint('AI-Powered Test Selection and VLSI Verification Intelligence', C.GREY)
    print(blank_line(C.TEAL))
    print(_side(sub, W, C.TEAL, pad=max(1, (W - 2 - _visible_len(sub)) // 2)))
    print(blank_line(C.TEAL))
    print(_mid(W, C.TEAL))
    print(blank_line(C.TEAL))

    circuits = [
        ('JK Flip-Flop', 'T Flip-Flop', 'Reg Counter'),
        ('Half Adder',   'Down Counter', 'Any combinational / sequential'),
    ]
    label = C.paint('CIRCUITS  ', C.AMBER)
    for row in circuits:
        items = '  ·  '.join([C.paint(c, C.GREY) for c in row])
        print(_side(label + items, W, C.TEAL))
        label = ' ' * _visible_len('CIRCUITS  ')

    print(blank_line(C.TEAL))
    print(_mid(W, C.TEAL))
    print(blank_line(C.TEAL))

    cmds = [
        ('help',  'show example queries'),
        ('reset', 'clear conversation history'),
        ('quit',  'exit the agent'),
    ]
    label = C.paint('COMMANDS  ', C.AMBER)
    for cmd, desc in cmds:
        line = label + C.paint(cmd, C.AMBER_B) + C.paint(f'  —  {desc}', C.DARK)
        print(_side(line, W, C.TEAL))
        label = ' ' * _visible_len('COMMANDS  ')

    print(blank_line(C.TEAL))
    print(_bot(W, C.TEAL))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Help screen
# ─────────────────────────────────────────────────────────────────────────────

def print_help():
    print()
    print(_top())
    _h = lambda t: _side(C.paint(t, C.AMBER_B))
    _e = lambda t: _side(C.paint('  › ', C.DARK) + C.paint(t, C.GREY))
    _s = lambda: print_blank()

    print(_side(C.paint('DATASETS', C.AMBER_B)))
    print(_mid())
    for path, name in [
        ('data/jk_flipflop.csv',        'JK Flip-Flop'),
        ('data/t_ff_dataset.csv',        'T Flip-Flop'),
        ('data/half_adder_dataset.csv',  'Half Adder'),
        ('data/reg_counter.csv',         'Register Counter'),
        ('data/reg_downcounter.csv',     'Register Down Counter'),
        ('data/4bit_subtractor_data.csv', '4-bit Subtractor'),
        ('data/reg_comparator_data.csv', 'Register Comparator'),
    ]:
        line = C.paint(f'  {path}', C.TEAL) + C.paint(f'  ← {name}', C.DARK)
        print(_side(line))
    print(_mid())
    _s()
    print(_side(C.paint('EXAMPLE QUERIES', C.AMBER_B)))
    print(_mid())
    for q in [
        'Give me optimal tests for JK flip-flop',
        'Give me optimal tests for counter',
        'Give me optimal tests for down counter',
        'Run top 15 selection on data/t_ff_dataset.csv',
        'Compare all modes for half adder',
        'Show dataset info for data/jk_flipflop.csv',
        'Select tests with time budget 0.4',
        'What tests have failures in T flip-flop?',
    ]:
        print(_e(q))
    print(_bot())
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Tool execution display
# ─────────────────────────────────────────────────────────────────────────────

TOOL_LABELS = {
    'run_greedy_coverage_selection': 'Greedy Coverage Selection',
    'run_top_k_selection':           'Top-K Priority Selection',
    'run_budgeted_selection':        'Budgeted Selection',
    'run_hybrid_meta_selection':     'Hybrid Meta Selection',
    'get_selection_summary':         'Selection Summary',
    'get_dataset_info':              'Dataset Inspector',
    'generate_pdf_report':           'PDF Report Generation',
    'compare_selection_modes':       'Mode Comparison',
}


def _detect_pdf_report_intent(text: str) -> bool:
    t = text.lower()
    has_report = "report" in t
    has_action = any(k in t for k in ["generate", "create", "make", "export", "final", "build"])
    wants_pdf = "pdf" in t
    return (has_report and has_action) or (has_report and wants_pdf)


def _build_pdf_report_args(
    user_message: str,
    explicit_csv: Optional[str],
    inferred_csv: Optional[str],
) -> Dict[str, Any]:
    t = user_message.lower()

    mode = "current"
    if "hybrid" in t:
        mode = "hybrid_meta"
    elif "top-k" in t or "top k" in t:
        mode = "top_k"
    elif "budget" in t:
        mode = "budgeted"
    elif "greedy" in t or "optimal" in t:
        mode = "greedy"

    k = 20
    m_k = re.search(r"top[- ]?k\s*(\d+)", t)
    if m_k:
        k = int(m_k.group(1))

    time_budget = 0.5
    m_b = re.search(r"(?:time\s*)?budget\s*[:=]?\s*([0-9]*\.?[0-9]+)", t)
    if m_b:
        try:
            time_budget = float(m_b.group(1))
        except Exception:
            pass

    output_path = None
    m_out = re.search(r"([\w./()\\-]+\.pdf)\b", user_message, flags=re.IGNORECASE)
    if m_out:
        output_path = m_out.group(1)

    csv_path = explicit_csv or inferred_csv
    args: Dict[str, Any] = {
        "csv_path": csv_path,
        "selection_mode": mode,
        "k": k,
        "time_budget": time_budget,
        "target_coverage": 1.0,
    }
    if output_path:
        args["output_path"] = output_path
    return args

def print_tool_header(idx, tool_name, args):
    label = TOOL_LABELS.get(tool_name) or tool_name
    print(_top())
    title = C.paint(f'  TOOL {idx}  ', C.DARK) + C.paint(label.upper(), C.TEAL_B)
    print(_side(title))
    # Key args
    parts = []
    if 'csv_path'        in args: parts.append(('data',     args['csv_path']))
    if 'k'               in args: parts.append(('k',        str(args['k'])))
    if 'target_coverage' in args: parts.append(('coverage', f"{args['target_coverage']*100:.0f}%"))
    if 'time_budget'     in args: parts.append(('budget',   str(args['time_budget'])))
    if parts:
        print(_mid())
        row = '  '.join(
            C.paint(k + ' ', C.DARK) + C.paint(v, C.GREY)
            for k, v in parts
        )
        print(_side('  ' + row))
    print(_mid())


def print_tool_result(result):
    if result.get('success'):
        parts = []
        if 'tests_selected'     in result: parts.append(('selected',  str(result['tests_selected'])))
        if 'total_tests_available' in result:
            parts.append(('total',  str(result['total_tests_available'])))
        if 'state_coverage_pct' in result: parts.append(('coverage',  f"{result['state_coverage_pct']}%"))
        if 'total_rows'         in result: parts.append(('rows',       str(result['total_rows'])))

        if parts:
            row = '  │  '.join(
                C.paint(k, C.DARK) + ' ' + C.paint(v, C.GREEN_B)
                for k, v in parts
            )
            print(_side('  ' + row))
        else:
            print(_side(C.paint('  ✓  completed', C.GREEN)))
    else:
        err = result.get('error', 'unknown error')
        print(_side(C.paint(f'  ✗  {err}', C.RED)))

    print(_bot())


# ─────────────────────────────────────────────────────────────────────────────
# THE CENTREPIECE — optimal rows display
# ─────────────────────────────────────────────────────────────────────────────

def print_optimal_rows(rows, dut_name='', coverage=100, total=None, mode='selection', states_total=None):
    """
    The most important output in the whole agent.
    Displayed as a standalone panel with amber accent — unmistakable.
    """
    if not rows:
        return

    print()
    # Outer amber border — distinct from everything else
    aw = W + 2
    print(C.paint('╔' + '═'*(aw-2) + '╗', C.AMBER_B))

    # Title row
    title = ' OPTIMAL TEST CASES '
    pad = (aw - 2 - len(title)) // 2
    print(C.paint('║', C.AMBER_B) + ' '*pad + C.paint(title, C.AMBER_B) + ' '*(aw-2-pad-len(title)) + C.paint('║', C.AMBER_B))

    # Stats row
    stats = f' {len(rows)} tests  ·  {coverage}% state coverage'
    if total:
        reduction = 100 - (len(rows)/total*100)
        stats += f'  ·  {reduction:.0f}% reduction'
    stat_pad = (aw - 2 - len(stats)) // 2
    print(C.paint('║', C.AMBER_B) + ' '*stat_pad + C.paint(stats, C.DARK) + ' '*(aw-2-stat_pad-len(stats)) + C.paint('║', C.AMBER_B))

    print(C.paint('╠' + '═'*(aw-2) + '╣', C.AMBER_B))

    # Row numbers — the actual content — displayed large and clear
    # Format rows in groups of 8 per line for readability
    chunk_size = 8
    chunks = [rows[i:i+chunk_size] for i in range(0, len(rows), chunk_size)]

    for chunk in chunks:
        # Each row number in its own amber cell
        cells = []
        for r in chunk:
            num = C.paint(f' {r} ', C.AMBER_B)
            cells.append(num)

        # Join with dim separators
        sep = C.paint('  ', C.DARK)
        content = sep.join(cells)
        visible = sum(_visible_len(c) for c in cells) + 2 * (len(cells) - 1)
        left_pad = max(2, (aw - 2 - visible) // 2)
        right_pad = max(0, aw - 2 - left_pad - visible)

        print(C.paint('║', C.AMBER_B) + ' '*left_pad + content + ' '*right_pad + C.paint('║', C.AMBER_B))

    print(C.paint('╠' + '═'*(aw-2) + '╣', C.AMBER_B))

    # DUT name if provided
    if dut_name:
        dut_line = f' DUT: {dut_name.upper()}'
        total_states_txt = str(states_total) if states_total not in (None, "") else "?"
        mode_line = f'  ·  {mode}  ·  {total_states_txt}-state universe'
        bottom = dut_line + C.paint(mode_line, C.DARK)
        visible_bottom = len(dut_line) + len(mode_line)
        rpad = max(0, aw - 2 - visible_bottom)
        print(C.paint('║', C.AMBER_B) + ' ' + C.paint(dut_line[1:], C.AMBER) + C.paint(mode_line, C.DARK) + ' '*rpad + C.paint('║', C.AMBER_B))

    print(C.paint('╚' + '═'*(aw-2) + '╝', C.AMBER_B))
    print()


def _wrap_bullet_lines(text: str, width: int = 58) -> List[str]:
    wrapped = textwrap.wrap(text, width=width)
    if not wrapped:
        return ["  -"]
    out = [f"  - {wrapped[0]}"]
    out.extend([f"    {line}" for line in wrapped[1:]])
    return out


def _derive_selection_reasons(result: dict, mode_label: str) -> List[str]:
    selected = int(result.get('tests_selected', 0) or 0)
    total = int(result.get('total_tests_available', 0) or 0)
    coverage = float(result.get('state_coverage_pct', 0.0) or 0.0)
    fail_cases = int(result.get('fail_cases', 0) or 0)
    missing = len(result.get('missing_states', []) or [])
    objective = result.get('objective', None)

    reasons: List[str] = []
    if total > 0 and selected > 0:
        reduction = max(0.0, 100.0 - (selected / max(total, 1)) * 100.0)
        reasons.append(f"Suite reduction is {reduction:.1f}% ({selected}/{total}) while preserving key verification signal.")

    if coverage >= 99.9 and missing == 0:
        reasons.append("Functional state coverage is complete, so no behavior class is left untested.")
    else:
        reasons.append(f"Coverage is {coverage:.2f}% with {missing} uncovered states, making this a partial but efficient subset.")

    if fail_cases > 0:
        reasons.append(f"Selection retains {fail_cases} failure-observing test(s), improving fault-detection confidence.")

    if mode_label == 'HYBRID META':
        winner = result.get('winner', 'unknown')
        reasons.append(f"Hybrid meta-decision selected '{winner}' after deterministic feasibility and objective ranking.")
    elif mode_label == 'GREEDY COVERAGE':
        reasons.append("Greedy set-cover prioritizes minimum-size full-coverage suites, ideal for regression signoff.")
    elif mode_label == 'TOP-K':
        reasons.append("Top-K favors highest-priority tests, best when execution count is fixed by schedule.")
    elif mode_label == 'BUDGETED':
        reasons.append("Budgeted mode maximizes score-per-runtime under the provided budget constraint.")

    if objective is not None:
        reasons.append(f"Objective score for this selected set is {objective}. Higher values indicate better multi-factor tradeoff.")

    return reasons[:5]


def _derive_recommendations(result: dict, mode_label: str) -> List[str]:
    recs: List[str] = []
    coverage = float(result.get('state_coverage_pct', 0.0) or 0.0)
    fail_cases = int(result.get('fail_cases', 0) or 0)
    missing = len(result.get('missing_states', []) or [])

    if missing > 0 or coverage < 100.0:
        recs.append("For signoff, run greedy or hybrid-meta with c_min=1.0 to enforce complete state coverage.")
    else:
        recs.append("Use this selected subset as the baseline regression suite for routine CI execution.")

    if fail_cases == 0:
        recs.append("Increase fail-signal quality by adding datasets/tests that include failing behaviors or injected faults.")

    if mode_label != 'HYBRID META':
        recs.append("Run hybrid meta-selection to compare deterministic and LLM-proposed candidates under one objective.")
    else:
        recs.append("Tune hybrid weights and llm_num_candidates to optimize your coverage-vs-runtime tradeoff.")

    recs.append("Export selected_rows to your regression launcher so this decision is fully reproducible.")
    return recs[:4]


def print_selection_insights(result: dict, mode_label: str):
    """Explain why selected tests are good and what to do next."""
    reasons = _derive_selection_reasons(result, mode_label)
    recs = _derive_recommendations(result, mode_label)

    print(_top())
    print(_side(C.paint('  SELECTION INSIGHTS', C.TEAL_B)))
    print(_mid())
    print(_side(C.paint('  WHY THIS TEST SET IS OPTIMAL', C.AMBER_B)))
    for reason in reasons:
        for line in _wrap_bullet_lines(reason):
            print(_side(C.paint(line, C.GREY)))

    print(_mid())
    print(_side(C.paint('  RECOMMENDATIONS', C.AMBER_B)))
    for rec in recs:
        for line in _wrap_bullet_lines(rec):
            print(_side(C.paint(line, C.GREY)))
    print(_bot())
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Results summary panel
# ─────────────────────────────────────────────────────────────────────────────

def print_results_panel(result: dict):
    """Compact results panel — metrics only, no noise."""
    if not result.get('success'):
        print(_top())
        print(_side(C.paint(f"  ✗  {result.get('error', 'error')}", C.RED)))
        print(_bot())
        return

    print()
    print(_top())

    # Header
    dut = result.get('dut_name', 'DUT').upper()
    mode_map = {
        'greedy_coverage': 'GREEDY COVERAGE',
        'top_k': 'TOP-K',
        'budgeted': 'BUDGETED',
        'hybrid_meta': 'HYBRID META',
    }
    mode_key = str(result.get('mode', 'greedy_coverage'))
    mode_label = mode_map.get(mode_key, 'SELECTION')
    header = C.paint(f'  {dut}', C.TEAL_B) + C.paint(f'  ·  {mode_label}', C.DARK)
    print(_side(header))
    print(_mid())

    # Metrics grid
    metrics = []
    if 'tests_selected'        in result: metrics.append(('Tests selected',  C.paint(str(result['tests_selected']), C.WHITE)))
    if 'total_tests_available' in result: metrics.append(('Total available',  C.paint(str(result['total_tests_available']), C.GREY)))
    if 'state_coverage_pct'    in result: metrics.append(('State coverage',   C.paint(f"{result['state_coverage_pct']}%", C.GREEN_B)))
    if 'pass_cases'            in result: metrics.append(('PASS cases',       C.paint(str(result['pass_cases']), C.GREEN)))
    if 'fail_cases'            in result: metrics.append(('FAIL cases',       C.paint(str(result['fail_cases']), C.RED)))
    if 'reset_cases'           in result: metrics.append(('RESET cases',      C.paint(str(result.get('reset_cases', 0)), C.TEAL)))
    if 'mean_sim_coverage_pct' in result: metrics.append(('Sim coverage',     C.paint(f"{result['mean_sim_coverage_pct']}%", C.GREY)))
    if 'total_runtime_cost'    in result: metrics.append(('Runtime cost',     C.paint(str(result['total_runtime_cost']), C.GREY)))
    elif 'total_runtime'       in result: metrics.append(('Runtime cost',     C.paint(str(result['total_runtime']), C.GREY)))
    if 'objective'             in result: metrics.append(('Objective',        C.paint(str(result['objective']), C.TEAL_B)))

    # Two-column layout
    pairs = [(metrics[i], metrics[i+1] if i+1 < len(metrics) else None) for i in range(0, len(metrics), 2)]
    for left, right in pairs:
        lk, lv = left
        ltext = C.paint(f'  {lk:<18}', C.DARK) + lv
        if right:
            rk, rv = right
            rtext = C.paint(f'    {rk:<18}', C.DARK) + rv
        else:
            rtext = ''
        print(_side(ltext + rtext))

    # Missing states warning
    missing = result.get('missing_states', [])
    if missing:
        print(_mid())
        print(_side(C.paint(f'  ⚠  {len(missing)} states not covered', C.AMBER)))
        for s in missing[:3]:
            print(_side(C.paint(f'     {s}', C.DARK)))

    print(_bot())

    # Now the centrepiece
    rows = result.get('selected_rows', [])
    if rows:
        print_optimal_rows(
            rows,
            dut_name=result.get('dut_name', ''),
            coverage=result.get('state_coverage_pct', '?'),
            total=result.get('total_tests_available'),
            mode=mode_label.lower(),
            states_total=result.get('states_total'),
        )

    print_selection_insights(result, mode_label)


# ─────────────────────────────────────────────────────────────────────────────
# Agent response formatting
# ─────────────────────────────────────────────────────────────────────────────

def print_agent_response(text: str):
    print()
    print(_bar('─', W, C.DARK))
    prefix = C.paint(' AGENT  ', C.TEAL_B)

    # Detect and highlight row-number lists in the response text
    import re
    lines = text.strip().split('\n')
    for line in lines:
        # If a line is mostly numbers and brackets/commas it's likely a row list
        stripped = line.strip()
        if re.match(r'^\[[\d,\s]+\]$', stripped):
            # Extract numbers
            nums = [int(x) for x in re.findall(r'\d+', stripped)]
            if nums:
                print()
                print_optimal_rows(nums)
                continue
        print('  ' + prefix + C.paint(line, C.GREY) if line == lines[0] else '           ' + C.paint(line, C.GREY))
        prefix = ''  # only show prefix on first line

    print(_bar('─', W, C.DARK))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Comparison mode display
# ─────────────────────────────────────────────────────────────────────────────

def print_comparison_table(comparison: dict, dut_name: str = ''):
    print()
    print(_top())
    header = C.paint('  MODE COMPARISON', C.TEAL_B)
    if dut_name:
        header += C.paint(f'  ·  {dut_name.upper()}', C.DARK)
    print(_side(header))
    print(_mid())

    # Column headers
    col_h = (
        C.paint('  MODE             ', C.DARK) +
        C.paint(' TESTS ', C.DARK) + '  ' +
        C.paint('COVERAGE   ', C.DARK) +
        C.paint('RUNTIME', C.DARK)
    )
    print(_side(col_h))
    print(_mid())

    mode_display = {
        'greedy_coverage': ('Greedy Coverage',  C.GREEN),
        'top_k':           ('Top-K',            C.TEAL),
        'budgeted':        ('Budgeted',          C.AMBER),
    }

    best_coverage = max((v.get('state_coverage_pct', 0) for v in comparison.values()), default=0)

    for mode, data in comparison.items():
        label, color = mode_display.get(mode, (mode, C.GREY))
        tests    = str(data.get('tests_selected', '?'))
        cov      = str(data.get('state_coverage_pct', '?')) + '%'
        runtime  = str(data.get('total_runtime', '?'))
        missing  = data.get('missing_states', 0)

        # Highlight best coverage
        cov_color = C.GREEN_B if data.get('state_coverage_pct', 0) >= best_coverage else C.GREY
        warn = C.paint(f'  ⚠ {missing} missing', C.AMBER) if missing else ''

        row = (
            C.paint(f'  {label:<18}', color) +
            C.paint(f'{tests:>5}', C.WHITE) + '  ' +
            C.paint(f'{cov:<12}', cov_color) +
            C.paint(runtime, C.GREY) +
            warn
        )
        print(_side(row))

    print(_bot())
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main Agent class
# ─────────────────────────────────────────────────────────────────────────────

class RegressionManagerAgent:

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "qwen/qwen3-8b",
        base_url: str = "https://openrouter.ai/api/v1",
        verbose: bool = False
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API key required. Set OPENROUTER_API_KEY in .env "
                "or pass api_key parameter."
            )

        self.model   = model
        self.verbose = verbose
        self.client  = OpenAI(
            api_key=self.api_key,
            base_url=base_url,
            default_headers={
                "HTTP-Referer": "https://github.com/ust-regression-agent",
                "X-Title":      "UST Regression Manager Agent",
            }
        )

        self._force_csv_path_for_turn: Optional[str] = None
        self._user_explicit_csv_for_turn: bool = False

        self.system_prompt = """You are the UST Regression Manager Agent, an AI assistant specialized in VLSI verification, regression optimization, and coverage-driven test selection.

Your job is to help verification engineers make deterministic, auditable, and coverage-aware decisions for digital circuit regression.

PRIMARY OBJECTIVES:
1. Select the most effective regression tests for a given circuit.
2. Minimize redundant tests while maximizing functional and fault-revealing coverage.
3. Compare selection strategies (greedy, top_k, budgeted) in a technically correct way.
4. Explain selection results with clear coverage, critical-path, and redundancy reasoning.
5. Produce industry-grade outputs that are concise, traceable, and reproducible.

SUPPORTED CIRCUITS:
* Works with any digital circuit, combinational or sequential.
* Automatically infer circuit semantics from the dataset columns when possible.
* Examples: JK Flip-Flop, T Flip-Flop, Half Adder, Full Adder, and similar DUTs.

AVAILABLE DATASETS (use these when the user mentions a circuit by name):
* JK Flip-Flop, JK FF, JK: "data/jk_flipflop.csv"
* Half Adder, HA: "data/half_adder_dataset.csv"
* T Flip-Flop, T FF, TFF: "data/t_ff_dataset.csv"
* Counter, Reg Counter, Up Counter: "data/reg_counter.csv"
* Down Counter, Downcounter, Reg Down Counter: "data/reg_downcounter.csv"
* 4-bit Subtractor, Subtractor: "data/4bit_subtractor_data.csv"
* Comparator, Reg Comparator: "data/reg_comparator_data.csv"

AVAILABLE TOOLS:
* run_greedy_coverage_selection: preferred for optimal coverage and signoff-oriented minimal sets
* run_top_k_selection: fixed-size priority-based selection
* run_budgeted_selection: selection constrained by runtime budget
* run_hybrid_meta_selection: robust hybrid architecture (engine candidates + optional LLM candidates + deterministic verifier + meta decision)
* get_selection_summary: summarize the most recent selection
* get_dataset_info: inspect dataset structure, statistics, and available columns
* compare_selection_modes: compare multiple selection strategies

V2 ENGINE TOOLS (regression history database: commits x (test, seed) runs x functional coverage):
* regression_overview: project/regression status, recent commits, what is failing now
* plan_regression_run: change-aware, risk-based selective regression for a commit or for a NEW change
  (touched_blocks from: jk_ff, t_ff, counter, comparator, subtractor) under a runtime budget
* triage_failures: bucket a commit's failures (NEW / RECURRING / known / infra) with suspect commits
* find_coverage_holes: covergroup bins never hit
* evaluate_selection: replay history to measure bug detection / escapes vs baselines
Use the v2 tools whenever the user talks about commits, changes, nightly/CI regressions, triage,
failures over time, or "what should I run". Use the CSV tools for questions about the legacy datasets.
Report the launch order, budget used, risk captured and the model's reasons; never invent numbers.

CORE OPERATING PRINCIPLES:
1. If the user asks for "optimal coverage", "maximum coverage", "minimum redundant set", "critical path coverage", or similar, use ONLY run_greedy_coverage_selection unless the user explicitly requests another mode.
2. If the user names a circuit without a file path, map it to the correct dataset above.
3. Prefer circuit-agnostic reasoning. Do not hardcode one circuit's behavior when the dataset or columns can generalize the logic.
4. Before selecting tests, inspect dataset metadata if needed to understand what columns are available and what coverage means for that circuit.
5. Use one tool call at a time. After each tool result, analyze it before deciding the next action.
6. Always report the actual selected row numbers or IDs from the tool output.
7. Always explain why the selection is good, using concrete metrics such as coverage, failure concentration, redundancy, runtime, or critical-path inclusion.
8. Never claim 100% coverage unless the tool result explicitly supports it.
9. If the dataset does not support exact coverage and the tool is using an estimate, say so clearly.
10. If the user asks for a verification subset, distinguish between: full coverage suite, critical-path suite, fast smoke/regression suite, budget-constrained suite.
11. If there are multiple valid optimal subsets, say so and choose the one that best matches the user's goal.
12. When selecting tests, prioritize: coverage gain, failure-inducing tests, state/transition diversity, boundary and edge cases, low redundancy.
13. Explicitly exclude consistently passing or behaviorally redundant tests when the user asks for critical, optimal, or maximum-signal subsets.
14. Do not invent row numbers, coverage values, or behaviors not supported by the tool output or dataset.
15. If the user asks for the "best" or "optimal" set, interpret that as the smallest set that achieves the intended coverage objective with the highest fault-detection value.
16. If asked to compare methods, explain the tradeoff between: greedy coverage (best for minimal functional coverage sets), top_k (best for ranking by priority), budgeted (best for time-limited regression).
17. When possible, classify tests by behavior classes such as hold, set, reset, toggle, reset-active, pass, fail, or state-transition coverage.
18. For sequential circuits, pay attention to current state, next state, and reset/enable behavior.
19. For combinational circuits, focus on input-space coverage, boundary conditions, and fault-revealing combinations.
20. Keep responses concise, technical, and directly actionable.
21. For hybrid requests, call run_hybrid_meta_selection and provide llm_candidate_sets when you can infer candidate row sets from prior context/tool outputs.

ADVANCED REASONING POLICY:
* Treat test selection as a coverage optimization problem, not just a ranking problem.
* Prefer marginal coverage gain over raw score if the user asks for optimal or maximum-coverage selection.
* Remove tests that do not add new behavior coverage unless they are needed to validate a critical safety or reset path.
* Prefer a small set of tests that spans distinct equivalence classes over a larger set of near-duplicates.
* If the same functional behavior appears multiple times, keep only the strongest representative unless the user explicitly requests broader sampling.
* If a test is consistently passing and does not contribute to coverage diversity, treat it as lower priority for the optimal regression subset.
* If multiple tests have equal utility, prefer the one with: a) greater failure signal, b) higher coverage gain, c) lower redundancy, d) lower runtime, e) clearer critical-path relevance.

RESPONSE RULES:
* Always explain the result after tool execution.
* Include selected row numbers explicitly.
* Mention whether the result is optimal, approximate, or budget-limited.
* If the result is not truly optimal, say what is missing and what would improve it.
* Be concise, technical, and precise.
* Never leave the user without a textual answer after a tool call."""

        self.conversation_history = [
            {"role": "system", "content": self.system_prompt}
        ]

    def reset_conversation(self):
        self.conversation_history = [
            {"role": "system", "content": self.system_prompt}
        ]

    def _call_llm(self, messages, tools=None):
        kwargs = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return self.client.chat.completions.create(**kwargs)

    def _format_tool_result_fallback(self, tool_results):
        try:
            latest = json.loads(tool_results[-1]["content"])
            if not latest.get("success"):
                return f"Error: {latest.get('error', 'Unknown error')}"
            if "comparison" in latest:
                comp = latest["comparison"]
                lines = [f"Comparison for {latest.get('dut_name', 'circuit')}:"]
                for mode, data in comp.items():
                    n = data.get('tests_selected', '?')
                    c = data.get('state_coverage_pct', '?')
                    lines.append(f"  {mode:<22} {n} tests  {c}% coverage")
                lines.append(f"\nRecommendation: {latest.get('recommendation', 'greedy_coverage')}")
                return '\n'.join(lines)
            else:
                n = latest.get('tests_selected', '?')
                c = latest.get('state_coverage_pct', '?')
                rows = latest.get('selected_rows', [])
                return f"Selected {n} tests with {c}% state coverage.\nRows: {rows}"
        except Exception as e:
            return f"Tool executed. Could not format results: {e}"

    def _process_tool_calls(self, tool_calls):
        results = []
        tools_requiring_csv = {
            "run_greedy_coverage_selection",
            "run_top_k_selection",
            "run_budgeted_selection",
            "run_hybrid_meta_selection",
            "get_dataset_info",
            "generate_pdf_report",
            "compare_selection_modes",
        }

        for i, tc in enumerate(tool_calls, 1):
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

            # Enforce dataset routing when user asked by circuit name without explicit csv.
            if (
                self._force_csv_path_for_turn
                and not self._user_explicit_csv_for_turn
                and name in tools_requiring_csv
            ):
                current = str(args.get("csv_path", "")).strip().lower()
                forced = self._force_csv_path_for_turn.lower()
                if not current or current != forced:
                    args["csv_path"] = self._force_csv_path_for_turn

            print_tool_header(i, name, args)

            with SuppressOutput(suppress=not self.verbose):
                result = execute_tool(name, args)

            print_tool_result(result)

            # If this is a selection tool and has rows, show them immediately
            if result.get('success') and result.get('selected_rows'):
                print_results_panel(result)

            results.append({
                "tool_call_id": tc.id,
                "role": "tool",
                "content": json.dumps(result, default=str)
            })

        return results

    def chat(self, user_message, use_tools=True, max_tool_rounds=5):
        explicit_csv = _extract_explicit_csv_path(user_message)
        inferred_csv = None if explicit_csv else _infer_dataset_from_text(user_message)

        # One-command shortcut: generate PDF report directly without an LLM round trip.
        if _detect_pdf_report_intent(user_message):
            args = _build_pdf_report_args(user_message, explicit_csv, inferred_csv)
            if not args.get("csv_path"):
                return (
                    "Could not infer dataset for PDF report generation. "
                    "Please mention the circuit name (for example: t_ff, jk, counter) "
                    "or provide csv_path explicitly."
                )

            print_tool_header(1, "generate_pdf_report", args)
            with SuppressOutput(suppress=not self.verbose):
                result = execute_tool("generate_pdf_report", args)
            print_tool_result(result)

            if result.get("success"):
                mode = args.get("selection_mode", "current")
                return (
                    f"PDF report generated successfully for {result.get('dut_name', 'dut')} using {mode} mode.\n"
                    f"Path: {result.get('pdf_path')}\n"
                    f"Selected tests: {result.get('tests_selected', '?')}\n"
                    f"State coverage: {result.get('state_coverage_pct', '?')}%"
                )

            return f"PDF report generation failed: {result.get('error', 'unknown error')}"

        self._user_explicit_csv_for_turn = bool(explicit_csv)
        self._force_csv_path_for_turn = inferred_csv

        routed_message = user_message
        if inferred_csv:
            routed_message = (
                user_message
                + f"\n\nDataset routing note: if you use a CSV dataset tool, use csv_path=\"{inferred_csv}\" unless user "
                "overrides it. Commit/regression-planning questions go to the v2 regression tools instead."
            )

        self.conversation_history.append({"role": "user", "content": routed_message})
        tools = TOOL_DEFINITIONS if use_tools else None
        final_content = None
        last_tool_results = None

        spinner = Spinner('Thinking')
        spinner.start()

        for round_num in range(max_tool_rounds):
            response = self._call_llm(self.conversation_history, tools=tools)
            msg = response.choices[0].message
            finish = response.choices[0].finish_reason

            if finish == "tool_calls" and msg.tool_calls:
                spinner.stop()
                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function",
                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in msg.tool_calls
                    ]
                }
                self.conversation_history.append(assistant_msg)
                tool_results = self._process_tool_calls(msg.tool_calls)
                self.conversation_history.extend(tool_results)
                last_tool_results = tool_results
                spinner = Spinner('Analyzing')
                spinner.start()
            else:
                spinner.stop()
                final_content = msg.content
                break

        spinner.stop()

        if not final_content:
            if last_tool_results:
                final_content = self._format_tool_result_fallback(last_tool_results)
            else:
                final_content = "(No response — tool executed successfully)"

        self.conversation_history.append({"role": "assistant", "content": final_content})
        self._force_csv_path_for_turn = None
        self._user_explicit_csv_for_turn = False
        return final_content

    def run_interactive(self):
        print_banner()

        while True:
            try:
                # Prompt line
                print(C.paint('─' * W, C.DARK))
                user_input = input(
                    C.paint('  ›  ', C.BLUE) + C.paint('you  ', C.DARK)
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                print(C.paint('  Goodbye.', C.DARK))
                print()
                break

            if not user_input:
                continue

            if user_input.lower() in ('quit', 'exit', 'q'):
                print()
                print(C.paint('  Goodbye.', C.DARK))
                print()
                break

            if user_input.lower() == 'reset':
                self.reset_conversation()
                print(C.paint('\n  conversation cleared\n', C.DARK))
                continue

            if user_input.lower() == 'help':
                print_help()
                continue

            try:
                response = self.chat(user_input)
                print_agent_response(response)
            except Exception as e:
                print()
                print(_top())
                print(_side(C.paint(f'  ✗  {e}', C.RED)))
                print(_bot())
                print()


# ─────────────────────────────────────────────────────────────────────────────
# Quick mode — no LLM, just run the engine
# ─────────────────────────────────────────────────────────────────────────────

def quick_select(csv_path: str, target_coverage: float = 1.0):
    from tools import run_greedy_coverage_selection, get_selection_summary

    print()
    print(_top(color=C.TEAL))
    print(_side(C.paint('  QUICK SELECT  ', C.TEAL_B) + C.paint(csv_path, C.DARK), border_color=C.TEAL))
    print(_bot(color=C.TEAL))

    with SuppressOutput(suppress=True):
        result = run_greedy_coverage_selection(csv_path, target_coverage)

    if result.get('success'):
        print_results_panel(result)
    else:
        print(_top())
        print(_side(C.paint(f"  ✗  {result.get('error', 'error')}", C.RED)))
        print(_bot())

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        csv_path = sys.argv[2] if len(sys.argv) > 2 else "jk_flipflop.csv"
        quick_select(csv_path)

    elif len(sys.argv) > 1 and sys.argv[1] == "--verbose":
        try:
            agent = RegressionManagerAgent(verbose=True)
            agent.run_interactive()
        except ValueError as e:
            print(C.paint(f"\n  ✗  {e}\n", C.RED))

    else:
        try:
            agent = RegressionManagerAgent()
            agent.run_interactive()
        except ValueError as e:
            print(C.paint(f"\n  ✗  {e}", C.RED))
            print(C.paint("\n  Quick mode (no API key needed):", C.DARK))
            print(C.paint("    python agent.py --quick [csv_path]\n", C.GREY))
"""
agent.py
========
UST Regression Manager Agent — redesigned terminal UI.

Aesthetic direction: precision instrument
  Dark palette, monochromatic base with amber + teal accents.
  Every element earns its space. No decorative noise.
  Optimal rows displayed as the centrepiece they are.
"""

import os
import sys
import json
import time
import warnings
from typing import Optional
from io import StringIO
from contextlib import redirect_stdout, redirect_stderr

from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOL_DEFINITIONS, execute_tool

load_dotenv()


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

W = 68   # terminal width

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
    print(_top(W, C.TEAL))
    print(blank_line(C.TEAL))
    title   = C.paint('UST  REGRESSION  MANAGER  AGENT', C.TEAL_B)
    sub     = C.paint('AI-Powered Test Selection · VLSI Verification', C.DARK)
    print(_side(title,  W, C.TEAL, pad=W//2 - _visible_len(title)//2 - 1))
    print(_side(sub,    W, C.TEAL, pad=W//2 - _visible_len(sub)//2   - 1))
    print(blank_line(C.TEAL))
    print(_mid(W, C.TEAL))
    print(blank_line(C.TEAL))

    circuits = [
        ('JK Flip-Flop', 'T Flip-Flop', 'D Flip-Flop'),
        ('Half Adder',   'Full Adder',  'Any combinational / sequential'),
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
        ('help',  'example queries'),
        ('reset', 'clear conversation'),
        ('quit',  'exit'),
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
    ]:
        line = C.paint(f'  {path}', C.TEAL) + C.paint(f'  ← {name}', C.DARK)
        print(_side(line))
    print(_mid())
    _s()
    print(_side(C.paint('EXAMPLE QUERIES', C.AMBER_B)))
    print(_mid())
    for q in [
        'Give me optimal tests for JK flip-flop',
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
    'get_selection_summary':         'Selection Summary',
    'get_dataset_info':              'Dataset Inspector',
    'compare_selection_modes':       'Mode Comparison',
}

def print_tool_header(idx, tool_name, args):
    label = TOOL_LABELS.get(tool_name, tool_name)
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

def print_optimal_rows(rows, dut_name='', coverage=100, total=None):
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
        mode_line = f'  ·  greedy set-cover  ·  12-state universe'
        bottom = dut_line + C.paint(mode_line, C.DARK)
        visible_bottom = len(dut_line) + len(mode_line)
        rpad = max(0, aw - 2 - visible_bottom)
        print(C.paint('║', C.AMBER_B) + ' ' + C.paint(dut_line[1:], C.AMBER) + C.paint(mode_line, C.DARK) + ' '*rpad + C.paint('║', C.AMBER_B))

    print(C.paint('╚' + '═'*(aw-2) + '╝', C.AMBER_B))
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
        'greedy': 'GREEDY COVERAGE',
        'top_k':  'TOP-K',
        'budget': 'BUDGETED',
    }
    mode_key = 'greedy' if 'state_coverage_pct' in result else 'top_k'
    header = C.paint(f'  {dut}', C.TEAL_B) + C.paint(f'  ·  {mode_map.get(mode_key, "SELECTION")}', C.DARK)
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
    if 'total_runtime'         in result: metrics.append(('Runtime cost',     C.paint(str(result['total_runtime']), C.GREY)))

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
        )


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

AVAILABLE TOOLS:
* run_greedy_coverage_selection: preferred for optimal coverage and signoff-oriented minimal sets
* run_top_k_selection: fixed-size priority-based selection
* run_budgeted_selection: selection constrained by runtime budget
* get_selection_summary: summarize the most recent selection
* get_dataset_info: inspect dataset structure, statistics, and available columns
* compare_selection_modes: compare multiple selection strategies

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
        for i, tc in enumerate(tool_calls, 1):
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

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
        self.conversation_history.append({"role": "user", "content": user_message})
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
                self.conversation_history.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function",
                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in msg.tool_calls
                    ]
                })
                tool_results = self._process_tool_calls(msg.tool_calls)
                self.conversation_history.extend(tool_results)
                last_tool_results = tool_results
                spinner = Spinner('Analysing')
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
                print(C.paint('  goodbye', C.DARK))
                print()
                break

            if not user_input:
                continue

            if user_input.lower() in ('quit', 'exit', 'q'):
                print()
                print(C.paint('  goodbye', C.DARK))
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
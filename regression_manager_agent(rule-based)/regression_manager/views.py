"""Rich terminal views for regression_manager results, built on regression_manager.ui."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd

from . import ui
from .ui import (BLUE, CYAN, DIM, GREEN, GREY, MAGENTA, ORANGE, RED, VIOLET, WHITE, YELLOW,
                 bar, block_chip, chip, clip, gauge, paint, pad, panel, ramp, sparkline, table, vlen)

STRATEGY_LABEL = {"regression_manager": "★ Regression Manager", "coverage_only": "coverage-only (v1)", "history_only": "history-only",
                  "random": "random", "full": "full regression"}


def _fmt_s(s: float) -> str:
    s = float(s)
    if s >= 3600:
        return f"{s / 3600:.1f}h"
    if s >= 60:
        return f"{s / 60:.1f}m"
    return f"{s:.0f}s"


def _pct(v: float, d: int = 0) -> str:
    return f"{100 * v:.{d}f}%"


def _kv(pairs: Sequence[tuple], kw: int = 14) -> List[str]:
    return [f"{paint(pad(k, kw), GREY)} {v}" for k, v in pairs]


# ── generate ────────────────────────────────────────────────────────────────

def view_generate(stats: dict) -> List[str]:
    body = _kv([
        ("database", paint(stats["db"], WHITE)),
        ("runs", paint(f"{stats['runs']:,}", WHITE, bold=True)),
        ("RTL failures", paint(f"{stats['fail_runs']:,}", RED, bold=True)
         + paint(f"   ({stats['fail_runs'] / stats['runs']:.1%} of runs)", GREY)),
        ("infra errors", paint(f"{stats['error_runs']:,}", YELLOW, bold=True)),
        ("bugs", f"{paint(str(stats['introduced']), ORANGE, bold=True)} introduced  ·  "
                 f"{paint(str(stats['fixed']), GREEN, bold=True)} fixed"),
        ("live at head", ", ".join(stats["active_bugs_at_head"]) or paint("none — tree is clean", GREEN)),
    ])
    return panel("HISTORY GENERATED", body, GREEN, icon="✔")


# ── overview ────────────────────────────────────────────────────────────────

def view_overview(db, window: int = 0) -> List[str]:
    commits, runs, tests = db.commits(), db.runs(), db.tests()
    w = ui.width()
    per = runs.groupby("commit_idx").status.value_counts().unstack(fill_value=0)
    for c in ("PASS", "FAIL", "ERROR"):
        if c not in per:
            per[c] = 0
    window = window or min(len(per), w - 22)
    recent = per.tail(window)
    head_idx = int(per.index.max())
    head = runs[runs.commit_idx == head_idx]
    n_cand = int(sum(len(s) for s in tests.seeds))

    # heat strip: one cell per commit
    def cell(r):
        f, e = r["FAIL"], r["ERROR"]
        if f:
            return paint("█", ramp(1 - min(f / 12, 1), (RED, ORANGE, YELLOW)))
        if e:
            return paint("▆", (120, 110, 60))
        return paint("█", (40, 150, 90))
    strip = "".join(cell(r) for _, r in recent.iterrows())
    touched = commits.set_index("idx").loc[recent.index, "touched"]
    marks = "".join(paint("▴", ui.BLOCK_COLORS.get(t[0], GREY)) if t else paint("·", DIM) for t in touched)
    spark = sparkline(list(recent["FAIL"]), lambda v: ramp(1 - min(v / 12, 1), (RED, ORANGE, YELLOW)))
    lo, hi = int(recent.index.min()), head_idx
    lbl = paint(f"#{lo}", DIM) + " " * max(window - len(f"#{lo}") - len(f"#{hi}"), 1) + paint(f"#{hi}", DIM)

    head_fail = int((head.status == "FAIL").sum())
    head_state = chip("GREEN", GREEN) if head_fail == 0 else chip(f"{head_fail} FAILING", RED)
    stats = ui.fit_columns([
        _kv([("commits", paint(str(len(commits)), WHITE, bold=True)),
             ("tests", paint(f"{len(tests)}", WHITE, bold=True) + paint(f"  ({n_cand} test×seed runs)", GREY))], 10),
        _kv([("full run", paint(_fmt_s(head.runtime_s.sum()), WHITE, bold=True) + paint(" per commit", GREY)),
             ("head", f"#{head_idx}  {head_state}")], 10),
        _kv([("fail rate", paint(f"{(runs.status == 'FAIL').mean():.1%}", ORANGE, bold=True) + paint(" of runs", GREY)),
             ("red commits", paint(f"{int((per.FAIL > 0).sum())}/{len(per)}", RED, bold=True))], 12),
    ], w - 4)
    legend = (paint("█", (40, 150, 90)) + paint(" clean  ", GREY) + paint("█", YELLOW) + paint("█", ORANGE)
              + paint("█", RED) + paint(" failing runs  ", GREY) + paint("▆", (120, 110, 60)) + paint(" infra only  ", GREY)
              + paint("▴", GREY) + paint(" RTL change (block colour)", GREY))
    body = stats + ["",
                    paint(pad("commit health", 15), GREY) + strip,
                    paint(pad("RTL changes", 15), GREY) + marks,
                    paint(pad("failing runs", 15), GREY) + spark,
                    " " * 15 + lbl,
                    " " * 15 + legend]
    return panel("PROJECT HEALTH", body, CYAN, subtitle=f"last {window} commits", icon="◈")


def view_blocks(db, last: int = 0) -> List[str]:
    commits, runs, tests = db.commits(), db.runs(), db.tests()
    narrow = ui.width() < 116
    bw = 8 if narrow else 12
    last = last or (20 if narrow else 30)
    lo = commits.idx.max() - last + 1
    recent = runs[runs.commit_idx >= lo]
    tmods = tests.set_index("name").modules
    rows = []
    for blk in ui.BLOCK_COLORS:
        own = [t for t, ms in tmods.items() if blk in ms]
        r = recent[recent.test.isin(own)]
        churn = commits[commits.idx >= lo].touched.map(lambda ts: blk in ts).mean()
        fr = (r.status == "FAIL").mean() if len(r) else 0.0
        allr = runs[runs.test.isin(own) & (runs.status == "FAIL")]
        last_fail = f"#{int(allr.commit_idx.max())}" if len(allr) else "—"
        per_c = r.groupby("commit_idx").status.apply(lambda s: (s == "FAIL").sum()).reindex(
            range(lo, commits.idx.max() + 1), fill_value=0)
        rows.append([block_chip(blk), paint(str(len(own)), WHITE),
                     bar(churn, bw, ui.BLOCK_COLORS[blk]) + paint(f" {churn:4.0%}", GREY),
                     bar(min(fr * 3, 1), bw, ramp(1 - min(fr * 3, 1))) + paint(f" {fr:5.1%}", GREY),
                     sparkline(list(per_c), lambda v: RED), paint(last_fail, GREY)])
    body = table(["block", "tests", "churn", "fail rate", f"fails/commit (last {last})", "last fail"],
                 rows, "<><<<>")
    return panel("DESIGN BLOCKS", body, BLUE, icon="▦")


# ── plan ────────────────────────────────────────────────────────────────────

def view_plan(r: dict, top: int = 16) -> List[str]:
    c, s, m = r["commit"], r["selection"], r["model"]
    w = ui.width()
    gw = 34 if w >= 124 else 18
    touched = "  ".join(block_chip(b) for b in c["touched"]) or paint("no RTL blocks (tb/docs only)", GREY)
    head = [
        f"{paint('commit', GREY)} {paint('#' + str(c['idx']), WHITE, bold=True)}  "
        f"{paint(c.get('sha', '')[:8], DIM)}  {paint(c['message'], WHITE, italic=True)}",
        f"{paint('touches', GREY)} {touched}" + (paint(f"   ~{c['lines_changed']} lines", GREY) if c.get("lines_changed") else ""),
        "",
    ]
    gauges = [
        gauge("compute budget", s["runtime_s"] / max(s["full_runtime_s"], 1e-9), gw,
              f"{_fmt_s(s['runtime_s'])} of {_fmt_s(s['full_runtime_s'])}  ({s['runtime_pct']:.1f}%)", VIOLET),
        gauge("coverage kept", s["coverage_pct"] / 100, gw, f"{s['coverage_pct']:.1f}%"),
        gauge("weighted cov.", s["weighted_coverage_pct"] / 100, gw, f"{s['weighted_coverage_pct']:.1f}%"),
        gauge("risk captured", s["risk_captured_pct"] / 100, gw, f"{s['risk_captured_pct']:.1f}%", MAGENTA),
    ]
    side = _kv([("runs picked", paint(f"{s['n_selected']}", WHITE, bold=True)),
                ("exp. failures", paint(f"{s['expected_failures']:.2f}", RED, bold=True)),
                ("solver", paint(s["solver"].upper(), CYAN, bold=True)),
                ("model", paint(m["kind"], CYAN, bold=True) + paint(f" · {m['trained_on_runs']:,} runs", GREY)),
                ("must-run", paint(str(len(s["must_run"])), ORANGE, bold=True) + paint(" known failures", GREY))], 13)
    if w >= 124:
        body = head + ui.columns([gauges, side], gap=5) + [""]
    else:   # narrow terminal: gauges, then the facts as two compact lines
        sep = paint("  ·  ", DIM)
        body = head + gauges + [
            "",
            sep.join([paint(f"{s['n_selected']}", WHITE, bold=True) + paint(" runs picked", GREY),
                      paint(f"{s['expected_failures']:.2f}", RED, bold=True) + paint(" expected failures", GREY),
                      paint(str(len(s["must_run"])), ORANGE, bold=True) + paint(" must-run", GREY)]),
            sep.join([paint("solver ", GREY) + paint(s["solver"].upper(), CYAN, bold=True),
                      paint("model ", GREY) + paint(m["kind"], CYAN, bold=True)
                      + paint(f" trained on {m['trained_on_runs']:,} runs", GREY)]),
            ""]

    rows, whys = [], []
    for l in r["launch_order"][:top]:
        risk = l["risk"]
        blocks = " ".join(paint("■", ui.BLOCK_COLORS.get(b, GREY)) for b in l["blocks"])
        why = "; ".join(l["why"]) or "coverage contribution"
        must = "must-run" in why
        rows.append([paint(f"{l['rank']:>2}", DIM), paint(l["run"], ORANGE if must else WHITE, bold=must),
                     blocks + " " + paint(clip(",".join(l["blocks"]), 11), GREY),
                     bar(risk, 10, ramp(1 - risk, (RED, ORANGE, YELLOW, GREEN))) + paint(f" {risk:.2f}", WHITE),
                     paint(_fmt_s(l["exp_runtime_s"]).rjust(6), GREY)])
        whys.append(why.replace("must-run: ", "⟲ "))
    hdr = ["#", "run (test:seed)", "blocks", "P(fail)", "time"]
    ws = [max([len(h)] + [vlen(row[i]) for row in rows]) for i, h in enumerate(hdr)]
    why_w = max(w - 4 - sum(ws) - 3 * len(ws), 20)
    for row, why in zip(rows, whys):
        row.append(paint(clip(why, why_w), GREY, italic=True))
    body += table(["#", "run (test:seed)", "blocks", "P(fail)", "time", "why it was picked"], rows, "<<<<><")
    more = len(r["launch_order"]) - top
    if more > 0:
        body.append(paint(f"   … {more} more runs in the launch list", DIM))
    if r.get("highest_risk_skipped"):
        sk = r["highest_risk_skipped"][:3]
        body += ["", paint("left out (highest risk): ", GREY) + paint("  ·  ", DIM).join(
            x["run"] + " " + paint(format(x["risk"], ".2f"), YELLOW) for x in sk)]
    if r.get("missed_bins"):
        body.append(paint(f"coverage bins not exercised by this plan: {len(r['missed_bins'])}  ", GREY)
                    + paint(clip(", ".join(r["missed_bins"][:3]), 70), DIM))
    return panel("REGRESSION PLAN", body, MAGENTA, subtitle="ILP: coverage + risk under budget", icon="▶")


# ── triage ──────────────────────────────────────────────────────────────────

_STATUS = {"NEW": RED, "RECURRING": ORANGE, "known": YELLOW, "infra – rerun": GREY}


def view_triage(r: dict) -> List[str]:
    head = (f"{paint('commit', GREY)} {paint('#' + str(r['commit']), WHITE, bold=True)}   "
            f"{paint(str(r['runs']), WHITE, bold=True)} {paint('runs', GREY)}   "
            f"{paint(str(r['failing']), RED, bold=True)} {paint('RTL failures', GREY)}   "
            f"{paint(str(r['infra_errors']), YELLOW, bold=True)} {paint('infra errors', GREY)}")
    body = [head, ""]
    if not r["buckets"]:
        body.append(chip("ALL PASS", GREEN) + paint("  nothing to triage", GREY))
    for b in r["buckets"]:
        col = _STATUS.get(b["status"], GREY)
        body.append(f"{chip(b['status'].upper(), col)} {paint('×' + str(b['count']), WHITE, bold=True)}  "
                    f"{paint(clip(b['signature'], ui.width() - 30), WHITE)}")
        body.append(paint("   tests   ", GREY) + paint(", ".join(b["tests"]), CYAN))
        for sc in b.get("suspect_commits", [])[:3]:
            body.append(paint("   suspect ", GREY) + paint(f"#{sc['idx']} ", ORANGE, bold=True)
                        + paint(sc["sha"][:8], DIM) + " " + paint(sc["author"], VIOLET) + paint(": ", GREY)
                        + paint(sc["message"], WHITE, italic=True))
        body.append("")
    if body[-1] == "":
        body.pop()
    return panel("FAILURE TRIAGE", body, RED, subtitle="signature buckets · blame window", icon="✚")


# ── holes ───────────────────────────────────────────────────────────────────

def view_holes(r: dict) -> List[str]:
    frac = r["hit"] / r["universe"] if r["universe"] else 0
    body = [gauge("functional cov.", frac, 40, f"{r['hit']}/{r['universe']} bins  ({r['coverage_pct']}%)"), ""]
    if not r["holes"]:
        body.append(chip("CLOSED", GREEN) + paint("  every covergroup bin is hit", GREY))
    for item, bins in r["holes"].items():
        blk = item.split(".")[0]
        body.append(block_chip(blk) + paint(" " + item.split(".", 1)[1], WHITE) + paint("  ", GREY)
                    + paint(clip(", ".join(bins), ui.width() - 40), YELLOW))
    return panel("COVERAGE HOLES", body, YELLOW, subtitle=r["scope"], icon="◎")


# ── evaluation ──────────────────────────────────────────────────────────────

def view_eval(results: Sequence[dict]) -> List[str]:
    body: List[str] = []
    first = results[0]
    narrow = ui.width() < 124
    body.append(paint(f"walk-forward replay over {first['commits_evaluated']} commits  ·  "
                      f"{first['commits_with_failures']} with failures  ·  "
                      f"{first['commits_with_new_bugs']} introduced a new bug", GREY)
                + paint(f"  ·  model {first['model']}" if not narrow else "", GREY))
    bw = 0 if narrow else 8
    for res in results:
        s = res["summary"]
        body += ["", ui.rule(f"budget {res['budget']:.0%} of full-regression runtime", DIM, ui.width() - 4)]
        rows = []
        for strat, row in s.iterrows():
            star = strat == "regression_manager"
            name = paint(STRATEGY_LABEL.get(strat, strat), MAGENTA if star else WHITE, bold=star)
            def m(v, invert=False):
                if pd.isna(v):
                    return paint("—", DIM)
                txt = f"{v:6.1%}"
                if not bw:
                    return paint(txt, ramp(v if not invert else 1 - v), bold=True)
                return bar(v, bw, ramp(v if not invert else 1 - v)) + paint(" " + txt.strip(), WHITE, bold=star)
            rows.append([name, m(row.new_bug_detect), m(row.bug_recall), m(row.fail_recall),
                         m(row.coverage_retained),
                         (bar(row.runtime_pct / 100, bw, VIOLET) + " " if bw else "")
                         + paint(f"{row.runtime_pct:5.1f}%", VIOLET if not bw else WHITE, bold=True),
                         paint(f"{row.apfd:.3f}", ramp((row.apfd - 0.85) / 0.15), bold=True)])
        hdr = (["strategy", "new bugs", "root causes", "fail runs", "coverage", "runtime", "APFD"] if narrow else
               ["strategy", "new bugs caught", "root causes", "failing runs", "coverage kept", "runtime used", "APFD"])
        body += table(hdr, rows, "<>>>>>>" if narrow else "<<<<<<>")
    body += ["", paint("new bugs caught = bugs introduced by the commit that the subset detected (escape metric)",
                       DIM, italic=True),
             paint("APFD = how early failures surface in the launch order (1.0 = immediately)", DIM, italic=True)]
    return panel("SELECTION QUALITY", body, GREEN, subtitle="vs baselines, no peeking at results", icon="▲")


# ── user guide ──────────────────────────────────────────────────────────────

CMD = "../.venv/bin/python -m regression_manager"

FLOW = [("1", "history", CYAN), ("2", "health", BLUE), ("3", "plan", VIOLET),
        ("4", "launch", MAGENTA), ("5", "triage", RED), ("6", "coverage", YELLOW),
        ("7", "trust", GREEN)]

GUIDE_STEPS = [
    # (step, when, command, what you get)
    ("1", "once / nightly", "generate --commits 150", "results DB: commits × runs × coverage"),
    ("", "", "ingest ../data/jk_flipflop.csv", "or import a legacy CSV"),
    ("2", "start of day", "status", "commit health, per-block churn and fail rate"),
    ("3", "a commit lands", "select --touched counter --budget 0.2", "ordered launch list within budget, with reasons"),
    ("", "", "select --commit 147", "or replay an existing commit"),
    ("4", "CI / farm", "(your simulator / LSF)", "run top-down: likely failures come first"),
    ("5", "results back", "triage --commit 147", "NEW / RECURRING / known / infra + suspects"),
    ("6", "before sign-off", "holes", "covergroup bins nothing has hit yet"),
    ("7", "weekly", "evaluate --budget 0.1 0.2", "escapes vs random, coverage-only, full"),
]


def view_flow() -> List[str]:
    """One-line pipeline strip of the user workflow."""
    parts = []
    for n, name, col in FLOW:
        parts.append(paint(f"{n}", ui.BLACK, col, bold=True) + paint(f" {name}", col, bold=True))
    arrow = paint("  ➜  ", DIM)
    line = arrow.join(parts)
    loop = paint("↺ every run's results flow back into the history, so the next plan is smarter", GREY, italic=True)
    return panel("WORKFLOW", [pad(line, ui.width() - 4, "^"), pad(loop, ui.width() - 4, "^")], VIOLET, icon="➤")


def view_guide() -> List[str]:
    rows = []
    for step, when, cmd, what in GUIDE_STEPS:
        col = dict((n, c) for n, _, c in FLOW).get(step, GREY)
        name = dict((n, t) for n, t, _ in FLOW).get(step, "")
        rows.append([paint(step.rjust(1), ui.BLACK, col, bold=True) if step else " ",
                     paint(name, col, bold=True), paint(when, GREY),
                     paint(cmd, WHITE if not cmd.startswith("(") else GREY, bold=not cmd.startswith("("))])
    ws = [max(vlen(r[i]) for r in rows) for i in range(4)]
    ws = [max(w_, len(h)) for w_, h in zip(ws, ["#", "step", "when", "command"])]
    what_w = max(ui.width() - 4 - sum(ws) - 3 * 4, 16)
    for r_, (_, _, _, what) in zip(rows, GUIDE_STEPS):
        r_.append(paint(clip(what, what_w), GREY, italic=True))
    body = [paint("every command is run from the agent folder as:  ", GREY) + paint(f"{CMD} <command>", CYAN, bold=True),
            ""]
    body += table(["#", "step", "when", "command", "what you get"], rows, "^<<<<")
    body += ["",
             paint("all at once  ", GREY) + paint("dashboard --touched counter comparator", WHITE, bold=True)
             + paint("   health, plan, triage, holes and evaluation in one screen", GREY, italic=True),
             paint("in English   ", GREY) + paint("../.venv/bin/python src/agent.py", WHITE, bold=True)
             + paint("   chat agent; asks the same engine (needs OPENROUTER_API_KEY)", GREY, italic=True),
             paint("options      ", GREY) + paint("--no-color", WHITE, bold=True)
             + paint(" plain text  ·  ", GREY) + paint("<command> -h", WHITE, bold=True)
             + paint(" every flag of a command", GREY)]
    return view_flow() + panel("USER GUIDE", body, CYAN, subtitle="from a fresh checkout to a trusted CI flow", icon="?")


def hint(text: str, cmd: str = "") -> List[str]:
    """A 'next step' footer after a command."""
    line = "  " + paint("next ▸ ", MAGENTA, bold=True) + paint(text, GREY)
    if cmd:
        line += "  " + paint(cmd, WHITE, bold=True)
    return [line, ""]

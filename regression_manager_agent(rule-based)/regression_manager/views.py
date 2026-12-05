"""
Terminal views for Regression Manager, built on regression_manager.ui.

Layout rules (so every screen reads the same way):
  * one panel per workflow step, titled "<step> · <NAME>"; quiet grey frame, coloured title
  * first line = the headline in plain English (the answer), second line = what the panel shows
  * colour only carries meaning: green good, amber warning, red bad; everything else is white/grey
  * every abbreviation used in a table is defined in a legend line under it
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pandas as pd

from . import ui
from .ui import (BLUE, CYAN, DIM, FRAME, GREEN, GREY, MAGENTA, ORANGE, RED, VIOLET, WHITE, YELLOW,
                 bar, clip, paint, pad, panel, ramp, sparkline, table, vlen)

STRATEGY_LABEL = {"regression_manager": "Regression Manager", "coverage_only": "Coverage-only (old engine)",
                  "history_only": "History-only", "random": "Random pick", "full": "Full regression"}

ACCENT = ui.ACCENT      # neutral quantity bars
GOOD, WARN, BAD = GREEN, YELLOW, RED

# Workflow steps: number, short name, title colour (one accent for all, so colour carries meaning
# only where a value is good / watch / bad)
FLOW = [(n, name, ui.ACCENT) for n, name in
        (("1", "history"), ("2", "health"), ("3", "plan"), ("4", "launch"),
         ("5", "triage"), ("6", "coverage"), ("7", "trust"))]
_STEP_COLOR = {n: c for n, _, c in FLOW}


# ── small helpers ───────────────────────────────────────────────────────────

def _fmt_s(s: float) -> str:
    s = float(s)
    if s >= 3600:
        return f"{s / 3600:.1f} h"
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.0f} s"


def _b(text) -> str:
    """Bold white emphasis for numbers inside sentences."""
    return paint(str(text), WHITE, bold=True)


def _kv(pairs: Sequence[tuple], kw: int = 16) -> List[str]:
    return [paint(pad(k, kw), GREY) + v for k, v in pairs]


def _explain(text: str) -> str:
    return paint(text, GREY, italic=True)


def _headline(text: str) -> str:
    return paint("▸ ", WHITE, bold=True) + text


def _sub(title: str) -> str:
    """Sub-heading inside a panel."""
    return paint(title.upper(), WHITE, bold=True)


def wrap(line: str, indent: int = 0) -> List[str]:
    return ui.wrap_ansi(line, ui.width() - 4, indent)


def section(step: str, title: str, headline: str, explain: str, body: List[str], subtitle: str = "") -> List[str]:
    lines = wrap(_headline(headline), 2) + wrap(_explain(explain)) + [""] + body
    while lines and lines[-1] == "":
        lines.pop()
    label = f"{step} · {title}" if step else title
    return panel(label, lines, FRAME, subtitle=subtitle, icon="", title_color=_STEP_COLOR.get(step, CYAN)) + [""]


def legend(*items: str, indent: int = 0) -> List[str]:
    """Definitions line; when it does not fit, one definition per line (never split mid-phrase)."""
    avail = ui.width() - 4 - indent
    joined = paint("   ".join(items), GREY)
    if vlen(joined) <= avail:
        return [" " * indent + joined]
    out = []
    for it in items:
        out += [" " * indent + l for l in ui.wrap_ansi(paint(it, GREY), avail, 2)]
    return out


def flow_line(active: Sequence[str] = ()) -> List[str]:
    """Workflow map. Steps shown on the current screen are highlighted."""
    parts = []
    for n, name, col in FLOW:
        on = not active or n in active
        parts.append(paint(f" {n} ", ui.BLACK, col, bold=True) + paint(f" {name}", col if on else DIM, bold=on)
                     if on else paint(f" {n}  {name}", DIM))
    line = paint("  →  ", DIM).join(parts)
    return [pad(line, ui.width(), "^"),
            pad(paint("results of every run feed the history, so each plan learns from the last", GREY, italic=True),
                ui.width(), "^"), ""]


# ── generate ────────────────────────────────────────────────────────────────

def view_generate(stats: dict) -> List[str]:
    rate = stats["fail_runs"] / stats["runs"]
    body = _kv([
        ("database", paint(stats["db"], WHITE)),
        ("runs simulated", _b(f"{stats['runs']:,}")),
        ("RTL failures", paint(f"{stats['fail_runs']:,}", BAD, bold=True) + paint(f"  ({rate:.1%} of runs)", GREY)),
        ("infra errors", paint(f"{stats['error_runs']:,}", WARN, bold=True) + paint("  (not design bugs)", GREY)),
        ("bugs", _b(stats["introduced"]) + paint(" introduced, ", GREY) + _b(stats["fixed"]) + paint(" fixed", GREY)),
        ("open at head", ", ".join(stats["active_bugs_at_head"]) or paint("none", GOOD, bold=True)),
    ])
    from .testbench import candidates
    per_commit = len(candidates())
    runs_txt = f"{stats['runs']:,}"
    n_commits = stats["runs"] // per_commit if per_commit else 0
    return section("1", "HISTORY", f"Simulated {_b(n_commits)} commits with a full regression of {_b(per_commit)} jobs "
                   f"after each one ({_b(runs_txt)} runs).",
                   "A full nightly regression was run after every commit; this database is what planning learns from.",
                   body)


# ── health ──────────────────────────────────────────────────────────────────

def health_stats(db) -> dict:
    commits, runs, tests = db.commits(), db.runs(), db.tests()
    per = runs.groupby("commit_idx").status.value_counts().unstack(fill_value=0)
    for c in ("PASS", "FAIL", "ERROR"):
        if c not in per:
            per[c] = 0
    head_idx = int(per.index.max())
    head = runs[runs.commit_idx == head_idx]
    return dict(commits=commits, runs=runs, tests=tests, per=per, head_idx=head_idx,
                head_fail=int((head.status == "FAIL").sum()), full_runtime=float(head.runtime_s.sum()),
                n_cand=int(sum(len(s) for s in tests.seeds)),
                red=int((per.FAIL > 0).sum()), fail_rate=float((runs.status == "FAIL").mean()))


def _block_rows(st: dict, last: int, bw: int):
    commits, runs, tests = st["commits"], st["runs"], st["tests"]
    lo = commits.idx.max() - last + 1
    recent = runs[runs.commit_idx >= lo]
    tmods = tests.set_index("name").modules
    out = []
    for blk in ui.BLOCK_COLORS:
        own = [t for t, ms in tmods.items() if blk in ms]
        r = recent[recent.test.isin(own)]
        churn = float(commits[commits.idx >= lo].touched.map(lambda ts: blk in ts).mean())
        fr = float((r.status == "FAIL").mean()) if len(r) else 0.0
        allr = runs[runs.test.isin(own) & (runs.status == "FAIL")]
        per_c = r.groupby("commit_idx").status.apply(lambda s: (s == "FAIL").sum()).reindex(
            range(lo, commits.idx.max() + 1), fill_value=0)
        out.append(dict(block=blk, tests=len(own), churn=churn, fail=fr, per=list(per_c),
                        last=int(allr.commit_idx.max()) if len(allr) else None))
    return out


def view_health(db, st: Optional[dict] = None) -> List[str]:
    st = st or health_stats(db)
    w = ui.width()
    inner = w - 4
    per, commits = st["per"], st["commits"]
    label_w = 14
    window = min(len(per), inner - label_w - 2)
    recent = per.tail(window)

    def cell(r):
        if r["FAIL"]:
            return paint("■", BAD if r["FAIL"] >= 3 else ORANGE)
        if r["ERROR"]:
            return paint("■", WARN)
        return paint("■", GOOD)
    strip = "".join(cell(r) for _, r in recent.iterrows())
    touched = commits.set_index("idx").loc[recent.index, "touched"]
    marks = "".join(paint("▲", GREY) if t else " " for t in touched)
    spark = sparkline(list(recent["FAIL"]), lambda v: BAD if v >= 3 else ORANGE)
    lo, hi = int(recent.index.min()), st["head_idx"]
    axis = paint(f"#{lo} older", DIM)
    axis += " " * max(window - vlen(axis) - len(f"newer #{hi}"), 1) + paint(f"newer #{hi}", DIM)

    head_ok = st["head_fail"] == 0
    head_txt = paint("passing", GOOD, bold=True) if head_ok else paint(f"{st['head_fail']} runs failing", BAD, bold=True)
    rate_txt = f"{st['fail_rate']:.1%}"
    headline = (f"Latest commit {_b('#' + str(hi))} is {head_txt}. "
                f"{_b(st['red'])} of {_b(len(per))} commits had failures; {_b(rate_txt)} of all runs failed.")
    facts = paint("   ·   ", DIM).join([
        _b(len(commits)) + paint(" commits", GREY),
        _b(len(st["tests"])) + paint(" tests", GREY) + paint(f" ({st['n_cand']} test×seed runs)", GREY),
        paint("full regression ", GREY) + _b(_fmt_s(st["full_runtime"])),
    ])
    body = [facts, "",
            _sub("Commit history") + paint(f"   one column per commit, last {window}", GREY),
            paint(pad("result", label_w), GREY) + strip,
            paint(pad("failing runs", label_w), GREY) + spark,
            paint(pad("RTL edited", label_w), GREY) + marks,
            " " * label_w + axis,
            *legend(paint("■", GOOD) + " all pass", paint("■", ORANGE) + " 1–2 fail",
                    paint("■", BAD) + " 3+ fail", paint("■", WARN) + " infra error only",
                    paint("▲", GREY) + " design files changed", indent=label_w),
            ""]

    narrow = w < 116
    last = 20 if narrow else 30
    bw = 8 if narrow else 12
    rows = []
    blocks = _block_rows(st, last, bw)
    for b in blocks:
        rows.append([paint("■ ", ui.BLOCK_COLORS[b["block"]]) + paint(b["block"], WHITE),
                     paint(str(b["tests"]), WHITE),
                     bar(b["churn"], bw, ACCENT) + paint(f" {b['churn']:4.0%}", GREY),
                     bar(min(b["fail"] * 3, 1), bw, BAD if b["fail"] > 0.1 else ORANGE if b["fail"] else GOOD)
                     + paint(f" {b['fail']:5.1%}", WHITE if b["fail"] else GREY),
                     sparkline(b["per"], lambda v: BAD),
                     paint(f"#{b['last']}" if b["last"] is not None else "never", GREY)])
    worst = max(blocks, key=lambda b: b["fail"])
    body += [_sub("Design blocks") + paint(f"   last {last} commits", GREY)]
    body += table(["block", "tests", "edited", "fail rate", "failures per commit", "last fail"], rows, "<><<<>")
    body += legend("edited = share of commits that changed the block",
                   "fail rate = share of the block's runs that failed")
    if worst["fail"] > 0:
        body += ["", paint("Most at risk: ", GREY) + paint(worst["block"], WHITE, bold=True)
                 + paint(f" ({worst['fail']:.0%} of its runs failed recently)", GREY)]
    return section("2", "PROJECT HEALTH", headline,
                   "Outcome of the full nightly regression after every commit, overall and per design block.", body)


# ── plan ────────────────────────────────────────────────────────────────────

def _reason_tags(why: List[str]) -> str:
    tags = []
    for w_ in why:
        if "must-run" in w_ or "previous commit" in w_:
            t = "failed last commit"
        elif "changed blocks" in w_ or "-line change" in w_:
            t = "changed block"
        elif "fail rate" in w_ or "last failed" in w_ or "of the time its blocks" in w_:
            t = "failed recently"
        elif "random" in w_:
            t = "random"
        elif "coverage" in w_:
            t = "broad coverage"
        else:
            continue
        if t not in tags:
            tags.append(t)
    return ", ".join(tags[:2]) or "adds coverage"


def view_plan(r: dict, top: int = 16) -> List[str]:
    c, s, m = r["commit"], r["selection"], r["model"]
    w = ui.width()
    gw = 30 if w >= 124 else 18
    blocks_txt = ", ".join(c["touched"]) or "no design blocks (testbench/docs only)"
    is_new = c.get("message") == "(pending commit)"
    what = (f"new change to {blocks_txt}" + (f", ~{c['lines_changed']} lines" if c.get("lines_changed") else "")
            if is_new else f"commit #{c['idx']} {c.get('sha', '')[:8]} \"{c['message']}\" ({blocks_txt})")
    pct_txt = f"{s['runtime_pct']:.0f}%"
    headline = (f"Run {_b(s['n_selected'])} jobs in {_b(_fmt_s(s['runtime_s']))} "
                f"({_b(pct_txt)} of a full regression); "
                f"about {_b(round(s['expected_failures']))} are expected to fail.")

    def g(label, frac, value, color=ACCENT):
        return paint(pad(label, 16), GREY) + bar(frac, gw, color) + "  " + value
    cov = s["coverage_pct"] / 100
    gauges = [
        g("time used", s["runtime_s"] / max(s["full_runtime_s"], 1e-9),
          _b(_fmt_s(s["runtime_s"])) + paint(f" of {_fmt_s(s['full_runtime_s'])} (budget {_fmt_s(s['budget_s'])})", GREY)),
        g("coverage kept", cov, _b(f"{s['coverage_pct']:.1f}%") + paint(" of reachable bins", GREY),
          GOOD if cov > 0.97 else WARN),
        g("risk captured", s["risk_captured_pct"] / 100, _b(f"{s['risk_captured_pct']:.0f}%")
          + paint(" of total predicted failures", GREY), VIOLET),
    ]
    method_parts = ([
        paint("model ", GREY) + paint(m["kind"], WHITE) + paint(f" (trained on {m['trained_on_runs']:,} past runs)", GREY),
        paint("optimiser ", GREY) + paint(s["solver"].upper(), WHITE),
        paint("must-run ", GREY) + paint(str(len(s["must_run"])), WHITE) + paint(" (failed last commit)", GREY),
    ])
    method = legend(*method_parts)
    body = wrap(paint(pad("planning for", 16), GREY) + paint(what, WHITE), 16) + [""] + gauges + [""] + method + ["",
            _sub("Launch order") + paint("   start at the top; likely failures and big coverage gains come first", GREY)]

    rows = []
    for l in r["launch_order"][:top]:
        risk = l["risk"]
        must = any("must-run" in x for x in l["why"])
        rcol = BAD if risk >= 0.5 else ORANGE if risk >= 0.2 else GREY
        rows.append([paint(f"{l['rank']:>2}", GREY),
                     paint(l["run"], WHITE, bold=must),
                     " ".join(paint("■", ui.BLOCK_COLORS.get(b, GREY)) for b in l["blocks"]) + " "
                     + paint(clip(", ".join(l["blocks"]), 24 if w >= 124 else 12), GREY),
                     (bar(risk, 8, rcol) + paint(f" {risk:4.0%}", WHITE)) if w >= 124
                     else paint(f"{risk:4.0%}", rcol, bold=True),
                     paint(_fmt_s(l["exp_runtime_s"]), GREY),
                     paint(_reason_tags(l["why"]), GREY)])
    body += table(["#", "run (test:seed)", "block", "fail chance", "time", "why"], rows,
                  "><<<><" if w >= 124 else "><<>><")
    more = len(r["launch_order"]) - top
    if more > 0:
        body.append(paint(f"   + {more} more jobs (use --top {len(r['launch_order'])} or --json for the full list)", GREY))
    body += legend("fail chance = model's probability this run fails on this change",
                   "random = constrained-random test (explores new corners)")
    if r.get("highest_risk_skipped"):
        sk = r["highest_risk_skipped"][:3]
        body += [""] + wrap(paint(pad("not scheduled", 16), GREY) + ", ".join(
            paint(x["run"], WHITE) + paint(f" ({x['risk']:.0%}, {_fmt_s(x['exp_runtime_s'])})", GREY) for x in sk)
            + paint(" — high risk but too expensive for the budget", GREY), 16)
    if r.get("missed_bins"):
        body.append(paint(pad("coverage gaps", 16), GREY) + _b(len(r["missed_bins"]))
                    + paint(" bins not exercised by this plan", GREY))
    return section("3", "REGRESSION PLAN", headline,
                   "Which (test, seed) jobs to launch for this change, and in what order, within the compute budget.",
                   body, subtitle=f"budget {s['budget_s'] / max(s['full_runtime_s'], 1e-9):.0%} of a full run")


# ── triage ──────────────────────────────────────────────────────────────────

_STATUS = {"NEW": (BAD, "first time seen — likely caused by this commit"),
           "RECURRING": (ORANGE, "seen before, had gone away — a regression"),
           "known": (WARN, "already failing on the previous commit"),
           "infra – rerun": (GREY, "farm/licence/timeout problem — just rerun")}


def view_triage(r: dict) -> List[str]:
    rtl = [b for b in r["buckets"] if b["kind"] == "rtl"]
    infra = [b for b in r["buckets"] if b["kind"] != "rtl"]
    if not r["buckets"]:
        headline = f"Commit {_b('#' + str(r['commit']))}: all {_b(r['runs'])} runs passed — nothing to triage."
    else:
        headline = (f"Commit {_b('#' + str(r['commit']))}: {_b(r['failing'])} failing runs come from "
                    f"{_b(len(rtl))} distinct problem{'s' if len(rtl) != 1 else ''}"
                    + (f", plus {_b(r['infra_errors'])} infra error{'s' if r['infra_errors'] != 1 else ''}" if infra else "")
                    + ".")
    body: List[str] = []
    for k, b in enumerate(r["buckets"], 1):
        col, meaning = _STATUS.get(b["status"], (GREY, ""))
        body.append(paint(f"Problem {k}  ", WHITE, bold=True) + paint(f" {b['status'].upper()} ", ui.BLACK, col, bold=True)
                    + paint(f"  {meaning}", GREY))
        body += _kv([("error", paint(clip(b["signature"], ui.width() - 24), WHITE)),
                     ("failing runs", _b(b["count"]) + paint(f" in {', '.join(b['tests'])}", GREY))], 16)
        sus = b.get("suspect_commits", [])[:3]
        for i, sc in enumerate(sus):
            body.append(paint(pad("suspect commit" if i == 0 else "", 16), GREY)
                        + paint(f"#{sc['idx']} ", WHITE, bold=True) + paint(sc["sha"][:8] + " ", GREY)
                        + paint(sc["author"], WHITE) + paint(f"  {sc['message']}", GREY))
        body.append("")
    if rtl:
        body += legend("suspect commit = changed the same block after these tests last passed (start debugging here)")
    return section("5", "FAILURE TRIAGE", headline,
                   "Failing runs grouped by error message, labelled new / recurring / known / infra, with likely culprits.",
                   body, subtitle=f"commit #{r['commit']}")


# ── holes ───────────────────────────────────────────────────────────────────

def view_holes(r: dict) -> List[str]:
    frac = r["hit"] / r["universe"] if r["universe"] else 0
    n_holes = r["universe"] - r["hit"]
    scope = r["scope"]
    who = "the planned jobs" if "subset" in scope else "all runs so far" if scope == "history" else f"{scope}'s runs"
    headline = (f"{_b(r['hit'])} of {_b(r['universe'])} coverage bins are hit by {who}"
                + (" — no gaps." if not n_holes else f"; {paint(str(n_holes) + ' still open', WARN, bold=True)}."))
    body = [paint(pad("functional coverage", 20), GREY) + bar(frac, 30, GOOD if frac > 0.97 else WARN)
            + "  " + _b(f"{r['coverage_pct']}%")]
    if r["holes"]:
        body += ["", _sub("Open bins") + paint("   block · coverpoint: bins nobody has hit", GREY)]
        for item, bins in r["holes"].items():
            blk, rest = item.split(".", 1)
            body.append(paint("■ ", ui.BLOCK_COLORS.get(blk, GREY)) + paint(f"{blk} · {rest.split('.', 1)[-1]}", WHITE)
                        + paint(": ", GREY) + paint(clip(", ".join(bins), ui.width() - 44), WARN))
    return section("6", "COVERAGE", headline,
                   "Functional coverage bins (covergroups: values, crosses, transitions) that no run has exercised.",
                   body, subtitle=scope)


# ── evaluation ──────────────────────────────────────────────────────────────

def view_eval(results: Sequence[dict]) -> List[str]:
    first = results[0]
    narrow = ui.width() < 124
    main = max(results, key=lambda x: x["budget"] == 0.2)
    s0 = main["summary"]

    def v(strat, col):
        try:
            return float(s0.loc[strat, col])
        except KeyError:
            return float("nan")
    budget_txt = f"{main['budget']:.0%}"
    ours = v("regression_manager", "new_bug_detect")
    rnd = v("random", "new_bug_detect")
    headline = (f"With {_b(budget_txt)} of the compute, Regression Manager caught "
                f"{paint(f'{ours:.0%}', GOOD, bold=True)} of newly introduced bugs "
                f"(random pick: {_b(f'{rnd:.0%}')}).")
    body = wrap(paint(f"Replayed {first['commits_evaluated']} past commits as if only the selected jobs had run, then "
                      f"compared with what the full regression found ({first['commits_with_failures']} commits had "
                      f"failures, {first['commits_with_new_bugs']} introduced a new bug; the planner never saw those "
                      f"results).", GREY))
    bw = 0 if narrow else 7
    for res in results:
        s = res["summary"]
        body += ["", _sub(f"Budget {res['budget']:.0%}") + paint(" of full-regression time", GREY)]
        rows = []
        for strat, row in s.iterrows():
            star = strat == "regression_manager"
            name = paint(("★ " if star else "  ") + STRATEGY_LABEL.get(strat, strat), WHITE, bold=star)

            def m(val):
                if pd.isna(val):
                    return paint("—", DIM)
                col = GOOD if val >= 0.95 else WARN if val >= 0.75 else BAD
                txt = paint(f"{val:6.1%}", col if not bw else WHITE, bold=star or not bw)
                return (bar(val, bw, col) + " " + txt.strip()) if bw else txt
            rows.append([name, m(row.new_bug_detect), m(row.bug_recall), m(row.fail_recall), m(row.coverage_retained),
                         paint(f"{row.runtime_pct:5.1f}%", WHITE, bold=star),
                         paint(f"{row.apfd:.3f}", WHITE, bold=star)])
        hdr = ["strategy", "new bugs", "all bugs", "fail runs", "coverage", "time", "APFD"]
        body += table(hdr, rows, "<>>>>>>" if narrow else "<<<<<>>")
    body += ([""] + legend("new bugs = bugs introduced by that commit and caught (escapes are what matter)")
             + legend("all bugs = distinct root causes caught   ·   fail runs = failing jobs included")
             + legend("APFD = how early failures appear in the launch order (1.0 = first job)"))
    return section("7", "TRUST CHECK", headline,
                   "How well the selection would have done on history, against simple alternatives.", body,
                   subtitle=f"model {first['model']}")


# ── at a glance ─────────────────────────────────────────────────────────────

def view_glance(st: dict, plan: dict, tri: dict, holes: dict, evals: Optional[Sequence[dict]]) -> List[str]:
    s = plan["selection"]
    rtl = [b for b in tri["buckets"] if b["kind"] == "rtl"]
    rows = [
        ("2  health", paint("passing", GOOD, bold=True) if st["head_fail"] == 0
         else paint(f"{st['head_fail']} failing runs", BAD, bold=True),
         f"latest commit #{st['head_idx']}; {st['red']} of {len(st['per'])} commits have had failures"),
        ("3  plan", _b(f"{s['n_selected']} jobs · {_fmt_s(s['runtime_s'])}"),
         f"{s['runtime_pct']:.0f}% of a full run, {s['coverage_pct']:.0f}% coverage, ~{round(s['expected_failures'])} expected to fail"),
        ("5  triage", (paint(f"{len(rtl)} problem{'s' if len(rtl) != 1 else ''}", BAD if rtl else GOOD, bold=True)),
         (f"commit #{tri['commit']}: " + ", ".join(f"{b['status']} in {b['tests'][0]}" for b in rtl[:2])) if rtl
         else f"commit #{tri['commit']} is clean"),
        ("6  coverage", paint("closed", GOOD, bold=True) if holes["hit"] == holes["universe"]
         else paint(f"{holes['universe'] - holes['hit']} gaps", WARN, bold=True),
         f"{holes['hit']}/{holes['universe']} bins hit by the planned jobs"),
    ]
    if evals:
        e = max(evals, key=lambda x: x["budget"] == 0.2)
        nb = float(e["summary"].loc["regression_manager", "new_bug_detect"])
        rows.append(("7  trust", paint(f"{nb:.0%} new bugs caught", GOOD if nb >= 0.95 else WARN, bold=True),
                     f"replay of {e['commits_evaluated']} commits at {e['budget']:.0%} budget"))
    body = []
    for k, v, d in rows:
        body += ui.wrap_ansi(paint(pad(k, 14), _STEP_COLOR.get(k[0], GREY), bold=True) + pad(v, 24) + paint(d, GREY),
                             ui.width() - 4, 38)
    return panel("AT A GLANCE", body, FRAME, icon="", title_color=WHITE, subtitle="details follow below") + [""]


# ── user guide ──────────────────────────────────────────────────────────────

CMD = "../.venv/bin/python -m regression_manager"

GUIDE_STEPS = [
    # (step, when, command, what you get)
    ("1", "once / nightly", "generate --commits 150", "results database: commits × runs × coverage"),
    ("", "", "ingest ../data/jk_flipflop.csv", "or import a legacy CSV"),
    ("2", "start of day", "status", "pass/fail history and per-block risk"),
    ("3", "a commit lands", "select --touched counter --budget 0.2", "ordered job list within budget, with reasons"),
    ("", "", "select --commit 147", "or replay an existing commit"),
    ("4", "CI / farm", "(your simulator / LSF)", "launch top-down: likely failures come first"),
    ("5", "results back", "triage --commit 147", "failures grouped into problems + suspect commits"),
    ("6", "before sign-off", "holes", "coverage bins nothing has hit yet"),
    ("7", "weekly", "evaluate --budget 0.1 0.2", "how often the selection would have missed bugs"),
]


def view_flow() -> List[str]:
    return flow_line()


def view_guide() -> List[str]:
    w = ui.width()
    names = dict((n, t) for n, t, _ in FLOW)
    body = [_headline("Run every command from the agent folder:"),
            "  " + paint(f"{CMD} <command>", CYAN, bold=True)]
    body += wrap(_explain("A commit lands → plan the jobs → launch them → triage the failures → close coverage → "
                          "check the selection is trustworthy.")) + [""]
    if w >= 124:
        rows = []
        for step, when, cmd, what in GUIDE_STEPS:
            col = _STEP_COLOR.get(step, GREY)
            rows.append([paint(f" {step} ", ui.BLACK, col, bold=True) if step else "   ",
                         paint(names.get(step, ""), col, bold=True), paint(when, GREY),
                         paint(cmd, WHITE if not cmd.startswith("(") else GREY, bold=not cmd.startswith("(")),
                         paint(what, GREY)])
        body += table(["#", "step", "when", "command", "what you get"], rows, "^<<<<")
    else:   # narrow terminal: one block per step
        cw = max(len(c) for _, _, c, _ in GUIDE_STEPS) + 2
        for step, when, cmd, what in GUIDE_STEPS:
            if step:
                col = _STEP_COLOR[step]
                if body[-1] != "":
                    body.append("")
                body.append(paint(f" {step} ", ui.BLACK, col, bold=True) + " " + paint(names[step], col, bold=True)
                            + paint(f"  ·  {when}", GREY))
            line = "     " + paint(pad(cmd, cw), WHITE if not cmd.startswith("(") else GREY,
                                  bold=not cmd.startswith("(")) + paint(what, GREY)
            body += ui.wrap_ansi(line, w - 4, 5 + cw)
    body += [""] + sum((wrap(x, 15) for x in _kv([
        ("everything", paint("dashboard --touched counter comparator", WHITE, bold=True)
         + paint("   all steps on one screen", GREY)),
        ("plain English", paint("../.venv/bin/python src/agent.py", WHITE, bold=True)
         + paint("   chat agent over the same engine (needs OPENROUTER_API_KEY)", GREY)),
        ("options", paint("--no-color", WHITE, bold=True) + paint(" for plain text, ", GREY)
         + paint("<command> -h", WHITE, bold=True) + paint(" for every flag", GREY))], 15)), [])
    return flow_line() + panel("USER GUIDE", body, FRAME, icon="", title_color=CYAN,
                               subtitle="from a fresh checkout to a trusted CI flow") + [""]


def hint(text: str, cmd: str = "") -> List[str]:
    """A 'next step' footer after a command."""
    line = "  " + paint("Next: ", WHITE, bold=True) + paint(text, GREY)
    if cmd:
        line += paint("  →  ", DIM) + paint(f"{cmd}", CYAN, bold=True)
    return [line, ""]


# kept for callers of the previous API
view_overview = view_health


def view_blocks(db) -> List[str]:   # health now includes the block table
    return []

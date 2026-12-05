# Regression Manager

**Change-aware, risk-driven test selection for digital design verification.**

When an RTL commit lands, a full regression can take hours. Regression Manager answers the question a
verification lead actually has:

> *Which (test, seed) jobs should I launch for this change, in what order, within my compute budget, so that if
> the commit broke something we find out first — and how sure can we be?*

It learns from the history of past regressions: what failed, after which kind of change, and which coverage
each job exercises. It then solves a budgeted optimisation problem to pick the jobs, explains every pick, triages the
failures, and measures how often its selection would have let a bug escape.

<p align="center">
  <img src="docs/screenshots/02_dashboard_glance.svg" alt="Regression Manager dashboard: at-a-glance summary" width="900">
</p>

---

## Contents

- [The workflow](#the-workflow)
- [Screens, step by step](#screens-step-by-step)
- [Results](#results)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Command reference](#command-reference)
- [Project layout](#project-layout)
- [Chat agent and legacy engine](#chat-agent-and-legacy-engine)
- [Tests](#tests)
- [Limitations and roadmap](#limitations-and-roadmap)

---

## The workflow

Every screen belongs to one step of the verification loop and carries that step's number:

```
1 history  →  2 health  →  3 plan  →  4 launch  →  5 triage  →  6 coverage  →  7 trust
        results of every run feed the history, so each plan learns from the last
```

| # | Step | When | Command | What you get |
|---|---|---|---|---|
| 1 | history | once, then nightly | `generate` / `ingest <csv>` | results database: commits × (test, seed) runs × coverage |
| 2 | health | start of the day | `status` | pass/fail history and per-block risk |
| 3 | plan | a commit lands | `select --touched <blocks> --budget 0.2` | ordered job list within the budget, with reasons |
| 4 | launch | CI / compute farm | your simulator / LSF | run the list top-down: likely failures come first |
| 5 | triage | results are back | `triage --commit <n>` | failures grouped into problems, plus suspect commits |
| 6 | coverage | before sign-off | `holes` | functional coverage bins nothing has hit yet |
| 7 | trust | weekly | `evaluate` | how often the selection would have missed bugs |

Run with no command, or with `guide`, to print this guide in the terminal:

<p align="center">
  <img src="docs/screenshots/01_guide.svg" alt="Built-in user guide" width="900">
</p>

---

## Screens, step by step

Every panel reads the same way:

- **Headline (▸):** the answer, in plain English.
- **Grey line:** what the panel shows.
- **Details:** the supporting figures, with a legend that defines each metric.
- **Colour:** used only for meaning. Text and frames stay neutral grey and white, and section titles share one steel-blue accent.
  Colour appears only where a value needs judging:

  | Colour | Meaning | Example |
  |---|---|---|
  | muted green | good | passing commit, coverage closed, bug caught |
  | amber | worth a look | 1–2 failures, infra error, rising fail rate |
  | soft red | bad | 3+ failures, high fail chance, new bug |
  | pale tints | which design block | the small ■ next to `jk_ff`, `counter`, … |

### 1 · History: build the results database

`generate` simulates a project's life. Commits edit design blocks, some commits inject a bug and later commits fix it,
and the full nightly regression runs after every commit. All runs, pass/fail results, error messages, runtimes and
functional coverage go into a SQLite database.

On a real project this database would be filled from your CI instead (see [roadmap](#limitations-and-roadmap)).
`ingest` imports the legacy CSV datasets.

<p align="center"><img src="docs/screenshots/03_history.svg" alt="History generated" width="900"></p>

### 2 · Project health: where do we stand?

`status` shows:

- **Commit history:** one column per commit, giving each regression's result, how many runs failed, and whether
  design files changed.
- **Design-block table:** how often each block is edited, how often its runs fail, and when it last failed.

The panel ends by naming the block most at risk.

<p align="center"><img src="docs/screenshots/04_health.svg" alt="Project health" width="900"></p>

### 3 · Regression plan: what to run for this change

`select` plans the jobs for a new change (`--touched counter comparator`) or replays an existing commit
(`--commit 147`).

The gauges show three things:
- the time used against the budget
- the functional coverage kept
- the share of predicted failures the plan captures

The **launch order** lists each job with:
- its predicted fail chance and expected runtime
- a short reason: *changed block*, *failed recently*, *random* or *failed last commit*

Jobs that are high-risk but too expensive for the budget are listed separately, so nothing is silently dropped.

<p align="center"><img src="docs/screenshots/05_plan.svg" alt="Regression plan" width="900"></p>

### 5 · Failure triage: what broke, and who to ask

`triage` groups failing runs by their normalised error message. Each problem gets one of four labels:

| Label | Meaning |
|---|---|
| **NEW** | first time seen |
| **RECURRING** | seen before, had gone away |
| **known** | still failing from the last commit |
| **infra** | licence, timeout or farm problem; just rerun |

Each problem also lists its **suspect commits**: commits that changed the same block after the tests last passed.

<p align="center"><img src="docs/screenshots/06_triage.svg" alt="Failure triage" width="900"></p>

### 6 · Coverage: what has never been exercised

`holes` lists functional-coverage bins that no run has hit. These come from covergroups modelled on SystemVerilog:
value bins, range bins, crosses, transitions and ignore bins. In the dashboard, the same check runs on the planned
subset, so you can see what coverage a plan gives up.

<p align="center"><img src="docs/screenshots/07_coverage.svg" alt="Coverage" width="900"></p>

### 7 · Trust check: would this selection have caught the bugs?

`evaluate` replays history commit by commit. Each plan is made *before* seeing that commit's results, then scored
against what the full regression actually found. It is compared with three alternatives: picking jobs at random,
the old coverage-only engine, and selecting by past failures alone.

<p align="center"><img src="docs/screenshots/08_trust.svg" alt="Trust check" width="900"></p>

`dashboard` puts steps 2–7 on one screen, opening with the **At a glance** summary shown at the top of this page.

---

## Results

These figures come from a walk-forward replay over 130 commits of the generated history. 52 of those commits had
failures and 23 introduced a new bug. The model never saw a commit's results before planning it.

| Budget | Strategy | New bugs caught | All root causes caught | Failing jobs included | Coverage kept | APFD |
|---|---|---|---|---|---|---|
| 10% | **Regression Manager** | 91% | 97% | 43% | 85% | 0.964 |
| 10% | Random pick | 82% | 79% | 16% | 78% | 0.903 |
| 20% | **Regression Manager** | **100%** | 98% | 68% | 92% | 0.965 |
| 20% | Random pick | 95% | 92% | 25% | 94% | 0.897 |
| 20% | History-only | 70% | 86% | 47% | 61% | 0.953 |
| any | Coverage-only (old engine) | 91% | 96% | 14% | 100% (5% of time) | 0.927 |
| 100% | Full regression | 100% | 100% | 100% | 100% | 0.967 |

*APFD measures how early failures appear in the launch order; 1.0 means the first job.*

- **Full coverage does not mean every bug is caught.** The coverage-only suite hits every bin using 5% of the
  runtime, yet 9% of new bugs still escape it. Those bugs need specific sequences, such as a third consecutive
  toggle or a natural counter wrap, that no single coverage bin captures.
- **History and change awareness complement each other.** History alone misses new bugs. Coverage alone misses
  bugs that need deep stimulus. Combined, the selector catches 100% of new bugs at a fifth of the compute.
- **Caveat:** the data is simulated, and 23 bug-introducing commits is a small sample. Treat these figures as
  evidence that the method and test harness work, not as a production accuracy claim.

---

## How it works

```
 data sources ─▶ results DB ─▶ risk model + coverage model ─▶ budgeted selection ─▶ triage / holes ─▶ evaluation
 (generate,      (SQLite)      P(fail | history, change)      MILP: coverage +       signature buckets   walk-forward
  ingest, CI)                  covergroups per block          risk under budget      suspect commits     replay
```

| Component | What it does |
|---|---|
| **DUT models** (`duts.py`) | Cycle-accurate models of a JK flip-flop, T flip-flop, 4-bit up/down counter, comparator and subtractor. Each has 2–3 injectable bugs that fire only under specific conditions, as real RTL bugs do. |
| **Testbench** (`testbench.py`) | 25 UVM-style tests: directed, constrained-random with seeds, and multi-block integration tests. A scoreboard compares the design against a golden model every cycle and reports `UVM_ERROR` signatures. Some runs fail for infrastructure reasons, so infra noise is realistic. |
| **Coverage** (`coverage.py`) | Covergroups with coverpoints, auto range bins, crosses, transitions and ignore bins. |
| **Store** (`store.py`) | SQLite tables: commits, tests, runs, bins and per-run coverage. Ground-truth bug labels are stored separately and read only by the evaluator. |
| **Risk model** (`risk.py`) | Logistic regression (or GBT) over features built only from *past* commits plus what the new commit changed: decayed fail history, failed last commit, time since last failure, flaky rate, share of coverage in changed blocks, change size, runtime and breadth. Every prediction comes with readable reasons. |
| **Selection** (`select.py`) | An integer program solved exactly with SciPy's HiGHS solver. It maximises *(1-λ)·weighted coverage + λ·predicted failures* subject to *runtime ≤ budget*, and always re-runs jobs that failed on the last commit. Coverage in changed blocks counts more. A greedy solver is the fallback. Jobs are then ordered so failures surface early. |
| **Triage** (`engine.py`) | Normalises error messages, groups failures into problems, labels each NEW / RECURRING / known / infra, and finds suspect commits. |
| **Evaluation** (`evaluate.py`) | Walk-forward replay against baseline strategies. Reports new bugs caught, all root causes caught, failing jobs included, coverage kept, runtime and APFD. |

The design, data model and decisions are documented in
[ARCHITECTURE.md](regression_manager_agent%28rule-based%29/ARCHITECTURE.md), and the code review of the original
engine is in [ANALYSIS.md](ANALYSIS.md).

---

## Quick start

Requires Python 3.10.

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r "regression_manager_agent(rule-based)/requirements.txt"
cd "regression_manager_agent(rule-based)"
../.venv/bin/python -m regression_manager generate --commits 150     # ~10 s, builds output/regression_manager/regression.db
../.venv/bin/python -m regression_manager dashboard --touched counter comparator
```

All commands run from the `regression_manager_agent(rule-based)` folder. Add `--no-color` for plain text, or
`<command> -h` to see every flag of a command.

---

## Command reference

| Command | Purpose | Useful flags |
|---|---|---|
| `guide` | Step-by-step user guide (also shown with no command) | |
| `generate` | Simulate a commit history with full regressions | `--commits`, `--seed`, `--db` |
| `ingest <csv>` | Import a legacy per-cycle CSV into its own database | `--db` |
| `status` | Project health and per-block risk | |
| `select` | Plan jobs for a change or an existing commit | `--touched`, `--lines`, `--commit`, `--budget`, `--risk-weight`, `--model logreg/gbt/heuristic`, `--top`, `--json` |
| `triage` | Group a commit's failures into problems | `--commit` |
| `holes` | Coverage bins never hit | `--commit` |
| `evaluate` | Walk-forward trust check against baselines | `--budget` (several allowed), `--model`, `--warmup`, `--csv` |
| `dashboard` | Steps 2–7 on one screen | `--touched`, `--commit`, `--budget`, `--eval-budget`, `--no-eval`, `--top` |

`--budget` is a fraction of full-regression runtime, so `0.2` means 20%.

---

## Project layout

```
UST_Regression/
├── README.md
├── ANALYSIS.md                         code review of the original engine and the fixes made
├── data/                               legacy per-cycle CSV datasets (7 circuits)
├── docs/screenshots/                   terminal screenshots used in this README
└── regression_manager_agent(rule-based)/
    ├── ARCHITECTURE.md                 design, data model, results
    ├── requirements.txt
    ├── regression_manager/             the engine  (python -m regression_manager)
    │   ├── duts.py  testbench.py  coverage.py  generate.py  ingest.py  store.py
    │   ├── risk.py  select.py  engine.py  evaluate.py
    │   ├── cli.py  ui.py  views.py     terminal interface
    │   └── agent_tools.py              tools exposed to the chat agent
    ├── src/                            chat agent + original (v1) CSV engine
    ├── scripts/make_screenshots.py     regenerates docs/screenshots
    └── tests/                          pytest suite (81 tests)
```

---

## Chat agent and legacy engine

`src/agent.py` is a chat agent: Qwen3-8B through OpenRouter, using the `openai` SDK. You can ask it questions in
plain English, such as *"the counter changed, what should I run?"* or *"triage the last commit"*. It calls the same
engine through tools such as `plan_regression_run`, `triage_failures`, `find_coverage_holes` and
`evaluate_selection`.

It needs `OPENROUTER_API_KEY` in `regression_manager_agent(rule-based)/.env`.

```bash
cd "regression_manager_agent(rule-based)"
../.venv/bin/python src/agent.py
```

The original engine (`src/phase*.py`) is still available through the same agent. It selects rows from a single
CSV, and its known issues and their fixes are documented in [ANALYSIS.md](ANALYSIS.md).

---

## Tests

```bash
cd "regression_manager_agent(rule-based)"
../.venv/bin/python -m pytest tests -q
```

The suite has 81 tests. They cover:
- **Data and simulation:** golden models pass every test; every injected bug is detectable and attributed to the
  right cause; generation is deterministic.
- **No look-ahead:** features use only past commits.
- **Selection:** respects the budget and must-run jobs; the integer program is at least as good as greedy.
- **Engine and interface:** triage, coverage, the legacy importer, the agent tools, and the original CSV engine's
  bug fixes.

To regenerate the screenshots in this README:

```bash
cd "regression_manager_agent(rule-based)"
../.venv/bin/python scripts/make_screenshots.py
```

---

## Limitations and roadmap

- **Simulated data.** The history comes from behavioural models with injected bugs. Using it on a real project needs
  three adapters: JUnit XML from the simulator wrapper, coverage reports (`urg -format text` / `vcover report`), and
  LSF accounting for runtimes.
- **Module-level change awareness.** Mapping a diff to files and signals, and from there to coverage bins, would
  sharpen the plans.
- **Batch learning.** Next step: update the model online after every CI run, and use Thompson sampling to keep
  exploring jobs that haven't run in a while.
- **Seed management.** Retire seeds that add no new bins; mint new seeds for random tests that keep finding bugs.
- **Coverage closure.** Let the LLM propose constraint changes for open bins and confirm them by simulation.

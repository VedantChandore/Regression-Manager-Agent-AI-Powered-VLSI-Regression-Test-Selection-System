# Regression Manager — target architecture (v2, `regression_manager/`)

The original engine (`src/phase*.py`) treats **one CSV row (one clock cycle) as a "test"**, and the only data is a single
RTL commit. Without any history it cannot answer the question a regression manager has to answer:

> *A new RTL commit just landed. Which (test, seed) runs should I launch, in what order, within this compute budget,
> so that if the commit broke something we find out — and how sure are we?*

`regression_manager/` rebuilds the flow the way a verification team runs it: commits → regression runs → results database →
risk model + coverage model → budgeted selection → triage → feedback.

```
            ┌──────────────────────── data sources ────────────────────────┐
            │  regression_manager.generate   DUT models + bug-injecting commits +       │
            │                    UVM-style test library (directed/random)   │
            │  regression_manager.ingest     legacy CSVs (src/data/*.csv)               │
            │  (future)          JUnit XML, UCDB/URG text, LSF/CI logs      │
            └───────────────┬───────────────────────────────────────────────┘
                            ▼
                 regression_manager.store  (SQLite regression DB)
   commits · tests · runs(status, signature, runtime) · bins · run_bins · bug_truth*
                            │                         (*ground truth, evaluation only)
          ┌─────────────────┼──────────────────┬──────────────────────┐
          ▼                 ▼                  ▼                      ▼
   regression_manager.risk        regression_manager.coverage     regression_manager.triage          regression_manager.closure
   features from      covergroups:        signature buckets,     coverage holes
   history + diff,    coverpoints,        new vs known,          per covergroup,
   P(fail | commit)   crosses,            blame window           stimulus hints
   (logreg / GBT)     transitions
          └────────┬────────┘
                   ▼
            regression_manager.select   ILP (scipy.milp): max  (1-λ)·weighted-bin-coverage + λ·risk
                            s.t. runtime ≤ budget, must-run policy (prev failures)
                            + prioritised launch order (risk first, then coverage/sec)
                   │
                   ▼
            regression_manager.evaluate  walk-forward replay over history: bug recall, fail recall,
                             faulty-commit detection, coverage retained, runtime, APFD
                             vs baselines (random, coverage-only, history-only, full)
                   │
                   ▼
            regression_manager.agent_tools → src/tools.py → LLM agent (Qwen via OpenRouter, optional)
```

## Key design decisions

| Concern | v1 (src/) | v2 (regression_manager/) |
|---|---|---|
| Unit of selection | CSV row = one cycle | `(test, seed)` run spanning hundreds of cycles |
| History | 1 commit | N commits, full nightly regression per commit |
| Coverage | dedup of input tuples | covergroups: value bins, auto range bins, crosses, transitions, ignore bins |
| Failure signal | `result` column of the same row (leakage risk) | *predicted* from prior commits only; truth used only to score |
| Change awareness | none | commit → touched modules → bin weights + risk features |
| Optimiser | weighted dedup | exact ILP with budget + must-run, greedy fallback |
| Evaluation | coverage of the same data | walk-forward replay with escape/recall metrics and baselines |
| Flakiness | none | infra ERRORs separated from FAILs, flaky-rate feature |
| Triage | none | normalised signatures, new-vs-known buckets, suspect-commit window |

## Data model (`regression_manager/store.py`)

* `commits(idx, sha, author, message, touched_modules, files, lines_changed)`
* `tests(name, modules, kind, cycles, description)`
* `runs(commit_idx, test, seed, status ∈ {PASS, FAIL, ERROR}, signature, first_fail_cycle, cycles, runtime_s, root_cause*)`
* `bins(id, name, module, covergroup)` and `run_bins(run_id, bin_id)` — functional coverage per run
* `bug_truth(commit_idx, module, bug_id, event)` — introduced/fixed, **never read by the selector**

`root_cause` and `bug_truth` exist because the generator knows which injected bug produced each mismatch; real flows
fill them from bug-tracker links after triage. They are only used by `regression_manager.evaluate`.

## User flow

Run every command from the agent folder as `../.venv/bin/python -m regression_manager <command>`.
Running it with no command, or with `guide`, prints this guide in the terminal.

```
1 history  ➜  2 health  ➜  3 plan  ➜  4 launch  ➜  5 triage  ➜  6 coverage  ➜  7 trust
          ↺ every run's results flow back into the history, so the next plan is smarter
```

| # | Step | When | Command | What you get |
|---|---|---|---|---|
| 1 | history | once, then nightly | `generate --commits 150`, or `ingest <csv>` | results DB: commits × (test, seed) runs × coverage |
| 2 | health | start of the day | `status` | commit-health strip, per-block churn and fail rate |
| 3 | plan | a commit lands | `select --touched counter --budget 0.2`, or `select --commit 147` | ordered launch list within the budget, with a reason per run |
| 4 | launch | CI / compute farm | your simulator / LSF | run the list top-down, so likely failures come first |
| 5 | triage | results are back | `triage --commit 147` | NEW / RECURRING / known / infra buckets, plus suspect commits |
| 6 | coverage | before sign-off | `holes` | covergroup bins nothing has hit yet |
| 7 | trust | weekly, or after tuning | `evaluate --budget 0.1 0.2` | escapes vs random, coverage-only and full regression |

* `dashboard --touched counter comparator` shows health, plan, triage, holes and evaluation on one screen.
* `../.venv/bin/python src/agent.py` lets you ask the same engine in plain English (needs `OPENROUTER_API_KEY`).
* Each command ends with a "next ▸" hint pointing to the following step. `--no-color` gives plain text.

## Results (generated history: 150 commits, 46 candidate runs per commit, 29 injected bugs)

Walk-forward over 130 commits (first 20 are warm-up); 52 had failures and 23 introduced a new bug.
Regression Manager uses the logistic risk model plus the ILP solver, and the policy re-runs known failures.

| Budget | Strategy | New bugs caught | Root causes caught | Failing runs caught | Coverage kept | Runtime | APFD |
|---|---|---|---|---|---|---|---|
| 10% | **Regression Manager** | 91% | 97% | 43% | 85% | 10% | 0.964 |
| 10% | random | 82% | 79% | 16% | 78% | 10% | 0.903 |
| 20% | **Regression Manager** | **100%** | 98% | 68% | 92% | 20% | 0.965 |
| 20% | random | 95% | 92% | 25% | 94% | 20% | 0.897 |
| 20% | history only | 70% | 86% | 47% | 61% | 20% | 0.953 |
| any | coverage only (v1-style) | 91% | 96% | 14% | 100% | 5% | 0.927 |
| — | full regression | 100% | 100% | 100% | 100% | 100% | 0.967 |

What these numbers show:
* **Full coverage does not mean every bug is caught.** The coverage-only suite closes every bin using 5% of the runtime,
  yet it still lets 9% of new bugs escape. Those bugs need sequences, such as the 3rd consecutive toggle or a natural
  counter wrap, that a single covergroup bin does not capture.
* **Change awareness and history are complementary.** History alone misses new bugs. Coverage alone misses bugs that
  need repeated or deep stimulus. Combining them reaches 100% at a 20% budget.
* With GBT instead of logistic regression, APFD rises to 0.977 but the new-bug catch rate drops to 91%. Logistic
  regression stays the default because it also gives readable reasons.
* Caveat: the data is simulated, and 23 bug-introducing commits is a small sample. Treat this as a validated method and
  harness, not a production accuracy claim. Real data comes through the adapters below.

## Next steps (not built yet)

1. Real adapters: JUnit XML from the simulator wrapper, `urg -format text` / `vcover report` coverage, LSF accounting
   for runtime.
2. Change awareness at signal/file granularity (diff → hierarchy → bins via the coverage DB), not just module.
3. Online learning: update the model after every CI run; Thompson sampling to keep exploring stale tests.
4. Seed management: retire seeds that add no new bins, mint new seeds for random tests that keep finding bugs.
5. Coverage closure: LLM proposes constraint changes for holes, the generator validates them by simulation.

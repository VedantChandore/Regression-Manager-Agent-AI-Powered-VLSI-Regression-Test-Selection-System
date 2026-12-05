# Regression Manager Agent — Code Analysis & Run Report

_Analysis date: 2026-12-04 · Code state: `main` @ 873adf0 + uncommitted working-tree changes_

This document is a working base for discussing next-step improvements. Every finding below was
**reproduced by running the code**, not just inferred from reading it.

---

> **2026-12-05 — v2 engine:** the roadmap in §8 is now partly implemented in `regression_manager_agent(rule-based)/regression_manager/`
> (regression DB, covergroup coverage, history-based risk model, ILP selection, triage, walk-forward evaluation).
> See `regression_manager_agent(rule-based)/ARCHITECTURE.md` for the design and results.

## 0. Fix status (updated 2026-12-04, same day)

Sections 4–6 describe the code **before** these fixes. They are kept as the record of what was wrong.
A regression test now covers each fixed bug: `tests/test_pipeline.py`, 49 tests, all passing
(`../.venv/bin/python -m pytest tests -q`, run from the agent folder).

| Bug | Status | What changed |
|---|---|---|
| C1 label leakage | ✅ fixed | Pin roles are now detected **by column name** (`detect_column_roles`), never by fail rate. `q`, `act_*` and `Actual*` are outcomes. `fail_count_norm` now counts only *prior* fails, because the old value included the row's own result. |
| C2 result in state | ✅ fixed | A coverage bin is now **inputs + expected (`exp_*`) + previous state**. Observed outputs and the result are never part of it. New `state_key` column, e.g. `j=1\|k=0\|rst=1\|prev_q=0`. |
| C3 NaN states | ✅ fixed | Only numeric columns are used, and cell values are normalised (NaN → `"NA"`, 1.0 → 1). |
| C4 empty universe = success | ✅ fixed | Greedy raises a clear `ValueError`. The objective treats an empty universe as coverage 0, so the run is infeasible. The summary no longer prints "✓ covered". |
| C5 header rows | ✅ fixed | Rows where most cells equal their own column name are stripped **before** column renaming. This removed 4 hidden rows in each of comparator and counter. |
| C6 file_row | ✅ fixed | `file_row` is now the **physical CSV line number** (the header is line 1). |
| C7 multi-bit inputs | ✅ fixed | Numeric columns with ≤32 distinct values are used directly. Wider columns are binned into boundary + quantile bins. |
| C8 sequential state | ✅ fixed | `prev_<pin>` is derived per seed for q/count/state outputs (−1 = start of sequence). JK coverage is now over transitions. |
| C9 "set-cover" wording | ✅ docstring corrected (it is per-bin deduplication) | — |
| C10 runtime = timestamp | ✅ fixed | `runtime_cost` is each test's share of total suite runtime (sums to 1). It uses `test_runtime`, or equal cost when that is missing. `time_budget` therefore means a fraction of the full regression time. |
| C11 JK-only critical combos | ✅ fixed | A critical combo is any stimulus bin with a historical FAIL, for every circuit. |
| C12 low fail capture | ⏸ open | A design question rather than a bug. Kept for the improvements discussion. |
| A1 substring routing | ✅ fixed | Aliases match whole words only. |
| A2 summary "auto" | ✅ fixed | Falls back to the most recent selection. |
| A3 missing datasets | ✅ fixed | Subtractor and comparator added to the aliases, the system prompt and the help screen. |
| A4 bad tool args | ✅ fixed | Unknown keys are dropped and reported. Errors come back as `{"success": false}`. |
| A7 DUT name | ✅ fixed | The name comes from the CSV filename. |
| A5 stale cache, A6 PDF-keyword hijack | ⏸ open | Low impact. |
| Benchmark winner/uplift ignoring feasibility | ✅ fixed | The summarizer only treats runs that meet `c_min` as winners or as "best engine". |
| `.env` committed | ⚠️ **user action** | Rotate the OpenRouter key, then run `git rm --cached` on the file. |

**Results after the fixes** (greedy, 100% target):

| Dataset | Rows | Coverage bins (cols) | Selected | Reduction |
|---|---|---|---|---|
| jk_flipflop | 750 | 20 (j,k,rst,prev_q) | 20 | 97% |
| t_ff | 920 | 8 (T,rst,exp_Q,prev_Q) | 8 | 99% |
| half_adder | 1000 | 8 (A,B,rst,exp_sum,exp_carry) | 8 | 99% |
| reg_counter | 250 | 29 (Input_Enable,Expected_Count) | 29 | 88% (was 0%) |
| reg_downcounter | 50 | 16 (Expected) | 16 | 68% (was a false "1/0") |
| 4bit_subtractor | 500 | 216 (A,B,Expected) | 216 | 57% (was a false "0/0") |
| reg_comparator | 1280 | 256 (A,B,Exp*) | 256 | 80% (header row no longer selected) |

**Other effects of the fixes:**
- JK's historical fail rate per bin now shows the bug model directly. Toggle (J=K=1) fails 100%. Set from Q=0 fails 63%. Reset fails 25–35%.
- `is_critical` is no longer identical to FAIL.
- Benchmark on all 7 datasets: hybrid HCR = 1.0. It picks greedy on 6 datasets and the feasible budget-0.8 run on T-FF.
- ⚠️ **Behaviour changes**:
  - Row IDs, state counts (JK 12 → 20) and budget semantics all differ from earlier PDFs, the `context/` documents and `output/accuracy/*latest*`.
  - Those artifacts were **not** regenerated.

---

## 1. Problem statement

**As stated (project docx + `context/`):** regression suites for digital circuits grow ~20% per chip
generation, and each RTL change can mean a full re-run. The goal is to automatically pick the
**smallest set of tests that still covers every important circuit behaviour and catches every known fault**.
It should work for any circuit, give the same answer every time with a reason for each pick, and be usable
through plain-English questions.

**The real underlying problem** has three parts:
1. **Bug detection:** which tests are likely to fail on the *next* RTL change?
2. **Coverage:** which tests exercise behaviour that nothing else exercises?
3. **Redundancy:** which tests are duplicates?

Keep this framing in mind: in a real regression flow you choose tests **before** you run them, on a new
RTL version, so you don't yet know their results.

---

## 2. Repository map

```
UST_Regression/
├── data/                                  7 circuit CSVs (the real input)
│   ├── jk_flipflop.csv        750 rows   j,k,rst,q,result,seed,sim_time,coverage,...
│   ├── t_ff_dataset.csv       920 rows   T,rst,prev_Q,exp_Q,act_Q,pass_fail,...
│   ├── half_adder_dataset.csv 1000 rows  all PASS
│   ├── reg_counter.csv        250 rows   Input_Enable, Expected/Actual_Count
│   ├── reg_downcounter.csv     50 rows   Expected/Actual (multi-bit), 1 FAIL
│   ├── 4bit_subtractor_data.csv 500 rows all PASS, multi-bit A/B
│   └── reg_comparator_data.csv 1284 rows all PASS, multi-bit A/B, 4 embedded header rows
├── context/                               comparison write-ups (vs "VIIT" approach), professor notes
└── regression_manager_agent(rule-based)/
    ├── src/
    │   ├── phase1_data_loading.py         load, normalise column names, strip header rows, stats
    │   ├── phase2_3_feature_engineering.py feature columns, guess which pins are inputs/outputs, coverage_set
    │   ├── phase5_6_test_selection_agent.py scoring, greedy / top-k / budgeted, objective J(S)
    │   ├── tools.py                       wraps pipeline as 8 LLM tools + hybrid meta + PDF report
    │   ├── agent.py                       terminal chat agent (Qwen3-8B via OpenRouter) + --quick mode
    │   ├── main.py                        non-LLM CLI entry point
    │   ├── benchmark_hybrid_accuracy.py   runs all methods on all datasets → JSONL/CSV
    │   ├── summarize_benchmark_results.py "regret" / HCR summary → markdown report
    │   └── test_agent.py                  OpenRouter connectivity smoke script (NOT unit tests)
    ├── output/accuracy, output/reports    past benchmark output + 4 generated PDFs (T-FF)
    ├── tp.py                              unrelated (Banker's-algorithm snippet)
    └── .env                               OPENROUTER_API_KEY (tracked in git, see §8)
```

There is **no machine-learning model** anywhere in the code. The memory notes and early plans mention
Random Forest/XGBoost, but they were never built. `scikit-learn`, `seaborn` and `joblib` are in
`requirements.txt` but never imported. The "AI" is the LLM chat front-end plus an optional LLM step
that proposes candidate test sets.

---

## 3. How the system works

### Layer 1: the deterministic engine (`main.py` → phases)

| Phase | File | What it actually does |
|---|---|---|
| 1 Load | [phase1_data_loading.py](regression_manager_agent(rule-based)/src/phase1_data_loading.py) | Reads the CSV and maps column names onto `result`/`coverage`/`sim_time`. Drops rows whose `result` equals the literal string `"result"`, then numbers rows 1..N in `file_row`. |
| 2/3 Features | [phase2_3_feature_engineering.py](regression_manager_agent(rule-based)/src/phase2_3_feature_engineering.py) | Takes every 0/1 column as a pin. Calls a pin an "input" if the FAIL rate differs by more than 5% between its values, else an "output". Builds `fail_rate_combo` (FAIL rate per input combination), `is_critical = fail_rate_combo>0`, `runtime_cost` (from `sim_time`) and `coverage_set = {(pins…, result)}`. |
| 5 Score | [phase5_6…:221](regression_manager_agent(rule-based)/src/phase5_6_test_selection_agent.py:221) | `0.30·coverage + 0.30·fail_rate_combo + 0.15·fail_count + 0.20·is_critical − 0.05·runtime`, then min-max scaled to 0..1. |
| 6 Select | [phase5_6…:305](regression_manager_agent(rule-based)/src/phase5_6_test_selection_agent.py:305) | **greedy:** go through rows by score and keep the first row seen for each new state tuple. **top-k:** the k highest scores. **budgeted:** sort by score/runtime and add rows until the budget is full. |

### Layer 2: the LLM agent (`agent.py` + `tools.py`)
- The chat loop calls `qwen/qwen3-8b` on OpenRouter with 8 tools, for up to 5 tool rounds per turn.
- Keyword routing (`_infer_dataset_from_text`) forces a dataset path based on words in the message.
- **Hybrid meta-selection** ([tools.py:1173](regression_manager_agent(rule-based)/src/tools.py:1173)):
  1. Build three engine candidates (greedy, top-k, budgeted).
  2. Optionally ask the LLM for row sets.
  3. Add an intersection candidate.
  4. Score every candidate with `J = 0.40·C + 0.25·F + 0.20·K − 0.10·R − 0.05·T`, discarding any with coverage below `c_min`.
- **PDF report:** the LLM writes the narrative sections as JSON and `reportlab` renders the PDF.
- `agent.py --quick <csv>` runs greedy with no LLM.

---

## 4. Run results (all 7 datasets, greedy mode, no LLM)

Commands used: `python main.py -d ../../data/<file>.csv`, `tools.py` CLI, `agent.py --quick`, and
`benchmark_hybrid_accuracy.py` (output written to a scratch directory, so the repo's `output/` was not touched).

| Dataset | Rows | Universe | Selected | Reported | Reality |
|---|---|---|---|---|---|
| jk_flipflop | 750 | 12 | 12 | 100% | Works, but the "states" include the result, and `q` is counted as an input (see C1) |
| t_ff | 920 | 12 | 12 | 100% | `exp_Q`/`act_Q` are counted as **inputs**, so the expected-vs-actual label leaks in |
| half_adder | 1000 | 8 | 8 | 100% | Plausible. The dataset has no FAILs, so bug detection can't be tested |
| reg_counter | 250 | **250** | **250** | 100% | **0% reduction.** A NaN bug makes every row its own state (C3) |
| reg_downcounter | 50 | **0** | 1 | "1/0 (100%) ✓ All states covered" | **False claim.** There are no 0/1 columns, so the fallback silently returns the top-1 row (C4) |
| 4bit_subtractor | 500 | **0** | 1 | "0/0 ✓ All states covered" | Same false claim. A/B values are ignored entirely |
| reg_comparator | 1284 | 4 | 4 | 100% | **One selected row is an embedded header row** (`result="PassFail"`, row 1028) (C5). A/B values ignored |

JK top-k (k=20) returns **20 FAIL rows** covering 4 of 12 states. JK budgeted (0.6) returns 17 FAIL rows,
all at the first simulation timestep (lowest `sim_time` counts as cheapest).

Hybrid on JK (no LLM key): winner = `engine_greedy`, objective 0.6047. Top-k and budgeted are both ruled out
by the `c_min=1.0` rule.

**Fresh benchmark on all 7 datasets** (the saved report used only 3):
- greedy keeps 85.7% of runs within the coverage rule.
- hybrid's uplift over the best engine is **−0.129**, so it does worse than greedy alone.
- The "winner" for 4bit_subtractor is an infeasible budgeted run with objective −0.10.
- The saved `accuracy_report_latest.md` (HCR 1.000, regret 0) holds only because it covered the 3 easy datasets.

---

## 5. What's genuinely good

- **Clean phased structure** with legible, well-commented modules and backward-compatible features.
- **A deterministic core with an LLM shell is the right architecture.** The LLM never decides coverage. It only proposes, and
  a deterministic verifier decides (`rank_candidate_sets`). This is defensible for signoff.
- **Earlier bugs were found and fixed**, and the fixes are documented in the docstrings: the 1−∏(1−c) coverage saturation,
  the TOGGLE-only criticality flag, and timestamp-as-runtime.
- **The JK dataset holds a real signal.** TOGGLE (J=K=1) fails 88/88, SET (J=1,K=0) fails 57/91, and RESET (J=0,K=1) fails 19/87.
  The tool correctly ranks these as critical.
- Good UX touches: column-name aliasing, `file_row` traceability intent, the PDF report, and the benchmark/regret framework.

---

## 6. Correctness issues (verified)

| # | Severity | Issue | Where | Evidence |
|---|---|---|---|---|
| **C1** | 🔴 Critical | **Label leakage / circular scoring.** The input-vs-output guess uses the FAIL rate, so the output `q` (JK), and `exp_Q`/`act_Q` (T-FF), get classed as **inputs**. `fail_rate_combo` is then computed per (inputs + output), and every such combo is 100% PASS or 100% FAIL. So **`is_critical` equals `result=="FAIL"` exactly**. The score is mostly "did this row fail", which is only known after running the test. | [phase2_3…:113-124](regression_manager_agent(rule-based)/src/phase2_3_feature_engineering.py:113), [:240-265](regression_manager_agent(rule-based)/src/phase2_3_feature_engineering.py:240) | `is_critical == (result=="FAIL")` → `True` on JK, T-FF, half-adder, subtractor |
| **C2** | 🔴 Critical (conceptual) | **The state universe includes `result`,** so (J=1,K=1,Q=0,FAIL) and (…,PASS) count as two separate "coverage states". Coverage is defined by outcomes, not stimulus. On a new RTL version you cannot know which state a test will land in. | [phase2_3…:286-291](regression_manager_agent(rule-based)/src/phase2_3_feature_engineering.py:286) | — |
| **C3** | 🔴 High | **NaN in state tuples breaks deduplication.** A string column such as `TestName` passes the "binary" check: after `to_numeric` + `dropna` it is empty, and `.all()` on an empty series is True. It is then coerced to NaN. NaN≠NaN, so every tuple is unique. | [phase2_3…:103-107](regression_manager_agent(rule-based)/src/phase2_3_feature_engineering.py:103), [:182](regression_manager_agent(rule-based)/src/phase2_3_feature_engineering.py:182) | reg_counter universe = 250, example state `(1, nan, 0, 'FAIL')` |
| **C4** | 🔴 High | **An empty universe reports success.** When no 0/1 columns exist, greedy returns the top-1 row, and the summary prints "✓ All functional states covered" with 1/0 or 0/0. The objective computes coverage as 1/max(0,1)=1.0, so the run counts as *feasible*. | [phase5_6…:343-345](regression_manager_agent(rule-based)/src/phase5_6_test_selection_agent.py:343), [:766-771](regression_manager_agent(rule-based)/src/phase5_6_test_selection_agent.py:766) | downcounter, subtractor |
| **C5** | 🟠 High | **Header-row stripping only matches the literal `"result"`.** The comparator's embedded headers say `PassFail`, so 4 header rows stay in the data and one is *selected* as a test. | [phase1…:112](regression_manager_agent(rule-based)/src/phase1_data_loading.py:112) | selected row 1028, `result=PassFail` |
| **C6** | 🟠 High | **`file_row` does not match CSV line numbers.** Rows are renumbered after the header rows are removed, so JK `file_row 313` (seed 21, J=1,K=0,FAIL) is actually at CSV line 334, and CSV line 313 is a different test. The traceability claim is broken. | [phase1…:337-338](regression_manager_agent(rule-based)/src/phase1_data_loading.py:337) | verified by direct comparison |
| **C7** | 🟠 Medium | **Multi-bit / numeric inputs are invisible.** Only 0/1 columns count as state, so A,B (4-bit), Expected/Actual counts and prev_Q-style values are ignored. The counter, downcounter, subtractor and comparator therefore get meaningless universes. | `_infer_input_output_cols`, `_detect_state_columns` | — |
| **C8** | 🟠 Medium | **Sequential circuits are modelled as combinational.** A JK flip-flop's behaviour is a *transition* (prev_Q, J, K → Q). The code ignores prev_Q, which gives 12 "states" where the data actually has **24 distinct transitions**. | design | probe: 24 transitions vs 12 states |
| **C9** | 🟡 Medium | **"Greedy set-cover" is really per-state deduplication.** Each row covers exactly one tuple, so the greedy loop just keeps the top-scored row per unique tuple. "Minimum set" is then trivially \|universe\|. The "provably optimal" wording in `context/` overstates it. | [phase5_6…:353-359](regression_manager_agent(rule-based)/src/phase5_6_test_selection_agent.py:353) | — |
| **C10** | 🟡 Medium | **Runtime is a timestamp.** `test_runtime` is all 0, so `runtime_cost = sim_time/max`. Budgeted mode then favours first-cycle tests (coverage 37.5%), and the "Total runtime cost" figures mean nothing. | [phase2_3…:269-283](regression_manager_agent(rule-based)/src/phase2_3_feature_engineering.py:269) | JK budgeted picks all `coverage_norm=0.375` |
| **C11** | 🟡 Medium | **Critical-combo metric is hard-coded to JK** (`["j","k","rst"]`). It reports 1/1 for T-FF (using only `rst`) and nothing for other circuits. The K term in the objective is therefore inconsistent across circuits. | [phase5_6…:726](regression_manager_agent(rule-based)/src/phase5_6_test_selection_agent.py:726) | — |
| **C12** | 🟡 Medium | **Fail capture is low and nothing flags it.** JK greedy keeps 4 of 164 FAIL rows (**2.4%**), and the objective accepts that. It keeps one example per failing state, not one per failing seed/scenario. | objective | benchmark `fail_capture_ratio` 0.024 |

### Agent / tools bugs
| # | Issue | Where |
|---|---|---|
| A1 | **Substring dataset routing.** `"ha"` (half adder) matches "w**ha**t", "t**ha**t" and "**ha**ve", and `"counter"` matches "en**counter**". The match **overrides** the path the LLM chose. Verified: "What does the subtractor dataset look like?" → half_adder. | [agent.py:31-52](regression_manager_agent(rule-based)/src/agent.py:31), [:918-926](regression_manager_agent(rule-based)/src/agent.py:918) |
| A2 | `get_selection_summary()` defaults `dut_name="auto"` and looks for the cache key `"auto:"`, which never exists. It always fails unless the LLM passes the exact name. | [tools.py:306-323](regression_manager_agent(rule-based)/src/tools.py:306) |
| A3 | Subtractor and comparator datasets are missing from the alias list and from the system prompt. | agent.py |
| A4 | `execute_tool(**arguments)`: unknown keys from the LLM raise a TypeError outside the tool's own try/except. | [tools.py:1661](regression_manager_agent(rule-based)/src/tools.py:1661) |
| A5 | The `_cache` key is `dut:path`, so an edited CSV is never reloaded within a session. The cache is also process-global. | tools.py:105 |
| A6 | The PDF shortcut is triggered by the keywords "report" + "generate"/"make"/…, which can hijack ordinary questions such as "make sense of this report". | [agent.py:331](regression_manager_agent(rule-based)/src/agent.py:331) |
| A7 | `main.py --dut-name` defaults to `jk_flip_flop`, so every dataset's summary is labelled "jk_flip_flop". | [main.py:111](regression_manager_agent(rule-based)/src/main.py:111) |

### Evaluation / benchmark issues
- With `c_min=1.0` only greedy can ever pass the coverage rule, so **hybrid always equals greedy**. The "HCR=1.0, regret=0"
  headline is true by construction, not evidence of quality.
- The LLM step is **off** by default in the benchmark (`--hybrid-llm-auto` not set). The LLM half of "hybrid" was not measured.
- "Regret" is measured against the best candidate *in the same pool*, not against a real optimum or ground truth.
- **No predictive evaluation exists.** The data has a single `rtl_version` (v1.0) and a single commit. Nothing tests "pick on
  version N, measure bugs caught on version N+1", which is the actual job.

---

## 7. Engineering / hygiene

- **🔐 Secret in git:** `regression_manager_agent(rule-based)/.env` is **tracked** (added in commit `17d5427`)
  even though `.gitignore` lists `.env`. A GitHub `origin` is configured. If that commit was pushed, **rotate the
  OpenRouter key**, then `git rm --cached` the file and scrub the history.
- `__pycache__/*.pyc` files are tracked in git.
- Personal and unrelated files sit in the project folder (resume PDF, FDP PDF, `tp.py`). Don't let them get committed.
- **No unit tests.** `test_agent.py` is a network smoke script. Each bug in §6 could become a pytest regression test.
- Two copies of `jk_flipflop.csv` exist (`data/` and the agent folder), and some code paths default to the agent-folder copy.
- `_infer_input_output_cols` runs twice per feature build. Row-wise `df.apply` is used where a vectorised merge would do.
- About 1,700 lines of uncommitted changes (hybrid, PDF, UI redesign) are not yet committed.

---

## 8. Directions for advanced improvements (for discussion)

Roughly ordered by impact.

### Make it honest (fix before adding features)
1. **Separate stimulus from outcome.** Define coverage over *stimulus/transition bins*, e.g. `(prev_Q, J, K, RST)`, with no `result` and no `q`.
   Treat `result` as the **label to predict**. Let the user or a config declare inputs and outputs instead of guessing from fail rate.
2. **Fail loudly on an empty or broken universe.** Strip all embedded header rows, keep the original CSV line number, and bin multi-bit columns
   (min/max/zero/boundary/random bins, like SystemVerilog covergroups).
3. Add pytest cases covering the 7 datasets as golden fixtures, one per bug above.

### Make it predictive (the actual "AI" value)
4. **Model of how likely each test is to fail.** Train on history from many RTL versions/commits, using stimulus bins, recent fail history, code-churn
   overlap and seed as features. Rank by predicted failure probability. This needs data with several versions; generating JK/T-FF RTL
   variants with injected bugs (mutation testing) would supply it.
5. **Change-aware selection.** Map RTL diff → affected signals/modules → tests that touch them (from coverage DBs). This is how industry tools
   do it (Synopsys VSO.ai, Cadence Verisium).
6. **Multi-objective optimisation.** Replace "dedup + weights" with real weighted set-cover / ILP (e.g. OR-Tools CP-SAT), or a
   Pareto front of coverage, fault detection and runtime. Report bug-detection *recall* against a held-out version.
7. **Online / bandit selection:** CI feedback updates fail probabilities after every run (Thompson sampling over tests).

### Make it real-world
8. Ingest real coverage databases (UCDB/VDB/URG text output) and real wall-clock runtimes instead of synthetic CSVs.
9. Treat a test as a (testname, seed) pair spanning many cycles, not a single CSV row/timestep. Today a "test" is really one clock cycle.
10. Agent layer: an LLM that explains failures by clustering FAIL signatures and can generate *new* stimulus for uncovered bins
    (coverage-closure assistant). Replace keyword routing with a proper `select_dataset` tool.
11. Packaging: a pytest suite, a config file per DUT, a REST/CLI wrapper, removing the secret, and CI.

---

### Appendix: reproduce
```bash
cd "regression_manager_agent(rule-based)/src"
../../.venv/bin/python main.py -d ../../data/jk_flipflop.csv                    # greedy
../../.venv/bin/python main.py -d ../../data/jk_flipflop.csv --mode top_k --k 20
../../.venv/bin/python agent.py --quick data/t_ff_dataset.csv                   # no-LLM UI
../../.venv/bin/python benchmark_hybrid_accuracy.py --output-dir /tmp/bench     # all 7 datasets
```
The interactive LLM agent (`python agent.py`) was **not** run, to avoid spending the user's OpenRouter credits/key.
Everything beneath it, the tool layer included, was exercised directly.

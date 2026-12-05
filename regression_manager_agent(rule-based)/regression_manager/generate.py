"""
Regression-history generator (the data source).

Simulates a project's life: a stream of commits, each touching one or two RTL blocks (or only
testbench/docs). RTL commits sometimes introduce a bug (one of the block's mutations) and
sometimes fix bugs that are live in the block they touch. After every commit the *full*
nightly regression is run — every (test, seed) — and the results plus coverage go into the DB.

That full-regression history is what a real team has in its results database, and it gives
the evaluator ground truth: for any commit we know what a selective run would have missed.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

from .duts import ALL_BUGS, DUTS
from .store import RegressionDB
from .testbench import TESTS, candidates, run

AUTHORS = ["asha", "ben", "chen", "dmitri", "elena", "farid"]
RTL_MSGS = ["{m}: refactor next-state logic", "{m}: timing fix on critical path", "{m}: lint cleanup",
            "{m}: add clock-gating enable", "{m}: rework reset tree", "{m}: optimise area",
            "{m}: align with spec rev {n}", "{m}: fix CDC waiver", "{m}: rename internal signals"]
TB_MSGS = ["tb: bump UVM version", "tb: improve scoreboard logging", "tb: add assertions to monitor"]
DOC_MSGS = ["docs: update verification plan", "docs: fix typos in spec", "ci: tweak farm queue"]

# How often each block is edited (counter and the FFs churn most).
MODULE_WEIGHTS = {"counter": 3, "jk_ff": 2, "t_ff": 2, "comparator": 1.5, "subtractor": 1.5}


def generate(db_path: str | Path, n_commits: int = 120, seed: int = 7,
             p_introduce: float = 0.2, p_fix: float = 0.5, p_react: float = 0.45,
             overwrite: bool = True, progress=None) -> Dict:
    """p_introduce: chance an RTL edit to a block injects one of its bugs.
    p_fix: chance an unrelated edit to a block also fixes a live bug there.
    p_react: chance per commit that a developer pushes a targeted fix for a live bug
    (models the team reacting to the nightly failure)."""
    db_path = Path(db_path)
    if overwrite and db_path.exists():
        db_path.unlink()
    db = RegressionDB(db_path)
    rng = random.Random(seed)

    for t in TESTS.values():
        db.add_test(t.name, t.modules, t.kind, t.cycles, t.seeds, t.description)
    for d in DUTS.values():
        db.add_bins(d.covergroup.all_bins())   # full coverage universe, including holes
    db.set_meta(source="regression_manager.generate", n_commits=n_commits, seed=seed,
                p_introduce=p_introduce, p_fix=p_fix, p_react=p_react)

    mods, weights = list(MODULE_WEIGHTS), list(MODULE_WEIGHTS.values())
    active: set = set()
    stats = {"introduced": 0, "fixed": 0, "runs": 0, "fail_runs": 0, "error_runs": 0}

    for idx in (progress(range(n_commits)) if progress else range(n_commits)):
        touched: List[str] = []
        target = None
        if idx > 0 and active and rng.random() < p_react:
            target = rng.choice(sorted(active))
            kind, touched = "rtl", [ALL_BUGS[target].module]
            msg = f"{touched[0]}: fix failing nightly tests"
        elif idx == 0:
            msg, kind = "initial import of verified RTL", "rtl"
            touched = list(MODULE_WEIGHTS)
        else:
            kind = rng.choices(["rtl", "tb", "doc"], [0.72, 0.14, 0.14])[0]
            if kind == "rtl":
                touched = list(dict.fromkeys(rng.choices(mods, weights, k=1 if rng.random() < 0.8 else 2)))
                msg = rng.choice(RTL_MSGS).format(m=touched[0], n=rng.randint(2, 9))
            else:
                msg = rng.choice(TB_MSGS if kind == "tb" else DOC_MSGS)

        if idx > 0:
            for m in touched:
                fixed_now = set()
                for b in sorted(x for x in active if ALL_BUGS[x].module == m):
                    if b == target or rng.random() < p_fix:
                        active.discard(b)
                        fixed_now.add(b)
                        db.add_bug_event(idx, m, b, "fixed")
                        stats["fixed"] += 1
                dormant = [b.id for b in DUTS[m].bugs if b.id not in active | fixed_now]
                if dormant and rng.random() < p_introduce:
                    b = rng.choice(dormant)
                    active.add(b)
                    db.add_bug_event(idx, m, b, "introduced")
                    stats["introduced"] += 1

        files = [DUTS[m].file for m in touched] or (["tb/env.sv"] if kind == "tb" else ["docs/vplan.md"])
        lines = int(rng.lognormvariate(3.2, 0.9)) + 1
        db.add_commit(idx, f"{rng.getrandbits(40):010x}", rng.choice(AUTHORS), msg, touched, files, lines)

        run_rng = random.Random(f"{seed}:{idx}")
        for test, s in candidates():
            mods_t = TESTS[test].modules
            rel = frozenset(b for b in active if ALL_BUGS[b].module in mods_t)
            r = run(test, s, rel, run_rng)
            db.add_run(idx, test, s, r.status, r.signature, r.first_fail_cycle, r.cycles,
                       round(r.runtime_s, 2), r.root_cause, r.bins)
            stats["runs"] += 1
            stats["fail_runs"] += r.status == "FAIL"
            stats["error_runs"] += r.status == "ERROR"
        db.commit()

    stats["active_bugs_at_head"] = sorted(active)
    stats["db"] = str(db_path)
    db.close()
    return stats

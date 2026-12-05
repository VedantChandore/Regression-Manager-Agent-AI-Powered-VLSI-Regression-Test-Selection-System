"""
Tests for the v2 engine (regression_manager/). Run from the agent folder:

    ../.venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regression_manager.coverage import Coverpoint, Covergroup, Cross, Transition, values  # noqa: E402
from regression_manager.duts import ALL_BUGS, DUTS  # noqa: E402
from regression_manager.engine import coverage_holes, normalise_signature, plan_regression, triage  # noqa: E402
from regression_manager.evaluate import evaluate  # noqa: E402
from regression_manager.generate import generate  # noqa: E402
from regression_manager.risk import FEATURES, RiskModel, build_features  # noqa: E402
from regression_manager.select import select  # noqa: E402
from regression_manager.store import RegressionDB  # noqa: E402
from regression_manager.testbench import TESTS, simulate  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("regression_manager") / "r.db"
    generate(path, n_commits=45, seed=3)
    d = RegressionDB(path)
    yield d
    d.close()


@pytest.fixture(scope="module")
def feats(db):
    return build_features(db)


# ── coverage model ──────────────────────────────────────────────────────────

def test_covergroup_bins_crosses_transitions():
    cg = Covergroup("m", "cg",
                    points=[Coverpoint("a", "a", values(0, 1)), Coverpoint("b", "b", values(0, 1))],
                    crosses=[Cross("ab", ("a", "b"), ignore=frozenset({("1", "1")}))],
                    transitions=[Transition("ta", "a", ((0, 1),))])
    universe = set(cg.all_bins())
    assert "m.cg.ab[1,1]" not in universe and "m.cg.ab[0,1]" in universe
    hits = cg.sample([{"a": 0, "b": 1}, {"a": 1, "b": 1}])
    assert hits <= universe
    assert {"m.cg.ab[0,1]", "m.cg.ta[0->1]"} <= hits
    assert "m.cg.ab[1,1]" not in hits


def test_every_dut_bin_is_reachable_by_the_test_library():
    hit = set()
    for t in TESTS.values():
        for s in t.seeds:
            hit |= simulate(t.name, s, frozenset()).bins
    for d in DUTS.values():
        assert set(d.covergroup.all_bins()) <= hit, d.name


# ── DUT models and testbench ────────────────────────────────────────────────

def test_golden_rtl_passes_everything():
    for t in TESTS.values():
        for s in t.seeds:
            r = simulate(t.name, s, frozenset())
            assert r.status == "PASS", (t.name, s, r.signature)


@pytest.mark.parametrize("bug", sorted(ALL_BUGS))
def test_every_injected_bug_is_detectable_and_attributed(bug):
    caught = [(t.name, s) for t in TESTS.values() if ALL_BUGS[bug].module in t.modules for s in t.seeds
              if simulate(t.name, s, frozenset({bug})).status == "FAIL"]
    assert caught, f"{bug} is never detected"
    for t, s in caught:
        assert simulate(t, s, frozenset({bug})).root_cause == bug


def test_bugs_do_not_leak_into_other_blocks():
    bug = "cmp_max_min"
    for t in TESTS.values():
        if "comparator" not in t.modules:
            assert simulate(t.name, t.seeds[0], frozenset({bug})).status == "PASS"


# ── data source / store ─────────────────────────────────────────────────────

def test_generation_is_deterministic(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    generate(a, n_commits=8, seed=11)
    generate(b, n_commits=8, seed=11)
    ra, rb = RegressionDB(a).runs(truth=True), RegressionDB(b).runs(truth=True)
    cols = ["commit_idx", "key", "status", "signature", "runtime_s", "root_cause"]
    assert ra[cols].equals(rb[cols])


def test_db_contents(db):
    runs = db.runs()
    n_cands = sum(len(t.seeds) for t in TESTS.values())
    assert len(runs) == 45 * n_cands
    assert set(runs.status) <= {"PASS", "FAIL", "ERROR"}
    assert "root_cause" not in runs.columns            # hidden unless truth=True
    assert (db.runs(truth=True).query("status == 'FAIL'").root_cause.notna()).all()
    errs = runs[runs.status == "ERROR"]
    assert all(len(b) == 0 for b in db.run_bins(errs.id).values())   # killed runs dump no coverage


# ── risk features ───────────────────────────────────────────────────────────

def test_features_use_only_the_past(db, feats):
    runs = db.runs().set_index(["commit_idx", "key"])
    assert "label" not in FEATURES and "status" not in FEATURES
    f = feats.set_index(["commit_idx", "key"])
    for (c, k), row in f.sample(200, random_state=0).iterrows():
        if c == 0:
            assert row.failed_prev == 0
            continue
        # failed_prev reflects the last non-ERROR status strictly before c
        hist = runs.loc[(slice(None, c - 1), k), "status"] if c > 0 else []
        hist = [s for s in hist if s != "ERROR"]
        assert row.failed_prev == float(bool(hist) and hist[-1] == "FAIL")


def test_cov_overlap_tracks_touched_blocks(db, feats):
    commits = db.commits().set_index("idx")
    tests = db.tests().set_index("name")
    for _, r in feats[feats.commit_idx > 0].sample(200, random_state=1).iterrows():
        touched = set(commits.at[r.commit_idx, "touched"])
        mods = set(tests.at[r.test, "modules"])
        assert (r.cov_overlap > 0) == bool(touched & mods)


def test_model_beats_chance(feats):
    from sklearn.metrics import roc_auc_score
    train, test = feats[feats.commit_idx < 30], feats[feats.commit_idx >= 30].dropna(subset=["label"])
    rm = RiskModel("logreg").fit(train)
    assert rm.fitted_kind == "logreg"
    if test.label.nunique() == 2:
        assert roc_auc_score(test.label, rm.predict(test)) > 0.75


# ── selection ───────────────────────────────────────────────────────────────

def _cands(feats, idx):
    cur = feats[feats.commit_idx == idx].copy()
    cur["risk"] = RiskModel("heuristic").predict(cur)
    return cur


@pytest.mark.parametrize("solver", ["milp", "greedy"])
def test_selection_respects_budget_and_must_run(feats, solver):
    cur = _cands(feats, 40)
    must = list(cur.key[:2])
    sel = select(cur, 0.15, ["counter"], must_run=must, solver=solver)
    assert sel.runtime_s <= sel.budget_s + 1e-6
    assert set(must) <= set(sel.keys)
    assert len(set(sel.keys)) == len(sel.keys)


def test_full_budget_reaches_full_coverage(feats):
    sel = select(_cands(feats, 40), 1.0, [])
    assert sel.coverage_pct == pytest.approx(100.0)


def test_milp_at_least_as_good_as_greedy(feats):
    cur = _cands(feats, 41)
    m = select(cur, 0.1, ["jk_ff"], solver="milp")
    g = select(cur, 0.1, ["jk_ff"], solver="greedy")
    score = lambda s: 0.4 * s.weighted_coverage_pct + 0.6 * s.risk_captured_pct
    assert score(m) >= score(g) - 1e-6


def test_plan_for_new_change_prioritises_changed_block(db):
    """Touching a block raises the risk of that block's tests (known failures elsewhere stay high)."""
    def cmp_risk(touched):
        r = plan_regression(db, touched=touched, budget=1.0)
        risks = [l["risk"] for l in r["launch_order"] if l["blocks"] == ["comparator"]]
        return np.mean(risks), r

    changed, r = cmp_risk(["comparator"])
    unchanged, _ = cmp_risk(["t_ff"])
    assert changed > 2 * unchanged
    assert any("changed blocks" in w for l in r["launch_order"] if l["blocks"] == ["comparator"] for w in l["why"])
    assert r["selection"]["runtime_s"] <= r["selection"]["budget_s"] + 1e-6
    with pytest.raises(ValueError):
        plan_regression(db, touched=["alu"])


# ── evaluation, triage, holes ───────────────────────────────────────────────

def test_walk_forward_evaluation(db, feats):
    r = evaluate(db, budget=0.2, warmup=15, feats=feats, strategies=("regression_manager", "random", "full"))
    s = r["summary"]
    assert s.loc["full", "fail_recall"] == pytest.approx(1.0)
    assert s.loc["regression_manager", "runtime_pct"] <= 25
    assert s.loc["regression_manager", "bug_recall"] >= s.loc["random", "bug_recall"]


def test_signature_normalisation_and_infra():
    a = normalise_signature("UVM_ERROR @ 120ns: [SCB_COUNTER] count mismatch: expected 0 got 15 (rst=0 din=9)")
    b = normalise_signature("UVM_ERROR @ 990ns: [SCB_COUNTER] count mismatch: expected 0 got 15 (rst=0 din=3)")
    assert a == b and "rst=0" in a


def test_triage_buckets(db):
    runs = db.runs()
    failing = runs[runs.status == "FAIL"].commit_idx
    if failing.empty:
        pytest.skip("no failures in fixture history")
    r = triage(db, int(failing.iloc[-1]))
    assert r["failing"] > 0
    rtl = [b for b in r["buckets"] if b["kind"] == "rtl"]
    assert rtl and sum(b["count"] for b in rtl) == r["failing"]
    assert all(b["status"] in {"NEW", "RECURRING", "known"} for b in rtl)


def test_coverage_holes(db):
    full = coverage_holes(db)
    assert full["hit"] == full["universe"]
    sub = coverage_holes(db, commit_idx=10, keys=["jk_smoke:1"])
    assert sub["hit"] < sub["universe"] and sub["holes"]


# ── legacy adapter + agent tools ────────────────────────────────────────────

def test_ingest_legacy_csv(tmp_path):
    from regression_manager.ingest import ingest_csv
    r = ingest_csv(ROOT.parent / "data" / "jk_flipflop.csv", tmp_path / "legacy.db")
    assert r["runs"] == 50 and r["bins"] == 20


def test_agent_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("REGRESSION_DB", str(tmp_path / "agent.db"))
    from regression_manager import agent_tools as at
    assert at.generate_regression_history(n_commits=6)["success"]
    r = at.plan_regression_run(budget=0.3)
    assert r["success"] and r["launch_order"]
    bad = at.plan_regression_run(touched_blocks=["nope"])
    assert bad["success"] is False and "unknown blocks" in bad["error"]

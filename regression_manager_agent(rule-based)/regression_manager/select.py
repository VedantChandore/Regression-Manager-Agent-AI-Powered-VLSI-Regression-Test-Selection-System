"""
Budgeted regression selection as an integer program, plus launch-order prioritisation.

    maximise   (1-λ) · Σ_b w_b·y_b / Σ_b w_b   +   λ · Σ_i p_i·x_i / Σ_i p_i   −  ε · Σ_i t_i·x_i / B
    subject to y_b ≤ Σ_{i covers b} x_i        (a bin counts only if some selected run hits it)
               Σ_i t_i·x_i ≤ B                (compute budget, seconds)
               x_i = 1 for must-run i          (policy: re-run known failures)
               x_i ∈ {0,1},  0 ≤ y_b ≤ 1

p_i = predicted failure probability, t_i = expected runtime, w_b = bin weight (bins of blocks
touched by the commit weigh `changed_weight`×). Solved exactly with scipy's HiGHS MILP; a lazy
greedy (value per second) is the fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .coverage import bin_module


@dataclass
class Selection:
    keys: List[str]                       # launch order
    budget_s: float
    runtime_s: float
    full_runtime_s: float
    coverage_pct: float                   # of bins reachable by the candidate pool
    weighted_coverage_pct: float
    risk_captured_pct: float              # Σp selected / Σp all
    expected_failures: float
    solver: str
    must_run: List[str] = field(default_factory=list)
    missed_bins: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["n_selected"] = len(self.keys)
        d["runtime_pct"] = 100 * self.runtime_s / self.full_runtime_s if self.full_runtime_s else 0.0
        return d


def _weights(universe: Sequence[str], touched: Iterable[str], changed_weight: float) -> np.ndarray:
    t = set(touched)
    return np.array([changed_weight if bin_module(b) in t else 1.0 for b in universe])


def _solve_milp(p, t, cover, w, B, rw, must, time_limit):
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix, hstack, identity, vstack

    n, m = len(p), len(w)
    P, W = max(p.sum(), 1e-9), max(w.sum(), 1e-9)
    c = np.concatenate([-(rw * p / P) + 1e-4 * t / max(B, 1e-9), -((1 - rw) * w / W)])
    rows, cols = [], []
    for i, bs in enumerate(cover):
        for b in bs:
            rows.append(b)
            cols.append(i)
    A_cov = coo_matrix((-np.ones(len(rows)), (rows, cols)), shape=(m, n))
    A = vstack([hstack([A_cov, identity(m)]), hstack([coo_matrix(t[None, :]), coo_matrix((1, m))])]).tocsr()
    ub = np.concatenate([np.zeros(m), [B]])
    lb_x = np.zeros(n)
    lb_x[list(must)] = 1
    res = milp(c, constraints=LinearConstraint(A, -np.inf, ub),
               integrality=np.concatenate([np.ones(n), np.zeros(m)]),
               bounds=Bounds(np.concatenate([lb_x, np.zeros(m)]), np.ones(n + m)),
               options={"time_limit": time_limit})
    if res.x is None:
        raise RuntimeError(res.message)
    return [i for i in range(n) if res.x[i] > 0.5]


def _solve_greedy(p, t, cover, w, B, rw, must):
    P, W = max(p.sum(), 1e-9), max(w.sum(), 1e-9)
    chosen, covered, spent = list(must), set(), float(t[list(must)].sum())
    for i in must:
        covered |= cover[i]
    left = set(range(len(p))) - set(must)
    while left:
        def gain(i):
            new = sum(w[b] for b in cover[i] - covered)
            return (rw * p[i] / P + (1 - rw) * new / W) / max(t[i], 1e-9)
        best = max((i for i in left if spent + t[i] <= B), key=gain, default=None)
        if best is None or gain(best) <= 0:
            break
        chosen.append(best)
        covered |= cover[best]
        spent += t[best]
        left.discard(best)
    return chosen


def prioritise(idx: List[int], p, t, cover, w) -> List[int]:
    """Launch order: greedily maximise (expected failures + new weighted coverage) per second,
    so failures surface early (higher APFD) and coverage accumulates fast."""
    order, covered, left = [], set(), set(idx)
    W = max(w.sum(), 1e-9)
    while left:
        i = max(left, key=lambda j: (p[j] + 0.5 * sum(w[b] for b in cover[j] - covered) / W) / max(t[j], 1e-9))
        order.append(i)
        covered |= cover[i]
        left.discard(i)
    return order


def select(cands: pd.DataFrame, budget: float, touched: Iterable[str] = (), risk_weight: float = 0.6,
           changed_weight: float = 3.0, must_run: Iterable[str] = (), solver: str = "milp",
           budget_is_fraction: bool = True, time_limit: float = 10.0) -> Selection:
    """`cands` needs columns key, risk, exp_runtime, bins (frozenset of bin names)."""
    cands = cands.reset_index(drop=True)
    p = cands["risk"].to_numpy(float)
    t = cands["exp_runtime"].to_numpy(float)
    full = float(t.sum())
    B = budget * full if budget_is_fraction else float(budget)
    universe = sorted(set().union(*cands["bins"])) if len(cands) else []
    bidx = {b: k for k, b in enumerate(universe)}
    cover = [frozenset(bidx[b] for b in bs) for bs in cands["bins"]]
    w = _weights(universe, touched, changed_weight)

    keys = list(cands["key"])
    must = [keys.index(k) for k in must_run if k in keys]
    if t[must].sum() > B:                       # policy cannot exceed budget: keep riskiest must-runs
        must = sorted(must, key=lambda i: -p[i])
        kept, acc = [], 0.0
        for i in must:
            if acc + t[i] <= B:
                kept.append(i)
                acc += t[i]
        must = kept

    used = solver
    try:
        chosen = _solve_milp(p, t, cover, w, B, risk_weight, must, time_limit) if solver == "milp" \
            else _solve_greedy(p, t, cover, w, B, risk_weight, must)
    except Exception as e:   # pragma: no cover - solver failure path
        chosen, used = _solve_greedy(p, t, cover, w, B, risk_weight, must), f"greedy (milp failed: {e})"

    order = prioritise(chosen, p, t, cover, w)
    hit = set().union(*(cover[i] for i in order)) if order else set()
    return Selection(
        keys=[keys[i] for i in order],
        budget_s=B, runtime_s=float(t[order].sum()), full_runtime_s=full,
        coverage_pct=100 * len(hit) / len(universe) if universe else 0.0,
        weighted_coverage_pct=100 * w[list(hit)].sum() / w.sum() if universe else 0.0,
        risk_captured_pct=100 * p[order].sum() / p.sum() if p.sum() else 0.0,
        expected_failures=float(p[order].sum()),
        solver=used,
        must_run=[keys[i] for i in must],
        missed_bins=[universe[b] for b in range(len(universe)) if b not in hit],
    )

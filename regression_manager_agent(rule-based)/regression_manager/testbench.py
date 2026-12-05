"""
UVM-style test library and simulator.

A test is a named stimulus program for one or more DUT blocks (directed sequences or
constrained-random with a seed). Running a (test, seed) at a commit:

  1. drives the stimulus into the RTL model (with the commit's active bugs) and the golden model,
  2. a scoreboard compares outputs every cycle; the first mismatch makes the run FAIL with a
     UVM_ERROR-style signature,
  3. the covergroup samples the RTL trace → functional bins hit,
  4. a few tests are flaky: infrastructure ERRORs (timeouts, license loss) unrelated to RTL.

Stimulus depends only on (test, seed), and the RTL outcome only on the active bugs of the
blocks a test drives, so results are memoised on (test, seed, bugs).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

from .duts import ALL_BUGS, DUTS

Stim = Callable[[random.Random, int], dict]


def rand_stim(dut: str, p1: Optional[Dict[str, float]] = None,
              corner: float = 0.0, fixed: Optional[dict] = None) -> Stim:
    """Constrained random: 1-bit signals are 1 with probability p1[sig] (default 0.5);
    multi-bit signals are uniform, or 0/max with probability `corner`."""
    widths = DUTS[dut].inputs
    p1 = p1 or {}
    fixed = fixed or {}

    def gen(rng: random.Random, cyc: int) -> dict:
        out = {}
        for sig, w in widths.items():
            if sig in fixed:
                out[sig] = fixed[sig]
            elif w == 1:
                out[sig] = int(rng.random() < p1.get(sig, 0.5))
            elif corner and rng.random() < corner:
                out[sig] = rng.choice((0, (1 << w) - 1))
            else:
                out[sig] = rng.randrange(1 << w)
        return out
    return gen


def directed(seq: Sequence[dict]) -> Stim:
    seq = list(seq)
    return lambda rng, cyc: dict(seq[cyc % len(seq)])


def _rows(names: str, *vals) -> List[dict]:
    keys = names.split()
    return [dict(zip(keys, v)) for v in vals]


@dataclass(frozen=True)
class TestDef:
    name: str
    stims: Tuple[Tuple[str, Stim], ...]           # (dut, generator) per block driven
    kind: str                                     # directed | random
    cycles: int
    seeds: Tuple[int, ...] = (1,)
    cost: float = 1.0                             # relative per-cycle simulation cost
    flaky: float = 0.0                            # probability of an infra ERROR
    description: str = ""

    @property
    def modules(self) -> Tuple[str, ...]:
        return tuple(m for m, _ in self.stims)


@dataclass
class RunResult:
    status: str
    signature: str
    first_fail_cycle: Optional[int]
    root_cause: Optional[str]
    bins: FrozenSet[str]
    cycles: int
    runtime_s: float = 0.0


# ── test library ────────────────────────────────────────────────────────────

def _library() -> List[TestDef]:
    T: List[TestDef] = []
    R4, R2 = (1, 2, 3, 4), (1, 2)

    # JK flip-flop
    T += [
        TestDef("jk_smoke", (("jk_ff", directed(_rows("j k rst", (0, 0, 1), (1, 0, 0), (0, 0, 0),
                (0, 1, 0), (1, 0, 0), (0, 0, 0)))),), "directed", 24, description="set/hold/reset"),
        TestDef("jk_reset", (("jk_ff", directed(_rows("j k rst", (1, 0, 0), (0, 0, 1), (1, 0, 0),
                (1, 0, 1), (0, 1, 1), (1, 1, 1)))),), "directed", 36, description="reset vs every J/K"),
        TestDef("jk_toggle", (("jk_ff", directed(_rows("j k rst", (0, 0, 1), (1, 1, 0), (1, 1, 0),
                (1, 1, 0), (0, 0, 0)))),), "directed", 30, description="toggle chains"),
        TestDef("jk_rand", (("jk_ff", rand_stim("jk_ff", {"rst": 0.05})),), "random", 300, R4),
        TestDef("jk_rand_long", (("jk_ff", rand_stim("jk_ff", {"rst": 0.02, "j": 0.3, "k": 0.3})),),
                "random", 3000, R2, cost=1.2, flaky=0.04),
    ]
    # T flip-flop
    T += [
        TestDef("tff_smoke", (("t_ff", directed(_rows("t rst", (0, 1), (1, 0), (0, 0), (1, 0), (0, 0)))),),
                "directed", 20),
        TestDef("tff_toggle_burst", (("t_ff", directed(_rows("t rst", (0, 1), (0, 0), (1, 0), (1, 0),
                (1, 0), (0, 0)))),), "directed", 30),
        TestDef("tff_reset_release", (("t_ff", directed(_rows("t rst", (1, 1), (1, 0), (0, 0), (1, 1),
                (0, 0), (0, 0)))),), "directed", 30),
        TestDef("tff_rand", (("t_ff", rand_stim("t_ff", {"rst": 0.05, "t": 0.4})),), "random", 300, R4),
        TestDef("tff_rand_long", (("t_ff", rand_stim("t_ff", {"rst": 0.01, "t": 0.5})),), "random", 3000, R2,
                cost=1.2),
    ]
    # Counter
    up = {"rst": 0, "en": 1, "up": 1, "load": 0, "din": 0}
    dn = dict(up, up=0)
    T += [
        TestDef("cnt_smoke", (("counter", directed([dict(up, rst=1)] + [up] * 5 + [dn] * 3)),),
                "directed", 18),
        TestDef("cnt_wrap", (("counter", directed([dict(up, rst=1)] + [up] * 18 + [dn] * 20)),),
                "directed", 39, description="wrap 15→0 and 0→15"),
        TestDef("cnt_load", (("counter", directed(_rows("rst en up load din", (1, 0, 0, 0, 0), (0, 0, 0, 1, 9),
                (0, 1, 1, 1, 15), (0, 0, 0, 1, 0), (0, 1, 1, 0, 0)))),), "directed", 25),
        TestDef("cnt_rand", (("counter", rand_stim("counter", {"rst": 0.02, "load": 0.1, "en": 0.8})),),
                "random", 400, R4),
        TestDef("cnt_rand_long", (("counter", rand_stim("counter", {"rst": 0.005, "load": 0.05, "en": 0.9,
                "up": 0.7})),), "random", 4000, R2, cost=1.5, flaky=0.05),
    ]
    # Comparator
    corner_pairs = [(15, 0), (0, 15), (8, 0), (0, 8), (15, 15), (0, 0), (7, 15)]
    T += [
        TestDef("cmp_smoke", (("comparator", directed(_rows("a b", (3, 5), (5, 3), (4, 4)))),), "directed", 6),
        TestDef("cmp_corner", (("comparator", directed([{"a": a, "b": b} for a, b in corner_pairs])),),
                "directed", 14),
        TestDef("cmp_rand", (("comparator", rand_stim("comparator", corner=0.1)),), "random", 200, R4),
        TestDef("cmp_exhaustive", (("comparator", directed([{"a": a, "b": b} for a in range(16)
                for b in range(16)])),), "directed", 256, cost=25.0, description="all 256 operand pairs, heavy checkers"),
    ]
    # Subtractor
    T += [
        TestDef("sub_smoke", (("subtractor", directed(_rows("a b bin", (9, 4, 0), (4, 9, 0), (5, 5, 0)))),),
                "directed", 6),
        TestDef("sub_borrow", (("subtractor", directed(_rows("a b bin", (5, 5, 1), (0, 1, 0), (0, 0, 1),
                (3, 3, 1)))),), "directed", 8),
        TestDef("sub_rand", (("subtractor", rand_stim("subtractor", {"bin": 0.3}, corner=0.1)),), "random",
                200, R4),
        TestDef("sub_exhaustive", (("subtractor", directed([{"a": a, "b": b, "bin": c} for a in range(16)
                for b in range(16) for c in (0, 1)])),), "directed", 512, cost=25.0),
    ]
    # Integration (multi-block) tests: more expensive, see several blocks at once
    T += [
        TestDef("soc_datapath_rand", (("counter", rand_stim("counter", {"rst": 0.01, "load": 0.08})),
                ("comparator", rand_stim("comparator")), ("subtractor", rand_stim("subtractor"))),
                "random", 1500, (1, 2, 3), cost=2.5, flaky=0.06),
        TestDef("soc_ff_rand", (("jk_ff", rand_stim("jk_ff", {"rst": 0.03})),
                ("t_ff", rand_stim("t_ff", {"rst": 0.03}))), "random", 1500, R2, cost=2.0),
    ]
    return T


TESTS: Dict[str, TestDef] = {t.name: t for t in _library()}

CYCLE_COST_S = 0.04        # simulated wall-clock seconds per cycle at cost 1.0
LAUNCH_OVERHEAD_S = 25.0   # elaboration + snapshot load per run


# ── simulation ──────────────────────────────────────────────────────────────

def _fmt(d: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in d.items())


@lru_cache(maxsize=None)
def simulate(test: str, seed: int, bugs: FrozenSet[str]) -> RunResult:
    td = TESTS[test]
    first: Optional[Tuple[int, str, str]] = None   # (cycle, signature, root_cause)
    bins: set = set()
    for mi, (mod, stim) in enumerate(td.stims):
        dut = DUTS[mod]
        rng = random.Random(f"{test}:{seed}:{mi}")
        mod_bugs = frozenset(b for b in bugs if ALL_BUGS[b].module == mod)
        gold, rtl = dut.reset_state(), dut.reset_state()
        trace, last_fired = [], None
        for cyc in range(td.cycles):
            i = stim(rng, cyc)
            gold_next, gout, _ = dut.step(gold, i, ())
            rtl_next, rout, fired = dut.step(rtl, i, mod_bugs)
            last_fired = fired or last_fired
            trace.append(dut.sample(rtl, i, rout))
            if rout != gout and (first is None or cyc < first[0]):
                sig = next(k for k in dut.outputs if rout[k] != gout[k])
                first = (cyc, f"UVM_ERROR @ {cyc * 10}ns: [SCB_{mod.upper()}] {sig} mismatch: "
                              f"expected {gout[sig]} got {rout[sig]} ({_fmt(i)})", fired or last_fired)
            gold, rtl = gold_next, rtl_next
        bins |= dut.covergroup.sample(trace)
    if first:
        return RunResult("FAIL", first[1], first[0], first[2], frozenset(bins), td.cycles)
    return RunResult("PASS", "", None, None, frozenset(bins), td.cycles)


_INFRA = (
    "UVM_FATAL @ {t}ns: [PH_TIMEOUT] Explicit timeout of {t}ns hit, indicating a probable testbench issue",
    "ERROR: license checkout failed for feature VCSRuntime_Net (retry {n})",
    "Simulator killed by signal 9 (LSF memory limit exceeded on host farm{n:03d})",
)


def run(test: str, seed: int, bugs: FrozenSet[str], rng: random.Random) -> RunResult:
    """One regression run at a commit: memoised RTL simulation + runtime noise + infra flakiness."""
    td = TESTS[test]
    base = simulate(test, seed, bugs)
    runtime = (LAUNCH_OVERHEAD_S + td.cycles * len(td.stims) * td.cost * CYCLE_COST_S) \
        * rng.lognormvariate(0, 0.12)
    if rng.random() < td.flaky:
        msg = rng.choice(_INFRA).format(t=rng.randrange(10_000, 99_999) * 10, n=rng.randrange(1, 40))
        return RunResult("ERROR", msg, None, None, frozenset(), base.cycles, runtime * rng.uniform(0.3, 1.0))
    return RunResult(base.status, base.signature, base.first_fail_cycle, base.root_cause, base.bins,
                     base.cycles, runtime)


def candidates() -> List[Tuple[str, int]]:
    return [(t.name, s) for t in TESTS.values() for s in t.seeds]

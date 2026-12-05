"""
Cycle-accurate behavioural models of the designs under test (DUTs).

Each DUT exposes one `step(state, inputs, bugs)` used twice per cycle during simulation:

* with `bugs=()`     → the golden reference model (scoreboard side),
* with active bugs   → the "RTL" at a given commit, where each bug is a mutation of the
                       behaviour under a specific condition (the way real RTL bugs are).

`step` returns (next_state, outputs, fired_bug_or_None). `fired` is ground truth used only
to label a failing run's root cause for evaluation; the selector never sees it.

Bugs are written so that some fire on common stimulus and some only on corner cases,
which is what makes test selection non-trivial.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from .coverage import Coverpoint, Covergroup, Cross, Transition, auto_bins, values

State = Dict[str, int]


@dataclass(frozen=True)
class Bug:
    id: str
    module: str
    description: str


class DUT:
    name: str = ""
    inputs: Dict[str, int] = {}          # signal -> bit width
    outputs: Tuple[str, ...] = ()
    bugs: Tuple[Bug, ...] = ()
    covergroup: Covergroup

    def reset_state(self) -> State:
        return {}

    def step(self, st: State, i: dict, bugs: Iterable[str]) -> Tuple[State, dict, Optional[str]]:
        raise NotImplementedError

    def sample(self, st: State, i: dict, out: dict) -> dict:
        """Signals visible to the covergroup for one cycle: inputs, pre-state, outputs."""
        s = dict(i)
        s.update({f"{k}_prev": v for k, v in st.items()})
        s.update(out)
        return s

    @property
    def file(self) -> str:
        return f"rtl/{self.name}.sv"


# ── JK flip-flop ────────────────────────────────────────────────────────────

def _jk_bins():
    return {f"{a}{b}": (lambda x, c=(a << 1) | b: x == c) for a in (0, 1) for b in (0, 1)}


class JKFF(DUT):
    name = "jk_ff"
    inputs = {"j": 1, "k": 1, "rst": 1}
    outputs = ("q",)
    bugs = (
        Bug("jk_toggle_hold", "jk_ff", "third consecutive toggle from Q=1 holds instead of clearing Q"),
        Bug("jk_reset_priority", "jk_ff", "synchronous reset loses priority to J=1,K=0"),
        Bug("jk_set_after_toggle", "jk_ff", "J=1,K=0 right after a toggle cycle does not set Q"),
    )

    def __init__(self):
        run = lambda s: s["rst"] == 0
        self.covergroup = Covergroup(
            "jk_ff", "cg",
            points=[
                Coverpoint("cp_jk", "jk", _jk_bins()),
                Coverpoint("cp_jk_run", "jk", _jk_bins(), iff=run),
                Coverpoint("cp_rst", "rst", values(0, 1)),
                Coverpoint("cp_q", "q_prev", values(0, 1)),
                Coverpoint("cp_q_run", "q_prev", values(0, 1), iff=run),
                Coverpoint("cp_last_toggle", "toggled_prev", values(0, 1), iff=run),
            ],
            crosses=[
                Cross("cx_jk_q", ("cp_jk_run", "cp_q_run")),
                Cross("cx_rst_jk", ("cp_rst", "cp_jk")),
                Cross("cx_toggle_jk", ("cp_last_toggle", "cp_jk_run")),
            ],
            transitions=[Transition("tr_q", "q", ((0, 1), (1, 0)))],
        )

    def reset_state(self):
        return {"q": 0, "toggled": 0, "run": 0}

    def step(self, st, i, bugs):
        q, j, k, rst = st["q"], i["j"], i["k"], i["rst"]
        fired = None
        if rst:
            nq = 0
            if "jk_reset_priority" in bugs and j == 1 and k == 0 and st["q"] == 1:
                nq, fired = 1, "jk_reset_priority"
        elif j and k:
            nq = 1 - q
            if "jk_toggle_hold" in bugs and q == 1 and st["run"] >= 2:
                nq, fired = 1, "jk_toggle_hold"
        elif j:
            nq = 1
            if "jk_set_after_toggle" in bugs and st["toggled"] and q == 0:
                nq, fired = 0, "jk_set_after_toggle"
        elif k:
            nq = 0
        else:
            nq = q
        toggled = int(not rst and j == 1 and k == 1)
        return {"q": nq, "toggled": toggled, "run": st["run"] + 1 if toggled else 0}, {"q": nq}, fired

    def sample(self, st, i, out):
        s = super().sample(st, i, out)
        s["jk"] = (i["j"] << 1) | i["k"]
        return s


# ── T flip-flop ─────────────────────────────────────────────────────────────

class TFF(DUT):
    name = "t_ff"
    inputs = {"t": 1, "rst": 1}
    outputs = ("q",)
    bugs = (
        Bug("tff_double_toggle", "t_ff", "fourth consecutive T=1 from Q=1 fails to clear Q"),
        Bug("tff_reset_release", "t_ff", "T is ignored on the first cycle after reset deasserts"),
    )

    def __init__(self):
        run = lambda s: s["rst"] == 0
        self.covergroup = Covergroup(
            "t_ff", "cg",
            points=[
                Coverpoint("cp_t", "t", values(0, 1), iff=run),
                Coverpoint("cp_rst", "rst", values(0, 1)),
                Coverpoint("cp_q", "q_prev", values(0, 1), iff=run),
                Coverpoint("cp_t_prev", "t_prev", values(0, 1), iff=run),
                Coverpoint("cp_after_rst", "rst_prev", values(0, 1), iff=run),
            ],
            crosses=[
                Cross("cx_t_q", ("cp_t", "cp_q")),
                Cross("cx_tt_q", ("cp_t_prev", "cp_t", "cp_q")),
                Cross("cx_release_t", ("cp_after_rst", "cp_t")),
            ],
            transitions=[Transition("tr_q", "q", ((0, 1), (1, 0))),
                         Transition("tr_rst", "rst", ((1, 0), (0, 1)))],
        )

    def reset_state(self):
        return {"q": 0, "t": 0, "rst": 1, "trun": 0}

    def step(self, st, i, bugs):
        q, t, rst = st["q"], i["t"], i["rst"]
        fired = None
        if rst:
            nq = 0
        else:
            nq = q ^ t
            if "tff_double_toggle" in bugs and t and st["trun"] >= 3 and q == 1:
                nq, fired = 1, "tff_double_toggle"
            if "tff_reset_release" in bugs and st["rst"] and t:
                nq, fired = q, "tff_reset_release"
        trun = st["trun"] + 1 if (t and not rst) else 0
        return {"q": nq, "t": t, "rst": rst, "trun": trun}, {"q": nq}, fired


# ── 4-bit up/down counter with load ─────────────────────────────────────────

MODE_IDLE, MODE_UP, MODE_DOWN, MODE_LOAD, MODE_RST = range(5)


class Counter(DUT):
    name = "counter"
    inputs = {"rst": 1, "en": 1, "up": 1, "load": 1, "din": 4}
    outputs = ("count",)
    bugs = (
        Bug("cnt_wrap_up", "counter", "count saturates at 15 after counting up through 14 (no wrap)"),
        Bug("cnt_wrap_down", "counter", "count sticks at 0 instead of wrapping to 15"),
        Bug("cnt_load_en", "counter", "load is ignored while en=1 and up=0"),
    )

    def __init__(self):
        modes = {"idle": lambda x: x == MODE_IDLE, "up": lambda x: x == MODE_UP,
                 "down": lambda x: x == MODE_DOWN, "load": lambda x: x == MODE_LOAD,
                 "rst": lambda x: x == MODE_RST}
        bounds = {"zero": lambda x: x == 0, "max": lambda x: x == 15, "other": lambda x: 0 < x < 15}
        self.covergroup = Covergroup(
            "counter", "cg",
            points=[
                Coverpoint("cp_mode", "mode", modes),
                Coverpoint("cp_count", "count_prev", auto_bins(4)),
                Coverpoint("cp_bound", "count_prev", bounds),
                Coverpoint("cp_din", "din", auto_bins(4), iff=lambda s: s["mode"] == MODE_LOAD),
                Coverpoint("cp_load_en", "load_en", values(0, 1), iff=lambda s: s["load"] == 1),
            ],
            crosses=[
                Cross("cx_mode_bound", ("cp_mode", "cp_bound")),
                Cross("cx_load_dir", ("cp_load_en", "cp_din")),
            ],
            transitions=[Transition("tr_wrap", "count", ((15, 0), (0, 15)))],
        )

    def reset_state(self):
        return {"count": 0, "upstreak": 0}

    @staticmethod
    def mode(i) -> int:
        if i["rst"]:
            return MODE_RST
        if i["load"]:
            return MODE_LOAD
        if i["en"]:
            return MODE_UP if i["up"] else MODE_DOWN
        return MODE_IDLE

    def step(self, st, i, bugs):
        c, m, fired = st["count"], self.mode(i), None
        if m == MODE_RST:
            n = 0
        elif m == MODE_LOAD:
            n = i["din"]
            if "cnt_load_en" in bugs and i["en"] and not i["up"] and n != (c - 1) % 16:
                n, fired = (c - 1) % 16, "cnt_load_en"
        elif m == MODE_UP:
            n = (c + 1) % 16
            if "cnt_wrap_up" in bugs and c == 15 and st["upstreak"] >= 2:
                n, fired = 15, "cnt_wrap_up"
        elif m == MODE_DOWN:
            n = (c - 1) % 16
            if "cnt_wrap_down" in bugs and c == 0:
                n, fired = 0, "cnt_wrap_down"
        else:
            n = c
        streak = st["upstreak"] + 1 if m == MODE_UP else 0
        return {"count": n, "upstreak": streak}, {"count": n}, fired

    def sample(self, st, i, out):
        s = super().sample(st, i, out)
        s["mode"] = self.mode(i)
        s["load_en"] = int(i["en"] == 1 and i["up"] == 0)
        return s


# ── 4-bit magnitude comparator (combinational) ──────────────────────────────

class Comparator(DUT):
    name = "comparator"
    inputs = {"a": 4, "b": 4}
    outputs = ("gt", "eq", "lt")
    bugs = (
        Bug("cmp_msb_eq", "comparator", "operands differing only in the MSB compare equal"),
        Bug("cmp_max_min", "comparator", "a=15, b=0 reports lt instead of gt"),
    )

    def __init__(self):
        rel = {"lt": lambda x: x == 0, "eq": lambda x: x == 1, "gt": lambda x: x == 2}
        self.covergroup = Covergroup(
            "comparator", "cg",
            points=[
                Coverpoint("cp_a", "a", auto_bins(4)),
                Coverpoint("cp_b", "b", auto_bins(4)),
                Coverpoint("cp_rel", "rel", rel),
                Coverpoint("cp_msb_only", "msb_only", values(0, 1)),
            ],
            crosses=[Cross("cx_a_b", ("cp_a", "cp_b")),
                     Cross("cx_msb_rel", ("cp_msb_only", "cp_rel"),
                           ignore=frozenset({("1", "eq")}))],
        )

    def step(self, st, i, bugs):
        a, b, fired = i["a"], i["b"], None
        gt, eq, lt = int(a > b), int(a == b), int(a < b)
        if "cmp_msb_eq" in bugs and (a ^ b) == 8 and (a & 7) >= 5:
            gt, eq, lt, fired = 0, 1, 0, "cmp_msb_eq"
        if "cmp_max_min" in bugs and a == 15 and b == 0:
            gt, eq, lt, fired = 0, 0, 1, "cmp_max_min"
        return {}, {"gt": gt, "eq": eq, "lt": lt}, fired

    def sample(self, st, i, out):
        s = super().sample(st, i, out)
        s["rel"] = 1 + (i["a"] > i["b"]) - (i["a"] < i["b"])
        s["msb_only"] = int((i["a"] ^ i["b"]) == 8)
        return s


# ── 4-bit subtractor with borrow ────────────────────────────────────────────

class Subtractor(DUT):
    name = "subtractor"
    inputs = {"a": 4, "b": 4, "bin": 1}
    outputs = ("diff", "bout")
    bugs = (
        Bug("sub_bin_equal", "subtractor", "borrow-in is dropped when a == b"),
        Bug("sub_bout_upper", "subtractor", "borrow-out missing when a < b, a >= 12 and borrow-in set"),
    )

    def __init__(self):
        self.covergroup = Covergroup(
            "subtractor", "cg",
            points=[
                Coverpoint("cp_a", "a", auto_bins(4)),
                Coverpoint("cp_b", "b", auto_bins(4)),
                Coverpoint("cp_bin", "bin", values(0, 1)),
                Coverpoint("cp_bout", "bout", values(0, 1)),
                Coverpoint("cp_equal", "equal", values(0, 1)),
            ],
            crosses=[Cross("cx_a_b", ("cp_a", "cp_b")),
                     Cross("cx_bin_bout", ("cp_bin", "cp_bout")),
                     Cross("cx_eq_bin", ("cp_equal", "cp_bin"))],
        )

    def step(self, st, i, bugs):
        a, b, bi, fired = i["a"], i["b"], i["bin"], None
        r = a - b - bi
        diff, bout = r % 16, int(r < 0)
        if "sub_bin_equal" in bugs and a == b and bi:
            diff, bout, fired = 0, 0, "sub_bin_equal"
        if "sub_bout_upper" in bugs and a < b and a >= 12 and bi and bout:
            bout, fired = 0, "sub_bout_upper"
        return {}, {"diff": diff, "bout": bout}, fired

    def sample(self, st, i, out):
        s = super().sample(st, i, out)
        s["equal"] = int(i["a"] == i["b"])
        return s


DUTS: Dict[str, DUT] = {d.name: d for d in (JKFF(), TFF(), Counter(), Comparator(), Subtractor())}
ALL_BUGS: Dict[str, Bug] = {b.id: b for d in DUTS.values() for b in d.bugs}

"""
Functional coverage model, shaped like SystemVerilog covergroups.

A Covergroup holds coverpoints (value/range bins on one signal), crosses of coverpoints,
and transition bins (value of a signal going a -> b on consecutive samples). Sampling a
trace (list of per-cycle dicts) returns the set of fully-qualified bin names hit:

    <module>.<covergroup>.<item>[<bin>]          e.g. jk_ff.cg.cx_jk_q[11,1]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

Pred = Callable[[int], bool]


def values(*vals: int) -> Dict[str, Pred]:
    """One bin per listed value."""
    return {str(v): (lambda x, v=v: x == v) for v in vals}


def auto_bins(width: int) -> Dict[str, Pred]:
    """Boundary + range bins for an unsigned `width`-bit signal: zero, max, low, mid, high."""
    mx = (1 << width) - 1
    third = max(1, mx // 3)
    return {
        "zero": lambda x: x == 0,
        "max": lambda x, mx=mx: x == mx,
        "low": lambda x, t=third: 0 < x <= t,
        "mid": lambda x, t=third: t < x <= 2 * t,
        "high": lambda x, t=third, mx=mx: 2 * t < x < mx,
    }


@dataclass(frozen=True)
class Coverpoint:
    name: str
    signal: str
    bins: Dict[str, Pred]
    iff: Optional[Callable[[dict], bool]] = None   # sample only when guard holds

    def hit(self, s: dict) -> Optional[str]:
        if self.iff is not None and not self.iff(s):
            return None
        v = s.get(self.signal)
        if v is None:
            return None
        for b, pred in self.bins.items():
            if pred(int(v)):
                return b
        return None


@dataclass(frozen=True)
class Cross:
    name: str
    points: Tuple[str, ...]
    ignore: frozenset = frozenset()   # tuples of bin names that are illegal/unreachable by design


@dataclass(frozen=True)
class Transition:
    name: str
    signal: str
    seqs: Tuple[Tuple[int, int], ...]
    iff: Optional[Callable[[dict], bool]] = None


@dataclass
class Covergroup:
    module: str
    name: str
    points: List[Coverpoint]
    crosses: List[Cross] = field(default_factory=list)
    transitions: List[Transition] = field(default_factory=list)

    def _q(self, item: str, b: str) -> str:
        return f"{self.module}.{self.name}.{item}[{b}]"

    def all_bins(self) -> List[str]:
        out = [self._q(p.name, b) for p in self.points for b in p.bins]
        pmap = {p.name: p for p in self.points}
        for c in self.crosses:
            for combo in product(*(pmap[n].bins for n in c.points)):
                if combo not in c.ignore:
                    out.append(self._q(c.name, ",".join(combo)))
        for t in self.transitions:
            out += [self._q(t.name, f"{a}->{b}") for a, b in t.seqs]
        return out

    def sample(self, trace: Sequence[dict]) -> Set[str]:
        hits: Set[str] = set()
        prev: Optional[dict] = None
        for s in trace:
            pb = {}
            for p in self.points:
                b = p.hit(s)
                if b is not None:
                    pb[p.name] = b
                    hits.add(self._q(p.name, b))
            for c in self.crosses:
                if all(n in pb for n in c.points):
                    combo = tuple(pb[n] for n in c.points)
                    if combo not in c.ignore:
                        hits.add(self._q(c.name, ",".join(combo)))
            if prev is not None:
                for t in self.transitions:
                    if t.iff is not None and not t.iff(s):
                        continue
                    a, b = prev.get(t.signal), s.get(t.signal)
                    if (a, b) in t.seqs:
                        hits.add(self._q(t.name, f"{a}->{b}"))
            prev = s
        return hits


def bin_module(bin_name: str) -> str:
    return bin_name.split(".", 1)[0]


def coverage_pct(hit: Iterable[str], universe: Iterable[str]) -> float:
    u = set(universe)
    return 100.0 * len(set(hit) & u) / len(u) if u else 0.0

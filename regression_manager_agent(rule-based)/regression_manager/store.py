"""
Regression results database (SQLite).

One file holds everything a regression manager needs: commit metadata, the test list,
every run's status/signature/runtime, and per-run functional coverage. Ground-truth bug
labels (`bug_truth`, `runs.root_cause`) live here too but only `regression_manager.evaluate` reads them.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta    (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS commits (idx INTEGER PRIMARY KEY, sha TEXT UNIQUE, author TEXT, message TEXT,
                                    touched TEXT, files TEXT, lines_changed INTEGER);
CREATE TABLE IF NOT EXISTS tests   (name TEXT PRIMARY KEY, modules TEXT, kind TEXT, cycles INTEGER,
                                    seeds TEXT, description TEXT);
CREATE TABLE IF NOT EXISTS runs    (id INTEGER PRIMARY KEY, commit_idx INTEGER, test TEXT, seed INTEGER,
                                    status TEXT, signature TEXT, first_fail_cycle INTEGER, cycles INTEGER,
                                    runtime_s REAL, root_cause TEXT);
CREATE INDEX IF NOT EXISTS runs_commit ON runs(commit_idx);
CREATE TABLE IF NOT EXISTS bins    (id INTEGER PRIMARY KEY, name TEXT UNIQUE, module TEXT, covergroup TEXT);
CREATE TABLE IF NOT EXISTS run_bins(run_id INTEGER, bin_id INTEGER);
CREATE INDEX IF NOT EXISTS run_bins_run ON run_bins(run_id);
CREATE TABLE IF NOT EXISTS bug_truth(commit_idx INTEGER, module TEXT, bug_id TEXT, event TEXT);
"""


class RegressionDB:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(self.path))
        self.con.executescript(SCHEMA)
        self._bin_ids: Dict[str, int] = dict(
            (n, i) for i, n in self.con.execute("SELECT id, name FROM bins"))

    # ── writes ──────────────────────────────────────────────────────────────
    def set_meta(self, **kv) -> None:
        self.con.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)",
                             [(k, json.dumps(v)) for k, v in kv.items()])

    def add_test(self, name: str, modules: Iterable[str], kind: str, cycles: int,
                 seeds: Iterable[int], description: str = "") -> None:
        self.con.execute("INSERT OR REPLACE INTO tests VALUES (?,?,?,?,?,?)",
                         (name, json.dumps(list(modules)), kind, cycles, json.dumps(list(seeds)), description))

    def add_bins(self, names: Iterable[str]) -> None:
        for n in names:
            if n not in self._bin_ids:
                parts = n.split(".")
                cur = self.con.execute("INSERT INTO bins(name, module, covergroup) VALUES (?,?,?)",
                                       (n, parts[0], parts[1] if len(parts) > 2 else ""))
                self._bin_ids[n] = cur.lastrowid

    def add_commit(self, idx: int, sha: str, author: str, message: str, touched: List[str],
                   files: List[str], lines_changed: int) -> None:
        self.con.execute("INSERT OR REPLACE INTO commits VALUES (?,?,?,?,?,?,?)",
                         (idx, sha, author, message, json.dumps(touched), json.dumps(files), lines_changed))

    def add_bug_event(self, commit_idx: int, module: str, bug_id: str, event: str) -> None:
        self.con.execute("INSERT INTO bug_truth VALUES (?,?,?,?)", (commit_idx, module, bug_id, event))

    def add_run(self, commit_idx: int, test: str, seed: int, status: str, signature: str,
                first_fail_cycle: Optional[int], cycles: int, runtime_s: float,
                root_cause: Optional[str], bins: FrozenSet[str]) -> int:
        cur = self.con.execute(
            "INSERT INTO runs(commit_idx,test,seed,status,signature,first_fail_cycle,cycles,runtime_s,root_cause)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (commit_idx, test, seed, status, signature, first_fail_cycle, cycles, runtime_s, root_cause))
        rid = cur.lastrowid
        self.add_bins(bins)
        self.con.executemany("INSERT INTO run_bins VALUES (?,?)", [(rid, self._bin_ids[b]) for b in bins])
        return rid

    def commit(self) -> None:
        self.con.commit()

    # ── reads ───────────────────────────────────────────────────────────────
    def meta(self) -> dict:
        return {k: json.loads(v) for k, v in self.con.execute("SELECT key, value FROM meta")}

    def commits(self) -> pd.DataFrame:
        df = pd.read_sql("SELECT * FROM commits ORDER BY idx", self.con)
        for c in ("touched", "files"):
            df[c] = df[c].map(json.loads)
        return df

    def tests(self) -> pd.DataFrame:
        df = pd.read_sql("SELECT * FROM tests", self.con)
        df["modules"] = df["modules"].map(json.loads)
        df["seeds"] = df["seeds"].map(json.loads)
        return df

    def runs(self, upto: Optional[int] = None, commit_idx: Optional[int] = None,
             truth: bool = False) -> pd.DataFrame:
        """Run table. `truth=False` drops root_cause so selectors cannot peek at it."""
        cols = "id, commit_idx, test, seed, status, signature, first_fail_cycle, cycles, runtime_s"
        if truth:
            cols += ", root_cause"
        q, args = f"SELECT {cols} FROM runs WHERE 1=1", []
        if upto is not None:
            q += " AND commit_idx < ?"
            args.append(upto)
        if commit_idx is not None:
            q += " AND commit_idx = ?"
            args.append(commit_idx)
        df = pd.read_sql(q + " ORDER BY id", self.con, params=args)
        df["key"] = df["test"] + ":" + df["seed"].astype(str)
        return df

    def run_bins(self, run_ids: Iterable[int]) -> Dict[int, FrozenSet[str]]:
        ids = list(map(int, run_ids))
        out: Dict[int, set] = {i: set() for i in ids}
        for chunk in range(0, len(ids), 900):
            part = ids[chunk:chunk + 900]
            q = ("SELECT rb.run_id, b.name FROM run_bins rb JOIN bins b ON b.id = rb.bin_id "
                 f"WHERE rb.run_id IN ({','.join('?' * len(part))})")
            for rid, name in self.con.execute(q, part):
                out[rid].add(name)
        return {k: frozenset(v) for k, v in out.items()}

    def bins(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM bins", self.con)

    def bug_truth(self) -> pd.DataFrame:
        return pd.read_sql("SELECT * FROM bug_truth", self.con)

    def last_commit_idx(self) -> int:
        r = self.con.execute("SELECT MAX(idx) FROM commits").fetchone()[0]
        if r is None:
            raise ValueError(f"{self.path} has no commits; run `python -m regression_manager generate` first")
        return int(r)

    def close(self) -> None:
        self.con.close()

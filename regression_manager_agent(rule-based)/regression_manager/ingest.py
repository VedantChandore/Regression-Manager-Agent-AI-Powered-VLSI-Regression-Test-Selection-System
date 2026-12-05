"""
Adapter: legacy per-cycle CSVs (data/*.csv) → regression DB.

The legacy files have no commit history, so they become a single commit. Rows are grouped
into runs: by `seed` when present (JK), otherwise one run per fixed-size window of cycles.
Coverage bins are the v1 stimulus states (inputs + expected + previous state), prefixed by the
dataset name so they live in the same bin namespace as covergroup bins.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

from .store import RegressionDB

SRC = Path(__file__).resolve().parents[1] / "src"


def ingest_csv(csv_path: str | Path, db_path: str | Path, window: int = 10) -> dict:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from phase1_data_loading import load_and_prepare
    from phase2_3_feature_engineering import phase_2_3_feature_engineering

    csv_path = Path(csv_path)
    with contextlib.redirect_stdout(io.StringIO()):
        df = phase_2_3_feature_engineering(load_and_prepare(csv_path))
    name = csv_path.stem
    db = RegressionDB(db_path)
    idx = (db.con.execute("SELECT COALESCE(MAX(idx), -1) FROM commits").fetchone()[0]) + 1
    db.add_commit(idx, f"legacy-{name}", "import", f"import {csv_path.name}", [name], [str(csv_path)], 0)

    if "seed" in df.columns and df["seed"].nunique() > 1:
        groups = df.groupby("seed")
    else:
        groups = df.groupby(df.reset_index(drop=True).index // window)
    test = f"{name}_legacy"
    seeds = []
    n_fail = 0
    for g, rows in groups:
        seed = int(g) if str(g).lstrip("-").isdigit() else len(seeds) + 1
        seeds.append(seed)
        failed = rows["result"].astype(str).str.upper().eq("FAIL")
        status = "FAIL" if failed.any() else "PASS"
        n_fail += status == "FAIL"
        first = rows.loc[failed, "file_row"].min() if failed.any() else None
        bins = frozenset(f"{name}.legacy.state[{s}]" for s in rows["state_key"])
        runtime = float(rows["test_runtime"].sum()) if "test_runtime" in rows and rows["test_runtime"].sum() > 0 \
            else float(len(rows))
        db.add_run(idx, test, seed, status, f"legacy FAIL at CSV line {first}" if first else "",
                   int(first) if first else None, len(rows), runtime, None, bins)
    db.add_test(test, [name], "legacy", int(df.shape[0]), seeds, f"rows of {csv_path.name}")
    db.commit()
    out = {"db": str(db_path), "commit_idx": idx, "test": test, "runs": len(seeds), "failing_runs": int(n_fail),
           "bins": len(set(df["state_key"]))}
    db.close()
    return out

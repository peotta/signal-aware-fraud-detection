"""Repeat the per-family feature extraction of family_ablation.py and report the median
time per family (no model fitting). Run alone on an idle machine.

Usage:
  python -I timing_repeat.py --dataset ieee --data <dir> --out <csv> [--reps 3]
"""
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family_ablation as fa  # noqa: E402


def one_run(tag, df, cfg):
    fa.T.clear()
    ctx, stru = fa.transaction_context(tag, df)
    n = 0
    for _, g in df.groupby("entity", sort=False):
        r = fa.entity_rows(g, cfg, ctx, stru, tag)
        if r is not None:
            n += len(r)
    out = dict(fa.T)
    out["C total"] = out["C_prep"] + out["C"]
    out["G total"] = out["G_prep"] + out["G"]
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sparkov", "ieee"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    df, cfg = fa.load(a.dataset, a.data)
    span = df.groupby("entity").t.agg(["min", "max"])
    ok = span.index[(span["max"] - span["min"]) / 86400 > cfg["warmup"]]
    df = df[df.entity.isin(ok)].sort_values(["entity", "t"], kind="stable").reset_index(drop=True)
    runs = []
    for k in range(a.reps):
        r, n = one_run(a.dataset, df, cfg)
        runs.append(r)
        print(f"run {k + 1}: {n} windows", flush=True)
    rows = []
    for stage in runs[0]:
        v = np.array([r[stage] for r in runs])
        rows.append({"dataset": a.dataset, "stage": stage, "median_s": np.median(v),
                     "min_s": v.min(), "max_s": v.max(), "n_windows": n,
                     "us_per_window": 1e6 * np.median(v) / n})
    res = pd.DataFrame(rows)
    res["machine"] = platform.processor()
    res.to_csv(a.out, index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()

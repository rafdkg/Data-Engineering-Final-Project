"""Summarize bench.py results: per-setting means and paired (same seed) comparisons.

  python tri/summarize.py results/final [--vs random lts_lr lts_lr_b0 qsb seals_mlp]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["pos_per_call", "kinds_coverage", "subtypes_covered", "subtype_deff", "proxy_f1", "proxy_ap"]


def load(d: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(d.glob("*.csv"))], ignore_index=True)
    df["setting"] = df["task"] + "|" + df["pos_rate"].astype(str) + "|b" + df["budget"].astype(str)
    for m in METRICS:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    return df


def sign_test_p(d: np.ndarray) -> float:
    """Two-sided exact sign test on non-zero paired differences."""
    from math import comb

    d = d[~np.isnan(d)]
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    k = int(min((d > 0).sum(), (d < 0).sum()))
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--vs", nargs="*", default=["random", "lts_lr", "lts_lr_b0", "seals_mlp", "qsb"])
    ap.add_argument("--target", nargs="*", default=["triad", "triad_yield", "triad_cover", "triad_f1"])
    a = ap.parse_args()
    df = load(Path(a.dir))
    if a.methods:
        df = df[df["method"].isin(a.methods)]
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 50)

    mean = df.groupby(["setting", "method"])[METRICS].mean().round(3)
    print("=== mean over seeds")
    for s, g in mean.groupby(level=0):
        print(f"\n--- {s}  (n_seeds={df[df.setting == s].seed.nunique()})")
        print(g.droplevel(0).sort_values("proxy_f1", ascending=False).to_string())

    print("\n=== paired wins over all (setting, seed) pairs: target - baseline")
    rows = []
    for t in a.target:
        for b in a.vs:
            A = df[df.method == t].set_index(["setting", "seed"])
            B = df[df.method == b].set_index(["setting", "seed"])
            idx = A.index.intersection(B.index)
            if not len(idx):
                continue
            for m in ["pos_per_call", "kinds_coverage", "subtype_deff", "proxy_f1", "proxy_ap"]:
                d = (A.loc[idx, m] - B.loc[idx, m]).to_numpy(dtype=float)
                d = d[~np.isnan(d)]
                if not len(d):
                    continue
                rows.append({"target": t, "vs": b, "metric": m, "n": len(d), "mean_diff": d.mean(),
                             "win": int((d > 0).sum()), "tie": int((d == 0).sum()), "loss": int((d < 0).sum()),
                             "sign_p": sign_test_p(d)})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== settings won (mean over seeds), per metric")
    for m in ["pos_per_call", "kinds_coverage", "proxy_f1"]:
        piv = mean[m].unstack()
        best = piv.idxmax(axis=1)
        print(f"\n{m}: best method per setting")
        print(pd.concat([best.rename("best"), piv.max(axis=1).rename("value")], axis=1).to_string())


if __name__ == "__main__":
    sys.exit(main())

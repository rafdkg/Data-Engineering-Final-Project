"""Compare local QSB-Pool runs (results/<tag>/) with every A100 baseline on the SAME (task, rate, seed, budget) runs,
gold labels. Works on partial results (only the runs that exist are compared).

  python compare_pool.py gold_pool_lr [more tags...]
"""
import glob
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
H = pd.read_csv(HERE.parent / "hpc_results" / "unz" / "results" / "all_hpc.csv")
H = H[(H.condition == "gold") & H.budget.isin([500, 2000])].copy()
K = ["task", "pos_rate", "seed", "budget"]
M3 = {"ref_pos_per_call": "positives/call", "kinds_coverage": "kinds", "proxy_f1": "F1"}

loc = []
for tag in sys.argv[1:]:
    for f in glob.glob(str(HERE / "results" / tag / "*.csv")):
        d = pd.read_csv(f)
        d["method"] = d["method"] + ("" if tag == "gold_pool_lr" else f"@{tag}")
        loc.append(d)
L = pd.concat(loc)
for d in (H, L):
    d["pos_rate"] = d["pos_rate"].astype(str)
runs = L[K].drop_duplicates()
Hs = H.merge(runs, on=K)
A = pd.concat([Hs, L], ignore_index=True)
print(f"runs compared: {len(runs)} of 90 (task x rate x seed x budget)\n")
tab = A.groupby("method")[list(M3)].mean().rename(columns=M3).sort_values("positives/call", ascending=False)
pd.set_option("display.width", 200)
print(tab.round(3).to_string())
for new in L.method.unique():
    print(f"\n{new} vs each method, paired wins-losses (p):")
    a = A[A.method == new].set_index(K)
    for b in tab.index:
        if b == new:
            continue
        x = A[A.method == b].set_index(K)
        cells = []
        for k, n in M3.items():
            diff = (a[k] - x[k].reindex(a.index)).dropna()
            w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
            p = binomtest(w, w + l).pvalue if w + l else 1.0
            cells.append(f"{n} {w}-{l} ({p:.2g})")
        print(f"  {b:20s} " + " | ".join(cells))

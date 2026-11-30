"""Tune QSB-Auto (tau, rand_hi) on the 20NG dev task only, seeds 100-102, LR proxy, budget 500/2000."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(next(HERE.parent.glob("Data-Engineering-Final-Project-*"))), str(HERE.parent / "tri")]
import qsb_auto  # noqa
from bench import kinds_metrics
from nhs.labelers import Labeler
from nhs.run import run_one
from nhs.tasks import build_context
rows = []
grid = [dict(tau=t, rand_hi=r) for t, r in itertools.product([0.01, 0.02, 0.03], [0.3, 0.5, 0.7])]
for pr in [None, 0.05, 0.01, 0.005]:
    for seed in [100, 101, 102]:
        ctx = build_context("20ng_comp", pr, seed)
        for budget in [500, 2000]:
            cands = [("random", {}), ("qsb", {})] + [("qsb_auto", g) for g in grid]
            for m, params in cands:
                row, _, Li = run_one(ctx, m, params, budget, 25, seed, Labeler(ctx.labels))
                k = kinds_metrics(ctx, Li, ctx.labels[Li])
                rows.append({"pr": "nat" if pr is None else pr, "seed": seed, "budget": budget, "m": m + (json.dumps(params) if params else ""),
                             "ppc": row["pos_per_call"], "kinds": k["kinds_coverage"], "f1": row["proxy_f1"],
                             "switched": int(qsb_auto.LAST[0].switched) if m == "qsb_auto" else ""})
        print(pr, seed, flush=True)
d = pd.DataFrame(rows)
d.to_csv(HERE / "results" / "dev_auto.csv", index=False)
g = d.groupby(["pr", "budget", "m"])[["ppc", "kinds", "f1"]].mean().unstack(["pr", "budget"])
pd.set_option("display.width", 250)
print(g.round(3).to_string())
print(d.groupby("m")[["ppc", "kinds", "f1"]].mean().round(3).to_string())
print(d[d.m.str.startswith("qsb_auto")].groupby(["m", "pr"]).switched.mean().unstack().to_string())

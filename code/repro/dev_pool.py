"""Tune QSB-Pool on the 20NG dev task only (seeds 100-102, budgets 500/2000, natural ~26%, 5%, 1%, 0.5% positives).
References on the same runs: QSB, SEALS, AnchorAL (query start).

  python dev_pool.py <out_name> '<json list of configs>'      (configs = qsb_pool params)
Writes results/<out_name>.csv; prints means per config and the references.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(next(HERE.parent.glob("Data-Engineering-Final-Project-*"))), str(HERE.parent / "tri")]
import anchoral  # noqa: F401,E402
import qsb_pool as QP  # noqa: E402
from bench import kinds_metrics  # noqa: E402
from nhs.labelers import Labeler  # noqa: E402
from nhs.metrics import prf  # noqa: E402
from nhs.proxy import predict_proba  # noqa: E402
from nhs.run import run_one  # noqa: E402
from nhs.tasks import build_context  # noqa: E402

out_name = sys.argv[1]
configs = json.loads(sys.argv[2])
refs = [("qsb", {}), ("seals_mlp", {}), ("anchoral", {"init": "query"})] if "--no-refs" not in sys.argv else []
rates = [None, 0.05, 0.01, 0.005]
seeds = [100, 101, 102]
rows = []
t0 = time.time()
for pr in rates:
    for seed in seeds:
        ctx = build_context("20ng_comp", pr, seed)
        ev = ctx.eval_mask & (ctx.y >= 0)
        for budget in [500, 2000]:
            cands = refs + [("qsb_pool", c) for c in configs]
            for m, params in cands:
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, m, dict(params), budget, 25, seed, Labeler(ctx.labels))
                f1 = row["proxy_f1"]
                if m == "qsb_pool":
                    smp = QP.LAST[0]
                    mod = smp.final_model()
                    thr = smp.threshold(mod)
                    yp = (predict_proba(mod, ctx.emb[ev]) >= thr).astype(int) if mod is not None else np.zeros(ev.sum(), int)
                    f1 = prf(ctx.y[ev], yp)[2]
                k = kinds_metrics(ctx, Li, ctx.labels[Li])
                rows.append({"pr": "nat" if pr is None else pr, "seed": seed, "budget": budget,
                             "m": m if m != "qsb_pool" else "pool" + json.dumps(params, sort_keys=True),
                             "ppc": row["pos_per_call"], "kinds": k["kinds_coverage"], "f1": f1,
                             "sec": time.perf_counter() - t1})
        print(f"done {pr} {seed} {time.time() - t0:.0f}s", flush=True)
d = pd.DataFrame(rows)
d.to_csv(HERE / "results" / f"{out_name}.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 120)
print(d.groupby("m")[["ppc", "kinds", "f1", "sec"]].mean().round(4).sort_values("f1").to_string())

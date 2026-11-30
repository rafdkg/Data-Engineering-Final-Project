"""Tune QSB-Anchor (anc_frac, anc_classes) on the 20NG dev task only: seeds 100-102, LR proxy, budgets 500/2000,
natural (~26%), 5%, 1%, 0.5% positives. Reference: plain QSB and AnchorAL (query start).

Selection rule, fixed before looking at results: among configs whose mean positives per call is at least 90% of
QSB's and whose mean kinds coverage is at least QSB's - 0.01, take the highest mean F1. If none qualifies,
QSB-Anchor is reported as not helping, with the best-F1 config shown.
"""
import itertools
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(next(HERE.parent.glob("Data-Engineering-Final-Project-*"))), str(HERE.parent / "tri")]
import anchoral  # noqa: F401,E402
import qsb_anchor  # noqa: F401,E402
from bench import kinds_metrics  # noqa: E402
from nhs.labelers import Labeler  # noqa: E402
from nhs.run import run_one  # noqa: E402
from nhs.tasks import build_context  # noqa: E402

grid = [dict(anc_frac=f, anc_classes=c) for f, c in itertools.product([0.1, 0.2, 0.3, 0.5], ["both", "pos"])]
QUICK = os.environ.get("DEV_QUICK") == "1"  # smoke test only: one setting, nothing kept
OUT = "dev_anchor_smoke" if QUICK else "dev_anchor"
rows = []
for pr in ([0.01] if QUICK else [None, 0.05, 0.01, 0.005]):
    for seed in ([100] if QUICK else [100, 101, 102]):
        ctx = build_context("20ng_comp", pr, seed)
        for budget in ([500] if QUICK else [500, 2000]):
            cands = [("qsb", {}), ("anchoral", {"init": "query"})] + [("qsb_anchor", g) for g in grid]
            for m, params in cands:
                row, _, Li = run_one(ctx, m, params, budget, 25, seed, Labeler(ctx.labels))
                k = kinds_metrics(ctx, Li, ctx.labels[Li])
                rows.append({"pr": "nat" if pr is None else pr, "seed": seed, "budget": budget,
                             "m": m + (json.dumps(params, sort_keys=True) if m == "qsb_anchor" else ""),
                             "ppc": row["pos_per_call"], "kinds": k["kinds_coverage"], "f1": row["proxy_f1"]})
        print("done", pr, seed, flush=True)
d = pd.DataFrame(rows)
(HERE / "results").mkdir(exist_ok=True)
d.to_csv(HERE / "results" / f"{OUT}.csv", index=False)
pd.set_option("display.width", 250)
print(d.groupby(["pr", "budget", "m"])[["ppc", "kinds", "f1"]].mean().unstack(["pr", "budget"]).round(3).to_string())
ov = d.groupby("m")[["ppc", "kinds", "f1"]].mean()
print(ov.round(4).to_string())
q = ov.loc["qsb"]
ok = ov[ov.index.str.startswith("qsb_anchor") & (ov.ppc >= 0.9 * q.ppc) & (ov.kinds >= q.kinds - 0.01)]
pick = ok.f1.idxmax() if len(ok) else None
allq = ov[ov.index.str.startswith("qsb_anchor")]
best = allq.f1.idxmax()
params = lambda name: json.loads(name[len("qsb_anchor"):]) if name else None  # noqa: E731
print("QSB:", q.round(4).to_dict())
print("CHOSEN:", pick, ok.loc[pick].round(4).to_dict() if pick else "none qualifies")
print("BEST F1:", best, allq.loc[best].round(4).to_dict())
(HERE / "results" / f"{OUT}_choice.json").write_text(json.dumps({
    "rule": "max mean F1 s.t. ppc >= 0.9*QSB and kinds >= QSB-0.01 (20NG dev, seeds 100-102)",
    "chosen_params": params(pick), "best_f1_params": params(best), "qsb": q.to_dict(),
    "chosen_stats": ok.loc[pick].to_dict() if pick else None, "best_f1_stats": allq.loc[best].to_dict()}, indent=1))

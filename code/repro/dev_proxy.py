"""20NG dev only: which final proxy gives the best F1 for a given labelled set? Samplers are run once; every proxy
variant is then trained on the same labelled rows (no extra LLM calls), so sampling and proxy are measured apart.

  python dev_proxy.py <out_name> '<json {name: [method, params]}>'
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(next(HERE.parent.glob("Data-Engineering-Final-Project-*"))), str(HERE.parent / "tri")]
import qsb_pool as QP  # noqa: E402
from nhs.labelers import Labeler  # noqa: E402
from nhs.metrics import prf  # noqa: E402
from nhs.run import run_one  # noqa: E402
from nhs.tasks import build_context  # noqa: E402

out_name = sys.argv[1]
samplers = json.loads(sys.argv[2])


def lr(X, y, sw=None, C=1.0, balanced=True):
    m = LogisticRegression(class_weight="balanced" if balanced else None, max_iter=1000, C=C)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, y, sample_weight=sw)
    return m


def prob(m, X):
    z = X @ m.coef_.ravel() + m.intercept_[0]
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


rows = []
t0 = time.time()
for pr in [None, 0.05, 0.01, 0.005]:
    for seed in [100, 101, 102]:
        ctx = build_context("20ng_comp", pr, seed)
        ev = ctx.eval_mask & (ctx.y >= 0)
        yt, Xe = ctx.y[ev], ctx.emb[ev]
        for budget in [500, 2000]:
            for name, (meth, params) in samplers.items():
                row, _, Li = run_one(ctx, meth, dict(params), budget, 25, seed, Labeler(ctx.labels))
                Li = np.asarray(Li)
                Y = ctx.labels[Li].astype(int)
                if Y.min() == Y.max():
                    continue
                X = ctx.emb[Li]
                avail = ctx.pool_mask.copy()
                avail[Li] = False
                rest = np.flatnonzero(avail)
                prng = np.random.default_rng([seed, budget, 7])
                rec = {"pr": "nat" if pr is None else pr, "seed": seed, "budget": budget, "sampler": name}
                base = lr(X, Y)
                pb = prob(base, Xe)
                rec["plain"] = prf(yt, (pb >= .5).astype(int))[2]
                rec["oracle_thr"] = max(prf(yt, (pb >= t).astype(int))[2] for t in np.linspace(.02, .98, 49))
                for C in [0.1, 10.0]:
                    rec[f"C{C}"] = prf(yt, (prob(lr(X, Y, C=C), Xe) >= .5).astype(int))[2]
                # pseudo-negatives: random unlabelled pool rows not scored >= 0.5 by the plain proxy
                pr_rest = prob(base, ctx.emb[rest])
                safe = rest[pr_rest < 0.5]
                for n in [1000, 5000]:
                    U = prng.choice(safe, size=min(n, safe.size), replace=False)
                    for w in [0.05, 0.2, 1.0]:
                        m = lr(np.vstack([X, ctx.emb[U]]), np.concatenate([Y, np.zeros(len(U), int)]),
                               sw=np.concatenate([np.ones(len(Y)), np.full(len(U), w)]))
                        rec[f"pu{n}_w{w}"] = prf(yt, (prob(m, Xe) >= .5).astype(int))[2]
                # pseudo-positives: the k nearest unlabelled neighbours of each labelled positive, weight wp;
                # optionally with 1,000 pseudo-negatives (weight 0.2) as above
                P = Li[Y == 1]
                U1 = prng.choice(safe, size=min(1000, safe.size), replace=False)
                for kp in [3, 10]:
                    nb = np.unique(ctx.neighbors(P, kp))
                    nb = nb[avail[nb]]
                    for wp in [0.2, 0.5]:
                        for neg in [False, True]:
                            Xs = [X, ctx.emb[nb]] + ([ctx.emb[U1]] if neg else [])
                            ys = [Y, np.ones(len(nb), int)] + ([np.zeros(len(U1), int)] if neg else [])
                            ws = [np.ones(len(Y)), np.full(len(nb), wp)] + ([np.full(len(U1), 0.2)] if neg else [])
                            m = lr(np.vstack(Xs), np.concatenate(ys), sw=np.concatenate(ws))
                            rec[f"pp{kp}_w{wp}{'_pu' if neg else ''}"] = prf(yt, (prob(m, Xe) >= .5).astype(int))[2]
                # prevalence-matched threshold on the plain proxy, using the sampler's random rows if any
                s = QP.LAST[0] if meth == "qsb_pool" else None
                if s is not None:
                    for mode in ["prev", "lcb_down", "prev_down"]:
                        s.pu["thr"] = mode
                        rec[f"thr_{mode}"] = prf(yt, (pb >= s.threshold(base)).astype(int))[2]
                rows.append(rec)
        print(f"done {pr} {seed} {time.time() - t0:.0f}s", flush=True)
d = pd.DataFrame(rows)
d.to_csv(HERE / "results" / f"{out_name}.csv", index=False)
pd.set_option("display.width", 250)
cols = [c for c in d.columns if c not in ("pr", "seed", "budget", "sampler")]
print(d.groupby("sampler")[cols].mean().round(3).T.to_string())
print(d.groupby(["sampler", "pr"])[["plain", "oracle_thr", "pu5000_w0.2", "pu1000_w0.2"]].mean().round(3).to_string())

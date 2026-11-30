"""Head-to-head benchmark on the exact QSB tasks / splits / seeds / budgets / proxy.

Every run goes through the original ``nhs.run.run_one`` (pinned commit 21eaf82): same Labeler,
same batch loop and assertions, same final class-weighted LR at threshold 0.5, same holdout.
This script only adds metrics computed from the labeled rows that run_one returns.

Usage (from the repo root, so that ``nhs`` is importable):
  python ../tri/bench.py --phase dev   --workers 8      # seeds 100-102, dev tasks only (tuning)
  python ../tri/bench.py --phase final --workers 8      # seeds 0-4, all QSB tasks
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))  # restored pinned QSB repo
sys.path[:0] = [str(HERE), str(REPO)]

# Same grid as configs/main_{20ng,toxic,jigsaw,shark}.yaml in the QSB repository
FINAL_GRID = [
    ("20ng_comp", [0.05, 0.01, 0.005], [500], "gold"),
    ("toxic_conv", [None, 0.01, 0.005, 0.001], [500], "gold"),
    ("jigsaw_threat", [None], [500], "gold"),
    ("jigsaw_severe", [None, 0.005], [500], "gold"),
    ("lts_shark", [None, 0.01, 0.005], [500, 2000], "lts_label"),
]
# Tuning uses only QSB's development/control dataset (20NG) at seeds QSB never used, so the three
# main datasets (Toxic Conversations, Jigsaw, LTS Shark) stay untouched until the final run.
DEV_GRID = [
    ("20ng_comp", [0.05, 0.01, 0.005], [500], "gold"),
]
BASELINES = {
    "random": {},          # Chung et al. default sampler
    "topk": {},            # Chung et al. Table 10 Top-K
    "keyword": {},         # LTS knowledge-based sampling
    "seals_mlp": {},
    "lts_lr": {},          # LTS with LR proxy, as in the QSB repo
    "lts_lr_b0": {"base": "lts_lr", "f1_baseline": 0.0},  # friendlier LTS stand-in (see report)
    "qsb": {},
}


def kinds_metrics(ctx, Li, labels_used):
    """Label-free 'distinct kinds' measure fixed per (task, rate, seed): k-means over the pool's
    positive rows (gold where available, else the labeler's labels); count clusters hit."""
    from sklearn.cluster import KMeans

    pos_def = ctx.y if ctx.has_full_gold else ctx.labels
    P = np.flatnonzero((pos_def == 1) & ctx.pool_mask)
    if P.size < 4:
        return {"kinds_total": int(P.size > 0), "kinds_covered": int(np.isin(P, Li).any()), "kinds_coverage": ""}
    key = ("kinds_clusters",)
    if key not in ctx.cache:
        k = int(min(20, max(2, P.size // 5)))
        lab = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(ctx.emb[P])
        ctx.cache[key] = (P, lab, k)
    P, lab, k = ctx.cache[key]
    hit = np.isin(P, Li)
    cov = int(np.unique(lab[hit]).size)
    return {"kinds_total": k, "kinds_covered": cov, "kinds_coverage": cov / k}


def subtype_deff(ctx, Li):
    if not ctx.has_full_gold:
        return ""
    st = ctx.subtype[Li][ctx.y[Li] == 1]
    st = st[st >= 0]
    if st.size == 0:
        return 0.0
    _, c = np.unique(st, return_counts=True)
    p = c / c.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def job(args):
    task, pos_rate, seed, budgets, label_source, methods, out_dir = args
    out = Path(out_dir) / f"{task}__{'nat' if pos_rate is None else pos_rate}__s{seed}.csv"
    if out.exists():
        return str(out), "skip"
    import samplers_tri  # noqa: F401  (registers TRIAD methods)
    from sklearn.metrics import average_precision_score
    from nhs.labelers import Labeler
    from nhs.proxy import fit_lr, predict_proba
    from nhs.run import run_one
    from nhs.samplers import resolve
    from nhs.tasks import build_context

    ctx = build_context(task, pos_rate, seed, label_source=label_source)
    rows = []
    for budget in budgets:
        for m, params in methods.items():
            labeler = Labeler(ctx.labels, 0.0, seed)
            t0 = time.perf_counter()
            row, trace, Li = run_one(ctx, m, params, budget, 25, seed, labeler)
            wall = time.perf_counter() - t0
            Yi = ctx.labels[Li]
            model = fit_lr(ctx.emb[Li], Yi)
            ev = (ctx.eval_mask if ctx.eval_mask is not None else ~np.isin(np.arange(len(ctx.y)), Li)) & (ctx.y >= 0)
            ap = (average_precision_score(ctx.y[ev], predict_proba(model, ctx.emb[ev]))
                  if model is not None and ctx.y[ev].sum() > 0 else 0.0)
            base, full = resolve(m, params)
            rows.append({
                "task": task, "pos_rate": "natural" if pos_rate is None else pos_rate, "seed": seed,
                "budget": budget, "method": m, "base_method": base,
                "params": json.dumps(full, sort_keys=True, default=str),
                "n_rows": len(ctx.y), "pool_pos_labeler": int((ctx.labels[ctx.pool_mask] == 1).sum()),
                **row, "proxy_ap": ap, "subtype_deff": subtype_deff(ctx, Li),
                **kinds_metrics(ctx, Li, Yi), "wall_s": wall,
            })
    keys = list(rows[0].keys())
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    return str(out), "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["dev", "final", "confirm"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--methods", nargs="*", help="restrict to these method names")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--presets", default="", help="JSON dict of extra TRIAD presets {name: params}")
    args = ap.parse_args()

    import samplers_tri
    extra = json.loads(args.presets) if args.presets else {}
    tri = {n: {} for n in samplers_tri.PRESETS_TRI}
    tri.update({n: {"base": "triad", **p} for n, p in extra.items()})
    methods = {**BASELINES, **tri}
    if args.methods:
        methods = {m: p for m, p in methods.items() if m in args.methods}
    grid = DEV_GRID if args.phase == "dev" else FINAL_GRID
    seeds = {"dev": [100, 101, 102], "final": [0, 1, 2, 3, 4], "confirm": [5, 6, 7, 8, 9]}[args.phase]
    out_dir = HERE / "results" / (args.phase + (f"_{args.tag}" if args.tag else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(t, pr, s, b, ls, methods, str(out_dir))
            for t, prs, b, ls in grid if not args.tasks or t in args.tasks
            for pr in prs for s in seeds]
    # biggest tables first so the pool stays busy
    jobs.sort(key=lambda j: 0 if j[0].startswith("jigsaw") else 1)
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, (path, status) in enumerate(pool.imap_unordered(job, jobs), 1):
            print(f"[{i}/{len(jobs)} {time.time() - t0:6.0f}s] {status} {Path(path).name}", flush=True)


if __name__ == "__main__":
    main()

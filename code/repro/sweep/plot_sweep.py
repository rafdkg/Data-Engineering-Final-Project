"""Sensitivity curves for QSB's design values (exp_sweep_cpu.sbatch results).

Reads results/sweep_<cond>_<curve>/*.csv (cond = gold | llm) and writes, into results/sweep_summary/:
  sweep_curves.png   - rows = design value, columns = true positives per call, kinds, gold F1;
                       mean of the runs per point with a 95% band; gold labels blue, Qwen orange
  sweep_summary.json - every point (for the deck)
  sweep_summary.md   - the same as tables, plus a held-out check of each curve's best F1 value

Held-out check, the same protocol as QSB-Switch: the value with the best mean F1 on seed 0 (both label sources,
budgets 500 and 2,000) is compared with the default on seeds 1-4 only, paired by run (sign test).
usage: python repro/sweep/plot_sweep.py [results_dir]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
OUT = RES / "sweep_summary"

CURVES = {  # panel -> (curve dirs, knob, default value, x label, x scale)
    "clusters": (["clusters"], "n_clusters", 50, "k-means clusters", "log"),
    "seeds": (["seeds_cap3", "seeds_nocap"], "seed_frac", 0.10, "share of budget for seed rows", "linear"),
    "random": (["random"], "random_frac", 0.15, "share of each batch that is random", "linear"),
    "cap": (["cap"], "seed_cap", 3, "max seed rows per cluster", "cap"),
}
METRICS = [("ppc_true", "True positives per call"), ("kinds_coverage", "Kinds covered"), ("proxy_f1", "Gold F1")]
COND = {"gold": ("Gold labels", "#257de0"), "llm": ("Qwen labels", "#f47230")}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NOCAP = 100000


def load() -> pd.DataFrame:
    frames = []
    for cond in COND:
        for curve in {c for v in CURVES.values() for c in v[0]}:
            for f in glob.glob(str(RES / f"sweep_{cond}_{curve}" / "*.csv")):
                d = pd.read_csv(f)
                d = d[d.method.astype(str).str.startswith("sweep:")]
                d["cond"], d["curve"] = cond, curve
                frames.append(d)
    if not frames:
        sys.exit(f"no sweep results under {RES}")
    d = pd.concat(frames, ignore_index=True)
    # true positives per call: the labels bought are the gold labels in gold runs; with Qwen, count gold positives
    d["ppc_true"] = np.where(d.cond == "gold", d.pos_per_call, d.ref_pos_per_call)
    d["kinds_coverage"] = pd.to_numeric(d.kinds_coverage, errors="coerce")
    d["seed_share"] = d.n_seed_rows / d.budget
    d["run"] = d.task + "|" + d.pos_rate.astype(str) + "|" + d.budget.astype(str) + "|" + d.seed.astype(str)
    return d


def agg(g: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Mean of each value over the runs; the band is the 95% CI of the paired difference from the default on the
    same run (setting, budget, seed), so the large spread between datasets does not hide a real effect."""
    out = {"n": int(len(g)), "seed_share": float(g.seed_share.mean())}
    gi, ri = g.set_index("run"), ref.set_index("run")
    for m, _ in METRICS:
        x = g[m].dropna().to_numpy(float)
        out[m] = float(x.mean()) if len(x) else float("nan")
        dif = (gi[m] - ri[m]).dropna().to_numpy(float)
        out[m + "_ci"] = float(1.96 * dif.std(ddof=1) / np.sqrt(len(dif))) if len(dif) > 1 else 0.0
        out[m + "_diff"] = float(dif.mean()) if len(dif) else float("nan")
    return out


def default_rows(d: pd.DataFrame, curve: str, cond: str) -> pd.DataFrame:
    """The designed default (50 clusters, 10% seeds with cap 3, 15% random) run in the same sweep."""
    knob, dflt = {"clusters": ("n_clusters", 50), "seeds_cap3": ("seed_frac", 0.10), "seeds_nocap": ("seed_frac", 0.10),
                  "random": ("random_frac", 0.15), "cap": ("seed_cap", 3)}[curve]
    src = "seeds_cap3" if curve == "seeds_nocap" else curve
    return d[(d.curve == src) & (d.cond == cond) & np.isclose(d.sweep_value, dflt)]


def sign_p(w: int, l: int) -> float:
    from math import comb
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    d = load()
    OUT.mkdir(parents=True, exist_ok=True)
    pts = {}
    for panel, (curves, knob, dflt, _, _) in CURVES.items():
        for curve in curves:
            for cond in COND:
                g = d[(d.curve == curve) & (d.cond == cond)]
                ref = default_rows(d, curve, cond)
                pts[f"{curve}|{cond}"] = [{"value": float(v), **agg(gv, ref)} for v, gv in g.groupby("sweep_value")]

    # held-out check: best F1 on seed 0 (both label sources) vs the default, on seeds 1-4
    checks = {}
    for panel, (curves, knob, dflt, _, _) in CURVES.items():
        for curve in curves:
            g = d[d.curve == curve]
            s0 = g[g.seed == 0].groupby("sweep_value").proxy_f1.mean()
            if s0.empty:
                continue
            best = float(s0.idxmax())
            ref = dflt if curve != "seeds_nocap" else None
            h = g[g.seed > 0]
            if ref is None:  # the no-cap curve has no default point: compare with the designed default (cap 3, 10%)
                h_def = d[(d.curve == "seeds_cap3") & (d.seed > 0) & np.isclose(d.sweep_value, 0.10)]
            else:
                h_def = h[np.isclose(h.sweep_value, ref)]
            h_best = h[np.isclose(h.sweep_value, best)]
            k = ["cond", "run"]
            pair = h_best.set_index(k).proxy_f1.to_frame("best").join(h_def.set_index(k).proxy_f1.to_frame("default"), how="inner")
            diff = pair["best"] - pair["default"]
            w, l = int((diff > 1e-9).sum()), int((diff < -1e-9).sum())
            checks[curve] = {"knob": knob, "default": dflt, "best_on_seed0": best,
                             "seed0_f1_best": float(s0.max()),
                             "seed0_f1_default": float(s0.get(dflt, np.nan)) if ref is not None else None,
                             "heldout_f1_best": float(pair["best"].mean()) if len(pair) else None,
                             "heldout_f1_default": float(pair["default"].mean()) if len(pair) else None,
                             "heldout_wins": w, "heldout_losses": l, "heldout_p": sign_p(w, l), "heldout_pairs": int(len(pair))}

    (OUT / "sweep_summary.json").write_text(json.dumps({"points": pts, "checks": checks}, indent=1), encoding="utf-8")
    plot(pts)
    write_md(pts, checks)
    print(f"wrote {OUT}")


def xpos(panel, v):
    if panel == "cap":
        order = [1, 2, 3, 5, 10, 20, NOCAP]
        return order.index(int(v)) if int(v) in order else np.nan
    return v


def plot(pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "text.color": INK})
    fig, axes = plt.subplots(len(CURVES), 3, figsize=(10.5, 11), constrained_layout=True)
    for r, (panel, (curves, knob, dflt, xlabel, scale)) in enumerate(CURVES.items()):
        for c, (m, mname) in enumerate(METRICS):
            ax = axes[r, c]
            ax.set_facecolor("#ffffff")
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for curve in curves:
                ls = "--" if curve.endswith("nocap") else "-"
                for cond, (cname, col) in COND.items():
                    P = pts.get(f"{curve}|{cond}", [])
                    if not P:
                        continue
                    x = np.array([xpos(panel, p["value"]) for p in P], float)
                    y = np.array([p[m] for p in P])
                    e = np.array([p[m + "_ci"] for p in P])
                    o = np.argsort(x)
                    x, y, e = x[o], y[o], e[o]
                    ax.fill_between(x, y - e, y + e, color=col, alpha=0.12, linewidth=0)
                    lab = cname + (" (no seed cap)" if ls == "--" else (" (cap 3)" if panel == "seeds" else ""))
                    ax.plot(x, y, ls, color=col, linewidth=2, marker="o", markersize=4.5,
                            markeredgecolor="#ffffff", markeredgewidth=0.8, label=lab)
            ax.axvline(xpos(panel, dflt), color=INK2, linestyle=":", linewidth=1)
            if scale == "log":
                ax.set_xscale("log")
                ax.set_xticks([5, 10, 20, 50, 100, 300])
                ax.set_xticklabels(["5", "10", "20", "50", "100", "300"])
            elif scale == "cap":
                ax.set_xticks(range(7))
                ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "none"])
            else:
                ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
            if r == 0:
                ax.set_title(mname, fontsize=11, fontweight="bold", loc="left")
            ax.set_xlabel(xlabel)
            if c == 0:
                ax.legend(frameon=False, fontsize=8, loc="best")
            ax.text(xpos(panel, dflt), 1.0, " default", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.5,
                    va="top", ha="left")
    fig.suptitle("QSB-Synth with one design value changed (LR proxy; 9 settings × budgets 500, 2,000 × 5 seeds)\n"
                 "Band: 95% CI of the paired difference from the default on the same run.",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(OUT / "sweep_curves.png", dpi=200, facecolor="#ffffff")


def write_md(pts, checks):
    L = ["# QSB design-value sweep", "",
         "QSB-Synth (QSB-Switch's sampler), LR proxy, one value changed at a time. Each point: mean of "
         f"{max(p['n'] for P in pts.values() for p in P)} runs per label source (settings × budgets 500 and 2,000 × "
         "seeds). Seed share = seed rows actually taken / budget.", ""]
    for panel, (curves, knob, dflt, xlabel, _) in CURVES.items():
        for curve in curves:
            L += [f"## {curve} ({knob}, default {dflt})", "",
                  "| value | seed share | gold: TP/call | kinds | F1 | Qwen: TP/call | kinds | F1 |", "|" + "---|" * 8]
            G = {p["value"]: p for p in pts.get(f"{curve}|gold", [])}
            Q = {p["value"]: p for p in pts.get(f"{curve}|llm", [])}
            for v in sorted(set(G) | set(Q)):
                g, q = G.get(v, {}), Q.get(v, {})
                f = lambda p, k: f"{p[k]:.3f}" if k in p and p[k] == p[k] else "–"
                vs = "none" if v == NOCAP else (f"{v:g}")
                L.append(f"| {vs} | {g.get('seed_share', q.get('seed_share', float('nan'))):.3f} | {f(g, 'ppc_true')} | "
                         f"{f(g, 'kinds_coverage')} | {f(g, 'proxy_f1')} | {f(q, 'ppc_true')} | {f(q, 'kinds_coverage')} | "
                         f"{f(q, 'proxy_f1')} |")
            ck = checks.get(curve)
            if ck:
                L += ["", f"Held-out check: best F1 on seed 0 = {ck['best_on_seed0']:g}; on seeds 1–4 its F1 is "
                          f"{ck['heldout_f1_best']:.3f} vs {ck['heldout_f1_default']:.3f} for the default, wins–losses "
                          f"{ck['heldout_wins']}–{ck['heldout_losses']} (p = {ck['heldout_p']:.3g}, {ck['heldout_pairs']} pairs)."]
            L.append("")
    (OUT / "sweep_summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

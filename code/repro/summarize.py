"""Summarize results/<tag>: the three target values, speed per stage, LLM tokens per method.

Token model: from the real Gemini calls in cache/gemini_labels.sqlite (gemini_calib.py), per task
fit  prompt_tokens = a + b * chars(text)  and the mean output tokens; each method is charged for
exactly the rows it labeled (one call per row). Latency per call = measured median.
"""
from __future__ import annotations

import glob
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))
sys.path[:0] = [str(HERE), str(REPO)]

NAMES = {"chung": "Chung (random+LR)", "lts_bert": "LTS (BERT)", "qsb": "QSB (LR)", "qsb_bert": "QSB+BERT",
         "qsb_auto": "QSB-Auto (LR)", "qsb_auto_hy": "QSB-Auto (LR / BERT if common)"}
OURS = ["qsb", "qsb_bert", "qsb_auto", "qsb_auto_hy"]
PAPERS = ["chung", "lts_bert"]
# USD per 1M tokens used for the $ column (gemini-3.5-flash-lite / gemini-3.5-flash list prices
# are assumptions; GPT-4 cost from the LTS paper: ~$0.02 per labeled ad)
PRICE = {"in": 0.10, "out": 0.40}


def token_model():
    from nhs.tasks import load_texts
    con = sqlite3.connect(HERE / "cache" / "gemini_labels.sqlite")
    df = pd.read_sql("select * from lab", con)
    con.close()
    model = {}
    for task, g in df.groupby("task"):
        src = "jigsaw_threat" if task == "jigsaw_severe" else task
        texts = load_texts(src)
        ch = np.array([min(len(texts[r]), 2000) for r in g["row"]])
        b, a = np.polyfit(ch, g["tok_in"].to_numpy(), 1)
        model[task] = {"a": a, "b": b, "out": g["tok_out"].mean(), "lat_med": g["latency"].median(),
                       "lat_p90": g["latency"].quantile(0.9), "n_calls": len(g), "models": sorted(g["model"].unique())}
    return df, model


def gemini_agreement(df):
    from nhs.tasks import build_context
    rows = []
    for (task, mdl), g in df.groupby(["task", "model"]):
        ctx = build_context(task, None, 0, label_source="lts_label" if task == "lts_shark" else "gold")
        pos_of = {int(o): int(l) for o, l in zip(ctx.idx, ctx.labels)}
        ref = np.array([pos_of[int(r)] for r in g["row"]])
        llm = g["label"].to_numpy().clip(0, 1)
        rows.append({"task": task, "model": mdl, "n": len(g), "ref_pos": int(ref.sum()),
                     "recall_on_ref_pos": float(llm[ref == 1].mean()) if ref.sum() else np.nan,
                     "fpr_on_ref_neg": float(llm[ref == 0].mean()),
                     "unparsed": int((g["label"] < 0).sum())})
    return pd.DataFrame(rows)


def main(tags=("main",)):
    tag = "+".join(tags)
    files = [f for t in tags for f in glob.glob(str(HERE / "results" / t / "*.csv"))]
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["setting"] = d.task + "|" + d.pos_rate.astype(str) + "|b" + d.budget.astype(str)
    ef = HERE / "results" / "embed_timing.json"
    emb = json.loads(ef.read_text()) if ef.exists() else {k: {"minilm_cuda_s_full_table": 0.0, "n_rows": 1} for k in ["toxic_conv", "jigsaw_threat", "lts_shark"]}
    src = {"toxic_conv": "toxic_conv", "jigsaw_threat": "jigsaw_threat", "jigsaw_severe": "jigsaw_threat", "lts_shark": "lts_shark"}
    d["t_embed_s"] = [emb[src[t]]["minilm_cuda_s_full_table"] * n / emb[src[t]]["n_rows"] if m != "lts_bert" else 0.0
                      for t, n, m in zip(d.task, d.n_rows, d.method)]
    d["t_total_compute_s"] = d.t_compute_s + d.t_embed_s
    calib, tm = token_model()
    d["tok_in"] = [tm[t]["a"] * c + tm[t]["b"] * ch for t, c, ch in zip(d.task, d.calls, d.chars_labeled)]
    d["tok_out"] = [tm[t]["out"] * c for t, c in zip(d.task, d.calls)]
    d["usd"] = (d.tok_in * PRICE["in"] + d.tok_out * PRICE["out"]) / 1e6
    n_batches = {"chung": lambda b: 1, "lts_bert": lambda b: 10, "qsb": lambda b: b // 25, "qsb_bert": lambda b: b // 25}
    d["llm_wall_s"] = [n_batches[m](b) * tm[t]["lat_p90"] for m, b, t in zip(d.method, d.budget, d.task)]
    d["llm_serial_s"] = [c * tm[t]["lat_med"] for c, t in zip(d.calls, d.task)]
    d["kinds"] = d.kinds_coverage.fillna(0)
    d["ppc"] = d.pos_per_call
    d["f1"] = d.proxy_f1

    lines = []
    P = lambda s="": lines.append(s)  # noqa: E731
    P(f"# results/{tag}: {d.seed.nunique()} seeds, {d.setting.nunique()} settings x budgets, methods {sorted(d.method.unique())}")
    P()
    P("## Gemini calibration (real calls)")
    P(gemini_agreement(calib).round(3).to_string(index=False))
    P(pd.DataFrame(tm).T[["n_calls", "a", "b", "out", "lat_med", "lat_p90"]].round(3).to_string())
    P()
    g = d.groupby(["setting", "method"])[["ppc", "kinds", "f1", "proxy_ap", "t_total_compute_s", "tok_in"]].mean()
    P("## Per setting (mean over seeds)")
    P(g.unstack("method")[["ppc", "kinds", "f1"]].round(3).to_string())
    P()
    P("## Overall means")
    ov = d.groupby("method")[["ppc", "kinds", "f1", "proxy_ap", "t_embed_s", "t_prep_s", "t_loop_s", "t_final_train_s",
                              "t_infer_table_s", "t_total_compute_s", "llm_wall_s", "tok_in", "tok_out", "usd"]].mean()
    P(ov.round(3).to_string())
    for b, gb in d.groupby("budget"):
        P(f"\n## Budget {b}")
        P(gb.groupby("method")[["ppc", "kinds", "f1", "t_total_compute_s", "tok_in"]].mean().round(3).to_string())
    P()
    P("## Wins vs both papers (setting means): ppc, kinds, F1 strictly above Chung AND LTS")
    gm = g.unstack("method")
    for m in OURS:
        if m not in d.method.unique():
            continue
        w = {k: ((gm[k][m] > gm[k]["chung"]) & (gm[k][m] > gm[k]["lts_bert"])) for k in ["ppc", "kinds", "f1"]}
        allw = w["ppc"] & w["kinds"] & w["f1"]
        P(f"{NAMES[m]}: ppc {w['ppc'].sum()}/{len(gm)}, kinds {w['kinds'].sum()}/{len(gm)}, F1 {w['f1'].sum()}/{len(gm)}, all three {allw.sum()}/{len(gm)}")
        P("   settings not won on all three: " + ", ".join(gm.index[~allw]))
        ge = {k: ((gm[k][m] >= gm[k]["chung"] - 1e-9) & (gm[k][m] >= gm[k]["lts_bert"] - 1e-9)) for k in ["ppc", "kinds", "f1"]}
        alle = ge["ppc"] & ge["kinds"] & ge["f1"]
        P(f"   counting ties as not-worse: all three >= both papers in {alle.sum()}/{len(gm)}; "
          f"worse on some value in: " + ", ".join(gm.index[~alle]))
    P()
    P("## Paired sign tests over (setting, seed) runs")
    from scipy.stats import binomtest
    pv = d.pivot_table(index=["setting", "seed"], columns="method", values=["ppc", "kinds", "f1"])
    for m in [x for x in OURS if x in d.method.unique()]:
        for base in PAPERS:
            s = []
            for k in ["ppc", "kinds", "f1"]:
                diff = (pv[k][m] - pv[k][base]).dropna()
                wins, losses = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
                p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
                s.append(f"{k} {wins}-{losses} p={p:.1e} mean diff {diff.mean():+.3f}")
            P(f"{NAMES[m]} vs {NAMES[base]}: " + "; ".join(s))
    txt = "\n".join(lines)
    (HERE / "results" / f"summary_{tag}.txt").write_text(txt, encoding="utf-8")
    d.to_csv(HERE / "results" / f"all_{tag}.csv", index=False)
    print(txt)


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("main",))

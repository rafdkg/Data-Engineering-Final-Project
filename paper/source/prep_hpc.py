"""Every number the deck and the report use, from the A100 results (p6_results.zip) -> deck/data_hpc.json.

Headline numbers use budgets 500 and 2,000 only; budget_curve has all four.
Reads QSB_work/hpc_results/unz/results/all_hpc.csv (written by repro/summarize_hpc.py on the HPC),
results/embed_timing.json and summary.json (Qwen labelling).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
U = HERE.parent / "hpc_results" / "unz"
a_all = pd.read_csv(U / "results" / "all_hpc.csv")
a_all["true_pos"] = a_all.ppc_true * a_all.calls
HEAD = [500, 2000]  # the papers' operating points; 1,000 and 5,000 are only in the budget curve
a = a_all[a_all.budget.isin(HEAD)].copy()
M3 = ["ppc_true", "kinds_coverage", "proxy_f1"]
METHODS = ["chung", "lts_bert", "seals", "keyword_llm", "anchoral_lr_query", "anchoral_lr_oracle",
           "qsb", "qsb_bert", "qsb_auto", "qsb_auto_hy", "qsb_anchor", "qsb_synth", "qsb_switch"]
OURS = ["qsb", "qsb_bert", "qsb_auto", "qsb_auto_hy", "qsb_anchor", "qsb_synth", "qsb_switch"]
BASES = ["chung", "lts_bert", "seals", "keyword_llm", "anchoral_lr_query", "anchoral_lr_oracle"]
out = {}

for cond, d in a.groupby("condition"):
    g = d.groupby("method")
    ov = {}
    for m in METHODS:
        x = g.get_group(m)
        ov[m] = {k: float(x[k].mean()) for k in M3 + ["ppc_llm_said", "proxy_precision", "proxy_recall", "proxy_ap", "t_total_s",
                                                      "t_per_query_reused_emb_s", "t_embed_s", "t_prep_s", "t_loop_s",
                                                      "t_final_train_s", "t_infer_table_s", "llm_tokens"]}
        ov[m]["tok_per_true_pos"] = float(x.llm_tokens.sum() / x.true_pos.sum())
        ov[m]["tok_per_call"] = float((x.llm_tokens / x.calls).mean())
        ov[m]["tok_500"] = float(x[x.budget == 500].llm_tokens.mean())
        ov[m]["tok_2000"] = float(x[x.budget == 2000].llm_tokens.mean())
    out[cond] = {"overall": ov}
    per = d.groupby(["setting", "method"])[M3 + ["t_total_s"]].mean()
    ps = {}
    for (s, m), r in per.iterrows():
        ps.setdefault(s, {})[m] = {k: float(v) for k, v in r.items()}
    out[cond]["per_setting"] = ps
    # wins over both papers, per setting mean
    pv = d.groupby(["setting", "method"])[M3].mean().unstack("method")
    wins = {}
    for m in OURS + ["anchoral_lr_query", "anchoral_lr_oracle", "seals", "keyword_llm"]:
        ok = pd.Series(True, index=pv.index)
        for k in M3:
            ok &= (pv[(k, m)] > pv[(k, "chung")]) & (pv[(k, m)] > pv[(k, "lts_bert")])
        wins[m] = {"all3": int(ok.sum()), "n": int(len(ok)), "lost": list(pv.index[~ok])}
    out[cond]["wins"] = wins
    # QSB vs AnchorAL: settings where QSB is above on all three
    h2h = {}
    for m in OURS:
        for b in ["anchoral_lr_query", "anchoral_lr_oracle", "seals", "keyword_llm"]:
            ok = pd.Series(True, index=pv.index)
            for k in M3:
                ok &= pv[(k, m)] > pv[(k, b)]
            h2h[f"{m}|{b}"] = int(ok.sum())
    out[cond]["above_anchor_all3"] = h2h
    # paired sign tests over (setting, seed)
    piv = d.pivot_table(index=["setting", "seed"], columns="method", values=M3)
    st = {}
    for m in OURS:
        for b in BASES + ["qsb"]:
            if b == m:
                continue
            for k in M3:
                diff = (piv[k][m] - piv[k][b]).dropna()
                w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
                st[f"{m}|{b}|{k}"] = {"w": w, "l": l, "p": float(binomtest(w, w + l).pvalue) if w + l else 1.0, "mean": float(diff.mean())}
    out[cond]["sign"] = st
    L = d[d.method == "lts_bert"]
    out[cond]["lts_stages"] = {k: float(L[k].mean()) for k in ["t_prep_s", "lts_loop_infer_s", "lts_loop_train_s", "t_infer_table_s", "t_total_s"]}
    out[cond]["lts_accepted"] = float(L.lts_accepted.mean())
    out[cond]["chung_fallback_rate"] = float(d[d.method == "chung"].fallback_acc_rule.mean())
    sw = d[d.method == "qsb_auto"].groupby("setting").auto_switched.mean()
    out[cond]["auto_switched"] = {k: float(v) for k, v in sw.items()}
    # speed by task and budget
    sp = d.groupby(["task", "budget", "method"])[["t_total_s", "t_per_query_reused_emb_s"]].mean()
    out[cond]["speed"] = {f"{t}|{b}|{m}": {k: float(v) for k, v in r.items()} for (t, b, m), r in sp.iterrows()}

for cond, d in a.groupby("condition"):
    d = d.assign(common=d.setting.str.contains("natural") & d.task.isin(["toxic_conv", "lts_shark"]))
    out[cond]["by_common"] = {f"{int(c)}|{m}": {k: float(v) for k, v in r.items()}
                              for (c, m), r in d.groupby(["common", "method"])[M3].mean().iterrows()}
# per task (headline budgets)
for cond, d in a.groupby("condition"):
    pt = d.groupby(["task", "method"])[M3].mean()
    out[cond]["per_task"] = {f"{t}|{m}": {k: float(v) for k, v in r.items()} for (t, m), r in pt.iterrows()}
# budget curve: every method at 500 / 1,000 / 2,000 / 5,000
for cond, d in a_all.groupby("condition"):
    bc = {}
    for (b, m), x in d.groupby(["budget", "method"]):
        r = {k: float(x[k].mean()) for k in M3 + ["t_total_s"]}
        r["tok_per_true_pos"] = float(x.llm_tokens.sum() / x.true_pos.sum())
        bc[f"{int(b)}|{m}"] = r
    out[cond]["budget_curve"] = bc
    pv = d.groupby(["budget", "setting", "method"])[M3].mean().unstack("method")
    bw = {}
    for b in sorted(d.budget.unique()):
        x = pv.loc[b]
        for m in ["qsb", "qsb_auto_hy", "qsb_synth", "seals", "qsb_switch"]:
            ok = pd.Series(True, index=x.index)
            for k in M3:
                ok &= (x[(k, m)] > x[(k, "chung")]) & (x[(k, m)] > x[(k, "lts_bert")])
            bw[f"{int(b)}|{m}"] = {"all3": int(ok.sum()), "n": int(len(ok))}
    out[cond]["budget_wins"] = bw
out["budgets"] = sorted(int(b) for b in a_all.budget.unique())
# measured A100 compute: per-run compute of the GPU methods, with the table embedding counted once per (labels, task, rate, seed, budget)
GPU_M = ["chung", "qsb", "qsb_bert", "qsb_auto", "qsb_auto_hy", "lts_bert"]
def a100_h(bs):
    g = a_all[a_all.budget.isin(bs) & a_all.method.isin(GPU_M)]
    emb = g.groupby(["condition", "task", "pos_rate", "seed", "budget"]).t_embed_s.max().sum()
    return float(((g.t_total_s - g.t_embed_s.fillna(0)).sum() + emb) / 3600)
out["a100_hours"] = {"headline": a100_h(HEAD), "budget_curve": a100_h([1000, 5000]), "qwen_labelling": 1.3}

# QSB-Switch: held-out seeds 1-4 (its rule was chosen on seed 0), labeler audit, offline fixed-audit variant
sw = a_all[a_all.method == "qsb_switch"]
out["switch"] = {"audit": {f"{c}|{t}": {k: float(v) for k, v in r.items()} for (c, t), r in
                           sw.groupby(["condition", "task"])[["audit_precision", "audit_trusted", "auto_switched", "switch_bert"]].mean().iterrows()}}
ho = a_all[a_all.seed.isin([1, 2, 3, 4]) & a_all.budget.isin(HEAD)]
out["switch"]["heldout"] = {f"{c}|{m}": {k: float(v) for k, v in r.items()} for (c, m), r in ho.groupby(["condition", "method"])[M3].mean().iterrows()}
K5 = ["condition", "task", "pos_rate", "seed", "budget"]
fx = sw.set_index(K5)[M3].copy()
sy = a_all[a_all.method == "qsb_synth"].set_index(K5)[M3]
msk = (fx.index.get_level_values("condition") == "llm") & (fx.index.get_level_values("task") != "lts_shark")
fx.loc[msk] = sy.reindex(fx.index).loc[msk]
fx = fx.reset_index()
out["switch"]["fixed_audit"] = {f"{c}|{int(b)}": {k: float(v) for k, v in r.items()} for (c, b), r in fx.groupby(["condition", "budget"])[M3].mean().iterrows()}
out["switch"]["fixed_audit_head"] = {c: {k: float(v) for k, v in r.items()} for c, r in fx[fx.budget.isin(HEAD)].groupby("condition")[M3].mean().iterrows()}
# trade-off measurements (neff_<cond> reruns of the LR-only methods)
import glob as _g
NF = pd.concat([pd.read_csv(f).assign(condition=c) for c in ["gold", "llm"] for f in _g.glob(str(U / "results" / f"neff_{c}" / "*.csv"))], ignore_index=True)
NF["ppc_true"] = np.where(NF.condition == "gold", NF.pos_per_call, NF.ref_pos_per_call)
gN = NF[NF.condition == "gold"]
out["tradeoff"] = {"methods": {m: {k: float(v) for k, v in r.items()} for m, r in
                               gN.groupby("method")[["ppc_true", "kinds_coverage", "proxy_f1", "n_eff_frac", "uncovered_test_mass", "d2_shift"]].mean().iterrows()}}
_sw = a_all[(a_all.method == "qsb_switch") & (a_all.condition == "gold") & a_all.budget.isin(HEAD)]
out["tradeoff"]["methods"]["qsb_switch"] = {k: float(_sw[k].mean()) for k in ["ppc_true", "kinds_coverage", "proxy_f1", "n_eff_frac", "uncovered_test_mass", "d2_shift"]}
gg = gN.assign(pos=gN.pos_per_call * gN.calls).reset_index(drop=True)
gg = gg[gg.pos > 0].reset_index(drop=True)
gg["lpos"] = np.log(gg.pos)
grp = gg.groupby(["task", "pos_rate", "budget", "seed"])
dm = lambda c: gg[c] - grp[c].transform("mean")  # noqa: E731
X = np.column_stack([dm("lpos"), dm("n_eff_frac")]); yv = dm("proxy_f1")
bcoef = np.linalg.lstsq(X, yv, rcond=None)[0]
out["tradeoff"]["fit"] = {"b_lnpos": float(bcoef[0]), "b_neff": float(bcoef[1]), "r2": float(1 - ((yv - X @ bcoef) ** 2).sum() / (yv ** 2).sum()), "n": int(len(yv))}
xx = dm("ppc_true"); bn = np.polyfit(xx, dm("n_eff_frac"), 1)
out["tradeoff"]["neff_vs_ppc"] = {"slope": float(bn[0]), "r": float(np.corrcoef(xx, dm("n_eff_frac"))[0, 1])}
out["anchor_choice"] = json.loads((U / "results" / "dev_anchor_choice.json").read_text())
out["n_runs_per_method"] = int(a[(a.condition == "gold") & (a.method == "qsb")].shape[0])
out["n_seeds"] = int(a.seed.nunique())
out["n_settings"] = int(a.setting.nunique())
sm = json.loads((U / "summary.json").read_text())
out["qwen"] = {t: {**(v.get("quality", {}).get("vs_gold") or {}), "rows_vs_human": (v.get("quality", {}).get("vs_gold") or {}).get("rows"),
                   "rows": v["rows"], "positive": v["positive"], "unparsed": v["unparsed_or_missing"], "tok_in": v["tok_in"],
                   "tok_out": v["tok_out"],
                   "recall_vs_shipped": (v.get("quality", {}).get("vs_shipped_labels") or {}).get("recall")}
               for t, v in sm["tasks"].items()}
out["qwen_model_load_s"] = sm.get("model_load_s")
out["qwen_s_per_row"] = float(np.nanmean([v.get("llm_seconds_per_row_batched") or np.nan for v in sm["tasks"].values()]))
A = json.loads((U / "assets.json").read_text(encoding="utf-8"))
out["assets"] = {"seconds": A.get("seconds"), "tasks": {t: {"n_keywords": v["n_keywords"], "n_synthetic": v["n_synthetic"],
                 "censored_keywords": sum("*" in k for k in v["keywords"])} for t, v in A["tasks"].items()}}
# Shark synthetic examples checked by hand against the task prompt's exclusions (fossils, single teeth, pictures/toys/synthetic items)
out["assets"]["shark_synth_violations"] = {"clear": 5, "borderline": 3, "of": 20}
out["embed"] = json.loads((U / "results" / "embed_timing.json").read_text())
(HERE / "data_hpc.json").write_text(json.dumps(out, indent=1))
G = out["gold"]["overall"]
print({m: {k: round(G[m][k], 3) for k in M3 + ["t_total_s", "tok_per_true_pos"]} for m in METHODS})
print(out["gold"]["wins"]["qsb"], out["llm"]["wins"]["qsb"])
print(out["gold"]["budget_wins"])
print(out["assets"])
print(out["embed"])

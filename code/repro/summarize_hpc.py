"""Summarize the A100 runs: every value for every method, under gold labels and real LLM labels.

Reads results/gold/*.csv and results/llm/*.csv (run_repro.py), results/embed_timing.json (A100
embedding) and llm_out/<tag>/summary.json (Qwen labeling on the A100). Writes
results/summary_hpc.md, results/all_hpc.csv and results/per_setting_hpc.csv.

Positives per call is counted with the HUMAN labels of the rows each method bought (gold; Shark:
the shipped labels), so a noisy LLM cannot inflate it; the LLM-said rate is reported beside it.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import os

# the repro folder on the HPC; P6_RESULTS_ROOT points at an unpacked p6_results.zip elsewhere
HERE = Path(os.environ.get("P6_RESULTS_ROOT") or Path(__file__).resolve().parent)
NAMES = {"chung": "Chung (random+LR)", "lts_bert": "LTS (BERT)", "qsb": "QSB (LR)", "qsb_bert": "QSB+BERT",
         "qsb_auto": "QSB-Auto (LR)", "qsb_auto_hy": "QSB-Auto (hybrid)", "qsb_anchor": "QSB-Anchor (LR)", "qsb_synth": "QSB, synthetic seeds (LR)", "qsb_switch": "QSB-Switch (F1 mode)",
         "seals": "SEALS (LR)", "keyword_llm": "Keywords, Qwen-written (LR)",
         "anchoral_lr_query": "AnchorAL-LR (query start)", "anchoral_lr_oracle": "AnchorAL-LR (oracle start)",
         "anchoral_bert_query": "AnchorAL-BERT (query start)", "anchoral_bert_oracle": "AnchorAL-BERT (oracle start)"}
ORDER = ["chung", "lts_bert", "seals", "keyword_llm", "anchoral_lr_query", "anchoral_lr_oracle", "anchoral_bert_query", "anchoral_bert_oracle",
         "qsb", "qsb_bert", "qsb_auto", "qsb_auto_hy", "qsb_anchor", "qsb_synth", "qsb_switch"]
OURS = ["qsb", "qsb_bert", "qsb_auto", "qsb_auto_hy", "qsb_anchor", "qsb_synth", "qsb_switch"]
ANCHOR = ["anchoral_lr_query", "anchoral_lr_oracle", "anchoral_bert_query", "anchoral_bert_oracle", "seals", "keyword_llm"]
SRC = {"toxic_conv": "toxic_conv", "jigsaw_threat": "jigsaw_threat", "jigsaw_severe": "jigsaw_threat", "lts_shark": "lts_shark"}


def load(tag, llm_tag):
    # results/<tag>/ plus the extra arrays results/<tag>_anchor_q/, results/<tag>_anchor_o/
    fs = glob.glob(str(HERE / "results" / tag / "*.csv")) + glob.glob(str(HERE / "results" / f"{tag}_anchor_*" / "*.csv")) + glob.glob(str(HERE / "results" / f"{tag}_extra" / "*.csv")) + glob.glob(str(HERE / "results" / f"{tag}_budget_*" / "*.csv")) + glob.glob(str(HERE / "results" / f"{tag}_switch_*" / "*.csv"))
    if not fs:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["condition"] = tag
    d["setting"] = d.task + "|" + d.pos_rate.astype(str) + "|" + d.budget.astype(str)
    emb = json.loads((HERE / "results" / "embed_timing.json").read_text())
    d["t_embed_s"] = [emb[SRC[t]]["minilm_cuda_s_full_table"] * n / emb[SRC[t]]["n_rows"] if m != "lts_bert" else 0.0
                      for t, n, m in zip(d.task, d.n_rows, d.method)]
    d["t_total_s"] = d.t_compute_s + d.t_embed_s
    d["t_per_query_reused_emb_s"] = d.t_compute_s
    d["ppc_true"] = d.ref_pos_per_call.fillna(d.pos_per_call) if "ref_pos_per_call" in d else d.pos_per_call
    d["ppc_llm_said"] = d.pos_per_call
    s = HERE / "llm_out" / llm_tag / "summary.json"
    if s.exists() and "llm_tok_in" in d:
        sm = json.loads(s.read_text())["tasks"]
        d["llm_s_batched"] = [c * (sm[t].get("llm_seconds_per_row_batched") or np.nan) for c, t in zip(d.calls, d.task)]
        d["llm_tokens"] = d.llm_tok_in + d.llm_tok_out
        d["llm_tokens_per_true_pos"] = d.llm_tokens / (d.ppc_true * d.calls).clip(lower=1)
    return d


def wins_table(d, metrics):
    g = d.groupby(["setting", "method"])[metrics].mean().unstack("method")
    out = {}
    if not {"chung", "lts_bert"} <= set(d.method.unique()):
        return out
    for m in [x for x in OURS + ANCHOR if x in d.method.unique()]:
        ok = pd.Series(True, index=g.index)
        for k in metrics:
            ok &= (g[(k, m)] > g[(k, "chung")]) & (g[(k, m)] > g[(k, "lts_bert")])
        out[m] = (int(ok.sum()), len(ok), list(g.index[~ok]))
    return out


def sign_tests(d, metrics, bases=("chung", "lts_bert")):
    pv = d.pivot_table(index=["setting", "seed"], columns="method", values=metrics)
    lines = []
    for m in [x for x in OURS if x in d.method.unique()]:
        for b in [x for x in bases if x in d.method.unique() and x != m]:
            parts = []
            for k in metrics:
                if m not in pv[k] or b not in pv[k]:
                    continue
                diff = (pv[k][m] - pv[k][b]).dropna()
                w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
                p = binomtest(w, w + l).pvalue if w + l else 1.0
                parts.append(f"{k} {w}-{l} (p={p:.1e}, mean {diff.mean():+.3f})")
            lines.append(f"- {NAMES[m]} vs {NAMES[b]}: " + "; ".join(parts))
    return lines


def main(llm_tag="qwen2.5-14b"):
    parts = [load("gold", llm_tag), load("llm", llm_tag)]
    d_all = pd.concat([p for p in parts if len(p)], ignore_index=True)
    d_all.to_csv(HERE / "results" / "all_hpc.csv", index=False)
    # headline tables: the two papers' operating points (500 and 2,000 labels); other budgets -> budget curve below
    d = d_all[d_all.budget.isin([500, 2000])].copy()
    M = ["ppc_true", "kinds_coverage", "proxy_f1"]
    cols = ["ppc_true", "ppc_llm_said", "kinds_coverage", "proxy_f1", "proxy_precision", "proxy_recall", "proxy_accuracy",
            "proxy_ap", "t_embed_s", "t_prep_s", "t_loop_s", "t_final_train_s", "t_infer_table_s", "t_total_s",
            "t_per_query_reused_emb_s", "llm_tokens", "llm_s_batched", "llm_tokens_per_true_pos"]
    L = []
    P = L.append
    P(f"# A100 results: {d.seed.nunique()} seeds x {d.setting.nunique()} settings x budgets, conditions {sorted(d.condition.unique())}\n")
    s = HERE / "llm_out" / llm_tag / "summary.json"
    if s.exists():
        sm = json.loads(s.read_text())
        P(f"## LLM labeler {llm_tag} on the A100 (model load {sm.get('model_load_s', 0):.0f}s)\n")
        P("| task | rows | LLM positives | precision vs human | recall vs human | F1 vs human | tokens in | s/row (batched) |")
        P("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for t, v in sm["tasks"].items():
            q = v.get("quality", {}).get("vs_gold") or {}
            sh = v.get("quality", {}).get("vs_shipped_labels") or {}
            prec = q.get("precision", np.nan)
            rec = q.get("recall", sh.get("recall", np.nan))
            P(f"| {t} | {v['rows']} | {v['positive']} | {prec:.3f} | {rec:.3f} | {q.get('f1', np.nan):.3f} | {v['tok_in']:,} | "
              f"{(v.get('llm_seconds_per_row_batched') or float('nan')):.4f} |")
        P("")
    for cond, dc in d.groupby("condition"):
        P(f"## Condition: {'real LLM labels (' + llm_tag + ')' if cond == 'llm' else 'gold labels'}\n")
        ov = dc.groupby("method")[[c for c in cols if c in dc]].mean().reindex([m for m in ORDER if m in dc.method.unique()])
        if "llm_tokens" in dc:
            # pooled over runs (total tokens / total true positives): a mean of per-run ratios is dominated
            # by the runs that find one or two positives
            gm = dc.assign(tp=dc.ppc_true * dc.calls).groupby("method")
            ov["llm_tokens_per_true_pos"] = gm.llm_tokens.sum() / gm.tp.sum()
            ov["llm_tokens_per_true_pos_median_run"] = dc.groupby("method").llm_tokens_per_true_pos.median()
        ov.index = [NAMES[m] for m in ov.index]
        P(ov.round(3).to_markdown())
        P("")
        w = wins_table(dc, M)
        for m, (k, n, lost) in w.items():
            P(f"- {NAMES[m]} beats BOTH papers on all three values in {k}/{n} settings; not in: {', '.join(lost) or 'none'}")
        P("")
        P("Paired sign tests over (setting, seed) runs:")
        L.extend(sign_tests(dc, M))
        P("")
        if any(a in dc.method.unique() for a in ANCHOR):
            P("Head to head with AnchorAL (Lesci & Vlachos 2024), SEALS and keyword sampling, paired over (setting, seed):")
            L.extend(sign_tests(dc, M, bases=ANCHOR))
            g = dc.groupby(["setting", "method"])[M].mean().unstack("method")
            for m in [x for x in OURS if x in dc.method.unique()]:
                for a in [x for x in ANCHOR if x in dc.method.unique()]:
                    ok = pd.Series(True, index=g.index)
                    for k in M:
                        ok &= g[(k, m)] > g[(k, a)]
                    P(f"- {NAMES[m]} above {NAMES[a]} on all three values in {int(ok.sum())}/{len(ok)} settings")
            P("")
        for var in [v for v in ("qsb_anchor", "qsb_synth", "qsb_switch") if v in dc.method.unique()]:
            P(f"{NAMES[var]} vs plain QSB, paired over (setting, seed):")
            pv = dc.pivot_table(index=["setting", "seed"], columns="method", values=M)
            parts = []
            for k in M:
                diff = (pv[k][var] - pv[k]["qsb"]).dropna()
                w, l = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
                parts.append(f"{k} {w}-{l} (p={binomtest(w, w + l).pvalue if w + l else 1.0:.1e}, mean {diff.mean():+.3f})")
            P(f"- {NAMES[var]} vs QSB (LR): " + "; ".join(parts))
            P("")
    if set(d_all.budget.unique()) - {500, 2000}:
        P("## Budget curve (all budgets; settings = task x positive rate, mean over seeds)")
        P("")
        for cond, dc in d_all.groupby("condition"):
            P(f"### {cond}")
            P("")
            bc = dc.groupby(["method", "budget"])[M + ["t_total_s"]].mean().unstack("budget")
            bc = bc.reindex([m for m in ORDER if m in dc.method.unique()])
            bc.index = [NAMES[m] for m in bc.index]
            P(bc.round(3).to_markdown())
            P("")
            for b, db in dc.groupby("budget"):
                w = wins_table(db, M)
                if "qsb" in w:
                    k, n, lost = w["qsb"]
                    P(f"- budget {b}: QSB (LR) beats BOTH papers on all three values in {k}/{n} settings; not in: {', '.join(lost) or 'none'}")
            P("")
    per = d.groupby(["condition", "setting", "method"])[["ppc_true", "kinds_coverage", "proxy_f1", "t_total_s"]].mean().unstack("method")
    per.to_csv(HERE / "results" / "per_setting_hpc.csv")
    txt = "\n".join(L)
    (HERE / "results" / "summary_hpc.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))

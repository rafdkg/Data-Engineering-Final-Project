"""Choose the F1-mode switching rule on seed 0 ONLY (all 18 settings x budgets 500/2000, gold and Qwen labels),
then report seeds 1-4 as held out. Candidates are built from paired A100 runs: the 'switch' signal is QSB-Auto's
prevalence switch (auto_switched), which only uses QSB's own random rows, so it is available to any QSB-family run.
Exact for rules whose parts share QSB's labelled rows (qsb, qsb_bert); the others assume the regime is known from
QSB's early random rows (stated in the report)."""
import json, sys
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "hpc_results" / "unz" / "results" / "all_hpc.csv"
d = pd.read_csv(R)
d = d[d.budget.isin([500, 2000])]
K = ["condition", "task", "pos_rate", "seed", "budget"]
M = ["ppc_true", "kinds_coverage", "proxy_f1"]
sw = d[d.method == "qsb_auto"].set_index(K).auto_switched.rename("sw")
P = {m: g.set_index(K)[M] for m, g in d.groupby("method")}
needle = ["qsb", "qsb_bert", "qsb_anchor", "qsb_synth", "anchoral_lr_query", "seals"]
common = ["qsb", "qsb_bert", "qsb_auto_hy", "qsb_auto", "qsb_anchor", "qsb_synth"]
rules = {}
for a in needle:
    for b in common:
        for big in [False, True]:  # big: at 2,000 labels use the common-regime engine too
            name = f"needle={a}|common={b}" + ("|bert_at_2000" if big else "")
            x = P[a].copy()
            use_b = sw.reindex(x.index).fillna(0).astype(bool)
            if big:
                use_b |= x.index.get_level_values("budget") == 2000
            x[use_b] = P[b].reindex(x.index)[use_b]
            rules[name] = x
rules["qsb_auto_hy (existing)"] = P["qsb_auto_hy"]
def score(x, seeds):
    y = x[x.index.get_level_values("seed").isin(seeds)]
    return y.groupby(level="condition").mean()
rows = []
for n, x in rules.items():
    s0 = score(x, [0])
    rows.append({"rule": n, **{f"{c}_{m}": s0.loc[c, m] for c in ["gold", "llm"] for m in M},
                 "f1_both": s0.proxy_f1.mean()})
t = pd.DataFrame(rows).sort_values("f1_both", ascending=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print("SEED 0 (selection):"); print(t.head(12).round(3).to_string(index=False))
best = t.iloc[0].rule
print("\nCHOSEN on seed 0:", best)
if "--heldout" in sys.argv:
    print("\nSEEDS 1-4 (held out):")
    show = [best, "qsb_auto_hy (existing)", "needle=qsb|common=qsb_bert"]
    for n in show:
        s = score(rules[n], [1, 2, 3, 4]); print(n); print(s.round(3).to_string())
    for m in ["seals", "qsb", "qsb_bert", "anchoral_lr_oracle", "qsb_synth"]:
        s = score(P[m], [1, 2, 3, 4]); print(m); print(s.round(3).to_string())
json.dump({"chosen_rule": best, "selected_on": "seed 0, 18 settings x budgets 500/2000, gold+Qwen, mean F1"},
          open(Path(__file__).with_name("rule_choice.json"), "w"), indent=1)

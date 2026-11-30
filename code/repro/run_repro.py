"""Reproduce Chung et al. (SIGMOD'26) and LTS (SIGMOD'25) as published, and compare with QSB, on the
QSB datasets (Toxic Conversations, Jigsaw threat / severe, LTS Shark), measuring
positives per LLM call, distinct kinds of positives, gold F1, wall-clock time of every stage and
the LLM tokens each method spends.

Methods (all buy labels from the same labeler, one call per row):
  chung     random sample of `budget` rows -> MiniLM embeddings -> sklearn LR(class_weight='balanced'),
            + the paper's fallback rule (proxy accuracy on its training sample within 0.1 of the LLM's)
  lts_bert  LTS as released (see lts_bert.py): LDA topics, one-cluster Thompson sampling with
            F1-gain reward on a 500-row expert validation set, bert-base-uncased fine-tuned every iteration
  qsb       QSB (pinned repo) with its LR proxy, batch 25
  qsb_bert  QSB's labeled rows, then ONE bert-base-uncased fine-tune with LTS's recipe and the same
            expert validation set (hybrid: fast sampler, strong final classifier)

Protocol additions vs. QSB: 500 random pool rows form LTS's free expert validation set (reference
labels, not charged); they are removed from every method's pool. Test sets are QSB's.

  python run_repro.py --seeds 0 1 2            (from anywhere; GPU jobs run one at a time)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))
sys.path[:0] = [str(HERE), str(REPO), str(HERE.parent / "tri")]

SETTINGS = [
    ("toxic_conv", None), ("toxic_conv", 0.01), ("toxic_conv", 0.005),
    ("jigsaw_threat", None), ("jigsaw_severe", None), ("jigsaw_severe", 0.005),
    ("lts_shark", None), ("lts_shark", 0.01), ("lts_shark", 0.005),
]
BUDGETS = [500, 2000]
OUT = HERE / "results"
CACHE = HERE / "cache"


def lda_topics(ctx, k):
    """LTS clustering: LDA on word counts of every row of this table, one online pass (gensim
    LdaModel defaults: passes=1, chunksize=2000), dominant topic per row. Returns (topics, seconds)."""
    from sklearn.decomposition import LatentDirichletAllocation
    from nhs.tasks import _doc_term
    path = CACHE / "lda" / f"{ctx.task}_{ctx.pos_rate}_s{ctx.seed}_k{k}.npy"
    t0 = time.perf_counter()
    X = _doc_term(ctx)
    lda = LatentDirichletAllocation(n_components=k, learning_method="online", max_iter=1,
                                    batch_size=2000, random_state=ctx.seed)
    topics = lda.fit_transform(X).argmax(axis=1).astype(np.int64)
    sec = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, topics)
    return topics, sec


def metrics(ctx, Li, Yi, prob_all):
    """The three target values + diagnostics, from labeled rows and P(pos) on every row."""
    from sklearn.metrics import average_precision_score
    from bench import kinds_metrics
    from nhs.metrics import prf
    Li = np.asarray(Li, dtype=np.int64)
    Yi = np.asarray(Yi, dtype=np.int64)
    ev = ctx.eval_mask & (ctx.y >= 0)
    yt = ctx.y[ev]
    pe = prob_all[ev]
    yp = (pe >= 0.5).astype(int)
    p, r, f1 = prf(yt, yp)
    out = {"calls": len(Li), "pos_found": int(Yi.sum()), "pos_per_call": float(Yi.mean()),
           "ref_pos_per_call": float((ctx.labels[Li] == 1).mean()),
           "gold_pos_per_call": float((ctx.y[Li] == 1).mean()) if ctx.has_full_gold else "",
           "proxy_precision": p, "proxy_recall": r, "proxy_f1": f1,
           "proxy_accuracy": float((yp == yt).mean()), "n_test": int(ev.sum()), "test_pos": int(yt.sum()),
           "proxy_ap": float(average_precision_score(yt, pe)) if yt.sum() else 0.0}
    if ctx.has_full_gold:
        all_st = ctx.subtype[(ctx.y == 1) & ctx.pool_mask]
        st = ctx.subtype[Li][ctx.y[Li] == 1]
        out["pos_found_gold"] = int((ctx.y[Li] == 1).sum())
        out["subtype_coverage"] = np.unique(st[st >= 0]).size / max(1, np.unique(all_st[all_st >= 0]).size)
    else:
        out["pos_found_gold"] = ""
        out["subtype_coverage"] = ""
    out.update(kinds_metrics(ctx, Li, Yi))
    out.update(shift_metrics(ctx, Li))
    return out


def shift_metrics(ctx, Li):
    """How far the labelled sample is from the test distribution, over QSB's 50 k-means clusters (cached per table):
    importance weight of a labelled row = test share of its cluster / sample share of its cluster.
    n_eff = Kish effective sample size (sum w)^2 / sum w^2; uncovered = test share of clusters with no labelled row;
    d2 = sum over covered clusters of p_test^2 / q_sample (the Renyi-2 divergence in the shift bound)."""
    from nhs.tasks import _kmeans
    key = ("shift_clusters",)
    if key not in ctx.cache:
        ctx.cache[key] = ctx.clusters("kmeans", 50) if hasattr(ctx, "clusters") else _kmeans(ctx.emb, 50, ctx.seed)
    cl = ctx.cache[key]
    K = int(cl.max()) + 1
    pt = np.bincount(cl[ctx.eval_mask], minlength=K).astype(float)
    pt /= max(pt.sum(), 1.0)
    Li = np.asarray(Li, dtype=np.int64)
    nc = np.bincount(cl[Li], minlength=K).astype(float)
    q = nc / max(len(Li), 1)
    cov = nc > 0
    unc = float(pt[~cov].sum())
    d2 = float((pt[cov] ** 2 / q[cov]).sum())
    w = pt[cl[Li]] / q[cl[Li]]
    n_eff = float(w.sum() ** 2 / (w ** 2).sum()) if len(Li) else 0.0
    return {"n_eff": n_eff, "n_eff_frac": n_eff / max(len(Li), 1), "uncovered_test_mass": unc, "d2_shift": d2}


def job(task, pos_rate, seed, methods, log, budgets=BUDGETS, labeler="reference", llm_tag="qwen2.5-14b"):
    import torch
    from nhs.labelers import Labeler
    from nhs.proxy import fit_lr, predict_proba as lr_proba
    from nhs.run import run_one
    from nhs.tasks import _kmeans, build_context
    import lts_bert as LB

    ls = "lts_label" if task == "lts_shark" else "gold"
    ctx = build_context(task, pos_rate, seed, label_source=ls)
    N = len(ctx.y)
    rng = np.random.default_rng([seed, 555])
    # LTS's expert validation set, built like the paper's (~500 ads, Shark's has 20% positives):
    # up to 100 positives (at most 25% of the pool's positives) + negatives to 500, reference labels
    pool_idx = np.flatnonzero(ctx.pool_mask)
    pp, pn = pool_idx[ctx.labels[pool_idx] == 1], pool_idx[ctx.labels[pool_idx] == 0]
    n_vp = int(min(100, len(pp) // 4))
    val = np.sort(np.concatenate([rng.choice(pp, n_vp, replace=False), rng.choice(pn, 500 - n_vp, replace=False)]))
    ctx.pool_mask[val] = False
    val_y = ctx.labels[val].astype(int)  # expert validation labels are always the reference labels
    # what the LLM answers: reference labels, or a Gemini-like labeler that flips each row with the
    # class-conditional error rates measured on real Gemini calls (fixed per original row, like a
    # temperature-0 LLM, so every method and seed sees the same answer for the same row)
    llm = ctx.labels.copy()
    if labeler == "gemini_sim":
        rates = json.loads((OUT / "gemini_noise_rates.json").read_text())[task]
        u = np.random.default_rng(424242).random(int(ctx.idx.max()) + 1)[ctx.idx]
        llm = np.where(ctx.labels == 1, (u < rates["recall"]).astype(int), (u < rates["fpr"]).astype(int))
    unparsed = 0
    if labeler == "llm":
        # real LLM answers for every row of the table (hpc label_vllm.py); -1 = unparseable -> "no"
        from nhs.paths import DATA
        full = np.load(DATA / task / f"labels_llm_{llm_tag}.npy")
        llm = full[ctx.idx].astype(np.int64)
        unparsed = int((llm < 0).sum())
        llm[llm < 0] = 0
    # exact LLM tokens per row (prompt, answer) from the LLM run, if present
    tokf = None
    try:
        from nhs.paths import DATA
        tp = DATA / task / f"tok_llm_{llm_tag}.npy"
        tokf = np.load(tp)[ctx.idx] if tp.exists() else None
    except Exception:
        tokf = None
    chars = np.array([min(len(t), 2000) for t in ctx.texts])
    n_topics = 5 if task == "lts_shark" else 10
    texts = ctx.texts

    # one-time table preparation, timed on this machine
    t0 = time.perf_counter()
    _kmeans(ctx.emb, 50, seed)
    t_kmeans = time.perf_counter() - t0
    t_lda = 0.0
    if "lts_bert" in methods:  # only LTS uses the topics
        topics, t_lda = lda_topics(ctx, n_topics)
        ctx.cache[("lda", n_topics)] = topics  # LTS uses exactly these topics
    base = {"task": task, "pos_rate": "natural" if pos_rate is None else pos_rate, "seed": seed, "n_rows": N,
            "pool_pos": int((ctx.labels[ctx.pool_mask] == 1).sum()), "val_pos": int(val_y.sum()),
            "labeler": labeler, "llm_tag": llm_tag if labeler == "llm" else "", "llm_unparsed_rows": unparsed,
            "pool_llm_pos": int((llm[ctx.pool_mask] == 1).sum())}
    rows = []

    ev_rows = np.flatnonzero(ctx.eval_mask)

    def bert_scores(model):
        """BERT P(pos) on the test rows; full-table time extrapolated from the measured throughput
        (tokenization + inference) on those rows."""
        t1 = time.perf_counter()
        pe = LB.predict_proba(model, [texts[i] for i in ev_rows])
        dt = time.perf_counter() - t1
        pa = np.zeros(N, dtype=np.float32)
        pa[ev_rows] = pe
        return pa, dt * N / len(ev_rows)

    def lr_table_scores(model):
        t1 = time.perf_counter()
        pa = lr_proba(model, ctx.emb) if model is not None else np.zeros(N)
        return pa, time.perf_counter() - t1

    for budget in budgets:
        qsb_L = qsb_Y = None
        for m in methods:
            r = {**base, "budget": budget, "method": m}
            if m == "chung":
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "random", {}, budget, budget, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1
                Yi = llm[Li]
                t1 = time.perf_counter()
                model = fit_lr(ctx.emb[Li], Yi)
                t_train = time.perf_counter() - t1
                pa, t_inf = lr_table_scores(model)
                # fallback rule (Sec. 4.3-4.4): proxy quality on its own LLM-labeled training sample
                pin = (pa[Li] >= 0.5).astype(int)
                from nhs.metrics import prf
                acc_in = float((pin == Yi).mean())
                f1_in = prf(Yi, pin)[2]
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": 0.0, "t_loop_s": t_loop - row["t_final_train_ms"] / 1000,
                          "t_final_train_s": t_train, "t_infer_table_s": t_inf,
                          "train_acc_in_sample": acc_in, "train_f1_in_sample": f1_in,
                          "fallback_acc_rule": int(acc_in < 0.9), "fallback_f1_rule": int(f1_in < 0.9)})
            elif m == "qsb":
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "qsb", {}, budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1
                Yi = llm[Li]
                qsb_L, qsb_Y = Li, Yi
                t1 = time.perf_counter()
                model = fit_lr(ctx.emb[Li], Yi)
                t_train = time.perf_counter() - t1
                pa, t_inf = lr_table_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans, "t_loop_s": t_loop - row["t_final_train_ms"] / 1000,
                          "t_final_train_s": t_train, "t_infer_table_s": t_inf})
            elif m in ("qsb_auto", "qsb_auto_hy"):
                # QSB-Auto, frozen after the 20NG dev sweep (results/dev_auto.*): tau 0.02, rand_hi 0.7.
                # qsb_auto: LR proxy always. qsb_auto_hy: LR for needles, BERT only if the switch fired.
                import qsb_auto as QA
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "qsb_auto", {"tau": 0.02, "rand_hi": 0.7}, budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1 - row["t_final_train_ms"] / 1000
                sw = QA.LAST[0]
                Yi = llm[Li]
                if m == "qsb_auto_hy" and sw.switched:
                    t1 = time.perf_counter()
                    model = LB.new_model(seed)
                    model = LB.fine_tune(model, [texts[i] for i in Li], Yi, [texts[i] for i in val], val_y, seed)
                    t_train = time.perf_counter() - t1
                    pa, t_inf = bert_scores(model)
                    del model
                    torch.cuda.empty_cache()
                else:
                    t1 = time.perf_counter()
                    model = fit_lr(ctx.emb[Li], Yi)
                    t_train = time.perf_counter() - t1
                    pa, t_inf = lr_table_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans, "t_loop_s": t_loop, "t_final_train_s": t_train,
                          "t_infer_table_s": t_inf, "auto_switched": int(sw.switched),
                          "auto_switch_at": sw.switch_at if sw.switched else ""})
            elif m in ("seals", "keyword_llm", "qsb_synth"):
                # Direction B baselines: SEALS (Coleman et al. 2022, MLP criterion, query Top-K seeds), keyword sampling
                # with the LLM-written list, QSB seeded from the LLM's synthetic positives (gen_llm_assets.py)
                from nhs.paths import DATA
                import extra_baselines  # noqa: F401
                name, params = {"seals": ("seals_mlp", {}),
                                "keyword_llm": ("keyword", {"keywords_file": str(DATA / task / f"keywords_llm_{llm_tag}.txt")}),
                                "qsb_synth": ("qsb_synth", {"synth_file": str(DATA / task / f"synth_emb_{llm_tag}.npy")})}[m]
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, name, params, budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1 - row["t_final_train_ms"] / 1000
                Yi = llm[Li]
                t1 = time.perf_counter()
                model = fit_lr(ctx.emb[Li], Yi)
                t_train = time.perf_counter() - t1
                pa, t_inf = lr_table_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans if m == "qsb_synth" else 0.0, "t_loop_s": t_loop,
                          "t_final_train_s": t_train, "t_infer_table_s": t_inf})
            elif m.startswith("sweep:"):
                # Sensitivity curves (exp_sweep_cpu.sbatch): QSB-Synth, the sampler of QSB-Switch's F1 mode, with one
                # design value changed, e.g. "sweep:n_clusters=100" or "sweep:seed_frac=0.3,seed_cap=100000" (the first
                # value is the curve's x); LR proxy. Everything else stays at QSB's defaults.
                from nhs.paths import DATA
                import extra_baselines as EB
                over = {}
                for kv in m[len("sweep:"):].split(","):
                    k, val_s = kv.split("=")
                    over[k] = float(val_s) if k in ("seed_frac", "random_frac") else int(val_s)
                knob, v = next(iter(over.items()))
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "qsb_synth", {"synth_file": str(DATA / task / f"synth_emb_{llm_tag}.npy"), **over},
                                     budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1 - row["t_final_train_ms"] / 1000
                n_seed_rows = EB.LAST[0].n_seed_rows
                Yi = llm[Li]
                t1 = time.perf_counter()
                model = fit_lr(ctx.emb[Li], Yi)
                t_train = time.perf_counter() - t1
                pa, t_inf = lr_table_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": 0.0, "t_loop_s": t_loop, "t_final_train_s": t_train, "t_infer_table_s": t_inf,
                          "sweep_knob": knob, "sweep_value": v, "sweep_params": json.dumps(over, sort_keys=True),
                          "n_seed_rows": n_seed_rows})
            elif m == "qsb_anchor":
                # QSB + AnchorAL uncertainty slots; config frozen by the 20NG dev sweep (dev_anchor.py)
                import qsb_anchor as QAN
                ch = json.loads((HERE / "results" / "dev_anchor_choice.json").read_text())
                params = ch["chosen_params"] or ch["best_f1_params"]
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "qsb_anchor", params, budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1 - row["t_final_train_ms"] / 1000
                sa = QAN.LAST[0]
                Yi = llm[Li]
                t1 = time.perf_counter()
                model = fit_lr(ctx.emb[Li], Yi)
                t_train = time.perf_counter() - t1
                pa, t_inf = lr_table_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans, "t_loop_s": t_loop, "t_final_train_s": t_train, "t_infer_table_s": t_inf,
                          "anchor_rows": sa.n_anchor_rows, "anchor_llm_pos": sa.n_anchor_pos,
                          "anchor_params": json.dumps(params, sort_keys=True)})
            elif m == "qsb_switch":
                # QSB-Switch, F1 mode (qsb_switch.py). Labeler audit, once per query: the LLM answers 100 rows of the
                # expert set (100 extra calls, reported in audit_calls, not in the budget); if fewer than half of its
                # "yes" answers are right, the labeler is not trusted and the proxy stays LR.
                from nhs.paths import DATA
                import qsb_switch as QSW
                arng = np.random.default_rng([seed, 777])
                aud = arng.choice(val, size=min(100, len(val)), replace=False)
                said = llm[aud] == 1
                prec = float((ctx.labels[aud][said] == 1).mean()) if said.any() else 1.0
                trusted = prec >= 0.5
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "qsb_switch", {"synth_file": str(DATA / task / f"synth_emb_{llm_tag}.npy")},
                                     budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1 - row["t_final_train_ms"] / 1000
                smp = QSW.LAST[0]
                Yi = llm[Li]
                use_bert = trusted and (smp.switched or budget >= 2000)
                t1 = time.perf_counter()
                if use_bert:
                    model = LB.new_model(seed)
                    model = LB.fine_tune(model, [texts[i] for i in Li], Yi, [texts[i] for i in val], val_y, seed)
                    t_train = time.perf_counter() - t1
                    pa, t_inf = bert_scores(model)
                    del model
                    torch.cuda.empty_cache()
                else:
                    model = fit_lr(ctx.emb[Li], Yi)
                    t_train = time.perf_counter() - t1
                    pa, t_inf = lr_table_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans, "t_loop_s": t_loop, "t_final_train_s": t_train, "t_infer_table_s": t_inf,
                          "auto_switched": int(smp.switched), "auto_switch_at": smp.switch_at if smp.switched else "",
                          "switch_bert": int(use_bert), "audit_precision": prec, "audit_calls": len(aud),
                          "audit_trusted": int(trusted)})
            elif m == "qsb_pool":
                # QSB-Pool (qsb_pool.py); config frozen by the 20NG dev sweep (dev_pool.py -> results/dev_pool_choice.json).
                # Its proxy may use a prevalence-matched threshold t; probabilities are shifted so that t maps to 0.5
                # (a monotone change: average precision is unaffected, F1 is computed at t).
                import os
                import qsb_pool as QP
                choice = Path(os.environ.get("POOL_CHOICE") or HERE / "results" / "dev_pool_choice.json")
                params = dict(json.loads(choice.read_text())["chosen_params"])
                final = params.pop("final", "lr")  # "lr" | "hybrid" (BERT final proxy when the switch fired)
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "qsb_pool", dict(params), budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1 - row["t_final_train_ms"] / 1000
                smp = QP.LAST[0]
                Yi = llm[Li]
                thr = 0.5
                t1 = time.perf_counter()
                if final == "hybrid" and smp.switched:
                    model = LB.new_model(seed)
                    model = LB.fine_tune(model, [texts[i] for i in Li], Yi, [texts[i] for i in val], val_y, seed)
                    t_train = time.perf_counter() - t1
                    pa, t_inf = bert_scores(model)
                    del model
                    torch.cuda.empty_cache()
                    model = None
                else:
                    model = smp.final_model()
                    thr = smp.threshold(model)
                    t_train = time.perf_counter() - t1
                    pa, t_inf = lr_table_scores(model)
                r["auto_switched"] = int(smp.switched)
                r["auto_switch_at"] = smp.switch_at if smp.switched else ""
                if model is not None and thr != 0.5:
                    z = np.log(np.clip(pa, 1e-12, 1 - 1e-12)) - np.log(np.clip(1 - pa, 1e-12, 1))
                    tz = np.log(max(thr, 1e-12)) - np.log(max(1 - thr, 1e-12))
                    pa = 1.0 / (1.0 + np.exp(-(z - tz)))
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans, "t_loop_s": t_loop, "t_final_train_s": t_train, "t_infer_table_s": t_inf,
                          "pool_threshold": thr, "pool_params": json.dumps(params, sort_keys=True)})
            elif m in ("anchoral_lr_query", "anchoral_lr_oracle"):
                import anchoral  # noqa: F401  (registers the sampler)
                init = m.rsplit("_", 1)[1]
                t1 = time.perf_counter()
                row, _, Li = run_one(ctx, "anchoral", {"init": init}, budget, 25, seed, Labeler(llm))
                t_loop = time.perf_counter() - t1 - row["t_final_train_ms"] / 1000
                Yi = llm[Li]
                t1 = time.perf_counter()
                model = fit_lr(ctx.emb[Li], Yi)
                t_train = time.perf_counter() - t1
                pa, t_inf = lr_table_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans if init == "query" else 0.0, "t_loop_s": t_loop,
                          "t_final_train_s": t_train, "t_infer_table_s": t_inf})
            elif m in ("anchoral_bert_query", "anchoral_bert_oracle"):
                import anchoral as AA
                init = m.rsplit("_", 1)[1]
                Li, Yi, model, tm = AA.run_anchoral_bert(ctx, Labeler(llm), budget, seed, init,
                                                         log=lambda s: log(f"[{task} {pos_rate} s{seed} b{budget} {m}]{s}"))
                if model is not None:
                    pa, t_inf = bert_scores(model)
                    del model
                    torch.cuda.empty_cache()
                else:
                    pa, t_inf = np.zeros(N, dtype=np.float32), 0.0
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_kmeans if init == "query" else 0.0, "t_loop_s": tm["t_total"] - tm["t_loop_train"],
                          "t_final_train_s": tm["t_loop_train"], "t_infer_table_s": t_inf, "anchoral_rounds": tm["rounds"]})
            elif m == "lts_bert":
                lab = Labeler(llm)
                Li, Yi, model, tm, hist = LB.run_lts(ctx, lab, budget, seed, val, val_y, n_topics,
                                                    log=lambda s: log(f"[{task} {pos_rate} s{seed} b{budget}]{s}"))
                pa, t_inf = bert_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                r.update({"t_prep_s": t_lda, "t_loop_s": tm["t_total"] - tm["t_cluster"], "t_final_train_s": 0.0,
                          "t_infer_table_s": t_inf, "lts_loop_infer_s": tm["t_loop_infer"],
                          "lts_loop_train_s": tm["t_loop_train"],
                          "lts_accepted": int(sum(h["reward"] for h in hist)),
                          "lts_hist": json.dumps(hist)})
                del model
                torch.cuda.empty_cache()
            elif m == "qsb_bert":
                assert qsb_L is not None, "qsb must run before qsb_bert"
                Li, Yi = qsb_L, qsb_Y
                t1 = time.perf_counter()
                model = LB.new_model(seed)
                model = LB.fine_tune(model, [texts[i] for i in Li], Yi, [texts[i] for i in val], val_y, seed)
                t_train = time.perf_counter() - t1
                pa, t_inf = bert_scores(model)
                r.update(metrics(ctx, Li, Yi, pa))
                q = next(x for x in rows if x["method"] == "qsb" and x["budget"] == budget)
                r.update({"t_prep_s": t_kmeans, "t_loop_s": q["t_loop_s"], "t_final_train_s": t_train,
                          "t_infer_table_s": t_inf})
                del model
                torch.cuda.empty_cache()
            r["chars_labeled"] = int(chars[Li].sum())
            if tokf is not None:
                r["llm_tok_in"] = int(tokf[Li, 0].sum())
                r["llm_tok_out"] = int(tokf[Li, 1].sum())
            r["t_compute_s"] = r["t_prep_s"] + r["t_loop_s"] + r["t_final_train_s"] + r["t_infer_table_s"]
            rows.append(r)
            log(f"[{task} {pos_rate} s{seed} b{budget}] {m:9s} ppc {r['pos_per_call']:.3f} "
                f"kinds {r['kinds_coverage'] if r['kinds_coverage'] != '' else '-'} F1 {r['proxy_f1']:.3f} "
                f"compute {r['t_compute_s']:.1f}s")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["chung", "qsb", "qsb_bert", "qsb_auto", "qsb_auto_hy", "lts_bert"])
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--labeler", choices=["reference", "gemini_sim", "llm"], default="reference")
    ap.add_argument("--llm-tag", default="qwen2.5-14b", help="labels_llm_<tag>.npy in each task's data folder")
    ap.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    ap.add_argument("--pos-rates", nargs="*", help="restrict, e.g. natural 0.005")
    ap.add_argument("--dev", action="store_true", help="20 Newsgroups dev task (natural, 5%%, 1%%, 0.5%%) instead of the test settings")
    args = ap.parse_args()
    if args.dev:
        SETTINGS[:] = [("20ng_comp", None), ("20ng_comp", 0.05), ("20ng_comp", 0.01), ("20ng_comp", 0.005)]
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out_dir / "run.log", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    for seed in args.seeds:
        for task, pr in SETTINGS:
            if args.tasks and task not in args.tasks:
                continue
            if args.pos_rates and ("natural" if pr is None else str(pr)) not in args.pos_rates:
                continue
            path = out_dir / f"{task}__{'nat' if pr is None else pr}__s{seed}.csv"
            if path.exists():
                continue
            t0 = time.time()
            rows = job(task, pr, seed, args.methods, log, args.budgets, args.labeler, args.llm_tag)
            keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            tmp.replace(path)
            log(f"== {path.name} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

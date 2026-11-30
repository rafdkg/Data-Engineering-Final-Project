"""AnchorAL (Lesci & Vlachos, NAACL 2024) for the Project 6 benchmark.

Per round (Algorithm 1 of the paper):
  1. anchors: for each class, A = 10 labelled rows chosen by k-means++ on their embeddings
  2. subpool: the K = 50 nearest unlabelled rows of every anchor (cosine on the fixed embedding
     index), duplicates merged by their average similarity, the top M = 1,000 kept
  3. acquisition: the b rows of the subpool with the highest predictive entropy under the
     current model (the paper's main strategy), batch b = 25 as for QSB
  4. the model is retrained on all labels (LR: every round; BERT: re-initialised from
     bert-base and trained on all labels every round, as in the paper)

Cold start (the paper assumes at least one labelled row per class):
  oracle  the paper's setup: 100 initial rows = 5 random rows the reference labels call positive
          + 95 random negatives. It uses knowledge a real query does not have; reported as such.
  query   fair: the same query seeds as QSB (10% of the budget, <= 3 per k-means cluster); until
          a positive is labelled, the query embedding stands in as the positive anchor.
Every initial row is bought from the labeler and counts toward the budget.

Deviations: the index uses the benchmark's MiniLM-L6 embeddings (the paper: MPNet) with exact
cosine search (the paper: HNSW); BERT training follows the paper's appendix (AdamW, constant lr
4e-5, batch 32, up to 10 epochs, at least 100 steps, best epoch by training minority F1).
"""
from __future__ import annotations

import time

import numpy as np

from nhs import samplers as _S
from nhs.proxy import fit_lr, predict_proba as lr_proba

ANCHOR_DEFAULTS = dict(anchors=10, k=50, m=1000, init="query", n_init=100, n_init_pos=5, seed_frac=0.1, seed_cap=3)


class AnchorSelector:
    """The AnchorAL selection rule, shared by the LR sampler and the BERT loop."""

    def __init__(self, ctx, budget, rng, params):
        self.ctx, self.budget, self.rng = ctx, budget, rng
        self.p = {**ANCHOR_DEFAULTS, **params}

    def initial_rows(self):
        ctx, p, rng = self.ctx, self.p, self.rng
        pool = np.flatnonzero(ctx.pool_mask)
        if p["init"] == "oracle":
            n0 = min(int(p["n_init"]), self.budget)
            pos = pool[ctx.labels[pool] == 1]
            neg = pool[ctx.labels[pool] == 0]
            n_pos = min(int(p["n_init_pos"]), len(pos))
            rows = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n0 - n_pos, replace=False)])
            return [int(i) for i in rng.permutation(rows)]
        # query seeds, identical rule to QSB
        cl = ctx.clusters("kmeans", 50)
        n_seed = int(round(p["seed_frac"] * self.budget))
        cnt = np.zeros(int(cl.max()) + 1, dtype=int)
        seeds = []
        for i in np.argsort(-(ctx.emb @ ctx.q), kind="stable"):
            if len(seeds) >= n_seed:
                break
            if ctx.pool_mask[i] and cnt[cl[i]] < p["seed_cap"]:
                seeds.append(int(i))
                cnt[cl[i]] += 1
        return seeds

    def _anchors(self, rows):
        from sklearn.cluster import kmeans_plusplus
        A = int(self.p["anchors"])
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) <= A:
            return rows
        _, idx = kmeans_plusplus(self.ctx.emb[rows], n_clusters=A, random_state=int(self.rng.integers(2**31 - 1)))
        return rows[idx]

    def subpool(self, L, Y, avail):
        """Rows retrieved by the anchors of every class, best average similarity first (<= M)."""
        emb = self.ctx.emb
        L, Y = np.asarray(L, dtype=np.int64), np.asarray(Y)
        vecs = []
        if not (Y == 1).any() and self.p["init"] == "query":
            # no positive anchor exists yet: the query is the positive-class anchor and, as no model
            # can be trained on one class, the subpool is its neighbourhood alone
            vecs.append(self.ctx.q[None, :])
        else:
            for c in (0, 1):
                a = self._anchors(L[Y == c])
                if len(a):
                    vecs.append(emb[a])
        cand = np.flatnonzero(avail)
        if not vecs or len(cand) == 0:
            return cand
        V = np.vstack(vecs)
        S = emb[cand] @ V.T                                   # (candidates, anchors)
        K = int(min(self.p["k"], len(cand)))
        top = np.argpartition(-S, K - 1, axis=0)[:K]          # (K, anchors): K nearest per anchor
        rows = top.ravel()
        sims = S[top, np.arange(S.shape[1])[None, :]].ravel()
        uniq, inv = np.unique(rows, return_inverse=True)
        avg = np.bincount(inv, weights=sims) / np.bincount(inv)
        keep = uniq[np.argsort(-avg, kind="stable")[: int(self.p["m"])]]
        return cand[keep]

    def acquire(self, k, L, Y, avail, prob_fn):
        """k rows: highest predictive entropy inside the subpool (random when there is no model)."""
        sub = self.subpool(L, Y, avail)
        if len(sub) == 0:
            return []
        if prob_fn is None:
            pick = self.rng.permutation(sub)[:k]
        else:
            pr = np.clip(prob_fn(sub), 1e-7, 1 - 1e-7)
            ent = -(pr * np.log(pr) + (1 - pr) * np.log(1 - pr))
            pick = sub[np.lexsort((self.rng.random(len(sub)), -ent))][:k]
        return [int(i) for i in pick]


class AnchorALSampler(_S.Sampler):
    """AnchorAL with the benchmark's LR proxy in the loop (retrained on every update)."""

    def setup(self, ctx, budget, rng):
        super().setup(ctx, budget, rng)
        self.sel = AnchorSelector(ctx, budget, rng, self.params)
        self.queue = self.sel.initial_rows()
        self.model = None

    def select(self, k):
        out = []
        while self.queue and len(out) < k:
            i = self.queue.pop(0)
            if self.avail[i]:
                out.append(i)
        if len(out) < k:
            avail = self.avail.copy()
            avail[out] = False
            fn = None if self.model is None else (lambda rows: lr_proba(self.model, self.ctx.emb[rows]))
            out += self.sel.acquire(k - len(out), self.L_idx, self.L_y, avail, fn)
        return self._fill(out, k)

    def update(self, idx, y):
        super().update(idx, y)
        self.model = fit_lr(self.ctx.emb[self.L_idx], np.asarray(self.L_y))


def _factory(**params):
    return AnchorALSampler(**params)


_S.SIMPLE["anchoral"] = _factory


# ---------------------------------------------------------------------------------- BERT loop
def train_fresh_bert(texts, y, seed, LB, epochs=10, min_steps=100, lr=4e-5, bs=32):
    """Paper's training: new bert-base, AdamW constant lr, batch 32, <=10 epochs but >=100 steps,
    keep the epoch with the best training F1 on the minority (positive) class."""
    import torch
    from torch.nn import functional as F
    from nhs.metrics import prf
    y = np.asarray(y)
    model = LB.new_model(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler(enabled=LB.DEV == "cuda")
    ids = LB._encode(texts)
    rng = np.random.default_rng(seed)
    steps_per_epoch = int(np.ceil(len(texts) / bs))
    n_epochs = max(epochs, int(np.ceil(min_steps / steps_per_epoch)))
    best, best_state = -1.0, None
    for ep in range(n_epochs):
        model.train()
        order = rng.permutation(len(texts))
        for s in range(0, len(order), bs):
            b = order[s:s + bs]
            opt.zero_grad(set_to_none=True)
            sub = sorted(b, key=lambda i: len(ids[i]))
            for mb in LB._token_batches(ids, sub, max_rows=bs, max_tokens=LB.TRAIN_MICRO_TOKENS):
                yb = torch.as_tensor(y[mb], device=LB.DEV)
                with torch.autocast("cuda", dtype=torch.float16, enabled=LB.DEV == "cuda"):
                    logits = model(**LB._collate([ids[i] for i in mb])).logits.float()
                loss = F.cross_entropy(logits, yb, reduction="sum") / len(b)
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        f1 = prf(y, (LB.predict_proba(model, None, ids) >= 0.5).astype(int))[2]
        if f1 > best + 1e-5 or best_state is None:
            best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def run_anchoral_bert(ctx, labeler, budget, seed, init, log=print, batch=25):
    """AnchorAL with BERT re-initialised and trained on all labels every round (paper setup)."""
    import torch
    import lts_bert as LB
    t_all = time.perf_counter()
    rng = np.random.default_rng([seed, 4049])
    sel = AnchorSelector(ctx, budget, rng, {"init": init})
    texts = ctx.texts
    avail = ctx.pool_mask.copy()
    L, Y = [], []
    t_train = t_inf = 0.0
    first = sel.initial_rows()
    for s in range(0, len(first), batch):  # buy the initial rows
        b = np.asarray(first[s:s + batch], dtype=np.int64)
        y = labeler.label(b)
        avail[b] = False
        L += b.tolist()
        Y += y.tolist()
    model, rounds = None, 0
    while len(L) < budget:
        k = min(batch, budget - len(L))
        fn = None
        if model is not None:
            del model
            torch.cuda.empty_cache()
            model = None
        if len(set(Y)) == 2:
            t0 = time.perf_counter()
            model = train_fresh_bert([texts[i] for i in L], Y, seed * 1000 + rounds, LB)
            t_train += time.perf_counter() - t0

            def fn(rows, _m=model):
                return LB.predict_proba(_m, [texts[i] for i in rows])
        t0 = time.perf_counter()
        pick = sel.acquire(k, L, Y, avail, fn)
        t_inf += time.perf_counter() - t0
        if len(pick) < k:  # subpool exhausted: top up at random
            rest = np.flatnonzero(avail & ~np.isin(np.arange(len(avail)), pick))
            pick += [int(i) for i in rng.choice(rest, k - len(pick), replace=False)]
        b = np.asarray(pick, dtype=np.int64)
        y = labeler.label(b)
        avail[b] = False
        L += b.tolist()
        Y += y.tolist()
        rounds += 1
        if rounds % 10 == 0:
            log(f"  round {rounds}: {len(L)} labels, {int(np.sum(Y))} positive")
    if model is not None:
        del model
        torch.cuda.empty_cache()
    t0 = time.perf_counter()
    model = train_fresh_bert([texts[i] for i in L], Y, seed * 1000 + 999, LB) if len(set(Y)) == 2 else None
    t_train += time.perf_counter() - t0
    timing = {"t_total": time.perf_counter() - t_all, "t_loop_train": t_train, "t_loop_select": t_inf, "rounds": rounds}
    return np.asarray(L), np.asarray(Y), model, timing

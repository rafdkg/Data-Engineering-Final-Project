"""TRIAD: a tri-objective sampler for rare-positive semantic filters (Project 6, Direction B).

Plugs into the original QSB framework (nhs, pinned commit 21eaf82) without modifying it:
importing this module registers the new methods in ``nhs.samplers.SIMPLE``.

Like every nhs sampler it only sees embeddings, the query embedding and the labels it bought;
it never reads ``ctx.y`` / ``ctx.subtype``. Every label it requests counts toward the budget,
including the query seeds.

Each batch (after the query-seed phase) is split into four slot types:

  exploit   most-likely positive: LR probability + bonus for kNN of labeled positives
            (SEALS/QSB idea, but global instead of cluster-gated), near-duplicates skipped
  explore   farthest-first (k-center) inside the high-probability region: among the top-M
            rows by LR probability, repeatedly take the one least similar to every known
            positive and every row already picked in this batch -> new kinds of positives
  boundary  rows whose LR probability is closest to the 0.5 decision threshold the final
            proxy uses (uncertainty sampling), diversified -> hard negatives / hard positives
  random    uniform rows from the pool -> unbiased coverage, robustness

Variants differ only in the slot shares (see PRESETS_TRI).
"""
from __future__ import annotations

import numpy as np

from nhs import samplers as _S
from nhs.proxy import fit_lr, predict_proba

TRIAD_DEFAULTS = dict(
    n_clusters=50,        # same k-means clusters as QSB (shared disk cache)
    seed_frac=0.1,        # same query-seed budget as QSB / SEALS
    seed_cap=3,           # at most 3 seeds per cluster (as QSB)
    knn_k=50,
    knn_bonus=0.5,
    w_exploit=0.60,
    w_explore=0.20,
    w_boundary=0.10,
    w_random=0.10,
    explore_top=0.02,     # explore candidates: top max(200, explore_top * pool) rows by LR prob
    explore_min_p=0.5,    # ... and only rows the current proxy predicts positive
    dup_sim=0.95,         # skip a candidate this similar (cosine) to a row picked in the batch
    min_pos_boundary=3,   # boundary slots start once this many positives are known
    pos_cap=1.0,          # balance cap: while labeled positives / labels > pos_cap, the batch is
                          # uniform random (representative negatives); 1.0 = off
)


class TriadSampler(_S.Sampler):
    def setup(self, ctx, budget, rng):
        super().setup(ctx, budget, rng)
        p = self.cfg = {**TRIAD_DEFAULTS, **self.params}
        unknown = set(self.params) - set(TRIAD_DEFAULTS)
        if unknown:
            raise KeyError(f"unknown TRIAD parameters {sorted(unknown)}")
        self.cl = ctx.clusters("kmeans", int(p["n_clusters"]))
        self.qsim = ctx.emb @ ctx.q
        q = self.qsim
        self.qnorm = (q - q.min()) / (q.max() - q.min() + 1e-12)
        self.qorder = np.argsort(-self.qsim, kind="stable")
        # query seeds spread over clusters (identical rule to QSB)
        seeds, cap = [], int(p["seed_cap"])
        n_seed = int(round(p["seed_frac"] * budget))
        cnt = np.zeros(int(self.cl.max()) + 1, dtype=int)
        for i in self.qorder:
            if len(seeds) >= n_seed:
                break
            if not ctx.pool_mask[i] or (cap > 0 and cnt[self.cl[i]] >= cap):
                continue
            seeds.append(int(i))
            cnt[self.cl[i]] += 1
        self.queue = seeds
        self.model = None
        self.n_pos = 0
        self.nbr = np.zeros(self.N, dtype=bool)
        self.maxsim = np.full(self.N, -1.0, dtype=np.float32)  # max cosine to a labeled positive

    # ------------------------------------------------------------------ slot pickers
    def _greedy_diverse(self, order, n, avail, picked):
        """Walk ``order`` and keep rows not too similar to anything picked in this batch."""
        out = []
        emb, tau = self.ctx.emb, float(self.cfg["dup_sim"])
        P = [emb[i] for i in picked]
        for i in order:
            if len(out) >= n:
                break
            i = int(i)
            if not avail[i]:
                continue
            if tau < 1.0 and P and float(np.max(np.stack(P) @ emb[i])) > tau:
                continue
            out.append(i)
            P.append(emb[i])
            avail[i] = False
        return out

    def _exploit(self, n, base, avail, picked):
        if n <= 0:
            return []
        s = base + float(self.cfg["knn_bonus"]) * self.nbr
        cand = np.flatnonzero(avail)
        top = cand[np.argsort(-s[cand], kind="stable")[: max(5 * n, 200)]]
        return self._greedy_diverse(top, n, avail, picked)

    def _explore(self, n, base, avail, picked):
        if n <= 0:
            return []
        p = self.cfg
        cand = np.flatnonzero(avail & (base >= float(p["explore_min_p"])))
        if cand.size == 0:
            return []
        M = max(200, int(p["explore_top"] * int(avail.sum())))
        cand = cand[np.argsort(-base[cand], kind="stable")[:M]]
        emb = self.ctx.emb
        cur = self.maxsim[cand].copy()
        for i in picked:  # rows already chosen in this batch count as covered
            cur = np.maximum(cur, emb[cand] @ emb[i])
        out = []
        alive = np.ones(len(cand), dtype=bool)
        for _ in range(n):
            if not alive.any():
                break
            # farthest from all known positives; tie-break by higher probability
            key = np.where(alive, cur - 1e-3 * base[cand], np.inf)
            j = int(np.argmin(key))
            i = int(cand[j])
            out.append(i)
            avail[i] = False
            alive[j] = False
            cur = np.maximum(cur, emb[cand] @ emb[i])
        return out

    def _boundary(self, n, base, avail, picked):
        if n <= 0 or self.model is None or self.n_pos < int(self.cfg["min_pos_boundary"]):
            return []
        cand = np.flatnonzero(avail)
        u = np.abs(base[cand] - 0.5)
        top = cand[np.argsort(u, kind="stable")[: max(5 * n, 200)]]
        return self._greedy_diverse(top, n, avail, picked)

    # ------------------------------------------------------------------ interface
    def select(self, k):
        p = self.cfg
        out = []
        while self.queue and len(out) < k:
            i = self.queue.pop(0)
            if self.avail[i]:
                out.append(i)
        if len(out) >= k:
            return np.asarray(out, dtype=np.int64)
        rem = k - len(out)
        avail = self.avail.copy()
        avail[out] = False
        n_lab = len(self.L_idx)
        if n_lab and self.n_pos / n_lab > float(p["pos_cap"]):
            # not a needle any more: the sample is positive-heavy, so buy representative rows
            return self._fill(out, k)
        if self.model is None:
            # no two-class proxy yet: keep walking the query order (diversified) + random share
            n_r = int(round(p["w_random"] * rem))
            out += self._greedy_diverse(self.qorder, rem - n_r, avail, out)
            return self._fill(out, k)
        base = predict_proba(self.model, self.ctx.emb)
        n_r = int(round(p["w_random"] * rem))
        n_b = int(round(p["w_boundary"] * rem)) if self.n_pos >= int(p["min_pos_boundary"]) else 0
        n_e = int(round(p["w_explore"] * rem))
        n_seeded = len(out)
        out += self._boundary(n_b, base, avail, out)
        out += self._explore(n_e, base, avail, out)
        # exploit gets its own share plus any boundary/explore shortfall
        n_x = rem - n_r - (len(out) - n_seeded)
        out += self._exploit(n_x, base, avail, out)
        return self._fill(out, k)  # remaining slots (random share, shortfalls) are uniform random

    def update(self, idx, y):
        super().update(idx, y)
        idx = np.asarray(idx, dtype=np.int64)
        y = np.asarray(y).astype(int)
        self.model = fit_lr(self.ctx.emb[self.L_idx], self.L_y)
        newpos = idx[y == 1]
        if newpos.size:
            self.n_pos += int(newpos.size)
            self.nbr[self.ctx.neighbors(newpos, int(self.cfg["knn_k"]))] = True
            sims = self.ctx.emb @ self.ctx.emb[newpos].T
            self.maxsim = np.maximum(self.maxsim, sims.max(axis=1))


class TriadFactory:
    """Callable registered in nhs.samplers.SIMPLE; binds a preset to TriadSampler."""

    def __init__(self, preset: dict):
        self.preset = preset

    def __call__(self, **params):
        return TriadSampler(**{**self.preset, **params})


# Slot shares (exploit / explore / boundary / random). Frozen after two sweeps on the 20NG dev
# task at seeds 100-102 (results/dev, results/dev_2); never tuned on Toxic / Jigsaw / Shark or
# on seeds 0-4.
PRESETS_TRI = {
    # all-round (best dev F1): h_b0.25_k0.5_e0.15
    "triad":       dict(w_exploit=0.60, w_explore=0.15, w_boundary=0.25, w_random=0.00, knn_bonus=0.5),
    # max positives per call (best dev yield)
    "triad_yield": dict(w_exploit=1.00, w_explore=0.00, w_boundary=0.00, w_random=0.00, dup_sim=1.0),
    # best dev kinds coverage among TRIAD variants (g_knn0.0); only tied SEALS on dev
    "triad_kinds": dict(w_exploit=0.60, w_explore=0.20, w_boundary=0.10, w_random=0.10, knn_bonus=0.0),
    # TRIAD + 1:1 balance cap. Added AFTER the seeds 0-4 run (F1 losses at common positive
    # rates); checked on 20NG dev seeds, then confirmed on fresh seeds 5-9.
    "triad_b":     dict(w_exploit=0.60, w_explore=0.15, w_boundary=0.25, w_random=0.00, knn_bonus=0.5,
                        pos_cap=0.5),
}


def register(presets: dict | None = None):
    for name, pr in (presets or PRESETS_TRI).items():
        _S.SIMPLE[name] = TriadFactory(pr)


register()

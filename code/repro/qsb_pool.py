"""QSB-Pool: QSB's cluster bandit with SEALS-style exploitation and free pseudo-negatives (PU learning).

Why: on the A100 runs SEALS found more positives per call than QSB (it spends no labels on random or
exploration rows), while QSB's random 15% gave its LR proxy representative negatives and a better F1.
QSB-Pool tries to get both without paying for either:

1. Sampling = QSB (query seeds, k-means clusters with a query prior, per-slot Thompson sampling, reward =
   positive), with the in-cluster ranking pushed towards the k nearest neighbours of known positives
   (``knn_bonus``, ``knn_k``) and a smaller random share (``random_frac``).
2. Proxy = logistic regression on the labelled rows PLUS ``pu_n`` unlabelled pool rows treated as negatives
   with weight ``pu_w`` (positive-unlabelled learning, Elkan & Noto 2008). No LLM call is spent on them.
   Rows near known positives (the kNN set) or scored >= 0.5 by the current proxy are never used as
   pseudo-negatives. The same proxy is used inside the loop and as the final proxy.

Importing this module registers ``qsb_pool`` in nhs. ``LAST[0]`` is the most recent sampler instance.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression

from nhs import samplers as _S
from nhs.proxy import predict_proba

POOL_DEFAULTS = dict(pu_n=0, pu_w=1.0, pu_every=1, thr="half", mode="bandit", batch_cap=3, switch_tau=0.0, min_rand=10)
# switch_tau > 0: QSB-Auto's test (lower bound on the pool's original positive rate = labelled positives + 95%
# Jeffreys lower bound of the random rows' rate x rows left, over the pool size) marks the query "not a needle" once
# the bound exceeds switch_tau (after at least min_rand random rows). Sampling is unchanged; ``switched`` tells the
# caller to train a BERT final proxy (hybrid), as QSB-Auto hybrid does.
# mode: "bandit" = QSB's per-slot Thompson sampling over clusters; "greedy" = rank every available row by the
# proxy score (LR prob + kNN bonus) and take the best, at most ``batch_cap`` per k-means cluster per batch.
# thr "lcb_down": like "prev_down" but with the 95% Jeffreys LOWER bound of the remaining rate, so the threshold
# only drops below 0.5 when the random rows show that many positives remain.
# thr: "half" = 0.5 as in Chung et al.; "prev" = prevalence-matched: the threshold at which the proxy flags as many
# unlabelled pool rows as the random rows say are positive (Jeffreys mean of the random rows' positive rate x rows
# left); "prev_down" = the same but never above 0.5 (only lowers the threshold when positives are common).
LAST: list = [None]


def fit_pu(X_lab, y_lab, X_u, w):
    """Balanced LR on labelled rows + pseudo-negatives (weight w each). None if the labels hold one class
    and there are no pseudo-negatives to supply the other."""
    y_lab = np.asarray(y_lab)
    if y_lab.size == 0 or y_lab.max() == 0:
        return None
    if X_u is None or len(X_u) == 0:
        if y_lab.min() == y_lab.max():
            return None
        X, y, sw = X_lab, y_lab, np.ones(len(y_lab))
    else:
        X = np.vstack([X_lab, X_u])
        y = np.concatenate([y_lab, np.zeros(len(X_u), dtype=y_lab.dtype)])
        sw = np.concatenate([np.ones(len(y_lab)), np.full(len(X_u), float(w))])
    m = LogisticRegression(class_weight="balanced", max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(X, y, sample_weight=sw)
    return m


class QSBPool(_S.ClusterBandit):
    def setup(self, ctx, budget, rng):
        self.pu = {k: self.params.pop(k, v) for k, v in POOL_DEFAULTS.items()}
        super().setup(ctx, budget, rng)
        self.pu_rng = np.random.default_rng(int(rng.integers(2**31)))
        self.n_upd = 0
        self.rand_rows: set[int] = set()
        self.rn = 0
        self.rp = 0
        self.switched = False
        self.switch_at = None
        self.n_pool = int(ctx.pool_mask.sum())
        LAST[0] = self

    def _fill(self, chosen, k):
        res = super()._fill(chosen, k)
        n0 = len(dict.fromkeys(int(i) for i in chosen))
        self.rand_rows.update(int(i) for i in res[n0:])
        return res

    def remaining_rate(self) -> float:
        """Jeffreys mean of the positive rate among the uniformly random rows labelled so far."""
        return (self.rp + 0.5) / (self.rn + 1.0)

    def threshold(self, model) -> float:
        mode = self.pu["thr"]
        if mode == "half" or model is None:
            return 0.5
        rest = np.flatnonzero(self.avail)
        if mode == "lcb_down":
            from scipy.stats import beta as beta_dist
            rate = float(beta_dist.ppf(0.05, self.rp + 0.5, self.rn - self.rp + 0.5)) if self.rn else 0.0
        else:
            rate = self.remaining_rate()
        n_pos = rate * rest.size
        p = predict_proba(model, self.ctx.emb[rest])
        k = int(round(n_pos))
        if k <= 0:
            t = float(p.max()) + 1e-9
        elif k >= rest.size:
            t = float(p.min())
        else:
            t = float(np.partition(p, rest.size - k)[rest.size - k])
        return min(t, 0.5) if mode in ("prev_down", "lcb_down") else t

    def select(self, k):
        if self.pu["mode"] != "greedy":
            return super().select(k)
        out: list[int] = []
        while self.queue and len(out) < k:
            i = self.queue.pop(0)
            if self.avail[i]:
                out.append(i)
        if len(out) >= k:
            return np.asarray(out, dtype=np.int64)
        rem = k - len(out)
        n_g = rem - int(round(self.cfg["random_frac"] * rem))
        avail = self.avail.copy()
        avail[out] = False
        cand = np.flatnonzero(avail)
        s = self._scores()[cand]
        cap = int(self.pu["batch_cap"])
        used = np.zeros(self.K, dtype=int)
        for i in cand[np.argsort(-s, kind="stable")]:
            if n_g <= 0:
                break
            c = self.cl[i]
            if used[c] >= cap:
                continue
            out.append(int(i))
            used[c] += 1
            n_g -= 1
        return self._fill(out, k)

    def _pseudo_neg(self):
        n = int(self.pu["pu_n"])
        if n <= 0:
            return None
        cand = self.avail & ~self.nbr
        if self.model is not None:
            cand &= predict_proba(self.model, self.ctx.emb) < 0.5
        idx = np.flatnonzero(cand)
        if idx.size == 0:
            return None
        return self.pu_rng.choice(idx, size=min(n, idx.size), replace=False)

    def fit_proxy(self):
        L = np.asarray(self.L_idx)
        Ly = np.asarray(self.L_y)
        U = self._pseudo_neg()
        return fit_pu(self.ctx.emb[L], Ly, None if U is None else self.ctx.emb[U], self.pu["pu_w"])

    def update(self, idx, y):
        for i, v in zip(np.asarray(idx), np.asarray(y)):
            if int(i) in self.rand_rows:
                self.rn += 1
                self.rp += int(v)
        super().update(idx, y)  # bandit counts, kNN set, plain LR
        self.n_upd += 1
        tau = float(self.pu["switch_tau"])
        if tau > 0 and not self.switched and self.rn >= int(self.pu["min_rand"]):
            from scipy.stats import beta as beta_dist
            r_lcb = float(beta_dist.ppf(0.05, self.rp + 0.5, self.rn - self.rp + 0.5))
            if (sum(self.L_y) + r_lcb * float(self.avail.sum())) / self.n_pool > tau:
                self.switched = True
                self.switch_at = len(self.L_idx)
        if self.pu["pu_n"] > 0 and self.n_upd % int(self.pu["pu_every"]) == 0:
            m = self.fit_proxy()
            if m is not None:
                self.model = m

    def final_model(self):
        """The proxy reported for this method (PU proxy when pu_n > 0, else plain balanced LR)."""
        if self.pu["pu_n"] > 0:
            return self.fit_proxy()
        from nhs.proxy import fit_lr
        return fit_lr(self.ctx.emb[np.asarray(self.L_idx)], np.asarray(self.L_y))


def factory(**params):
    return QSBPool(**{**_S.QSB_DEFAULTS, **params})


_S.SIMPLE["qsb_pool"] = factory

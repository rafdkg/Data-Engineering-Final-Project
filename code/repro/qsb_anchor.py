"""QSB-Anchor: QSB's bandit for most of each batch + AnchorAL's uncertainty picks for the rest.

Per batch of k rows, once QSB has labelled at least ``min_pos`` positives and fitted its LR proxy:
  * k - n_anc rows come from plain QSB (query seeds first, then per-slot Thompson draws over k-means
    clusters, LR score + kNN bonus, QSB's own 15% random share);
  * n_anc = round(anc_frac * k) rows come from AnchorAL (Lesci and Vlachos, NAACL 2024): anchors =
    up to ``anchors`` labelled rows per class chosen by k-means++ (``anc_classes``: "both" as in the
    paper, or "pos" = positives only), subpool = the ``k_nn`` nearest unlabelled rows of each anchor,
    merged by average similarity, top ``m`` kept; the n_anc subpool rows with the highest predictive
    entropy under the current LR proxy are labelled.
Before the first positive (or while the seed queue lasts) it is exactly QSB.

QSB's bandit rewards every labelled row's cluster, including the anchor picks. Importing this module
registers ``qsb_anchor`` in nhs.
"""
from __future__ import annotations

import numpy as np

from nhs import samplers as _S
from nhs.proxy import predict_proba

ANCHOR_QSB_DEFAULTS = dict(anc_frac=0.2, anc_classes="both", anchors=10, k_nn=50, m=1000, min_pos=1)


def knn_subpool(emb, anchor_vecs, avail, k_nn, m):
    """AnchorAL's subpool: the k_nn nearest available rows of every anchor, best average similarity first."""
    cand = np.flatnonzero(avail)
    if len(cand) == 0 or len(anchor_vecs) == 0:
        return cand
    S = emb[cand] @ anchor_vecs.T
    K = int(min(k_nn, len(cand)))
    top = np.argpartition(-S, K - 1, axis=0)[:K]
    rows = top.ravel()
    sims = S[top, np.arange(S.shape[1])[None, :]].ravel()
    uniq, inv = np.unique(rows, return_inverse=True)
    avg = np.bincount(inv, weights=sims) / np.bincount(inv)
    return cand[uniq[np.argsort(-avg, kind="stable")[: int(m)]]]


class QSBAnchor(_S.ClusterBandit):
    def setup(self, ctx, budget, rng):
        self.anc = {k: self.params.pop(k, v) for k, v in ANCHOR_QSB_DEFAULTS.items()}
        super().setup(ctx, budget, rng)
        self.n_anchor_rows = 0
        self.n_anchor_pos = 0
        self._anc_set: set[int] = set()

    def _anchor_rows(self, rows):
        from sklearn.cluster import kmeans_plusplus
        A = int(self.anc["anchors"])
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) <= A:
            return rows
        _, idx = kmeans_plusplus(self.ctx.emb[rows], n_clusters=A, random_state=int(self.rng.integers(2**31 - 1)))
        return rows[idx]

    def _uncertain(self, n, avail):
        L, Y = np.asarray(self.L_idx, dtype=np.int64), np.asarray(self.L_y)
        classes = (1,) if self.anc["anc_classes"] == "pos" else (0, 1)
        vecs = [self.ctx.emb[self._anchor_rows(L[Y == c])] for c in classes if (Y == c).any()]
        if not vecs:
            return []
        sub = knn_subpool(self.ctx.emb, np.vstack(vecs), avail, self.anc["k_nn"], self.anc["m"])
        if len(sub) == 0:
            return []
        pr = np.clip(predict_proba(self.model, self.ctx.emb[sub]), 1e-7, 1 - 1e-7)
        ent = -(pr * np.log(pr) + (1 - pr) * np.log(1 - pr))
        return [int(i) for i in sub[np.lexsort((self.rng.random(len(sub)), -ent))][:n]]

    def select(self, k):
        n_anc = int(round(float(self.anc["anc_frac"]) * k))
        active = (not self.queue and self.model is not None and n_anc > 0
                  and sum(self.L_y) >= int(self.anc["min_pos"]))
        if not active:
            return super().select(k)
        base = super().select(k - n_anc)
        was = self.avail[base].copy()
        self.avail[base] = False
        anc = self._uncertain(n_anc, self.avail)
        self.avail[base] = was
        self._anc_set.update(anc)
        return self._fill(list(base) + anc, k)

    def update(self, idx, y):
        for i, v in zip(np.asarray(idx), np.asarray(y)):
            if int(i) in self._anc_set:
                self.n_anchor_rows += 1
                self.n_anchor_pos += int(v)
        super().update(idx, y)


LAST = []  # the most recent instance, for diagnostics


def factory(**params):
    s = QSBAnchor(**{**_S.QSB_DEFAULTS, **params})
    LAST[:] = [s]
    return s


_S.SIMPLE["qsb_anchor"] = factory

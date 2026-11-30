"""QSB with LLM-written synthetic positives as seeds (Direction B idea "synthetic positives").

Identical to QSB except for the seed queue: instead of the rows nearest the query embedding, the first
10% of the budget goes to the rows nearest any of the LLM's synthetic positive examples (max cosine
similarity), still at most 3 per k-means cluster. The cluster prior still comes from the query.
SEALS (nhs ``seals_mlp``) and keyword sampling (nhs ``keyword`` with the LLM-written list) need no new code.
Importing this module registers ``qsb_synth`` in nhs.
"""
from __future__ import annotations

import numpy as np

from nhs import samplers as _S


class QSBSynth(_S.ClusterBandit):
    def setup(self, ctx, budget, rng):
        synth_file = self.params.pop("synth_file")
        super().setup(ctx, budget, rng)
        S = np.load(synth_file).astype(np.float32)
        sim = (ctx.emb @ S.T).max(axis=1)
        n_seed = int(round(self.cfg["seed_frac"] * budget))
        cap = int(self.cfg["seed_cap"])
        cnt = np.zeros(self.K, dtype=int)
        seeds = []
        for i in np.argsort(-sim, kind="stable"):
            if len(seeds) >= n_seed:
                break
            if ctx.pool_mask[i] and cnt[self.cl[i]] < cap:
                seeds.append(int(i))
                cnt[self.cl[i]] += 1
        self.queue = seeds
        self.n_seed_rows = len(seeds)  # can be below seed_frac * budget: at most seed_cap per cluster
        LAST[0] = self


LAST: list = [None]


def factory(**params):
    return QSBSynth(**{**_S.QSB_DEFAULTS, **params})


_S.SIMPLE["qsb_synth"] = factory

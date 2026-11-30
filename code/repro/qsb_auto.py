"""QSB-Auto: QSB that notices when the predicate is not a needle.

QSB already spends 15% of every batch on uniformly random rows. They estimate the positive rate
of the rows still unlabeled (Jeffreys 95% lower bound); together with the positives already
labeled this gives a lower bound on the pool's original positive rate p. Once that bound exceeds
``tau``, the predicate is not rare; the sampler then raises
its random share to ``rand_hi`` for the rest of the budget, which buys representative positives
(more kinds) and negatives (a calibrated proxy), the regime where random sampling is known to
work (Chung et al.). Needle predicates never trigger the switch and run plain QSB.

``switched`` is exposed so the caller can also decide the final proxy (LR for needles, a
fine-tuned BERT when the switch fired). Importing this module registers ``qsb_auto`` in nhs.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta as beta_dist

from nhs import samplers as _S

AUTO_DEFAULTS = dict(tau=0.02, rand_hi=0.5, min_rand=20)


class QSBAuto(_S.ClusterBandit):
    def setup(self, ctx, budget, rng):
        extra = {k: self.params.pop(k, v) for k, v in AUTO_DEFAULTS.items()}
        super().setup(ctx, budget, rng)
        self.auto = extra
        self.rand_rows: set[int] = set()
        self.rn = 0
        self.rp = 0
        self.switched = False
        self.switch_at = None
        self.n_pool = int(ctx.pool_mask.sum())

    def _fill(self, chosen, k):
        res = super()._fill(chosen, k)
        n0 = len(dict.fromkeys(int(i) for i in chosen))
        self.rand_rows.update(int(i) for i in res[n0:])
        return res

    def update(self, idx, y):
        for i, v in zip(np.asarray(idx), np.asarray(y)):
            if int(i) in self.rand_rows:
                self.rn += 1
                self.rp += int(v)
        super().update(idx, y)
        a = self.auto
        if not self.switched:
            # lower bound on the ORIGINAL positive rate of the pool: positives already labeled
            # (exact) + a 95% lower bound on the remaining rate (random rows) x rows remaining.
            # QSB depletes positives fast, so the random rows alone underestimate the rate.
            r_lcb = beta_dist.ppf(0.05, self.rp + 0.5, self.rn - self.rp + 0.5) if self.rn >= a["min_rand"] else 0.0
            p0_lcb = (sum(self.L_y) + r_lcb * float(self.avail.sum())) / self.n_pool
            if p0_lcb > a["tau"]:
                self.switched = True
                self.switch_at = len(self.L_idx)
                self.cfg["random_frac"] = a["rand_hi"]


LAST = []  # the most recent instance, so callers can read ``switched`` after nhs.run.run_one


def factory(**params):
    s = QSBAuto(**{**_S.QSB_DEFAULTS, **params})
    LAST[:] = [s]
    return s


_S.SIMPLE["qsb_auto"] = factory

"""QSB-Switch, F1 mode (the default of the switching method): QSB seeded from LLM-written synthetic positives, with
QSB-Auto's prevalence test watching its random rows. Sampling never changes; the caller picks the final proxy:

  BERT (one fine-tune, LTS recipe)  if the labeler passes the audit AND (the switch fired OR budget >= 2,000)
  LR (balanced, MiniLM)              otherwise

The rule was chosen on seed 0 only (repro/switch/select_rule.py, rule_choice.json); the labeler audit was added after
the held-out check showed that BERT copies an over-calling LLM's false alarms (see the report).

Switch test (QSB-Auto, frozen earlier on 20NG): lower bound on the pool's original positive rate = labelled positives
+ 95% Jeffreys lower bound of the random rows' positive rate x rows left, over the pool size; fires above tau = 0.02
once at least 20 random rows are labelled. Importing this module registers ``qsb_switch``; LAST[0] = last instance.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta as beta_dist

import extra_baselines as EB
from nhs import samplers as _S

SWITCH_DEFAULTS = dict(tau=0.02, min_rand=20)
LAST: list = [None]


class QSBSwitch(EB.QSBSynth):
    def setup(self, ctx, budget, rng):
        self.sw = {k: self.params.pop(k, v) for k, v in SWITCH_DEFAULTS.items()}
        super().setup(ctx, budget, rng)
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

    def update(self, idx, y):
        for i, v in zip(np.asarray(idx), np.asarray(y)):
            if int(i) in self.rand_rows:
                self.rn += 1
                self.rp += int(v)
        super().update(idx, y)
        if not self.switched and self.rn >= int(self.sw["min_rand"]):
            r_lcb = float(beta_dist.ppf(0.05, self.rp + 0.5, self.rn - self.rp + 0.5))
            if (sum(self.L_y) + r_lcb * float(self.avail.sum())) / self.n_pool > float(self.sw["tau"]):
                self.switched = True
                self.switch_at = len(self.L_idx)


def factory(**params):
    return QSBSwitch(**{**_S.QSB_DEFAULTS, **params})


_S.SIMPLE["qsb_switch"] = factory

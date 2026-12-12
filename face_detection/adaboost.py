"""AdaBoost strong classifier, one cascade stage (Viola & Jones 2001, Table 1).

Given positives (y=1) and negatives (y=0):

    init     w_i = 1/(2m) for positives, 1/(2l) for negatives         (m pos, l neg)
    round t  1. normalise   w <- w / sum(w)
             2. pick the stump h_t with the lowest weighted error e_t   (weak_classifier.py)
             3. beta_t = e_t / (1 - e_t),  alpha_t = log(1 / beta_t)
             4. w_i <- w_i * beta_t^(1 - err_i)   (err_i = 0 if sample i was classified correctly)

    strong   H(x) = 1  if  sum_t alpha_t h_t(x) >= Theta

Step 4 multiplies the weight of every *correctly* classified sample by
beta_t < 1, so the next round concentrates on the samples the ensemble still
gets wrong. alpha_t grows as e_t shrinks: accurate stumps vote more.

AdaBoost's own threshold is Theta = 0.5 * sum alpha_t. In a cascade every
stage threshold is then *lowered* until the stage keeps a target fraction of
the validation faces (cascade.py), trading false positives for detection rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .haar_features import FeatureSet, build_feature_set, flat_offsets


@dataclass
class Stage:
    """A trained strong classifier with its own compact feature list."""
    features: FeatureSet          # the T features used by this stage
    thresholds: np.ndarray        # (T,) stump thresholds theta_t
    polarities: np.ndarray        # (T,) +1 / -1
    alphas: np.ndarray            # (T,) vote weights
    threshold: float              # stage threshold Theta
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.alphas)

    def scores(self, ii_flat: np.ndarray) -> np.ndarray:
        """sum_t alpha_t h_t(x) for normalised training patches (N, (W+1)^2)."""
        offs = flat_offsets(self.features, self.features.window + 1)
        vals = np.einsum("nfk,fk->nf", ii_flat[:, offs], self.features.coeff)
        h = self.polarities * vals < self.polarities * self.thresholds
        return h.astype(np.float64) @ self.alphas

    def to_dict(self) -> dict:
        return dict(
            threshold=float(self.threshold),
            weak=[dict(feature=self.features.describe(i), threshold=float(self.thresholds[i]),
                       polarity=int(self.polarities[i]), alpha=float(self.alphas[i]))
                  for i in range(len(self))],
            stats=self.stats,
        )

    @staticmethod
    def from_dict(d: dict, window: int) -> "Stage":
        specs = [(w["feature"]["type"], w["feature"]["x"], w["feature"]["y"],
                  w["feature"]["w"], w["feature"]["h"]) for w in d["weak"]]
        return Stage(build_feature_set(specs, window),
                     np.array([w["threshold"] for w in d["weak"]], np.float64),
                     np.array([w["polarity"] for w in d["weak"]], np.float64),
                     np.array([w["alpha"] for w in d["weak"]], np.float64),
                     float(d["threshold"]), d.get("stats", {}))


class AdaBoostTrainer:
    """Incremental AdaBoost: call ``add_round()`` once per weak classifier.

    The cascade trainer drives the rounds itself, because it must check the
    stage's detection / false-positive rates after every new weak classifier
    (Table 2 of the paper).
    """

    def __init__(self, V, sorted_features, labels):
        from .weak_classifier import best_stump  # local import keeps module graph simple
        self._best_stump = best_stump
        self.V = V                    # (F, N) feature values of the training samples
        self.sf = sorted_features
        self.y = labels.astype(np.int8)
        m, l = int((self.y == 1).sum()), int((self.y == 0).sum())
        self.w = np.where(self.y == 1, 1.0 / (2 * m), 1.0 / (2 * l))
        self.stumps, self.alphas = [], []

    def add_round(self):
        self.w /= self.w.sum()                                    # step 1
        st = self._best_stump(self.sf, self.w, self.y)            # step 2
        e = min(max(st.error, 1e-10), 1 - 1e-10)
        beta = e / (1.0 - e)                                      # step 3
        alpha = float(np.log(1.0 / beta))
        h = st.predict(self.V[st.feature])                        # h_t on training samples
        correct = h == self.y
        self.w = self.w * np.where(correct, beta, 1.0)            # step 4
        self.stumps.append(st)
        self.alphas.append(alpha)
        return st, alpha, h

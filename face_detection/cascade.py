"""Attentional cascade: a chain of AdaBoost stages (Viola & Jones 2001, section 4).

A window is declared a face only if *every* stage accepts it:

    stage 1 --accept--> stage 2 --accept--> ... --accept--> stage K  => FACE
       |reject             |reject                 |reject
       v                   v                       v
     non-face           non-face               non-face

If stage i has detection rate d_i and false-positive rate f_i, the cascade's
overall rates are products:

    D = prod_i d_i ,   F = prod_i f_i                                         (5)

e.g. 15 stages with d = 0.995 and f = 0.5 give D ~ 0.93 and F ~ 3e-5. Early
stages are tiny (2-10 features) and reject most background windows almost for
free, so the *average* number of features evaluated per window is a handful,
even though the full cascade has hundreds. This is where Viola-Jones gets its
speed.

Training (paper Table 2, implemented in ``train_cascade``)
---------------------------------------------------------
    for each stage i:
        negatives <- windows from face-free images that the current cascade
                     still (wrongly) accepts ("bootstrapping" / hard negatives)
        positives <- training faces the current cascade still accepts
        repeat: add one AdaBoost round;
                lower Theta_i until DR on validation faces >= d_target;
                measure FPR on held-out validation negatives
        until FPR <= f_target  (or the stage hits its feature budget)
    stop when the overall FPR target is reached or no negatives can be found
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .adaboost import AdaBoostTrainer, Stage
from .haar_features import FeatureSet, compute_feature_matrix, feature_values
from .weak_classifier import SortedFeatures

MODEL_FORMAT = "vj-cascade/1"


@dataclass
class Cascade:
    stages: list = field(default_factory=list)
    window: int = 24
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.stages)

    @property
    def n_features(self) -> int:
        return sum(len(s) for s in self.stages)

    def passes(self, ii_flat: np.ndarray) -> np.ndarray:
        """Boolean mask of samples accepted by every stage (training-time evaluation)."""
        keep = np.ones(len(ii_flat), bool)
        for st in self.stages:
            idx = np.flatnonzero(keep)
            if idx.size == 0:
                break
            keep[idx] = st.scores(ii_flat[idx]) >= st.threshold
        return keep

    # ------------------------------------------------------------------ I/O
    def save(self, path) -> None:
        d = dict(format=MODEL_FORMAT, window=self.window, meta=self.meta,
                 stages=[s.to_dict() for s in self.stages])
        Path(path).write_text(json.dumps(d, indent=1))

    @staticmethod
    def load(path) -> "Cascade":
        d = json.loads(Path(path).read_text())
        if d.get("format") != MODEL_FORMAT:
            raise ValueError(f"{path}: not a {MODEL_FORMAT} model file")
        w = int(d["window"])
        return Cascade([Stage.from_dict(s, w) for s in d["stages"]], w, d.get("meta", {}))


@dataclass
class CascadeConfig:
    stage_detection_rate: float = 0.995    # d_i: min fraction of validation faces each stage keeps
    stage_fp_rate: float = 0.5             # f_i: max fraction of validation negatives each stage keeps
    target_fp_rate: float = 1e-6           # stop when prod f_i falls below this
    max_stages: int = 20
    max_weak_per_stage: int = 200
    neg_per_stage: int = 4000              # negatives used for AdaBoost in each stage
    neg_val_per_stage: int = 2000          # held-out negatives used to measure the stage FPR
    seed: int = 0


def _select_threshold(val_pos_scores: np.ndarray, d: float) -> float:
    """Largest Theta keeping at least a fraction d of the validation faces.

    With scores sorted ascending, allowing floor((1-d) n) misses means Theta
    is the score of the (floor((1-d) n))-th face. A tiny epsilon guards
    against floating-point ties.
    """
    s = np.sort(val_pos_scores)
    k = int(np.floor((1.0 - d) * len(s)))
    return float(s[k]) - 1e-9


def train_cascade(pos_train: np.ndarray, pos_val: np.ndarray, negative_source,
                  pool: FeatureSet, cfg: CascadeConfig, log=print,
                  checkpoint: str | None = None, meta: dict | None = None,
                  initial: Cascade | None = None) -> Cascade:
    """Train a cascade.

    pos_train, pos_val : (N, 625) flattened integral images of normalised face patches
    negative_source    : object with ``sample(cascade, n) -> (n', 625)`` returning
                         windows the current cascade accepts (training_data.py)
    pool               : candidate Haar features
    """
    rng = np.random.default_rng(cfg.seed)
    cascade = initial or Cascade(window=pool.window, meta=dict(meta or {}))
    overall_fpr = float(np.prod([s.stats.get("val_fpr", 1.0) for s in cascade.stages])) if cascade.stages else 1.0
    for si in range(len(cascade), cfg.max_stages):
        t0 = time.time()
        # positives that still reach this stage (rejected faces can never come back)
        ptr = pos_train[cascade.passes(pos_train)]
        pva = pos_val[cascade.passes(pos_val)]
        need = cfg.neg_per_stage + cfg.neg_val_per_stage
        negs = negative_source.sample(cascade, need)
        if len(negs) < max(200, need // 10):
            log(f"[stage {si + 1}] only {len(negs)} hard negatives left - stopping (cascade saturates the negative set)")
            break
        rng.shuffle(negs)
        n_val = min(cfg.neg_val_per_stage, len(negs) // 3)
        neg_val, neg_tr = negs[:n_val], negs[n_val:]
        X = np.concatenate([ptr, neg_tr])
        y = np.r_[np.ones(len(ptr), np.int8), np.zeros(len(neg_tr), np.int8)]
        log(f"[stage {si + 1}] pos {len(ptr)} (val {len(pva)}) | neg {len(neg_tr)} (val {len(neg_val)}) "
            f"| mining {time.time() - t0:.1f}s")

        t1 = time.time()
        V = compute_feature_matrix(X, pool)
        sf = SortedFeatures(V)
        log(f"           feature matrix {V.shape} + sort in {time.time() - t1:.1f}s")
        booster = AdaBoostTrainer(V, sf, y)

        s_pva = np.zeros(len(pva))
        s_nva = np.zeros(len(neg_val))
        feat_idx = []
        while True:
            st, alpha, _ = booster.add_round()
            feat_idx.append(st.feature)
            v_pos = feature_values(pva, pool, [st.feature])[0]
            v_neg = feature_values(neg_val, pool, [st.feature])[0]
            s_pva += alpha * st.predict(v_pos)
            s_nva += alpha * st.predict(v_neg)
            theta = _select_threshold(s_pva, cfg.stage_detection_rate)
            dr = float((s_pva >= theta).mean())
            fpr = float((s_nva >= theta).mean())
            T = len(feat_idx)
            if T <= 3 or T % 10 == 0:
                log(f"           T={T:3d} err={st.error:.4f} theta={theta:.3f} val DR={dr:.4f} FPR={fpr:.4f}")
            if fpr <= cfg.stage_fp_rate or T >= cfg.max_weak_per_stage:
                break
        stage = Stage(pool.subset(feat_idx),
                      np.array([s.threshold for s in booster.stumps]),
                      np.array([s.polarity for s in booster.stumps], np.float64),
                      np.array(booster.alphas), theta)
        del V, sf, booster          # free ~3 GB before the next stage mines and allocates
        overall_fpr *= max(fpr, 1e-12)
        stage.stats = dict(n_weak=len(stage), val_dr=dr, val_fpr=fpr, n_pos=int(len(ptr)),
                           n_neg=int(len(neg_tr)), seconds=round(time.time() - t0, 1),
                           est_overall_fpr=overall_fpr)
        cascade.stages.append(stage)
        log(f"[stage {si + 1}] done: {len(stage)} features, val DR={dr:.4f} FPR={fpr:.4f}, "
            f"est. overall FPR={overall_fpr:.2e}, {time.time() - t0:.0f}s")
        if checkpoint:
            cascade.save(checkpoint)
        if overall_fpr <= cfg.target_fp_rate:
            log(f"target overall FPR {cfg.target_fp_rate:g} reached")
            break
    return cascade

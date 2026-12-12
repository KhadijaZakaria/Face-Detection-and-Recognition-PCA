import numpy as np

from face_detection.adaboost import AdaBoostTrainer, Stage
from face_detection.cascade import Cascade, _select_threshold
from face_detection.haar_features import generate_features
from face_detection.weak_classifier import SortedFeatures, best_stump


def brute_force_stump(V, w, y):
    best = (np.inf, None)
    for f in range(V.shape[0]):
        vals = np.unique(V[f])
        cands = np.r_[vals[0] - 1, (vals[:-1] + vals[1:]) / 2, vals[-1] + 1]
        for th in cands:
            for p in (1, -1):
                h = (p * V[f] < p * th).astype(int)
                e = w[h != y].sum()
                if e < best[0] - 1e-12:
                    best = (e, (f, th, p))
    return best


def test_best_stump_is_exact():
    rng = np.random.default_rng(0)
    for trial in range(5):
        V = rng.integers(0, 12, (7, 40)).astype(np.float32)   # many ties on purpose
        y = rng.integers(0, 2, 40)
        w = rng.random(40); w /= w.sum()
        st = best_stump(SortedFeatures(V), w, y, chunk=3)
        h = st.predict(V[st.feature])
        assert np.isclose(w[h != y].sum(), st.error)
        assert np.isclose(st.error, brute_force_stump(V, w, y)[0])


def test_adaboost_training_error_drops_and_alphas_positive():
    rng = np.random.default_rng(1)
    N, F = 300, 20
    y = (rng.random(N) < 0.4).astype(np.int8)
    V = rng.normal(size=(F, N)).astype(np.float32)
    V[:3] += y * 0.9                                  # three weakly informative features
    tr = AdaBoostTrainer(V, SortedFeatures(V), y)
    score = np.zeros(N)
    errs = []
    for t in range(15):
        st, a, h = tr.add_round()
        assert a > 0 and st.error < 0.5
        score += a * h
        errs.append(np.mean((score >= 0.5 * sum(tr.alphas)) != y))
    assert errs[-1] < errs[0]


def test_stage_threshold_keeps_detection_rate():
    s = np.linspace(0, 1, 1000)
    th = _select_threshold(s, 0.995)
    assert (s >= th).mean() >= 0.995


def test_cascade_json_roundtrip(tmp_path):
    fs = generate_features(24, position_step=6, size_step=4)
    st = Stage(fs.subset([0, 5, 9]), np.array([0.1, -0.2, 0.3]), np.array([1., -1., 1.]),
               np.array([0.7, 0.4, 1.1]), 0.9, {"n_weak": 3})
    c = Cascade([st, st], 24, {"note": "x"})
    c.save(tmp_path / "m.json")
    c2 = Cascade.load(tmp_path / "m.json")
    assert len(c2) == 2 and c2.n_features == 6 and c2.meta["note"] == "x"
    assert np.allclose(c2.stages[0].features.coeff, st.features.coeff)
    rng = np.random.default_rng(3)
    ii = rng.normal(size=(10, 625))
    assert np.allclose(c2.stages[1].scores(ii), st.scores(ii))

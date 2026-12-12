import numpy as np

from face_detection.adaboost import Stage
from face_detection.cascade import Cascade
from face_detection.haar_features import generate_features
from face_detection.nms import iou_one_to_many, non_max_suppression
from face_detection.sliding_window import compile_cascade, evaluate_level, pyramid_scales
from face_detection.training_data import windows_to_samples


def random_cascade(rng, n_stages=3, T=6):
    fs = generate_features(24, position_step=2, size_step=2)
    stages = []
    for _ in range(n_stages):
        idx = rng.choice(len(fs), T, replace=False)
        stages.append(Stage(fs.subset(idx), rng.normal(0, 3, T), rng.choice([-1., 1.], T),
                            rng.random(T) + 0.1, 0.0))
    for st in stages:   # threshold so that roughly half of random windows pass
        st.threshold = 0.4 * st.alphas.sum()
    return Cascade(stages, 24)


def test_sliding_window_agrees_with_training_path():
    """The vectorised detector must score windows exactly as training did."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (60, 70)).astype(np.uint8)
    img = np.clip(img + np.linspace(0, 80, 70)[None], 0, 255).astype(np.uint8)
    casc = random_cascade(rng)
    ys, xs, _ = evaluate_level(img, compile_cascade(casc), step=1)
    accepted = set(zip(ys.tolist(), xs.tolist()))
    wins = np.stack([img[y:y + 24, x:x + 24] for y in range(60 - 23) for x in range(70 - 23)])
    pos = [(y, x) for y in range(60 - 23) for x in range(70 - 23)]
    mask = casc.passes(windows_to_samples(wins).astype(np.float64))
    expected = {p for p, m in zip(pos, mask) if m}
    assert 0 < len(expected) < len(pos)
    # identical up to float32-vs-float64 rounding on threshold edges
    assert len(accepted ^ expected) <= max(2, 0.005 * len(pos))


def test_flat_windows_rejected():
    rng = np.random.default_rng(1)
    casc = random_cascade(rng)
    for st in casc.stages:
        st.threshold = -1.0                     # every stage accepts everything...
    flat = np.full((40, 40), 128, np.uint8)
    ys, _, _ = evaluate_level(flat, compile_cascade(casc), step=1)
    assert len(ys) == 0                         # ...but zero-variance windows never reach it


def test_pyramid_scales():
    s = pyramid_scales(640, 480, 24, 1.25, min_size=48)
    assert np.isclose(s[0], 2.0)
    assert 24 * s[-1] <= 480 and 24 * s[-1] * 1.25 > 480
    assert np.allclose(np.diff(np.log(s)), np.log(1.25))


def test_nms_groups_and_votes():
    face = [(100 + dx, 50 + dy, 60, 60) for dx in (-3, 0, 3) for dy in (-2, 0, 2)]
    lonely = [(300, 300, 40, 40)]
    inner = [(115, 65, 25, 25), (116, 66, 25, 25), (114, 64, 25, 25), (115, 64, 26, 26)]
    boxes = np.array(face + lonely + inner, float)
    scores = np.r_[np.linspace(0.5, 0.9, 9), 0.99, [0.6] * 4]
    B, S, N = non_max_suppression(boxes, scores, iou_threshold=0.3, min_neighbors=2)
    assert len(B) == 1                                    # lonely box voted out, inner box contained
    assert np.allclose(B[0], (100, 50, 60, 60), atol=2) and N[0] == 8


def test_iou():
    assert np.isclose(iou_one_to_many(np.array([0, 0, 10, 10.]), np.array([[5, 0, 10, 10.]]))[0], 50 / 150)

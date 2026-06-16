import numpy as np

from wha.preprocessing.resample import compute_features, resample_trajectory


def test_pen_up_binary_after_resample():
    points = np.array(
        [[0.1, 0.1, 0.0], [0.2, 0.2, 10.0], [0.3, 0.1, 20.0], [0.5, 0.5, 30.0], [0.6, 0.6, 40.0]],
        dtype=np.float32,
    )
    pen_up = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    resampled_pts, resampled_pen, mask = resample_trajectory(points, pen_up, 32)
    features = compute_features(resampled_pts, resampled_pen)
    assert np.all(np.isin(features[:, 5], [0.0, 1.0]))
    assert mask.sum() == 32


def test_stroke_start_zero_derivatives():
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 50.0], [0.5, 0.8, 60.0]], dtype=np.float32)
    pen_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    resampled_pts, resampled_pen, _ = resample_trajectory(points, pen_up, 16)
    features = compute_features(resampled_pts, resampled_pen)
    stroke_starts = np.where(features[:, 5] > 0.5)[0]
    for idx in stroke_starts:
        assert features[idx, 2] == 0.0
        assert features[idx, 3] == 0.0
        assert features[idx, 4] == 0.0


def test_resample_deterministic():
    points = np.random.RandomState(0).rand(40, 3).astype(np.float32)
    points[:, 2] = np.arange(40)
    pen_up = np.zeros(40, dtype=np.float32)
    pen_up[10] = 1.0
    pen_up[25] = 1.0
    a = resample_trajectory(points, pen_up, 64)
    b = resample_trajectory(points, pen_up, 64)
    assert np.allclose(a[0], b[0])
    assert np.allclose(a[1], b[1])

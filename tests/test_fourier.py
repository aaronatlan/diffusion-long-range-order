import numpy as np

from lro import fourier as F


def _triangular(a=6.0, size=64, theta=0.0, shift=(0.0, 0.0)):
    """Points of a triangular lattice of spacing a covering [0, size)^2, basis as columns."""
    c, s = np.cos(theta), np.sin(theta)
    B = a * np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]])
    B = np.array([[c, -s], [s, c]]) @ B
    n = int(2 * size / a) + 2
    ij = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)), -1).reshape(-1, 2)
    pts = ij @ B.T + np.asarray(shift)
    keep = np.all((pts >= 0) & (pts < size), axis=1)
    return pts[keep], B


def _hann(points, size):
    w = np.sin(np.pi * points / size) ** 2
    return w[:, 0] * w[:, 1]


def test_dual_basis_gives_bragg_peaks():
    pts, B = _triangular(theta=0.3, shift=(1.7, 2.2))
    w = _hann(pts, 64)
    G = F.dual_basis(B)
    for k in (G[:, 0], G[:, 1], G[:, 0] + G[:, 1]):
        assert abs(F.weighted_sum(pts, w, k)) > 0.999      # all points in phase
    assert abs(F.weighted_sum(pts, w, 0.5 * G[:, 0])) < 0.05  # half a Bragg vector: no peak


def test_refine_peak_recovers_bragg_vector():
    rng = np.random.default_rng(0)
    pts, B = _triangular(theta=0.7, shift=(3.1, 0.4))
    pts = pts + 0.05 * 6.0 * rng.standard_normal(pts.shape)   # small jitter (0.05 a)
    w = _hann(pts, 64)
    G = F.dual_basis(B)[:, 0]
    # with jitter the maximum of |M| is not exactly at G: it moves by a small fraction of the
    # peak width (~1/64). Newton must find that maximum, from different starting points.
    k1, h1 = F.refine_peak(pts, w, G + np.array([0.3, -0.2]) / 64, scale=64)
    k2, h2 = F.refine_peak(pts, w, G + np.array([-0.2, 0.25]) / 64, scale=64)
    assert np.linalg.norm(k1 - k2) < 1e-6                   # same maximum from both starts
    assert np.linalg.norm(k1 - G) < 0.1 / 64                # close to the Bragg vector
    assert h1 >= abs(F.weighted_sum(pts, w, G)) - 1e-12     # at least as high as |M(G)|
    assert h1 > 0.9


def test_gauss_reduce_and_suppress():
    B = np.array([[1.0, 7.0], [0.0, 1.0]])
    R = F.gauss_reduce(B)
    assert abs(R[:, 0] @ R[:, 1]) <= R[:, 0] @ R[:, 0] / 2 + 1e-12
    assert abs(abs(np.linalg.det(R)) - 1.0) < 1e-12
    peaks = [(np.array([0.0, 0.0]), 1.0), (np.array([0.01, 0.0]), 0.5), (np.array([1.0, 0.0]), 0.8)]
    kept = F.suppress(peaks, radius=0.1)
    assert [h for _, h in kept] == [1.0, 0.8]

import numpy as np
import pytest
from scipy.spatial import Delaunay, cKDTree

from lro import patterns as P

BOX = 24.0  # about the 128 px image (21.3 a), a bit larger


def _nn(pts):
    d, _ = cKDTree(pts).query(pts, k=2)
    return d[:, 1]


def _density(family, n=6, box=BOX):
    rng = np.random.default_rng(0)
    # count points in the window only (not the margin)
    counts = []
    for _ in range(n):
        p = P.sample(family, rng, box, margin=1.0)
        counts.append(np.sum(np.all((p >= 0) & (p < box), axis=1)))
    return np.mean(counts) / box ** 2


@pytest.mark.parametrize("family", ["TF", "TR", "FIB", "PEN", "RSA", "POI", "PENR"])
def test_density_matched(family):
    # every family has the density of the triangular lattice, within 3 %
    assert abs(_density(family) / P.DENSITY - 1.0) < 0.03


@pytest.mark.parametrize("family", ["TF", "TR", "FIB", "PEN", "RSA", "POI", "PENR"])
def test_window_and_margin(family):
    p = P.sample(family, np.random.default_rng(1), BOX, margin=1.0)
    assert np.all(p >= -1.0) and np.all(p < BOX + 1.0)


def test_triangular_geometry():
    rng = np.random.default_rng(0)
    for orient in (False, True):
        p = P.triangular(rng, BOX, random_orientation=orient)
        assert np.allclose(_nn(p), 1.0)
        # interior points have exactly 6 neighbours at distance 1
        inner = np.all((p > 3) & (p < BOX - 3), axis=1)
        counts = np.array([len(x) - 1 for x in cKDTree(p).query_ball_point(p[inner], 1.0 + 1e-9)])
        assert np.all(counts == 6)


def test_random_translation_and_rotation():
    rng = np.random.default_rng(0)
    # TF: same orientation, different translations
    a, b = P.triangular(rng, BOX), P.triangular(rng, BOX)
    assert not np.allclose(a[:5], b[:5])
    # TR: the bond angles cover [0, 60) degrees across samples
    angles = []
    for _ in range(200):
        p = P.triangular(rng, 6.0, random_orientation=True)
        i, j = cKDTree(p).query_pairs(1.0 + 1e-9, output_type="ndarray")[0]
        d = p[j] - p[i]
        angles.append(np.degrees(np.arctan2(d[1], d[0])) % 60)
    assert np.min(angles) < 5 and np.max(angles) > 55


def test_fibonacci_tiles():
    x = P.fibonacci_chain(np.random.default_rng(0), 3000.0)
    tiles, counts = np.unique(np.round(np.diff(x), 9), return_counts=True)
    assert np.allclose(tiles, [P.FIB_SHORT, P.TAU * P.FIB_SHORT])
    assert abs(counts[1] / counts[0] - P.TAU) < 0.02     # L tiles are TAU times more frequent


def test_penrose_geometry():
    p = P.penrose(np.random.default_rng(0), BOX) / P.PEN_EDGE
    nn = np.unique(np.round(_nn(p), 3))
    # nearest neighbours: an edge (1) or the short diagonal of the thin rhombus (2 sin 18 = 0.618)
    assert np.allclose(nn, [2 * np.sin(np.radians(18)), 1.0], atol=2e-3)
    # every edge direction is a multiple of 36 degrees
    pairs = cKDTree(p).query_pairs(1.0 + 1e-6, output_type="ndarray")
    d = p[pairs[:, 1]] - p[pairs[:, 0]]
    lengths = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[lengths > 0.99, 1], d[lengths > 0.99, 0])) % 36
    assert np.all(np.minimum(ang, 36 - ang) < 1e-3)   # vertices are rounded to 1e-6


def test_rsa_hard_core():
    p = P.rsa(np.random.default_rng(0), BOX)
    assert _nn(p).min() >= P.HARD_CORE - 1e-12


@pytest.mark.parametrize("family", ["TF", "TR", "FIB", "PEN"])
def test_mosaic(family):
    rng = np.random.default_rng(0)
    p = P.mosaic(family, rng, BOX, domain=6.0)
    assert _nn(p).min() >= P.wall_min_dist(family) - 1e-12   # no merged blobs across walls
    # only wall collisions are removed: the density stays within 12 % of the pure pattern
    inside = np.sum(np.all((p >= 0) & (p < BOX), axis=1)) / BOX ** 2
    assert inside > 0.88 * P.DENSITY
    # a mosaic is less ordered than the pure pattern: some neighbour distances differ from the
    # pattern's own ones (for TF/TR, nearest neighbours are no longer all at distance 1)
    if family in ("TF", "TR"):
        assert np.mean(np.abs(_nn(p) - 1.0) > 1e-6) > 0.01


@pytest.mark.parametrize("family", ["TF", "TR", "FIB", "PEN"])
def test_wall_threshold_keeps_perfect_patterns(family):
    # applied to a perfect pattern, the wall clean-up removes nothing
    p = P.sample(family, np.random.default_rng(2), BOX)
    assert len(P.remove_close_pairs(p, P.wall_min_dist(family))) == len(p)


def _psi10_angle(p):
    """Global orientation of a Penrose patch: angle of psi_10 over edge-length bonds, in degrees."""
    from scipy.spatial import cKDTree

    pairs = cKDTree(p).query_pairs(1.15 * P.PEN_EDGE, output_type="ndarray")
    d = p[pairs[:, 1]] - p[pairs[:, 0]]
    d = d[np.hypot(d[:, 0], d[:, 1]) > 0.85 * P.PEN_EDGE]
    return np.degrees(np.angle(np.mean(np.exp(10j * np.arctan2(d[:, 1], d[:, 0]))))) / 10


def test_penr_random_orientation_same_tiling():
    rng = np.random.default_rng(3)
    # PEN has a fixed orientation; PENR draws one uniformly in [0, 36 deg)
    assert abs(_psi10_angle(P.sample("PEN", rng, BOX))) < 0.5
    angles = np.mod([_psi10_angle(P.sample("PENR", rng, BOX)) for _ in range(12)], 36.0)
    assert np.ptp(angles) > 15.0
    # still a Penrose vertex set: same neighbour distances, same minimum distance
    p = P.sample("PENR", rng, BOX)
    assert _nn(p).min() >= P.MIN_DIST["PEN"] - 1e-6
    # the rotated tiling covers the whole window, corners included
    for cx in (0.0, BOX - 1.0):
        for cy in (0.0, BOX - 1.0):
            assert np.any(np.all((p >= [cx, cy]) & (p < [cx + 1.0, cy + 1.0]), axis=1))


def test_mtf_is_a_tf_mosaic():
    p = P.sample("MTF", np.random.default_rng(4), BOX)
    assert _nn(p).min() >= P.wall_min_dist("TF") - 1e-12
    inside = np.sum(np.all((p >= 0) & (p < BOX), axis=1)) / BOX ** 2
    assert inside > 0.88 * P.DENSITY
    assert np.mean(np.abs(_nn(p) - 1.0) > 1e-6) > 0.005      # domain walls exist


def test_new_families_keep_old_dataset_seeds():
    from lro import data as DATA

    assert [DATA.FAMILY_ID[f] for f in ("TF", "TR", "FIB", "PEN", "RSA", "POI")] == list(range(6))
